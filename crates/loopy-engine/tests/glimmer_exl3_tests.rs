#![cfg(target_os = "macos")]
//! Muse Glimmer 1.5 EXL3 (Ora 1.9bpw-OR mixed-rate trellis + HAD128_IQ2_XXS embeddings +
//! EXL3 K2 padded lm_head) end-to-end Metal GPU tests.
//!
//! Covers:
//! - Exact CPU FP32 reference parity (both in-memory `LOOPY_NO_PACK=1` and zero-copy `.lpack`),
//!   exercising all 6 EXL3 rates (`K1.5`, `K2`, `K2.5`, `K3`, `K3.5`, `K4`), zero-centered
//!   sandwich norms (`+1.0`), raw final norm (`+0.0`), constant `q_norm = qk_scale_factor` /
//!   `k_norm = 1.0`, NeoX RoPE on SWA + NoPE on global layers, and padded `lm_head` (`320 -> 384`).
//! - Batched prefill + decode parity against single-token decode.
//! - Opt-in 2-stage coarse 1-bit + EXL3 shortlist LM head (`LOOPY_GLIMMER_HEAD_2STAGE=1`) parity.
//! - Speculative DFlash-2 drafter (`load_exl3_with_drafter`) exact greedy parity vs plain target.
//! - Streamed tail (`resident_layers_override: Some(1)`) exact greedy parity vs whole-resident.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use half::f16;
use loopy_core::{GlimmerActQuant, GlimmerConfig};
use loopy_engine::{
    glimmer_config_from_exl3, Device, GlimmerHeadMode, GlimmerMetalOptions, MetalGlimmerEngine,
};
use loopy_gguf::{
    build_mini_dflash2_gguf, decode_exl3_wire_to_f16, fwht128_block_inplace, fwht128_inplace,
    had128_iq2_xxs_row_bytes, quantize_row_iq2_xxs, Exl3Checkpoint, Exl3Rate, GgufFile, LoopyPack,
    MiniDFlash2Spec, EXL3_ROWS,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    std::fs::write(path, out).unwrap();
}

/// Generates one synthetic Ora/Humming EXL3 matrix `(ora_bytes, su_f16_bytes, sv_f16_bytes, ws_f16_bytes)`.
fn gen_ora_exl3_mat(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    scale: f32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let k2 = rate.k2();
    let n_k16 = cols / 16;
    let n_n16 = rows / 16;
    let u16_per_tile = 8 * k2;
    let mut native_u16 = Vec::with_capacity(n_k16 * n_n16 * u16_per_tile);
    for _ in 0..(n_k16 * n_n16 * u16_per_tile) {
        native_u16.push((rng.next_u32() & 0xFFFF) as u16);
    }
    let mut ora = Vec::with_capacity(native_u16.len() * 2);
    for k16 in 0..n_k16 {
        for n16 in 0..n_n16 {
            let base = (k16 * n_n16 + n16) * u16_per_tile;
            for i in 0..(u16_per_tile / 2) {
                let lo = native_u16[base + 2 * i] as u32;
                let hi = native_u16[base + 2 * i + 1] as u32;
                ora.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
            }
        }
    }
    let mut su = Vec::with_capacity(cols * 2);
    for _ in 0..cols {
        let s = if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
        su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    let mut sv = Vec::with_capacity(rows * 2);
    let mut ws = Vec::with_capacity(rows * 2);
    for _ in 0..rows {
        let s = if (rng.next_u32() & 1) == 0 { scale } else { -scale };
        sv.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        ws.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    }
    (ora, su, sv, ws)
}

fn rate_to_ora_dynamic(rate: Exl3Rate) -> serde_json::Value {
    match rate {
        Exl3Rate::K1_5 => serde_json::json!({"b_dtype": "uint1", "qtip_half_rate": true}),
        Exl3Rate::K2 => serde_json::json!({"b_dtype": "uint2", "qtip_half_rate": null}),
        Exl3Rate::K2_5 => serde_json::json!({"b_dtype": "uint2", "qtip_half_rate": true}),
        Exl3Rate::K3 => serde_json::json!({"b_dtype": "uint3", "qtip_half_rate": null}),
        Exl3Rate::K3_5 => serde_json::json!({"b_dtype": "uint3", "qtip_half_rate": true}),
        Exl3Rate::K4 => serde_json::json!({"b_dtype": "uint4", "qtip_half_rate": null}),
        Exl3Rate::K4_5 => serde_json::json!({"b_dtype": "uint4", "qtip_half_rate": true}),
        Exl3Rate::K5 => serde_json::json!({"b_dtype": "uint5", "qtip_half_rate": null}),
        Exl3Rate::K6 => serde_json::json!({"b_dtype": "uint6", "qtip_half_rate": null}),
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Builds a tiny 2-layer Muse-Glimmer EXL3 checkpoint directory (layer 0 = SWA, layer 1 = Full),
/// using all 6 EXL3 rates (`K1.5..K4`), padded `lm_head` (`320 -> 384`), and `HAD128_IQ2_XXS`
/// embeddings.
fn build_mini_exl3_checkpoint(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "loopy_exl3_engine_test_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let d = 256usize;
    let ff = 512usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd; // 256
    let kv_dim = n_kv * hd; // 256
    let vocab_logical = 320usize;
    let vocab_padded = 384usize;
    let mut rng = Rng::new(0xE130_5EED_CAFE_BABE);

    // HAD128_IQ2_XXS embeddings
    let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();
    let mut emb_table = Vec::with_capacity(vocab_logical * row_bytes);
    for _ in 0..vocab_logical {
        let row: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.35).collect();
        emb_table.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
    }
    let mut emb_su = Vec::with_capacity(d * 2);
    for _ in 0..d {
        let s = if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
        emb_su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    tensors.push((
        "model.language_model.embed_tokens.weight".into(),
        "U8",
        vec![vocab_logical, row_bytes],
        emb_table,
    ));
    tensors.push((
        "model.language_model.embed_tokens.had128_su".into(),
        "F16",
        vec![d],
        emb_su,
    ));

    let mut dynamic = serde_json::Map::new();
    let add_mat = |rng: &mut Rng,
                   tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   dynamic: &mut serde_json::Map<String, serde_json::Value>,
                   hf_prefix: &str,
                   dyn_regex: &str,
                   rows: usize,
                   cols: usize,
                   rate: Exl3Rate,
                   scale: f32| {
        let (ora, su, sv, ws) = gen_ora_exl3_mat(rng, rows, cols, rate, scale);
        tensors.push((
            format!("{hf_prefix}.weight"),
            "I32",
            vec![cols / 16, (rows * rate.k2()) / 4],
            ora,
        ));
        tensors.push((format!("{hf_prefix}.qtip_su"), "F16", vec![cols], su));
        tensors.push((format!("{hf_prefix}.qtip_sv"), "F16", vec![rows], sv));
        tensors.push((format!("{hf_prefix}.weight_scale"), "F16", vec![rows, 1], ws));
        dynamic.insert(dyn_regex.to_string(), rate_to_ora_dynamic(rate));
    };

    // Exercise all 9 rates (including K4.5, K5, K6) across the 2 layers + K2 lm_head.
    let layer_rates: [[Exl3Rate; 8]; 2] = [
        [
            Exl3Rate::K1_5, // q
            Exl3Rate::K4,   // k
            Exl3Rate::K6,   // v
            Exl3Rate::K2,   // gate
            Exl3Rate::K5,   // o
            Exl3Rate::K3_5, // ffn_gate
            Exl3Rate::K4_5, // ffn_up
            Exl3Rate::K3,   // ffn_down
        ],
        [
            Exl3Rate::K2_5,
            Exl3Rate::K5,
            Exl3Rate::K6,
            Exl3Rate::K1_5,
            Exl3Rate::K3_5,
            Exl3Rate::K4_5,
            Exl3Rate::K4,
            Exl3Rate::K5,
        ],
    ];

    for (il, rates) in layer_rates.iter().enumerate() {
        // Zero-centered sandwich norms (stored as w - 1.0, so engine adds +1.0).
        for norm_name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            let vals: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.25).collect();
            tensors.push((
                format!("model.language_model.layers.{il}.{norm_name}.weight"),
                "BF16",
                vec![d],
                bf16_bytes(&vals),
            ));
        }

        let p = format!("model.language_model.layers.{il}");
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.self_attn.q_proj"),
            &format!("+:^.*layers\\.{il}\\.self_attn\\.qkv_proj\\.q$"),
            q_dim,
            d,
            rates[0],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.self_attn.k_proj"),
            &format!("+:^.*layers\\.{il}\\.self_attn\\.qkv_proj\\.k$"),
            kv_dim,
            d,
            rates[1],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.self_attn.v_proj"),
            &format!("+:^.*layers\\.{il}\\.self_attn\\.qkv_proj\\.v$"),
            kv_dim,
            d,
            rates[2],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.self_attn.gate_proj"),
            &format!("+:^.*layers\\.{il}\\.self_attn\\.qkv_proj\\.gate$"),
            q_dim,
            d,
            rates[3],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.self_attn.o_proj"),
            &format!("+:^.*layers\\.{il}\\.self_attn\\.o_proj$"),
            d,
            q_dim,
            rates[4],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.mlp.gate_proj"),
            &format!("+:^.*layers\\.{il}\\.mlp\\.gate_up_proj\\.gate$"),
            ff,
            d,
            rates[5],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.mlp.up_proj"),
            &format!("+:^.*layers\\.{il}\\.mlp\\.gate_up_proj\\.up$"),
            ff,
            d,
            rates[6],
            0.08,
        );
        add_mat(
            &mut rng,
            &mut tensors,
            &mut dynamic,
            &format!("{p}.mlp.down_proj"),
            &format!("+:^.*layers\\.{il}\\.mlp\\.down_proj$"),
            d,
            ff,
            rates[7],
            0.08,
        );
    }

    // Final norm is NOT zero-centered (engine loads with +0.0).
    let out_norm_vals: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
    tensors.push((
        "model.language_model.norm.weight".into(),
        "BF16",
        vec![d],
        bf16_bytes(&out_norm_vals),
    ));

    // Padded EXL3 K2 lm_head (320 logical -> 384 padded).
    add_mat(
        &mut rng,
        &mut tensors,
        &mut dynamic,
        "lm_head",
        "+:^.*lm_head$",
        vocab_padded,
        d,
        Exl3Rate::K2,
        0.15,
    );

    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed);

    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "num_hidden_layers": 2,
                "hidden_size": d,
                "intermediate_size": ff,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "vocab_size": vocab_logical,
                "max_position_embeddings": 256,
                "sliding_window": 16,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.2,
                "final_logit_softcapping": 20.0,
                "layer_types": ["sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 0.0]
            },
            "quantization_config": {
                "quant_method": "ora",
                "use_qtip_trellis": true,
                "qtip_codebook": "mul1",
                "qtip_hadamard_block": 128,
                "dynamic": dynamic,
                "gguf_embeddings": {
                    "model.embed_tokens": {
                        "ggml_type": 16,
                        "ggml_type_name": "HAD128_IQ2_XXS",
                        "had128": true,
                        "su_tensor": "model.language_model.embed_tokens.had128_su",
                        "vocab_size": vocab_logical,
                        "hidden_size": d,
                        "row_bytes": row_bytes
                    }
                },
                "lm_head_trellis": {
                    "logical_vocab_size": vocab_logical,
                    "padded_vocab_size": vocab_padded,
                    "padding_rows": vocab_padded - vocab_logical,
                    "hidden_size": d,
                    "rate": 2,
                    "codebook": "mul1"
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    dir
}

/// Decodes an EXL3 matrix from `ckpt` to its exact effective FP32 dense weight matrix `[rows, cols]`:
/// `W = diag(sv) @ H_128_rows @ hatW @ H_128_cols @ diag(su)`.
fn decode_exl3_effective_f32(ckpt: &Exl3Checkpoint, loopy_name: &str) -> Vec<f32> {
    let desc = ckpt.matrix_by_loopy_name(loopy_name).unwrap();
    let wire = ckpt.pack_matrix_wire(desc).unwrap();
    let su_raw = ckpt.matrix_su_bytes(desc).unwrap();
    let sv_raw = ckpt.matrix_sv_bytes(desc).unwrap();
    let su: Vec<f32> = su_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f16::from_le_bytes(b).to_f32())
        .collect();
    let sv: Vec<f32> = sv_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f16::from_le_bytes(b).to_f32())
        .collect();
    let hat_f16 = decode_exl3_wire_to_f16(&wire, desc.n_rows, desc.n_cols, desc.rate).unwrap();
    let mut w = vec![0.0f32; desc.n_rows * desc.n_cols];
    for rb in 0..(desc.n_rows / EXL3_ROWS) {
        let mut col_buf = [0.0f32; EXL3_ROWS];
        for k in 0..desc.n_cols {
            for r in 0..EXL3_ROWS {
                col_buf[r] = hat_f16[(rb * EXL3_ROWS + r) * desc.n_cols + k].to_f32();
            }
            fwht128_block_inplace(&mut col_buf);
            for r in 0..EXL3_ROWS {
                w[(rb * EXL3_ROWS + r) * desc.n_cols + k] = col_buf[r] * sv[rb * EXL3_ROWS + r];
            }
        }
    }
    for r in 0..desc.logical_rows {
        let row = &mut w[r * desc.n_cols..(r + 1) * desc.n_cols];
        fwht128_inplace(row).unwrap();
        for (c, v) in row.iter_mut().enumerate() {
            *v *= su[c];
        }
    }
    w.truncate(desc.logical_rows * desc.n_cols);
    w
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    y
}

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    match w {
        Some(wt) => x.iter().zip(wt).map(|(&v, &g)| v * inv * g).collect(),
        None => x.iter().map(|&v| v * inv).collect(),
    }
}

fn apply_rope_neox(v: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..(v.len() / head_dim) {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let ang = pos as f32 * freq;
            let (s, c) = ang.sin_cos();
            let x0 = v[base + i];
            let x1 = v[base + half + i];
            v[base + i] = x0 * c - x1 * s;
            v[base + half + i] = x0 * s + x1 * c;
        }
    }
}

/// Independent FP32 CPU reference for Muse-Glimmer EXL3.
struct CpuExl3Glimmer {
    cfg: GlimmerConfig,
    ckpt: Arc<Exl3Checkpoint>,
    mats: HashMap<String, Vec<f32>>,
    norms: HashMap<String, Vec<f32>>,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

impl CpuExl3Glimmer {
    fn from_ckpt(ckpt: Arc<Exl3Checkpoint>) -> Self {
        let cfg = glimmer_config_from_exl3(&ckpt).unwrap();
        let mut mats = HashMap::new();
        let mut norms = HashMap::new();
        for il in 0..cfg.n_layers {
            for sfx in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_gate",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ] {
                let name = format!("blk.{il}.{sfx}.weight");
                mats.insert(name.clone(), decode_exl3_effective_f32(&ckpt, &name));
            }
            for nsfx in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
            ] {
                let name = format!("blk.{il}.{nsfx}.weight");
                let mut v = ckpt.read_norm_f32(ckpt.norm_by_loopy_name(&name).unwrap()).unwrap();
                for x in &mut v {
                    *x += 1.0;
                }
                norms.insert(name, v);
            }
        }
        mats.insert(
            "output.weight".into(),
            decode_exl3_effective_f32(&ckpt, "output.weight"),
        );
        let out_norm = ckpt
            .read_norm_f32(ckpt.norm_by_loopy_name("output_norm.weight").unwrap())
            .unwrap();
        norms.insert("output_norm.weight".into(), out_norm);

        let k_cache = vec![Vec::new(); cfg.n_layers];
        let v_cache = vec![Vec::new(); cfg.n_layers];
        Self { cfg, ckpt, mats, norms, k_cache, v_cache }
    }

    fn forward_token(&mut self, tok: u32, pos: usize) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let ff = self.cfg.ff_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut h = vec![0.0f32; d];
        self.ckpt.read_embed_row_f32(tok as usize, &mut h).unwrap();
        if self.cfg.has_embd_norm {
            h = rms_norm(&h, None, self.cfg.rms_norm_eps);
        }

        let q_norm_w = vec![self.ckpt.config().qk_scale_factor; hd];
        let k_norm_w = vec![1.0f32; hd];
        let attn_scale = 1.0 / (hd as f32).sqrt();

        for il in 0..self.cfg.n_layers {
            let xn = rms_norm(&h, Some(&self.norms[&format!("blk.{il}.attn_norm.weight")]), self.cfg.rms_norm_eps);
            let mut q = matvec(&self.mats[&format!("blk.{il}.attn_q.weight")], q_dim, d, &xn);
            let mut k = matvec(&self.mats[&format!("blk.{il}.attn_k.weight")], kv_dim, d, &xn);
            let v = matvec(&self.mats[&format!("blk.{il}.attn_v.weight")], kv_dim, d, &xn);
            let gate = matvec(&self.mats[&format!("blk.{il}.attn_gate.weight")], q_dim, d, &xn);

            for head in 0..nh {
                let s = &mut q[head * hd..(head + 1) * hd];
                let normed = rms_norm(s, Some(&q_norm_w), self.cfg.rms_norm_eps);
                s.copy_from_slice(&normed);
            }
            for head in 0..nkv {
                let s = &mut k[head * hd..(head + 1) * hd];
                let normed = rms_norm(s, Some(&k_norm_w), self.cfg.rms_norm_eps);
                s.copy_from_slice(&normed);
            }
            let is_global = !self.cfg.layer_is_swa[il];
            if !is_global || self.cfg.rope_on_global {
                let theta = self.cfg.rope_theta;
                apply_rope_neox(&mut q, hd, pos, theta);
                apply_rope_neox(&mut k, hd, pos, theta);
            }
            self.k_cache[il].push(k);
            self.v_cache[il].push(v);

            let start = if !is_global && self.cfg.sliding_window > 0 {
                (pos + 1).saturating_sub(self.cfg.sliding_window)
            } else {
                0
            };
            let mut attn_out = vec![0.0f32; q_dim];
            let gqa = nh / nkv;
            for head in 0..nh {
                let kvh = head / gqa;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(pos + 1 - start);
                let mut max_s = f32::NEG_INFINITY;
                for k_row in self.k_cache[il].iter().take(pos + 1).skip(start) {
                    let kh = &k_row[kvh * hd..(kvh + 1) * hd];
                    let dot: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                    if dot > max_s {
                        max_s = dot;
                    }
                    scores.push(dot);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let out_h = &mut attn_out[head * hd..(head + 1) * hd];
                for (idx, t) in (start..=pos).enumerate() {
                    let p = scores[idx] / sum_e;
                    let vh = &self.v_cache[il][t][kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd {
                        out_h[j] += p * vh[j];
                    }
                }
                // Output gate: sigmoid(gate)
                for j in 0..hd {
                    let g = 1.0 / (1.0 + (-gate[head * hd + j]).exp());
                    out_h[j] *= g;
                }
            }
            let o = matvec(&self.mats[&format!("blk.{il}.attn_output.weight")], d, q_dim, &attn_out);
            let o = rms_norm(
                &o,
                Some(&self.norms[&format!("blk.{il}.post_attention_norm.weight")]),
                self.cfg.post_norm_eps,
            );
            for i in 0..d {
                h[i] += o[i];
            }

            let fn_in = rms_norm(&h, Some(&self.norms[&format!("blk.{il}.ffn_norm.weight")]), self.cfg.rms_norm_eps);
            let fg = matvec(&self.mats[&format!("blk.{il}.ffn_gate.weight")], ff, d, &fn_in);
            let fu = matvec(&self.mats[&format!("blk.{il}.ffn_up.weight")], ff, d, &fn_in);
            let mut fmid = vec![0.0f32; ff];
            for i in 0..ff {
                let silu = fg[i] / (1.0 + (-fg[i]).exp());
                fmid[i] = silu * fu[i];
            }
            let fd = matvec(&self.mats[&format!("blk.{il}.ffn_down.weight")], d, ff, &fmid);
            let fd = rms_norm(
                &fd,
                Some(&self.norms[&format!("blk.{il}.post_ffw_norm.weight")]),
                self.cfg.post_norm_eps,
            );
            for i in 0..d {
                h[i] += fd[i];
            }
        }

        let hn = rms_norm(&h, Some(&self.norms["output_norm.weight"]), self.cfg.rms_norm_eps);
        let mut logits = matvec(&self.mats["output.weight"], self.cfg.vocab_size, d, &hn);
        for v in &mut logits {
            *v *= self.cfg.logit_scale;
            if self.cfg.final_logit_softcap > 0.0 {
                *v = (*v / self.cfg.final_logit_softcap).tanh() * self.cfg.final_logit_softcap;
            }
        }
        logits
    }
}

fn greedy_argmax_val(logits: &[f32]) -> (u32, f32) {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    (best_i, best_v)
}

fn test_opts() -> GlimmerMetalOptions {
    GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        act: GlimmerActQuant::None,
        drafter_act: GlimmerActQuant::None,
        lookup: 0,
        tree_nodes: 0,
        ..GlimmerMetalOptions::default()
    }
}

#[test]
fn exl3_target_matches_cpu_reference_nopack_and_lpack() {
    let _guard = ENV_LOCK.lock().unwrap();
    let dir = build_mini_exl3_checkpoint("cpu_ref");
    let pack_dir = dir.join("packs");
    std::fs::create_dir_all(&pack_dir).unwrap();

    let ckpt = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
    let dev = Device::system_default().unwrap();
    let toks = [7u32, 42, 119, 255, 319, 13, 88, 201];

    let mut cpu = CpuExl3Glimmer::from_ckpt(ckpt.clone());
    let mut cpu_ref = Vec::with_capacity(toks.len());
    for (pos, &tok) in toks.iter().enumerate() {
        let logits = cpu.forward_token(tok, pos);
        cpu_ref.push(greedy_argmax_val(&logits));
    }

    // 1. Direct in-memory load (`LOOPY_NO_PACK=1`)
    std::env::set_var("LOOPY_NO_PACK", "1");
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");
    let mut eng_nopack = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
    assert!(!eng_nopack.packed_weights());
    for (pos, &tok) in toks.iter().enumerate() {
        let (gt, gv) = eng_nopack.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
        let (ct, cv) = cpu_ref[pos];
        assert!(gt[0] < 320, "padded lm_head row leaked into argmax: {}", gt[0]);
        assert_eq!(gt[0], ct, "nopack pos={pos}: gpu_tok={} != cpu_tok={ct}", gt[0]);
        assert!(
            (gv[0] - cv).abs() < 0.03,
            "nopack pos={pos}: gpu_val={} vs cpu_val={cv}",
            gv[0]
        );
    }

    // 2. Zero-copy `.lpack` load
    std::env::remove_var("LOOPY_NO_PACK");
    std::env::set_var("LOOPY_PACK_DIR", &pack_dir);
    let pack_path = pack_dir.join(format!(
        "{}.lpack",
        LoopyPack::fingerprint_hex(&ckpt.fingerprint())
    ));
    LoopyPack::build_exl3_to_path_low_memory(&ckpt, &pack_path, &|_, _| true).unwrap();

    let mut eng_pack = MetalGlimmerEngine::load_exl3(dev, ckpt, test_opts(), &[]).unwrap();
    assert!(eng_pack.packed_weights());
    for (pos, &tok) in toks.iter().enumerate() {
        let (gt, gv) = eng_pack.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
        let (ct, cv) = cpu_ref[pos];
        assert_eq!(gt[0], ct, "lpack pos={pos}: gpu_tok={} != cpu_tok={ct}", gt[0]);
        assert!(
            (gv[0] - cv).abs() < 0.03,
            "lpack pos={pos}: gpu_val={} vs cpu_val={cv}",
            gv[0]
        );
    }

    std::env::remove_var("LOOPY_PACK_DIR");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn exl3_prefill_matches_single_step_and_2stage_head_and_streamed() {
    let _guard = ENV_LOCK.lock().unwrap();
    let dir = build_mini_exl3_checkpoint("prefill_2stage_stream");
    let pack_dir = dir.join("packs");
    std::fs::create_dir_all(&pack_dir).unwrap();

    let ckpt = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
    let pack_path = pack_dir.join(format!(
        "{}.lpack",
        LoopyPack::fingerprint_hex(&ckpt.fingerprint())
    ));
    LoopyPack::build_exl3_to_path_low_memory(&ckpt, &pack_path, &|_, _| true).unwrap();

    std::env::remove_var("LOOPY_NO_PACK");
    std::env::set_var("LOOPY_PACK_DIR", &pack_dir);
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");

    let dev = Device::system_default().unwrap();
    let prompt = [3u32, 17, 64, 129, 250, 311, 5, 99, 144, 210, 12, 77];

    // Single-step decode baseline
    let mut single = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
    let mut last = 0u32;
    for &t in &prompt {
        last = single.forward_slot(0, &[t], GlimmerHeadMode::All).unwrap().0[0];
    }
    let mut seq_single = vec![last];
    for _ in 0..7 {
        last = single.forward_slot(0, &[last], GlimmerHeadMode::All).unwrap().0[0];
        seq_single.push(last);
    }

    // Batched prefill + decode
    let mut batched = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
    let (seq_batched, _) = batched.bench_target(&prompt, 8, &[]).unwrap();
    assert_eq!(seq_batched, seq_single, "EXL3 batched prefill diverged from single-step decode");

    // Streamed tail (`resident_layers_override: Some(1)` -> layer 0 resident, layer 1 streamed)
    let mut stream_opts = test_opts();
    stream_opts.resident_layers_override = Some(1);
    let mut streamed = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), stream_opts, &[]).unwrap();
    let (seq_streamed, _) = streamed.bench_target(&prompt, 8, &[]).unwrap();
    assert_eq!(seq_streamed, seq_single, "EXL3 streamed layer diverged from whole-resident");

    // Opt-in 2-stage coarse 1-bit + EXL3 shortlist LM head:
    // On tiny 320-vocab i.i.d. random matrices, `head_coarse_1b` only scans 1 tile (8 candidates
    // out of 320 flat Gaussian rows), so verify that every shortlisted winner matches the exact
    // CPU FP32 logit (proving `head_coarse_1b` + `lm_head_shortlist` + `topk_candidates` with
    // logit_scale/softcap + padded-row masking are mathematically exact).
    std::env::set_var("LOOPY_GLIMMER_HEAD_2STAGE", "1");
    let mut head2 = MetalGlimmerEngine::load_exl3(dev, ckpt.clone(), test_opts(), &[]).unwrap();
    let mut cpu = CpuExl3Glimmer::from_ckpt(ckpt);
    for (pos, &tok) in prompt.iter().take(6).enumerate() {
        let cpu_logits = cpu.forward_token(tok, pos);
        let (gt, gv) = head2.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
        assert!(gt[0] < 320, "2-stage shortlist leaked padded row {}", gt[0]);
        let exact = cpu_logits[gt[0] as usize];
        assert!(
            (gv[0] - exact).abs() < 0.03,
            "2-stage pos={pos}: tok={} gpu_val={} != exact_cpu={exact}",
            gt[0],
            gv[0]
        );
    }

    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");
    std::env::remove_var("LOOPY_PACK_DIR");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn exl3_with_dflash2_drafter_exact_greedy_parity() {
    let _guard = ENV_LOCK.lock().unwrap();
    let dir = build_mini_exl3_checkpoint("dflash2");
    std::env::set_var("LOOPY_NO_PACK", "1");
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");

    let ckpt = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
    let drafter = Arc::new(
        GgufFile::from_bytes(build_mini_dflash2_gguf(&MiniDFlash2Spec {
            target_layers: vec![0, 1],
            ..MiniDFlash2Spec::default()
        }))
        .unwrap(),
    );

    let dev = Device::system_default().unwrap();
    let prompt = [11u32, 23, 37, 53, 71, 89, 101, 131];

    let mut plain = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
    let (plain_toks, _) = plain.bench_target(&prompt, 12, &[]).unwrap();

    let mut spec =
        MetalGlimmerEngine::load_exl3_with_drafter(dev, ckpt, drafter, test_opts()).unwrap();
    let max_d = spec.max_draft();
    let (spec_toks, stats) = spec.generate_dflash2(&prompt, 12, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(
        spec_toks, plain_toks,
        "EXL3 + DFlash-2 speculative decode must match plain EXL3 greedy tokens bit-for-bit"
    );
    assert!(stats.spec.steps > 0);

    std::env::remove_var("LOOPY_NO_PACK");
    let _ = std::fs::remove_dir_all(&dir);
}

// ===========================================================================
// Qwen3 Dense EXL3 (Native ExLlamaV3 format) End-to-End CPU vs Metal Parity
// ===========================================================================

#[derive(Copy, Clone)]
enum Qwen3EmbedMode {
    UntiedHad128,
    TiedExl3K4,
    TiedRawBf16,
}

/// Generates one Native ExLlamaV3 matrix `(trellis_i16_bytes, suh_f16, svh_f16)`.
fn gen_native_exl3_mat(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
    rate: Exl3Rate,
    scale: f32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let k2 = rate.k2();
    let n_k16 = cols / 16;
    let n_n16 = rows / 16;
    let u16_per_tile = 8 * k2;
    let mut nat = Vec::with_capacity(n_k16 * n_n16 * u16_per_tile * 2);
    for _ in 0..(n_k16 * n_n16 * u16_per_tile) {
        nat.extend_from_slice(&((rng.next_u32() & 0xFFFF) as u16).to_le_bytes());
    }
    let mut su = Vec::with_capacity(cols * 2);
    for _ in 0..cols {
        let s = if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
        su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    let mut sv = Vec::with_capacity(rows * 2);
    for _ in 0..rows {
        let s = if (rng.next_u32() & 1) == 0 { scale } else { -scale };
        sv.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    (nat, su, sv)
}

/// Builds a synthetic 2-layer Qwen3 dense Native EXL3 checkpoint mirroring Qwen3-4B/8B topology:
/// GQA-4 (`n_heads=4, n_kv=1, head_dim=128`), learned `q_norm`/`k_norm`, ungated attention,
/// no post-norms, NeoX RoPE (`theta=1e6`) on all global layers, all 6 EXL3 rates (`K1.5..K4`),
/// and optional `N % 128 != 0` / `K % 256 != 0` padding (`ff=320 -> 384/512`, `vocab=320 -> 384`).
fn build_mini_qwen3_exl3_checkpoint(tag: &str, ff_logical: usize, embed_mode: Qwen3EmbedMode) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "loopy_qwen3_exl3_engine_test_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let d = 256usize;
    let n_heads = 4usize;
    let n_kv = 1usize;
    let hd = 128usize;
    let q_dim = n_heads * hd; // 512
    let kv_dim = n_kv * hd; // 128
    let ff_pad_n = ff_logical.next_multiple_of(128);
    let ff_pad_k = ff_logical.next_multiple_of(256);
    let vocab_logical = 320usize;
    let vocab_padded = 384usize;
    let mul1 = loopy_gguf::EXL3_MUL1_MULT.to_le_bytes().to_vec();
    let mut rng = Rng::new(0x9E30_5EED_CAFE_1234 ^ (ff_logical as u64));

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_nat = |rng: &mut Rng,
                   tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   prefix: &str,
                   rows: usize,
                   cols: usize,
                   rate: Exl3Rate,
                   scale: f32| {
        let (nat, su, sv) = gen_native_exl3_mat(rng, rows, cols, rate, scale);
        tensors.push((
            format!("{prefix}.trellis"),
            "I16",
            vec![cols / 16, rows / 16, 8 * rate.k2()],
            nat,
        ));
        tensors.push((format!("{prefix}.suh"), "F16", vec![cols], su));
        tensors.push((format!("{prefix}.svh"), "F16", vec![rows], sv));
        tensors.push((format!("{prefix}.mul1"), "I32", vec![], mul1.clone()));
    };

    let mut gguf_embeddings = serde_json::Value::Null;
    let tie_word_embeddings = !matches!(embed_mode, Qwen3EmbedMode::UntiedHad128);
    match embed_mode {
        Qwen3EmbedMode::UntiedHad128 => {
            let row_bytes = had128_iq2_xxs_row_bytes(d).unwrap();
            let mut emb_table = Vec::with_capacity(vocab_logical * row_bytes);
            for _ in 0..vocab_logical {
                let row: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.35).collect();
                emb_table.extend_from_slice(&quantize_row_iq2_xxs(&row).unwrap());
            }
            let mut emb_su = Vec::with_capacity(d * 2);
            for _ in 0..d {
                let s = if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 };
                emb_su.extend_from_slice(&f16::from_f32(s).to_le_bytes());
            }
            tensors.push(("model.embed_tokens.weight".into(), "U8", vec![vocab_logical, row_bytes], emb_table));
            tensors.push(("model.embed_tokens.had128_su".into(), "F16", vec![d], emb_su));
            gguf_embeddings = serde_json::json!({
                "model.embed_tokens": {
                    "ggml_type": 16,
                    "ggml_type_name": "HAD128_IQ2_XXS",
                    "had128": true,
                    "su_tensor": "model.embed_tokens.had128_su",
                    "vocab_size": vocab_logical,
                    "hidden_size": d,
                    "row_bytes": row_bytes
                }
            });
            add_nat(&mut rng, &mut tensors, "lm_head", vocab_padded, d, Exl3Rate::K3, 0.15);
        }
        Qwen3EmbedMode::TiedExl3K4 => {
            add_nat(&mut rng, &mut tensors, "model.embed_tokens", vocab_padded, d, Exl3Rate::K4, 0.2);
        }
        Qwen3EmbedMode::TiedRawBf16 => {
            let vals: Vec<f32> = (0..vocab_logical * d).map(|_| rng.next_f32() * 0.3).collect();
            tensors.push(("model.embed_tokens.weight".into(), "BF16", vec![vocab_logical, d], bf16_bytes(&vals)));
        }
    }

    let layer_rates: [[Exl3Rate; 7]; 2] = [
        [
            Exl3Rate::K1_5, // q
            Exl3Rate::K4,   // k
            Exl3Rate::K3_5, // v
            Exl3Rate::K2,   // o
            Exl3Rate::K1_5, // gate
            Exl3Rate::K2,   // up
            Exl3Rate::K2_5, // down
        ],
        [
            Exl3Rate::K2_5,
            Exl3Rate::K3,
            Exl3Rate::K4,
            Exl3Rate::K1_5,
            Exl3Rate::K2,
            Exl3Rate::K3_5,
            Exl3Rate::K3,
        ],
    ];

    for (il, rates) in layer_rates.iter().enumerate() {
        // Qwen3 norms are raw (NO +1.0 offset).
        let in_norm: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
        let pa_norm: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
        let q_norm: Vec<f32> = (0..hd).map(|_| 0.7 + rng.next_f32() * 0.5).collect();
        let k_norm: Vec<f32> = (0..hd).map(|_| 0.7 + rng.next_f32() * 0.5).collect();
        tensors.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![d], bf16_bytes(&in_norm)));
        tensors.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![d], bf16_bytes(&pa_norm)));
        tensors.push((format!("model.layers.{il}.self_attn.q_norm.weight"), "BF16", vec![hd], bf16_bytes(&q_norm)));
        tensors.push((format!("model.layers.{il}.self_attn.k_norm.weight"), "BF16", vec![hd], bf16_bytes(&k_norm)));

        let p = format!("model.layers.{il}");
        add_nat(&mut rng, &mut tensors, &format!("{p}.self_attn.q_proj"), q_dim, d, rates[0], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.self_attn.k_proj"), kv_dim, d, rates[1], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.self_attn.v_proj"), kv_dim, d, rates[2], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.self_attn.o_proj"), d, q_dim, rates[3], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.mlp.gate_proj"), ff_pad_n, d, rates[4], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.mlp.up_proj"), ff_pad_n, d, rates[5], 0.08);
        add_nat(&mut rng, &mut tensors, &format!("{p}.mlp.down_proj"), d, ff_pad_k, rates[6], 0.08);
    }

    let out_norm: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
    tensors.push(("model.norm.weight".into(), "BF16", vec![d], bf16_bytes(&out_norm)));

    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed);

    let mut qcfg = serde_json::json!({
        "quant_method": "exl3",
        "codebook": "mul1"
    });
    if !gguf_embeddings.is_null() {
        qcfg["gguf_embeddings"] = gguf_embeddings;
    }
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "num_hidden_layers": 2,
            "hidden_size": d,
            "intermediate_size": ff_logical,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "vocab_size": vocab_logical,
            "max_position_embeddings": 40960,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": tie_word_embeddings,
            "quantization_config": qcfg
        })
        .to_string(),
    )
    .unwrap();

    dir
}

/// Decodes an EXL3 matrix by descriptor to `[logical_rows, logical_cols]` (zero-clamped input cols).
fn decode_exl3_desc_f32(ckpt: &Exl3Checkpoint, desc: &loopy_gguf::Exl3MatrixDesc) -> Vec<f32> {
    let wire = ckpt.pack_matrix_wire(desc).unwrap();
    let su_raw = ckpt.matrix_su_bytes(desc).unwrap();
    let sv_raw = ckpt.matrix_sv_bytes(desc).unwrap();
    let su: Vec<f32> = su_raw.as_chunks::<2>().0.iter().map(|&b| f16::from_le_bytes(b).to_f32()).collect();
    let sv: Vec<f32> = sv_raw.as_chunks::<2>().0.iter().map(|&b| f16::from_le_bytes(b).to_f32()).collect();
    let hat_f16 = decode_exl3_wire_to_f16(&wire, desc.n_rows, desc.n_cols, desc.rate).unwrap();
    let mut w = vec![0.0f32; desc.n_rows * desc.n_cols];
    for rb in 0..(desc.n_rows / EXL3_ROWS) {
        let mut col_buf = [0.0f32; EXL3_ROWS];
        for k in 0..desc.n_cols {
            for r in 0..EXL3_ROWS {
                col_buf[r] = hat_f16[(rb * EXL3_ROWS + r) * desc.n_cols + k].to_f32();
            }
            fwht128_block_inplace(&mut col_buf);
            for r in 0..EXL3_ROWS {
                w[(rb * EXL3_ROWS + r) * desc.n_cols + k] = col_buf[r] * sv[rb * EXL3_ROWS + r];
            }
        }
    }
    let mut out = vec![0.0f32; desc.logical_rows * desc.logical_cols];
    for r in 0..desc.logical_rows {
        let row = &mut w[r * desc.n_cols..(r + 1) * desc.n_cols];
        fwht128_inplace(row).unwrap();
        for c in 0..desc.logical_cols {
            out[r * desc.logical_cols + c] = row[c] * su[c];
        }
    }
    out
}

/// Independent FP32 CPU reference for Qwen3 dense EXL3.
struct CpuExl3Qwen3 {
    cfg: GlimmerConfig,
    ckpt: Arc<Exl3Checkpoint>,
    mats: HashMap<String, Vec<f32>>,
    norms: HashMap<String, Vec<f32>>,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

impl CpuExl3Qwen3 {
    fn from_ckpt(ckpt: Arc<Exl3Checkpoint>) -> Self {
        let cfg = glimmer_config_from_exl3(&ckpt).unwrap();
        assert_eq!(cfg.arch, "qwen3");
        assert!(!cfg.has_embd_norm);
        assert!(!cfg.has_attn_gate);
        assert!(!cfg.has_post_norms);
        assert!(cfg.rope_neox && cfg.rope_on_global);

        let mut mats = HashMap::new();
        let mut norms = HashMap::new();
        for il in 0..cfg.n_layers {
            for sfx in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                let name = format!("blk.{il}.{sfx}.weight");
                let desc = ckpt.matrix_by_loopy_name(&name).unwrap();
                mats.insert(name, decode_exl3_desc_f32(&ckpt, desc));
            }
            for nsfx in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                let name = format!("blk.{il}.{nsfx}.weight");
                let v = ckpt.read_norm_f32(ckpt.norm_by_loopy_name(&name).unwrap()).unwrap();
                norms.insert(name, v);
            }
        }
        let head = if let Some(desc) = ckpt.matrix_by_loopy_name("output.weight") {
            decode_exl3_desc_f32(&ckpt, desc)
        } else if let Some(desc) = ckpt.embed_exl3() {
            decode_exl3_desc_f32(&ckpt, desc)
        } else {
            let mut tbl = vec![0.0f32; cfg.vocab_size * cfg.hidden_size];
            for r in 0..cfg.vocab_size {
                ckpt.read_embed_row_f32(r, &mut tbl[r * cfg.hidden_size..(r + 1) * cfg.hidden_size])
                    .unwrap();
            }
            tbl
        };
        mats.insert("output.weight".into(), head);
        let out_norm = ckpt
            .read_norm_f32(ckpt.norm_by_loopy_name("output_norm.weight").unwrap())
            .unwrap();
        norms.insert("output_norm.weight".into(), out_norm);

        Self {
            k_cache: vec![Vec::new(); cfg.n_layers],
            v_cache: vec![Vec::new(); cfg.n_layers],
            cfg,
            ckpt,
            mats,
            norms,
        }
    }

    fn forward_token(&mut self, tok: u32, pos: usize) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let ff = self.cfg.ff_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut h = vec![0.0f32; d];
        self.ckpt.read_embed_row_f32(tok as usize, &mut h).unwrap();
        let attn_scale = 1.0 / (hd as f32).sqrt();

        for il in 0..self.cfg.n_layers {
            let xn = rms_norm(&h, Some(&self.norms[&format!("blk.{il}.attn_norm.weight")]), self.cfg.rms_norm_eps);
            let mut q = matvec(&self.mats[&format!("blk.{il}.attn_q.weight")], q_dim, d, &xn);
            let mut k = matvec(&self.mats[&format!("blk.{il}.attn_k.weight")], kv_dim, d, &xn);
            let v = matvec(&self.mats[&format!("blk.{il}.attn_v.weight")], kv_dim, d, &xn);

            let qnw = &self.norms[&format!("blk.{il}.attn_q_norm.weight")];
            let knw = &self.norms[&format!("blk.{il}.attn_k_norm.weight")];
            for head in 0..nh {
                let s = &mut q[head * hd..(head + 1) * hd];
                let normed = rms_norm(s, Some(qnw), self.cfg.rms_norm_eps);
                s.copy_from_slice(&normed);
            }
            for head in 0..nkv {
                let s = &mut k[head * hd..(head + 1) * hd];
                let normed = rms_norm(s, Some(knw), self.cfg.rms_norm_eps);
                s.copy_from_slice(&normed);
            }
            apply_rope_neox(&mut q, hd, pos, self.cfg.rope_theta);
            apply_rope_neox(&mut k, hd, pos, self.cfg.rope_theta);
            self.k_cache[il].push(k);
            self.v_cache[il].push(v);

            let mut attn_out = vec![0.0f32; q_dim];
            let gqa = nh / nkv;
            for head in 0..nh {
                let kvh = head / gqa;
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = Vec::with_capacity(pos + 1);
                let mut max_s = f32::NEG_INFINITY;
                for k_row in self.k_cache[il].iter().take(pos + 1) {
                    let kh = &k_row[kvh * hd..(kvh + 1) * hd];
                    let dot: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                    if dot > max_s {
                        max_s = dot;
                    }
                    scores.push(dot);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let out_h = &mut attn_out[head * hd..(head + 1) * hd];
                for (t, &s) in scores.iter().enumerate() {
                    let p = s / sum_e;
                    let vh = &self.v_cache[il][t][kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd {
                        out_h[j] += p * vh[j];
                    }
                }
            }
            let o = matvec(&self.mats[&format!("blk.{il}.attn_output.weight")], d, q_dim, &attn_out);
            for i in 0..d {
                h[i] += o[i];
            }

            let fn_in = rms_norm(&h, Some(&self.norms[&format!("blk.{il}.ffn_norm.weight")]), self.cfg.rms_norm_eps);
            let fg = matvec(&self.mats[&format!("blk.{il}.ffn_gate.weight")], ff, d, &fn_in);
            let fu = matvec(&self.mats[&format!("blk.{il}.ffn_up.weight")], ff, d, &fn_in);
            let mut fmid = vec![0.0f32; ff];
            for i in 0..ff {
                let silu = fg[i] / (1.0 + (-fg[i]).exp());
                fmid[i] = silu * fu[i];
            }
            let fd = matvec(&self.mats[&format!("blk.{il}.ffn_down.weight")], d, ff, &fmid);
            for i in 0..d {
                h[i] += fd[i];
            }
        }

        let hn = rms_norm(&h, Some(&self.norms["output_norm.weight"]), self.cfg.rms_norm_eps);
        matvec(&self.mats["output.weight"], self.cfg.vocab_size, d, &hn)
    }
}

#[test]
fn qwen3_exl3_matches_cpu_reference_padded_lpack_and_tied_embeds() {
    let _guard = ENV_LOCK.lock().unwrap();
    let dev = Device::system_default().unwrap();
    let toks = [5u32, 31, 97, 180, 249, 319, 14, 73];

    // 1. Untied HAD128_IQ2_XXS + padded FFN (320 -> 384/512) + padded EXL3 K3 lm_head:
    //    test both LOOPY_NO_PACK=1, zero-copy .lpack, and batched prefill vs single-step!
    {
        let dir = build_mini_qwen3_exl3_checkpoint("untied_padded", 320, Qwen3EmbedMode::UntiedHad128);
        let pack_dir = dir.join("packs");
        std::fs::create_dir_all(&pack_dir).unwrap();
        let ckpt = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
        let mut cpu = CpuExl3Qwen3::from_ckpt(ckpt.clone());
        let cpu_ref: Vec<(u32, f32)> = toks
            .iter()
            .enumerate()
            .map(|(pos, &t)| greedy_argmax_val(&cpu.forward_token(t, pos)))
            .collect();

        std::env::set_var("LOOPY_NO_PACK", "1");
        std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");
        let mut eng_np = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
        assert!(!eng_np.packed_weights());
        for (pos, &tok) in toks.iter().enumerate() {
            let (gt, gv) = eng_np.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            let (ct, cv) = cpu_ref[pos];
            assert!(gt[0] < 320, "qwen3 padded lm_head row leaked: {}", gt[0]);
            assert_eq!(gt[0], ct, "qwen3 nopack pos={pos}: gpu_tok={} != cpu_tok={ct}", gt[0]);
            assert!((gv[0] - cv).abs() < 0.03, "qwen3 nopack pos={pos}: gpu={} vs cpu={cv}", gv[0]);
        }

        std::env::remove_var("LOOPY_NO_PACK");
        std::env::set_var("LOOPY_PACK_DIR", &pack_dir);
        let pack_path = pack_dir.join(format!("{}.lpack", LoopyPack::fingerprint_hex(&ckpt.fingerprint())));
        LoopyPack::build_exl3_to_path_low_memory(&ckpt, &pack_path, &|_, _| true).unwrap();

        let mut eng_pk = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt.clone(), test_opts(), &[]).unwrap();
        assert!(eng_pk.packed_weights());
        let mut last = 0u32;
        for (pos, &tok) in toks.iter().enumerate() {
            let (gt, gv) = eng_pk.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            let (ct, cv) = cpu_ref[pos];
            assert_eq!(gt[0], ct, "qwen3 lpack pos={pos}: gpu_tok={} != cpu_tok={ct}", gt[0]);
            assert!((gv[0] - cv).abs() < 0.03, "qwen3 lpack pos={pos}: gpu={} vs cpu={cv}", gv[0]);
            last = gt[0];
        }
        let mut seq_single = vec![last];
        for _ in 0..7 {
            last = eng_pk.forward_slot(0, &[last], GlimmerHeadMode::All).unwrap().0[0];
            seq_single.push(last);
        }
        let mut eng_batch = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt, test_opts(), &[]).unwrap();
        let (seq_batch, _) = eng_batch.bench_target(&toks, 8, &[]).unwrap();
        assert_eq!(seq_batch, seq_single, "qwen3 EXL3 batched prefill diverged from single-step decode");

        std::env::remove_var("LOOPY_PACK_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Tied EXL3 K4 embed_tokens (unpadded ff=512, .lpack) + Tied Raw BF16 embed_tokens
    for (tag, mode) in [
        ("tied_exl3_k4", Qwen3EmbedMode::TiedExl3K4),
        ("tied_raw_bf16", Qwen3EmbedMode::TiedRawBf16),
    ] {
        let dir = build_mini_qwen3_exl3_checkpoint(tag, 512, mode);
        let pack_dir = dir.join("packs");
        std::fs::create_dir_all(&pack_dir).unwrap();
        let ckpt = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
        let mut cpu = CpuExl3Qwen3::from_ckpt(ckpt.clone());
        let cpu_ref: Vec<(u32, f32)> = toks
            .iter()
            .enumerate()
            .map(|(pos, &t)| greedy_argmax_val(&cpu.forward_token(t, pos)))
            .collect();

        std::env::remove_var("LOOPY_NO_PACK");
        std::env::set_var("LOOPY_PACK_DIR", &pack_dir);
        let pack_path = pack_dir.join(format!("{}.lpack", LoopyPack::fingerprint_hex(&ckpt.fingerprint())));
        LoopyPack::build_exl3_to_path_low_memory(&ckpt, &pack_path, &|_, _| true).unwrap();

        let mut eng = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt, test_opts(), &[]).unwrap();
        assert!(eng.packed_weights());
        for (pos, &tok) in toks.iter().enumerate() {
            let (gt, gv) = eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            let (ct, cv) = cpu_ref[pos];
            assert_eq!(gt[0], ct, "qwen3 {tag} pos={pos}: gpu_tok={} != cpu_tok={ct}", gt[0]);
            assert!((gv[0] - cv).abs() < 0.03, "qwen3 {tag} pos={pos}: gpu={} vs cpu={cv}", gv[0]);
        }

        std::env::remove_var("LOOPY_PACK_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
