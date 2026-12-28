#![cfg(target_os = "macos")]
//! Tied-embedding `.lpack` tests and Qwen3-4B / Qwen3-1.7B Metal + NAX + 2L DFlash-2 tests.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use loopy_core::{
    detect_architecture, generate_greedy_dflash2, greedy_argmax, CpuDFlash2Drafter,
    CpuGlimmerModel, GlimmerActQuant, GlimmerConfig, ModelArch,
};
use loopy_engine::{
    prebuild_glimmer_head_1b, Device, GlimmerHeadMode, GlimmerMetalOptions, GlimmerWeights,
    MetalGlimmerEngine,
};
use loopy_gguf::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, quantize_row_q4_k, GgmlType, GgufArray,
    GgufBuilder, GgufFile, LoopyPack, MiniDFlash2Spec, MiniGlimmerSpec,
};
use loopy_metal::glimmer_ops::{GlimmerOps, GlmPostNormResParams};
use loopy_metal::{BufferView, CommandBatch, PipelineCache};

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct PackEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev_dir: Option<std::ffi::OsString>,
    prev_no_pack: Option<std::ffi::OsString>,
    prev_head_2s: Option<std::ffi::OsString>,
}

impl PackEnvGuard {
    fn new(pack_dir: Option<&std::path::Path>, no_pack: bool) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_dir = std::env::var_os("LOOPY_PACK_DIR");
        let prev_no_pack = std::env::var_os("LOOPY_NO_PACK");
        let prev_head_2s = std::env::var_os("LOOPY_GLIMMER_HEAD_2STAGE");
        match pack_dir {
            Some(p) => std::env::set_var("LOOPY_PACK_DIR", p),
            None => std::env::remove_var("LOOPY_PACK_DIR"),
        }
        if no_pack {
            std::env::set_var("LOOPY_NO_PACK", "1");
        } else {
            std::env::remove_var("LOOPY_NO_PACK");
        }
        Self {
            _lock: lock,
            prev_dir,
            prev_no_pack,
            prev_head_2s,
        }
    }
}

impl Drop for PackEnvGuard {
    fn drop(&mut self) {
        match self.prev_dir.take() {
            Some(v) => std::env::set_var("LOOPY_PACK_DIR", v),
            None => std::env::remove_var("LOOPY_PACK_DIR"),
        }
        match self.prev_no_pack.take() {
            Some(v) => std::env::set_var("LOOPY_NO_PACK", v),
            None => std::env::remove_var("LOOPY_NO_PACK"),
        }
        match self.prev_head_2s.take() {
            Some(v) => std::env::set_var("LOOPY_GLIMMER_HEAD_2STAGE", v),
            None => std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE"),
        }
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loopy_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_q4k_matrix(rng: &mut u64, cols: usize, rows: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * (cols / 256) * 144);
    let mut row = vec![0.0f32; cols];
    for _ in 0..rows {
        for v in &mut row {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*rng >> 40) as f32) / ((1u32 << 24) as f32);
            *v = (u * 2.0 - 1.0) * scale;
        }
        out.extend_from_slice(&quantize_row_q4_k(&row).unwrap());
    }
    out
}

fn make_norm(rng: &mut u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*rng >> 40) as f32) / ((1u32 << 24) as f32);
            1.0 + (u * 2.0 - 1.0) * 0.15
        })
        .collect()
}

/// Builds a tied-embedding `muse-glimmer` GGUF (`output.weight` omitted, `token_embd.weight` tied).
fn build_tied_glimmer_gguf(hidden_size: usize, ff_dim: usize, vocab_size: usize, seed: u64) -> Vec<u8> {
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let n_layers = 4usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "muse-glimmer")
        .kv_str("general.name", "Synthetic-Tied-Glimmer")
        .kv_u32("muse-glimmer.block_count", n_layers as u32)
        .kv_u32("muse-glimmer.context_length", 512)
        .kv_u32("muse-glimmer.embedding_length", hidden_size as u32)
        .kv_u32("muse-glimmer.feed_forward_length", ff_dim as u32)
        .kv_u32("muse-glimmer.attention.head_count", n_heads as u32)
        .kv_u32("muse-glimmer.attention.head_count_kv", n_kv_heads as u32)
        .kv_u32("muse-glimmer.attention.key_length", head_dim as u32)
        .kv_u32("muse-glimmer.attention.value_length", head_dim as u32)
        .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .kv_u32("muse-glimmer.attention.sliding_window", 64)
        .kv_array(
            "muse-glimmer.attention.sliding_window_pattern",
            GgufArray::Bool(vec![true, true, true, false]),
        )
        .kv_f32("muse-glimmer.rope.freq_base", 500_000.0)
        .kv_f32("muse-glimmer.rope.freq_base_swa", 500_000.0)
        .kv_f32("muse-glimmer.logit_scale", 1.0)
        .kv_f32("muse-glimmer.final_logit_softcapping", 20.0);

    b.add_raw_tensor(
        "token_embd.weight",
        &[hidden_size as u64, vocab_size as u64],
        GgmlType::Q4_K,
        make_q4k_matrix(&mut rng, hidden_size, vocab_size, 0.25),
    );
    b.add_f32_tensor("output_norm.weight", &[hidden_size as u64], &make_norm(&mut rng, hidden_size));

    for il in 0..n_layers {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        b.add_f32_tensor(n("attn_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_f32_tensor(n("post_attention_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_f32_tensor(n("ffn_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_f32_tensor(n("post_ffw_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_f32_tensor(n("attn_q_norm"), &[head_dim as u64], &make_norm(&mut rng, head_dim));
        b.add_f32_tensor(n("attn_k_norm"), &[head_dim as u64], &make_norm(&mut rng, head_dim));
        b.add_raw_tensor(n("attn_q"), &[hidden_size as u64, q_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, q_dim, 0.12));
        b.add_raw_tensor(n("attn_k"), &[hidden_size as u64, kv_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, kv_dim, 0.12));
        b.add_raw_tensor(n("attn_v"), &[hidden_size as u64, kv_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, kv_dim, 0.12));
        b.add_raw_tensor(n("attn_gate"), &[hidden_size as u64, q_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, q_dim, 0.12));
        b.add_raw_tensor(n("attn_output"), &[q_dim as u64, hidden_size as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, q_dim, hidden_size, 0.12));
        b.add_raw_tensor(n("ffn_gate"), &[hidden_size as u64, ff_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, ff_dim, 0.12));
        b.add_raw_tensor(n("ffn_up"), &[hidden_size as u64, ff_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, ff_dim, 0.12));
        b.add_raw_tensor(n("ffn_down"), &[ff_dim as u64, hidden_size as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, ff_dim, hidden_size, 0.12));
    }
    b.build()
}

/// Builds a synthetic `qwen3` GGUF with `head_dim = 128`, QK-norm, NeoX RoPE, ungated attention,
/// no post-norms, and tied embeddings.
#[allow(clippy::too_many_arguments)]
fn build_synthetic_qwen3_gguf(
    n_layers: usize,
    hidden_size: usize,
    ff_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    seed: u64,
) -> Vec<u8> {
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen3")
        .kv_str("general.name", "Synthetic-Qwen3")
        .kv_u32("qwen3.block_count", n_layers as u32)
        .kv_u32("qwen3.context_length", 40_960)
        .kv_u32("qwen3.embedding_length", hidden_size as u32)
        .kv_u32("qwen3.feed_forward_length", ff_dim as u32)
        .kv_u32("qwen3.attention.head_count", n_heads as u32)
        .kv_u32("qwen3.attention.head_count_kv", n_kv_heads as u32)
        .kv_u32("qwen3.attention.key_length", head_dim as u32)
        .kv_u32("qwen3.attention.value_length", head_dim as u32)
        .kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("qwen3.rope.freq_base", 1_000_000.0);

    b.add_raw_tensor(
        "token_embd.weight",
        &[hidden_size as u64, vocab_size as u64],
        GgmlType::Q4_K,
        make_q4k_matrix(&mut rng, hidden_size, vocab_size, 0.25),
    );
    b.add_f32_tensor("output_norm.weight", &[hidden_size as u64], &make_norm(&mut rng, hidden_size));

    for il in 0..n_layers {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        b.add_f32_tensor(n("attn_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_f32_tensor(n("attn_q_norm"), &[head_dim as u64], &make_norm(&mut rng, head_dim));
        b.add_f32_tensor(n("attn_k_norm"), &[head_dim as u64], &make_norm(&mut rng, head_dim));
        b.add_f32_tensor(n("ffn_norm"), &[hidden_size as u64], &make_norm(&mut rng, hidden_size));
        b.add_raw_tensor(n("attn_q"), &[hidden_size as u64, q_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, q_dim, 0.12));
        b.add_raw_tensor(n("attn_k"), &[hidden_size as u64, kv_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, kv_dim, 0.12));
        b.add_raw_tensor(n("attn_v"), &[hidden_size as u64, kv_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, kv_dim, 0.12));
        b.add_raw_tensor(n("attn_output"), &[q_dim as u64, hidden_size as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, q_dim, hidden_size, 0.12));
        b.add_raw_tensor(n("ffn_gate"), &[hidden_size as u64, ff_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, ff_dim, 0.12));
        b.add_raw_tensor(n("ffn_up"), &[hidden_size as u64, ff_dim as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, hidden_size, ff_dim, 0.12));
        b.add_raw_tensor(n("ffn_down"), &[ff_dim as u64, hidden_size as u64], GgmlType::Q4_K, make_q4k_matrix(&mut rng, ff_dim, hidden_size, 0.12));
    }
    b.build()
}

/// Probes whether the linked `loopy-metal` shader implements the Qwen3 `GlimmerOps` contract
/// (`eps < 0.0` plain residual add, `gate_stride == 0` ungated attention, `_pad0 == 2` NeoX RoPE).
fn metal_supports_qwen3_ops(dev: &Device) -> bool {
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache);
    let x = dev.alloc_shared_init(&[1.0f32, 2.0, 3.0, 4.0], Some("q3_probe_x")).unwrap();
    let y = dev.alloc_shared_init(&[10.0f32, 20.0, 30.0, 40.0], Some("q3_probe_y")).unwrap();
    let cmd = CommandBatch::begin(dev, None, Some("q3_probe")).unwrap();
    ops.post_norm_res(
        &cmd,
        &BufferView { buffer: x.clone(), offset: 0, len: x.len() },
        &BufferView { buffer: y.clone(), offset: 0, len: y.len() },
        &BufferView { buffer: y.clone(), offset: 0, len: y.len() },
        GlmPostNormResParams {
            n_tok: 1,
            d: 4,
            x_stride: 4,
            y_stride: 4,
            eps: -1.0,
            ..Default::default()
        },
    )
    .unwrap();
    cmd.commit_and_wait().unwrap();
    let out: &[f32] = unsafe { x.as_slice::<f32>() };
    (out[0] - 11.0).abs() < 1e-4
        && (out[1] - 22.0).abs() < 1e-4
        && (out[2] - 33.0).abs() < 1e-4
        && (out[3] - 44.0).abs() < 1e-4
}

#[test]
fn tied_embedding_lpack_build_load_and_exact_parity_vs_gguf() {
    let dir = temp_dir("tied_lpack");
    let _env = PackEnvGuard::new(Some(&dir), false);
    let dev = Device::system_default().expect("Metal device");

    // 1. Tied-embedding model (`output.weight` absent) with lean `.lpack` (excluding `token_embd.weight`)
    let full_path = dir.join("tied_full.gguf");
    let slim_path = dir.join("tied_slim.gguf");
    std::fs::write(&full_path, build_tied_glimmer_gguf(512, 512, 320, 77)).unwrap();

    let gguf_full = Arc::new(GgufFile::open(&full_path).unwrap());
    assert!(gguf_full.tensor("output.weight").is_none());
    let fp = LoopyPack::effective_fingerprint(&gguf_full);
    let fp_hex = LoopyPack::fingerprint_hex(&fp);
    let pack_path = dir.join(format!("{fp_hex}.lpack"));

    // Reference generation directly from full GGUF (no pack).
    std::env::set_var("LOOPY_NO_PACK", "1");
    let prompt = vec![1u32, 7, 13, 29, 42, 65, 88, 101];
    let opts_gpu = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: false,
        kv_q8: false,
        ..Default::default()
    };
    let mut eng_ref = MetalGlimmerEngine::load(dev.clone(), gguf_full.clone(), opts_gpu.clone(), &[]).unwrap();
    let (ref_toks, _) = eng_ref.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();

    // Reference with 2-stage 1-bit head enabled (same shortlist as disk refine).
    std::env::set_var("LOOPY_GLIMMER_HEAD_2STAGE", "1");
    let mut eng_ref_2s = MetalGlimmerEngine::load(dev.clone(), gguf_full.clone(), opts_gpu.clone(), &[]).unwrap();
    let (ref_2s_toks, _) = eng_ref_2s.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");
    std::env::remove_var("LOOPY_NO_PACK");

    // Build lean `.lpack` omitting `token_embd.weight`, prebuild `.head1b`, write `.slim.gguf`.
    let exclude: HashSet<&str> = ["token_embd.weight", "output.weight"].into_iter().collect();
    LoopyPack::build_to_path_low_memory_excluding(&gguf_full, &pack_path, &exclude, &|_, _| true).unwrap();
    prebuild_glimmer_head_1b(&gguf_full, &dir, fp).unwrap();
    assert!(dir.join(format!("{fp_hex}.head1b")).exists());
    gguf_full.write_slim(&slim_path, &["token_embd.weight", "output.weight"], &fp_hex).unwrap();

    let gguf_slim = Arc::new(GgufFile::open(&slim_path).unwrap());

    // 1a. Tied `.lpack` + `head_disk_refine = false`: zero-copy `gguf.raw_bytes()` fallback!
    let mut eng_pack_gpu = MetalGlimmerEngine::load(dev.clone(), gguf_slim.clone(), opts_gpu.clone(), &[]).unwrap();
    assert!(eng_pack_gpu.packed_weights());
    assert!(!eng_pack_gpu.head_disk_refine_enabled());
    let embd_size = gguf_slim.tensor("token_embd.weight").unwrap().byte_size;
    assert!(
        eng_pack_gpu.device_bytes().unwrap() >= embd_size as u64,
        "tied GPU bytes must account for fallback-mapped token_embd.weight"
    );
    let (pack_gpu_toks, _) = eng_pack_gpu.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();
    assert_eq!(pack_gpu_toks, ref_toks, "tied lean .lpack (GPU head) diverged from full GGUF!");

    // 1b. Tied `.lpack` + `head_disk_refine = true`: prebuilt `.head1b` + disk refine!
    let opts_disk = GlimmerMetalOptions {
        head_disk_refine: true,
        ..opts_gpu.clone()
    };
    let mut eng_pack_disk = MetalGlimmerEngine::load(dev.clone(), gguf_slim.clone(), opts_disk, &[]).unwrap();
    assert!(eng_pack_disk.packed_weights());
    assert!(eng_pack_disk.head_disk_refine_enabled());
    let (pack_disk_toks, _) = eng_pack_disk.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();
    assert_eq!(pack_disk_toks, ref_2s_toks, "tied lean .lpack (disk head) diverged from 2-stage GGUF!");

    // 2. Small untied model with lean `.lpack` (excluding `output.weight`) + `head_disk_refine = false`!
    let untied_full = dir.join("untied_full.gguf");
    let untied_slim = dir.join("untied_slim.gguf");
    let spec = MiniGlimmerSpec {
        hidden_size: 512,
        ff_dim: 512,
        ..Default::default()
    };
    std::fs::write(&untied_full, build_mini_glimmer_gguf(&spec)).unwrap();
    let ug_full = Arc::new(GgufFile::open(&untied_full).unwrap());
    let ufp = LoopyPack::effective_fingerprint(&ug_full);
    let ufp_hex = LoopyPack::fingerprint_hex(&ufp);
    let upack = dir.join(format!("{ufp_hex}.lpack"));

    std::env::set_var("LOOPY_NO_PACK", "1");
    let mut uref = MetalGlimmerEngine::load(dev.clone(), ug_full.clone(), opts_gpu.clone(), &[]).unwrap();
    let (uref_toks, _) = uref.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();
    std::env::remove_var("LOOPY_NO_PACK");

    LoopyPack::build_to_path_low_memory_excluding(&ug_full, &upack, &exclude, &|_, _| true).unwrap();
    ug_full.write_slim(&untied_slim, &["token_embd.weight", "output.weight"], &ufp_hex).unwrap();
    let ug_slim = Arc::new(GgufFile::open(&untied_slim).unwrap());
    let mut upack_eng = MetalGlimmerEngine::load(dev, ug_slim, opts_gpu, &[]).unwrap();
    assert!(upack_eng.packed_weights());
    assert!(!upack_eng.head_disk_refine_enabled());
    let (upack_toks, _) = upack_eng.generate_greedy(&prompt, 12, &[], |_| {}).unwrap();
    assert_eq!(upack_toks, uref_toks, "untied lean .lpack (head_disk_refine=false) diverged from full GGUF!");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen3_4b_and_1_7b_metal_nax_and_2l_dflash2_parity() {
    let dir = temp_dir("qwen3_metal");
    let _env = PackEnvGuard::new(Some(&dir), false);
    let dev = Device::system_default().expect("Metal device");
    let has_qwen3_metal = metal_supports_qwen3_ops(&dev);
    if std::env::var("LOOPY_REQUIRE_QWEN3_METAL").as_deref() == Ok("1") {
        assert!(has_qwen3_metal, "LOOPY_REQUIRE_QWEN3_METAL=1 set but loopy-metal lacks Qwen3 ops");
    }

    // Exercise BOTH Qwen3-4B (GQA-4, hd=128) and Qwen3-1.7B (GQA-2, hd=128) topologies
    // with tied embeddings, Q4qIlv4Pair `.lpack`, and a 2L DFlash-2 drafter!
    // Seeds 315 (min top1-top2 rollout gap = 0.201) and 412 (min gap = 0.159) avoid
    // synthetic `< 0.05` greedy near-ties under FP16 Metal 4 NAX vs FP32 GEMV rounding.
    for (tag, n_heads, n_kv_heads, seed) in [
        ("qwen3_4b_gqa4", 8usize, 2usize, 315u64),
        ("qwen3_1_7b_gqa2", 4usize, 2usize, 412u64),
    ] {
        let n_layers = 4usize;
        let hidden_size = 512usize;
        let ff_dim = 1024usize;
        let head_dim = 128usize;
        let vocab_size = 320usize;

        let target_path = dir.join(format!("{tag}.gguf"));
        let draft_path = dir.join(format!("{tag}_dflash2.gguf"));
        std::fs::write(
            &target_path,
            build_synthetic_qwen3_gguf(
                n_layers,
                hidden_size,
                ff_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                seed,
            ),
        )
        .unwrap();

        let dspec = MiniDFlash2Spec {
            n_layers: 2,
            hidden_size,
            ff_dim: 1024,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            target_layers: vec![0, 1, 2, 3],
            block_size: 16,
            selector_rank: 64,
            vocab_size,
            sliding_window: 0,
            ..Default::default()
        };
        std::fs::write(&draft_path, build_mini_dflash2_gguf(&dspec)).unwrap();

        let gguf = Arc::new(GgufFile::open(&target_path).unwrap());
        let dgguf = Arc::new(GgufFile::open(&draft_path).unwrap());
        assert_eq!(detect_architecture(&gguf).unwrap(), ModelArch::Glimmer);
        let cfg = GlimmerConfig::from_gguf(&gguf).unwrap();
        assert!(cfg.is_qwen3());
        assert_eq!(cfg.gqa_group(), n_heads / n_kv_heads);

        // Build lean `.lpack` (excluding tied `token_embd.weight`) and verify weights load cleanly.
        let fp = LoopyPack::effective_fingerprint(&gguf);
        let fp_hex = LoopyPack::fingerprint_hex(&fp);
        let pack_path = dir.join(format!("{fp_hex}.lpack"));
        let excl: HashSet<&str> = ["token_embd.weight", "output.weight"].into_iter().collect();
        LoopyPack::build_to_path_low_memory_excluding(&gguf, &pack_path, &excl, &|_, _| true).unwrap();
        assert!(GlimmerWeights::estimate_all_resident_gpu_bytes(&gguf, false) > 0);

        let prompt: Vec<u32> = (0..32).map(|i| ((i * 17 + 5) % (vocab_size - 8)) as u32).collect();
        let cpu = CpuGlimmerModel::from_gguf_with(gguf.clone(), GlimmerActQuant::None).unwrap();
        let cpu_dfl = CpuDFlash2Drafter::from_gguf(dgguf.clone(), gguf.clone()).unwrap();

        if !has_qwen3_metal {
            // Standalone branch before 3-way merge with `@gqa-flash-metal`:
            // verify engine & drafter construction + CPU Qwen3 + 2L DFlash-2 parity.
            let eng = MetalGlimmerEngine::load_with_drafter(
                dev.clone(),
                gguf.clone(),
                dgguf.clone(),
                GlimmerMetalOptions {
                    ctx_len: 256,
                    max_tok: 64,
                    head_disk_refine: false,
                    kv_q8: false,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(eng.packed_weights());
            assert_eq!(eng.config().gqa_group(), n_heads / n_kv_heads);
            let mut st_p = cpu.new_state();
            let plain = cpu.generate_greedy(&prompt[..8], 8, &[], &mut st_p).unwrap();
            let (spec, _) =
                generate_greedy_dflash2(&cpu, &cpu_dfl, &prompt[..8], 8, &[], 15).unwrap();
            assert_eq!(spec, plain, "{tag}: CPU 2L DFlash-2 diverged");
            eprintln!("[qwen3_metal_tests] {tag}: weights/lpack/CPU+2L-DFlash2 OK (awaiting merged loopy-metal Qwen3 shaders for GPU parity)");
            continue;
        }

        // Full Metal GPU parity (FP16 KV, Q8 KV, T=16/T=32 prefill/NAX, and 2L DFlash-2 greedy parity)!
        std::env::set_var("LOOPY_REF_KV_F16", "1");
        let mut cpu_st = cpu.new_state();
        let mut cpu_toks = Vec::with_capacity(16);
        let mut cpu_max_vals = Vec::with_capacity(16);
        for (pos, &tok) in prompt[..16].iter().enumerate() {
            let out = cpu.forward_token(tok, pos, &mut cpu_st).unwrap();
            let top = greedy_argmax(&out.logits);
            cpu_toks.push(top);
            cpu_max_vals.push(out.logits[top as usize]);
        }

        for kv_q8 in [false, true] {
            let opts = GlimmerMetalOptions {
                ctx_len: 256,
                max_tok: 64,
                head_disk_refine: false,
                kv_q8,
                kv_q8_hybrid: false,
                ..Default::default()
            };
            let mut eng = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
            assert!(eng.packed_weights());

            // T=16 prefill / NAX pass vs CPU reference (`CpuGlimmerModel` uses FP16 KV and Qwen3
            // has no logit softcap, so INT8 KV adds ~0.10-0.16 noise on ~8.0 logits).
            let (gpu_toks, gpu_vals) = eng.forward_slot(0, &prompt[..16], GlimmerHeadMode::All).unwrap();
            let matches = gpu_toks.iter().zip(&cpu_toks).filter(|(a, b)| a == b).count();
            let max_diff = gpu_vals
                .iter()
                .zip(&cpu_max_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let (tol, min_matches) = if kv_q8 { (0.25, 13) } else { (0.03, 15) };
            assert!(
                max_diff < tol && matches >= min_matches,
                "{tag} kv_q8={kv_q8}: T=16 Metal vs CPU ref failed (matches={matches}/16, max_diff={max_diff})"
            );

            // T=32 prefill + greedy decode vs 2L DFlash-2 speculative greedy parity!
            eng.reset().unwrap();
            let (plain_gen, _) = eng.generate_greedy(&prompt, 16, &[], |_| {}).unwrap();

            let mut eng_dfl = MetalGlimmerEngine::load_with_drafter(
                dev.clone(),
                gguf.clone(),
                dgguf.clone(),
                opts,
            )
            .unwrap();
            let max_d = eng_dfl.max_draft();
            let (spec_gen, _) = eng_dfl
                .generate_dflash2(&prompt, 16, &[], max_d, 0.0, |_| {})
                .unwrap();
            assert_eq!(
                spec_gen, plain_gen,
                "{tag} kv_q8={kv_q8}: 2L DFlash-2 greedy diverged from plain Metal!"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
