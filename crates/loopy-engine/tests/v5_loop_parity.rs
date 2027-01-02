#![cfg(any(target_os = "macos", target_os = "ios"))]

//! Exact `scripts/muse_distill/loop_arch.py` <-> Rust Metal `MetalGlimmerEngine` parity proof
//! across T0 (KV-Express), T1 (R=1), T2 (R=2), T3 (R=3), Ouro Gate0/Gate1, TinyPRMValueHead,
//! Q8_0 LoRA (`r=32` coalesced AND `r=24` flat-indexed), DFlash-2 tree verify (`mode=2`),
//! `EffortMode` + `ThermalGovernorPolicy` clamping, and EXL3 auto-detection.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use half::f16;
use loopy_core::GlimmerActQuant;
use loopy_engine::{
    GlimmerHeadMode, GlimmerMetalOptions, GlimmerNax, LoopEffortMode, LoopTierOverride,
    MetalGlimmerEngine,
};
use loopy_gguf::{
    Exl3Checkpoint, Exl3Rate, GgmlType, GgufArray, GgufBuilder, GgufFile, EXL3_MUL1_MULT,
    LOOP_SIDECAR_FILENAME,
};
use loopy_metal::MetalDevice;
use serde::Deserialize;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Deterministic XorShift64 PRNG matching our Python reference generator bit-for-bit.
struct DetRng(u64);
impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn quant_f16_vec(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut raw = Vec::with_capacity(vals.len() * 2);
    let mut f32_exact = Vec::with_capacity(vals.len());
    for &v in vals {
        let h = f16::from_f32(v);
        raw.extend_from_slice(&h.to_le_bytes());
        f32_exact.push(h.to_f32());
    }
    (raw, f32_exact)
}

#[derive(Deserialize)]
struct PyParityOutput {
    t0_logits: Vec<Vec<f32>>,
    t1_logits: Vec<Vec<f32>>,
    t2_logits: Vec<Vec<f32>>,
    t3_logits: Vec<Vec<f32>>,
    gate0_logits: Vec<f32>,
    gate1_logits: Vec<Vec<f32>>,
    prm_logits: Vec<f32>,
    prm_probs: Vec<f32>,
    h_coda_r1: Vec<Vec<f32>>,
    h_coda_r2: Vec<Vec<f32>>,
}

/// Builds a compact exact-F16 Qwen3 GGUF (`n_layers=6`, `d=128`, `ff=256`, `4Q/2KV`, `hd=32`,
/// `vocab=64`) and writes all exact F16-quantized weights as JSON so Python + `loop_arch.py`
/// can export `loop_sidecar.safetensors` using `loop_arch.py::quantize_q8_0_pure` &
/// `write_safetensors_pure` and compute exact reference logits for T0, T1, T2, T3!
fn build_qwen3_f16_gguf_and_weights(
    dir: &Path,
    seed: u64,
) -> (Vec<u8>, PathBuf) {
    let n_layers = 6usize;
    let d = 128usize;
    let ff = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let hd = 32usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let vocab = 64usize;
    let eps = 1e-6f32;
    let rope_theta = 1_000_000.0f32;

    let mut rng = DetRng::new(seed);
    let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen3")
        .kv_str("general.name", "muse-v5-parity-qwen3")
        .kv_u32("qwen3.block_count", n_layers as u32)
        .kv_u32("qwen3.context_length", 1024)
        .kv_u32("qwen3.embedding_length", d as u32)
        .kv_u32("qwen3.feed_forward_length", ff as u32)
        .kv_u32("qwen3.attention.head_count", n_heads as u32)
        .kv_u32("qwen3.attention.head_count_kv", n_kv_heads as u32)
        .kv_u32("qwen3.attention.key_length", hd as u32)
        .kv_u32("qwen3.attention.value_length", hd as u32)
        .kv_f32("qwen3.attention.layer_norm_rms_epsilon", eps)
        .kv_f32("qwen3.rope.freq_base", rope_theta)
        .kv_u32("qwen3.rope.dimension_count", hd as u32)
        .kv_u32("qwen3.vocab_size", vocab as u32)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(toks))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(Vec::new()))
        .kv_u32("tokenizer.ggml.bos_token_id", 0)
        .kv_u32("tokenizer.ggml.eos_token_id", 1);

    let make_mat = |rng: &mut DetRng, rows: usize, cols: usize, scale: f32| -> (Vec<u8>, Vec<f32>) {
        let v: Vec<f32> = (0..rows * cols).map(|_| rng.sym(scale)).collect();
        quant_f16_vec(&v)
    };
    let make_norm = |rng: &mut DetRng, len: usize| -> (Vec<u8>, Vec<f32>) {
        let v: Vec<f32> = (0..len).map(|_| 1.0 + rng.sym(0.1)).collect();
        let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        (raw, v)
    };

    let (emb_raw, emb_f32) = make_mat(&mut rng, vocab, d, 0.35);
    b.add_raw_tensor("token_embd.weight", &[d as u64, vocab as u64], GgmlType::F16, emb_raw);
    let (lm_raw, lm_f32) = make_mat(&mut rng, vocab, d, 0.25);
    b.add_raw_tensor("output.weight", &[d as u64, vocab as u64], GgmlType::F16, lm_raw);
    let (on_raw, on_f32) = make_norm(&mut rng, d);
    b.add_raw_tensor("output_norm.weight", &[d as u64], GgmlType::F32, on_raw);

    let mut layers_json = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let (an_raw, an_f32) = make_norm(&mut rng, d);
        let (qn_raw, qn_f32) = make_norm(&mut rng, hd);
        let (kn_raw, kn_f32) = make_norm(&mut rng, hd);
        let (fn_raw, fn_f32) = make_norm(&mut rng, d);
        let (wq_raw, wq_f32) = make_mat(&mut rng, q_dim, d, 0.12);
        let (wk_raw, wk_f32) = make_mat(&mut rng, kv_dim, d, 0.12);
        let (wv_raw, wv_f32) = make_mat(&mut rng, kv_dim, d, 0.12);
        let (wo_raw, wo_f32) = make_mat(&mut rng, d, q_dim, 0.12);
        let (fg_raw, fg_f32) = make_mat(&mut rng, ff, d, 0.12);
        let (fu_raw, fu_f32) = make_mat(&mut rng, ff, d, 0.12);
        let (fd_raw, fd_f32) = make_mat(&mut rng, d, ff, 0.12);

        b.add_raw_tensor(format!("blk.{il}.attn_norm.weight"), &[d as u64], GgmlType::F32, an_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_q_norm.weight"), &[hd as u64], GgmlType::F32, qn_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_k_norm.weight"), &[hd as u64], GgmlType::F32, kn_raw);
        b.add_raw_tensor(format!("blk.{il}.ffn_norm.weight"), &[d as u64], GgmlType::F32, fn_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_q.weight"), &[d as u64, q_dim as u64], GgmlType::F16, wq_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_k.weight"), &[d as u64, kv_dim as u64], GgmlType::F16, wk_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_v.weight"), &[d as u64, kv_dim as u64], GgmlType::F16, wv_raw);
        b.add_raw_tensor(format!("blk.{il}.attn_output.weight"), &[q_dim as u64, d as u64], GgmlType::F16, wo_raw);
        b.add_raw_tensor(format!("blk.{il}.ffn_gate.weight"), &[d as u64, ff as u64], GgmlType::F16, fg_raw);
        b.add_raw_tensor(format!("blk.{il}.ffn_up.weight"), &[d as u64, ff as u64], GgmlType::F16, fu_raw);
        b.add_raw_tensor(format!("blk.{il}.ffn_down.weight"), &[ff as u64, d as u64], GgmlType::F16, fd_raw);

        layers_json.push(serde_json::json!({
            "attn_norm": an_f32,
            "q_norm": qn_f32,
            "k_norm": kn_f32,
            "ffn_norm": fn_f32,
            "wq": wq_f32,
            "wk": wk_f32,
            "wv": wv_f32,
            "wo": wo_f32,
            "ffn_gate": fg_f32,
            "ffn_up": fu_f32,
            "ffn_down": fd_f32,
        }));
    }

    let weights_json_path = dir.join("base_weights.json");
    let payload = serde_json::json!({
        "n_layers": n_layers,
        "hidden_size": d,
        "intermediate_size": ff,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
        "embed": emb_f32,
        "lm_head": lm_f32,
        "output_norm": on_f32,
        "layers": layers_json,
    });
    std::fs::write(&weights_json_path, serde_json::to_vec(&payload).unwrap()).unwrap();
    (b.build(), weights_json_path)
}

/// Runs Python importing the REAL `scripts/muse_distill/loop_arch.py` to:
/// 1. Export `loop_sidecar.safetensors` with non-zero trained Q8_0 LoRAs (`r=1,2`) and FP16 control modules
///    using `loop_arch.py::{LoopArchConfig, quantize_q8_0_pure, write_safetensors_pure}`.
/// 2. Compute exact reference logits for T0, T1, T2, T3, Ouro Gate0/Gate1, and TinyPRMValueHead
///    matching `MuseV5LoopedCausalLM` in `loop_arch.py`!
fn run_python_loop_arch_reference(
    weights_json: &Path,
    sidecar_out: &Path,
    ref_out: &Path,
    lora_preset: &str,
    tokens: &[u32],
    seed: u64,
) -> PyParityOutput {
    let script_path = repo_root().join("scripts/muse_distill/loop_arch.py");
    let tok_json = serde_json::to_string(tokens).unwrap();
    let py_code = r#"
import importlib.util, json, math, pathlib, random, struct, sys

loop_arch_path = pathlib.Path(sys.argv[1])
weights_path = pathlib.Path(sys.argv[2])
sidecar_out = pathlib.Path(sys.argv[3])
ref_out = pathlib.Path(sys.argv[4])
lora_preset = sys.argv[5]
tokens = json.loads(sys.argv[6])
seed = int(sys.argv[7])

spec = importlib.util.spec_from_file_location("loop_arch", str(loop_arch_path))
la = importlib.util.module_from_spec(spec)
sys.modules["loop_arch"] = la
spec.loader.exec_module(la)

base = json.loads(weights_path.read_text())
n_layers = base["n_layers"]
d = base["hidden_size"]
ff = base["intermediate_size"]
nh = base["num_attention_heads"]
nkv = base["num_key_value_heads"]
hd = base["head_dim"]
q_dim = nh * hd
kv_dim = nkv * hd
vocab = base["vocab_size"]
eps = float(base["rms_norm_eps"])
rope_theta = float(base["rope_theta"])

cfg = la.LoopArchConfig(
    n_layers=n_layers,
    hidden_size=d,
    intermediate_size=ff,
    num_attention_heads=nh,
    num_key_value_heads=nkv,
    head_dim=hd,
    vocab_size=vocab,
    rms_norm_eps=eps,
    topology="core_24x2",
    residual_mode="attnres",
    lora_preset=lora_preset,
    max_loops=3,
    boundary_rank=16,
    share_boundary_proj=False,
    prm_hidden_dim=16,
)
cfg.validate()
parts = cfg.layer_partitions()
core_layers = cfg.core_layer_indices()
rank = cfg.lora_rank
alpha = cfg.lora_alpha
scale = alpha / float(rank)
rb = cfg.boundary_rank
max_sources = cfg.max_loops + 1
n_adapters = cfg.max_loops - 1

rng = random.Random(seed)
def f16_round(x):
    return struct.unpack("<e", struct.pack("<e", float(x)))[0]
def f16_pack(vals):
    return b"".join(struct.pack("<e", float(x)) for x in vals)
def rand_f16(n, s):
    raw = [f16_round(rng.uniform(-s, s)) for _ in range(n)]
    return raw

tensors = []

# 1. Q8_0 LoRAs (r=1 Verifier, r=2 Critic) using loop_arch.quantize_q8_0_pure
proj_shapes = {
    "q_proj": (q_dim, d),
    "k_proj": (kv_dim, d),
    "v_proj": (kv_dim, d),
    "o_proj": (d, q_dim),
    "gate_proj": (ff, d),
    "up_proj": (ff, d),
    "down_proj": (d, ff),
}
loras_deq = {}
for lidx in core_layers:
    for proj in cfg.lora_targets:
        out_f, in_f = proj_shapes[proj]
        for ad_i in range(n_adapters):
            a_vals = [rng.uniform(-0.12, 0.12) for _ in range(rank * in_f)]
            b_vals = [rng.uniform(-0.12, 0.12) for _ in range(out_f * rank)]
            a_raw = la.quantize_q8_0_pure(a_vals)
            b_raw = la.quantize_q8_0_pure(b_vals)
            tensors.append((f"loop.lora.r{ad_i+1}.L{lidx}.{proj}.lora_A.q8_0", "U8", [len(a_raw)], a_raw))
            tensors.append((f"loop.lora.r{ad_i+1}.L{lidx}.{proj}.lora_B.q8_0", "U8", [len(b_raw)], b_raw))
            # Dequantize with loop_arch.dequantize_q8_0_pure for exact Q8_0 math parity!
            loras_deq[(ad_i + 1, lidx, proj)] = (
                la.dequantize_q8_0_pure(a_raw, rank * in_f),
                la.dequantize_q8_0_pure(b_raw, out_f * rank),
                in_f,
                out_f,
            )

# 2. CrossLoopAttnRes (non-zero trained weights)
ar_queries = [rand_f16(d, 0.15) for _ in range(max_sources)]
ar_norms = [[f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)] for _ in range(max_sources)]
ar_last_bias = [f16_round(1.2 + 0.3 * s) for s in range(max_sources)]
ar_prior_biases = [[f16_round(rng.uniform(-0.4, 0.4)) for _ in range(max_sources)] for _ in range(max_sources)]
ar_coda_r0 = [f16_round(0.0)]

tensors.append(("loop.attnres.queries", "F16", [max_sources, d], f16_pack([v for row in ar_queries for v in row])))
for s in range(max_sources):
    tensors.append((f"loop.attnres.norms.{s}.weight", "F16", [d], f16_pack(ar_norms[s])))
tensors.append(("loop.attnres.last_bias", "F16", [max_sources], f16_pack(ar_last_bias)))
tensors.append(("loop.attnres.prior_biases", "F16", [max_sources, max_sources], f16_pack([v for row in ar_prior_biases for v in row])))
tensors.append(("loop.attnres.coda_r0_gate", "F16", [1], f16_pack(ar_coda_r0)))

# 3. DiagGatedRank64Boundary (non-zero trained weights)
bd_norm_prev = [f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)]
bd_norm_pre = [f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)]
bd_gz = [rand_f16(d, 0.3) for _ in range(n_adapters)]
bd_uz = [rand_f16(d, 0.3) for _ in range(n_adapters)]
bd_bz = [[f16_round(-1.5 + rng.uniform(-0.3, 0.3)) for _ in range(d)] for _ in range(n_adapters)]
bd_gamma = [rand_f16(d, 0.25) for _ in range(n_adapters)]
bd_wdown = [rand_f16(rb * d, 0.15) for _ in range(n_adapters)]
bd_wup = [rand_f16(d * rb, 0.15) for _ in range(n_adapters)]

tensors.append(("loop.boundary.norm_prev.weight", "F16", [d], f16_pack(bd_norm_prev)))
tensors.append(("loop.boundary.norm_pre.weight", "F16", [d], f16_pack(bd_norm_pre)))
tensors.append(("loop.boundary.g_z", "F16", [n_adapters, d], f16_pack([v for r in bd_gz for v in r])))
tensors.append(("loop.boundary.u_z", "F16", [n_adapters, d], f16_pack([v for r in bd_uz for v in r])))
tensors.append(("loop.boundary.b_z", "F16", [n_adapters, d], f16_pack([v for r in bd_bz for v in r])))
tensors.append(("loop.boundary.gamma", "F16", [n_adapters, d], f16_pack([v for r in bd_gamma for v in r])))
for p_i in range(n_adapters):
    tensors.append((f"loop.boundary.w_down.{p_i}.weight", "F16", [rb, d], f16_pack(bd_wdown[p_i])))
    tensors.append((f"loop.boundary.w_up.{p_i}.weight", "F16", [d, rb], f16_pack(bd_wup[p_i])))

# 4. OuroSurvivalExitGate
ouro_norm0 = [f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)]
ouro_norm1 = [f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)]
ouro_g0_w = rand_f16(d, 0.2)
ouro_g0_b = [f16_round(-0.4)]
ouro_g1_w = [rand_f16(d, 0.2) for _ in range(n_adapters)]
ouro_g1_b = [[f16_round(0.25 - 0.5 * i)] for i in range(n_adapters)]

tensors.append(("loop.ouro.norm0.weight", "F16", [d], f16_pack(ouro_norm0)))
tensors.append(("loop.ouro.norm1.weight", "F16", [d], f16_pack(ouro_norm1)))
tensors.append(("loop.ouro.gate0.weight", "F16", [1, d], f16_pack(ouro_g0_w)))
tensors.append(("loop.ouro.gate0.bias", "F16", [1], f16_pack(ouro_g0_b)))
for i in range(n_adapters):
    tensors.append((f"loop.ouro.gate1.{i}.weight", "F16", [1, d], f16_pack(ouro_g1_w[i])))
    tensors.append((f"loop.ouro.gate1.{i}.bias", "F16", [1], f16_pack(ouro_g1_b[i])))

# 5. TinyPRMValueHead (MLP_16)
prm_mh = cfg.prm_hidden_dim
prm_norm = [f16_round(1.0 + rng.uniform(-0.1, 0.1)) for _ in range(d)]
prm_w1 = rand_f16(prm_mh * d, 0.15)
prm_b1 = rand_f16(prm_mh, 0.1)
prm_w2 = rand_f16(prm_mh, 0.2)
prm_b2 = [f16_round(0.15)]

tensors.append(("loop.prm.coda_norm.weight", "F16", [d], f16_pack(prm_norm)))
tensors.append(("loop.prm.net.0.weight", "F16", [prm_mh, d], f16_pack(prm_w1)))
tensors.append(("loop.prm.net.0.bias", "F16", [prm_mh], f16_pack(prm_b1)))
tensors.append(("loop.prm.net.2.weight", "F16", [1, prm_mh], f16_pack(prm_w2)))
tensors.append(("loop.prm.net.2.bias", "F16", [1], f16_pack(prm_b2)))

meta = {
    "format": "muse_v5_loop_sidecar",
    "config_json": json.dumps(cfg.to_dict(), separators=(",", ":")),
    "lora_quant": "Q8_0",
    "control_dtype": "F16",
}
la.write_safetensors_pure(sidecar_out, tensors, metadata=meta)

# --- Exact Mathematical Reference Forward matching MuseV5LoopedCausalLM ---
def rmsnorm(x, w):
    ms = sum(v * v for v in x) / float(len(x))
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv * wi for v, wi in zip(x, w)]

def linear(x, W, rows, cols):
    out = [0.0] * rows
    for r in range(rows):
        off = r * cols
        s = 0.0
        for c in range(cols):
            s += W[off + c] * x[c]
        out[r] = s
    return out

def apply_lora(y, x, pass_idx, lidx, proj):
    if pass_idx <= 0:
        return y
    key = (pass_idx, lidx, proj)
    if key not in loras_deq:
        return y
    A, B, in_f, out_f = loras_deq[key]
    tmp = linear(x, A, rank, in_f)
    delta = linear(tmp, B, out_f, rank)
    return [yi + scale * di for yi, di in zip(y, delta)]

def rope_neox(vec, pos):
    half = hd // 2
    out = list(vec)
    for i in range(half):
        freq = (rope_theta ** (-2.0 * i / float(hd))) * float(pos)
        c, s = math.cos(freq), math.sin(freq)
        x0, x1 = vec[i], vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x0 * s + x1 * c
    return out

def run_layer(h_seq, lidx, pass_idx):
    ly = base["layers"][lidx]
    T = len(h_seq)
    qs, ks, vs = [], [], []
    for t in range(T):
        xn = rmsnorm(h_seq[t], ly["attn_norm"])
        q = apply_lora(linear(xn, ly["wq"], q_dim, d), xn, pass_idx, lidx, "q_proj")
        k = apply_lora(linear(xn, ly["wk"], kv_dim, d), xn, pass_idx, lidx, "k_proj")
        v = apply_lora(linear(xn, ly["wv"], kv_dim, d), xn, pass_idx, lidx, "v_proj")
        qh = []
        for h in range(nh):
            qh.append(rope_neox(rmsnorm(q[h*hd:(h+1)*hd], ly["q_norm"]), t))
        kh = []
        for h in range(nkv):
            kh.append(rope_neox(rmsnorm(k[h*hd:(h+1)*hd], ly["k_norm"]), t))
        vh = [v[h*hd:(h+1)*hd] for h in range(nkv)]
        qs.append(qh); ks.append(kh); vs.append(vh)

    gqa = nh // nkv
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    out_seq = []
    for t in range(T):
        attn_cat = []
        for h in range(nh):
            kvh = h // gqa
            scores = [sum(qs[t][h][i] * ks[j][kvh][i] for i in range(hd)) * inv_sqrt_hd for j in range(t + 1)]
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            den = sum(exps)
            acc = [0.0] * hd
            for j in range(t + 1):
                w = exps[j] / den
                vj = vs[j][kvh]
                for i in range(hd):
                    acc[i] += w * vj[i]
            attn_cat.extend(acc)
        yo = apply_lora(linear(attn_cat, ly["wo"], d, q_dim), attn_cat, pass_idx, lidx, "o_proj")
        h1 = [a + b for a, b in zip(h_seq[t], yo)]
        mn = rmsnorm(h1, ly["ffn_norm"])
        fg = linear(mn, ly["ffn_gate"], ff, d)
        fu = linear(mn, ly["ffn_up"], ff, d)
        mid = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(fg, fu)]
        dn = apply_lora(linear(mid, ly["ffn_down"], d, ff), mid, pass_idx, lidx, "down_proj")
        out_seq.append([a + b for a, b in zip(h1, dn)])
    return out_seq

def apply_attnres(sources, slot):
    m = len(sources)
    T = len(sources[0])
    out = []
    w = ar_queries[slot]
    nw = ar_norms[slot]
    for t in range(T):
        scores = []
        for j in range(m):
            vn = rmsnorm(sources[j][t], nw)
            dot = sum(a * b for a, b in zip(vn, w))
            bias = ar_last_bias[slot] if j == m - 1 else ar_prior_biases[slot][j]
            scores.append(dot + bias)
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        den = sum(exps)
        alpha = [e / den for e in exps]
        vec = [0.0] * d
        for j in range(m):
            aj = alpha[j]
            vj = sources[j][t]
            for i in range(d):
                vec[i] += aj * vj[i]
        out.append(vec)
    return out

def apply_boundary(h_prev, h_pre, idx):
    T = len(h_prev)
    out = []
    for t in range(T):
        hp_n = rmsnorm(h_prev[t], bd_norm_prev)
        hpre_n = rmsnorm(h_pre[t], bd_norm_pre)
        mid = linear(hp_n, bd_wdown[idx], rb, d)
        mid = [v / (1.0 + math.exp(-v)) for v in mid]
        lr = linear(mid, bd_wup[idx], d, rb)
        vec = []
        for i in range(d):
            gl = bd_gz[idx][i] * hp_n[i] + bd_uz[idx][i] * hpre_n[i] + bd_bz[idx][i]
            zr = 1.0 / (1.0 + math.exp(-gl))
            vec.append(h_prev[t][i] + zr * (h_pre[t][i] - h_prev[t][i]) + bd_gamma[idx][i] * lr[i])
        out.append(vec)
    return out

def run_coda_norm_logits(h_seq):
    h = h_seq
    for lidx in parts["coda"]:
        h = run_layer(h, lidx, 0)
    h_norm = [rmsnorm(v, base["output_norm"]) for v in h]
    logits = [linear(v, base["lm_head"], vocab, d) for v in h_norm]
    return h_norm, logits

def ouro_gate(h_seq, nw, gw, gb):
    return [sum(a * b for a, b in zip(rmsnorm(v, nw), gw)) + gb[0] for v in h_seq]

# Embed + Prelude
emb = base["embed"]
h = [emb[tok * d:(tok + 1) * d] for tok in tokens]
for lidx in parts["prelude"]:
    h = run_layer(h, lidx, 0)
h_pre = h

# T0: Core-A full + Core-B KV-express (h untouched!) + Coda
h_exp = h_pre
for lidx in parts["core_a"]:
    h_exp = run_layer(h_exp, lidx, 0)
gate0_logits = ouro_gate(h_exp, ouro_norm0, ouro_g0_w, ouro_g0_b)
_, t0_logits = run_coda_norm_logits(h_exp)

# Pass r = 0 (T1)
h_r0 = h_exp
for lidx in parts["core_b"]:
    h_r0 = run_layer(h_r0, lidx, 0)
g1_0 = ouro_gate(h_r0, ouro_norm1, ouro_g1_w[0], ouro_g1_b[0])
h_coda_r0, t1_logits = run_coda_norm_logits(h_r0)

# Pass r = 1 (T2)
sources = [h_pre, h_r0]
h_in1 = apply_boundary(apply_attnres(sources, 0), h_pre, 0)
h_r1 = h_in1
for lidx in core_layers:
    h_r1 = run_layer(h_r1, lidx, 1)
g1_1 = ouro_gate(h_r1, ouro_norm1, ouro_g1_w[1], ouro_g1_b[1])
sources.append(h_r1)
h_coda_r1, t2_logits = run_coda_norm_logits(apply_attnres(sources, cfg.max_loops - 1))

# Pass r = 2 (T3)
h_in2 = apply_boundary(apply_attnres(sources, 1), h_pre, 1)
h_r2 = h_in2
for lidx in core_layers:
    h_r2 = run_layer(h_r2, lidx, 2)
sources.append(h_r2)
h_coda_r2, t3_logits = run_coda_norm_logits(apply_attnres(sources, cfg.max_loops - 1))

# PRM head on (h_coda_r2, h_coda_r1)
prm_logits, prm_probs = [], []
for t in range(len(tokens)):
    hc = [a - b for a, b in zip(rmsnorm(h_coda_r2[t], prm_norm), rmsnorm(h_coda_r1[t], prm_norm))]
    z = [v + bi for v, bi in zip(linear(hc, prm_w1, prm_mh, d), prm_b1)]
    z = [v / (1.0 + math.exp(-v)) for v in z]
    lg = sum(a * b for a, b in zip(z, prm_w2)) + prm_b2[0]
    prm_logits.append(lg)
    prm_probs.append(1.0 / (1.0 + math.exp(-lg)))

ref_out.write_text(json.dumps({
    "t0_logits": t0_logits,
    "t1_logits": t1_logits,
    "t2_logits": t2_logits,
    "t3_logits": t3_logits,
    "gate0_logits": gate0_logits,
    "gate1_logits": [g1_0, g1_1],
    "prm_logits": prm_logits,
    "prm_probs": prm_probs,
    "h_coda_r1": h_coda_r1,
    "h_coda_r2": h_coda_r2,
}))
"#;

    let status = Command::new("python3")
        .arg("-c")
        .arg(py_code)
        .arg(&script_path)
        .arg(weights_json)
        .arg(sidecar_out)
        .arg(ref_out)
        .arg(lora_preset)
        .arg(&tok_json)
        .arg(seed.to_string())
        .status()
        .expect("failed to invoke python3 for loop_arch.py parity fixture");
    assert!(status.success(), "python3 loop_arch.py reference script failed: {status}");
    let raw = std::fs::read_to_string(ref_out).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn check_logits_parity_ex(
    label: &str,
    got_all: &[Vec<f32>],
    want_all: &[Vec<f32>],
    tol: f32,
    strict_top1: bool,
) -> f32 {
    assert_eq!(got_all.len(), want_all.len(), "{label}: seq len mismatch");
    let mut max_diff = 0.0f32;
    for (t, (got, want)) in got_all.iter().zip(want_all).enumerate() {
        assert_eq!(got.len(), want.len(), "{label} t={t}: vocab len mismatch");
        let mut t_max = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{label} t={t} i={i}: non-finite got={g}");
            t_max = t_max.max((g - w).abs());
        }
        max_diff = max_diff.max(t_max);
        if strict_top1 {
            let argmax = |v: &[f32]| -> usize {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .unwrap()
                    .0
            };
            assert_eq!(
                argmax(got),
                argmax(want),
                "{label} t={t}: top-1 token mismatch (got={}, want={}, t_max={t_max})",
                argmax(got),
                argmax(want),
            );
        }
    }
    assert!(
        max_diff < tol,
        "{label}: max_abs_diff={max_diff} exceeded tol={tol}"
    );
    max_diff
}

fn check_logits_parity(label: &str, got_all: &[Vec<f32>], want_all: &[Vec<f32>], tol: f32) -> f32 {
    check_logits_parity_ex(label, got_all, want_all, tol, true)
}

fn run_parity_for_preset(lora_preset: &str, seed: u64) {
    let dir = std::env::temp_dir().join(format!(
        "loopy_v5_parity_{lora_preset}_{}_{}",
        std::process::id(),
        seed
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (gguf_bytes, weights_json) = build_qwen3_f16_gguf_and_weights(&dir, seed);
    let sidecar_path = dir.join(LOOP_SIDECAR_FILENAME);
    let ref_path = dir.join("ref_out.json");
    let tokens: [u32; 4] = [1, 7, 13, 29];

    let py_ref = run_python_loop_arch_reference(
        &weights_json,
        &sidecar_path,
        &ref_path,
        lora_preset,
        &tokens,
        seed + 101,
    );

    let dev = MetalDevice::system_default().expect("Metal device");
    let gguf = Arc::new(GgufFile::from_bytes(gguf_bytes).unwrap());
    let opts = GlimmerMetalOptions {
        ctx_len: 64,
        max_tok: 16,
        act: GlimmerActQuant::None,
        nax: GlimmerNax::Off,
        head_disk_refine: false,
        kv_q8: false,
        kv_q4: false,
        ..Default::default()
    };

    // 1. Unlooped baseline engine
    let mut base_eng = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
    assert!(!base_eng.is_looped_v5());
    base_eng.score_window(&tokens).unwrap();
    let base_logits: Vec<Vec<f32>> = (0..tokens.len()).map(|t| base_eng.last_logits(t).unwrap()).collect();

    // 2. Looped v5 engine with sidecar exported by scripts/muse_distill/loop_arch.py
    let mut eng = MetalGlimmerEngine::load(dev, gguf, opts, &[]).unwrap();
    let bytes_before = eng.device_bytes().unwrap();
    eng.attach_loop_sidecar(&sidecar_path).unwrap();
    assert!(eng.is_looped_v5());
    let bytes_after = eng.device_bytes().unwrap();
    assert!(bytes_after > bytes_before, "sidecar + LoopScratch must increase device_bytes");
    eng.set_record_loop_gates(true);

    // T1 (R=1): MUST be bit-exact vs unlooped base engine AND match loop_arch.py!
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_loop_tier_override(LoopTierOverride::T1);
    eng.score_window(&tokens).unwrap();
    let t1_got: Vec<Vec<f32>> = (0..tokens.len()).map(|t| eng.last_logits(t).unwrap()).collect();
    let t1_vs_base: f32 = t1_got
        .iter()
        .zip(&base_logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max);
    assert_eq!(
        t1_vs_base, 0.0,
        "[{lora_preset}] T1 (R=1) must match unlooped forward bit-for-bit, got max_diff={t1_vs_base}"
    );
    let t1_diff = check_logits_parity(&format!("{lora_preset}/T1"), &t1_got, &py_ref.t1_logits, 5e-3);
    assert_eq!(eng.loop_tier_counts(), [0, tokens.len() as u32, 0, 0]);
    assert!((eng.loop_avg_passes() - 1.0).abs() < 1e-6);

    // T0 (KV-Express): skips Core-B Q/O/MLP, matches loop_arch.py!
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_loop_tier_override(LoopTierOverride::T0);
    eng.score_window(&tokens).unwrap();
    let t0_got: Vec<Vec<f32>> = (0..tokens.len()).map(|t| eng.last_logits(t).unwrap()).collect();
    let t0_diff = check_logits_parity(&format!("{lora_preset}/T0"), &t0_got, &py_ref.t0_logits, 5e-3);
    assert_eq!(eng.loop_tier_counts(), [tokens.len() as u32, 0, 0, 0]);
    assert!((eng.loop_avg_passes() - 0.0).abs() < 1e-6);

    // Ouro Gate0 parity
    let g0_got = eng.last_loop_gate0_logits();
    assert_eq!(g0_got.len(), tokens.len());
    for (t, (&g, &w)) in g0_got.iter().zip(&py_ref.gate0_logits).enumerate() {
        assert!((g - w).abs() < 2e-3, "[{lora_preset}] Gate0 t={t}: got={g}, want={w}");
    }

    // T2 (R=2): Verifier LoRA + CrossLoopAttnRes + Diag-R64 Boundary + Coda AttnRes!
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_loop_tier_override(LoopTierOverride::T2);
    eng.score_window(&tokens).unwrap();
    let t2_got: Vec<Vec<f32>> = (0..tokens.len()).map(|t| eng.last_logits(t).unwrap()).collect();
    let t2_diff = check_logits_parity(&format!("{lora_preset}/T2"), &t2_got, &py_ref.t2_logits, 2e-2);
    assert_eq!(eng.loop_tier_counts(), [0, 0, tokens.len() as u32, 0]);
    assert!((eng.loop_avg_passes() - 2.0).abs() < 1e-6);

    // T3 (R=3): Verifier + Critic LoRAs + CrossLoopAttnRes + Diag-R64 + Coda AttnRes!
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_loop_tier_override(LoopTierOverride::T3);
    eng.score_window(&tokens).unwrap();
    let t3_got: Vec<Vec<f32>> = (0..tokens.len()).map(|t| eng.last_logits(t).unwrap()).collect();
    let t3_diff = check_logits_parity(&format!("{lora_preset}/T3"), &t3_got, &py_ref.t3_logits, 2e-2);
    assert_eq!(eng.loop_tier_counts(), [0, 0, 0, tokens.len() as u32]);
    assert!((eng.loop_avg_passes() - 3.0).abs() < 1e-6);

    // Ouro Gate1[0] and Gate1[1] parity
    let g1_got = eng.last_loop_gate1_logits();
    assert_eq!(g1_got.len(), 2);
    for r in 0..2 {
        for (t, (&g, &w)) in g1_got[r].iter().zip(&py_ref.gate1_logits[r]).enumerate() {
            assert!((g - w).abs() < 2e-3, "[{lora_preset}] Gate1[{r}] t={t}: got={g}, want={w}");
        }
    }

    // TinyPRMValueHead parity
    let flat_r1: Vec<f32> = py_ref.h_coda_r1.iter().flatten().copied().collect();
    let flat_r2: Vec<f32> = py_ref.h_coda_r2.iter().flatten().copied().collect();
    let (prm_l, prm_p) = eng.eval_loop_prm(&flat_r2, &flat_r1).unwrap();
    for t in 0..tokens.len() {
        assert!(
            (prm_l[t] - py_ref.prm_logits[t]).abs() < 2e-3,
            "[{lora_preset}] PRM logit t={t}: got={}, want={}",
            prm_l[t],
            py_ref.prm_logits[t]
        );
        assert!(
            (prm_p[t] - py_ref.prm_probs[t]).abs() < 2e-3,
            "[{lora_preset}] PRM prob t={t}: got={}, want={}",
            prm_p[t],
            py_ref.prm_probs[t]
        );
    }

    // Sanity: T0, T1, T2, T3 are genuinely distinct (non-zero trained adapters actively transform logits!)
    let diff_12 = t1_got[3].iter().zip(&t2_got[3]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let diff_23 = t2_got[3].iter().zip(&t3_got[3]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let diff_01 = t0_got[3].iter().zip(&t1_got[3]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff_01 > 1e-2 && diff_12 > 1e-2 && diff_23 > 1e-2, "tiers must produce distinct outputs");

    // Verify DFlash-2 tree verification (`forward_tree`, mode=2, T>1) AND single-token decode (T=1)
    // across T0, T1, T2, T3, and Auto Ouro!
    eng.set_record_loop_gates(false);
    for tier in [
        LoopTierOverride::T0,
        LoopTierOverride::T1,
        LoopTierOverride::T2,
        LoopTierOverride::T3,
        LoopTierOverride::Auto,
    ] {
        eng.reset().unwrap();
        eng.set_loop_tier_override(tier);
        let (ot_pf, _) = eng.forward_slot(0, &[1, 7], GlimmerHeadMode::Last).unwrap();
        let (ot_dec, _) = eng.forward_slot(0, &[ot_pf[0]], GlimmerHeadMode::All).unwrap();
        assert_eq!(ot_dec.len(), 1);
        let tree_toks = [ot_dec[0], 3, 5, 9];
        let tree_parents = [0u8, 0, 1, 0];
        let (ot_tree, _) = eng.forward_tree(&tree_toks, &tree_parents).unwrap();
        assert_eq!(ot_tree.len(), tree_toks.len());
    }

    // Verify EffortMode + ThermalGovernorPolicy mapping in Auto tier override:
    //   Deep -> T2 (60L)
    //   Max / Ultra -> T3 (84L) on Nominal, thermally clamped Serious <= T2, Critical <= T1
    eng.set_loop_tier_override(LoopTierOverride::Auto);

    eng.set_loop_effort(LoopEffortMode::Deep);
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_thermal_level_atomic(0); // Nominal -> exact T2
    eng.forward_slot(0, &[1, 7], GlimmerHeadMode::Last).unwrap();
    let c_deep = eng.loop_tier_counts();
    assert_eq!(c_deep, [0, 0, 2, 0], "EffortMode::Deep on Nominal MUST run T2, got {c_deep:?}");

    eng.set_loop_effort(LoopEffortMode::Max);
    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_thermal_level_atomic(0); // Nominal -> exact T3
    eng.forward_slot(0, &[1, 7], GlimmerHeadMode::Last).unwrap();
    let c_max = eng.loop_tier_counts();
    assert_eq!(c_max, [0, 0, 0, 2], "EffortMode::Max on Nominal MUST run T3, got {c_max:?}");

    eng.set_loop_effort(LoopEffortMode::Ultra);

    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_thermal_level_atomic(0); // Nominal -> exact T3
    eng.forward_slot(0, &[1], GlimmerHeadMode::Last).unwrap();
    let c_nom = eng.loop_tier_counts();
    assert_eq!(c_nom, [0, 0, 0, 1], "EffortMode::Ultra on Nominal MUST run T3, got {c_nom:?}");

    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_thermal_level_atomic(2); // Serious -> strictly caps <= T2 (zero T3!)
    eng.forward_slot(0, &[1, 7], GlimmerHeadMode::Last).unwrap();
    let c_ser = eng.loop_tier_counts();
    assert_eq!(c_ser, [0, 0, 2, 0], "Thermal Serious MUST cap Ultra to T2, got {c_ser:?}");

    eng.reset().unwrap();
    eng.reset_loop_stats();
    eng.set_thermal_level_atomic(3); // Critical -> strictly caps <= T1 (zero T2 & T3!)
    eng.forward_slot(0, &[1, 7], GlimmerHeadMode::Last).unwrap();
    let c_crit = eng.loop_tier_counts();
    assert_eq!(c_crit[2], 0, "Thermal Critical MUST cap loop depth <= T1, got {c_crit:?}");
    assert_eq!(c_crit[3], 0, "Thermal Critical MUST cap loop depth <= T1, got {c_crit:?}");

    eprintln!(
        "[v5_parity/{lora_preset}] PASS: T1_vs_base={t1_vs_base:.1e}, T0_err={t0_diff:.2e}, T1_err={t1_diff:.2e}, T2_err={t2_diff:.2e}, T3_err={t3_diff:.2e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v5_loop_arch_parity_r32_and_r24() {
    run_parity_for_preset("r32_qkvod", 0x5050_0032);
    run_parity_for_preset("r24_qkvod", 0x5050_0124);
}

#[test]
fn v5_exl3_dir_auto_detects_loop_sidecar_and_t1_matches_unlooped() {
    let dir = std::env::temp_dir().join(format!("loopy_v5_exl3_auto_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let n_layers = 6usize;
    let d = 256usize;
    let hd = 128usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let ff = 256usize;
    let vocab = 32usize;
    let mul1 = EXL3_MUL1_MULT.to_le_bytes().to_vec();

    let mut rng = DetRng::new(0xE313_0005);
    let make_bf16 = |rng: &mut DetRng, len: usize, base: f32, amp: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|_| {
                let v = base + rng.sym(amp);
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    };

    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for il in 0..n_layers {
        for (hf_name, r, c) in [
            (format!("model.layers.{il}.self_attn.q_proj"), q_dim, d),
            (format!("model.layers.{il}.self_attn.k_proj"), kv_dim, d),
            (format!("model.layers.{il}.self_attn.v_proj"), kv_dim, d),
            (format!("model.layers.{il}.self_attn.o_proj"), d, q_dim),
            (format!("model.layers.{il}.mlp.gate_proj"), ff, d),
            (format!("model.layers.{il}.mlp.up_proj"), ff, d),
            (format!("model.layers.{il}.mlp.down_proj"), d, ff),
        ] {
            let rate = Exl3Rate::K2;
            let n_words = (c / 16) * (r / 16) * 8 * rate.k2();
            let trellis: Vec<u8> = (0..n_words)
                .flat_map(|_| ((rng.next_u64() as i16) & 0x0FFF).to_le_bytes())
                .collect();
            let su: Vec<u8> = (0..c)
                .flat_map(|_| f16::from_f32(if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 }).to_le_bytes())
                .collect();
            let sv: Vec<u8> = (0..r)
                .flat_map(|_| f16::from_f32(0.05 + rng.sym(0.02)).to_le_bytes())
                .collect();
            tensors.push((format!("{hf_name}.trellis"), "I16", vec![c / 16, r / 16, 8 * rate.k2()], trellis));
            tensors.push((format!("{hf_name}.suh"), "F16", vec![c], su));
            tensors.push((format!("{hf_name}.svh"), "F16", vec![r], sv));
            tensors.push((format!("{hf_name}.mul1"), "I32", vec![], mul1.clone()));
        }
        tensors.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![d], make_bf16(&mut rng, d, 1.0, 0.05)));
        tensors.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![d], make_bf16(&mut rng, d, 1.0, 0.05)));
        tensors.push((format!("model.layers.{il}.self_attn.q_norm.weight"), "BF16", vec![hd], make_bf16(&mut rng, hd, 1.0, 0.05)));
        tensors.push((format!("model.layers.{il}.self_attn.k_norm.weight"), "BF16", vec![hd], make_bf16(&mut rng, hd, 1.0, 0.05)));
    }
    tensors.push(("model.norm.weight".into(), "BF16", vec![d], make_bf16(&mut rng, d, 1.0, 0.05)));
    tensors.push(("model.embed_tokens.weight".into(), "BF16", vec![vocab, d], make_bf16(&mut rng, vocab * d, 0.0, 0.25)));

    // Write model.safetensors
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dt, sh, data) in &tensors {
        let end = off + data.len();
        hdr.insert(
            name.clone(),
            serde_json::json!({"dtype": dt, "shape": sh, "data_offsets": [off, end]}),
        );
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut st = Vec::with_capacity(8 + hdr_bytes.len() + off);
    st.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hdr_bytes);
    for (_, _, _, data) in &tensors {
        st.extend_from_slice(data);
    }
    std::fs::write(dir.join("model.safetensors"), &st).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "model_type": "qwen3",
            "num_hidden_layers": n_layers,
            "hidden_size": d,
            "intermediate_size": ff,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": hd,
            "vocab_size": vocab,
            "tie_word_embeddings": true,
            "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}
        })
        .to_string(),
    )
    .unwrap();

    let dev = MetalDevice::system_default().expect("Metal device");
    let opts = GlimmerMetalOptions {
        ctx_len: 64,
        max_tok: 16,
        act: GlimmerActQuant::None,
        head_disk_refine: false,
        kv_q8: false,
        kv_q4: false,
        ..Default::default()
    };

    // 1. Load unlooped EXL3 checkpoint first
    let ckpt_plain = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
    let mut eng_plain = MetalGlimmerEngine::load_exl3(dev.clone(), ckpt_plain, opts.clone(), &[]).unwrap();
    assert!(!eng_plain.is_looped_v5());
    let plain_bytes = eng_plain.device_bytes().unwrap();
    eng_plain.score_window(&[1, 3, 5]).unwrap();
    let plain_logits = eng_plain.last_logits(2).unwrap();

    // 2. Write a real loop_sidecar.safetensors via loop_arch.py into the EXL3 directory
    let sidecar_path = dir.join(LOOP_SIDECAR_FILENAME);
    let script_path = repo_root().join("scripts/muse_distill/loop_arch.py");
    let status = Command::new("python3")
        .arg("-c")
        .arg(r#"
import importlib.util, json, pathlib, random, struct, sys
spec = importlib.util.spec_from_file_location("la", sys.argv[1])
la = importlib.util.module_from_spec(spec); sys.modules["la"] = la; spec.loader.exec_module(la)
out_p = pathlib.Path(sys.argv[2])
cfg = la.LoopArchConfig(
    n_layers=6, hidden_size=256, intermediate_size=256,
    num_attention_heads=4, num_key_value_heads=2, head_dim=128, vocab_size=32,
    lora_preset="r32_qkvod", max_loops=3, boundary_rank=16, prm_hidden_dim=16,
)
rng = random.Random(42)
f16p = lambda xs: b"".join(struct.pack("<e", float(x)) for x in xs)
d, qd, kvd, ff, r, rb = 256, 512, 256, 256, 32, 16
shapes = {"q_proj": (qd, d), "k_proj": (kvd, d), "v_proj": (kvd, d), "o_proj": (d, qd), "down_proj": (d, ff)}
ts = []
for il in cfg.core_layer_indices():
    for proj in cfg.lora_targets:
        of, inf = shapes[proj]
        for ad in (1, 2):
            ra = la.quantize_q8_0_pure([rng.uniform(-0.1, 0.1) for _ in range(r * inf)])
            rb_b = la.quantize_q8_0_pure([rng.uniform(-0.1, 0.1) for _ in range(of * r)])
            ts.append((f"loop.lora.r{ad}.L{il}.{proj}.lora_A.q8_0", "U8", [len(ra)], ra))
            ts.append((f"loop.lora.r{ad}.L{il}.{proj}.lora_B.q8_0", "U8", [len(rb_b)], rb_b))
ts.append(("loop.attnres.queries", "F16", [4, d], f16p([rng.uniform(-0.1, 0.1) for _ in range(4 * d)])))
for s in range(4):
    ts.append((f"loop.attnres.norms.{s}.weight", "F16", [d], f16p([1.0] * d)))
ts.append(("loop.attnres.last_bias", "F16", [4], f16p([2.0] * 4)))
ts.append(("loop.attnres.prior_biases", "F16", [4, 4], f16p([0.0] * 16)))
ts.append(("loop.boundary.norm_prev.weight", "F16", [d], f16p([1.0] * d)))
ts.append(("loop.boundary.norm_pre.weight", "F16", [d], f16p([1.0] * d)))
ts.append(("loop.boundary.g_z", "F16", [2, d], f16p([0.1] * (2 * d))))
ts.append(("loop.boundary.u_z", "F16", [2, d], f16p([0.1] * (2 * d))))
ts.append(("loop.boundary.b_z", "F16", [2, d], f16p([-1.5] * (2 * d))))
ts.append(("loop.boundary.gamma", "F16", [2, d], f16p([0.2] * (2 * d))))
for p in range(2):
    ts.append((f"loop.boundary.w_down.{p}.weight", "F16", [rb, d], f16p([rng.uniform(-0.1, 0.1) for _ in range(rb * d)])))
    ts.append((f"loop.boundary.w_up.{p}.weight", "F16", [d, rb], f16p([rng.uniform(-0.1, 0.1) for _ in range(d * rb)])))
ts.append(("loop.ouro.norm0.weight", "F16", [d], f16p([1.0] * d)))
ts.append(("loop.ouro.norm1.weight", "F16", [d], f16p([1.0] * d)))
ts.append(("loop.ouro.gate0.weight", "F16", [1, d], f16p([0.0] * d)))
ts.append(("loop.ouro.gate0.bias", "F16", [1], f16p([-2.0])))
for i in range(2):
    ts.append((f"loop.ouro.gate1.{i}.weight", "F16", [1, d], f16p([0.0] * d)))
    ts.append((f"loop.ouro.gate1.{i}.bias", "F16", [1], f16p([0.0])))
la.write_safetensors_pure(out_p, ts, metadata={
    "format": "muse_v5_loop_sidecar",
    "config_json": json.dumps(cfg.to_dict(), separators=(",", ":")),
    "lora_quant": "Q8_0",
    "control_dtype": "F16",
})
"#)
        .arg(&script_path)
        .arg(&sidecar_path)
        .status()
        .unwrap();
    assert!(status.success());

    // 3. Reopen EXL3 directory: loop_sidecar.safetensors MUST be auto-detected!
    let ckpt_looped = Arc::new(Exl3Checkpoint::open(&dir).unwrap());
    assert_eq!(ckpt_looped.loop_sidecar_path(), Some(sidecar_path));
    let mut eng_loop = MetalGlimmerEngine::load_exl3(dev, ckpt_looped, opts, &[]).unwrap();
    assert!(eng_loop.is_looped_v5());
    assert!(eng_loop.config().is_looped_v5());
    assert!(eng_loop.device_bytes().unwrap() > plain_bytes);

    // T1 MUST match unlooped EXL3 bit-for-bit!
    eng_loop.set_loop_tier_override(LoopTierOverride::T1);
    eng_loop.score_window(&[1, 3, 5]).unwrap();
    let t1_logits = eng_loop.last_logits(2).unwrap();
    assert_eq!(t1_logits, plain_logits, "EXL3 T1 (R=1) must match unlooped EXL3 bit-for-bit");

    // T0, T2, T3 must execute cleanly on EXL3 with finite, distinct logits!
    let mut tier_logits = Vec::new();
    for tier in [LoopTierOverride::T0, LoopTierOverride::T2, LoopTierOverride::T3] {
        eng_loop.reset().unwrap();
        eng_loop.set_loop_tier_override(tier);
        eng_loop.score_window(&[1, 3, 5]).unwrap();
        let l = eng_loop.last_logits(2).unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "EXL3 {tier:?} produced non-finite logits");
        tier_logits.push(l);
    }
    let d12: f32 = t1_logits.iter().zip(&tier_logits[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let d23: f32 = tier_logits[1].iter().zip(&tier_logits[2]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(d12 > 1e-3 && d23 > 1e-3, "EXL3 T2/T3 LoRA + AttnRes + Boundary must change logits (d12={d12}, d23={d23})");

    let _ = std::fs::remove_dir_all(&dir);
}

fn check_decode_vs_prefill(
    label: &str,
    got_steps: &[Vec<f32>],
    prefill_all: &[Vec<f32>],
    py_ref_all: &[Vec<f32>],
    prefill_tol: f32,
    py_tol: f32,
    strict_py_top1: bool,
) -> (f32, f32) {
    assert_eq!(got_steps.len(), prefill_all.len(), "{label}: len vs prefill mismatch");
    assert_eq!(got_steps.len(), py_ref_all.len(), "{label}: len vs py_ref mismatch");
    let vs_prefill = check_logits_parity(&format!("{label}_vs_prefill"), got_steps, prefill_all, prefill_tol);
    let vs_py = check_logits_parity_ex(&format!("{label}_vs_py"), got_steps, py_ref_all, py_tol, strict_py_top1);
    (vs_prefill, vs_py)
}

#[test]
fn v5_per_pass_kv_multistep_decode_tree_ouro_and_context() {
    let seed = 0x5050_AA55u64;
    let dir = std::env::temp_dir().join(format!(
        "loopy_v5_per_pass_kv_{}_{}",
        std::process::id(),
        seed
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 10-token sequence: 4-token prompt + 6 autoregressive decode steps
    let full_seq: [u32; 10] = [1, 7, 13, 29, 5, 19, 3, 42, 11, 27];
    let prompt_len = 4usize;

    let (gguf_bytes, weights_json) = build_qwen3_f16_gguf_and_weights(&dir, seed);
    let sidecar_path = dir.join(LOOP_SIDECAR_FILENAME);
    let ref_path = dir.join("ref_10tok.json");

    // Exact loop_arch.py (kv_mode="per_pass") reference logits for all 10 tokens across T0, T1, T2, T3!
    let py_ref = run_python_loop_arch_reference(
        &weights_json,
        &sidecar_path,
        &ref_path,
        "r32_qkvod",
        &full_seq,
        seed + 77,
    );

    let dev = MetalDevice::system_default().expect("Metal device");
    let gguf = Arc::new(GgufFile::from_bytes(gguf_bytes).unwrap());

    // Test across FP16, Q8 (all layers), and Hybrid K-Q8/V-Q4 (+ FP16 sinks 0..3) KV formats!
    for (kv_name, kv_q8, kv_q4, pf_tol, py_tol, strict_py_top1) in [
        ("fp16", false, false, 1e-4f32, 2e-2f32, true),
        ("q8", true, false, 1e-4f32, 8e-2f32, true),
        ("q4", false, true, 1e-4f32, 0.55f32, false),
    ] {
        let opts = GlimmerMetalOptions {
            ctx_len: 64,
            max_tok: 16,
            act: GlimmerActQuant::None,
            nax: GlimmerNax::Off,
            head_disk_refine: false,
            kv_q8,
            kv_q8_hybrid: false,
            kv_q4,
            shared_kv: true,
            ..Default::default()
        };

        // Confirm zero extra GPU bytes when loop_sidecar is absent
        let eng_plain = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
        assert!(!eng_plain.is_looped_v5());
        let plain_bytes = eng_plain.device_bytes().unwrap();

        let mut eng = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
        assert_eq!(eng.device_bytes().unwrap(), plain_bytes);
        eng.attach_loop_sidecar(&sidecar_path).unwrap();
        assert!(eng.is_looped_v5());
        assert!(eng.device_bytes().unwrap() > plain_bytes);

        // 1. Multi-step autoregressive decode parity across T0, T1, T2, T3!
        for (tier_name, tier, py_want) in [
            ("T0", LoopTierOverride::T0, &py_ref.t0_logits),
            ("T1", LoopTierOverride::T1, &py_ref.t1_logits),
            ("T2", LoopTierOverride::T2, &py_ref.t2_logits),
            ("T3", LoopTierOverride::T3, &py_ref.t3_logits),
        ] {
            // (a) Single-shot full-sequence prefill on all 10 tokens
            eng.reset().unwrap();
            eng.set_loop_tier_override(tier);
            eng.score_window(&full_seq).unwrap();
            let prefill_all: Vec<Vec<f32>> =
                (0..full_seq.len()).map(|t| eng.last_logits(t).unwrap()).collect();

            // (b) Autoregressive decode: prefill 4 prompt tokens, then decode 6 tokens at T=1
            eng.reset().unwrap();
            eng.set_loop_tier_override(tier);
            eng.forward_slot(0, &full_seq[..prompt_len], GlimmerHeadMode::All).unwrap();
            let mut dec_all: Vec<Vec<f32>> =
                (0..prompt_len).map(|t| eng.last_logits(t).unwrap()).collect();
            for &tok in &full_seq[prompt_len..] {
                eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
                dec_all.push(eng.last_logits(0).unwrap());
            }

            let label = format!("{kv_name}/{tier_name}/ar_decode");
            let (vs_pf, vs_py) = check_decode_vs_prefill(
                &label,
                &dec_all,
                &prefill_all,
                py_want,
                pf_tol,
                py_tol,
                strict_py_top1,
            );
            eprintln!("[v5_per_pass/{label}] PASS: vs_prefill={vs_pf:.2e}, vs_py={vs_py:.2e}");

            // (c) T=4 DFlash-2 tree verify (mode=2) + tree_commit + 2 more T=1 decode steps!
            // Build a 4-node tree at pos=4:
            //   node 0: full_seq[4] (parent 0 -> root, pos 4)
            //   node 1: 63          (parent 0 -> alternate branch at pos 5, rejected)
            //   node 2: full_seq[5] (parent 0 -> accepted pos 5)
            //   node 3: full_seq[6] (parent 2 -> accepted pos 6)
            eng.reset().unwrap();
            eng.set_loop_tier_override(tier);
            eng.forward_slot(0, &full_seq[..prompt_len], GlimmerHeadMode::All).unwrap();
            let tree_toks = [full_seq[4], 63u32, full_seq[5], full_seq[6]];
            let tree_parents = [0u8, 0, 0, 2];
            eng.forward_tree(&tree_toks, &tree_parents).unwrap();
            let tree_node_logits = [
                eng.last_logits(0).unwrap(),
                eng.last_logits(2).unwrap(),
                eng.last_logits(3).unwrap(),
            ];
            let tree_label = format!("{kv_name}/{tier_name}/tree_verify");
            let (tv_pf, tv_py) = check_decode_vs_prefill(
                &tree_label,
                &tree_node_logits,
                &prefill_all[4..7],
                &py_want[4..7],
                pf_tol,
                py_tol,
                strict_py_top1,
            );

            // Commit accepted path [0, 2, 3] (positions 4, 5, 6) into BOTH primary and per-pass KV,
            // then decode remaining tokens [7, 8, 9] at T=1 and check exact parity!
            eng.tree_commit(&[0, 2, 3], &full_seq[4..7]).unwrap();
            assert_eq!(eng.seq_len(), 7);
            let mut post_tree = Vec::new();
            for &tok in &full_seq[7..] {
                eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
                post_tree.push(eng.last_logits(0).unwrap());
            }
            let (pt_pf, pt_py) = check_decode_vs_prefill(
                &format!("{kv_name}/{tier_name}/post_tree_commit"),
                &post_tree,
                &prefill_all[7..10],
                &py_want[7..10],
                pf_tol,
                py_tol,
                strict_py_top1,
            );
            eprintln!(
                "[v5_per_pass/{tree_label}] PASS: tree_vs_pf={tv_pf:.2e}, tree_vs_py={tv_py:.2e}, post_commit_vs_pf={pt_pf:.2e}, post_commit_vs_py={pt_py:.2e}"
            );
        }

        // 2. DynamicOuro multi-step decode + early-exit KV propagation across Auto/Deep/Max/Ultra
        //    AND explicit mixed-tier transition (T0 -> T1 -> T2 -> T3 -> DynamicOuro) proving
        //    exited positions propagate valid KV to r=1,2 and NEVER produce NaN/garbage!
        eng.reset().unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T0);
        eng.forward_slot(0, &full_seq[0..2], GlimmerHeadMode::All).unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T1);
        eng.forward_slot(0, &full_seq[2..4], GlimmerHeadMode::All).unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T2);
        eng.forward_slot(0, &full_seq[4..6], GlimmerHeadMode::All).unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T3);
        eng.forward_slot(0, &[full_seq[6]], GlimmerHeadMode::All).unwrap();
        let mixed_t3_logits = eng.last_logits(0).unwrap();
        assert!(
            mixed_t3_logits.iter().all(|v| v.is_finite()),
            "[{kv_name}] mixed T0->T1->T2->T3 produced non-finite logits"
        );
        // Verify T3 after propagated T0/T1/T2 prefix is well-conditioned (not NaN/zero)
        let norm_sq: f32 = mixed_t3_logits.iter().map(|v| v * v).sum();
        assert!(norm_sq > 1e-3, "[{kv_name}] mixed T0->T1->T2->T3 collapsed to zero");

        // DynamicOuro across all 4 effort modes (prefill + T=1 decode + T=4 tree verify + commit)
        for effort in [
            LoopEffortMode::Auto,
            LoopEffortMode::Deep,
            LoopEffortMode::Max,
            LoopEffortMode::Ultra,
        ] {
            eng.reset().unwrap();
            eng.reset_loop_stats();
            eng.set_loop_tier_override(LoopTierOverride::Auto);
            eng.set_loop_effort(effort);
            eng.forward_slot(0, &full_seq[..prompt_len], GlimmerHeadMode::All).unwrap();
            for t in 0..prompt_len {
                let l = eng.last_logits(t).unwrap();
                assert!(l.iter().all(|v| v.is_finite()), "[{kv_name}] Ouro {effort:?} prefill t={t} non-finite");
            }
            for &tok in &full_seq[prompt_len..7] {
                eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
                let l = eng.last_logits(0).unwrap();
                assert!(l.iter().all(|v| v.is_finite()), "[{kv_name}] Ouro {effort:?} decode non-finite");
            }
            let tree_toks = [full_seq[7], 62, full_seq[8], full_seq[9]];
            let tree_parents = [0u8, 0, 0, 2];
            eng.forward_tree(&tree_toks, &tree_parents).unwrap();
            for n_i in 0..tree_toks.len() {
                let l = eng.last_logits(n_i).unwrap();
                assert!(l.iter().all(|v| v.is_finite()), "[{kv_name}] Ouro {effort:?} tree node={n_i} non-finite");
            }
            eng.tree_commit(&[0, 2, 3], &full_seq[7..10]).unwrap();
            eng.forward_slot(0, &[1], GlimmerHeadMode::All).unwrap();
            let l = eng.last_logits(0).unwrap();
            assert!(l.iter().all(|v| v.is_finite()), "[{kv_name}] Ouro {effort:?} post-commit non-finite");
            assert_eq!(eng.loop_tier_counts().iter().sum::<u32>(), 12);
        }

        // 3. truncate() + SavedContext round-trip exact parity for T3 (exercises all 3 passes!)
        eng.reset().unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T3);
        eng.forward_slot(0, &full_seq[..prompt_len], GlimmerHeadMode::All).unwrap();
        let ctx_path = dir.join(format!("v5_ctx_{kv_name}.lctx"));
        let saved_bytes = eng
            .save_context(&ctx_path, prompt_len, "test-v5", b"per-pass", |_, _| true)
            .unwrap()
            .expect("save_context must succeed for shared_kv looped engine");
        assert!(saved_bytes > 0);

        // Decode tokens 4..10 continuously
        let mut orig_tail = Vec::new();
        for &tok in &full_seq[prompt_len..] {
            eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            orig_tail.push(eng.last_logits(0).unwrap());
        }

        // Truncate back to prompt_len and re-decode -> must be bit-for-bit identical!
        eng.truncate(prompt_len).unwrap();
        assert_eq!(eng.seq_len(), prompt_len);
        for (i, &tok) in full_seq[prompt_len..].iter().enumerate() {
            eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            let got = eng.last_logits(0).unwrap();
            assert_eq!(got, orig_tail[i], "[{kv_name}] T3 truncate + re-decode step {i} mismatch");
        }

        // Unlooped engine MUST refuse a looped v5 SavedContext!
        assert!(
            eng_plain.open_context(&ctx_path, "test-v5").is_err(),
            "[{kv_name}] unlooped engine must reject looped per-pass SavedContext"
        );

        // Reset + restore SavedContext on looped engine -> decode must be bit-for-bit identical!
        eng.reset().unwrap();
        let opened = eng
            .open_context(&ctx_path, "test-v5")
            .unwrap()
            .expect("open_context must succeed on matching looped engine");
        eng.restore_context(opened).unwrap();
        assert_eq!(eng.seq_len(), prompt_len);
        for (i, &tok) in full_seq[prompt_len..].iter().enumerate() {
            eng.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            let got = eng.last_logits(0).unwrap();
            assert_eq!(got, orig_tail[i], "[{kv_name}] T3 restore_context + decode step {i} mismatch");
        }
    }

    // 4. Lazy KV growth (`resize_target_ring`: 512 -> 600) on looped v5 T3 engine!
    {
        let opts_grow = GlimmerMetalOptions {
            ctx_len: 600,
            max_tok: 64,
            act: GlimmerActQuant::None,
            nax: GlimmerNax::Off,
            head_disk_refine: false,
            kv_q8: false,
            kv_q4: true,
            ..Default::default()
        };
        let mut eng = MetalGlimmerEngine::load(dev, gguf, opts_grow, &[]).unwrap();
        eng.attach_loop_sidecar(&sidecar_path).unwrap();
        eng.set_loop_tier_override(LoopTierOverride::T3);
        let bytes_init = eng.device_bytes().unwrap();
        let long_prompt: Vec<u32> = (0..520).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        for chunk in long_prompt.chunks(64) {
            eng.forward_slot(0, chunk, GlimmerHeadMode::None).unwrap();
        }
        eng.forward_slot(0, &[7], GlimmerHeadMode::All).unwrap();
        let bytes_grown = eng.device_bytes().unwrap();
        assert!(bytes_grown > bytes_init, "lazy KV growth must grow primary + per-pass KV buffers");
        let l = eng.last_logits(0).unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "post-resize T3 logits must be finite");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
