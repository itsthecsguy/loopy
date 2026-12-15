//! Inkling 2 config and CPU reference tests.
//!
//! `seq_reference` below is a second implementation of the forward pass. It shares no code with
//! `CpuInkling2Model`: it reads hyperparameters straight from the metadata, dequantizes every
//! tensor to dense f64, and runs each layer visit over the whole sequence at once (convolutions
//! over time, causal attention over the full key list) instead of one token at a time with
//! per-slot state. Agreement between the two catches state, slot, schedule and layout mistakes.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use loopy_core::{
    detect_architecture, greedy_argmax, CpuInkling2Model, CpuInkling2State, Inkling2Config,
    ModelArch,
};
use loopy_gguf::{
    build_mini_inkling2_gguf, GgmlType, GgufArray, GgufBuilder, GgufFile, MiniInkling2Spec,
    Tokenizer,
};

fn open(spec: &MiniInkling2Spec) -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(spec)).expect("valid mini gguf"))
}

fn test_tokens(n: usize, vocab: usize) -> Vec<u32> {
    let mut s = 0x9E37_79B9u32;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % vocab as u32
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Independent sequence-level reference
// ---------------------------------------------------------------------------------------------

type Seq = Vec<Vec<f64>>;

struct Dense<'a> {
    g: &'a GgufFile,
    cache: RefCell<HashMap<String, Arc<Vec<f64>>>>,
}

impl<'a> Dense<'a> {
    fn new(g: &'a GgufFile) -> Self {
        Self {
            g,
            cache: RefCell::new(HashMap::new()),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.g.tensor(name).is_some()
    }

    fn get(&self, name: &str) -> Arc<Vec<f64>> {
        if let Some(v) = self.cache.borrow().get(name) {
            return Arc::clone(v);
        }
        let v: Vec<f64> = self
            .g
            .dequantize_tensor(name)
            .unwrap_or_else(|e| panic!("tensor {name}: {e}"))
            .iter()
            .map(|&x| x as f64)
            .collect();
        let v = Arc::new(v);
        self.cache.borrow_mut().insert(name.to_string(), Arc::clone(&v));
        v
    }

    /// `y = W x` for a `[cols, rows]` weight, times `.scale` when present.
    fn mm(&self, base: &str, x: &[f64]) -> Vec<f64> {
        let w = self.get(&format!("{base}.weight"));
        let cols = x.len();
        assert_eq!(w.len() % cols, 0, "{base}");
        let rows = w.len() / cols;
        let mut y: Vec<f64> = (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect();
        let sname = format!("{base}.scale");
        if self.has(&sname) {
            let s = self.get(&sname);
            if s.len() == 1 {
                y.iter_mut().for_each(|v| *v *= s[0]);
            } else {
                assert_eq!(s.len(), rows, "{sname}");
                y.iter_mut().zip(s.iter()).for_each(|(v, &sv)| *v *= sv);
            }
        }
        y
    }

    /// `y = W[e] x` for a `[cols, rows, n_exp]` weight, times `.scale` when present.
    fn mm_exp(&self, base: &str, e: usize, n_exp: usize, x: &[f64]) -> Vec<f64> {
        let w = self.get(&format!("{base}.weight"));
        let cols = x.len();
        let rows = w.len() / cols / n_exp;
        let we = &w[e * rows * cols..(e + 1) * rows * cols];
        let mut y: Vec<f64> = (0..rows)
            .map(|r| (0..cols).map(|c| we[r * cols + c] * x[c]).sum())
            .collect();
        let sname = format!("{base}.scale");
        if self.has(&sname) {
            let s = self.get(&sname);
            let dims = self.g.tensor(&sname).unwrap().dims;
            if s.len() == 1 {
                y.iter_mut().for_each(|v| *v *= s[0]);
            } else if dims[0] as usize == rows && dims[1] as usize == n_exp {
                for r in 0..rows {
                    y[r] *= s[e * rows + r];
                }
            } else {
                assert_eq!(s.len(), n_exp, "{sname}");
                y.iter_mut().for_each(|v| *v *= s[e]);
            }
        }
        y
    }
}

struct Hp {
    d: usize,
    n_layers: usize,
    nh: usize,
    n_kv: usize,
    hd: usize,
    eps: f64,
    qk_clip: f64,
    rel_clip: f64,
    rel_dim: usize,
    n_swa: usize,
    swa: Vec<bool>,
    nc: usize,
    block: usize,
    floor: f64,
    alpha: f64,
    n_exp: usize,
    top_k: usize,
    ff: usize,
    beta: f64,
    lin_beta: f64,
    w_scale: f64,
    softcap: f64,
    vocab_unpadded: usize,
    looped: bool,
    loop_start: usize,
    loop_end: usize,
    loop_count: usize,
}

fn read_hp(g: &GgufFile) -> Hp {
    let arch = g.get_str("general.architecture").unwrap().to_string();
    // Head counts are per-layer arrays, like in the real GGUF. Other integers are scalars.
    let u = |k: &str| {
        let v = g.get_metadata(&format!("{arch}.{k}")).unwrap_or_else(|| panic!("key {k}"));
        v.as_usize()
            .or_else(|| v.as_usize_vec().and_then(|a| a.first().copied()))
            .unwrap_or_else(|| panic!("key {k} is not an integer"))
    };
    let f = |k: &str| g.get_f32(&format!("{arch}.{k}")).unwrap_or_else(|| panic!("key {k}")) as f64;
    let fo = |k: &str| g.get_f32(&format!("{arch}.{k}")).map(|v| v as f64).unwrap_or(0.0);
    let looped = arch == "inkling2_loop";
    let n_layers = u("block_count");
    Hp {
        d: u("embedding_length"),
        n_layers,
        nh: u("attention.head_count"),
        n_kv: u("attention.head_count_kv"),
        hd: u("attention.key_length"),
        eps: f("attention.layer_norm_rms_epsilon"),
        qk_clip: f("attention.qk_clip"),
        rel_clip: f("attention.relative_clip"),
        rel_dim: u("attention.relative_length"),
        n_swa: u("attention.sliding_window"),
        swa: g
            .get_metadata(&format!("{arch}.attention.sliding_window_pattern"))
            .unwrap()
            .as_bool_vec()
            .unwrap(),
        nc: u("shortconv.l_cache"),
        block: u("attn_res.block_size"),
        floor: u("attention.log_scale_floor") as f64,
        alpha: f("attention.log_scale_alpha"),
        n_exp: u("expert_count"),
        top_k: u("expert_used_count"),
        ff: u("expert_feed_forward_length"),
        beta: f("activation.situ_beta"),
        lin_beta: f("activation.situ_linear_beta"),
        w_scale: fo("expert_weights_scale"),
        softcap: fo("final_logit_softcapping"),
        vocab_unpadded: u("vocab_size_unpadded"),
        looped,
        loop_start: if looped { u("loop.start") } else { n_layers },
        loop_end: if looped { u("loop.end") } else { n_layers },
        loop_count: if looped { u("loop.count") } else { 1 },
    }
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn rms(x: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().map(|v| v * s).collect()
}

fn rms_w(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    rms(x, eps).iter().zip(w).map(|(a, b)| a * b).collect()
}

/// `x * min(1, t / |x|)`
fn clip(x: &[f64], t: f64) -> Vec<f64> {
    let n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let s = if n > t { t / n } else { 1.0 };
    x.iter().map(|v| v * s).collect()
}

/// Depth attention at one token: softmax over the states of `(state . query) / sqrt(d)`.
fn mix_at(states_raw: &[&[f64]], queries: &[f64]) -> Vec<Vec<f64>> {
    let d = states_raw[0].len();
    let states: Vec<Vec<f64>> = states_raw.iter().map(|s| rms(s, 1e-6)).collect();
    let nq = queries.len() / d;
    (0..nq)
        .map(|qi| {
            let q = &queries[qi * d..(qi + 1) * d];
            let scores: Vec<f64> = states
                .iter()
                .map(|s| s.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt())
                .collect();
            let z: f64 = scores.iter().map(|s| s.exp()).sum();
            let mut o = vec![0.0; d];
            for (s, st) in scores.iter().zip(&states) {
                let p = s.exp() / z;
                for i in 0..d {
                    o[i] += p * st[i];
                }
            }
            o
        })
        .collect()
}

fn states_at<'b>(blocks: &'b [Seq], cur: &'b Seq, t: usize) -> Vec<&'b [f64]> {
    let mut v: Vec<&[f64]> = blocks.iter().map(|b| b[t].as_slice()).collect();
    v.push(cur[t].as_slice());
    v
}

/// Causal conv over time with zero history, plus the residual and the output scale.
fn conv_seq(x: &Seq, w: &[f64], nc: usize, dynamic: Option<(&Seq, usize)>) -> Seq {
    let n = x[0].len();
    let at = |t: isize, c: usize| if t < 0 { 0.0 } else { x[t as usize][c] };
    let taps = if dynamic.is_some() { 2 } else { 1 } * nc + 1;
    (0..x.len())
        .map(|t| {
            (0..n)
                .map(|c| {
                    let mut s = 0.0;
                    for k in 0..nc {
                        // tap k reads the input nc - 1 - k steps back
                        s += w[c * nc + k] * at(t as isize - (nc - 1 - k) as isize, c);
                    }
                    if let Some((dv, n_heads)) = dynamic {
                        let head = c / (n / n_heads);
                        for lag in 0..nc {
                            s += dv[t][head * nc + lag] * at(t as isize - lag as isize, c);
                        }
                    }
                    (x[t][c] + s) / (taps as f64).sqrt()
                })
                .collect()
        })
        .collect()
}

fn control(dn: &Dense, il: usize, ctrl: &str, cur: &[f64], msg: &[f64]) -> Vec<f64> {
    let mut g_in = rms(cur, 1e-6);
    g_in.extend(rms(msg, 1e-6));
    let g = dn.mm(&format!("blk.{il}.loop_{ctrl}_ctrl_down"), &g_in);
    let gain = dn.mm(&format!("blk.{il}.loop_{ctrl}_ctrl_gain"), &g);
    let forget = dn.mm(&format!("blk.{il}.loop_{ctrl}_ctrl_forget"), &g);
    (0..cur.len())
        .map(|i| (1.0 - forget[i].tanh()) * cur[i] + gain[i].tanh() * msg[i])
        .collect()
}

fn moe(dn: &Dense, hp: &Hp, il: usize, x: &[f64]) -> Vec<f64> {
    let p = format!("blk.{il}");
    let probs: Vec<f64> = dn.mm(&format!("{p}.ffn_gate_inp"), x).iter().map(|&l| sig(l)).collect();
    let mut sel = probs.clone();
    let bname = format!("{p}.exp_probs_b.bias");
    if dn.has(&bname) {
        let b = dn.get(&bname);
        sel.iter_mut().zip(b.iter()).for_each(|(s, bb)| *s += bb);
    }
    let mut order: Vec<usize> = (0..hp.n_exp).collect();
    order.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap());
    let chosen = &order[..hp.top_k];
    let sum: f64 = chosen.iter().map(|&e| probs[e]).sum();
    let mut out = vec![0.0; hp.d];
    for &e in chosen {
        let mut w = probs[e] / (sum + 1e-20);
        if hp.w_scale != 0.0 && hp.w_scale != 1.0 {
            w *= hp.w_scale;
        }
        let gu = dn.mm_exp(&format!("{p}.ffn_gate_up_exps"), e, hp.n_exp, x);
        let act: Vec<f64> = (0..hp.ff)
            .map(|j| {
                let g = gu[j];
                let u = gu[hp.ff + j];
                let a = hp.beta * (g / hp.beta).tanh() * sig(g);
                let u = if hp.lin_beta > 0.0 { hp.lin_beta * (u / hp.lin_beta).tanh() } else { u };
                a * u
            })
            .collect();
        let y = dn.mm_exp(&format!("{p}.ffn_down_exps"), e, hp.n_exp, &act);
        for i in 0..hp.d {
            out[i] += w * y[i];
        }
    }
    out
}

/// One layer visit over the whole sequence. `msgs[t][ctrl]` are the loop messages.
fn layer_seq(
    dn: &Dense,
    hp: &Hp,
    il: usize,
    cur: &Seq,
    blocks: &mut Vec<Seq>,
    msgs: Option<&Vec<Vec<Vec<f64>>>>,
) -> Seq {
    let p = format!("blk.{il}");
    let n_t = cur.len();
    let (hd, nh, n_kv) = (hp.hd, hp.nh, hp.n_kv);
    let is_swa = hp.swa[il];
    let tau = |t: usize| 1.0 + hp.alpha * ((t as f64 + 1.0) / hp.floor).max(1.0).ln();

    let mut q_s = Vec::new();
    let mut k_raw = Vec::new();
    let mut v_raw = Vec::new();
    let mut r_s = Vec::new();
    let mut sink_s = Vec::new();
    let mut gate_s = Vec::new();
    let mut k_dyn = Vec::new();
    let mut v_dyn = Vec::new();
    for t in 0..n_t {
        let rq = format!("{p}.attn_res_query.weight");
        let mut ins: Vec<Vec<f64>> = if dn.has(&rq) {
            let mixed = mix_at(&states_at(blocks, cur, t), &dn.get(&rq));
            (0..3).map(|j| mixed[if is_swa { 0 } else { j }].clone()).collect()
        } else {
            vec![cur[t].clone(); 3]
        };
        if let Some(m) = msgs {
            for (j, c) in ["q", "k", "v"].iter().enumerate() {
                ins[j] = control(dn, il, c, &ins[j], &m[t][j]);
            }
        }
        let norm_names = if is_swa {
            ["attn_norm", "attn_norm", "attn_norm"]
        } else {
            ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]
        };
        for j in 0..3 {
            ins[j] = rms_w(&ins[j], &dn.get(&format!("{p}.{}.weight", norm_names[j])), hp.eps);
        }
        q_s.push(dn.mm(&format!("{p}.attn_q"), &ins[0]));
        r_s.push(dn.mm(&format!("{p}.attn_rel"), &ins[0]));
        sink_s.push(dn.mm(&format!("{p}.attn_sink_proj"), &ins[0]));
        gate_s.push(dn.mm(&format!("{p}.attn_gate"), &ins[0]));
        k_raw.push(dn.mm(&format!("{p}.attn_k"), &ins[1]));
        v_raw.push(dn.mm(&format!("{p}.attn_v"), &ins[2]));
        if !is_swa {
            k_dyn.push(dn.mm(&format!("{p}.attn_k_conv_proj"), &ins[1]));
            v_dyn.push(dn.mm(&format!("{p}.attn_v_conv_proj"), &ins[2]));
        }
    }
    let k_c = conv_seq(
        &k_raw,
        &dn.get(&format!("{p}.attn_k_conv.weight")),
        hp.nc,
        if is_swa { None } else { Some((&k_dyn, n_kv)) },
    );
    let v_c = conv_seq(
        &v_raw,
        &dn.get(&format!("{p}.attn_v_conv.weight")),
        hp.nc,
        if is_swa { None } else { Some((&v_dyn, n_kv)) },
    );

    let q_clip = dn.get(&format!("{p}.attn_q_clip.weight"));
    let rel_clip = dn.get(&format!("{p}.attn_rel_clip.weight"));
    let rel_bias = dn.get(&format!("{p}.attn_rel_bias.weight"));
    let rd = hp.rel_dim;
    let ext = rel_bias.len() / rd;
    // Keys and values per token and KV head.
    let keys: Vec<Vec<Vec<f64>>> = k_c
        .iter()
        .map(|k| (0..n_kv).map(|h| clip(&k[h * hd..(h + 1) * hd], hp.qk_clip)).collect())
        .collect();
    let vals: Vec<Vec<Vec<f64>>> = v_c
        .iter()
        .map(|v| (0..n_kv).map(|h| rms(&v[h * hd..(h + 1) * hd], hp.eps)).collect())
        .collect();

    let mut attn_proj: Seq = Vec::new();
    for t in 0..n_t {
        let ts = if is_swa { 1.0 } else { tau(t) };
        let mut o = vec![0.0; nh * hd];
        for h in 0..nh {
            let qh: Vec<f64> = (0..hd).map(|i| q_s[t][h * hd + i] * q_clip[h * hd + i]).collect();
            let qh: Vec<f64> = clip(&qh, hp.qk_clip).iter().map(|v| v * ts).collect();
            let rh: Vec<f64> = (0..rd).map(|i| r_s[t][h * rd + i] * rel_clip[h * rd + i]).collect();
            let rh: Vec<f64> = clip(&rh, hp.rel_clip).iter().map(|v| v * ts).collect();
            let kv_h = h / (nh / n_kv);
            let mut ls = Vec::new();
            for (j, key_j) in keys.iter().enumerate().take(t + 1) {
                let dist = t - j;
                if is_swa && dist >= hp.n_swa {
                    continue;
                }
                let qk: f64 = key_j[kv_h].iter().zip(&qh).map(|(a, b)| a * b).sum();
                let bias: f64 = if dist < ext {
                    (0..rd).map(|r| rel_bias[dist * rd + r] * rh[r]).sum()
                } else {
                    0.0
                };
                ls.push((j, qk / (hd as f64).sqrt() + bias - sink_s[t][h]));
            }
            // one extra zero logit in the denominator, no value for it
            let z: f64 = 1.0 + ls.iter().map(|(_, l)| l.exp()).sum::<f64>();
            for (j, l) in ls {
                let pj = l.exp() / z;
                for i in 0..hd {
                    o[h * hd + i] += pj * vals[j][kv_h][i];
                }
            }
        }
        for (ov, g) in o.iter_mut().zip(&gate_s[t]) {
            *ov *= sig(*g);
        }
        attn_proj.push(dn.mm(&format!("{p}.attn_output"), &o));
    }
    let attn_out = conv_seq(&attn_proj, &dn.get(&format!("{p}.attn_post_conv.weight")), hp.nc, None);

    let stream: Seq = if il.is_multiple_of(hp.block) {
        blocks.push(cur.clone());
        attn_out
    } else {
        cur.iter()
            .zip(&attn_out)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
            .collect()
    };

    let mut moe_out: Seq = Vec::new();
    for t in 0..n_t {
        let mut x = mix_at(
            &states_at(blocks, &stream, t),
            &dn.get(&format!("{p}.ffn_res_query.weight")),
        )
        .remove(0);
        if let Some(m) = msgs {
            x = control(dn, il, "ffn", &x, &m[t][3]);
        }
        let x = rms_w(&x, &dn.get(&format!("{p}.ffn_norm.weight")), hp.eps);
        moe_out.push(moe(dn, hp, il, &x));
    }
    let ffn_out = conv_seq(&moe_out, &dn.get(&format!("{p}.ffn_post_conv.weight")), hp.nc, None);
    stream
        .iter()
        .zip(&ffn_out)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
        .collect()
}

/// Logits for every position of `tokens`.
fn seq_reference(g: &GgufFile, tokens: &[u32]) -> Vec<Vec<f64>> {
    let hp = read_hp(g);
    let dn = Dense::new(g);
    let emb = dn.get("token_embd.weight");
    let tok_norm = dn.get("token_embd_norm.weight");
    let mut cur: Seq = tokens
        .iter()
        .map(|&tk| {
            let row = &emb[tk as usize * hp.d..(tk as usize + 1) * hp.d];
            rms_w(row, &tok_norm, hp.eps)
        })
        .collect();
    let n_t = cur.len();

    let mut blocks: Vec<Seq> = Vec::new();
    for il in 0..hp.loop_start {
        cur = layer_seq(&dn, &hp, il, &cur, &mut blocks, None);
    }
    if hp.looped {
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..hp.loop_count {
            let mut bank: Vec<Seq> = Vec::new();
            let mut bank_out: Option<Seq> = None;
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = Some(cur);
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in hp.loop_start..hp.loop_end {
                let msgs = bank_out.as_ref().map(|bo| {
                    let mq = dn.get(&format!("blk.{ip}.loop_msg_query.weight"));
                    (0..n_t)
                        .map(|t| mix_at(&states_at(&bank, bo, t), &mq))
                        .collect::<Vec<_>>()
                });
                cur = layer_seq(&dn, &hp, ip, &cur, &mut blocks, msgs.as_ref());
            }
        }
        for il in hp.loop_end..hp.n_layers {
            cur = layer_seq(&dn, &hp, il, &cur, &mut blocks, None);
        }
    }

    let out_q = dn.get("output_res_query.weight");
    let out_norm = dn.get("output_norm.weight");
    (0..n_t)
        .map(|t| {
            let x = mix_at(&states_at(&blocks, &cur, t), &out_q).remove(0);
            let x = rms_w(&x, &out_norm, hp.eps);
            let mut l = dn.mm("output", &x);
            if hp.softcap != 0.0 {
                l.iter_mut().for_each(|v| *v = hp.softcap * (*v / hp.softcap).tanh());
            }
            l.truncate(hp.vocab_unpadded);
            l
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max)
}

fn run_model(g: &Arc<GgufFile>, tokens: &[u32]) -> Vec<Vec<f32>> {
    let model = CpuInkling2Model::from_gguf(Arc::clone(g)).unwrap();
    let mut state = model.new_state();
    tokens
        .iter()
        .enumerate()
        .map(|(pos, &t)| model.forward_token(t, pos, &mut state).unwrap().logits)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

/// Metadata of the real Inkling 2 Mini, without tensors.
fn real_model_metadata() -> GgufFile {
    let p = "inkling2_loop";
    let mut pattern = vec![true; 24];
    for i in [5, 11, 17, 23] {
        pattern[i] = false;
    }
    let bytes = GgufBuilder::new()
        .kv_str("general.architecture", p)
        .kv_str("general.name", "Inkling 2 Mini")
        .kv_u32(format!("{p}.block_count"), 24)
        .kv_u32(format!("{p}.context_length"), 1_048_576)
        .kv_u32(format!("{p}.embedding_length"), 2304)
        .kv_u32(format!("{p}.attention.head_count"), 24)
        .kv_u32(format!("{p}.attention.head_count_kv"), 8)
        .kv_u32(format!("{p}.attention.key_length"), 128)
        .kv_u32(format!("{p}.attention.value_length"), 128)
        .kv_f32(format!("{p}.attention.layer_norm_rms_epsilon"), 1e-6)
        .kv_f32(format!("{p}.attention.qk_clip"), 22.627_417)
        .kv_u32(format!("{p}.attn_res.block_size"), 6)
        .kv_u32(format!("{p}.shortconv.l_cache"), 4)
        .kv_u32(format!("{p}.attention.relative_length"), 16)
        .kv_u32(format!("{p}.attention.relative_extent"), 1024)
        .kv_f32(format!("{p}.attention.relative_clip"), 8.0)
        .kv_u32(format!("{p}.attention.log_scale_floor"), 8192)
        .kv_f32(format!("{p}.attention.log_scale_alpha"), 0.1)
        .kv_u32(format!("{p}.vocab_size"), 201_024)
        .kv_u32(format!("{p}.vocab_size_unpadded"), 200_058)
        .kv_u32(format!("{p}.expert_count"), 128)
        .kv_u32(format!("{p}.expert_used_count"), 8)
        .kv_u32(format!("{p}.expert_feed_forward_length"), 1152)
        .kv_f32(format!("{p}.activation.situ_beta"), 4.0)
        .kv_f32(format!("{p}.activation.situ_linear_beta"), 25.0)
        .kv_f32(format!("{p}.expert_weights_scale"), 8.0)
        .kv_f32(format!("{p}.final_logit_softcapping"), 30.0)
        .kv_u32(format!("{p}.attention.sliding_window"), 1024)
        .kv_array(
            format!("{p}.attention.sliding_window_pattern"),
            GgufArray::Bool(pattern),
        )
        .kv_u32(format!("{p}.loop.start"), 6)
        .kv_u32(format!("{p}.loop.end"), 18)
        .kv_u32(format!("{p}.loop.count"), 3)
        .kv_u32(format!("{p}.loop.gate_rank"), 64)
        .kv_u32("tokenizer.ggml.eos_token_id", 200_006)
        .build();
    GgufFile::from_bytes(bytes).unwrap()
}

#[test]
fn real_model_config_and_schedule() {
    let g = real_model_metadata();
    assert_eq!(detect_architecture(&g).unwrap(), ModelArch::Inkling2);
    let cfg = Inkling2Config::from_gguf(&g).unwrap();

    assert!(cfg.has_loop());
    assert_eq!(cfg.n_slots(), 48);
    assert_eq!(cfg.n_visits(), 48);
    assert_eq!(cfg.loop_len(), 12);
    assert_eq!(cfg.q_dim(), 3072);
    assert_eq!(cfg.kv_dim(), 1024);
    assert_eq!(cfg.gqa_group(), 3);
    assert_eq!(cfg.rel_proj_dim(), 384);
    assert_eq!(cfg.conv_history(), 3);
    assert_eq!(cfg.conv_channels(), 6656);
    assert_eq!(cfg.conv_offsets(), [0, 1024, 2048, 4352]);
    assert_eq!(cfg.conv_proj_dim(), 32);
    assert_eq!(cfg.attn_res_queries(0), 0);
    assert_eq!(cfg.attn_res_queries(1), 1);
    assert_eq!(cfg.attn_res_queries(5), 3);
    assert_eq!(cfg.layer_rel_extent(0), 1024);
    assert_eq!(cfg.layer_rel_extent(5), 1024);
    assert_eq!(cfg.eos_token_id, Some(200_006));
    assert_eq!(cfg.expert_weights_scale, 8.0);
    assert_eq!(cfg.final_logit_softcap, 30.0);

    assert_eq!(cfg.tau(0), 1.0);
    assert_eq!(cfg.tau(8191), 1.0);
    assert!((cfg.tau(16383) - (1.0 + 0.1 * 2.0f32.ln())).abs() < 1e-6);
    assert!((cfg.conv_out_scale(false) - 1.0 / 5.0f32.sqrt()).abs() < 1e-7);
    assert!((cfg.conv_out_scale(true) - 1.0 / 3.0).abs() < 1e-7);

    let sched = cfg.visit_schedule();
    assert_eq!(sched.len(), 48);
    for (i, v) in sched.iter().enumerate() {
        assert_eq!(v.visit, i);
        // Expected slot, physical layer and pass per llama.cpp's loop graph.
        let (slot, phys, pass) = match i {
            0..=5 => (i, i, 0),
            6..=17 => (i, i, 0),
            18..=29 => (24 + (i - 18), 6 + (i - 18), 1),
            30..=41 => (36 + (i - 30), 6 + (i - 30), 2),
            _ => (18 + (i - 42), 18 + (i - 42), 0),
        };
        assert_eq!((v.slot, v.phys, v.pass), (slot, phys, pass), "visit {i}");
        assert_eq!(v.has_messages, (18..42).contains(&i), "visit {i}");
        assert_eq!(v.is_swa, ![5, 11, 17, 23].contains(&phys), "visit {i}");
        assert_eq!(v.starts_block, phys % 6 == 0, "visit {i}");
        assert_eq!(v.resets_to_prelude, i == 18 || i == 30, "visit {i}");
        assert_eq!(cfg.layer_phys(v.slot), v.phys);
    }
    // Every slot is visited exactly once.
    let mut seen = [false; 48];
    for v in &sched {
        assert!(!seen[v.slot]);
        seen[v.slot] = true;
    }
    // llama.cpp indexes DSpark target features by visit. The drafter reads visits 5, 23 and 41,
    // which are the inputs of full-attention layers 5, 11 and 17 (the last one on the last pass).
    let dspark: Vec<(usize, usize, bool)> =
        [5, 23, 41].iter().map(|&i| (sched[i].phys, sched[i].pass, sched[i].is_swa)).collect();
    assert_eq!(dspark, vec![(5, 0, false), (11, 1, false), (17, 2, false)]);
}

#[test]
fn config_rejects_bad_loop_and_pattern() {
    let g = open(&MiniInkling2Spec::default());
    let good = Inkling2Config::from_gguf(&g).unwrap();
    let mut c = good.clone();
    c.loop_start = 3; // not on a block boundary
    assert!(c.validate().is_err());
    let mut c = good.clone();
    c.loop_count = 1;
    assert!(c.validate().is_err());
    let mut c = good.clone();
    c.layer_is_swa.pop();
    assert!(c.validate().is_err());
    let mut c = good.clone();
    c.vocab_size_unpadded = c.vocab_size + 1;
    assert!(c.validate().is_err());
    let mut c = good;
    c.n_kv_heads = 3;
    assert!(c.validate().is_err());
}

// ---------------------------------------------------------------------------------------------
// Synthetic model
// ---------------------------------------------------------------------------------------------

#[test]
fn active_bytes_use_runtime_storage_per_visit_and_selected_expert() {
    let g = open(&MiniInkling2Spec::default());
    let cfg = Inkling2Config::from_gguf(&g).unwrap();
    let source = cfg.estimate_params(&g);
    let measure = |tensor: &str, bytes: usize| {
        let stats = cfg.estimate_params_with_storage(&g, |name| {
            Some(if name == tensor { bytes } else { 0 })
        });
        assert_eq!(stats.total_tensor_bytes, source.total_tensor_bytes);
        assert_eq!(stats.active_params, source.active_params);
        stats.active_bytes_per_token
    };
    let expert = "blk.2.ffn_gate_up_exps.weight";
    let visits = cfg.visit_schedule().iter().filter(|v| v.phys == 2).count();
    assert_eq!(visits, 3);
    let active = cfg.n_experts_used * visits;
    // 256 weights per expert: Q4_K and NVFP4 occupy the same space. Q8_0
    // expands either one, and converting Q8_0 back saves the same difference.
    let q4k = measure(expert, 144 * cfg.n_experts);
    let nvfp4 = measure(expert, 4 * 36 * cfg.n_experts);
    let q8 = measure(expert, 8 * 34 * cfg.n_experts);
    assert_eq!(q4k, 144 * active);
    assert_eq!(nvfp4, q4k);
    assert_eq!(q8 - nvfp4, 128 * active);
    assert_eq!(measure("blk.2.ffn_gate_up_exps.scale", 4 * cfg.n_experts), 4 * active);
    assert_eq!(measure("token_embd.weight", cfg.vocab_size * 64), 64);
    assert_eq!(measure("output.weight", 4096), 4096);
}

#[test]
fn mini_gguf_has_expected_layout() {
    let spec = MiniInkling2Spec::default();
    let g = open(&spec);
    let cfg = Inkling2Config::from_gguf(&g).unwrap();
    assert_eq!(cfg.arch, "inkling2_loop");
    assert_eq!(cfg.n_phys_layers, 8);
    // 8 physical layers plus two extra passes over the 4 core layers.
    assert_eq!(cfg.n_slots(), 16);
    assert_eq!(cfg.vocab_size, 320);
    assert_eq!(cfg.vocab_size_unpadded, 300);
    assert_ne!(cfg.rel_extent, cfg.sliding_window);

    let ty = |n: &str| g.tensor(n).unwrap_or_else(|| panic!("missing {n}")).ggml_type;
    assert_eq!(ty("blk.0.ffn_gate_up_exps.weight"), GgmlType::NVFP4);
    assert_eq!(ty("blk.0.ffn_down_exps.weight"), GgmlType::NVFP4);
    assert_eq!(ty("blk.6.ffn_gate_up_exps.weight"), GgmlType::Q8_0);
    assert_eq!(ty("blk.7.attn_gate.weight"), GgmlType::F8_E4M3);
    assert_eq!(ty("blk.3.loop_q_ctrl_down.weight"), GgmlType::F32);
    assert_eq!(ty("blk.0.attn_q.weight"), GgmlType::Q8_0);
    // Scale tensors of every accepted shape.
    assert_eq!(g.tensor("blk.0.attn_q.scale").unwrap().n_elements(), 1);
    assert_eq!(g.tensor("blk.1.attn_output.scale").unwrap().n_elements(), 64);
    assert_eq!(g.tensor("blk.2.ffn_gate_up_exps.scale").unwrap().n_elements(), 1);
    assert_eq!(g.tensor("blk.3.ffn_down_exps.scale").unwrap().n_elements(), 8);
    assert_eq!(g.tensor("blk.4.ffn_gate_up_exps.scale").unwrap().n_elements(), 128 * 8);
    // Layer 0 has no attention residual query, sliding layers have one, full layers three.
    assert!(g.tensor("blk.0.attn_res_query.weight").is_none());
    assert_eq!(g.tensor("blk.2.attn_res_query.weight").unwrap().dims[1], 1);
    assert_eq!(g.tensor("blk.3.attn_res_query.weight").unwrap().dims[1], 3);
    assert!(g.tensor("blk.3.attn_k_conv_proj.weight").is_some());
    assert!(g.tensor("blk.2.attn_k_conv_proj.weight").is_none());
    // Loop tensors only on the core.
    assert!(g.tensor("blk.1.loop_msg_query.weight").is_none());
    assert!(g.tensor("blk.5.loop_ffn_ctrl_forget.weight").is_some());
    assert!(g.tensor("blk.6.loop_msg_query.weight").is_none());

    let tok = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.vocab_size(), cfg.vocab_size_unpadded);
    assert!(CpuInkling2Model::from_gguf(g).is_ok());
}

/// Absolute tolerance on logits with a spread of about 3. The model computes in f32 with
/// quantized-row dot products, the reference in f64 on dequantized weights. The measured worst
/// difference over 40 positions of the loop model is 6e-6.
const LOGIT_TOL: f64 = 1e-4;

#[test]
fn model_matches_independent_reference_loop() {
    let spec = MiniInkling2Spec::default();
    let g = open(&spec);
    // Longer than the sliding window (8), the relative extent (10) and the log-scale floor (4).
    let tokens = test_tokens(40, spec.vocab_size_unpadded);
    let got = run_model(&g, &tokens);
    let want = seq_reference(&g, &tokens);
    let mut worst = 0.0f64;
    for (pos, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a.len(), spec.vocab_size_unpadded);
        let diff = max_abs_diff(a, b);
        assert!(diff < LOGIT_TOL, "pos {pos}: max |logit diff| = {diff}");
        worst = worst.max(diff);
        let arg_ref = b
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap()
            .0 as u32;
        assert_eq!(greedy_argmax(a), arg_ref, "pos {pos}");
    }
    // The logits must actually vary: a degenerate model would pass any tolerance.
    let spread = want[39].iter().cloned().fold(f64::MIN, f64::max)
        - want[39].iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread > 0.5, "logit spread {spread}");
    eprintln!("loop model: worst |logit diff| over 40 positions = {worst:.3e}, spread {spread:.2}");
}

#[test]
fn model_matches_independent_reference_no_loop() {
    let spec = MiniInkling2Spec::no_loop();
    let g = open(&spec);
    let cfg = Inkling2Config::from_gguf(&g).unwrap();
    assert_eq!(cfg.arch, "inkling2");
    assert!(!cfg.has_loop());
    assert_eq!(cfg.n_slots(), 8);
    assert!(cfg.visit_schedule().iter().all(|v| !v.has_messages && v.slot == v.phys));
    assert!(g.tensor("blk.3.loop_msg_query.weight").is_none());

    let tokens = test_tokens(24, spec.vocab_size_unpadded);
    let got = run_model(&g, &tokens);
    let want = seq_reference(&g, &tokens);
    for (pos, (a, b)) in got.iter().zip(&want).enumerate() {
        let diff = max_abs_diff(a, b);
        assert!(diff < LOGIT_TOL, "pos {pos}: max |logit diff| = {diff}");
    }
}

#[test]
fn model_matches_reference_without_scales_or_caps() {
    // No .scale tensors, no selection bias, no router scale, no soft cap, Q8_0 experts only.
    let spec = MiniInkling2Spec {
        with_scales: false,
        with_exp_probs_b: false,
        expert_weights_scale: 0.0,
        final_logit_softcap: 0.0,
        nvfp4_expert_layers: 0,
        seed: 77,
        ..MiniInkling2Spec::default()
    };
    let g = open(&spec);
    let tokens = test_tokens(20, spec.vocab_size_unpadded);
    let got = run_model(&g, &tokens);
    let want = seq_reference(&g, &tokens);
    for (pos, (a, b)) in got.iter().zip(&want).enumerate() {
        let diff = max_abs_diff(a, b);
        assert!(diff < LOGIT_TOL, "pos {pos}: max |logit diff| = {diff}");
    }
}

#[test]
fn loop_and_scales_change_the_output() {
    // Guards against a reference and a model that both ignore a feature.
    let base = MiniInkling2Spec::default();
    let tokens = test_tokens(6, base.vocab_size_unpadded);
    let a = run_model(&open(&base), &tokens);
    let no_scales = run_model(
        &open(&MiniInkling2Spec {
            with_scales: false,
            ..base.clone()
        }),
        &tokens,
    );
    let two_passes = run_model(
        &open(&MiniInkling2Spec {
            loop_count: 2,
            ..base.clone()
        }),
        &tokens,
    );
    let diff = |x: &Vec<Vec<f32>>, y: &Vec<Vec<f32>>| {
        x[5].iter().zip(&y[5]).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max)
    };
    assert!(diff(&a, &no_scales) > 1e-2);
    assert!(diff(&a, &two_passes) > 1e-2);
}

#[test]
fn sliding_window_trim_keeps_results() {
    // 300 tokens pushes every sliding-window slot past its trim threshold (window + 256).
    let spec = MiniInkling2Spec {
        context_length: 512,
        ..MiniInkling2Spec::default()
    };
    let g = open(&spec);
    let tokens = test_tokens(300, spec.vocab_size_unpadded);
    let model = CpuInkling2Model::from_gguf(Arc::clone(&g)).unwrap();
    let mut state = model.new_state();
    let mut last = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        if pos + 3 >= tokens.len() {
            last.push(model.forward_token(t, pos, &mut state).unwrap().logits);
        } else {
            model.forward_token_no_logits(t, pos, &mut state).unwrap();
        }
    }
    let cfg = model.config();
    for v in cfg.visit_schedule() {
        let s = &state.slots[v.slot];
        let n = s.keys.len() / cfg.kv_dim();
        assert_eq!(s.base_pos + n, tokens.len());
        if v.is_swa {
            assert!(s.base_pos > 0, "slot {} never trimmed", v.slot);
            assert!(n >= cfg.sliding_window);
        } else {
            assert_eq!(s.base_pos, 0);
        }
    }
    let want = seq_reference(&g, &tokens);
    for (i, a) in last.iter().enumerate() {
        let pos = tokens.len() - 3 + i;
        let diff = max_abs_diff(a, &want[pos]);
        assert!(diff < LOGIT_TOL, "pos {pos}: max |logit diff| = {diff}");
    }
}

#[test]
fn token_by_token_equals_multi_token() {
    let spec = MiniInkling2Spec::default();
    let g = open(&spec);
    let tokens = test_tokens(18, spec.vocab_size_unpadded);
    let single = run_model(&g, &tokens);

    let model = CpuInkling2Model::from_gguf(Arc::clone(&g)).unwrap();
    let mut state = model.new_state();
    let first = model.forward(&tokens[..7], 0, &mut state).unwrap();
    let second = model.forward(&tokens[7..], 7, &mut state).unwrap();
    assert_eq!(state.seq_len(), tokens.len());
    assert_eq!(state.token_history(), &tokens[..]);
    for (pos, out) in first.iter().chain(second.iter()).enumerate() {
        assert_eq!(out.logits, single[pos], "pos {pos}");
        assert_eq!(out.h_nextn.len(), spec.hidden_size);
    }
    // Position must be contiguous and tokens must be inside the tokenizer vocabulary.
    assert!(model.forward_token(1, 3, &mut state).is_err());
    assert!(model
        .forward_token(spec.vocab_size_unpadded as u32, state.seq_len(), &mut state)
        .is_err());
}

#[test]
fn snapshot_restore_replays_exactly() {
    let spec = MiniInkling2Spec::default();
    let g = open(&spec);
    let tokens = test_tokens(20, spec.vocab_size_unpadded);
    let model = CpuInkling2Model::from_gguf(Arc::clone(&g)).unwrap();
    let mut state = model.new_state();
    model.forward(&tokens[..12], 0, &mut state).unwrap();
    let snap = state.snapshot();

    let a = model.forward(&tokens[12..], 12, &mut state).unwrap();
    state.restore(&snap);
    assert_eq!(state.seq_len(), 12);
    let b = model.forward(&tokens[12..], 12, &mut state).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.logits, y.logits);
    }

    // A different continuation after the restore equals a fresh run of that sequence.
    state.restore(&snap);
    let mut alt = tokens[..12].to_vec();
    alt.extend_from_slice(&[5, 250, 17, 99]);
    let c = model.forward(&alt[12..], 12, &mut state).unwrap();
    let fresh = run_model(&g, &alt);
    for (i, out) in c.iter().enumerate() {
        assert_eq!(out.logits, fresh[12 + i]);
    }

    // reset returns to the empty state.
    state.reset();
    assert_eq!(state.seq_len(), 0);
    let d = model.forward(&tokens[..3], 0, &mut state).unwrap();
    assert_eq!(d[2].logits, fresh[2]);
}

#[test]
fn greedy_generate_and_taps() {
    let spec = MiniInkling2Spec::default();
    let g = open(&spec);
    let model = CpuInkling2Model::from_gguf(Arc::clone(&g)).unwrap();
    let prompt = test_tokens(6, spec.vocab_size_unpadded);

    let mut state = model.new_state();
    let gen = model.generate_greedy(&prompt, 8, &[], &mut state).unwrap();
    assert_eq!(gen.len(), 8);
    // The last generated token is returned but not fed back.
    assert_eq!(state.seq_len(), prompt.len() + 7);

    // Manual loop.
    let mut st2 = model.new_state();
    let mut logits = Vec::new();
    for (pos, &t) in prompt.iter().enumerate() {
        logits = model.forward_token(t, pos, &mut st2).unwrap().logits;
    }
    let mut manual = Vec::new();
    for i in 0..8 {
        let t = greedy_argmax(&logits);
        manual.push(t);
        if i < 7 {
            logits = model.forward_token(t, prompt.len() + i, &mut st2).unwrap().logits;
        }
    }
    assert_eq!(gen, manual);

    // A stop token ends generation and is included.
    let mut st3 = model.new_state();
    let stopped = model.generate_greedy(&prompt, 8, &[gen[2]], &mut st3).unwrap();
    let cut = gen.iter().position(|&t| t == gen[2]).unwrap();
    assert_eq!(stopped, gen[..=cut].to_vec());

    // Taps: two vectors per visit plus the final norm output, and they do not change the result.
    let mut st4: CpuInkling2State = model.new_state();
    st4.taps = Some(Vec::new());
    let mut out = None;
    for (pos, &t) in prompt.iter().enumerate() {
        out = Some(model.forward_token(t, pos, &mut st4).unwrap());
    }
    let out = out.unwrap();
    let taps = st4.taps.as_ref().unwrap();
    assert_eq!(taps.len(), 2 * model.config().n_visits() + 1);
    assert!(taps.iter().all(|t| t.len() == spec.hidden_size));
    assert_eq!(taps.last().unwrap(), &out.h_nextn);
    let plain = run_model(&g, &prompt);
    assert_eq!(out.logits, plain[prompt.len() - 1]);
}
