//! Grouped-query attention of Muse Glimmer 1.5 on the GPU neural accelerators (A19, M5 and later).
//! Shaders: `shaders/glimmer_nax.metal`, a separate library for iOS / macOS 26.0.
//!
//! The kernels replace `glm_attn_gqa16_flash` and `glm_attn_gqa16_flash_q8`. Like the matmuls of
//! [`crate::q4q_nax`] they are used only after they matched the kernels they replace on a small
//! input ([`crate::q4q_nax::NaxQuant::check_attention`]).

use std::sync::Arc;

use objc2_metal::MTLComputePipelineState;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::glimmer_ops::{GlimmerOps, GlmAttnParams, GLM_METAL_MAX_SPLITS as MAX_SPLITS, GLM_METAL_TREE_DEPTH as DEPTH};
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};
use crate::q4q_nax::{rel_err, xorshift};

/// Heads per key/value head, head size and keys per block of the kernels.
const GQA: u32 = 16;
const HD: u32 = 128;
const BLOCK: u32 = 64;
/// Simdgroups per key/value head that keep the GPU busy. Short windows split their keys to get there.
const UNITS: u32 = 64;
/// Largest relative RMS error allowed for any one query head at startup.
const MAX_CHECK_ERR: f64 = 5e-3;

/// Keys and values of a layer: INT8 with a half scale per row, or halves.
#[derive(Clone, Copy)]
pub struct KvViews<'a> {
    pub k: &'a BufferView,
    pub v: &'a BufferView,
    pub scales: Option<(&'a BufferView, &'a BufferView)>,
}

/// Attention kernels that passed their check on this device.
#[derive(Clone, Debug)]
pub struct NaxAttn {
    cache: Arc<PipelineCache>,
}

impl NaxAttn {
    /// Checks both cache formats for split and direct output. `Err` holds the reason why this device cannot use them.
    pub(crate) fn detect(cache: Arc<PipelineCache>) -> Result<Self, String> {
        let k = Self { cache };
        for q8 in [true, false] {
            match k.check(q8) {
                Ok(e) if e <= MAX_CHECK_ERR => {}
                Ok(e) => return Err(format!("attention is off by {e:.0e}")),
                // The app has room for a short reason. Keep the library or function name.
                Err(MetalError::ShaderCompile { library, .. }) => return Err(format!("{library} missing or invalid")),
                Err(MetalError::FunctionLookup { name, .. }) => return Err(format!("missing {name}")),
                Err(MetalError::PipelineCreation { name, .. }) => return Err(format!("{name} failed")),
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(k)
    }

    /// Whether [`NaxAttn::attn`] can run this pass: 16 heads of 128 per key/value head, one user,
    /// and a cache of whole blocks.
    pub fn takes(p: &GlmAttnParams) -> bool {
        if p.hd != HD || p.n_kv_heads == 0 || !matches!(p.mode, 0 | 2) || !(1..=BLOCK).contains(&p.n_tok) {
            return false;
        }
        let Some(width) = p.n_heads.checked_mul(HD) else {
            return false;
        };
        let Some(end) = p.pos0.checked_add(p.n_tok) else {
            return false;
        };
        // The first query needs the oldest key. The entire chunk is already in
        // the ring, except in tree mode where new nodes have their own storage.
        let first = if p.is_swa != 0 && p.sliding_window > 0 {
            (p.pos0 + 1).saturating_sub(p.sliding_window)
        } else {
            0
        };
        let ring_end = if p.mode == 2 { p.pos0 } else { end };
        p.n_kv_heads.checked_mul(GQA) == Some(p.n_heads)
            && p.kv_dim == p.n_kv_heads * HD
            && [p.q_stride, p.gate_stride, p.out_stride]
                .into_iter()
                .all(|s| s >= width && s.is_multiple_of(4))
            && p.q_stride.checked_mul(p.n_tok).is_some()
            && p.kv_slot_stride > 0
            && (p.kv_slot_stride / p.kv_dim).is_multiple_of(BLOCK)
            && p.kv_slot_stride.is_multiple_of(p.kv_dim)
            && ring_end - first <= p.kv_slot_stride / p.kv_dim
            && ring_end.checked_add(BLOCK - 1).is_some()
    }

    /// Key ranges of a pass. `part_bytes` is the room for their partial results.
    fn splits(p: &GlmAttnParams, part_bytes: usize) -> u32 {
        let last = p.pos0 + p.n_tok;
        let keys = if p.is_swa != 0 && p.sliding_window > 0 {
            last.min(p.sliding_window.saturating_add(BLOCK))
        } else {
            last
        };
        let room = part_bytes / (p.n_tok as usize * p.n_heads as usize * (HD + 2) as usize * 4);
        (UNITS / p.n_tok)
            .min(keys.div_ceil(BLOCK))
            .min(room.min(MAX_SPLITS as usize) as u32)
            .max(1)
    }

    /// Half-precision alternative to `GlimmerOps::attn_gated` and `attn_gated_q8`. [`NaxAttn::takes`]
    /// must hold. `qh` is scratch for `n_tok * q_stride` halves. Value rows behind the last key may
    /// be read, so halves there must be finite. `p.n_splits` is ignored.
    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        cmd: &CommandBatch<'_>,
        q: &BufferView,
        qh: &BufferView,
        kv: KvViews<'_>,
        node: KvViews<'_>,
        meta: &BufferView,
        partials: &BufferView,
        gate: &BufferView,
        out: &BufferView,
        mut p: GlmAttnParams,
    ) -> Result<(), MetalError> {
        if !Self::takes(&p) || kv.scales.is_some() != node.scales.is_some() {
            return Err(MetalError::InvalidParams(format!("nax attention: {p:?}")));
        }
        let n_q = p.n_tok * p.q_stride;
        let fits = |v: &BufferView, bytes: usize, align: usize| v.len >= bytes && v.offset.is_multiple_of(align);
        let kv_fits = |v: KvViews<'_>, elems: usize| {
            let bytes = if v.scales.is_some() { 1 } else { 2 };
            fits(v.k, elems * bytes, 16)
                && fits(v.v, elems * bytes, 16)
                && v.scales.is_none_or(|(ks, vs)| {
                    let bytes = elems / HD as usize * 2;
                    fits(ks, bytes, 2) && fits(vs, bytes, 2)
                })
        };
        let ring_elems = (p.slot0 as usize + 1).checked_mul(p.kv_slot_stride as usize);
        if !fits(q, 4 * n_q as usize, 16)
            || !fits(qh, 2 * n_q as usize, 16)
            || !fits(gate, 4 * p.n_tok as usize * p.gate_stride as usize, 16)
            || !fits(out, 4 * p.n_tok as usize * p.out_stride as usize, 16)
            || !ring_elems.is_some_and(|n| n <= usize::MAX / 2 && kv_fits(kv, n))
            || (p.mode == 2
                && (!kv_fits(node, (BLOCK * p.kv_dim) as usize)
                    || !fits(meta, (BLOCK as usize + DEPTH * p.n_tok as usize) * 4, 4)))
        {
            return Err(MetalError::InvalidParams(format!("nax attention buffers: {p:?}")));
        }
        p.n_splits = Self::splits(&p, partials.len);

        let suite = ShaderSuite::GlimmerNax;
        let pso = self.cache.get_pipeline(PipelineKey::simple(suite, "glm_nax_q"))?;
        if pso.maxTotalThreadsPerThreadgroup() < 256 {
            return Err(MetalError::InvalidParams("glm_nax_q needs 256 threads".into()));
        }
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, qh);
        cmd.set_bytes(2, &p.scale);
        cmd.set_bytes(3, &(n_q / 4));
        cmd.dispatch_threadgroups([(n_q / 4).div_ceil(256), 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let name = if kv.scales.is_some() {
            "glm_nax_attn_q8"
        } else {
            "glm_nax_attn_f16"
        };
        let pso = self.cache.get_pipeline(PipelineKey::simple(suite, name))?;
        if pso.threadExecutionWidth() != 32 || pso.maxTotalThreadsPerThreadgroup() < 128 {
            return Err(MetalError::InvalidParams(format!("{name} needs 4 simdgroups of 32")));
        }
        cmd.set_pipeline(&pso);
        cmd.set_view(0, qh);
        cmd.set_view(1, kv.k);
        cmd.set_view(2, kv.v);
        cmd.set_view(5, node.k);
        cmd.set_view(6, node.v);
        // The kernel for halves does not read the scales.
        let ((ks, vs), (node_ks, node_vs)) = (kv.scales.unwrap_or((kv.k, kv.v)), node.scales.unwrap_or((node.k, node.v)));
        cmd.set_view(3, ks);
        cmd.set_view(4, vs);
        cmd.set_view(7, node_ks);
        cmd.set_view(8, node_vs);
        cmd.set_view(9, meta);
        cmd.set_view(10, partials);
        cmd.set_view(11, gate);
        cmd.set_view(12, out);
        cmd.set_bytes(13, &p);
        cmd.set_threadgroup_memory(0, (4 * GQA * BLOCK * 2) as usize);
        cmd.dispatch_threadgroups([(p.n_kv_heads * p.n_splits * p.n_tok).div_ceil(4), 1, 1], [128, 1, 1]);
        if p.n_splits > 1 {
            cmd.memory_barrier_buffers();
            let pso = self
                .cache
                .get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_attn_merge"))?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, partials);
            cmd.set_view(1, gate);
            cmd.set_view(2, out);
            cmd.set_bytes(3, &p);
            cmd.dispatch_threadgroups([p.n_heads, p.n_tok, 1], [32, 1, 1]);
        }
        Ok(())
    }

    /// Error of a pass whose keys wrap around the ring and are split, on random inputs.
    fn check(&self, q8: bool) -> Result<f64, MetalError> {
        let p = GlmAttnParams {
            n_tok: 5,
            n_heads: 2 * GQA,
            n_kv_heads: 2,
            hd: HD,
            q_stride: 2 * GQA * HD,
            gate_stride: 2 * GQA * HD,
            out_stride: 2 * GQA * HD,
            kv_dim: 2 * HD,
            kv_slot_stride: 3 * BLOCK * 2 * HD,
            pos0: 230,
            slot0: 0,
            sliding_window: 2 * BLOCK,
            is_swa: 1,
            mode: 0,
            n_splits: 0,
            scale: (HD as f32).sqrt().recip(),
        };
        let (_, split) = self.compare(q8, p, &[])?;
        // Exercise the full-context path as well as the wrapped window above.
        // The short tree writes the gated output directly, without a merge.
        let tree = GlmAttnParams { mode: 2, pos0: 23, is_swa: 0, ..p };
        let (_, direct) = self.compare(q8, tree, &[0, 0, 0, 1, 2])?;
        Ok(split.max(direct))
    }

    /// Overall and worst per-head relative RMS errors against the usual kernel.
    /// `parents[i] < i` describes the tree of a pass with `mode == 2`.
    fn compare(&self, q8: bool, mut p: GlmAttnParams, parents: &[usize]) -> Result<(f64, f64), MetalError> {
        let dev = self.cache.device();
        let mut next = xorshift(p.pos0 as u64);
        let mut random = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale)
                .collect()
        };
        let (n_q, rows) = (
            (p.n_tok * p.q_stride) as usize,
            ((p.slot0 + 1) * p.kv_slot_stride / p.kv_dim) as usize,
        );

        // Keys, values and their scales, for the ring and for the tree nodes.
        let mut kv = vec![];
        for n in [rows, rows, BLOCK as usize, BLOCK as usize] {
            let v = random(n * p.kv_dim as usize, 1.0);
            let scales: Vec<half::f16> = random(n * p.n_kv_heads as usize, 0.5)
                .iter()
                .map(|x| half::f16::from_f32((1.0 + x) / 127.0))
                .collect();
            let v = if q8 {
                dev.alloc_shared_init(&v.iter().map(|x| (x * 127.0) as i8).collect::<Vec<_>>(), None)?
            } else {
                dev.alloc_shared_init(&v.iter().map(|&x| half::f16::from_f32(x)).collect::<Vec<_>>(), None)?
            };
            kv.push((v.full_view(), dev.alloc_shared_init(&scales, None)?.full_view()));
        }
        let views = |i: usize| KvViews {
            k: &kv[i].0,
            v: &kv[i + 1].0,
            scales: q8.then_some((&kv[i].1, &kv[i + 1].1)),
        };
        let (ring, node) = (views(0), views(2));

        let mut meta = vec![0u32; BLOCK as usize * (1 + DEPTH)];
        for (i, &parent) in parents.iter().enumerate() {
            let row = BLOCK as usize + i * DEPTH;
            if i > 0 {
                meta[i] = meta[parent] + 1;
                meta.copy_within(BLOCK as usize + parent * DEPTH..BLOCK as usize + (parent + 1) * DEPTH, row);
            }
            let depth = meta[i] as usize;
            meta[row + depth] = i as u32;
        }

        let meta = dev.alloc_shared_init(&meta, None)?.full_view();
        let q = dev.alloc_shared_init(&random(n_q, 5.0), None)?.full_view();
        let gate = dev
            .alloc_shared_init(&random((p.n_tok * p.gate_stride) as usize, 2.0), None)?
            .full_view();
        let qh = dev.alloc_private(2 * n_q, None)?.full_view();
        p.n_splits = GlimmerOps::choose_splits_gqa(p.pos0 + p.n_tok, p.n_tok, p.n_heads, p.n_kv_heads, p.hd, p.mode);
        let room = p.n_tok * p.n_heads * (HD + 2) * 4 * p.n_splits.max(Self::splits(&p, usize::MAX));
        let part = dev.alloc_private(room as usize, None)?.full_view();

        let mut got = vec![];
        for nax in [true, false] {
            let y = dev.alloc_shared_zeroed((p.n_tok * p.out_stride * 4) as usize, None)?;
            let out = y.full_view();
            let cmd = CommandBatch::begin(dev, None, Some("glm_nax_check"))?;
            if nax {
                self.attn(&cmd, &q, &qh, ring, node, &meta, &part, &gate, &out, p)?;
            } else {
                let ops = GlimmerOps::new(self.cache.clone());
                match (ring.scales, node.scales) {
                    (Some((ks, vs)), Some((nks, nvs))) => ops.attn_gated_q8(
                        &cmd, &q, ring.k, ring.v, ks, vs, node.k, node.v, nks, nvs, &meta, &part, &gate, &out, p,
                    )?,
                    _ => ops.attn_gated(&cmd, &q, ring.k, ring.v, node.k, node.v, &meta, &part, &gate, &out, p)?,
                }
            }
            cmd.commit_and_wait()?;
            got.push(y.read_vec::<f32>((p.n_tok * p.out_stride) as usize));
        }
        // Averaging over all tokens and heads can hide a broken tail lane.
        let want: Vec<_> = got[1].iter().map(|&x| x as f64).collect();
        let worst = got[0]
            .chunks(HD as usize)
            .zip(want.chunks(HD as usize))
            .map(|(g, w)| rel_err(g, w))
            .fold(0.0, f64::max);
        Ok((rel_err(&got[0], &want), worst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::MetalDevice;
    use crate::pipeline::QuantType;
    use crate::q4q_nax::NaxQuant;

    /// `None` on a machine without the accelerators, where the tests have nothing to run.
    fn nax() -> Option<NaxAttn> {
        let dev = MetalDevice::system_default().ok()?;
        let mut nax = NaxQuant::new(Arc::new(PipelineCache::new(dev)), true).ok()?;
        nax.check_weights(&[(QuantType::Q4K, false)]);
        Some(nax.check_attention(&[]).unwrap())
    }

    fn params(n_tok: u32, pos0: u32, rows: u32, swa: bool) -> GlmAttnParams {
        let d = 2 * GQA * HD;
        GlmAttnParams {
            n_tok,
            n_heads: 2 * GQA,
            n_kv_heads: 2,
            hd: HD,
            q_stride: d,
            gate_stride: d,
            out_stride: d,
            kv_dim: 2 * HD,
            kv_slot_stride: rows * 2 * HD,
            pos0,
            sliding_window: 2048,
            is_swa: swa as u32,
            scale: (HD as f32).sqrt().recip(),
            ..Default::default()
        }
    }

    #[test]
    fn clearing_new_value_rows_preserves_the_prefix() {
        let Ok(dev) = MetalDevice::system_default() else { return };
        let buf = dev.alloc_shared_init(&[u32::MAX; 32], None).unwrap();
        assert!(dev.zero_buffers(&[(&buf, 1)]).is_err());
        assert!(dev.zero_buffers(&[(&buf, 132)]).is_err());
        dev.zero_buffers(&[(&buf, 16)]).unwrap();
        let values = buf.read_vec::<u32>(32);
        assert_eq!(values[..4], [u32::MAX; 4]);
        assert_eq!(values[4..], [0; 28]);
    }

    #[test]
    fn windows_match_the_usual_kernels() {
        let Some(k) = nax() else { return };
        // Tokens, position, rows of the cache, sliding window.
        for (t, pos, rows, swa) in [
            (1, 0, 512, true),
            (1, 63, 64, false),
            (1, 64, 128, false),
            (63, 1, 64, false),
            (1, 700, 1024, true),
            (3, 63, 512, true),
            (8, 2045, 2112, true),
            (16, 2100, 2112, true),
            (64, 4032, 2112, true),
            (64, 3000, 4096, true),
            (1, 3999, 4096, true),
            (64, 0, 512, false),
            (7, 505, 512, false),
            (64, 4032, 4096, false),
        ] {
            for q8 in [true, false] {
                let (e, worst) = k.compare(q8, params(t, pos, rows, swa), &[]).unwrap();
                assert!(
                    e < 1.5e-3 && worst <= MAX_CHECK_ERR,
                    "T{t} pos {pos} of {rows} rows, window {swa}, INT8 {q8}: {e:.1e}, worst head {worst:.1e}"
                );
            }
        }
        // Odd group counts leave inactive simdgroups in the last threadgroup.
        for groups in [1, 3] {
            let width = groups * GQA * HD;
            let p = GlmAttnParams {
                n_heads: groups * GQA,
                n_kv_heads: groups,
                q_stride: width,
                gate_stride: width,
                out_stride: width,
                kv_dim: groups * HD,
                kv_slot_stride: 128 * groups * HD,
                ..params(3, 61, 128, false)
            };
            for q8 in [true, false] {
                let (e, worst) = k.compare(q8, p, &[]).unwrap();
                assert!(e < 1.5e-3 && worst <= MAX_CHECK_ERR, "{groups} groups, INT8 {q8}: {e:.1e}, worst head {worst:.1e}");
            }
        }
        // Second user of a batch engine.
        let (e, worst) = k
            .compare(
                true,
                GlmAttnParams {
                    slot0: 1,
                    sliding_window: 256,
                    ..params(16, 600, 512, true)
                },
                &[],
            )
            .unwrap();
        assert!(e < 1.5e-3 && worst <= MAX_CHECK_ERR, "slot 1: {e:.1e}, worst head {worst:.1e}");
    }

    #[test]
    fn trees_match_the_usual_kernels() {
        let Some(k) = nax() else { return };
        let wide: Vec<usize> = (0..64usize).map(|i| i.saturating_sub(1) / 3).collect();
        let chain: Vec<usize> = (0..8usize).map(|i| i.saturating_sub(1)).collect();
        for parents in [&wide[..], &wide[..16], &chain[..]] {
            for (pos, rows, swa) in [
                (0, 512, true),
                (100, 512, false),
                (2047, 2112, true),
                (3000, 2112, true),
                (3000, 4096, true),
            ] {
                for q8 in [true, false] {
                    let p = GlmAttnParams {
                        mode: 2,
                        ..params(parents.len() as u32, pos, rows, swa)
                    };
                    let (e, worst) = k.compare(q8, p, parents).unwrap();
                    assert!(
                        e < 1.5e-3 && worst <= MAX_CHECK_ERR,
                        "tree of {} at {pos} of {rows} rows, window {swa}, INT8 {q8}: {e:.1e}, worst head {worst:.1e}",
                        parents.len()
                    );
                }
            }
        }
    }

    #[test]
    fn leaves_other_shapes_to_the_usual_kernels() {
        let p = params(8, 100, 512, true);
        assert!(NaxAttn::takes(&p));
        assert!(!NaxAttn::takes(&GlmAttnParams { mode: 1, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { n_tok: 0, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { n_tok: 65, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { n_heads: 16, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { hd: 64, ..p }));
        assert!(!NaxAttn::takes(&params(8, 100, 500, true)));
        assert!(!NaxAttn::takes(&params(8, 510, 512, false)));
        assert!(!NaxAttn::takes(&GlmAttnParams { mode: 3, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { out_stride: 32, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams {
            n_kv_heads: u32::MAX,
            ..p
        }));
    }

    #[test]
    fn the_ring_must_hold_all_live_keys() {
        // A chunk of two overwrites the first query's oldest key in a 64-row ring.
        let p = GlmAttnParams { sliding_window: 64, ..params(1, 200, 64, true) };
        assert!(NaxAttn::takes(&p));
        assert!(!NaxAttn::takes(&GlmAttnParams { n_tok: 2, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { sliding_window: 0, ..p }));
        assert!(!NaxAttn::takes(&GlmAttnParams { pos0: u32::MAX - 1, ..p }));
        // The root token and its children are in a separate node buffer.
        let tree = GlmAttnParams { mode: 2, n_tok: 8, sliding_window: 65, ..p };
        assert!(NaxAttn::takes(&tree));
        assert!(!NaxAttn::takes(&GlmAttnParams { sliding_window: 66, ..tree }));
    }

    #[test]
    fn splits_fit_the_partial_results() {
        let one = (2 * GQA * (HD + 2) * 4) as usize;
        for t in 1..=BLOCK {
            for pos in [0, 100, 4000] {
                let p = params(t, pos, 4096, false);
                let s = NaxAttn::splits(&p, 1 << 30);
                assert!((1..=MAX_SPLITS).contains(&s) && s * t <= UNITS.max(t));
                assert_eq!(NaxAttn::splits(&p, one * t as usize), 1);
            }
        }
        assert_eq!(NaxAttn::splits(&params(1, 4000, 4096, false), one * 3), 3);
    }
}
