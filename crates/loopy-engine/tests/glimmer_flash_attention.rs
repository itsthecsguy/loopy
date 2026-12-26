#![cfg(target_os = "macos")]
//! Keep this comparison in its own test executable. It toggles the process-wide
//! `LOOPY_GLIMMER_FLASH_ATTN` flag between passes. Other Glimmer tests rely on a
//! consistent kernel choice across model loads and exact logit comparisons.

#[test]
fn flash_attn_gqa16_and_dfl_match_split_exact() {
    use loopy_metal::glimmer_dflash2::{DflBlockAttnParams, GlimmerDFlash2Ops};
    use loopy_metal::glimmer_ops::{GlmAttnParams, GlimmerOps};
    use loopy_metal::{CommandBatch, MetalDevice, PipelineCache};
    use std::sync::Arc;

    let dev = MetalDevice::system_default().unwrap();
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache.clone());
    let dfl_ops = GlimmerDFlash2Ops::new(cache);

    let mut seed = 1337u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    };

    // 1. Target GQA-16 FlashAttention (32 heads, 2 kv_heads, hd=128) across modes 0, 1, 2 (SWA + Full).
    let (n_heads, n_kv, hd) = (32usize, 2usize, 128usize);
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let max_tok = 16usize;
    let kv_cap = 320usize;
    let n_slots = 4usize;

    let q_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f() * 0.5).collect();
    let g_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f()).collect();
    let kv_k_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let kv_v_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nk_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nv_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();

    let q_v = dev.alloc_shared_init(&q_data, None).unwrap().full_view();
    let g_v = dev.alloc_shared_init(&g_data, None).unwrap().full_view();
    let kv_k_v = dev.alloc_shared_init(&kv_k_data, None).unwrap().full_view();
    let kv_v_v = dev.alloc_shared_init(&kv_v_data, None).unwrap().full_view();
    let nk_v = dev.alloc_shared_init(&nk_data, None).unwrap().full_view();
    let nv_v = dev.alloc_shared_init(&nv_data, None).unwrap().full_view();
    let part_v = dev
        .alloc_shared_zeroed(GlimmerOps::attn_partial_floats(max_tok, n_heads, hd) * 4, None)
        .unwrap()
        .full_view();
    let out_ref_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();
    let out_fl_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();

    // Build tree meta (mode=2) for 13 nodes with branching parents.
    let parents: [usize; 13] = [0, 0, 1, 2, 1, 4, 0, 6, 7, 3, 9, 5, 10];
    let mut tree_meta = vec![0u32; 64 + 64 * 32];
    let mut depths = [0u32; 13];
    for t in 0..13 {
        if t > 0 {
            depths[t] = depths[parents[t]] + 1;
        }
        tree_meta[t] = depths[t];
        let mut chain = Vec::new();
        let mut cur = t;
        loop {
            chain.push(cur as u32);
            if cur == 0 {
                break;
            }
            cur = parents[cur];
        }
        chain.reverse();
        for (d, &nid) in chain.iter().enumerate() {
            tree_meta[64 + t * 32 + d] = nid;
        }
    }
    let tree_meta_v = dev.alloc_shared_init(&tree_meta, None).unwrap().full_view();

    // Build batch meta (mode=1) for 4 slots at different positions.
    let mut batch_meta = vec![0u32; 128];
    for s in 0..4 {
        batch_meta[s] = s as u32;
        batch_meta[64 + s] = (40 + s * 61) as u32;
    }
    let batch_meta_v = dev.alloc_shared_init(&batch_meta, None).unwrap().full_view();

    let scale = 1.0f32 / (hd as f32).sqrt();
    for &(mode, n_tok, pos0, is_swa, sw, n_splits) in &[
        (0u32, 1u32, 180u32, 0u32, 128u32, 1u32),
        (0, 8, 200, 0, 128, 1),
        (0, 11, 200, 1, 128, 1),
        (0, 11, 200, 0, 128, 4),
        (0, 16, 200, 1, 128, 2),
        (1, 4, 0, 1, 128, 1),
        (1, 4, 0, 0, 128, 4),
        (2, 13, 190, 0, 128, 1),
        (2, 13, 190, 1, 128, 4),
    ] {
        let meta_v = if mode == 1 { &batch_meta_v } else { &tree_meta_v };
        let p = GlmAttnParams {
            n_tok,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            hd: hd as u32,
            q_stride: q_dim as u32,
            gate_stride: q_dim as u32,
            out_stride: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (kv_cap * kv_dim) as u32,
            pos0,
            slot0: 0,
            sliding_window: sw,
            is_swa,
            mode,
            n_splits,
            scale,
        };
        std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_ref")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_ref_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_fl")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_fl_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        let r = out_ref_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let f = out_fl_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_d < 2e-3,
            "glm_attn_gqa16_flash mismatch mode={mode} n={n_tok} swa={is_swa} sp={n_splits}: max_diff={max_d}"
        );
    }

    // 1b. Target GQA-16 INT8 FlashAttention vs split_q8 across modes 0 & 2 (SWA + Full).
    {
        let kv_k_q8_data: Vec<i8> = (0..n_slots * kv_cap * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let kv_v_q8_data: Vec<i8> = (0..n_slots * kv_cap * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let kv_ks_data: Vec<u16> = (0..n_slots * kv_cap * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let kv_vs_data: Vec<u16> = (0..n_slots * kv_cap * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let nk_q8_data: Vec<i8> = (0..max_tok * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let nv_q8_data: Vec<i8> = (0..max_tok * kv_dim)
            .map(|_| (next_f() * 120.0).round() as i8)
            .collect();
        let nks_data: Vec<u16> = (0..max_tok * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();
        let nvs_data: Vec<u16> = (0..max_tok * n_kv)
            .map(|_| half::f16::from_f32(0.004 + next_f().abs() * 0.003).to_bits())
            .collect();

        let kv_kq_v = dev.alloc_shared_init(&kv_k_q8_data, None).unwrap().full_view();
        let kv_vq_v = dev.alloc_shared_init(&kv_v_q8_data, None).unwrap().full_view();
        let kv_ks_v = dev.alloc_shared_init(&kv_ks_data, None).unwrap().full_view();
        let kv_vs_v = dev.alloc_shared_init(&kv_vs_data, None).unwrap().full_view();
        let nkq_v = dev.alloc_shared_init(&nk_q8_data, None).unwrap().full_view();
        let nvq_v = dev.alloc_shared_init(&nv_q8_data, None).unwrap().full_view();
        let nks_v = dev.alloc_shared_init(&nks_data, None).unwrap().full_view();
        let nvs_v = dev.alloc_shared_init(&nvs_data, None).unwrap().full_view();

        for &(mode, n_tok, pos0, is_swa, sw, n_splits) in &[
            (0u32, 8u32, 200u32, 0u32, 128u32, 1u32),
            (0, 16, 200, 1, 128, 4),
            (2, 13, 190, 0, 128, 1),
            (2, 13, 190, 1, 128, 4),
        ] {
            let p = GlmAttnParams {
                n_tok,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                hd: hd as u32,
                q_stride: q_dim as u32,
                gate_stride: q_dim as u32,
                out_stride: q_dim as u32,
                kv_dim: kv_dim as u32,
                kv_slot_stride: (kv_cap * kv_dim) as u32,
                pos0,
                slot0: 0,
                sliding_window: sw,
                is_swa,
                mode,
                n_splits,
                scale,
            };
            std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
            let cmd = CommandBatch::begin(&dev, None, Some("attn_q8_ref")).unwrap();
            ops.attn_gated_q8(
                &cmd, &q_v, &kv_kq_v, &kv_vq_v, &kv_ks_v, &kv_vs_v, &nkq_v, &nvq_v, &nks_v, &nvs_v,
                &tree_meta_v, &part_v, &g_v, &out_ref_v, p,
            ).unwrap();
            cmd.commit_and_wait().unwrap();

            std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
            let cmd = CommandBatch::begin(&dev, None, Some("attn_q8_fl8")).unwrap();
            ops.attn_gated_q8(
                &cmd, &q_v, &kv_kq_v, &kv_vq_v, &kv_ks_v, &kv_vs_v, &nkq_v, &nvq_v, &nks_v, &nvs_v,
                &tree_meta_v, &part_v, &g_v, &out_fl_v, p,
            ).unwrap();
            cmd.commit_and_wait().unwrap();

            let r = out_ref_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
            let f = out_fl_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
            let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_d < 2e-3,
                "glm_attn_gqa16_flash_q8 mismatch mode={mode} n={n_tok} swa={is_swa} sp={n_splits}: max_diff={max_d}"
            );
        }
    }

    // 2. DFlash-2 GQA-2 and GQA-4 FlashAttention (hd=128) for n_block=8 & 16 (SWA + Full).
    for &(dh, dkv) in &[(16usize, 8usize), (32usize, 8usize)] {
        let dq_dim = dh * hd;
        let dkv_dim = dkv * hd;
        let dq_v = dev.alloc_shared_init(&(0..16 * dq_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dck_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dcv_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbk_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbv_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dpart_v = dev.alloc_shared_zeroed(GlimmerOps::attn_partial_floats(16, dh, hd) * 4, None).unwrap().full_view();
        let dref_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();
        let dfl_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();

        for &(n_block, n_ctx, is_swa) in &[(8u32, 190u32, 0u32), (16, 190, 0), (16, 190, 1)] {
            let dp = DflBlockAttnParams {
                n_block,
                n_ctx,
                n_heads: dh as u32,
                n_kv_heads: dkv as u32,
                hd: hd as u32,
                kv_dim: dkv_dim as u32,
                sliding_window: 128,
                is_swa,
                n_splits: 2,
                scale,
                ctx_cap: 0,
                _pad1: 0,
            };
            std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_ref")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dref_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_fl")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dfl_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            let r = dref_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let f = dfl_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_d < 2e-3,
                "dfl_block_attn_flash mismatch dh={dh} dkv={dkv} n_block={n_block} swa={is_swa}: max_diff={max_d}"
            );
        }
    }

    // 3. DFlash-2 INT8 KV (`dfl_qk_norm_rope_neox_q8`, `dfl_block_attn_split_q8`,
    //    `dfl_block_attn_flash_q8`) parity vs FP16 reference including SWA ring wrap!
    {
        use loopy_metal::glimmer_dflash2::DflQkRopeParams;
        let (dh, dkv) = (32usize, 8usize);
        let dq_dim = dh * hd;
        let dkv_dim = dkv * hd;
        let n_ctx = 190usize;
        let ctx_cap = 160usize; // forces ring-buffer wrap for SWA!
        let n_block = 16usize;

        let inj_k_data: Vec<f32> = (0..n_ctx * dkv_dim).map(|_| next_f()).collect();
        let inj_v_data: Vec<f32> = (0..n_ctx * dkv_dim).map(|_| next_f()).collect();
        let q_norm_data: Vec<f32> = (0..hd).map(|i| 0.8 + 0.002 * i as f32).collect();
        let k_norm_data: Vec<f32> = (0..hd).map(|i| 0.9 + 0.002 * i as f32).collect();
        let rope_data: Vec<f32> = (0..hd / 2)
            .map(|i| (500_000.0f64).powf(-2.0 * (i as f64) / (hd as f64)) as f32)
            .collect();
        let dq_data: Vec<f32> = (0..n_block * dq_dim).map(|_| next_f() * 0.5).collect();
        let dbk_data: Vec<f32> = (0..n_block * dkv_dim).map(|_| next_f() * 0.5).collect();
        let dbv_data: Vec<f32> = (0..n_block * dkv_dim).map(|_| next_f() * 0.5).collect();

        let q_norm_v = dev.alloc_shared_init(&q_norm_data, None).unwrap().full_view();
        let k_norm_v = dev.alloc_shared_init(&k_norm_data, None).unwrap().full_view();
        let rope_v = dev.alloc_shared_init(&rope_data, None).unwrap().full_view();
        let dq_v = dev.alloc_shared_init(&dq_data, None).unwrap().full_view();
        let dbk_v = dev.alloc_shared_init(&dbk_data, None).unwrap().full_view();
        let dbv_v = dev.alloc_shared_init(&dbv_data, None).unwrap().full_view();
        let dpart_v = dev
            .alloc_shared_zeroed(GlimmerOps::attn_partial_floats(n_block, dh, hd) * 4, None)
            .unwrap()
            .full_view();

        let inj_k_f16 = dev.alloc_shared_init(&inj_k_data, None).unwrap().full_view();
        let inj_v_f16 = dev.alloc_shared_init(&inj_v_data, None).unwrap().full_view();
        let ctx_k_f16 = dev.alloc_private(ctx_cap * dkv_dim * 2, None).unwrap().full_view();
        let ctx_v_f16 = dev.alloc_private(ctx_cap * dkv_dim * 2, None).unwrap().full_view();
        let out_f16 = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();

        let inj_k_q8 = dev.alloc_shared_init(&inj_k_data, None).unwrap().full_view();
        let inj_v_q8 = dev.alloc_shared_init(&inj_v_data, None).unwrap().full_view();
        let ctx_k_q8 = dev.alloc_private(ctx_cap * dkv_dim, None).unwrap().full_view();
        let ctx_v_q8 = dev.alloc_private(ctx_cap * dkv_dim, None).unwrap().full_view();
        let ctx_ks_q8 = dev.alloc_private(ctx_cap * dkv * 2, None).unwrap().full_view();
        let ctx_vs_q8 = dev.alloc_private(ctx_cap * dkv * 2, None).unwrap().full_view();
        let out_q8_split = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();
        let out_q8_flash = dev.alloc_shared_zeroed(n_block * dq_dim * 4, None).unwrap().full_view();

        let qkp = DflQkRopeParams {
            n_tok: n_ctx as u32,
            n_heads: dh as u32,
            n_kv_heads: dkv as u32,
            hd: hd as u32,
            rope_dim: hd as u32,
            pos0: 0,
            kv_dim: dkv_dim as u32,
            inject_mode: 1,
            eps: 1e-5,
            ctx_cap: ctx_cap as u32,
            ..Default::default()
        };
        let dp = DflBlockAttnParams {
            n_block: n_block as u32,
            n_ctx: n_ctx as u32,
            n_heads: dh as u32,
            n_kv_heads: dkv as u32,
            hd: hd as u32,
            kv_dim: dkv_dim as u32,
            sliding_window: 128,
            is_swa: 1,
            n_splits: 2,
            scale,
            ctx_cap: ctx_cap as u32,
            _pad1: 0,
        };

        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_ref")).unwrap();
        let mut off = 0usize;
        while off < n_ctx {
            let cnt = (n_ctx - off).min(64);
            let k_slice = inj_k_f16.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let v_slice = inj_v_f16.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let mut chunk_qkp = qkp;
            chunk_qkp.n_tok = cnt as u32;
            chunk_qkp.pos0 = off as u32;
            dfl_ops
                .qk_norm_rope_neox(&cmd, &k_slice, &k_slice, &v_slice, &q_norm_v, &k_norm_v, &rope_v, &ctx_k_f16, &ctx_v_f16, chunk_qkp)
                .unwrap();
            cmd.memory_barrier_buffers();
            off += cnt;
        }
        dfl_ops
            .block_attn(&cmd, &dq_v, &ctx_k_f16, &ctx_v_f16, &dbk_v, &dbv_v, &dpart_v, &out_f16, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_split")).unwrap();
        let mut off = 0usize;
        while off < n_ctx {
            let cnt = (n_ctx - off).min(64);
            let k_slice = inj_k_q8.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let v_slice = inj_v_q8.slice(off * dkv_dim * 4, cnt * dkv_dim * 4);
            let mut chunk_qkp = qkp;
            chunk_qkp.n_tok = cnt as u32;
            chunk_qkp.pos0 = off as u32;
            dfl_ops
                .qk_norm_rope_neox_q8(&cmd, &k_slice, &k_slice, &v_slice, &q_norm_v, &k_norm_v, &rope_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, chunk_qkp)
                .unwrap();
            cmd.memory_barrier_buffers();
            off += cnt;
        }
        dfl_ops
            .block_attn_q8(&cmd, &dq_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, &dbk_v, &dbv_v, &dpart_v, &out_q8_split, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
        let cmd = CommandBatch::begin(&dev, None, Some("dfl_q8_flash")).unwrap();
        dfl_ops
            .block_attn_q8(&cmd, &dq_v, &ctx_k_q8, &ctx_v_q8, &ctx_ks_q8, &ctx_vs_q8, &dbk_v, &dbv_v, &dpart_v, &out_q8_flash, dp)
            .unwrap();
        cmd.commit_and_wait().unwrap();

        let yf = out_f16.buffer.read_vec::<f32>(n_block * dq_dim);
        let ys = out_q8_split.buffer.read_vec::<f32>(n_block * dq_dim);
        let yfl = out_q8_flash.buffer.read_vec::<f32>(n_block * dq_dim);

        let split_vs_flash = ys.iter().zip(&yfl).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            split_vs_flash < 2e-3,
            "dfl_block_attn_flash_q8 vs split_q8 mismatch: max_diff={split_vs_flash}"
        );

        let (mut dot, mut nf, mut nq, mut max_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in yf.iter().zip(&yfl) {
            dot += (a as f64) * (b as f64);
            nf += (a as f64) * (a as f64);
            nq += (b as f64) * (b as f64);
            max_err = max_err.max((a - b).abs());
        }
        let cos = dot / (nf.sqrt() * nq.sqrt());
        assert!(cos > 0.9995, "DFlash-2 INT8 KV cosine {cos:.6} too low (max_err={max_err})");
        assert!(max_err < 2e-2, "DFlash-2 INT8 KV max_err {max_err} too large");
    }
}
