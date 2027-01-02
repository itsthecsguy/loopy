#![cfg(any(target_os = "macos", target_os = "ios"))]
//! End-to-end Metal verification of iPhone 17/18 Pro features on a disk-backed Muse Glimmer 1.5
//! GGUF (+ DFlash-2 drafter):
//! - Disk-backed Stage-2 LM head refine (`head_disk_refine = true`) -> exact parity vs in-RAM 2-stage
//! - Adaptive `MTLIOCommandQueue` double-buffered layer streaming -> exact parity vs all-resident
//! - Per-head INT8 KV cache (`kv_q8 = true`) -> exact parity + half KV RAM
//! - Combined iOS mode + DFlash-2 speculative decoding + memory warning + thermal state hooks

use std::io::Write;
use std::sync::{Arc, Mutex};

/// Tests in this file mutate process-wide `LOOPY_*` environment variables (`LOOPY_PACK_DIR`,
/// `LOOPY_GLIMMER_HEAD_2STAGE`, `LOOPY_GLIMMER_KV_INIT`, `LOOPY_NO_PACK`, etc.).
static ENV_LOCK: Mutex<()> = Mutex::new(());

use loopy_engine::{GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::synthetic::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, GgufBuilder, MiniDFlash2Spec,
    MiniGlimmerSpec, MINI_GLIMMER_BOS,
};
use loopy_gguf::{GgmlType, GgufFile, LoopyPack, PackedLayout};
use loopy_metal::MetalDevice;

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("loopy_ios_e2e_{tag}_{}.gguf", std::process::id()));
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    p
}

#[test]
fn glimmer_ios_disk_head_mtlio_streaming_and_kv_q8_parity() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = MetalDevice::system_default().expect("Metal device");

    let spec = MiniGlimmerSpec {
        n_layers: 8,
        layer_is_swa: vec![true, true, true, false, true, true, true, false],
        ..MiniGlimmerSpec::default()
    };
    let dspec = MiniDFlash2Spec::default();
    let model_path = write_temp_gguf("target", &build_mini_glimmer_gguf(&spec));
    let draft_path = write_temp_gguf("drafter", &build_mini_dflash2_gguf(&dspec));

    let gguf = Arc::new(GgufFile::open(&model_path).unwrap());
    let dgguf = Arc::new(GgufFile::open(&draft_path).unwrap());
    let prompt = vec![MINI_GLIMMER_BOS, 65, 66, 67, 68, 69, 70, 71];
    let n_gen = 16usize;

    // 1. Baseline (full LM head): all 8 layers resident, FP16 KV
    let base_opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: false,
        kv_q8: false,
        max_resident_bytes: None,
        resident_layers_override: None,
        ..GlimmerMetalOptions::default()
    };
    let mut base = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), base_opts.clone(), &[]).unwrap();
    let base_bytes = base.device_bytes().unwrap();
    let (base_toks, _) = base.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(base_toks.len(), n_gen);
    assert_eq!(base.n_resident_layers(), 8);
    assert_eq!(base.n_streamed_layers(), 0);

    // 2. Hybrid Resident (4 layers) + real MTLIOCommandQueue Async Streaming (4 layers)
    let mut stream_opts = base_opts.clone();
    stream_opts.resident_layers_override = Some(4);
    let mut eng_st = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), stream_opts, &[]).unwrap();
    assert_eq!(eng_st.n_resident_layers(), 4);
    assert_eq!(eng_st.n_streamed_layers(), 4);
    let (st_toks, _) = eng_st.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(st_toks, base_toks, "MTLIO streamed layers diverged from baseline!");

    // 3. INT8 KV Cache (`kv_q8 = true`) vs FP16 KV
    let mut q8_opts = base_opts.clone();
    q8_opts.kv_q8 = true;
    let mut eng_q8 = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), q8_opts, &[]).unwrap();
    assert!(eng_q8.kv_q8_enabled());
    assert!(eng_q8.device_bytes().unwrap() < base_bytes, "INT8 KV should reduce GPU bytes");
    let (q8_toks, _) = eng_q8.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(q8_toks, base_toks, "INT8 KV diverged from baseline!");

    // 4. Disk-backed Stage-2 LM head (`head_disk_refine = true`) vs in-RAM 2-stage 1-bit head:
    //    must match 100% bit-for-bit!
    std::env::set_var("LOOPY_GLIMMER_HEAD_2STAGE", "1");
    let mut eng_2s_ram = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), base_opts.clone(), &[]).unwrap();
    let (ram_2s_toks, _) = eng_2s_ram.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");

    let mut disk_head_opts = base_opts.clone();
    disk_head_opts.head_disk_refine = true;
    let mut eng_dh = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), disk_head_opts, &[]).unwrap();
    assert!(eng_dh.head_disk_refine_enabled());
    let (dh_toks, _) = eng_dh.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(dh_toks, ram_2s_toks, "disk-backed Stage-2 LM head diverged from in-RAM 2-stage!");

    // 5a. Check BIT-EXACT tree-verify + tree_commit_q8 + MTLIO streaming parity (using FP32 GEMV
    //     + full exact head so any bug in kv_q8 tree mode or MTLIO streaming is immediately caught!):
    let exact_ios_opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: false,
        kv_q8: true,
        max_resident_bytes: None,
        resident_layers_override: Some(4),
        ..GlimmerMetalOptions::default()
    };
    let mut eng_q8_stream_plain =
        MetalGlimmerEngine::load(dev.clone(), gguf.clone(), exact_ios_opts.clone(), &[]).unwrap();
    eng_q8_stream_plain.set_mat_mode("gemv");
    let (q8_stream_plain_toks, _) = eng_q8_stream_plain.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();

    let mut eng_q8_stream_dfl =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), exact_ios_opts).unwrap();
    eng_q8_stream_dfl.set_mat_mode("gemv");
    let max_d = eng_q8_stream_dfl.max_draft();
    let (q8_stream_dfl_toks, _) = eng_q8_stream_dfl.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(
        q8_stream_dfl_toks, q8_stream_plain_toks,
        "kv_q8 + MTLIO streaming DFlash-2 tree verify diverged from plain greedy!"
    );

    // 5b. Full combined iPhone 17/18 Pro mode:
    //     disk-backed head + INT8 KV + 4/4 MTLIO streaming + DFlash-2 speculative drafter!
    //     Verify exact parity against in-RAM 2-stage + INT8 KV + DFlash-2 (same coarse shortlist).
    let ios_opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: true,
        kv_q8: true,
        max_resident_bytes: None,
        resident_layers_override: Some(4),
        ..GlimmerMetalOptions::default()
    };
    let mut ram_dfl_opts = ios_opts.clone();
    ram_dfl_opts.head_disk_refine = false;
    ram_dfl_opts.resident_layers_override = None;
    std::env::set_var("LOOPY_GLIMMER_HEAD_2STAGE", "1");
    let mut eng_ram_dfl =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), ram_dfl_opts).unwrap();
    let (ram_dfl_toks, _) = eng_ram_dfl.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_HEAD_2STAGE");

    let (dev_clone, gguf_clone, dgguf_clone, ios_opts_clone) =
        (dev.clone(), gguf.clone(), dgguf.clone(), ios_opts.clone());
    let mut eng_ios =
        MetalGlimmerEngine::load_with_drafter(dev, gguf, dgguf, ios_opts).unwrap();
    assert!(eng_ios.head_disk_refine_enabled());
    assert!(eng_ios.kv_q8_enabled());
    assert_eq!(eng_ios.n_resident_layers(), 4);
    assert_eq!(eng_ios.n_streamed_layers(), 4);
    let (ios_toks, stats) = eng_ios.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(ios_toks, ram_dfl_toks, "Full iOS mode + DFlash-2 diverged from in-RAM 2-stage + DFlash-2!");
    eprintln!(
        "[glimmer_ios_e2e] PASS! res={} stream={} device_bytes={} decode={:.1} tok/s",
        eng_ios.n_resident_layers(),
        eng_ios.n_streamed_layers(),
        eng_ios.device_bytes().unwrap(),
        stats.decode_tok_per_sec()
    );

    // 6. Exercise iOS memory warning & thermal hooks cleanly
    eng_ios.handle_memory_warning();
    eng_ios.set_thermal_level(2);
    eng_ios.reset().unwrap();
    let (ios_toks2, _) = eng_ios.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(ios_toks2, ram_dfl_toks, "Post-memory-warning + thermal-throttle run diverged!");

    // 7. Exercise lazy KV growth (init=8 -> 16 -> 32 -> 64) across prompt + speculative decode,
    //    verifying lower initial device_bytes and 100% exact token parity vs eager KV.
    let eager_bytes = eng_ios.device_bytes().unwrap();
    std::env::set_var("LOOPY_GLIMMER_KV_INIT", "8");
    let mut eng_lazy =
        MetalGlimmerEngine::load_with_drafter(dev_clone, gguf_clone, dgguf_clone, ios_opts_clone).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_KV_INIT");
    let lazy_init_bytes = eng_lazy.device_bytes().unwrap();
    assert!(
        lazy_init_bytes < eager_bytes,
        "lazy KV init ({lazy_init_bytes}) should be < eager ({eager_bytes})"
    );
    let (lazy_toks, _) = eng_lazy.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(lazy_toks, ram_dfl_toks, "Lazy KV growth diverged from eager KV!");
    assert!(
        eng_lazy.device_bytes().unwrap() > lazy_init_bytes,
        "lazy KV should grow device_bytes past initial cap"
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&draft_path);
}

#[test]
fn glimmer_streamed_drafter_and_lazy_disk_head_exact_parity() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = MetalDevice::system_default().expect("Metal device");

    let spec = MiniGlimmerSpec {
        n_layers: 8,
        layer_is_swa: vec![true, true, true, false, true, true, true, false],
        ..MiniGlimmerSpec::default()
    };
    let dspec = MiniDFlash2Spec {
        n_layers: 4,
        ..MiniDFlash2Spec::default()
    };
    let model_path = write_temp_gguf("dfl_stream_target", &build_mini_glimmer_gguf(&spec));
    let draft_path = write_temp_gguf("dfl_stream_drafter", &build_mini_dflash2_gguf(&dspec));

    let gguf = Arc::new(GgufFile::open(&model_path).unwrap());
    let dgguf = Arc::new(GgufFile::open(&draft_path).unwrap());
    let prompt = vec![MINI_GLIMMER_BOS, 65, 66, 67, 68, 69, 70, 71, 65, 66, 67, 68];
    let n_gen = 20usize;

    // 1. Reference: all 8 target layers + all 4 drafter layers resident, disk head + KV Q8.
    let base_opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: true,
        kv_q8: true,
        stream_drafter: Some(false),
        ..GlimmerMetalOptions::default()
    };
    let mut ref_eng =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), base_opts.clone())
            .unwrap();
    let max_d = ref_eng.max_draft();
    let ref_bytes = ref_eng.device_bytes().unwrap();
    assert_eq!(ref_eng.n_resident_layers(), 8);
    assert_eq!(ref_eng.n_streamed_layers(), 0);
    assert_eq!(ref_eng.drafter_resident_layers(), 4);
    assert_eq!(ref_eng.drafter_streamed_layers(), 0);

    // Compare eager disk-head vs lazy path-walking disk-head (must be 100% bit-exact!).
    std::env::set_var("LOOPY_GLIMMER_LAZY_HEAD", "0");
    let (eager_toks, _) = ref_eng.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_LAZY_HEAD");
    ref_eng.reset().unwrap();
    let (lazy_toks, _) = ref_eng.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(lazy_toks, eager_toks, "Lazy path-walking disk-head diverged from eager disk-head!");

    // 2. All 8 target layers resident + 2-slot streamed DFlash-2 (0 resident drafter layers + streamed fc)
    let mut sd2_opts = base_opts.clone();
    sd2_opts.stream_drafter = Some(true);
    sd2_opts.drafter_stream_slots = 2;
    let mut eng_sd2 =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), sd2_opts).unwrap();
    assert_eq!(eng_sd2.n_resident_layers(), 8);
    assert_eq!(eng_sd2.n_streamed_layers(), 0);
    assert_eq!(eng_sd2.drafter_resident_layers(), 0);
    assert_eq!(eng_sd2.drafter_streamed_layers(), 4);
    let sd2_bytes = eng_sd2.device_bytes().unwrap();
    let (sd2_toks, _) = eng_sd2.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(sd2_toks, eager_toks, "2-slot streamed DFlash-2 diverged from resident DFlash-2!");
    // Also exercise multi-chunk prefill (`feed`) + second turn reset to verify cached `fc` reuse!
    eng_sd2.reset().unwrap();
    eng_sd2.feed(&prompt[..6]).unwrap();
    let (sd2_turn2, _) = eng_sd2
        .generate_dflash2(&prompt[6..], n_gen, &[], max_d, 0.0, |_| {})
        .unwrap();
    assert_eq!(sd2_turn2, eager_toks, "2-slot streamed DFlash-2 multi-chunk feed diverged!");

    // 3. All 8 target layers resident + 1-slot streamed DFlash-2 (smallest GPU RAM footprint!)
    let mut sd1_opts = base_opts.clone();
    sd1_opts.stream_drafter = Some(true);
    sd1_opts.drafter_stream_slots = 1;
    let mut eng_sd1 =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), sd1_opts).unwrap();
    assert_eq!(eng_sd1.n_resident_layers(), 8);
    assert_eq!(eng_sd1.drafter_streamed_layers(), 4);
    let sd1_bytes = eng_sd1.device_bytes().unwrap();
    assert!(
        sd1_bytes <= sd2_bytes,
        "1-slot streamed drafter ({sd1_bytes}) should use <= 2-slot ({sd2_bytes})"
    );
    let (sd1_toks, _) = eng_sd1.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(sd1_toks, eager_toks, "1-slot streamed DFlash-2 diverged from resident DFlash-2!");

    // 4. CPU fallback path for streamed DFlash-2 (exercises `load_item_cpu` cleanly).
    std::env::set_var("LOOPY_GLIMMER_STREAM_CPU", "1");
    let mut sd_cpu_opts = base_opts;
    sd_cpu_opts.stream_drafter = Some(true);
    sd_cpu_opts.drafter_stream_slots = 2;
    let mut eng_sd_cpu =
        MetalGlimmerEngine::load_with_drafter(dev, gguf, dgguf, sd_cpu_opts).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_STREAM_CPU");
    let (sd_cpu_toks, _) = eng_sd_cpu.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(sd_cpu_toks, eager_toks, "CPU-fallback streamed DFlash-2 diverged!");

    eprintln!(
        "[glimmer_streamed_drafter] PASS! ref={ref_bytes} B, sd2={sd2_bytes} B, sd1={sd1_bytes} B"
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&draft_path);
}

#[test]
fn glimmer_q4q_ilv4_pair_lpack_roundtrip_and_backward_compat() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = MetalDevice::system_default().expect("Metal device");

    // Build a synthetic 4-layer Glimmer GGUF with cols=512 (even n_blocks) whose layer weights
    // use real IQ quant types (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) so LoopyPack emits
    // zero-padding Q4qIlv4Pair entries (and legacy Q4qIlv4 when LOOPY_PACK_ILV4_LEGACY=1).
    let base_spec = MiniGlimmerSpec {
        hidden_size: 512,
        ff_dim: 512,
        n_heads: 8,
        n_kv_heads: 2,
        head_dim: 64,
        n_layers: 4,
        layer_is_swa: vec![true, true, true, false],
        ..MiniGlimmerSpec::default()
    };
    let base_gguf = GgufFile::from_bytes(build_mini_glimmer_gguf(&base_spec)).unwrap();
    let iq_cycle = [
        (GgmlType::IQ1_S, 50usize),
        (GgmlType::IQ2_XXS, 66usize),
        (GgmlType::IQ2_XS, 74usize),
        (GgmlType::IQ2_S, 82usize),
        (GgmlType::IQ3_XXS, 98usize),
        (GgmlType::IQ3_S, 110usize),
    ];

    let mut builder = GgufBuilder::new();
    for (k, v) in base_gguf.metadata() {
        builder.push_kv(k, v.clone());
    }
    let mut iq_idx = 0usize;
    let mut iq_tensor_names = Vec::new();
    for t in base_gguf.tensors() {
        let is_layer_mat = t.name.starts_with("blk.")
            && t.name.ends_with(".weight")
            && t.ndims == 2
            && t.dims[0] == 512
            && t.dims[1].is_multiple_of(4)
            && !t.name.contains("norm");
        if is_layer_mat {
            let (iq_ty, bb) = iq_cycle[iq_idx % iq_cycle.len()];
            iq_idx += 1;
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let n_blocks = cols / 256;
            let mut raw = vec![0u8; rows * n_blocks * bb];
            // Small finite f16 scales (~1/64 = 0x2400) so activations stay well-scaled across layers.
            for blk_i in 0..(rows * n_blocks) {
                let off = blk_i * bb;
                let sign = if (blk_i + iq_idx).is_multiple_of(2) { 0x00u8 } else { 0x80u8 };
                raw[off] = 0x00;
                raw[off + 1] = 0x24 | sign;
                for j in 2..bb {
                    raw[off + j] = ((blk_i.wrapping_mul(37) + j.wrapping_mul(17) + iq_idx) & 0xff) as u8;
                }
            }
            let raw_len = raw.len();
            builder.add_raw_tensor(&t.name, &t.dims[..t.ndims as usize], iq_ty, raw);
            iq_tensor_names.push((t.name.clone(), iq_ty, raw_len));
        } else {
            builder.add_raw_tensor(
                &t.name,
                &t.dims[..t.ndims as usize],
                t.ggml_type,
                base_gguf.tensor_data(t).to_vec(),
            );
        }
    }
    assert!(!iq_tensor_names.is_empty());

    let model_path = write_temp_gguf("ilv4_pair_target", &builder.build());
    let gguf = Arc::new(GgufFile::open(&model_path).unwrap());

    let pack_dir_pair = std::env::temp_dir().join(format!("loopy_pair_pack_{}", std::process::id()));
    let pack_dir_legacy = std::env::temp_dir().join(format!("loopy_legacy_pack_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&pack_dir_pair);
    let _ = std::fs::remove_dir_all(&pack_dir_legacy);
    std::fs::create_dir_all(&pack_dir_pair).unwrap();
    std::fs::create_dir_all(&pack_dir_legacy).unwrap();

    let fp_hex = LoopyPack::fingerprint_hex(&LoopyPack::effective_fingerprint(&gguf));
    let pair_lpack_path = pack_dir_pair.join(format!("{fp_hex}.lpack"));
    let legacy_lpack_path = pack_dir_legacy.join(format!("{fp_hex}.lpack"));

    // Build default Q4qIlv4Pair pack and legacy Q4qIlv4 pack from the exact same GGUF.
    std::env::remove_var("LOOPY_PACK_ILV4_LEGACY");
    LoopyPack::build_to_path(&gguf, &pair_lpack_path).unwrap();
    std::env::set_var("LOOPY_PACK_ILV4_LEGACY", "1");
    LoopyPack::build_to_path(&gguf, &legacy_lpack_path).unwrap();
    std::env::remove_var("LOOPY_PACK_ILV4_LEGACY");

    let pair_pack = LoopyPack::open(&pair_lpack_path).unwrap();
    let legacy_pack = LoopyPack::open(&legacy_lpack_path).unwrap();
    let pair_file_bytes = std::fs::metadata(&pair_lpack_path).unwrap().len();
    let legacy_file_bytes = std::fs::metadata(&legacy_lpack_path).unwrap().len();
    assert!(
        pair_file_bytes < legacy_file_bytes,
        "Q4qIlv4Pair .lpack ({pair_file_bytes}) must be strictly smaller than Q4qIlv4 ({legacy_file_bytes})"
    );
    for (name, ty, raw_len) in &iq_tensor_names {
        match pair_pack.entry(name).unwrap().layout {
            PackedLayout::Q4qIlv4Pair { ggml_type, byte_size, .. } => {
                assert_eq!(ggml_type, *ty);
                assert_eq!(byte_size, *raw_len, "{name}: Q4qIlv4Pair must have 0 bytes padding");
            }
            ref other => panic!("expected Q4qIlv4Pair for {name}, got {other:?}"),
        }
        assert!(
            matches!(legacy_pack.entry(name).unwrap().layout, PackedLayout::Q4qIlv4 { .. }),
            "expected legacy Q4qIlv4 for {name}"
        );
    }

    let prompt = vec![MINI_GLIMMER_BOS, 65, 66, 67, 68, 69, 70, 71, 72, 73];
    let n_gen = 16usize;
    let opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: false,
        kv_q8: true,
        ..GlimmerMetalOptions::default()
    };

    // 1. Raw GGUF reference (no pack)
    std::env::set_var("LOOPY_NO_PACK", "1");
    let mut eng_raw = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
    std::env::remove_var("LOOPY_NO_PACK");
    let (raw_toks, _) = eng_raw.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();

    // 2. Legacy Q4qIlv4 .lpack (backward compatibility)
    std::env::set_var("LOOPY_PACK_DIR", &pack_dir_legacy);
    let mut eng_legacy = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
    std::env::remove_var("LOOPY_PACK_DIR");
    let legacy_gpu = eng_legacy.device_bytes().unwrap();
    let (legacy_toks, _) = eng_legacy.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(legacy_toks, raw_toks, "Legacy Q4qIlv4 .lpack diverged from raw GGUF!");

    // 3. New Q4qIlv4Pair .lpack (all-resident)
    std::env::set_var("LOOPY_PACK_DIR", &pack_dir_pair);
    let mut eng_pair = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts.clone(), &[]).unwrap();
    let pair_gpu = eng_pair.device_bytes().unwrap();
    assert!(
        pair_gpu < legacy_gpu,
        "Q4qIlv4Pair GPU bytes ({pair_gpu}) should be < Q4qIlv4 ({legacy_gpu})"
    );
    let (pair_toks, _) = eng_pair.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(pair_toks, raw_toks, "Q4qIlv4Pair resident .lpack diverged from raw GGUF!");

    // 4. New Q4qIlv4Pair .lpack with MTLIO layer streaming (2 resident / 2 streamed)
    let mut stream_opts = opts;
    stream_opts.resident_layers_override = Some(2);
    let mut eng_pair_st = MetalGlimmerEngine::load(dev, gguf, stream_opts, &[]).unwrap();
    std::env::remove_var("LOOPY_PACK_DIR");
    let (pair_st_toks, _) = eng_pair_st.generate_greedy(&prompt, n_gen, &[], |_| {}).unwrap();
    assert_eq!(pair_st_toks, raw_toks, "Q4qIlv4Pair streamed .lpack diverged from raw GGUF!");

    eprintln!(
        "[glimmer_q4q_ilv4_pair_lpack] PASS! lpack_bytes: legacy={legacy_file_bytes} -> pair={pair_file_bytes}, gpu_bytes: legacy={legacy_gpu} -> pair={pair_gpu}"
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_dir_all(&pack_dir_pair);
    let _ = std::fs::remove_dir_all(&pack_dir_legacy);
}

#[test]
fn glimmer_partial_resident_drafter_fork_and_lse_exact_parity() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = MetalDevice::system_default().expect("Metal device");

    let spec = MiniGlimmerSpec {
        n_layers: 8,
        layer_is_swa: vec![true, true, true, false, true, true, true, false],
        ..MiniGlimmerSpec::default()
    };
    let dspec = MiniDFlash2Spec {
        n_layers: 4,
        ..MiniDFlash2Spec::default()
    };
    let model_path = write_temp_gguf("partial_dfl_target", &build_mini_glimmer_gguf(&spec));
    let draft_path = write_temp_gguf("partial_dfl_drafter", &build_mini_dflash2_gguf(&dspec));

    let gguf = Arc::new(GgufFile::open(&model_path).unwrap());
    let dgguf = Arc::new(GgufFile::open(&draft_path).unwrap());
    // Include repeated pattern so both SAM copy-lookup and linear post-block extension exercise cleanly.
    let prompt = vec![
        MINI_GLIMMER_BOS, 65, 66, 67, 68, 69, 70, 71, 65, 66, 67, 68, 69, 70, 71,
    ];
    let n_gen = 24usize;

    let base_opts = GlimmerMetalOptions {
        ctx_len: 128,
        max_tok: 64,
        head_disk_refine: true,
        kv_q8: true,
        stream_drafter: Some(false),
        ..GlimmerMetalOptions::default()
    };
    let mut ref_eng =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), base_opts.clone())
            .unwrap();
    let max_d = ref_eng.max_draft();
    let (ref_toks, _) = ref_eng.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(ref_toks.len(), n_gen);

    // 1. Partial-resident drafter (2/4 resident + 2/4 streamed, 1-slot) must match all-resident bit-for-bit!
    let mut partial_opts = base_opts.clone();
    partial_opts.stream_drafter = Some(true);
    partial_opts.drafter_resident_layers = Some(2);
    partial_opts.drafter_stream_slots = 1;
    let mut partial_eng =
        MetalGlimmerEngine::load_with_drafter(dev.clone(), gguf.clone(), dgguf.clone(), partial_opts)
            .unwrap();
    assert_eq!(partial_eng.drafter_resident_layers(), 2);
    assert_eq!(partial_eng.drafter_streamed_layers(), 2);
    let (partial_toks, _) = partial_eng
        .generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {})
        .unwrap();
    assert_eq!(
        partial_toks, ref_toks,
        "Partial-resident drafter (2/4) diverged from all-resident drafter!"
    );

    // 2. Conditional Depth1Fork (`LOOPY_GLIMMER_FORK_DRAFT=1`) with deterministic trigger must match bit-for-bit!
    std::env::set_var("LOOPY_GLIMMER_FORK_DRAFT", "1");
    std::env::set_var("LOOPY_GLIMMER_FORK_MAX_P1", "1.0");
    std::env::set_var("LOOPY_GLIMMER_FORK_MIN_P2", "0.0");
    std::env::set_var("LOOPY_GLIMMER_FORK_BLOCK", "8");
    ref_eng.reset().unwrap();
    let (fork_toks, _) = ref_eng.generate_dflash2(&prompt, n_gen, &[], max_d, 0.0, |_| {}).unwrap();
    std::env::remove_var("LOOPY_GLIMMER_FORK_DRAFT");
    std::env::remove_var("LOOPY_GLIMMER_FORK_MAX_P1");
    std::env::remove_var("LOOPY_GLIMMER_FORK_MIN_P2");
    std::env::remove_var("LOOPY_GLIMMER_FORK_BLOCK");
    assert_eq!(
        fork_toks, ref_toks,
        "Depth1Fork conditional branching diverged from baseline!"
    );

    // 3. `DFlash2Weights::estimate_partial_gpu_bytes` monotonicity across resident layer counts.
    let b0 = loopy_engine::DFlash2Weights::estimate_partial_gpu_bytes(&dgguf, 0, true, 1);
    let b2 = loopy_engine::DFlash2Weights::estimate_partial_gpu_bytes(&dgguf, 2, true, 1);
    let b4 = loopy_engine::DFlash2Weights::estimate_partial_gpu_bytes(&dgguf, 4, false, 1);
    assert!(
        b0 < b2 && b2 <= b4,
        "expected partial drafter GPU estimates monotonic: 0L={b0}, 2L={b2}, 4L={b4}"
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&draft_path);
}
