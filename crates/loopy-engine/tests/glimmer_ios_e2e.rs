#![cfg(any(target_os = "macos", target_os = "ios"))]
//! End-to-end Metal verification of iPhone 17/18 Pro features on a disk-backed Muse Glimmer 1.5
//! GGUF (+ DFlash-2 drafter):
//! - Disk-backed Stage-2 LM head refine (`head_disk_refine = true`) -> exact parity vs in-RAM 2-stage
//! - Adaptive `MTLIOCommandQueue` layer streaming -> exact parity vs all-resident
//! - Per-head INT8 KV cache (`kv_q8 = true`) -> exact parity + half KV RAM
//! - Combined iOS mode + DFlash-2 speculative decoding + memory warning + thermal state hooks

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use loopy_engine::{EngineError, GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::synthetic::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec,
    MINI_GLIMMER_BOS,
};
use loopy_gguf::GgufFile;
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

struct StreamFixture {
    dev: MetalDevice,
    gguf: Arc<GgufFile>,
    dgguf: Arc<GgufFile>,
    paths: [std::path::PathBuf; 2],
}

impl StreamFixture {
    fn new(tag: &str) -> Self {
        let spec = MiniGlimmerSpec {
            n_layers: 8,
            layer_is_swa: vec![true, true, true, false, true, true, true, false],
            ..MiniGlimmerSpec::default()
        };
        let model = write_temp_gguf(&format!("{tag}_t"), &build_mini_glimmer_gguf(&spec));
        let drafter = write_temp_gguf(&format!("{tag}_d"), &build_mini_dflash2_gguf(&MiniDFlash2Spec::default()));
        Self {
            dev: MetalDevice::system_default().expect("Metal device"),
            gguf: Arc::new(GgufFile::open(&model).unwrap()),
            dgguf: Arc::new(GgufFile::open(&drafter).unwrap()),
            paths: [model, drafter],
        }
    }

    fn engine(&self, resident: usize, overlap: bool, drafter: bool) -> MetalGlimmerEngine {
        self.engine_with(resident, Some(overlap), drafter)
    }

    /// `overlap: None` leaves the option at its default.
    fn engine_with(&self, resident: usize, overlap: Option<bool>, drafter: bool) -> MetalGlimmerEngine {
        let mut opts = GlimmerMetalOptions {
            ctx_len: 256,
            max_tok: 64,
            resident_layers_override: Some(resident),
            ..GlimmerMetalOptions::default()
        };
        if let Some(overlap) = overlap {
            opts.stream_overlap = overlap;
        }
        let (dev, gguf) = (self.dev.clone(), self.gguf.clone());
        let mut e = if drafter {
            MetalGlimmerEngine::load_with_drafter(dev, gguf, self.dgguf.clone(), opts).unwrap()
        } else {
            MetalGlimmerEngine::load(dev, gguf, opts, &[]).unwrap()
        };
        // One kernel for every pass width, so that replies can be compared bit for bit.
        e.set_mat_mode("gemv");
        e
    }
}

impl Drop for StreamFixture {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn reply(e: &mut MetalGlimmerEngine, prompt: &[u32]) -> Vec<u32> {
    e.reset().unwrap();
    let draft = e.max_draft();
    e.generate_dflash2(prompt, 24, &[], draft, 0.0, |_| {}).unwrap().0
}

fn stream_prompt(n: u32) -> Vec<u32> {
    std::iter::once(MINI_GLIMMER_BOS).chain((1..n).map(|i| 65 + i * 7 % 60)).collect()
}

#[test]
fn glimmer_stream_order_keeps_replies_identical() {
    let fx = StreamFixture::new("order");
    // The 64-token prompt takes the big-prefill path that waits after each streamed layer.
    let prompts = [stream_prompt(8), stream_prompt(64)];
    let replies = |e: &mut MetalGlimmerEngine| prompts.each_ref().map(|p| [reply(e, p), reply(e, p)]);
    // More than 8 streaming engines in one process, which hung when each had its own I/O queue.
    for drafter in [false, true] {
        let want = replies(&mut fx.engine(8, true, drafter));
        for resident in 0..8 {
            for overlap in [true, false] {
                let mut e = fx.engine(resident, overlap, drafter);
                let ns = 8 - resident;
                let layers: Vec<usize> = if overlap {
                    (0..ns).map(|s| (s + 1) * 8 / ns - 1).collect()
                } else {
                    (resident..8).collect()
                };
                assert_eq!(e.streamed_layers(), layers);
                assert_eq!(replies(&mut e), want, "resident={resident} overlap={overlap} drafter={drafter}");
            }
        }
    }
}

/// The reads of every pass: which layer, into which buffer, and whether it waits for the GPU first.
#[test]
fn glimmer_stream_reads_ahead_only_when_asked() {
    let fx = StreamFixture::new("reads");
    let prompts = [stream_prompt(8), stream_prompt(64)];
    // 5 streamed layers. Each pass reads all of them, the first two at its start.
    let whole = vec![(0, 0, false), (1, 1, false), (2, 0, true), (3, 1, true), (4, 0, true)];
    for drafter in [false, true] {
        let want = prompts.each_ref().map(|p| reply(&mut fx.engine(8, false, drafter), p));
        for overlap in [None, Some(false), Some(true)] {
            let mut e = fx.engine_with(3, overlap, drafter);
            assert!(e.hw_io_streaming());
            let on = overlap == Some(true);
            assert_eq!(e.streamed_layers(), if on { [0, 2, 3, 5, 7] } else { [3, 4, 5, 6, 7] });
            *e.stream_test_faults().unwrap().loads.borrow_mut() = Some(Vec::new());
            for (p, want) in prompts.iter().zip(&want) {
                assert_eq!(&reply(&mut e, p), want, "overlap={overlap:?} drafter={drafter}");
                assert!(on || !e.stream_reads_pending());
            }
            let mut log = e.stream_test_faults().unwrap().loads.take().unwrap();
            let mut pass = whole.clone();
            if on {
                // The first layer of the next pass goes into buffer 0 once this pass is done with it.
                assert_eq!(log.remove(0), pass.remove(0));
                pass.push((0, 0, true));
            }
            assert!(log.len() > 5 && log.len() % 5 == 0, "{log:?}");
            assert!(log.chunks(5).all(|c| c == pass), "overlap={overlap:?} drafter={drafter} {log:?}");
        }
    }
}

#[test]
fn glimmer_stream_cancel_leaves_a_usable_engine() {
    let fx = StreamFixture::new("cancel");
    let prompt = stream_prompt(8);
    for (overlap, drafter) in [(true, true), (true, false), (false, true), (false, false)] {
        let want = reply(&mut fx.engine(8, true, drafter), &prompt);
        let mut e = fx.engine(3, overlap, drafter);
        let flag = Arc::new(AtomicBool::new(false));
        e.set_cancel_flag(Some(flag.clone()));
        for i in 0..60u64 {
            let canceller = {
                let flag = flag.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_micros(i * 397 % 9000));
                    flag.store(true, Ordering::Relaxed);
                })
            };
            // Runs passes until one of them sees the flag, before or between its layers.
            let err = loop {
                e.reset().unwrap();
                let draft = e.max_draft();
                if let Err(err) = e.generate_dflash2(&prompt, 24, &[], draft, 0.0, |_| {}) {
                    break err;
                }
            };
            assert!(matches!(err, EngineError::Cancelled), "{err}");
            // Without `overlap` a cancelled pass must not leave reads behind that delay the next one.
            assert!(overlap || !e.stream_reads_pending(), "drafter={drafter} cancel {i}");
            canceller.join().unwrap();
            flag.store(false, Ordering::Relaxed);
            if i % 3 == 0 {
                e.set_thermal_level((i % 4) as u32);
                e.handle_memory_warning();
            }
            assert_eq!(reply(&mut e, &prompt), want, "overlap={overlap} drafter={drafter} cancel {i}");
        }
    }
}

#[test]
fn glimmer_stream_errors_are_retried_or_reported() {
    let fx = StreamFixture::new("fault");
    let prompt = stream_prompt(8);
    let want = reply(&mut fx.engine(8, true, true), &prompt);
    for overlap in [true, false] {
        let mut e = fx.engine(3, overlap, true);
        assert_eq!(reply(&mut e, &prompt), want);
        // One bad read, at the start of a pass or in a load queued for the next one.
        for _ in 0..4 {
            e.stream_test_faults().unwrap().fail_loads.set(1);
            assert_eq!(reply(&mut e, &prompt), want, "overlap={overlap}");
        }
        // Storage that stays broken is an error, not a hang and not a wrong reply.
        e.stream_test_faults().unwrap().fail_loads.set(u32::MAX);
        e.reset().unwrap();
        let draft = e.max_draft();
        let err = e.generate_dflash2(&prompt, 24, &[], draft, 0.0, |_| {}).unwrap_err();
        assert!(err.to_string().contains("streamed layer read failed"), "{err}");
        // And it recovers when the storage does.
        e.stream_test_faults().unwrap().fail_loads.set(0);
        assert_eq!(reply(&mut e, &prompt), want, "overlap={overlap} after errors");
        // The same for a command buffer that iOS rejects. The read waiting for it may belong to the next pass.
        for n_bad in [1, 2, 5, u32::MAX] {
            e.stream_test_faults().unwrap().fail_gpu.set(n_bad);
            e.reset().unwrap();
            let t0 = Instant::now();
            let err = e.generate_dflash2(&prompt, 24, &[], draft, 0.0, |_| {}).unwrap_err();
            assert!(err.to_string().contains("failed on the GPU"), "{err}");
            e.stream_test_faults().unwrap().fail_gpu.set(0);
            assert_eq!(reply(&mut e, &prompt), want, "overlap={overlap} after {n_bad} GPU errors");
            assert!(t0.elapsed() < Duration::from_secs(4), "held up for {:?}", t0.elapsed());
        }
    }
    // Metal does not report a read past the end of the file. The old bytes must not become a reply.
    let mut e = fx.engine(3, true, true);
    assert_eq!(reply(&mut e, &prompt), want);
    let f = std::fs::OpenOptions::new().write(true).open(&fx.paths[0]).unwrap();
    f.set_len(f.metadata().unwrap().len() - 1).unwrap();
    e.reset().unwrap();
    let draft = e.max_draft();
    let err = e.generate_dflash2(&prompt, 24, &[], draft, 0.0, |_| {}).unwrap_err();
    assert!(err.to_string().contains("got shorter"), "{err}");
}
