#![cfg(any(target_os = "macos", target_os = "ios"))]
//! An app loads its model again whenever a setting changes. Streaming engines of one process share a
//! Metal I/O queue, so loading, cancelling and dropping one must leave the queue usable for the others.
//! The same goes for reads and command buffers that fail.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use loopy_engine::{EngineError, GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::synthetic::{build_mini_glimmer_gguf, MiniGlimmerSpec, MINI_GLIMMER_BOS};
use loopy_gguf::GgufFile;
use loopy_metal::MetalDevice;

struct Fixture {
    dev: MetalDevice,
    gguf: Arc<GgufFile>,
    path: std::path::PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let spec = MiniGlimmerSpec {
            n_layers: 8,
            layer_is_swa: vec![true, true, true, false, true, true, true, false],
            ..MiniGlimmerSpec::default()
        };
        let path = std::env::temp_dir().join(format!("loopy_stream_reload_{tag}_{}.gguf", std::process::id()));
        std::fs::write(&path, build_mini_glimmer_gguf(&spec)).unwrap();
        let gguf = Arc::new(GgufFile::open(&path).unwrap());
        Self { dev: MetalDevice::system_default().expect("Metal device"), gguf, path }
    }

    fn engine(&self, resident: usize) -> MetalGlimmerEngine {
        self.engine_with(resident, GlimmerMetalOptions::default().stream_overlap)
    }

    fn engine_with(&self, resident: usize, stream_overlap: bool) -> MetalGlimmerEngine {
        let opts = GlimmerMetalOptions {
            stream_overlap,
            ctx_len: 128,
            max_tok: 64,
            resident_layers_override: Some(resident),
            ..GlimmerMetalOptions::default()
        };
        MetalGlimmerEngine::load(self.dev.clone(), self.gguf.clone(), opts, &[]).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn reply(e: &mut MetalGlimmerEngine) -> Vec<u32> {
    e.reset().unwrap();
    e.generate_greedy(&[MINI_GLIMMER_BOS, 65, 66, 67, 68], 16, &[], |_| {}).unwrap().0
}

/// Runs replies until one is cancelled, `delay` after the start.
fn cancel_one(e: &mut MetalGlimmerEngine, delay: Duration) {
    let flag = Arc::new(AtomicBool::new(false));
    e.set_cancel_flag(Some(flag.clone()));
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(delay);
        flag.store(true, Ordering::Relaxed);
    });
    let err = loop {
        e.reset().unwrap();
        if let Err(err) = e.generate_greedy(&[MINI_GLIMMER_BOS, 65, 66, 67, 68], 16, &[], |_| {}) {
            break err;
        }
    };
    canceller.join().unwrap();
    assert!(matches!(err, EngineError::Cancelled), "{err}");
}

#[test]
fn many_streaming_engines_in_one_process() {
    let fx = Fixture::new("many");
    let want = reply(&mut fx.engine(8));
    // Stays loaded the whole time, like an engine the app has not let go of yet.
    for old_overlap in [false, true] {
        let mut old = fx.engine_with(4, old_overlap);
        for i in 0..14u64 {
            let mut e = fx.engine_with(4, i / 2 % 2 == 1);
            assert_eq!(reply(&mut e), want, "engine {i}");
            assert_eq!(reply(&mut old), want, "old engine next to engine {i}");
            if i % 2 == 0 {
                // Cancelled in the middle of a reply and dropped right away.
                cancel_one(&mut e, Duration::from_micros(1500 + i * 731));
            }
        }
    }
}

#[test]
fn two_engines_stream_at_the_same_time() {
    let fx = Fixture::new("two");
    let want = reply(&mut fx.engine(8));
    std::thread::scope(|s| {
        for overlap in [false, true] {
            let (fx, want) = (&fx, &want);
            s.spawn(move || {
                let mut e = fx.engine_with(4, overlap);
                for round in 0..40 {
                    assert_eq!(&reply(&mut e), want, "round {round} overlap={overlap}");
                }
            });
        }
    });
}

#[test]
fn stream_errors_are_reported_and_the_next_reply_is_right() {
    let fx = Fixture::new("errors");
    let want = reply(&mut fx.engine(8));
    let mut e = fx.engine(3);
    assert!(e.hw_io_streaming());
    assert_eq!(reply(&mut e), want);
    let failed_reply = |e: &mut MetalGlimmerEngine| {
        e.reset().unwrap();
        e.generate_greedy(&[MINI_GLIMMER_BOS, 65, 66, 67, 68], 16, &[], |_| {}).unwrap_err().to_string()
    };

    // One bad read is read again.
    for _ in 0..3 {
        e.stream_test_faults().unwrap().fail_loads.set(1);
        assert_eq!(reply(&mut e), want);
    }
    // Storage that stays broken is an error, not a hang and not a wrong reply.
    e.stream_test_faults().unwrap().fail_loads.set(u32::MAX);
    let err = failed_reply(&mut e);
    assert!(err.contains("streamed layer read failed"), "{err}");
    e.stream_test_faults().unwrap().fail_loads.set(0);
    assert_eq!(reply(&mut e), want, "after read errors");

    // A command buffer that iOS rejects, for example in the background, never signals the read that
    // waits for it. That must not hold up this engine or another one on the same queue.
    let mut other = fx.engine(3);
    assert_eq!(reply(&mut other), want);
    for n_bad in [1, 2, u32::MAX] {
        e.stream_test_faults().unwrap().fail_gpu.set(n_bad);
        let t0 = Instant::now();
        let err = failed_reply(&mut e);
        assert!(err.contains("failed on the GPU"), "{err}");
        assert_eq!(reply(&mut other), want, "other engine after a GPU error");
        e.stream_test_faults().unwrap().fail_gpu.set(0);
        assert_eq!(reply(&mut e), want, "after a GPU error");
        assert!(t0.elapsed() < Duration::from_millis(2500), "held up for {:?}", t0.elapsed());
    }

    // Metal does not report a read past the end of the file. The old bytes must not become a reply.
    let f = std::fs::OpenOptions::new().write(true).open(&fx.path).unwrap();
    f.set_len(f.metadata().unwrap().len() - 1).unwrap();
    let err = failed_reply(&mut e);
    assert!(err.contains("got shorter"), "{err}");
}
