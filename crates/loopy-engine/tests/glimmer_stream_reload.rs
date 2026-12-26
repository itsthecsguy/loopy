#![cfg(any(target_os = "macos", target_os = "ios"))]
//! An app loads its model again whenever a setting changes. Streaming engines of one process share a
//! Metal I/O queue, so loading, cancelling and dropping one must leave the queue usable for the others.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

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
        let opts = GlimmerMetalOptions {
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
    let mut old = fx.engine(4);
    for i in 0..14u64 {
        let mut e = fx.engine(4);
        assert_eq!(reply(&mut e), want, "engine {i}");
        assert_eq!(reply(&mut old), want, "old engine next to engine {i}");
        if i % 2 == 0 {
            // Cancelled in the middle of a reply and dropped right away.
            cancel_one(&mut e, Duration::from_micros(1500 + i * 731));
        }
    }
}

#[test]
fn two_engines_stream_at_the_same_time() {
    let fx = Fixture::new("two");
    let want = reply(&mut fx.engine(8));
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                let mut e = fx.engine(4);
                for round in 0..40 {
                    assert_eq!(reply(&mut e), want, "round {round}");
                }
            });
        }
    });
}
