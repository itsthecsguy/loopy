#![cfg(any(target_os = "macos", target_os = "ios"))]
//! The way the weights are kept resident must never change the tokens.

use std::sync::Arc;

use loopy_engine::glimmer_residency::ResidencyMode;
use loopy_engine::{GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::synthetic::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, MiniDFlash2Spec, MiniGlimmerSpec, MINI_GLIMMER_BOS,
};
use loopy_gguf::GgufFile;
use loopy_metal::MetalDevice;

#[test]
fn residency_modes_give_the_same_tokens() {
    let dev = MetalDevice::system_default().expect("Metal device");
    let dir = std::env::temp_dir().join(format!("loopy_residency_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let open = |name: &str, bytes: Vec<u8>| {
        std::fs::write(dir.join(name), bytes).unwrap();
        Arc::new(GgufFile::open(dir.join(name)).unwrap())
    };
    let target = open("t.gguf", build_mini_glimmer_gguf(&MiniGlimmerSpec::default()));
    let drafter = open("d.gguf", build_mini_dflash2_gguf(&MiniDFlash2Spec::default()));
    let prompt = [MINI_GLIMMER_BOS, 65, 66, 67, 68, 69, 70, 71];

    let load = |mode, layers| {
        let opts = GlimmerMetalOptions {
            ctx_len: 128,
            max_tok: 64,
            head_disk_refine: true,
            kv_q8: true,
            resident_layers_override: Some(layers),
            residency: mode,
            ..GlimmerMetalOptions::default()
        };
        MetalGlimmerEngine::load_with_drafter(dev.clone(), target.clone(), drafter.clone(), opts).unwrap()
    };
    let decode = |e: &mut MetalGlimmerEngine| {
        e.reset().unwrap();
        let n = e.max_draft();
        e.generate_dflash2(&prompt, 24, &[], n, 0.0, |_| {}).unwrap().0
    };

    // Without a limit everything is pinned; with 1 MiB each buffer has a set of its own.
    for limit_mb in [None, Some("1")] {
        match limit_mb {
            Some(mb) => std::env::set_var("LOOPY_GPU_LIMIT_MB", mb),
            None => std::env::remove_var("LOOPY_GPU_LIMIT_MB"),
        }
        for layers in [8, 4] {
            let want = decode(&mut load(ResidencyMode::Whole, layers));
            assert_eq!(want.len(), 24);
            for mode in [ResidencyMode::Pinned, ResidencyMode::Off, ResidencyMode::Auto] {
                let mut e = load(mode, layers);
                assert_eq!(decode(&mut e), want, "{mode:?}, {layers} layers, limit {limit_mb:?}");
                // Unwired, used without waking up, woken up again; measured in between.
                for active in [false, false, true] {
                    e.set_active(active);
                    assert_eq!(decode(&mut e), want, "{mode:?}, active {active}");
                }
                let len = e.seq_len();
                let t = e.measure_step().unwrap();
                assert!(t.target > 0.0 && t.step >= t.target, "{t:?}");
                assert_eq!(e.seq_len(), len, "measuring must leave the context alone");
                assert_eq!(decode(&mut e), want, "{mode:?} after measuring");
            }
        }
    }
    std::env::remove_var("LOOPY_GPU_LIMIT_MB");
    std::fs::remove_dir_all(&dir).unwrap();
}
