#![cfg(target_os = "macos")]

use loopy_metal::{CommandBatch, MetalDevice, PipelineCache, PipelineKey, ShaderSuite};

/// Asks for twice the GPU limit, but with the same 256 MiB of an empty file mapped again and again, so it
/// takes little real memory. Ignored because it can push the GPU memory of other apps out for a moment.
/// Run it alone: `cargo test -p loopy-metal --test out_of_memory -- --ignored`
#[test]
#[ignore = "fills the GPU working set"]
fn out_of_memory_in_a_flushed_buffer_reaches_the_caller() {
    const PIECE: usize = 256 << 20;
    let dev = MetalDevice::system_default().unwrap();
    let cache = PipelineCache::new(dev.clone());
    let kernel = cache.get_pipeline(PipelineKey::simple(ShaderSuite::GlimmerOps, "glm_copy_tap")).unwrap();
    let limit = dev.recommended_max_working_set_size();
    assert!(limit > 0 && dev.supports_residency_sets());
    let path = std::env::temp_dir().join(format!("loopy_oom_{}", std::process::id()));
    let file = std::fs::File::options().read(true).write(true).create_new(true).open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    file.set_len(PIECE as u64).unwrap();
    let maps: Vec<_> = (0..2 * limit / PIECE).map(|_| unsafe { memmap2::Mmap::map(&file).unwrap() }).collect();
    let bufs: Vec<_> = maps
        .iter()
        .map(|m| unsafe { dev.wrap_bytes_nocopy_raw(m.as_ptr(), PIECE, None, None).unwrap() })
        .collect();
    let set = dev.new_residency_set(bufs.len(), Some("too much")).unwrap();
    set.add_buffers(bufs.iter().map(|b| b.as_ref()));
    set.commit();

    let mut cmd = CommandBatch::begin(&dev, None, Some("first")).unwrap();
    cmd.use_residency_set(&set);
    // Copies nothing, but a buffer without any work never asks for its memory.
    cmd.set_pipeline(&kernel);
    cmd.set_buffer(0, &bufs[0], 0);
    cmd.set_buffer(1, &bufs[1], 0);
    cmd.set_bytes(2, &[0u32; 8]);
    cmd.dispatch_threadgroups([1, 1, 1], [1, 1, 1]);
    // The last buffer does not use the set and succeeds.
    cmd.flush_async("last").unwrap();
    let err = cmd.commit_and_wait().expect_err("the first buffer cannot fit");
    assert!(err.is_out_of_memory(), "{err}");
    assert!(err.to_string().contains("'first'"), "{err}");

    CommandBatch::begin(&dev, None, None).unwrap().commit_and_wait().expect("the device still works");
}
