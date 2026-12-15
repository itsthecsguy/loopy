# Contributing to loopy

Thank you for wanting to contribute to loopy.

## Development setup

Requirements:

- Rust 1.88 or newer
- CUDA Toolkit 12.8 or newer on Linux when building GPU kernels, with 12.9 or newer recommended for Blackwell; set `LOOPY_CUDA_ARCHS=80,86,89,90,120a` for multi-architecture fatbins, or omit for native `sm_120a` on CUDA 12.8+
- On Windows, use the x64 MSVC developer shell and CUDA Toolkit 12.9. See [Windows CUDA builds](README.md#windows-cuda-builds) for the architecture setting.
- Apple Silicon macOS with Xcode Command Line Tools when working on Metal kernels
- Node.js 20+ for embedded Web UI script checks
- Python 3.10+ for the host-side regression tests and SASS inspection

Run local checks before submitting a pull request:

```sh
cargo test --workspace -- --test-threads=1
cargo clippy --workspace --all-targets -- -D warnings
python3 -B -m unittest discover -s scripts -p 'test_*.py'
node --check crates/loopy-cli/web/markdown.js
node --check crates/loopy-cli/web/app.js
node --test scripts/test_web_ui.mjs
```

## CUDA correctness and parity rules

Changes under `crates/loopy-cuda/kernels/` and `crates/loopy-engine/src/cuda/` must preserve bit-exact speculative parity and safe PDL synchronization:

1. Check generated SASS with `python3 scripts/pdl_sass_scan.py target/release/build/loopy-cuda-*/out --arch sm_120 --suspects`. The script needs the object directory as its first argument. Every PDL kernel must read prior kernel outputs through `loopy_ld_act` after `griddepcontrol.wait`.
2. Verify multi-step parity against `loopy:off` and run `cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --test-threads=1` on GPU hardware before merging kernel edits.
3. Measure both single-user MTP decode speed and prefill throughput on Qwen4 to confirm there is no regression.

For a synthetic comparison of the Inkling integer prefill defaults and single-plane attention on a CUDA host, run the following command. It alternates both modes and reports median latency after warmup. Real-model throughput still needs a separate measurement.

```sh
cargo test --release -p loopy-engine --test inkling2_attn_cuda_tests bench_integer_prefill_attention_precision -- --ignored --nocapture --test-threads=1
```

## Pull request guidelines

- Keep pull requests focused on one change.
- Add tests alongside new parser, protocol, sampling, or kernel behavior.
- Any contribution submitted is dual-licensed under `MIT OR Apache-2.0`.
