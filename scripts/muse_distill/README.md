# Muse-Distill 2× RTX 5090 Pipeline (`4B` + `1.7B` + WSP + `2L` DFlash-2 + Ora/RCO + `Q4qIlv4Pair`)

End-to-end, resumable distillation, Weight Space Programming (WSP), `2L` DFlash-2 drafter training, and Ora/RCO + `Q4qIlv4Pair` quantization pipeline for building both:

| Artifact | Base Student | Quant Profile | Target Footprint | Drafter (`2L` DFlash-2) |
| --- | --- | --- | --- | --- |
| **`Muse-Distill-4B`** | `Qwen/Qwen3-4B` (`36L`, `d=2560`, `32Q/8KV`, `hd=128`) | Ora/RCO `IQ3_XXS` / `IQ3_S` mixed | **`1.56 – 1.72 GiB`** | `2L` GQA-4 (`16Q/4KV`, `hd=128`), `block_size=16`, `rank=64` (`IQ2_S` + `Q3_K` `fc` + `Q5_0` selectors) |
| **`Muse-Distill-1.7B`** | `Qwen/Qwen3-1.7B` (`28L`, `d=2048`, `16Q/8KV`, `hd=128`) | Ora/RCO `Q4_K` mixed | **`~0.99 GiB`** | `2L` GQA-4 (`16Q/4KV`, `hd=128`), `block_size=16`, `rank=64` (`IQ2_S` + `Q3_K` `fc` + `Q5_0` selectors) |

Teacher model: `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` served via `loopy serve` continuous batching (`--parallel 32` / `64`, greedy decoding), with `dflash-Muse-Glimmer-1.5-30B-Q2_K_S-MIX.gguf` cached for single-stream verification.

---

## Quick Start (One Command)

### Topology A: Single 2-GPU RTX 5090 Box (`CUDA_VISIBLE_DEVICES=0,1`)

Runs 2 parallel `loopy serve` teacher instances (shard 0 on GPU 0, shard 1 on GPU 1), merges CoT data, trains `Qwen3-4B` (QLoRA `r=64` on GPU 0) and `Qwen3-1.7B` (full-BF16 on GPU 1) **in parallel**, then runs WSP bake → `2L` DFlash-2 training → Ora/RCO quant + `loopy pack` (`Q4qIlv4Pair`) + eval:

```bash
bash scripts/muse_distill/run_all.sh \
  --topology single-2gpu \
  --train-mode parallel \
  --work-dir "$HOME/muse_distill_work"
```

To train `Qwen3-4B` in **2-GPU FSDP2 full-BF16** instead of QLoRA `r=64`:

```bash
bash scripts/muse_distill/run_all.sh \
  --topology single-2gpu \
  --train-mode fsdp2 \
  --work-dir "$HOME/muse_distill_work"
```

### Topology B: Two Separate 1-GPU RTX 5090 Boxes (Box 0 + Box 1)

1. **Setup & 50/50 sharded CoT generation (run simultaneously on both boxes):**

   ```bash
   # On Box 0 (shard 0/2):
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 0 --only-step 0
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 0 --only-step 1

   # On Box 1 (shard 1/2):
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 1 --only-step 0
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 1 --only-step 1
   ```

2. **Exchange & merge the two CoT shards** (each box needs the merged JSONL before Step 2):

   ```bash
   # Example via scp (run from Box 0):
   scp box1:~/muse_distill_work/cot/cot_shard_1.jsonl ~/muse_distill_work/cot/
   cat ~/muse_distill_work/cot/cot_shard_0.jsonl ~/muse_distill_work/cot/cot_shard_1.jsonl \
     > ~/muse_distill_work/cot/cot_merged.jsonl
   scp ~/muse_distill_work/cot/cot_merged.jsonl box1:~/muse_distill_work/cot/
   ```

3. **Train, WSP-bake, train `2L` DFlash-2, quantize, pack & eval in parallel:**
   - **Box 0** owns `Muse-Distill-4B` (`Qwen3-4B` QLoRA `r=64` → BF16 merge → WSP → DFlash-2 → Ora/RCO `1.56–1.72 GiB` + `Q4qIlv4Pair`).
   - **Box 1** owns `Muse-Distill-1.7B` (`Qwen3-1.7B` full-BF16 → WSP → DFlash-2 → Ora/RCO `0.99 GiB` + `Q4qIlv4Pair`).

   ```bash
   # On Box 0:
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 0 --from-step 2

   # On Box 1:
   bash scripts/muse_distill/run_all.sh --topology two-box --box-id 1 --from-step 2
   ```

---

## Pipeline Stages

| Stage | Script | Purpose |
| --- | --- | --- |
| **0. Setup** | `00_setup_5090.sh` | Idempotent `uv` venv (PyTorch CUDA 12.8 `sm_120`, `transformers`, `datasets`, `accelerate`, `peft`, `bitsandbytes`, `safetensors`, `gguf`, `httpx`), builds `loopy` CUDA & `llama.cpp` (`llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-cli`), downloads & SHA-256 verifies teacher GGUF + DFlash-2 drafter. |
| **1. CoT Generation** | `01_generate_cot.py` | Async `B=32/64` generator hitting `loopy serve` (greedy `temperature=0.0`, no penalties — required by `ModelArch::Glimmer`), 2-GPU sharding, crash-safe JSONL resume, curated high-bar math/code/analysis/Muse prompt mix + HF datasets, multi-format Glimmer (`to=self`/`to=user`) & `<think>` parser, and strict rejection filtering (repetition, length, numeric ground-truth checks). |
| **2. Student SFT** | `02_train_student.py` | Resumable `qlora` (`r=64` NF4 + auto BF16 merge-and-unload), `full-bf16`, or `fsdp2` trainer with packed 4096-token sequences, cosine LR, gradient checkpointing, periodic eval loss, and assistant-only loss masking preserving Qwen3 `<think>...</think>`. |
| **3. WSP Bake** | `03_wsp_bake.py` | Closed-form Weight Space Programming ($\Delta W = -\alpha \hat{r}(\hat{r}^\top W)$) across middle-late residual-writing projections (`o_proj`, `down_proj`) with optional orthogonalized style steering and automatic held-out PPL + coherence guard. |
| **4. `2L` DFlash-2** | `04_train_dflash2.py` | Trains a 2-layer DFlash-2 drafter matching `crates/loopy-core/src/dflash2_config.rs` and `crates/loopy-engine/src/glimmer_weights.rs` verbatim (`dflash.block_size=16`, `dflash.target_layers` [4 taps], `tokenizer.ggml.mask_token_id`, `fc.weight`, `enc.output_norm.weight`, `blk.{0,1}.*`, `output_norm.weight`, `selector_hidden`/`selector_predecessor`/`selector_successor` rank 64) and writes a valid GGUF v3 binary directly. |
| **5. Quant, Pack & Eval** | `05_quant_pack_eval.sh` | Converts BF16 student → F16 GGUF, builds `llama-imatrix` calibration, applies Ora/RCO mixed-precision quantization (`4B`: `IQ3_XXS`/`IQ3_S` `1.56–1.72 GiB`; `1.7B`: `Q4_K` `0.99 GiB`; `2L DFlash-2`: `IQ2_S` + `Q3_K` `fc` + `Q5_0` selectors), builds zero-padding `Q4qIlv4Pair` `.lpack` caches via `loopy pack`, and runs PPL + prompt + greedy DFlash-2 parity + `tok/s` eval. |

---

## Exact `loopy-engine` DFlash-2 GGUF Contract

`04_train_dflash2.py` exports the exact schema required by `crates/loopy-core/src/dflash2_config.rs`, `crates/loopy-core/src/dflash2_cpu_ref.rs`, and `crates/loopy-engine/src/glimmer_weights.rs`:

- **Metadata keys**: `general.architecture="dflash"`, `dflash.block_count=2`, `dflash.embedding_length`, `dflash.feed_forward_length`, `dflash.attention.head_count=16`, `dflash.attention.head_count_kv=4`, `dflash.attention.key_length=128`, `dflash.attention.value_length=128`, `dflash.attention.causal=false`, `dflash.attention.layer_norm_rms_epsilon=1e-6`, `dflash.rope.freq_base=1000000.0`, `dflash.rope.dimension_count=128`, `dflash.block_size=16`, `dflash.conv_kernel_size=4`, `dflash.conv_group_size=128`, `dflash.selector_rank=64`, `dflash.selector_top_k=16`, `dflash.target_layers` (4-element `I32` array), `dflash.attention.sliding_window=0`, `tokenizer.ggml.mask_token_id`.
- **Tensors (`6 + 15 × 2 = 36` total, GGML dims `[cols, rows]`)**:
  - Global: `fc.weight` `[4*d, d]`, `enc.output_norm.weight` `[d]`, `output_norm.weight` `[d]`, `selector_hidden.weight` `[d, 64]`, `selector_predecessor.weight` `[64, vocab]`, `selector_successor.weight` `[64, vocab]`.
  - Per layer `il ∈ {0, 1}`: `blk.{il}.attn_norm.weight` `[d]`, `blk.{il}.ffn_norm.weight` `[d]`, `blk.{il}.attn_q_norm.weight` `[128]`, `blk.{il}.attn_k_norm.weight` `[128]`, `blk.{il}.attn_q.weight` `[d, 2048]`, `blk.{il}.attn_k.weight` `[d, 512]`, `blk.{il}.attn_v.weight` `[d, 512]`, `blk.{il}.attn_output.weight` `[2048, d]`, `blk.{il}.ffn_gate.weight` `[d, ff]`, `blk.{il}.ffn_up.weight` `[d, ff]`, `blk.{il}.ffn_down.weight` `[ff, d]`, `blk.{il}.attn_conv_base` `[d, 4, 2]` (F32, 3D), `blk.{il}.attn_conv_proj.weight` `[d, 2*4*(d/128)]`, `blk.{il}.ffn_conv_base` `[d, 4, 2]` (F32, 3D), `blk.{il}.ffn_conv_proj.weight` `[d, 2*4*(d/128)]`.
- Every 2D matrix column count (`2560`, `2048`, `6144`, `9728`, `8192`, `10240`) is divisible by `512` (`2 × QK_K`), guaranteeing 100% zero-padding `Q4qIlv4Pair` eligibility in `loopy pack`.

---

## Local CPU Smoke Test

Run offline without a GPU to validate filtering/sharding, WSP orthogonal projection math, assistant-only loss masking, and DFlash-2 GGUF binary compliance against `loopy-gguf` / `DFlash2Config`:

```bash
python3 -m py_compile scripts/muse_distill/*.py
bash -n scripts/muse_distill/*.sh
python3 scripts/muse_distill/test_pipeline_smoke.py
```
