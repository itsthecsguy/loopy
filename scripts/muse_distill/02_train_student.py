#!/usr/bin/env python3
"""Stage 2: Resumable BF16 / QLoRA r=64 / FSDP2 student trainer for Qwen3-4B & Qwen3-1.7B.

Features:
- Modes:
    * `qlora`: 4-bit NF4 double-quant base + BF16 compute + LoRA r=64 on all 7 linear
      projections, followed by automatic BF16 reload and `merge_and_unload()` to a clean
      standalone BF16 HF checkpoint.
    * `full-bf16`: Single-GPU full-parameter BF16 fine-tuning (ideal for Qwen3-1.7B on 1x 5090).
    * `fsdp2`: 2-GPU FSDP2 full-parameter BF16 fine-tuning (`torchrun --nproc_per_node=2`)
      for Qwen3-4B across 2x RTX 5090.
- Assistant-only loss masking preserving Qwen3's `<think>...</think>` chat template cleanly
  (all `<|im_start|>system` and `<|im_start|>user` tokens masked to `-100`; only assistant
  reasoning + final answer + `<|im_end|>` contribute to cross-entropy loss).
- Greedy first-fit sequence packing up to `--seq-len` (default 4096) with exact `-100` label
  preservation across packed boundaries.
- Cosine LR schedule with warmup, gradient checkpointing (`use_reentrant=False`), periodic
  held-out eval loss, and automatic checkpoint resumption.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# ---------------------------------------------------------------------------
# Pure, unit-testable Qwen3 formatting, assistant-only masking & packing
# ---------------------------------------------------------------------------
def format_qwen3_chat_parts(
    system: str,
    user: str,
    assistant_text: str,
) -> Tuple[str, str]:
    """Returns `(prompt_prefix, assistant_completion)` matching Qwen3 ChatML verbatim.

    Preserves `<think>...</think>` inside `assistant_text` without double-inserting tags.
    """
    sys_clean = system.strip()
    usr_clean = user.strip()
    asst_clean = assistant_text.strip()
    prefix = (
        f"<|im_start|>system\n{sys_clean}<|im_end|>\n"
        f"<|im_start|>user\n{usr_clean}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    completion = f"{asst_clean}<|im_end|>\n"
    return prefix, completion


def build_masked_token_example(
    encode_fn: Callable[[str], List[int]],
    system: str,
    user: str,
    assistant_text: str,
    max_seq_len: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenizes one sample with strict assistant-only label masking (`-100` on prompt)."""
    prefix_text, completion_text = format_qwen3_chat_parts(system, user, assistant_text)
    prompt_ids = encode_fn(prefix_text)
    asst_ids = encode_fn(completion_text)
    if not asst_ids:
        return None
    input_ids = prompt_ids + asst_ids
    labels = ([-100] * len(prompt_ids)) + list(asst_ids)
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    # Ensure at least one supervised assistant token survived truncation
    if not any(lbl != -100 for lbl in labels):
        return None
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


def pack_tokenized_examples(
    examples: Sequence[Dict[str, List[int]]],
    seq_len: int,
    pad_token_id: int,
) -> List[Dict[str, List[int]]]:
    """Packs variable-length tokenized examples into fixed `seq_len` chunks.

    Preserves `-100` prompt masks and pads trailing unused positions with `pad_token_id`
    (with `label = -100` and `attention_mask = 0`) while keeping `position_ids` reset per
    packed conversation so RoPE distances never bleed across packed samples.
    """
    packed: List[Dict[str, List[int]]] = []
    cur_ids: List[int] = []
    cur_lbl: List[int] = []
    cur_pos: List[int] = []

    def flush() -> None:
        nonlocal cur_ids, cur_lbl, cur_pos
        if not cur_ids:
            return
        pad_n = seq_len - len(cur_ids)
        packed.append(
            {
                "input_ids": cur_ids + ([pad_token_id] * pad_n),
                "labels": cur_lbl + ([-100] * pad_n),
                "attention_mask": ([1] * len(cur_ids)) + ([0] * pad_n),
                "position_ids": cur_pos + ([0] * pad_n),
            }
        )
        cur_ids, cur_lbl, cur_pos = [], [], []

    for ex in examples:
        ids = ex["input_ids"]
        lbl = ex["labels"]
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            lbl = lbl[:seq_len]
        if cur_ids and len(cur_ids) + len(ids) > seq_len:
            flush()
        cur_ids.extend(ids)
        cur_lbl.extend(lbl)
        cur_pos.extend(range(len(ids)))
        if len(cur_ids) == seq_len:
            flush()
    flush()
    return packed


def load_cot_jsonl(path: pathlib.Path) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            system = str(obj.get("system") or "You are Muse, a helpful reasoning assistant.")
            prompt = str(obj.get("prompt") or "").strip()
            asst = str(obj.get("assistant_text") or "").strip()
            if not asst and "thinking" in obj and "answer" in obj:
                asst = f"<think>\n{obj['thinking']}\n</think>\n\n{obj['answer']}"
            if prompt and asst:
                rows.append((system, prompt, asst))
    return rows


# ---------------------------------------------------------------------------
# PyTorch / HF training implementation
# ---------------------------------------------------------------------------
def _find_latest_checkpoint(work_dir: pathlib.Path) -> Optional[pathlib.Path]:
    if not work_dir.is_dir():
        return None
    ckpts = []
    for p in work_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    return max(ckpts, key=lambda x: x[0])[1] if ckpts else None


def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_main(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, Dataset
    from torch.utils.data.distributed import DistributedSampler
    from transformers import AutoModelForCausalLM, AutoTokenizer

    is_fsdp2 = args.mode == "fsdp2"
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    if is_fsdp2 and world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = pathlib.Path(args.output_dir)
    ckpt_root = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir.parent / f"{out_dir.name}_ckpts")
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Resolve warm-start checkpoint (--init-model-dir) vs base HF model (--model-id)
    load_model_source = args.init_model_dir.strip() if getattr(args, "init_model_dir", "") else args.model_id
    tok_source = load_model_source if (
        pathlib.Path(load_model_source).is_dir()
        and (pathlib.Path(load_model_source) / "tokenizer_config.json").is_file()
    ) else args.model_id

    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    def encode_no_special(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    raw_rows = load_cot_jsonl(pathlib.Path(args.dataset))
    if not raw_rows:
        raise RuntimeError(f"No valid training examples found in {args.dataset}")
    rng = random.Random(args.seed)
    rng.shuffle(raw_rows)

    n_eval = max(1, min(args.max_eval_samples, int(len(raw_rows) * args.eval_ratio)))
    if len(raw_rows) <= 4:
        eval_raw = raw_rows[:1]
        train_raw = raw_rows
    else:
        eval_raw = raw_rows[:n_eval]
        train_raw = raw_rows[n_eval:]

    train_ex = [
        ex
        for (s, u, a) in train_raw
        if (ex := build_masked_token_example(encode_no_special, s, u, a, args.seq_len)) is not None
    ]
    eval_ex = [
        ex
        for (s, u, a) in eval_raw
        if (ex := build_masked_token_example(encode_no_special, s, u, a, args.seq_len)) is not None
    ]

    train_packed = pack_tokenized_examples(train_ex, args.seq_len, pad_id)
    eval_packed = pack_tokenized_examples(eval_ex, args.seq_len, pad_id)
    if is_main:
        print(
            f"[02_train_student] model={args.model_id} init={load_model_source} mode={args.mode} "
            f"optim={args.optim} rslora={args.use_rslora} "
            f"train_raw={len(train_ex)} -> packed={len(train_packed)} (seq_len={args.seq_len}), "
            f"eval_packed={len(eval_packed)}"
        )

    class PackedDataset(Dataset):
        def __init__(self, items: List[Dict[str, List[int]]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            it = self.items[idx]
            return {
                "input_ids": torch.tensor(it["input_ids"], dtype=torch.long),
                "labels": torch.tensor(it["labels"], dtype=torch.long),
                "attention_mask": torch.tensor(it["attention_mask"], dtype=torch.long),
                "position_ids": torch.tensor(it["position_ids"], dtype=torch.long),
            }

    train_ds = PackedDataset(train_packed)
    eval_ds = PackedDataset(eval_packed)
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if is_fsdp2 and world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=False,
    )
    eval_loader = DataLoader(eval_ds, batch_size=args.micro_batch_size, shuffle=False)

    # Load model according to mode
    attn_impl = "sdpa"
    if args.mode == "qlora":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            load_model_source,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map={"": f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"},
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            use_rslora=bool(args.use_rslora),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        if is_main:
            model.print_trainable_parameters()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_model_source,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if is_fsdp2 and world_size > 1:
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            for layer in model.model.layers:
                fully_shard(layer, mp_policy=mp_policy)
            fully_shard(model, mp_policy=mp_policy)
        else:
            model.to(device)

    # Optimizer selection (supports paged_adamw_8bit for 4B full-BF16 or r=128 rsLoRA on 32 GiB VRAM)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.lr > 0 else (2e-4 if args.mode == "qlora" else 2e-5)
    opt_choice = args.optim
    if opt_choice == "auto":
        opt_choice = "adamw_8bit" if (args.mode == "full-bf16" and device.type == "cuda") else "adamw"
    try:
        if opt_choice == "paged_adamw_8bit" and device.type == "cuda":
            import bitsandbytes as bnb  # type: ignore

            optimizer: Any = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=args.weight_decay)
        elif opt_choice == "adamw_8bit" and device.type == "cuda":
            import bitsandbytes as bnb  # type: ignore

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=lr,
                weight_decay=args.weight_decay,
                fused=(device.type == "cuda" and not is_fsdp2),
            )
    except Exception as exc:
        if is_main:
            print(f"[02_train_student] Falling back to torch.optim.AdamW ({opt_choice} unavailable: {exc})", file=sys.stderr)
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)

    # Resume state if checkpoint exists (for qlora & full-bf16 where weights are checkpointed)
    start_step = 0
    best_eval_loss = float("inf")
    resume_path = pathlib.Path(args.resume_from) if args.resume_from else _find_latest_checkpoint(ckpt_root)
    if not is_fsdp2 and resume_path is not None and (resume_path / "trainer_state.json").is_file():
        st = json.loads((resume_path / "trainer_state.json").read_text())
        weight_restored = False
        if args.mode == "qlora":
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            adapter_sf = resume_path / "adapter_model.safetensors"
            if adapter_sf.is_file():
                set_peft_model_state_dict(model, load_file(str(adapter_sf)))
                weight_restored = True
        else:
            state_pt = resume_path / "model_state.pt"
            if state_pt.is_file():
                model.load_state_dict(torch.load(state_pt, map_location=device))
                weight_restored = True
        if weight_restored:
            start_step = int(st.get("global_step", 0))
            best_eval_loss = float(st.get("best_eval_loss", float("inf")))
            opt_pt = resume_path / "optimizer.pt"
            if opt_pt.is_file():
                optimizer.load_state_dict(torch.load(opt_pt, map_location=device))
            if is_main:
                print(f"[02_train_student] Resumed from {resume_path} at global_step={start_step}")

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    @torch.no_grad()
    def run_eval() -> float:
        model.eval()
        losses: List[float] = []
        for batch in eval_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(**batch)
            losses.append(float(out.loss.detach().cpu()))
        model.train()
        return sum(losses) / max(1, len(losses))

    def save_checkpoint(step: int, eval_loss: float) -> Optional[pathlib.Path]:
        if is_fsdp2:
            return None
        cdir = ckpt_root / f"checkpoint-{step}"
        if is_main:
            cdir.mkdir(parents=True, exist_ok=True)
            if args.mode == "qlora":
                model.save_pretrained(cdir)
            else:
                torch.save(model.state_dict(), cdir / "model_state.pt")
            torch.save(optimizer.state_dict(), cdir / "optimizer.pt")
            (cdir / "trainer_state.json").write_text(
                json.dumps(
                    {"global_step": step, "eval_loss": eval_loss, "best_eval_loss": best_eval_loss},
                    indent=2,
                )
            )
        return cdir

    model.train()
    global_step = start_step
    accum_loss = 0.0
    t_start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for micro_idx, batch in enumerate(train_loader):
            # Fast-forward skipped steps on resume
            est_step = epoch * steps_per_epoch + (micro_idx // args.grad_accum)
            if est_step < start_step:
                continue
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()
            accum_loss += float(loss.detach().cpu())

            is_step_boundary = ((micro_idx + 1) % args.grad_accum == 0) or (micro_idx + 1 == len(train_loader))
            if not is_step_boundary:
                continue

            cur_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr, min_lr_ratio=args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if is_main and (global_step % args.log_every == 0 or global_step == 1):
                elapsed = max(1e-3, time.monotonic() - t_start)
                steps_done = max(1, global_step - start_step)
                sps = steps_done / elapsed
                eta_min = max(0.0, (total_steps - global_step) / max(1e-6, sps) / 60.0)
                print(
                    f"[02_train_student] step={global_step}/{total_steps} epoch={epoch + 1} "
                    f"loss={accum_loss:.4f} lr={cur_lr:.2e} ({sps:.2f} step/s, eta={eta_min:.1f}m)"
                )
            accum_loss = 0.0

            if args.eval_every > 0 and global_step % args.eval_every == 0:
                ev_loss = run_eval()
                ev_ppl = math.exp(min(20.0, ev_loss))
                if ev_loss < best_eval_loss:
                    best_eval_loss = ev_loss
                if is_main:
                    print(
                        f"[02_train_student] step={global_step} eval_loss={ev_loss:.4f} "
                        f"eval_ppl={ev_ppl:.2f} (best={best_eval_loss:.4f})"
                    )
                    save_checkpoint(global_step, ev_loss)

            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_eval = run_eval()
    if is_main:
        print(f"[02_train_student] Training complete: final_eval_loss={final_eval:.4f}")

    # Export clean standalone BF16 HF checkpoint
    if args.mode == "qlora":
        adapter_dir = ckpt_root / "final_adapter"
        if is_main:
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"[02_train_student] Reloading base {load_model_source} in BF16 and merging LoRA r={args.lora_r} (rslora={args.use_rslora}) -> {out_dir}")
            from peft import PeftModel

            base_bf16 = AutoModelForCausalLM.from_pretrained(
                load_model_source,
                torch_dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
            merged = PeftModel.from_pretrained(base_bf16, str(adapter_dir))
            merged = merged.merge_and_unload()
            merged.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
    elif is_fsdp2 and world_size > 1:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        full_sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if is_main:
            base_cpu = AutoModelForCausalLM.from_pretrained(
                load_model_source, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
            )
            base_cpu.load_state_dict(full_sd, strict=True)
            base_cpu.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
        dist.barrier()
        dist.destroy_process_group()
    else:
        if is_main:
            model.to(dtype=torch.bfloat16)
            model.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)

    if is_main:
        meta = {
            "base_model": args.model_id,
            "init_model_dir": args.init_model_dir or None,
            "mode": args.mode,
            "optim": opt_choice,
            "seq_len": args.seq_len,
            "lora_r": args.lora_r if args.mode == "qlora" else None,
            "lora_alpha": args.lora_alpha if args.mode == "qlora" else None,
            "use_rslora": bool(args.use_rslora) if args.mode == "qlora" else False,
            "global_steps": global_step,
            "final_eval_loss": final_eval,
            "final_eval_ppl": round(math.exp(min(20.0, final_eval)), 4),
            "best_eval_loss": min(best_eval_loss, final_eval),
        }
        (out_dir / "distill_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[02_train_student] Saved clean BF16 checkpoint -> {out_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Resumable QLoRA / BF16 / FSDP2 student trainer for Qwen3-4B & 1.7B.")
    ap.add_argument("--model-id", required=True, help="Base HF model (Qwen/Qwen3-4B or Qwen/Qwen3-1.7B)")
    ap.add_argument("--init-model-dir", default="", help="Optional warm-start BF16 HF checkpoint dir (e.g. V1 student for V2 curriculum)")
    ap.add_argument("--mode", default="qlora", choices=["qlora", "full-bf16", "fsdp2"])
    ap.add_argument("--optim", default="auto", choices=["auto", "adamw", "adamw_8bit", "paged_adamw_8bit"], help="Optimizer (paged_adamw_8bit recommended for 4B full-BF16 or r=128 rsLoRA)")
    ap.add_argument("--dataset", required=True, help="Merged CoT JSONL from 01_generate_cot.py")
    ap.add_argument("--output-dir", required=True, help="Final clean BF16 HF checkpoint directory")
    ap.add_argument("--checkpoint-dir", default="", help="Intermediate resumable checkpoint directory")
    ap.add_argument("--resume-from", default="", help="Explicit checkpoint-* directory to resume from")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional step cap (0 = full epochs)")
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = auto (2e-4 qlora, 2e-5 full-bf16/fsdp2)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.05, help="Cosine decay floor ratio")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--use-rslora", action="store_true", help="Enable Rank-Stabilized LoRA (recommended for r=128)")
    ap.add_argument("--eval-ratio", type=float, default=0.03)
    ap.add_argument("--max-eval-samples", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    train_main(args)


if __name__ == "__main__":
    main()
