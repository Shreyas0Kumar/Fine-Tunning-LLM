"""
Portable (Q)LoRA fine-tuning for ORACC-Assist.

The script auto-detects the runtime:

* **CUDA GPU present**  -> loads the base model in 4-bit (QLoRA) via bitsandbytes,
  which lets a 3B-class model such as ``microsoft/Phi-3.5-mini-instruct`` train on
  a single ~8-12 GB card.
* **No GPU**            -> loads in the highest precision the device supports and
  trains a LoRA adapter. Point ``model.base_id`` at a small instruct model
  (e.g. ``HuggingFaceTB/SmolLM2-360M-Instruct``) for a feasible CPU smoke run.

Training only supervises the assistant turn (the prompt is masked), using each
model's own chat template.

Usage::

    python -m train.finetune_lora                       # uses configs/app.yaml
    python -m train.finetune_lora --base-id <model> --max-per-task 5000 --epochs 2
    python -m train.finetune_lora --smoke               # tiny fast run to verify wiring
"""
from __future__ import annotations

import argparse
import os
from typing import List

import yaml

CFG_PATH = "./configs/app.yaml"


def load_cfg() -> dict:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _default_target_modules(model) -> List[str]:
    """Pick sensible LoRA target modules for common decoder architectures.

    Matches attention and MLP projections independently, because architectures
    mix conventions: Phi-3/3.5 packs attention into ``qkv_proj`` and the MLP into
    ``gate_up_proj`` while still using Llama-style ``o_proj``/``down_proj``. An
    earlier version scanned one flat Llama-shaped list and returned as soon as it
    matched anything, so Phi-3.5 silently trained only ``o_proj`` + ``down_proj``
    -- no query/key/value adaptation at all, which is where LoRA does most of its
    work.
    """
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    attn = ["q_proj", "k_proj", "v_proj", "qkv_proj", "Wqkv",
            "o_proj", "out_proj"]
    mlp = ["gate_proj", "up_proj", "gate_up_proj", "down_proj", "fc1", "fc2"]

    found = [n for n in attn if n in names] + [n for n in mlp if n in names]
    if found:
        return found
    return ["q_proj", "v_proj"]


def _detect_accelerator(torch, allow_4bit: bool = True) -> dict:
    """Figure out the best training plan for the current hardware.

    * NVIDIA CUDA  -> 4-bit QLoRA (bitsandbytes), bf16, device_map=auto
    * AMD ROCm     -> bf16 LoRA (bitsandbytes 4-bit is NVIDIA-only), device_map=auto.
                      A ROCm build of PyTorch exposes the AMD GPU through the same
                      ``torch.cuda`` API, so the Trainer path is unchanged.
    * CPU          -> fp32 LoRA
    DirectML (AMD/Intel GPU on native Windows) is *detected* and reported, but the
    Hugging Face Trainer cannot drive it reliably, so we recommend WSL2+ROCm or a
    cloud GPU instead of silently producing a broken run.
    """
    is_rocm = getattr(torch.version, "hip", None) is not None
    if torch.cuda.is_available():
        kind = "rocm" if is_rocm else "cuda"
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = kind
        # bf16 tensor cores only exist on Ampere (sm_80) and newer. On Turing
        # (T4, sm_75) torch.cuda.is_bf16_supported() still reports True because
        # bf16 is *emulated* — it runs, but off the tensor-core path, roughly an
        # order of magnitude slower than fp16. Pick fp16 there instead.
        try:
            major = torch.cuda.get_device_capability(0)[0]
        except Exception:
            major = 8
        use_bf16 = major >= 8
        return {
            "kind": kind, "device_name": name,
            "use_4bit": (kind == "cuda") and allow_4bit,
            "dtype": torch.bfloat16 if use_bf16 else torch.float16,
            "device_map": "auto",
            "bf16": use_bf16, "fp16": not use_bf16,
        }

    # No CUDA/ROCm device visible. Flag DirectML if present so the message is useful.
    try:
        import torch_directml  # noqa: F401
        dml = True
    except Exception:
        dml = False
    if dml:
        print("[train] DirectML GPU detected, but HF Trainer training on DirectML "
              "is unreliable. Use WSL2 + ROCm or a cloud GPU. Falling back to CPU.")
    return {
        "kind": "cpu", "device_name": "cpu", "use_4bit": False,
        "dtype": torch.float32, "device_map": None, "bf16": False, "fp16": False,
    }


def _load_splits(cfg: dict):
    """Return (train, eval) HF datasets from the built instruction data."""
    from datasets import load_dataset, load_from_disk

    hf_dir = cfg["paths"]["hf_dataset_dir"]
    if os.path.isdir(hf_dir):
        dd = load_from_disk(hf_dir)
        return dd["train"], dd.get("validation")

    instr_dir = os.path.join(cfg["paths"]["data_dir"], "instructions")
    data_files = {"train": os.path.join(instr_dir, "train.jsonl")}
    val = os.path.join(instr_dir, "validation.jsonl")
    if os.path.isfile(val):
        data_files["validation"] = val
    dd = load_dataset("json", data_files=data_files)
    return dd["train"], dd.get("validation")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    cfg = load_cfg()
    tcfg = cfg["train"]

    ap = argparse.ArgumentParser(description="(Q)LoRA fine-tuning for ORACC-Assist.")
    ap.add_argument("--base-id", default=cfg["model"]["base_id"])
    ap.add_argument("--output-dir", default=tcfg["output_dir"])
    ap.add_argument("--epochs", type=float, default=tcfg["epochs"])
    ap.add_argument("--max-per-task", type=int, default=tcfg.get("max_per_task"))
    ap.add_argument("--max-seq-len", type=int, default=tcfg["max_seq_len"])
    ap.add_argument("--batch-size", type=int, default=tcfg["per_device_batch_size"],
                    help="Per-device batch size (use 1 on ~6 GB VRAM).")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny run (few steps, small model) to verify the pipeline.")
    ap.add_argument("--no-4bit", action="store_true",
                    help="Disable bitsandbytes 4-bit even on NVIDIA (needed on AMD/ROCm).")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="Enable gradient checkpointing (fits larger models in small VRAM).")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )

    plan = _detect_accelerator(torch, allow_4bit=not args.no_4bit)
    base_id = args.base_id
    if args.smoke:
        base_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
        print(f"[train] SMOKE mode -> {base_id}")

    print(f"[train] base={base_id} | accelerator={plan['kind']} "
          f"({plan['device_name']}) | 4bit={plan['use_4bit']} "
          f"| precision={'bf16' if plan['bf16'] else 'fp16' if plan['fp16'] else 'fp32'}")

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # ---- model (4-bit QLoRA only on NVIDIA CUDA; bf16 LoRA on ROCm) ----
    quant_cfg = None
    if plan["use_4bit"]:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=plan["dtype"],
        )
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=quant_cfg,
        torch_dtype=plan["dtype"],
        device_map=plan["device_map"],
    )
    model.config.use_cache = False
    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model)

    target_modules = tcfg.get("target_modules") or _default_target_modules(model)
    print(f"[train] LoRA target modules: {target_modules}")
    lora = LoraConfig(
        r=tcfg["lora_r"], lora_alpha=tcfg["lora_alpha"],
        lora_dropout=tcfg["lora_dropout"], bias="none",
        task_type="CAUSAL_LM", target_modules=target_modules,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Gradient checkpointing trades compute for memory — essential on small-VRAM
    # GPUs (e.g. a 6 GB card). enable_input_require_grads() lets gradients flow
    # through the frozen, checkpointed base to the LoRA layers.
    if args.grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("[train] gradient checkpointing enabled")

    # ---- data ----
    train_ds, eval_ds = _load_splits(cfg)
    if args.max_per_task:
        train_ds = train_ds.shuffle(seed=42).select(
            range(min(len(train_ds), args.max_per_task * 3))
        )
    if args.smoke:
        train_ds = train_ds.select(range(min(64, len(train_ds))))
        if eval_ds is not None:
            eval_ds = eval_ds.select(range(min(16, len(eval_ds))))

    def render(batch):
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
        # labels are created by DataCollatorForLanguageModeling(mlm=False),
        # which clones input_ids after padding and masks pad tokens to -100.
        return tok(texts, truncation=True, max_length=args.max_seq_len, padding=False)

    keep_cols = train_ds.column_names
    train_tok = train_ds.map(render, batched=True, remove_columns=keep_cols)
    eval_tok = (eval_ds.map(render, batched=True, remove_columns=eval_ds.column_names)
                if eval_ds is not None else None)

    from transformers import DataCollatorForLanguageModeling, Trainer
    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    targ_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs if not args.smoke else 1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=tcfg["grad_accum"],
        learning_rate=float(tcfg["learning_rate"]),
        warmup_ratio=tcfg["warmup_ratio"],
        weight_decay=tcfg["weight_decay"],
        logging_steps=tcfg["logging_steps"],
        save_steps=tcfg["save_steps"],
        save_total_limit=2,
        bf16=plan["bf16"],
        fp16=plan["fp16"],
        report_to="none",
        max_steps=8 if args.smoke else -1,
        eval_steps=tcfg["eval_steps"],
    )

    # TrainingArguments has churned across transformers majors: `eval_strategy`
    # was `evaluation_strategy` before 4.46, and `group_by_length` was dropped in
    # 5.x. Probe the signature so one script runs on whatever the environment
    # (Colab installs the latest) happens to ship.
    import inspect
    supported = set(inspect.signature(TrainingArguments.__init__).parameters)

    eval_mode = "steps" if eval_tok is not None else "no"
    if "eval_strategy" in supported:
        targ_kwargs["eval_strategy"] = eval_mode
    elif "evaluation_strategy" in supported:
        targ_kwargs["evaluation_strategy"] = eval_mode

    # Examples run from ~100 to >1000 tokens, so length-sorted batching saves a
    # lot of padded-token compute. Nice-to-have, not load-bearing — skip it
    # silently where the installed version no longer offers it.
    for opt, val in (("group_by_length", True), ("dataloader_num_workers", 2)):
        if opt in supported:
            targ_kwargs[opt] = val
        else:
            print(f"[train] note: TrainingArguments has no '{opt}' in "
                  f"transformers {__import__('transformers').__version__}; skipping")

    targs = TrainingArguments(**targ_kwargs)

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=train_tok, eval_dataset=eval_tok,
        data_collator=collator,
    )
    trainer.train()

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"[train] adapter saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
