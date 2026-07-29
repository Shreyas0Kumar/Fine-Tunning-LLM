"""
Evaluation harness for ORACC-Assist.

Two modes:

* **generation** — score a model on held-out translation / morphology, and
  (optionally) compare a base model against its fine-tuned LoRA adapter.

      python -m eval.evaluate generation --task translation --limit 200
      python -m eval.evaluate generation --task translation --adapter outputs/oracc-lora --compare

* **retrieval** — Recall@k and MRR of the hybrid retriever, using each held-out
  sentence's English translation as the query and checking whether the matching
  transliteration chunk is retrieved.

      python -m eval.evaluate retrieval --limit 300

Results are written to ``results/`` as JSON and a Markdown report suitable for
dropping straight into the README.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as stats
from typing import Dict, List, Optional

import yaml

from eval.metrics import corpus_chrf, morphology_score, mrr, recall_at_k

CFG_PATH = "./configs/app.yaml"
RESULTS_DIR = "results"


def load_cfg() -> dict:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path: str, limit: Optional[int]) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


# --------------------------------------------------------------------------- #
# generation eval
# --------------------------------------------------------------------------- #
def _disable_broken_torchao_probe() -> None:
    """Keep peft's torchao dispatcher from exploding on an outdated torchao.

    ``peft.import_utils.is_torchao_available()`` *raises* ImportError when it finds
    a torchao older than peft supports, instead of returning False -- and every
    LoRA injection walks the torchao dispatcher on its way to the default one.
    Colab preinstalls torchao 0.10.0 against a peft that wants >0.16, so loading an
    adapter onto an unquantised base model dies there. (Training never hits it: the
    bitsandbytes 4-bit dispatcher matches first and short-circuits the walk.)
    We do not use torchao quantisation at all, so force the probe to report False.
    """
    import importlib

    try:
        from peft.import_utils import is_torchao_available
    except Exception:
        return
    try:
        is_torchao_available()
        return  # torchao is absent or new enough -- leave peft alone
    except ImportError as exc:
        print(f"[eval] disabling peft's torchao integration: {exc}")

    for mod_name in ("peft.import_utils", "peft.tuners.lora.torchao"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, "is_torchao_available"):
            mod.is_torchao_available = lambda: False


def _load_model(base_id: str, adapter: Optional[str]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    # bf16 tensor cores start at Ampere (sm_80); on Turing (T4) bf16 is emulated
    # and roughly an order of magnitude slower, so use fp16 there. Same check as
    # ``_detect_accelerator`` in train/finetune_lora.py.
    if has_cuda:
        try:
            major = torch.cuda.get_device_capability(0)[0]
        except Exception:
            major = 8
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
    )
    if adapter:
        _disable_broken_torchao_probe()
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def _generate(model, tok, rows: List[Dict], max_new_tokens: int) -> List[str]:
    import torch

    preds = []
    for i, r in enumerate(rows):
        prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"]
        text = tok.apply_chat_template(prompt_msgs, tokenize=False,
                                       add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        preds.append(tok.decode(new_tokens, skip_special_tokens=True).strip())
        if (i + 1) % 25 == 0:
            print(f"  generated {i + 1}/{len(rows)}")
    return preds


def _score(task: str, rows: List[Dict], preds: List[str]) -> Dict:
    refs = [r["messages"][-1]["content"] for r in rows]
    if task == "translation":
        return {"chrf": round(corpus_chrf(list(zip(preds, refs))), 2), "n": len(rows)}
    # morphology
    per = [morphology_score(p, g) for p, g in zip(preds, refs)]
    return {
        "lemma_acc": round(100 * stats.mean(m["lemma_acc"] for m in per), 2),
        "pos_acc": round(100 * stats.mean(m["pos_acc"] for m in per), 2),
        "coverage": round(100 * stats.mean(m["coverage"] for m in per), 2),
        "n": len(rows),
    }


def run_generation(args) -> None:
    cfg = load_cfg()
    base_id = args.base_id or cfg["model"]["base_id"]
    eval_path = os.path.join(cfg["paths"]["data_dir"], "eval", f"{args.task}.jsonl")
    rows = _read_jsonl(eval_path, args.limit)
    print(f"[eval] task={args.task} examples={len(rows)} base={base_id}")

    report: Dict[str, Dict] = {}

    model, tok = _load_model(base_id, None)
    preds = _generate(model, tok, rows, args.max_new_tokens)
    report["base"] = _score(args.task, rows, preds)
    print(f"[eval] base: {report['base']}")

    if args.adapter and (args.compare or True):
        # `del` alone leaves the weights resident until the GC happens to run --
        # on a 16 GB T4 that risks OOM when the second copy loads.
        import gc

        import torch
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model, tok = _load_model(base_id, args.adapter)
        preds_ft = _generate(model, tok, rows, args.max_new_tokens)
        report["finetuned"] = _score(args.task, rows, preds_ft)
        print(f"[eval] finetuned: {report['finetuned']}")

    _write_report(f"generation_{args.task}", {
        "base_id": base_id, "adapter": args.adapter, "task": args.task, **report,
    })


# --------------------------------------------------------------------------- #
# retrieval eval
# --------------------------------------------------------------------------- #
def _fragment(transliteration: str, frac: float = 0.5, min_tokens: int = 4) -> Optional[str]:
    """A contiguous middle slice of a transliteration, used as a lookup query.

    This models the real task the hybrid index serves: given a remembered
    *fragment* of a tablet, retrieve the tablet it came from — a monolingual
    (same-script) retrieval task, unlike cross-lingual English->cuneiform which
    the sentence embeddings cannot support.
    """
    toks = transliteration.split()
    if len(toks) < min_tokens + 2:
        return None
    take = max(min_tokens, int(len(toks) * frac))
    start = (len(toks) - take) // 2
    return " ".join(toks[start:start + take])


def run_retrieval(args) -> None:
    cfg = load_cfg()
    from app.tools import get_retriever  # lazy: needs a built index

    retriever = get_retriever()
    eval_path = os.path.join(cfg["paths"]["data_dir"], "eval", "translation.jsonl")
    rows = _read_jsonl(eval_path, args.limit)

    ks = [1, 5, 10, 30]
    rec = {k: [] for k in ks}
    rr = []
    skipped = 0
    for i, r in enumerate(rows):
        gold_id = r.get("uid")
        query = _fragment(r.get("input", ""))
        if not gold_id or not query:
            skipped += 1
            continue
        docs = retriever.invoke(query)
        ranked_ids = [d.metadata.get("doc_id", "") for d in docs]
        # A miss (gold not retrieved) correctly scores 0 for every k and RR.
        for k in ks:
            rec[k].append(recall_at_k(ranked_ids, gold_id, k))
        rr.append(mrr(ranked_ids, gold_id))
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(rows)}")

    report = {
        "task": "fragment->tablet retrieval",
        "n": len(rows), "scored": len(rr), "skipped_short": skipped,
        **{f"recall@{k}": round(100 * stats.mean(rec[k]), 2) if rec[k] else 0.0 for k in ks},
        "mrr": round(stats.mean(rr), 4) if rr else 0.0,
    }
    print(f"[eval] retrieval: {report}")
    _write_report("retrieval", report)


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _write_report(name: str, payload: Dict) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    lines = [f"### Evaluation: `{name}`", ""]
    for k, v in payload.items():
        if isinstance(v, dict):
            lines.append(f"**{k}**: " + ", ".join(f"{a}={b}" for a, b in v.items()))
        else:
            lines.append(f"- **{k}**: {v}")
    with open(os.path.join(RESULTS_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[eval] wrote results/{name}.json and results/{name}.md")


def main() -> None:
    ap = argparse.ArgumentParser(description="ORACC-Assist evaluation harness.")
    sub = ap.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("generation")
    g.add_argument("--task", choices=["translation", "morphology"], default="translation")
    g.add_argument("--base-id", default=None)
    g.add_argument("--adapter", default=None)
    g.add_argument("--compare", action="store_true")
    g.add_argument("--limit", type=int, default=200)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.set_defaults(func=run_generation)

    r = sub.add_parser("retrieval")
    r.add_argument("--limit", type=int, default=300)
    r.set_defaults(func=run_retrieval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
