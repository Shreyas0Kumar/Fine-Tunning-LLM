"""
Build the ORACC-Assist datasets from raw VRT files.

Produces three things under ``data/``:

1. ``corpus.jsonl``            — full rich sentence records (used to build the RAG index)
2. ``instructions/``          — HF ``DatasetDict`` (train/validation/test) of instruction
                                examples with **real** gold outputs (translation + morphology)
3. ``eval/``                  — held-out evaluation slices for the metrics harness

Splitting is done by ``text_id`` (tablet), so no tablet appears in more than one
split — this prevents train/test leakage, which naive sentence-level splitting
would cause because sentences from the same tablet are highly similar.

Usage::

    python -m data_prep.build_dataset --vrt-dir oracc_files --out-dir data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from typing import Dict, Iterator, List

from data_prep.vrt_parser import Sentence, iter_corpus

_BROKEN = {"", "_", "x", "X", "-"}
_DOTS_ONLY = re.compile(r"^[\s.·…]*$")

SYSTEM_PROMPT = (
    "You are ORACC-Assist, an expert Assyriologist AI specialised in Akkadian and "
    "Sumerian cuneiform. Follow the instruction exactly and answer concisely."
)


# --------------------------------------------------------------------------- #
# quality filters
# --------------------------------------------------------------------------- #
def _usable_translation(text: str) -> bool:
    if not text or _DOTS_ONLY.match(text):
        return False
    # require at least a few alphabetic characters of real content
    letters = sum(c.isalpha() for c in text)
    return letters >= 4


def _morph_rows(sent: Sentence) -> List[str]:
    rows = []
    for t in sent.tokens:
        lemma = t["lemma"]
        pos = t["pos"]
        if lemma in _BROKEN or pos in _BROKEN or pos == "u":
            continue
        rows.append(f"{t['xlit']}\t{lemma}\t{pos}")
    return rows


# --------------------------------------------------------------------------- #
# instruction example construction
# --------------------------------------------------------------------------- #
def _lang_phrase(sent: Sentence) -> str:
    if sent.dialect:
        return f"{sent.language} ({sent.dialect})"
    return sent.language


def _make_examples(sent: Sentence, uid: str) -> Iterator[Dict]:
    lang = _lang_phrase(sent)
    common = {
        "uid": uid,
        "language": sent.language,
        "period": sent.period,
        "genre": sent.genre,
        "text_id": sent.text_id,
    }

    # 1) Translation --------------------------------------------------------
    if _usable_translation(sent.translation):
        instruction = f"Translate the following {lang} cuneiform transliteration into English."
        yield {
            "task": "translation",
            "instruction": instruction,
            "input": sent.transliteration,
            "output": sent.translation,
            **common,
        }

    # 2) Morphological analysis --------------------------------------------
    rows = _morph_rows(sent)
    if len(rows) >= 2:
        instruction = (
            "Provide a morphological analysis of the following "
            f"{lang} transliteration. Output one token per line as "
            "`FORM<TAB>LEMMA<TAB>POS`, and nothing else."
        )
        yield {
            "task": "morphology",
            "instruction": instruction,
            "input": sent.transliteration,
            "output": "\n".join(rows),
            **common,
        }


def _to_chat(example: Dict) -> Dict:
    user = example["instruction"]
    if example["input"]:
        user += f"\n\n{example['input']}"
    example["messages"] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": example["output"]},
    ]
    return example


# --------------------------------------------------------------------------- #
# deterministic split by tablet id
# --------------------------------------------------------------------------- #
def _split_for(text_id: str, val_frac: float, test_frac: float) -> str:
    """Hash the tablet id to a stable [0,1) bucket -> split."""
    h = hashlib.md5(text_id.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    if bucket < test_frac:
        return "test"
    if bucket < test_frac + val_frac:
        return "validation"
    return "train"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build(vrt_dir: str, out_dir: str, seed: int = 42,
          val_frac: float = 0.05, test_frac: float = 0.05,
          max_per_task: int | None = None) -> Dict[str, int]:
    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    instr_dir = os.path.join(out_dir, "instructions")
    eval_dir = os.path.join(out_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    corpus_path = os.path.join(out_dir, "corpus.jsonl")
    splits: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    task_counts: Dict[str, int] = {}
    n_sent = 0

    with open(corpus_path, "w", encoding="utf-8") as corpus_f:
        for sent in iter_corpus(vrt_dir):
            n_sent += 1
            uid = f"{sent.corpus}:{n_sent}"
            rec = sent.to_dict()
            rec["uid"] = uid
            corpus_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            split = _split_for(sent.text_id or str(n_sent), val_frac, test_frac)
            for ex in _make_examples(sent, uid):
                task_counts[ex["task"]] = task_counts.get(ex["task"], 0) + 1
                splits[split].append(_to_chat(ex))

    # optional balancing / capping of the training split
    if max_per_task:
        by_task: Dict[str, List[Dict]] = {}
        for ex in splits["train"]:
            by_task.setdefault(ex["task"], []).append(ex)
        capped = []
        for task, items in by_task.items():
            random.shuffle(items)
            capped.extend(items[:max_per_task])
        random.shuffle(capped)
        splits["train"] = capped

    for name in splits:
        random.shuffle(splits[name])

    # write jsonl per split
    os.makedirs(instr_dir, exist_ok=True)
    for name, rows in splits.items():
        with open(os.path.join(instr_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # save an HF DatasetDict too (best-effort; skipped if datasets missing)
    try:
        from datasets import Dataset, DatasetDict

        dd = DatasetDict(
            {name: Dataset.from_list(rows) for name, rows in splits.items() if rows}
        )
        dd.save_to_disk(os.path.join(instr_dir, "hf"))
    except Exception as e:  # pragma: no cover
        print(f"[build] skipped HF DatasetDict save: {e}")

    # dedicated eval slices from the held-out test split
    test_translation = [r for r in splits["test"] if r["task"] == "translation"]
    test_morph = [r for r in splits["test"] if r["task"] == "morphology"]
    _dump(os.path.join(eval_dir, "translation.jsonl"), test_translation[:500])
    _dump(os.path.join(eval_dir, "morphology.jsonl"), test_morph[:500])

    stats = {
        "sentences": n_sent,
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "test": len(splits["test"]),
        **{f"task_{k}": v for k, v in task_counts.items()},
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def _dump(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ORACC-Assist datasets from VRT.")
    ap.add_argument("--vrt-dir", default="oracc_files")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.05)
    ap.add_argument("--max-per-task", type=int, default=None,
                    help="Cap training examples per task for balance/speed.")
    args = ap.parse_args()

    stats = build(
        args.vrt_dir, args.out_dir, args.seed,
        args.val_frac, args.test_frac, args.max_per_task,
    )
    print("[build] done:")
    for k, v in stats.items():
        print(f"  {k:>18}: {v:,}")


if __name__ == "__main__":
    main()
