"""
Self-contained evaluation metrics (no external metric libraries required).

* ``chrf``            — character n-gram F-score (the standard MT metric for
                        morphologically rich / low-resource languages; more
                        reliable than BLEU on short cuneiform translations).
* ``corpus_chrf``     — mean chrF over a list of (hypothesis, reference) pairs.
* ``morphology_score``— per-token LEMMA and POS accuracy from TSV predictions.
* Retrieval helpers   — ``recall_at_k`` and ``mrr`` over ranked id lists.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence


# --------------------------------------------------------------------------- #
# chrF (Popović, 2015)
# --------------------------------------------------------------------------- #
def _char_ngrams(text: str, n: int) -> Counter:
    text = "".join(text.split())  # ignore whitespace, as in standard chrF
    if len(text) < n:
        return Counter()
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def chrf(hypothesis: str, reference: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-beta score in [0, 100]."""
    if not hypothesis and not reference:
        return 100.0
    if not hypothesis or not reference:
        return 0.0

    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        h = _char_ngrams(hypothesis, n)
        r = _char_ngrams(reference, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precisions.append(overlap / max(sum(h.values()), 1))
        recalls.append(overlap / max(sum(r.values()), 1))

    if not precisions:
        return 0.0
    p = sum(precisions) / len(precisions)
    r = sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    beta2 = beta * beta
    f = (1 + beta2) * p * r / (beta2 * p + r)
    return 100.0 * f


def corpus_chrf(pairs: Sequence[tuple]) -> float:
    if not pairs:
        return 0.0
    return sum(chrf(h, r) for h, r in pairs) / len(pairs)


# --------------------------------------------------------------------------- #
# morphology
# --------------------------------------------------------------------------- #
def _parse_tsv(text: str) -> List[tuple]:
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) >= 3:
            rows.append((parts[0], parts[1], parts[2]))  # form, lemma, pos
    return rows


def morphology_score(prediction: str, reference: str) -> Dict[str, float]:
    """
    Align predicted and gold TSV rows by surface FORM and score LEMMA / POS.

    Returns fractions in [0, 1] plus alignment coverage.
    """
    pred = _parse_tsv(prediction)
    gold = _parse_tsv(reference)
    if not gold:
        return {"lemma_acc": 0.0, "pos_acc": 0.0, "coverage": 0.0, "n": 0}

    pred_by_form: Dict[str, list] = {}
    for form, lemma, pos in pred:
        pred_by_form.setdefault(form, []).append((lemma, pos))

    lemma_hits = pos_hits = aligned = 0
    for form, glemma, gpos in gold:
        cand = pred_by_form.get(form)
        if not cand:
            continue
        aligned += 1
        plemma, ppos = cand.pop(0)
        lemma_hits += int(plemma == glemma)
        pos_hits += int(ppos == gpos)

    n = len(gold)
    return {
        "lemma_acc": lemma_hits / n,
        "pos_acc": pos_hits / n,
        "coverage": aligned / n,
        "n": n,
    }


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #
def recall_at_k(ranked_ids: Sequence[str], gold_id: str, k: int) -> float:
    return 1.0 if gold_id in list(ranked_ids)[:k] else 0.0


def mrr(ranked_ids: Sequence[str], gold_id: str) -> float:
    for i, rid in enumerate(ranked_ids, 1):
        if rid == gold_id:
            return 1.0 / i
    return 0.0
