"""
Rich VRT parser for the ORACC corpora.

This parser preserves the full ORACC token grid *and* the sentence-level gold
English translation — the annotations that make real translation / morphology
fine-tuning possible, rather than keeping only the bare surface text.

VRT token columns (tab separated, ORACC 2017-09 layout)::

    0  xlit      surface transliteration      e.g. "mi-gir"
    1  norm      normalized form              e.g. "migir"
    2  lemma     citation form                e.g. "migru"
    3  sense      gloss                        e.g. "consent"
    4  pos        part of speech               e.g. "N", "RN", "DN", "AJ"
    5  gloss      english gloss (dup of 3)
    6  pos2       part of speech (dup of 4)
    7  ref        reference url (…/Qxxxxxx.NN)
    8  lang       language code                e.g. "akk-x-stdbab", "sux"
    9  ascii_xlit ascii transliteration
    10 ascii_norm ascii normalization
    11 ascii_lem  ascii lemma
    12 pos_in_s   token index within sentence

`<text …>` tags carry `period`, `genre`, `provenance`; `<sentence …>` tags carry
`line` and a gold `translation` attribute.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, List, Optional

_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
_BROKEN = {"", "_", "x", "X"}


# --------------------------------------------------------------------------- #
# language-code mapping
# --------------------------------------------------------------------------- #
_DIALECTS = {
    "neoass": "Neo-Assyrian",
    "neobab": "Neo-Babylonian",
    "stdbab": "Standard Babylonian",
    "ltebab": "Late Babylonian",
    "oldbab": "Old Babylonian",
    "midbab": "Middle Babylonian",
    "middbab": "Middle Babylonian",
    "oldass": "Old Assyrian",
    "jerusalem": "Jerusalem",
}


def map_language(code: str) -> tuple[str, Optional[str]]:
    """Map an ORACC language code to (language, dialect)."""
    if not code:
        return ("Unknown", None)
    base = code.lower()
    if base.startswith("sux"):
        return ("Sumerian", None)
    if base.startswith("akk"):
        dialect = None
        for key, name in _DIALECTS.items():
            if key in base:
                dialect = name
                break
        return ("Akkadian", dialect)
    if base.startswith("arc"):
        return ("Aramaic", None)
    if base.startswith("qpc") or base.startswith("qcu"):
        return ("Other", None)
    return (code, None)


# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #
@dataclass
class Token:
    xlit: str
    norm: str
    lemma: str
    sense: str
    pos: str
    lang: str


@dataclass
class Sentence:
    corpus: str
    text_id: str
    url: str
    period: str
    genre: str
    provenance: str
    language: str
    dialect: Optional[str]
    line: str
    transliteration: str
    normalization: str
    translation: str
    tokens: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _clean(value: str) -> str:
    return value.strip()


def _majority_language(tokens: List[Token]) -> tuple[str, Optional[str]]:
    counts: Dict[tuple, int] = {}
    for t in tokens:
        key = map_language(t.lang)
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return ("Unknown", None)
    return max(counts.items(), key=lambda kv: kv[1])[0]


def parse_vrt(file_path: str) -> Iterator[Sentence]:
    """Stream a VRT file, yielding one :class:`Sentence` per ``<sentence>``."""
    corpus = os.path.splitext(os.path.basename(file_path))[0].replace("oracc_", "")
    text_meta: Dict[str, str] = {}
    sent_meta: Dict[str, str] = {}
    tokens: List[Token] = []

    def flush() -> Optional[Sentence]:
        if not tokens:
            return None
        xlit = " ".join(t.xlit for t in tokens if t.xlit and t.xlit != "_")
        norm = " ".join(t.norm for t in tokens if t.norm and t.norm not in _BROKEN)
        if not xlit.strip():
            return None
        language, dialect = _majority_language(tokens)
        return Sentence(
            corpus=corpus,
            text_id=text_meta.get("text_id", ""),
            url=text_meta.get("url", ""),
            period=text_meta.get("period", "") or "Unknown",
            genre=text_meta.get("genre", "") or "Unknown",
            provenance=text_meta.get("provenance", "") or "Unknown",
            language=language,
            dialect=dialect,
            line=sent_meta.get("line", ""),
            transliteration=xlit,
            normalization=norm,
            translation=_clean(sent_meta.get("translation", "")),
            tokens=[asdict(t) for t in tokens],
        )

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")

            if line.startswith("<text"):
                attrs = dict(_ATTR_RE.findall(line))
                url = attrs.get("url", "")
                text_id = url.rstrip("/").split("/")[-1] if url else ""
                text_meta = {
                    "url": url,
                    "text_id": text_id,
                    "period": attrs.get("period", ""),
                    "genre": attrs.get("genre", ""),
                    "provenance": attrs.get("provenance", ""),
                }
                continue

            if line.startswith("<sentence"):
                sent_meta = dict(_ATTR_RE.findall(line))
                tokens = []
                continue

            if line.startswith("</sentence"):
                sentence = flush()
                if sentence is not None:
                    yield sentence
                tokens = []
                continue

            if line.startswith("<") and line.endswith(">"):
                continue  # other structural tags (paragraph, /text, …)

            if "\t" not in line:
                continue

            cols = line.split("\t")
            if len(cols) < 5:
                continue

            def col(i: int) -> str:
                return cols[i].strip() if i < len(cols) else ""

            tokens.append(
                Token(
                    xlit=col(0),
                    norm=col(1),
                    lemma=col(2),
                    sense=col(3),
                    pos=col(4),
                    lang=col(8),
                )
            )


def iter_corpus(vrt_dir: str) -> Iterator[Sentence]:
    """Yield every sentence across all ``*.vrt`` files in a directory."""
    for fp in sorted(glob.glob(os.path.join(vrt_dir, "*.vrt"))):
        yield from parse_vrt(fp)
