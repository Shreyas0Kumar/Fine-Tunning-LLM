import html
import re
import unicodedata
from typing import Iterable, List, Tuple

from . import telemetry
from .chains import format_docs, get_morph_chain, get_translate_chain
from .tools import get_retriever

# Lazily initialised on first query so importing the router stays cheap.
_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = get_retriever()
    return _retriever

# ---------------- routing heuristics ----------------
def _looks_like_morph(text: str) -> bool:
    t = text.lower().strip()
    return t.startswith("morph") or t.startswith("tag ") or "morph" in t or "lemma" in t or "pos" in t

def _looks_like_catalog(text: str) -> bool:
    t = text.lower()
    q_words = ["which", "what", "who", "where", "mention", "tablets", "catalog", "find", "list"]
    return any(w in t for w in q_words)

# ---------------- normalization helpers ----------------
def _strip_diacritics(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def _norm(s: str) -> str:
    return _strip_diacritics(s).lower()

# map common transliteration variants (expand cautiously)
_REPLACEMENTS = [
    # Akkadian letters with diacritics → plain
    (r"š", "s"), (r"ṣ", "s"), (r"ṭ", "t"),
    (r"â", "a"), (r"ê", "e"), (r"î", "i"), (r"û", "u"),
    # deities / name components: Sîn ~ Suen ~ Nanna
    (r"\bsîn\b", "sin"), (r"\bsuen\b", "sin"), (r"\bnanna\b", "sin"),
    # hyphen/spaces variants
    (r"[\-\u2010\u2011\u2012\u2013\u2014]", ""),  # remove hyphens/dashes
    (r"\s+", ""),  # remove spaces
]

def _variants_one(term: str) -> List[str]:
    """Return a set of normalized variants for a single focus term."""
    raw = term.strip()
    out = {raw}
    # basic lowercase/diacritics-off
    out.add(_norm(raw))
    # hyphenless and spaceless
    out.add(_norm(raw).replace("-", "").replace(" ", ""))
    # deity/name replacements (apply sequentially to get aggressive variants)
    v = _norm(raw)
    for patt, repl in _REPLACEMENTS:
        v = re.sub(patt, repl, v)
    out.add(v)
    return [x for x in out if x]

def _expand_variants(terms: Iterable[str]) -> List[str]:
    seen = set()
    for t in terms:
        for v in _variants_one(t):
            if v:
                seen.add(v)
    return list(seen)

def _any_count(hay: str, needles: Iterable[str]) -> int:
    nh = _norm(hay)
    total = 0
    for n in set(needles):
        if not n: 
            continue
        # count both the exact normalized and the aggressive hyphen/space-less
        total += nh.count(n)
    return total

def _highlight_once(snippet: str, needles: Iterable[str]) -> str:
    out = snippet.replace("\n", " ")
    # try to bold the first visible surface form (case-insensitive) for any needle
    for n in sorted(set(needles), key=len, reverse=True):
        if not n.strip():
            continue
        pat = re.compile(re.escape(n), flags=re.IGNORECASE)
        m = pat.search(_norm(out))
        if m:
            # we don't have exact char offsets in the original, so best-effort: replace the first plain occurrence
            plain_pat = re.compile(re.escape(n), flags=re.IGNORECASE)
            return plain_pat.sub(lambda m: f"**{m.group(0)}**", out, count=1)
    return out

def _snippet(text: str, needles: Iterable[str], width: int = 160) -> str:
    t = _norm(text)
    hits = []
    for n in set(needles):
        if not n:
            continue
        for m in re.finditer(re.escape(n), t):
            hits.append(m.start())
    if not hits:
        s = text[: width * 2]
        return (s + ("…" if len(text) > len(s) else "")).replace("\n", " ")
    i = min(hits)
    left = max(0, i - width)
    right = min(len(text), i + width)
    raw = text[left:right]
    return ("…" if left > 0 else "") + _highlight_once(raw, needles) + ("…" if right < len(text) else "")

# ---------------- focus term extraction ----------------
_STOP = set("""
which what who where when do does did is are was were mention mentions mentioning tablet tablets the a an of to in for on name ruler king god month year title list find catalog about
""".split())

_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”|\'([^\']+)\'|‘([^’]+)’')

def _extract_focus_terms(q: str) -> List[str]:
    q = q.strip()
    if not q:
        return []
    # quoted phrases win
    quotes = []
    for g in _QUOTED.findall(q):
        s = next((x for x in g if x), "")
        if s.strip():
            quotes.append(s.strip())
    if quotes:
        return quotes
    # else: last 1–3 non-stopword tokens
    cleaned = re.sub(r"[^\w\-\s\u00C0-\u024F\u1E00-\u1EFF]", " ", q)
    toks = [t for t in cleaned.split() if t.lower() not in _STOP]
    if not toks:
        return []
    focus = toks[-3:]
    return [" ".join(focus).strip()] if len(focus) > 1 else [focus[-1]]

# ---------------- ranking & formatting ----------------
def _rank_hits(docs, needles: Iterable[str]):
    ranked = []
    for d in docs:
        content = d.page_content or ""
        count = _any_count(content, needles)
        score = count if count > 0 else 0.25
        ranked.append((score, count, d))
    ranked.sort(key=lambda x: (x[0], x[1], len(x[2].page_content or "")), reverse=True)
    return ranked

def _tidy(s: str) -> str:
    # 1) HTML entities & double-escaped ampersands
    t = html.unescape(s).replace("&&", "&")

    # 1b) Remove stray ampersands that are not valid HTML entities (e.g., "ša&qāt" → "šaqāt")
    t = re.sub(r"&(?!#\d+;|#x[0-9a-fA-F]+;|[a-zA-Z]+;)", "", t)

    # 2) Collapse sequences of underscores (or similar) to a neat ellipsis
    t = re.sub(r"(?:\s*[_﹎⎽]+\s*){1,}", " … ", t)

    # 3) Normalize whitespace
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()

def _format_catalog_results(query: str, ranked, max_items=10) -> str:
    if not ranked:
        return f"No tablets found for **{query}**. Try alternate spellings (Sin‑iddinam / Suen‑iddinam / Nanna‑iddinam) or remove diacritics."
    header = (
        f"### 📜 Top matches for: **{query}**\n\n"
        "> **How to read this output:**\n"
        "> • **ID**: internal tablet/document number\n"
        "> • **Period / Genre**: context of the tablet\n"
        "> • **matches: N**: times your term appears\n"
        "> • **Snippet**: words around your query term\n"
        "\n"
    )
    lines = [header]

    added = 0
    for i, (score, count, d) in enumerate(ranked, 1):
        meta = d.metadata or {}
        period = meta.get("period") or "—"
        genre  = meta.get("genre")  or "—"
        snippet = _tidy(_snippet(d.page_content or "", _expand_variants(_extract_focus_terms(query))))
        doc_id = (d.metadata or {}).get("doc_id") or f"doc#{i}"
        lines.append(f"- **{doc_id}** ({period} / {genre}) — matches: {count}\n  > {snippet}")
        added += 1
        if added >= max_items:
            break
    return "\n".join(lines)

def _format_translation_result(query: str, text: str) -> str:
    header = (
        f"### 🌐 Translation result for: **{query}**\n\n"
        "> **How to read this:** The lines below are the assistant’s translated/normalized rendering.\n"
        "> If multiple lines are shown, they reflect sentence or clause boundaries the model inferred.\n\n"
    )
    return header + _tidy(text)

def _format_morph_result(query: str, text: str) -> str:
    header = (
        f"### 🏷 Morphological tagging for: **{query}**\n\n"
        "> **How to read this:** Each token is analyzed with lemma/POS (and features when available).\n"
        "> Use short inputs for best accuracy; you can paste multiple lines as well.\n\n"
    )
    # If your morph chain returns plain text, keep it; if it returns TSV-like, you could wrap in code fences:
    # return header + "```\n" + _tidy(text) + "\n```"
    return header + _tidy(text)

# ---------------- main router ----------------
def _classify(text: str) -> str:
    if _looks_like_morph(text):
        return "morphology"
    if _looks_like_catalog(text):
        return "catalog"
    return "translation"


def oracc_assist(user_input: str, chat_history: List[Tuple[str, str]] | None = None) -> str:
    task = _classify(user_input)
    with telemetry.track(task) as rec:
        if task == "morphology":
            out = get_morph_chain().invoke({"input": user_input})
            return _format_morph_result(user_input, out)

        if task == "catalog":
            focus = _extract_focus_terms(user_input)
            expanded = _expand_variants(focus)
            query_for_ret = " ".join(expanded) if expanded else user_input
            docs = _get_retriever().invoke(query_for_ret)
            rec.docs = len(docs)
            ranked = _rank_hits(docs, expanded if expanded else [query_for_ret])
            return _format_catalog_results(user_input, ranked)

        # default → Translation with retrieved context
        docs = _get_retriever().invoke(user_input)
        rec.docs = len(docs)
        context = format_docs(docs)
        out = get_translate_chain().invoke({"context": context, "input": user_input})
        return _format_translation_result(user_input, out)

