# BM25 + Ensemble
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.tools import tool

from . import vectorstore as vstore
from .chains import format_docs, get_morph_chain, get_summary_chain, get_translate_chain

load_cfg = vstore.load_cfg

# BM25 works on an in-memory doc list; cache it so we build it once per process.
_BM25_DOCS = None


def _bm25_docs(cfg):
    global _BM25_DOCS
    if _BM25_DOCS is None:
        _BM25_DOCS = vstore.load_corpus_documents(cfg)
    return _BM25_DOCS


def get_retriever(filters: dict | None = None):
    """Backend-aware hybrid retriever.

    * No filters -> hybrid ensemble (dense + BM25), weights from config.
    * With filters -> dense-only using the vector DB's native payload filter
      (Qdrant) or metadata filter (FAISS); keeps filtering correct and fast.
    * Qdrant unreachable -> transparent fallback to the local FAISS index.
    """
    cfg = load_cfg()
    backend = cfg["retrieval"].get("backend", "faiss")
    top_k = cfg["retrieval"]["top_k"]
    faiss_w = cfg["retrieval"].get("faiss_weight", 0.35)
    bm25_w = cfg["retrieval"].get("bm25_weight", 0.65)

    try:
        vs = vstore.load_vectorstore(cfg, backend)
    except Exception as e:
        if backend == "qdrant":
            print(f"[tools] Qdrant unavailable ({e}); falling back to FAISS.")
            backend = "faiss"
            vs = vstore.load_vectorstore(cfg, "faiss")
        else:
            raise

    dense = vstore.dense_retriever(vs, cfg, top_k, filters, backend)
    if filters:
        return dense  # native DB filtering; hybrid not meaningful under a hard filter

    try:
        bm25 = BM25Retriever.from_documents(_bm25_docs(cfg))
        bm25.k = top_k
    except Exception:
        return dense

    return EnsembleRetriever(retrievers=[dense, bm25], weights=[faiss_w, bm25_w])

# Tools below can stay unchanged; they call get_retriever() lazily.
retriever = None
def _ensure_retriever():
    global retriever
    if retriever is None:
        retriever = get_retriever()

@tool("translate_text", return_direct=False)
def translate_text(text: str) -> str:
    """Translate Akkadian/Sumerian transliteration to English using retrieved context."""
    _ensure_retriever()
    docs = retriever.invoke(text)
    ctx = format_docs(docs)
    return get_translate_chain().invoke({"context": ctx, "input": text})


@tool("morph_tag", return_direct=False)
def morph_tag(text: str) -> str:
    """Morphologically tag a transliteration in TSV format (LEMMA|POS|FEATS per token)."""
    return get_morph_chain().invoke({"input": text})


@tool("catalog_search", return_direct=False)
def catalog_search(query: str) -> str:
    """Search the ORACC catalog for tablets matching the given query."""
    _ensure_retriever()
    docs = retriever.invoke(query)
    ctx = format_docs(docs)
    return get_summary_chain().invoke({"context": ctx, "input": query})


TOOLS = [translate_text, morph_tag, catalog_search]
