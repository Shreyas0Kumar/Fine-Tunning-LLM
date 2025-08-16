import yaml
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool

# BM25 + Ensemble
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

from .chains import translate_chain, morph_chain, summary_chain, format_docs

CFG_PATH = "./configs/app.yaml"

def load_cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_retriever():
    cfg = load_cfg()
    index_dir = cfg["paths"]["index_dir"]
    embed_model = cfg["retrieval"]["embed_model"]
    top_k = cfg["retrieval"]["top_k"]

    embeddings = HuggingFaceEmbeddings(model_name=embed_model)
    vs = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

    # Semantic retriever
    faiss_ret = vs.as_retriever(search_kwargs={"k": top_k})

    # Keyword retriever (BM25) built from the same stored docs
    all_docs = list(getattr(vs.docstore, "_dict", {}).values())
    if not all_docs:
        return faiss_ret

    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = top_k

    # Combine (weights can be tuned; names get a bump from BM25)
    return EnsembleRetriever(retrievers=[faiss_ret, bm25], weights=[0.35, 0.65])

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
    return translate_chain.invoke({"context": ctx, "input": text})


@tool("morph_tag", return_direct=False)
def morph_tag(text: str) -> str:
    """Morphologically tag a transliteration in TSV format (LEMMA|POS|FEATS per token)."""
    return morph_chain.invoke({"input": text})


@tool("catalog_search", return_direct=False)
def catalog_search(query: str) -> str:
    """Search the ORACC catalog for tablets matching the given query."""
    _ensure_retriever()
    docs = retriever.invoke(query)
    ctx = format_docs(docs)
    return summary_chain.invoke({"context": ctx, "input": query})


TOOLS = [translate_text, morph_tag, catalog_search]
