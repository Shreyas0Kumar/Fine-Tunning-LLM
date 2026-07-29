"""
Vector-store abstraction: one API over a local FAISS index or a Qdrant service.

``backend: faiss`` keeps the zero-infra local-file path (default). ``backend:
qdrant`` targets a Qdrant vector service, which adds persistence and — the real
win — **payload filtering**, so catalog search can be scoped to a period, genre
or language natively in the database instead of post-filtering in Python.

The rest of the app never imports FAISS or Qdrant directly; it calls
``build_index`` / ``load_vectorstore`` / ``dense_retriever`` here.
"""
from __future__ import annotations

import json
import os
from typing import Iterator, Optional

import yaml
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

CFG_PATH = "./configs/app.yaml"

META_KEYS = ("language", "dialect", "period", "genre", "corpus", "url",
             "text_id", "translation")


def load_cfg() -> dict:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_embeddings(cfg: dict) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=cfg["retrieval"]["embed_model"])


# --------------------------------------------------------------------------- #
# documents from the rich corpus (shared by index build and BM25)
# --------------------------------------------------------------------------- #
def iter_corpus_records(path: str, limit: Optional[int] = None) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            yield json.loads(line)


def load_corpus_documents(cfg: dict, limit: Optional[int] = None) -> list[Document]:
    corpus_path = cfg["paths"]["corpus_jsonl"]
    docs = []
    for i, rec in enumerate(iter_corpus_records(corpus_path, limit)):
        text = rec.get("transliteration", "")
        if not text:
            continue
        meta = {k: rec.get(k) for k in META_KEYS if rec.get(k)}
        meta["doc_id"] = rec.get("uid") or f"{rec.get('corpus', 'x')}:{i}"
        docs.append(Document(page_content=text, metadata=meta))
    return docs


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build_index(docs: list[Document], cfg: dict, backend: Optional[str] = None) -> str:
    backend = backend or cfg["retrieval"].get("backend", "faiss")
    embeddings = get_embeddings(cfg)

    if backend == "qdrant":
        from langchain_qdrant import QdrantVectorStore
        qc = cfg["qdrant"]
        QdrantVectorStore.from_documents(
            docs,
            embedding=embeddings,
            url=qc["url"],
            collection_name=qc["collection"],
            prefer_grpc=qc.get("prefer_grpc", False),
            force_recreate=True,
        )
        return f"qdrant://{qc['url']}/{qc['collection']}"

    # default: FAISS
    from langchain_community.vectorstores import FAISS
    index_dir = cfg["paths"]["index_dir"]
    vs = FAISS.from_documents(docs, embeddings)
    os.makedirs(index_dir, exist_ok=True)
    vs.save_local(index_dir)
    return index_dir


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_vectorstore(cfg: dict, backend: Optional[str] = None):
    backend = backend or cfg["retrieval"].get("backend", "faiss")
    embeddings = get_embeddings(cfg)

    if backend == "qdrant":
        from langchain_qdrant import QdrantVectorStore
        qc = cfg["qdrant"]
        return QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            url=qc["url"],
            collection_name=qc["collection"],
            prefer_grpc=qc.get("prefer_grpc", False),
        )

    from langchain_community.vectorstores import FAISS
    return FAISS.load_local(
        cfg["paths"]["index_dir"], embeddings, allow_dangerous_deserialization=True
    )


# --------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------- #
def _to_backend_filter(backend: str, filters: dict):
    """Translate a plain {key: value} dict into a backend-native filter."""
    if not filters:
        return None
    if backend == "qdrant":
        from qdrant_client import models
        return models.Filter(must=[
            models.FieldCondition(key=f"metadata.{k}",
                                  match=models.MatchValue(value=v))
            for k, v in filters.items()
        ])
    return filters  # FAISS accepts a metadata-equality dict directly


def dense_retriever(vs, cfg: dict, top_k: int, filters: Optional[dict] = None,
                    backend: Optional[str] = None):
    backend = backend or cfg["retrieval"].get("backend", "faiss")
    search_kwargs = {"k": top_k}
    bf = _to_backend_filter(backend, filters or {})
    if bf is not None:
        search_kwargs["filter"] = bf
    return vs.as_retriever(search_kwargs=search_kwargs)
