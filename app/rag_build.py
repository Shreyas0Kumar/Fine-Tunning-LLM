"""
Build the retrieval index for ORACC-Assist from the rich sentence corpus.

Reads ``data/corpus.jsonl`` (from ``data_prep.build_dataset``) whose records carry
period / genre / language / dialect / URL / gold-translation metadata, and indexes
them into the configured backend.

Usage::

    python -m app.rag_build                      # backend from configs/app.yaml
    python -m app.rag_build --backend qdrant     # ingest into a Qdrant service
    python -m app.rag_build --limit 5000         # quick subset for testing
"""
from __future__ import annotations

import argparse

from app import vectorstore as vstore


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the retrieval index from corpus.jsonl.")
    ap.add_argument("--backend", choices=["faiss", "qdrant"], default=None,
                    help="Override retrieval.backend from the config.")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = vstore.load_cfg()
    backend = args.backend or cfg["retrieval"].get("backend", "faiss")

    print(f"Loading corpus from: {cfg['paths']['corpus_jsonl']}")
    docs = vstore.load_corpus_documents(cfg, args.limit)
    print(f"Documents: {len(docs):,}  ->  backend={backend}")

    location = vstore.build_index(docs, cfg, backend)
    print(f"Index built at: {location}")


if __name__ == "__main__":
    main()
