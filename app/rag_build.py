import os
from datasets import load_from_disk
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import yaml

CFG_PATH = "./configs/app.yaml"

def load_cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_cfg()
    ds_dir = cfg["paths"]["hf_dataset_dir"]
    index_dir = cfg["paths"]["index_dir"]
    embed_model = cfg["retrieval"]["embed_model"]

    print(f"Loading HF dataset from: {ds_dir}")
    ds = load_from_disk(ds_dir)

    # Normalize to a single Dataset
    if hasattr(ds, "keys"):  # DatasetDict → concat all splits
        all_splits = []
        for k in ds.keys():
            all_splits.append(ds[k])
        from datasets import concatenate_datasets
        ds = concatenate_datasets(all_splits)

    # Build LangChain Documents from the (now unified) Dataset
    docs = []
    for i, rec in enumerate(ds):
        text = rec.get("text", "") if isinstance(rec, dict) else rec["text"]
        if not text:
            continue
        meta = {}
        for k in ("language", "period", "genre", "project", "tablet_id"):
            if k in rec and (rec.get(k) is not None if isinstance(rec, dict) else rec[k] is not None):
                meta[k] = rec.get(k) if isinstance(rec, dict) else rec[k]
        meta["doc_id"] = str(i)  # stable numeric id
        docs.append(Document(page_content=text, metadata=meta))

    print(f"Total docs: {len(docs)}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Chunks: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(model_name=embed_model)
    vs = FAISS.from_documents(chunks, embeddings)

    os.makedirs(index_dir, exist_ok=True)
    vs.save_local(index_dir)
    print(f"Index saved to {index_dir}")

if __name__ == "__main__":
    main()
