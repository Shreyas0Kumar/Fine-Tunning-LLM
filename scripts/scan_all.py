import os, re, glob, unicodedata, yaml, sys
from typing import List, Set

def norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s).lower()
                   if not unicodedata.combining(c))

def make_variants(term: str) -> List[str]:
    base = norm(term)
    outs: Set[str] = {term, base, base.replace("-", ""), base.replace(" ", "")}
    outs.add(base.replace("-", " - "))
    v = base
    for a,b in [("š","s"),("ṣ","s"),("ṭ","t"),("â","a"),("ê","e"),("î","i"),("û","u")]:
        v = v.replace(a,b)
    outs.add(v)
    # deity component swaps (useful for Sîn/Suen/Nanna searches)
    outs.update({v.replace("sîn","sin").replace("suen","sin").replace("nanna","sin")})
    return list({x for x in outs if x})

def scan_vrt(term: str, base="./oracc_files"):
    needles = [n for n in make_variants(term) if n]
    files = glob.glob(os.path.join(base, "*.vrt"))
    hit_files = []
    for fp in files:
        try:
            text = open(fp, "r", encoding="utf-8").read()
        except:
            text = open(fp, "r", encoding="latin-1").read()
        nt = norm(text)
        if any(n in nt for n in needles):
            hit_files.append(os.path.basename(fp))
    print(f"[VRT] {len(hit_files)} files contain variants of '{term}':", hit_files[:6], ("..." if len(hit_files)>6 else ""))

def scan_dataset(term: str, path="./processed_oracc"):
    try:
        from datasets import load_from_disk
    except Exception as e:
        print("[DATASET] datasets not installed?", e); return
    needles = [n for n in make_variants(term) if n]
    try:
        ds = load_from_disk(path)
    except Exception as e:
        print(f"[DATASET] cannot load at {path}: {e}"); return
    d = ds["train"] if hasattr(ds, "keys") else ds
    hits = 0
    for i, rec in enumerate(d):
        txt = (rec.get("text") or "")
        if any(n in norm(txt) for n in needles):
            hits += 1
            if hits <= 3:
                print(f"[DATASET] row {i} sample:", txt[:240].replace("\n"," "))
    print(f"[DATASET] TOTAL rows with >=1 match for '{term}':", hits)

def scan_index(term: str, cfg_path="./configs/app.yaml"):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
    except Exception as e:
        print("[INDEX] langchain_huggingface / faiss missing?", e); return
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    index_dir = cfg["paths"]["index_dir"]
    embed_model = cfg["retrieval"]["embed_model"]
    vs = FAISS.load_local(index_dir, HuggingFaceEmbeddings(model_name=embed_model),
                          allow_dangerous_deserialization=True)
    docs = list(getattr(vs.docstore, "_dict", {}).values())
    needles = [n for n in make_variants(term) if n]
    hits = []
    for d in docs:
        txt = d.page_content or ""
        cnt = sum(norm(txt).count(n) for n in needles)
        if cnt > 0:
            hits.append((cnt, d))
    hits.sort(key=lambda x: x[0], reverse=True)
    print(f"[INDEX] docs with >=1 match: {len(hits)}")
    for i, (cnt, d) in enumerate(hits[:3], 1):
        meta = d.metadata or {}
        doc_id = meta.get("doc_id", f"doc#{i}")
        print(f"[INDEX] {doc_id} ({meta.get('period','—')}/{meta.get('genre','—')}) — matches: {cnt}")
        print(">", (d.page_content or "").replace("\n"," ")[:240])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/scan_all.py \"Hammurapi\"")
        sys.exit(1)
    term = sys.argv[1]
    print("Searching for:", term)
    scan_vrt(term)
    scan_dataset(term)
    scan_index(term)
