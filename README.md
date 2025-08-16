# ORACC-Assist: RAG + Fine-Tuning for Ancient Cuneiform

This project builds a **Retrieval-Augmented Generation (RAG) assistant** and fine-tuning pipeline for Akkadian and Sumerian texts, using the **Open Richly Annotated Cuneiform Corpus (ORACC)**.  

It enables:
- 📜 **Translation** of Akkadian / Sumerian passages  
- 🏷 **Morphological tagging** (lemma, POS, features)  
- 🔍 **Catalog search** of tablets mentioning rulers, gods, or names (e.g. *Sîn-iddinam*, *Hammurapi*)  

The system combines **LangChain + Hugging Face embeddings** for retrieval, **BM25** keyword search, and supports **LoRA (Low-Rank Adaptation)** fine-tuning for LLaMA-style models.\

![Dashboard Screenshot](assets/dashboard.png)
*Figure: Chatbot UI.*

---

## 🌍 Data Source

I use the **ORACC VRT corpora**, which is available here : [DATA](https://clarino.uib.no/comedi/editor/lb-2018071121):
- `oracc_cams.vrt`
- `oracc_dcclt.vrt`
- `oracc_other.vrt`
- `oracc_ribo.vrt`
- `oracc_rinap.vrt`
- `oracc_saao.vrt`

Each file is tokenized and annotated (lemma, POS, metadata).  
Our scripts parse these VRTs into Hugging Face datasets and build an index for retrieval.

---

## 📂 Project Structure

```text
FINE-TUNNING-LLM/
├── app/
│   ├── agent.py              # Main router (translation, morph, catalog)
│   ├── chains.py             # Chains for translation/morph tagging
│   ├── demo.py               # Gradio UI (ChatGPT-like chatbot)
│   ├── rag_build.py          # Builds FAISS + BM25 index from HF dataset
│   ├── tools.py              # Retriever utilities
│
├── configs/
│   └── app.yaml              # Config for dataset/index paths & models
│
├── data_prep/
│   └── vrt_to_docs.py        # Legacy utilities for parsing VRT files
│
├── eda/
│   └── oracc_eda.py          # Exploratory analysis of VRT data
│
├── oracc_files/              # Raw VRT corpora (ignored in git, available on [https://clarino.uib.no/comedi/editor/lb-2018071121])
│   ├── oracc_cams.vrt
│   ├── oracc_dcclt.vrt
│   ├── oracc_other.vrt
│   ├── oracc_ribo.vrt
│   ├── oracc_rinap.vrt
│   └── oracc_saao.vrt
│
├── scripts/
│   └── scan_all.py           # Sanity checker: scans VRT/dataset/index for terms
│
├── oracc-dataset-prep.py     # Streaming parser: VRT → JSONL → HF dataset
├── requirements.txt          # Dependencies (frozen via pip freeze)
└── README.md                 # This file
````

---

## ⚡ Features

* ✅ **Streaming VRT parser** (handles `{d}…`, subscripts, hyphens correctly)
* ✅ **LangChain retriever** with BM25 + dense embeddings
* ✅ **Chatbot UI** built with Gradio, styled like ChatGPT
* ✅ **Search validation** with `scan_all.py` (VRT vs dataset vs index)
* 🛠 **Planned**: LoRA adapter training for efficient fine-tuning

---

## 🚀 Installation

1. Clone this repo:

   ```bash
   git clone https://github.com/Shreyas0Kumar/FINE-TUNNING-LLM.git
   cd FINE-TUNNING-LLM
   ```

2. Create a virtual environment:

   ```bash
   python -m venv oracc-env
   source oracc-env/bin/activate  # Windows: oracc-env\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
---
## ⚙️ Configuration
Paths and models are set in `configs/app.yaml`. Example:
```yaml
paths:
  hf_dataset_dir: ./processed_oracc
  index_dir: ./oracc_index
retrieval:
  embed_model: sentence-transformers/all-MiniLM-L6-v2
```
---

## 📊 Usage

### Dataset Prep

Parse VRT files into Hugging Face dataset:

```bash
python oracc-dataset-prep.py
```

### Build Index

```bash
python app/rag_build.py
```

### Sanity Check

```bash
python scripts/scan_all.py "Hammurapi"
python scripts/scan_all.py "Sîn-iddinam"
```

### Run Chatbot

```bash
python -m app.demo
```

---

## 💡 Examples

* `Translate: 1. a-na bē-lī-ia qibīma …`
* `Morph tag: 1. lú-sipa …`
* `Which tablets mention Sîn-iddinam?`

---
## 🗺️ Roadmap
- LoRA adapter training + export
- Better morphological formatting (code fences / tables)
- Tablet filters (period, genre) in the UI
- Dockerfile + Compose for one-command startup
- Evaluation harness (precision/recall on name queries)
- Optional regex/fuzzy search toggle

---

## 🤝 Collaboration & Improvements

Contributions from Assyriologists, NLP researchers, and developers are highly encouraged — even small fixes (typos, docs) are welcome!

We welcome contributions! Potential areas:

* ⚡ Implement LoRA fine-tuning for LLaMA (faster, GPU-efficient)
* 🧹 Improve morphological tagging outputs (better formatting)
* 🎨 Enhance chatbot UI (filters, export results, multi-pane view)
* 🔍 Expand catalog search (regex, fuzzy matching, semantic search)
* 📦 Containerize with Docker for reproducibility

Please open issues or PRs with ideas.

---
## 🛠️ Troubleshooting
- **“Directory ./processed_oracc is neither a Dataset nor DatasetDict”**  
  You saved to a subfolder. Re-run prep or point `hf_dataset_dir` to the exact folder you saved with `save_to_disk(...)`.

- **`UnboundLocalError: docs` in `rag_build.py`**  
  Use the unified Dataset branch (concat splits) before building `docs`.

- **Deprecated `HuggingFaceEmbeddings` warning**  
  `pip install -U langchain-huggingface` and import with  
  `from langchain_huggingface import HuggingFaceEmbeddings`.

- **Gradio output shape error (`didn't return enough output values`)**  
  Ensure every `yield` from `chat_step` returns exactly 4 outputs: `[thinking, inp, inp, chat]`.
---

## 🙏 Acknowledgements

* [ORACC](http://oracc.museum.upenn.edu/) – Open Richly Annotated Cuneiform Corpus
* [Meta LLaMA](https://ai.meta.com/llama/) – base model
* [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
* [LangChain](https://www.langchain.com/)
* [PEFT](https://github.com/huggingface/peft)
