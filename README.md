# ORACC-Assist — RAG + LoRA Fine-Tuning for Ancient Cuneiform

[![CI](https://github.com/Shreyas0Kumar/FINE-TUNNING-LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreyas0Kumar/FINE-TUNNING-LLM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Data](https://img.shields.io/badge/data-CC--BY--SA--3.0-lightgrey)

An end-to-end NLP system for **Akkadian and Sumerian cuneiform**, built on the
[Open Richly Annotated Cuneiform Corpus (ORACC)](http://oracc.museum.upenn.edu/).
It pairs a **hybrid RAG retriever** with a **(Q)LoRA-fine-tuned** instruction model
and a reproducible **evaluation harness**, wrapped in a Gradio chatbot.

Three capabilities:

- 🌐 **Translation** — Akkadian / Sumerian transliteration → English
- 🏷 **Morphological analysis** — per-token `FORM · LEMMA · POS`
- 🔍 **Catalog search (RAG)** — find tablets mentioning rulers, gods, and names, with
  diacritic-insensitive and name-variant matching (*Sîn ≈ Suen ≈ Nanna*)

![Dashboard Screenshot](assets/dashboard.png)

---

## Why this project is non-trivial

Cuneiform is an extremely **low-resource, morphologically rich** setting: no
off-the-shelf tokenizer, heavy diacritics, broken signs, and many dialects. The
interesting engineering is turning a raw linguistic corpus into real supervision
and measuring whether fine-tuning actually helps.

The data pipeline mines the **gold sentence-level English translations** and the
full **lemma/POS token grid** that ORACC ships inside its VRT files — signal a
naive parser throws away — to build genuine `(transliteration → translation)` and
`(transliteration → morphology)` instruction pairs.

---

## Architecture

```mermaid
flowchart LR
    A[ORACC VRT corpora] -->|rich parser| B[corpus.jsonl<br/>+ metadata]
    B --> C[Instruction dataset<br/>translation + morphology]
    B --> D[(Vector store<br/>FAISS or Qdrant)]
    C -->|QLoRA| E[LoRA adapter]
    subgraph Serving
        F[Router: agent.py]
        F -->|translate/morph| G[LLM + adapter]
        F -->|catalog| D
        D -->|hybrid: dense + BM25| F
        G --> H[Gradio UI]
        F -.->|metrics| P[(Prometheus)]
    end
    E --> G
    P --> Q[Grafana dashboard]
    C --> I[Eval harness<br/>chrF · POS/lemma acc · Recall@k · MRR]
    D --> I
```

---

## Dataset

Parsed from six ORACC projects (CAMS, DCCLT, RIBO, RINAP, SAAO, Others). Split
**by tablet id** so no tablet leaks across train/validation/test.

| Metric | Count |
|---|---:|
| Sentences parsed | **72,353** |
| Translation pairs (gold English) | **60,284** |
| Morphology pairs (lemma + POS) | **48,742** |
| Train / Validation / Test examples | 98,655 / 5,620 / 4,751 |

Each record carries language + dialect (Standard Babylonian, Neo-Assyrian,
Sumerian, …), period, genre, provenance, source URL and the gold translation.

---

## Quickstart

```bash
python -m venv oracc-env && source oracc-env/Scripts/activate   # Windows
pip install -r requirements.txt

make data     # VRT  -> data/corpus.jsonl + instruction splits + eval slices
make index    # build FAISS + BM25 hybrid index
make train    # (Q)LoRA fine-tune  (auto 4-bit on GPU; small model on CPU)
make app      # launch the Gradio chatbot
```

Every target is just `python -m …`; see the [Makefile](Makefile) for exact commands.

---

## Fine-tuning (portable QLoRA)

`train/finetune_lora.py` auto-detects the accelerator:

- **NVIDIA CUDA** → **4-bit QLoRA** via bitsandbytes; a 3B-class model such as
  `microsoft/Phi-3.5-mini-instruct` fits on a single ~8–12 GB card.
- **AMD ROCm** → bf16 **LoRA** (bitsandbytes 4-bit is NVIDIA-only). A ROCm build of
  PyTorch exposes the GPU through the same `torch.cuda` API, so training just works
  — pass `--no-4bit` (auto-selected on ROCm). See **[AMD GPUs](#amd-gpus)** below.
- **CPU / no GPU** → full-precision LoRA; point `model.base_id` at a small instruct
  model for a feasible run.

Training supervises **only the assistant turn** (the prompt is masked) using each
model's own chat template. Verify the whole pipeline in seconds:

```bash
python -m train.finetune_lora --smoke   # tiny model, few steps
```

### AMD GPUs

AMD cards don't use CUDA, so the path depends on your GPU and OS:

| Setup | When | How |
|---|---|---|
| **WSL2 + ROCm** | RDNA3 (RX 7000) or RDNA2 with the gfx override | ROCm PyTorch in WSL2 → `--no-4bit --grad-ckpt`. Full walkthrough: **[docs/amd-rocm.md](docs/amd-rocm.md)** |
| **Cloud GPU** *(most reliable)* | Any AMD card / simplest | Run the script on a free Colab/Kaggle T4 (NVIDIA) — 4-bit QLoRA works out of the box |
| **Native Windows (DirectML)** | No WSL | `pip install torch-directml`; fine for the app/inference, but the HF Trainer is unreliable on DirectML |

The script prints the detected accelerator (`cuda` / `rocm` / `cpu`) on startup and
disables 4-bit automatically when it isn't NVIDIA CUDA. On a **≤6 GB** card, use a
**~1–1.5B** base model (e.g. `Qwen/Qwen2.5-1.5B-Instruct`) with `--grad-ckpt
--batch-size 1` — Phi-3.5-mini won't fit without NVIDIA 4-bit.

---

## Evaluation

Self-contained metrics (no external metric libraries) with a **base vs. fine-tuned**
comparison written to `results/`:

```bash
python -m eval.evaluate generation --task translation --adapter outputs/oracc-lora --compare
python -m eval.evaluate generation --task morphology  --adapter outputs/oracc-lora --compare
python -m eval.evaluate retrieval  --limit 300
```

| Task | Metric | Base | Fine-tuned |
|---|---|---:|---:|
| Translation | chrF | _run to fill_ | _run to fill_ |
| Morphology | POS acc / lemma acc | _run to fill_ | _run to fill_ |
| Retrieval (fragment → tablet) | Recall@1 / @5 / @10 · MRR | — | **38.2 / 76.9 / 80.2 · 0.54** |

Retrieval is measured on 300 held-out queries against the full ~72k-sentence
hybrid index (FAISS + BM25). The generation rows are populated by running the
commands above on your hardware — the harness writes JSON and Markdown reports you
can paste straight in.

- **chrF** — character n-gram F-score, the standard metric for morphologically
  rich / low-resource MT (more robust than BLEU on short outputs).
- **Morphology** — token-level LEMMA and POS accuracy via surface-form alignment.
- **Retrieval** — Recall@{1,5,10,30} and MRR for the *fragment → tablet* task: a
  held-out transliteration fragment is the query and its stable `uid` is the
  relevance label (no leakage, no circular matching). This is monolingual
  (same-script) retrieval; cross-lingual English→cuneiform lookup is a known
  limitation of the sentence-embedding model and is not claimed here.

---

## Vector database (FAISS ↔ Qdrant)

Retrieval runs on either backend behind one interface (`app/vectorstore.py`),
selected by `retrieval.backend` in the config:

- **`faiss`** (default) — local files, zero infra. Great for dev and CI.
- **`qdrant`** — a vector service with **native payload filtering**, so catalog
  search can be scoped to a `period` / `genre` / `language` in the database
  instead of post-filtering in Python. If Qdrant is unreachable the app logs a
  warning and **transparently falls back to FAISS**.

```bash
make infra-up                 # start Qdrant (+ Prometheus + Grafana)
make index-qdrant             # ingest corpus.jsonl into Qdrant with metadata payloads
# set retrieval.backend: qdrant in configs/app.yaml, then `make app`
```

Hybrid search (dense + BM25) is used for open queries; when a metadata filter is
supplied, the dense retriever with the DB-native filter is used directly.

## Observability (Prometheus + Grafana)

Every query is instrumented (`app/telemetry.py`) and exported on `:9108/metrics`:

| Metric | Meaning |
|---|---|
| `oracc_queries_total{task}` | requests per task (translation / morphology / catalog) |
| `oracc_query_latency_seconds{task}` | end-to-end latency histogram (→ p95) |
| `oracc_retrieved_docs{task}` | docs returned by the retriever |
| `oracc_errors_total{task}` | failed requests |

`make infra-up` launches Prometheus (`:9090`) scraping the app and Grafana
(`:3000`, admin/admin) with a **pre-provisioned dashboard** — task mix, request
rate, p95 latency and retrieval depth, live.

| Service | URL |
|---|---|
| Chatbot (Gradio) | http://localhost:7860 |
| Metrics endpoint | http://localhost:9108/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| Qdrant | http://localhost:6333/dashboard |

---

## Project structure

```text
FINE-TUNNING-LLM/
├── app/
│   ├── agent.py            # query router (translate / morph / catalog) + telemetry
│   ├── chains.py           # LangChain prompts; lazily-loaded LLM
│   ├── tools.py            # hybrid retriever (dense + BM25), backend + filter aware
│   ├── vectorstore.py      # FAISS ↔ Qdrant abstraction + payload filtering
│   ├── telemetry.py        # Prometheus instrumentation
│   ├── rag_build.py        # corpus.jsonl -> FAISS/Qdrant index (rich metadata)
│   └── demo.py             # Gradio chatbot UI
├── data_prep/
│   ├── vrt_parser.py       # rich VRT parser (token grid + gold translation)
│   └── build_dataset.py    # instruction dataset + leakage-safe splits
├── train/
│   └── finetune_lora.py    # portable (Q)LoRA trainer
├── eval/
│   ├── metrics.py          # chrF, morphology accuracy, Recall@k, MRR
│   └── evaluate.py         # base-vs-finetuned + retrieval harness
├── ops/                    # prometheus.yml + Grafana provisioning & dashboard
├── tests/                  # pytest (parser, metrics, dataset, telemetry) — runs in CI
├── configs/app.yaml        # single source of truth for paths / models / hparams
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml
```

---

## Tech stack

PyTorch · Transformers · PEFT (LoRA/QLoRA) · bitsandbytes · Datasets ·
LangChain · FAISS · **Qdrant** · BM25 (rank-bm25) · Sentence-Transformers ·
**Prometheus · Grafana** · Gradio · pytest · ruff · Docker Compose.

---

## Data & licensing

The ORACC corpus is licensed **CC BY-SA 3.0**
([lb-2019111602](http://urn.fi/urn:nbn:fi:lb-2019111602)); attribution goes to the
ORACC projects listed in the corpus README. Raw VRT files and generated artifacts
(`data/`, `oracc_index/`, `outputs/`) are git-ignored — regenerate them with
`make data && make index`.

## Acknowledgements

[ORACC](http://oracc.museum.upenn.edu/) · [Hugging Face](https://huggingface.co/) ·
[LangChain](https://www.langchain.com/) · [PEFT](https://github.com/huggingface/peft)
