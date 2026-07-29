# Training on an AMD GPU (WSL2 + ROCm)

Steps for fine-tuning ORACC-Assist on a Radeon GPU under **WSL2**. Written for an
**RX 6700S (gfx1031, RDNA2, 6 GB)**, but the flow applies to other RDNA2/RDNA3 cards.

> ⚠️ **Two honest caveats for this card**
> 1. `gfx1031` is **not** on ROCm's official support list (only `gfx1030` among
>    RDNA2 consumer chips is). It usually works via the `HSA_OVERRIDE_GFX_VERSION`
>    trick below, but **WSL2 + RDNA2-laptop is the least-supported combo** and may
>    not detect the GPU at all. If it doesn't, use a **native Linux dual-boot**
>    (better RDNA2 support) or a **free Colab/Kaggle T4** (works out of the box).
> 2. **6 GB VRAM** can't hold Phi-3.5-mini (3.8B) in bf16, and 4-bit QLoRA is
>    NVIDIA-only — so fine-tune a **~1–1.5B** model with gradient checkpointing.

---

## 1. Windows side

- Install the latest **AMD Adrenalin** driver (includes the WSL GPU components).
- Install WSL2 + Ubuntu 22.04:
  ```powershell
  wsl --install -d Ubuntu-22.04
  wsl --update
  ```

## 2. ROCm inside WSL2

In the Ubuntu shell, install the ROCm userspace for WSL (match the version AMD
currently ships for WSL; 6.2 shown as an example):

```bash
sudo apt update && sudo apt install -y python3-pip python3-venv git
# Follow AMD's "Radeon software for WSL" / ROCm-on-WSL instructions for your
# ROCm version, then verify the runtime sees a device:
rocminfo | grep -i gfx        # should print a gfxNNNN name
```

## 3. Python env + ROCm PyTorch

```bash
python3 -m venv ~/oracc-rocm && source ~/oracc-rocm/bin/activate
# Install the ROCm build of PyTorch (match your ROCm version, e.g. rocm6.2):
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# gfx1031 is not officially supported -> spoof it as the supported gfx1030:
export HSA_OVERRIDE_GFX_VERSION=10.3.0

python -c "import torch; print('gpu:', torch.cuda.is_available(), '| hip:', torch.version.hip)"
# -> gpu: True | hip: 6.x   ... means the GPU is usable.
```

If `torch.cuda.is_available()` is `False`, WSL2 ROCm isn't working for this chip —
switch to native Linux or cloud (see caveats above).

## 4. Project deps

```bash
cd /path/to/Fine-Tunning-LLM
# Install everything EXCEPT torch (already installed as the ROCm build above)
# and bitsandbytes (NVIDIA-only):
pip install -r requirements.txt --no-deps || true
pip install transformers accelerate peft datasets sentencepiece \
            sentence-transformers faiss-cpu rank-bm25 langchain langchain-community \
            langchain-core langchain-huggingface langchain-text-splitters \
            qdrant-client "langchain-qdrant<0.3" prometheus-client gradio pyyaml \
            pandas numpy scikit-learn
```

## 5. Build data + train (fits 6 GB)

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0     # every session

python -m data_prep.build_dataset          # once
python -m app.rag_build                    # once (retrieval index)

# ~1.5B base model, bf16 LoRA, gradient checkpointing, batch size 1:
python -m train.finetune_lora \
    --base-id Qwen/Qwen2.5-1.5B-Instruct \
    --no-4bit --grad-ckpt --batch-size 1 \
    --max-per-task 20000 --max-seq-len 768
```

The script auto-detects ROCm and prints `accelerator=rocm (...)`. `--no-4bit` is
selected automatically on ROCm; passing it explicitly is just belt-and-suspenders.

## 6. Evaluate (base vs. fine-tuned)

```bash
python -m eval.evaluate generation --task translation \
    --base-id Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/oracc-lora --compare
python -m eval.evaluate generation --task morphology \
    --base-id Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/oracc-lora --compare
```

Paste the numbers from `results/` into the README table.

---

### If WSL2 ROCm won't cooperate

- **Cloud (recommended fallback):** run the *unchanged* script on a free
  Colab/Kaggle T4. There, keep the Phi-3.5-mini default and 4-bit QLoRA works.
- **Native Linux dual-boot:** same commands as above, generally more reliable than
  WSL2 for RDNA2.
- **Windows inference only:** `pip install torch-directml` to run the *app*
  (`python -m app.demo`) on the GPU, and train elsewhere.
