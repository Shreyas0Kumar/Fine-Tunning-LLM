import os, glob, yaml, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CFG_PATH = "./configs/app.yaml"

def load_cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _resolve_adapter_dir(root_dir: str | None):
    """Return a path that actually contains adapter_config.json, or None."""
    if not root_dir:
        return None
    cfg_path = os.path.join(root_dir, "adapter_config.json")
    if os.path.isfile(cfg_path):
        return root_dir
    # also check common Trainer/TRL checkpoints like ./fine_tuned_oracc_llama/checkpoint-XXXX
    for ck in sorted(glob.glob(os.path.join(root_dir, "checkpoint-*")))[::-1]:
        if os.path.isfile(os.path.join(ck, "adapter_config.json")):
            return ck
    return None

def load_llm():
    cfg = load_cfg()
    base_id = cfg["model"]["base_id"]
    lora_dir_cfg = cfg["model"].get("lora_adapter_dir", "")
    max_new = int(cfg["model"].get("max_new_tokens", 512))
    temp = float(cfg["model"].get("temperature", 0.2))

    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_id, torch_dtype="auto", device_map="auto"
    )

# app/chains.py — optional 4-bit load (needs bitsandbytes)                  pip install bitsandbytes
# from transformers import BitsAndBytesConfig
# bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
#                          bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

# base = AutoModelForCausalLM.from_pretrained(
#     base_id,
#     quantization_config=bnb,      # instead of torch_dtype
#     device_map="auto"
# )


    adapter_dir = _resolve_adapter_dir(lora_dir_cfg)
    if adapter_dir:
        print(f"[chains] Loading LoRA adapter from: {adapter_dir}")
        model = PeftModel.from_pretrained(base, adapter_dir)
    else:
        print(f"[chains] No LoRA adapter found (lora_adapter_dir='{lora_dir_cfg}'). Using base model only.")
        model = base

    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        max_new_tokens=max_new,
        do_sample=False,
        temperature=temp,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=gen)


llm = load_llm()
parser = StrOutputParser()

def format_docs(docs):
    return "\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(docs))

# --- Translation (multi-line aware, clean 2-line output) ---
translate_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are ORACC‑Assist. Translate Akkadian/Sumerian transliteration into English.\n"
     "If the transliteration spans multiple lines, MERGE them into a single compact line for output.\n"
     "Output EXACTLY:\n"
     "Transliteration: <merged transliteration>\n"
     "Translation: <concise English translation>\n"
     "No commentary."),
    ("human", "Context (optional):\n{context}\n\nText:\n{input}")
])
translate_chain = (translate_prompt | llm | parser)

# --- Morphology tagging (TSV ONLY) ---
morph_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Tag each token as TSV with 3 columns:\n"
     "token\\tPOS\\tFEATS\n"
     "Rules: 1) ONE token per line; 2) If FEATS unknown, write 'NA'; 3) Output TSV ONLY, no explanations."),
    ("human", "Text:\n{input}")
])
morph_chain = (morph_prompt | llm | parser)

summary_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Summarize tablet purpose, ruler, locale, date if known; cite lines as (l.X). "
     "Use context if provided. Keep under 4 sentences."),
    ("human", "Context:\n{context}\n\nTablet text:\n{input}")
])
summary_chain = (summary_prompt | llm | parser)
