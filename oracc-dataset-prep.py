import os, json, re
from typing import List

TAG_LINE = re.compile(r'^\s*<[^>]+>\s*$')
ATTR_RE  = re.compile(r'(\w+)="([^"]*)"')

def _smart_join(tokens: List[str]) -> str:
    # Attach these to the previous token
    attach_prev = {"-", "—", "–", ")", "]", "}", ":", ";", ",", ".", "?", "!"}
    # No space after openers
    openers = {"(", "[", "{"}
    out: List[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
            continue
        if tok in attach_prev:
            out[-1] = out[-1] + tok
        elif out[-1] in openers:
            out[-1] = out[-1] + tok
        else:
            out.append(" " + tok)
    return "".join(out)

def parse_vrt_file(file_path: str, jsonl_path: str):
    """
    Stream a VRT -> sentence JSONL records with metadata.
    Each record: {"text": "...", "period": "...", "genre": "...", "language": "...", "corpus_file": "..."}
    """
    current_tokens: List[str] = []
    current_meta = {"corpus_file": os.path.basename(file_path)}
    total_lines = 0
    emitted = 0

    def flush_sentence():
        nonlocal current_tokens, emitted
        if not current_tokens:
            return
        text = _smart_join(current_tokens).strip()
        if text:
            rec = {"text": text, **current_meta}
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            emitted += 1
        current_tokens = []

    with open(file_path, "r", encoding="utf-8", errors="replace") as f, \
         open(jsonl_path, "w", encoding="utf-8") as out_f:

        for total_lines, raw in enumerate(f, 1):
            line = raw.rstrip("\n")

            # Tag handling
            if TAG_LINE.match(line):
                # Update metadata on <text ...>
                if line.startswith("<text"):
                    for k, v in ATTR_RE.findall(line):
                        current_meta[k] = v
                    # conservative flush on <text> boundary
                    flush_sentence()
                # Sentence boundaries
                if (line.startswith("</s")
                    or line.startswith("<s")        # includes "<s>" and "<s ...>"
                    or line.strip() == "<s/>"
                    or line.startswith("</text")):
                    flush_sentence()
                continue

            # Token row: prefer normalized form (col 1), else transliteration (col 0)
            if "\t" in line:
                fields = line.split("\t")
                # Safely pick col 1 if it exists and isn't empty/placeholder; else col 0
                tok = ""
                if len(fields) > 1 and fields[1].strip() not in {"", "-", "x", "X"}:
                    tok = fields[1].strip()
                else:
                    tok = fields[0].strip()
            else:
                tok = line.strip()

            if tok:
                current_tokens.append(tok)


        # === EOF ===
        flush_sentence()

    print(f"[parse] {os.path.basename(file_path)}: lines={total_lines:,} sentences={emitted:,}")

import glob
import pandas as pd
from datasets import Dataset

def process_vrt_dir(vrt_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    jsonl_files = []
    for fp in glob.glob(os.path.join(vrt_dir, "*.vrt")):
        base = os.path.splitext(os.path.basename(fp))[0]
        jsonl = os.path.join(out_dir, f"{base}.jsonl")
        parse_vrt_file(fp, jsonl)
        jsonl_files.append(jsonl)

    # Build HF dataset from all JSONLs (stream-friendly)
    dfs = [pd.read_json(jf, lines=True) for jf in jsonl_files]
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["text"])
    ds = Dataset.from_pandas(df, preserve_index=False)
    # Save a tiny sample for eyeballing
    sample = df.sample(min(50, len(df)), random_state=42) if len(df) else df
    sample.to_json(os.path.join(out_dir, "sample.json"), orient="records", force_ascii=False, lines=False, indent=2)
    print(f"[build] records={len(df):,} → {out_dir}")
    return ds

def create_instruction_dataset(records, output_dir="./oracc_instructions"):
    """
    Convert ORACC records to an instruction dataset format.
    
    Args:
        records: List of dictionaries with text and metadata
        output_dir: Directory to save the instruction dataset
    """
    os.makedirs(output_dir, exist_ok=True)
    
    instructions = []
    
    # Create instruction templates based on the data
    for record in records:
        text = record.get('text', '')
        if not text:
            continue
            
        # Get metadata
        language = record.get('language', 'unknown')
        period = record.get('period', 'unknown')
        genre = record.get('genre', 'unknown')
        
        # Create various instruction examples
        
        # 1. Translation task
        if language.lower() in ['akkadian', 'sumerian']:
            instructions.append({
                "instruction": f"Translate the following {language} text to English:",
                "input": text,
                "output": "This is a cuneiform text from the " + period + " period, which translates as: [Translation would be here]"
            })
        
        # 2. Analysis task
        instructions.append({
            "instruction": f"Analyze the following {language} text from {period} period:",
            "input": text,
            "output": f"This text is written in {language} from the {period} period. It belongs to the {genre} genre. [More detailed analysis would follow here]"
        })
        
        # 3. Completion task
        words = text.split()
        if len(words) > 10:
            input_text = ' '.join(words[:len(words)//2])
            output_text = ' '.join(words[len(words)//2:])
            
            instructions.append({
                "instruction": f"Complete this {language} text fragment:",
                "input": input_text,
                "output": output_text
            })
    
    # Create dataset
    df = pd.DataFrame(instructions)
    dataset = Dataset.from_pandas(df)
    
    # Split dataset
    dataset_dict = dataset.train_test_split(test_size=0.1)
    
    # Save to disk
    dataset_dict.save_to_disk(output_dir)
    print(f"Instruction dataset saved to {output_dir}")
    
    # Also save a sample as JSON for inspection
    sample_size = min(10, len(instructions))
    sample = instructions[:sample_size]
    with open(os.path.join(output_dir, 'sample_instructions.json'), 'w', encoding='utf-8') as f:
        json.dump(sample, f, indent=2, ensure_ascii=False)
    
    return dataset_dict

if __name__ == "__main__":
    # Build the processed_oracc folder and HF dataset using the new streaming parser
    ds = process_vrt_dir("./oracc_files", "./processed_oracc")
    # Save HF dataset for rag_build.py
    ds.save_to_disk("./processed_oracc")
    print("Dataset preparation completed!")
