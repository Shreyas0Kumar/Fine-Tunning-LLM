import importlib.util
import glob
import json
import os

# Dynamically import oracc-dataset-prep.py from project root
spec = importlib.util.spec_from_file_location("oracc_prep", "./oracc-dataset-prep.py")
oracc_prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracc_prep)

def main():
    os.makedirs("./processed_oracc_raw", exist_ok=True)
    all_records = []
    for fp in glob.glob("./oracc_files/*.vrt"):
        records = oracc_prep.parse_vrt_file(fp)
        all_records.extend(records)

    out_path = "./processed_oracc_raw/docs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_records)} records to {out_path}")

if __name__ == "__main__":
    main()
