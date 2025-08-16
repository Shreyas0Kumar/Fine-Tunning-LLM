import os, json, glob, argparse, itertools
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf_dir", default="./processed_oracc")
    p.add_argument("--out_dir", default="./eda_out")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = load_from_disk(args.hf_dir)
    if hasattr(ds, "keys"):
        from datasets import concatenate_datasets
        ds = concatenate_datasets([ds[k] for k in ds.keys()])

    import pandas as pd
    df = pd.DataFrame(ds)

    # Project distribution
    proj = df.get("project", pd.Series([None]*len(df))).value_counts().head(20)
    plt.figure()
    proj.plot(kind="bar")
    plt.title("Top Projects / Corpora")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "projects.png"))

    # Text length histogram
    def tlen(x):
        return len(x) if isinstance(x, str) else 0
    df["len_text"] = df["text"].apply(tlen)
    plt.figure()
    df["len_text"].plot(kind="hist", bins=40)
    plt.title("Length Distribution (text)")
    plt.xlabel("characters")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "len_text.png"))

    # Missingness top 20
    miss = df.isna().mean().sort_values(ascending=False).head(20)
    miss.to_csv(os.path.join(args.out_dir, "missingness.csv"))
    print("Saved charts to", args.out_dir)

if __name__ == "__main__":
    main()
