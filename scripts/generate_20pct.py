import os
import sys
from pathlib import Path

SRC = Path("chronic-obstructive-pulmonary-disease-copd-risk") / "train.csv"
OUT = Path("chronic-obstructive-pulmonary-disease-copd-risk") / "train_20pct.csv"

def sample_csv(src: Path, out: Path, frac: float = 0.2, seed: int = 42):
    if not src.exists():
        print(f"Source file not found: {src}")
        sys.exit(1)

    try:
        import pandas as pd
    except Exception:
        # Fallback simple CSV sampling if pandas not available
        import csv
        import random
        random.seed(seed)
        with src.open("r", newline='', encoding='utf-8') as rf:
            reader = list(csv.reader(rf))
        header, rows = reader[0], reader[1:]
        k = max(1, int(len(rows) * frac))
        sampled = random.sample(rows, k)
        with out.open("w", newline='', encoding='utf-8') as wf:
            writer = csv.writer(wf)
            writer.writerow(header)
            writer.writerows(sampled)
        print(f"Wrote {len(sampled)} sampled rows to {out}")
        return

    df = pd.read_csv(src)
    n_before = len(df)
    sampled = df.sample(frac=frac, random_state=seed)
    sampled.to_csv(out, index=False)
    print(f"Read {n_before} rows from {src}")
    print(f"Wrote {len(sampled)} rows to {out}")


if __name__ == "__main__":
    sample_csv(SRC, OUT, frac=0.2, seed=42)
