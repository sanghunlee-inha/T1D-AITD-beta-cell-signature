#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/processed/he_predictions.tsv"))
    ap.add_argument("--output", type=Path, default=Path("results/HE_ADDED_VALUE_SPEARMAN.tsv"))
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"SAFE_STOP: {args.input} not found. "
            "Expected held-out predictions only; random spot-level train/test splits are not allowed."
        )
    df = pd.read_csv(args.input, sep="\t")
    req = {"slide_id","topic","observed","rna_only","rna_he"}
    miss = req - set(df.columns)
    if miss:
        raise SystemExit(f"Missing columns: {sorted(miss)}")

    rows = []
    for (slide, topic), g in df.groupby(["slide_id","topic"], sort=True):
        r0 = spearmanr(g["observed"], g["rna_only"], nan_policy="omit").statistic
        r1 = spearmanr(g["observed"], g["rna_he"], nan_policy="omit").statistic
        rows.append({
            "slide_id": slide,
            "topic": topic,
            "rho_non_image": float(r0),
            "rho_he_containing": float(r1),
            "delta_rho": float(r1-r0),
            "n_spots": len(g)
        })
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
