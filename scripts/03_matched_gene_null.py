#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/processed/matched_null_statistics.tsv"))
    ap.add_argument("--observed", type=float, required=True)
    ap.add_argument("--column", default="stat")
    ap.add_argument("--two-sided", action="store_true")
    ap.add_argument("--no-plus-one", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("results/MATCHED_NULL_SUMMARY.tsv"))
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"SAFE_STOP: {args.input} not found.\n"
            "This evaluator requires the historical matched-null statistics. "
            "The gene-matching rule must not be reconstructed by guessing."
        )
    d = pd.read_csv(args.input, sep="\t")
    if args.column not in d:
        raise SystemExit(f"Column {args.column!r} not found.")
    x = pd.to_numeric(d[args.column], errors="coerce").dropna().to_numpy(float)
    if args.two_sided:
        hits = int(np.sum(np.abs(x) >= abs(args.observed)))
    else:
        hits = int(np.sum(x >= args.observed))
    add = 0 if args.no_plus_one else 1
    p = (hits + add) / (len(x) + add)
    out = pd.DataFrame([{
        "observed": args.observed,
        "n_null": len(x),
        "null_mean": float(np.mean(x)),
        "null_q95": float(np.quantile(x, 0.95)),
        "hits": hits,
        "empirical_p": float(p),
        "two_sided": bool(args.two_sided),
        "plus_one": not args.no_plus_one,
    }])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
