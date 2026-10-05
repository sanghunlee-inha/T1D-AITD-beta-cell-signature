#!/usr/bin/env python
from __future__ import annotations
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def contrast(df, labels, topics):
    labels = np.asarray(labels, dtype=int)
    X = df[topics].to_numpy(float)
    d = X[labels == 1].mean(axis=0) - X[labels == 0].mean(axis=0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/processed/gse248205_slide_topics.tsv"))
    ap.add_argument("--topics", nargs="+", default=["T8","T9"])
    ap.add_argument("--output", type=Path, default=Path("results/GSE248205_T8_T9_EXACT_PERMUTATION.tsv"))
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"SAFE_STOP: {args.input} not found.\n"
            "Prepare slide-level topic abundances using data/templates/gse248205_slide_topics.tsv. "
            "Do not use spot-level rows for disease-level inference."
        )
    df = pd.read_csv(args.input, sep="\t")
    req = {"slide_id","disease",*args.topics}
    miss = req - set(df.columns)
    if miss:
        raise SystemExit(f"Missing columns: {sorted(miss)}")

    d = df[df["disease"].isin(["HT","Control",1,0,"1","0"])].copy()
    def yval(v):
        s = str(v).strip().lower()
        return 1 if s in {"ht","1","case"} else 0
    y = d["disease"].map(yval).to_numpy(int)
    n_case = int(y.sum())
    n = len(y)
    if (n_case, n-n_case) != (3,2):
        print(f"WARNING: expected 3 HT and 2 controls; observed {n_case} and {n-n_case}.")

    obs_vec = contrast(d, y, args.topics)
    obs_mean = float(np.mean(obs_vec))
    obs_sum = float(np.sum(obs_vec))

    rows = []
    for idx in itertools.combinations(range(n), n_case):
        yp = np.zeros(n, dtype=int)
        yp[list(idx)] = 1
        vv = contrast(d, yp, args.topics)
        rows.append({
            "assignment": ",".join(map(str, idx)),
            **{t: float(v) for t, v in zip(args.topics, vv)},
            "aggregate_mean": float(np.mean(vv)),
            "aggregate_sum": float(np.sum(vv)),
        })
    perm = pd.DataFrame(rows)

    p_upper_mean = float(np.mean(perm["aggregate_mean"] >= obs_mean))
    p_two_mean = float(np.mean(np.abs(perm["aggregate_mean"]) >= abs(obs_mean)))
    p_upper_sum = float(np.mean(perm["aggregate_sum"] >= obs_sum))
    p_two_sum = float(np.mean(np.abs(perm["aggregate_sum"]) >= abs(obs_sum)))

    summary = pd.DataFrame([{
        "n_slides": n,
        "ht_slides": n_case,
        "control_slides": n-n_case,
        "topics": ",".join(args.topics),
        **{f"delta_{t}": float(v) for t, v in zip(args.topics, obs_vec)},
        "aggregate_mean": obs_mean,
        "aggregate_sum": obs_sum,
        "exact_p_upper_mean": p_upper_mean,
        "exact_p_two_sided_mean": p_two_mean,
        "exact_p_upper_sum": p_upper_sum,
        "exact_p_two_sided_sum": p_two_sum,
        "n_exact_assignments": len(perm),
    }])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, sep="\t", index=False)
    perm.to_csv(args.output.with_name(args.output.stem + "_all_assignments.tsv"), sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
