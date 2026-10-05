#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/processed/hra001684_scores.tsv"))
    ap.add_argument("--output", type=Path, default=Path("results/HRA001684_HC3.tsv"))
    ap.add_argument("--age", action="store_true", help="Include age if present.")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"SAFE_STOP: {args.input} not found.\n"
            "Create it from public HRA001684 data using the schema in "
            "data/templates/hra001684_scores.tsv."
        )

    df = pd.read_csv(args.input, sep="\t")
    req = {"sample_id","ht","bcell_score"}
    miss = req - set(df.columns)
    if miss:
        raise SystemExit(f"Missing columns: {sorted(miss)}")

    covars = ["ht"]
    if args.age and "age" in df.columns:
        covars.append("age")
    use = df[["bcell_score"] + covars].dropna().copy()
    X = sm.add_constant(use[covars].astype(float), has_constant="add")
    fit = sm.OLS(use["bcell_score"].astype(float), X).fit(cov_type="HC3")
    ci = fit.conf_int().loc["ht"]

    out = pd.DataFrame([{
        "n": len(use),
        "ht_n": int((use["ht"] == 1).sum()),
        "non_ht_n": int((use["ht"] == 0).sum()),
        "beta_ht": float(fit.params["ht"]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_two_sided": float(fit.pvalues["ht"]),
        "covariance": "HC3",
        "covariates": ",".join(covars[1:]) if len(covars) > 1 else "none",
    }])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
