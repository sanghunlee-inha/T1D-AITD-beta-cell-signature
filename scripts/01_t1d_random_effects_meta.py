#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t1d_ht_bcell.stats import dersimonian_laird, bh_adjust


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path,
                    default=ROOT / "data/derived/t1d_pathway_cohort_effects.tsv")
    ap.add_argument("--outdir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input, sep="\t")
    required = {"cohort","pathway","hedges_g","var_g","case_n","control_n"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    rows = []
    for pathway, g in df.groupby("pathway", sort=True):
        m = dersimonian_laird(g["hedges_g"], g["var_g"])
        m["pathway"] = pathway
        signs = np.sign(g["hedges_g"].to_numpy(float))
        m["cohort_same_direction"] = bool(np.all(signs == signs[0]))
        rows.append(m)
    meta = pd.DataFrame(rows)
    meta["meta_q_BH"] = bh_adjust(meta["meta_p"].to_numpy())
    cols = [
        "pathway","k","meta_hedges_g","meta_ci_low","meta_ci_high","meta_p",
        "meta_q_BH","I2_percent","Q","Q_df","tau2_DL","cohort_same_direction"
    ]
    meta = meta[cols].sort_values("meta_p")
    meta.to_csv(args.outdir / "SYSTEMIC_PATHWAY_RANDOM_EFFECTS_META.tsv",
                sep="\t", index=False)

    # Figure 2A-style forest plot for the primary B-cell program.
    b = df[df["pathway"] == "B_CELL"].copy()
    mb = meta[meta["pathway"] == "B_CELL"].iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    y = np.arange(len(b), 0, -1)
    se = np.sqrt(b["var_g"].to_numpy(float))
    ax.errorbar(b["hedges_g"], y, xerr=1.96*se, fmt="o", capsize=4)
    ax.axvline(0, linewidth=1)
    ax.errorbar(
        [mb["meta_hedges_g"]], [0],
        xerr=[[mb["meta_hedges_g"]-mb["meta_ci_low"]],
              [mb["meta_ci_high"]-mb["meta_hedges_g"]]],
        fmt="D", capsize=5
    )
    ax.set_yticks(list(y) + [0])
    ax.set_yticklabels(list(b["cohort"]) + ["Pooled"])
    ax.set_xlabel("Hedges' g (95% CI)")
    ax.set_title("Prespecified systemic B-cell program")
    fig.tight_layout()
    fig.savefig(args.outdir / "Figure2A_B_CELL_meta.png", dpi=300)
    plt.close(fig)

    # Figure 2B-style pathway summary.
    p = meta.sort_values("meta_hedges_g")
    fig, ax = plt.subplots(figsize=(9, 6))
    yy = np.arange(len(p))
    xerr = np.vstack([
        p["meta_hedges_g"].to_numpy()-p["meta_ci_low"].to_numpy(),
        p["meta_ci_high"].to_numpy()-p["meta_hedges_g"].to_numpy()
    ])
    ax.errorbar(p["meta_hedges_g"], yy, xerr=xerr, fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(p["pathway"])
    ax.set_xlabel("Random-effects Hedges' g (95% CI)")
    ax.set_title("Prespecified immune programs")
    fig.tight_layout()
    fig.savefig(args.outdir / "Figure2B_pathway_meta.png", dpi=300)
    plt.close(fig)

    print(meta.to_string(index=False))
    print(f"\nSaved: {args.outdir / 'SYSTEMIC_PATHWAY_RANDOM_EFFECTS_META.tsv'}")


if __name__ == "__main__":
    main()
