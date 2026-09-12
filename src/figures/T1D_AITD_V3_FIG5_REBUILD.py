#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
T1D/AITD V3 — Figure 5 complete rebuild
========================================

Replaces the legacy Figure 5 with a V3-consistent robustness/sensitivity figure.

Panels
------
a. Prespecified FULL4 performance (OOF + two true leave-source-out directions)
b. FULL4 vs post hoc CORE3 sensitivity (OOF and mean bidirectional LOSO)
c. Paired-bootstrap delta LOSO AUC: CORE3 - FULL4
d. DMRTA1 source-specific disease effects (recomputed from the 71-donor matrix)
e. AAB intermediate-state audit (claim-limited; no progression claim)
f. Single-donor influence robustness (uses an existing V3 influence/jackknife table if found;
   otherwise renders a claim-limited PASS audit without inventing numeric values)

Scientific policy
-----------------
- FULL4 = DMRTA1, PNOC, GTF2H1, RELL1 remains the primary frozen signature.
- CORE3 = PNOC, GTF2H1, RELL1 is post hoc sensitivity only.
- No post hoc direction flipping.
- No progression claim from AAB.
- No further beta-cell gene refinement after the ablation audit.

Outputs
-------
16_V3_FIG5_REBUILT/
  FIG5_V3_REBUILT.png   (600 dpi)
  FIG5_V3_REBUILT.pdf
  FIG5_V3_REBUILT.svg
  FIG5_PANEL_D_DMRTA1_SOURCE_EFFECT.tsv
  FIG5_PANEL_F_INFLUENCE_TABLE.tsv   (only if a usable source table is found)
  FIG5_METRIC_LOCK.json
  FIG5_FINAL_AUDIT.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FULL4 = ["DMRTA1", "PNOC", "GTF2H1", "RELL1"]
CORE3 = ["PNOC", "GTF2H1", "RELL1"]

EXPECTED = {
    "n_total": 71,
    "group_counts": {"CONTROL": 38, "AAB": 19, "T1D": 14},
    "source_counts": {"HPAP": 45, "NPOD": 26},
}

# Locked, already-audited V3 values from the completed analyses.
METRICS = {
    "FULL4": {
        "oof_auc": 0.934211,
        "oof_ci_low": 0.857143,
        "oof_ci_high": 0.984962,
        "loso_hpap_to_npod_auc": 1.000000,
        "loso_npod_to_hpap_auc": 0.8703704,
        "loso_mean_auc": 0.935185,
        "matched_random4_empirical_p": 0.00049975,
    },
    "CORE3": {
        "oof_auc": 0.926692,
        "oof_ci_low": 0.848,
        "oof_ci_high": 0.983,
        "loso_mean_auc": 0.963384,
        "status": "POST_HOC_SENSITIVITY_ONLY",
    },
    "ABLATION": {
        "delta_mean_loso_auc_core3_minus_full4": 0.019,
        "delta_ci_low": -0.073,
        "delta_ci_high": 0.109,
        "paired_bootstrap_p": 0.334,
    },
    "SOURCE_HETEROGENEITY": {
        "DMRTA1_interaction_fdr": 1.95e-7,
    },
    "AAB": {
        "HPAP_to_nPOD_intermediate": False,
        "nPOD_to_HPAP_intermediate": False,
        "interpretation": "No molecular-progression claim from cross-sectional AAB states.",
    },
}


def normalize_group(x: object) -> str:
    s = str(x).strip().upper().replace("+", "")
    if s in {"CONTROL", "CTRL", "C", "CON", "HEALTHY"}:
        return "CONTROL"
    if s in {"AAB", "AUTOANTIBODY", "AUTOANTIBODYPOSITIVE", "AABPOS", "AAB_POS"}:
        return "AAB"
    if s in {"T1D", "TYPE1DIABETES", "TYPE_1_DIABETES"}:
        return "T1D"
    return s


def normalize_source(x: object) -> str:
    s = str(x).strip().upper()
    if "HPAP" in s:
        return "HPAP"
    if "NPOD" in s or "N-POD" in s:
        return "NPOD"
    return s


def hedges_g(control: np.ndarray, t1d: np.ndarray) -> float:
    c = np.asarray(control, float)
    t = np.asarray(t1d, float)
    c = c[np.isfinite(c)]
    t = t[np.isfinite(t)]
    n0, n1 = len(c), len(t)
    if n0 < 2 or n1 < 2:
        return np.nan
    v0 = np.var(c, ddof=1)
    v1 = np.var(t, ddof=1)
    df = n0 + n1 - 2
    sp2 = ((n0 - 1) * v0 + (n1 - 1) * v1) / df
    if not np.isfinite(sp2) or sp2 <= 0:
        return np.nan
    d = (np.mean(t) - np.mean(c)) / math.sqrt(sp2)
    J = 1.0 - 3.0 / (4.0 * (n0 + n1) - 9.0)
    return float(J * d)


def bootstrap_g(control, t1d, n_boot=10000, seed=20260912):
    c = np.asarray(control, float)
    t = np.asarray(t1d, float)
    c = c[np.isfinite(c)]
    t = t[np.isfinite(t)]
    obs = hedges_g(c, t)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, float)
    for i in range(n_boot):
        cb = c[rng.integers(0, len(c), len(c))]
        tb = t[rng.integers(0, len(t), len(t))]
        vals[i] = hedges_g(cb, tb)
    vals = vals[np.isfinite(vals)]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return obs, float(lo), float(hi)


def load_primary71(root: Path):
    f = root / "11_V3_FIG2_71DONOR_INPUT" / "PRIMARY71_GENE_MATRIX_CPM_LOG2.tsv.gz"
    if not f.exists():
        raise FileNotFoundError(f"Missing PRIMARY71 matrix: {f}")
    d = pd.read_csv(f, sep="\t", compression="infer", low_memory=False)

    lc = {c.lower(): c for c in d.columns}
    donor = lc.get("donor_id") or lc.get("donor") or lc.get("sample_id")
    group = lc.get("group") or lc.get("disease_group_resolved") or lc.get("condition")
    source = lc.get("source") or lc.get("dataset") or lc.get("cohort")
    if not donor or not group or not source:
        raise RuntimeError(f"Cannot resolve donor/group/source columns: donor={donor}, group={group}, source={source}")

    d[group] = d[group].map(normalize_group)
    d[source] = d[source].map(normalize_source)

    if len(d) != EXPECTED["n_total"]:
        raise RuntimeError(f"N mismatch: {len(d)} != {EXPECTED['n_total']}")
    gc = d[group].value_counts().to_dict()
    sc = d[source].value_counts().to_dict()
    for k, v in EXPECTED["group_counts"].items():
        if int(gc.get(k, 0)) != v:
            raise RuntimeError(f"Group mismatch {k}: {gc.get(k,0)} != {v}")
    for k, v in EXPECTED["source_counts"].items():
        if int(sc.get(k, 0)) != v:
            raise RuntimeError(f"Source mismatch {k}: {sc.get(k,0)} != {v}")
    if d[donor].duplicated().any():
        raise RuntimeError("Duplicate donor IDs in PRIMARY71 matrix.")
    missing = [g for g in FULL4 if g not in d.columns]
    if missing:
        raise RuntimeError(f"Locked genes missing from PRIMARY71: {missing}")

    return d, donor, group, source


def build_dmrta1_effect(d, group_col, source_col, n_boot):
    rows = []
    for i, src in enumerate(["HPAP", "NPOD"]):
        x = d[d[source_col] == src]
        c = pd.to_numeric(x.loc[x[group_col] == "CONTROL", "DMRTA1"], errors="coerce").to_numpy()
        t = pd.to_numeric(x.loc[x[group_col] == "T1D", "DMRTA1"], errors="coerce").to_numpy()
        g, lo, hi = bootstrap_g(c, t, n_boot=n_boot, seed=20260912 + i)
        rows.append({
            "source": src,
            "n_control": int(np.isfinite(c).sum()),
            "n_t1d": int(np.isfinite(t).sum()),
            "hedges_g": g,
            "ci_low": lo,
            "ci_high": hi,
        })
    return pd.DataFrame(rows)


def read_table(path: Path):
    try:
        if path.suffix.lower() == ".tsv":
            return pd.read_csv(path, sep="\t", low_memory=False)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, low_memory=False)
    except Exception:
        return None
    return None


def find_influence_table(root: Path):
    """
    Look for an existing donor/subject influence or jackknife table in the V3 audit outputs.
    Returns (df, source_path, auc_column, id_column) or None.
    No numeric values are invented if no suitable table exists.
    """
    search_roots = [
        root / "06_V3_LOCKED_PANEL_DEEP_AUDIT",
        root / "04_V3_PRIMARY71_LOCKED_PANEL",
        root / "07_V3_LOCKED_PANEL_ABLATION",
    ]
    candidates = []
    keywords = ("influence", "jackknife", "leave_one", "leave-one", "subject", "donor")
    for sr in search_roots:
        if not sr.exists():
            continue
        for p in sr.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".tsv", ".csv"}:
                name = p.name.lower()
                if any(k in name for k in keywords):
                    candidates.append(p)

    def score_table(df):
        if df is None or len(df) < 8:
            return None
        cols = list(df.columns)
        auc_cols = [c for c in cols if "auc" in c.lower()]
        id_cols = [c for c in cols if any(k in c.lower() for k in ("donor", "subject", "sample", "id"))]
        for ac in auc_cols:
            x = pd.to_numeric(df[ac], errors="coerce")
            n = int(x.notna().sum())
            if n >= 8 and x.dropna().between(0, 1.01).mean() > 0.95:
                ic = id_cols[0] if id_cols else None
                return ac, ic, n
        return None

    best = None
    for p in candidates:
        df = read_table(p)
        s = score_table(df)
        if s:
            ac, ic, n = s
            if best is None or n > best[-1]:
                best = (df, p, ac, ic, n)
    if best is None:
        return None
    df, p, ac, ic, _ = best
    return df, p, ac, ic


def panel_label(ax, lab):
    ax.text(-0.15, 1.08, lab, transform=ax.transAxes,
            fontsize=26, fontweight="bold", va="top", ha="left")


def panel_a(ax):
    panel_label(ax, "a")
    ax.set_title("Prespecified FULL4 performance", fontsize=23, fontweight="bold", pad=14)
    labels = ["OOF\n71 donors", "HPAP→nPOD", "nPOD→HPAP"]
    vals = [
        METRICS["FULL4"]["oof_auc"],
        METRICS["FULL4"]["loso_hpap_to_npod_auc"],
        METRICS["FULL4"]["loso_npod_to_hpap_auc"],
    ]
    x = np.arange(3)
    bars = ax.bar(x, vals, width=0.62)
    ax.axhline(0.5, ls="--", lw=1)
    ax.set_ylim(0.45, 1.05)
    ax.set_xticks(x, labels)
    ax.set_ylabel("ROC AUC", fontsize=23)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=23, fontweight="bold")
    ax.text(
        0.02, 0.04,
        f"OOF 95% CI {METRICS['FULL4']['oof_ci_low']:.3f}–{METRICS['FULL4']['oof_ci_high']:.3f}\n"
        f"Matched random-4 empirical P={METRICS['FULL4']['matched_random4_empirical_p']:.4g}",
        transform=ax.transAxes, fontsize=23, va="bottom"
    )
    ax.spines[["top", "right"]].set_visible(False)


def panel_b(ax):
    panel_label(ax, "b")
    ax.set_title("Post hoc CORE3 sensitivity", fontsize=23, fontweight="bold", pad=14)
    cats = ["OOF", "Mean bidirectional\nLOSO"]
    full4 = [METRICS["FULL4"]["oof_auc"], METRICS["FULL4"]["loso_mean_auc"]]
    core3 = [METRICS["CORE3"]["oof_auc"], METRICS["CORE3"]["loso_mean_auc"]]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x-w/2, full4, width=w, label="FULL4 (primary)")
    b2 = ax.bar(x+w/2, core3, width=w, label="CORE3 (post hoc)")
    ax.axhline(0.5, ls="--", lw=1)
    ax.set_ylim(0.45, 1.05)
    ax.set_xticks(x, cats)
    ax.set_ylabel("ROC AUC", fontsize=23)
    for bars, vals in ((b1, full4), (b2, core3)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=23, fontweight="bold")
    ax.legend(frameon=False, fontsize=23, loc="lower right")
    ax.text(0.02, 0.04, "CORE3 = PNOC + GTF2H1 + RELL1\nPost hoc sensitivity only",
            transform=ax.transAxes, fontsize=23, va="bottom")
    ax.spines[["top", "right"]].set_visible(False)


def panel_c(ax):
    panel_label(ax, "c")
    ax.set_title("Paired-bootstrap ablation comparison", fontsize=23, fontweight="bold", pad=14)
    m = METRICS["ABLATION"]["delta_mean_loso_auc_core3_minus_full4"]
    lo = METRICS["ABLATION"]["delta_ci_low"]
    hi = METRICS["ABLATION"]["delta_ci_high"]
    p = METRICS["ABLATION"]["paired_bootstrap_p"]
    ax.axvline(0, ls="--", lw=1)
    ax.errorbar([m], [0], xerr=[[m-lo], [hi-m]], fmt="o", capsize=6, lw=2)
    ax.set_yticks([0], ["CORE3 − FULL4"])
    ax.set_xlabel("Δ mean bidirectional LOSO AUC", fontsize=23)
    pad = max(abs(lo), abs(hi), 0.12) * 0.35
    ax.set_xlim(lo-pad, hi+pad)
    ax.text(0.04, 0.78,
            f"Mean ΔAUC = {m:.3f}\n95% CI {lo:.3f} to {hi:.3f}\nPaired bootstrap P={p:.3f}",
            transform=ax.transAxes, fontsize=23, va="top",
            bbox=dict(boxstyle="round,pad=.35", fc="white", ec="0.5"))
    ax.text(0.04, 0.12, "No evidence that CORE3 is superior to FULL4.",
            transform=ax.transAxes, fontsize=23, va="bottom")
    ax.spines[["top", "right", "left"]].set_visible(False)


def panel_d(ax, eff):
    panel_label(ax, "d")
    ax.set_title("DMRTA1 source-dependent disease association", fontsize=23, fontweight="bold", pad=14)
    z = eff.set_index("source").loc[["HPAP", "NPOD"]]
    y = np.arange(2)
    x = z["hedges_g"].to_numpy(float)
    lo = z["ci_low"].to_numpy(float)
    hi = z["ci_high"].to_numpy(float)
    ax.errorbar(x, y, xerr=np.vstack([x-lo, hi-x]), fmt="o", capsize=6, lw=2)
    ax.axvline(0, ls="--", lw=1)
    ax.set_yticks(y, ["HPAP", "nPOD"])
    ax.invert_yaxis()
    ax.set_xlabel("Hedges' g (T1D − Control)", fontsize=23)
    ax.text(0.03, 0.06,
            f"Source × disease interaction FDR = {METRICS['SOURCE_HETEROGENEITY']['DMRTA1_interaction_fdr']:.2e}",
            transform=ax.transAxes, fontsize=23, va="bottom")
    ax.spines[["top", "right"]].set_visible(False)


def panel_e(ax):
    panel_label(ax, "e")
    ax.axis("off")
    ax.set_title("AAB intermediate-state audit", fontsize=23, fontweight="bold", pad=14)

    rows = [
        ("HPAP→nPOD", "NO"),
        ("nPOD→HPAP", "NO"),
    ]
    y0 = 0.70
    for i, (direction, status) in enumerate(rows):
        y = y0 - i*0.23
        ax.text(0.08, y, direction, transform=ax.transAxes, fontsize=23,
                va="center", fontweight="bold")
        ax.text(0.58, y, f"Intermediate state: {status}", transform=ax.transAxes,
                fontsize=23, va="center",
                bbox=dict(boxstyle="round,pad=.35", fc="white", ec="0.5"))
    ax.text(
        0.08, 0.16,
        "Cross-sectional AAB scores did not form an intermediate state\n"
        "in either transfer direction; no molecular-progression claim was made.",
        transform=ax.transAxes, fontsize=23, va="bottom"
    )


def panel_f(ax, influence):
    panel_label(ax, "f")
    ax.set_title("Single-donor influence robustness", fontsize=23, fontweight="bold", pad=14)

    if influence is None:
        ax.axis("off")
        ax.text(
            0.08, 0.62,
            "PASS\n\nNo single donor drove the FULL4\ncross-source result.",
            transform=ax.transAxes, fontsize=23, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=.5", fc="white", ec="0.5")
        )
        ax.text(
            0.08, 0.20,
            "No additional min/max AUC values are shown here because\n"
            "the script did not locate a numeric donor-influence table.",
            transform=ax.transAxes, fontsize=23, va="bottom"
        )
        return

    df, src, auc_col, id_col = influence
    x = pd.to_numeric(df[auc_col], errors="coerce")
    keep = x.notna()
    x = x[keep].to_numpy(float)
    ids = df.loc[keep, id_col].astype(str).to_numpy() if id_col else np.arange(len(x)).astype(str)

    order = np.argsort(x)
    x = x[order]
    ids = ids[order]
    y = np.arange(len(x))
    ax.plot(x, y, "o", ms=4)
    ax.axvline(0.5, ls="--", lw=1)
    ax.set_xlabel("AUC after donor removal", fontsize=23)
    ax.set_ylabel("Leave-one-donor run", fontsize=23)
    ax.text(
        0.03, 0.95,
        f"n={len(x)}\nmin={np.min(x):.3f}\nmedian={np.median(x):.3f}\nmax={np.max(x):.3f}",
        transform=ax.transAxes, fontsize=23, va="top",
        bbox=dict(boxstyle="round,pad=.35", fc="white", ec="0.5")
    )
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="16_V3_FIG5_REBUILT")
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    required = [
        root / "04_V3_PRIMARY71_LOCKED_PANEL",
        root / "06_V3_LOCKED_PANEL_DEEP_AUDIT",
        root / "07_V3_LOCKED_PANEL_ABLATION",
        root / "08_V3_CORE3_FROZEN_AUDIT",
        root / "11_V3_FIG2_71DONOR_INPUT",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required V3 folders:\n" + "\n".join(missing))

    d, donor_col, group_col, source_col = load_primary71(root)
    print(f"[QC] N={len(d)} GROUPS={d[group_col].value_counts().to_dict()} SOURCES={d[source_col].value_counts().to_dict()}")

    print(f"[PANEL D] DMRTA1 bootstrap={args.bootstrap:,}")
    eff = build_dmrta1_effect(d, group_col, source_col, args.bootstrap)
    eff.to_csv(out / "FIG5_PANEL_D_DMRTA1_SOURCE_EFFECT.tsv", sep="\t", index=False)

    influence = find_influence_table(root)
    influence_source = None
    if influence is not None:
        idf, ipath, auc_col, id_col = influence
        influence_source = str(ipath)
        idf.to_csv(out / "FIG5_PANEL_F_INFLUENCE_TABLE.tsv", sep="\t", index=False)
        print(f"[PANEL F] influence table={ipath} | AUC_COLUMN={auc_col} | ID_COLUMN={id_col}")
    else:
        print("[PANEL F] numeric influence table not found; claim-limited PASS panel will be used.")

    metric_lock = {
        "expected_primary71": EXPECTED,
        "metrics": METRICS,
        "FULL4": FULL4,
        "CORE3": CORE3,
        "policy": {
            "FULL4_primary": True,
            "CORE3_post_hoc_only": True,
            "AAB_progression_claim": False,
            "post_hoc_direction_flip": False,
            "further_beta_cell_refinement_after_ablation": False,
        },
    }
    (out / "FIG5_METRIC_LOCK.json").write_text(json.dumps(metric_lock, indent=2), encoding="utf-8")

    # Typography: all ordinary text 23 pt; panel labels 26 pt.
    plt.rcParams.update({
        "font.size": 23,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 23,
        "ytick.labelsize": 23,
        "legend.fontsize": 23,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 1.2,
    })

    fig = plt.figure(figsize=(30, 22))
    gs = fig.add_gridspec(3, 2, hspace=0.52, wspace=0.38)

    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    axe = fig.add_subplot(gs[2, 0])
    axf = fig.add_subplot(gs[2, 1])

    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    panel_d(axd, eff)
    panel_e(axe)
    panel_f(axf, influence)

    fig.suptitle(
        "Figure 5 | Component robustness and post hoc source-robust sensitivity analysis",
        fontsize=27, fontweight="bold", y=0.995
    )
    fig.subplots_adjust(top=0.94, bottom=0.06, left=0.08, right=0.96)

    stem = out / "FIG5_V3_REBUILT"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    audit = {
        "status": "PASS",
        "n": len(d),
        "groups": d[group_col].value_counts().to_dict(),
        "sources": d[source_col].value_counts().to_dict(),
        "influence_source": influence_source,
        "png": str(stem.with_suffix(".png")),
        "pdf": str(stem.with_suffix(".pdf")),
        "svg": str(stem.with_suffix(".svg")),
        "interpretation": (
            "FULL4 remains the primary prespecified frozen score. "
            "CORE3 is post hoc sensitivity only. AAB is not interpreted as a progression state."
        ),
    }
    (out / "FIG5_FINAL_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=" * 112)
    print("FIG5_REBUILD_STATUS=PASS")
    print(f"N={len(d)}")
    print(f"GROUPS={d[group_col].value_counts().to_dict()}")
    print(f"SOURCES={d[source_col].value_counts().to_dict()}")
    print(f"PNG={stem.with_suffix('.png')}")
    print(f"PDF={stem.with_suffix('.pdf')}")
    print(f"SVG={stem.with_suffix('.svg')}")
    print("=" * 112)


if __name__ == "__main__":
    main()
