#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
T1D/AITD V3 — Figure 4 complete rebuild
========================================

Purpose
-------
Replace the old "stable de novo discovery of four genes" Figure 4 with a V3-consistent,
claim-limited figure:

a. Original discovery vs harmonized V3 audit design
b. 71-donor source-specific Control→T1D effects for the locked four genes
c. Prespecified frozen-panel transportability (OOF + two LOSO directions)
d. Full nested re-discovery audit: locked-gene selection frequency
e. Nested discovery performance/stability audit
f. 71-donor locked-panel Pearson correlation/redundancy

The script DOES NOT reinterpret the four genes as having been re-discovered in V3.
It treats DMRTA1, PNOC, GTF2H1 and RELL1 as a prespecified locked panel and explicitly
separates transportability from de novo feature-selection stability.

Validated V3 metrics used below are from the completed analysis folders:
04_V3_PRIMARY71_LOCKED_PANEL and 05_V3_FULL_NESTED_DISCOVERY.
Panels b and f are recalculated directly from the 71-donor gene matrix.

Outputs
-------
15_V3_FIG4_REBUILT/
  FIG4_V3_REBUILT.png   (600 dpi)
  FIG4_V3_REBUILT.pdf
  FIG4_V3_REBUILT.svg
  FIG4_PANEL_B_HEDGES_G.tsv
  FIG4_PANEL_F_CORRELATION.tsv
  FIG4_METRIC_LOCK.json
  FIG4_FINAL_AUDIT.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Locked scientific constants
# ----------------------------
LOCKED_GENES = ["DMRTA1", "PNOC", "GTF2H1", "RELL1"]

EXPECTED = {
    "n_total": 71,
    "group_counts": {"CONTROL": 38, "AAB": 19, "T1D": 14},
    "source_counts": {"HPAP": 45, "NPOD": 26},
    "common_genes": 36601,
}

# These metrics are already validated in the V3 analyses.
# They are locked here so Figure 4 cannot silently drift from the manuscript audit.
V3 = {
    "locked_panel": {
        "oof_auc": 0.934211,
        "oof_ci_low": 0.857143,
        "oof_ci_high": 0.984962,
        "loso_hpap_to_npod_auc": 1.000000,
        "loso_npod_to_hpap_auc": 0.8703704,
        "loso_mean_auc": 0.935185,
        "matched_random4_empirical_p": 0.00049975,
    },
    "nested_discovery": {
        "permissive_auc": 0.718045,
        "strict_auc": 0.710526,
        "permissive_jaccard": 0.164687,
        "strict_jaccard": 0.149867,
        "locked_selection_n": 0,
        "locked_selection_denominator": 150,
    },
    "original_discovery": {
        "n_donors": 67,
        "genes_full": 18598,
        "genes_qc": 17968,
        "disease_lodo_stable": 584,
        "prioritized": 250,
        "locked": 4,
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


def hedges_g_t1d_vs_control(control: np.ndarray, t1d: np.ndarray) -> float:
    """Hedges' g, positive = higher in T1D."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(t1d, dtype=float)
    c = c[np.isfinite(c)]
    t = t[np.isfinite(t)]
    n0, n1 = len(c), len(t)
    if n0 < 2 or n1 < 2:
        return np.nan
    v0 = np.var(c, ddof=1)
    v1 = np.var(t, ddof=1)
    df = n0 + n1 - 2
    sp2 = ((n0 - 1) * v0 + (n1 - 1) * v1) / df
    if sp2 <= 0 or not np.isfinite(sp2):
        return np.nan
    d = (np.mean(t) - np.mean(c)) / math.sqrt(sp2)
    J = 1.0 - 3.0 / (4.0 * (n0 + n1) - 9.0)
    return float(J * d)


def bootstrap_hedges(control: np.ndarray, t1d: np.ndarray, n_boot: int, seed: int):
    c = np.asarray(control, dtype=float)
    t = np.asarray(t1d, dtype=float)
    c = c[np.isfinite(c)]
    t = t[np.isfinite(t)]
    obs = hedges_g_t1d_vs_control(c, t)
    if len(c) < 2 or len(t) < 2:
        return obs, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        cb = c[rng.integers(0, len(c), len(c))]
        tb = t[rng.integers(0, len(t), len(t))]
        vals[i] = hedges_g_t1d_vs_control(cb, tb)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return obs, np.nan, np.nan
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return obs, float(lo), float(hi)


def load_primary71(root: Path):
    matrix = root / "11_V3_FIG2_71DONOR_INPUT" / "PRIMARY71_GENE_MATRIX_CPM_LOG2.tsv.gz"
    if not matrix.exists():
        raise FileNotFoundError(f"Missing 71-donor matrix: {matrix}")

    print(f"[LOAD] {matrix}", flush=True)
    d = pd.read_csv(matrix, sep="\t", compression="infer", low_memory=False)

    cols_lower = {c.lower(): c for c in d.columns}
    donor_col = cols_lower.get("donor_id") or cols_lower.get("donor") or cols_lower.get("sample_id")
    group_col = cols_lower.get("group") or cols_lower.get("disease_group_resolved") or cols_lower.get("condition")
    source_col = cols_lower.get("source") or cols_lower.get("dataset") or cols_lower.get("cohort")

    if not donor_col or not group_col or not source_col:
        raise RuntimeError(
            f"Cannot resolve metadata columns. donor={donor_col}, group={group_col}, source={source_col}"
        )

    d[group_col] = d[group_col].map(normalize_group)
    d[source_col] = d[source_col].map(normalize_source)

    if d[donor_col].duplicated().any():
        dup = d.loc[d[donor_col].duplicated(), donor_col].astype(str).tolist()[:10]
        raise RuntimeError(f"Duplicate donors in PRIMARY71 matrix: {dup}")

    gc = d[group_col].value_counts().to_dict()
    sc = d[source_col].value_counts().to_dict()

    if len(d) != EXPECTED["n_total"]:
        raise RuntimeError(f"N mismatch: observed={len(d)} expected={EXPECTED['n_total']}")
    for k, v in EXPECTED["group_counts"].items():
        if int(gc.get(k, 0)) != v:
            raise RuntimeError(f"Group mismatch {k}: observed={gc.get(k,0)} expected={v}")
    for k, v in EXPECTED["source_counts"].items():
        if int(sc.get(k, 0)) != v:
            raise RuntimeError(f"Source mismatch {k}: observed={sc.get(k,0)} expected={v}")

    missing = [g for g in LOCKED_GENES if g not in d.columns]
    if missing:
        raise RuntimeError(f"Locked genes missing from matrix: {missing}")

    meta_cols = {donor_col, group_col, source_col}
    numeric_gene_cols = [
        c for c in d.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(d[c])
    ]
    if len(numeric_gene_cols) != EXPECTED["common_genes"]:
        print(
            f"[WARN] numeric gene columns={len(numeric_gene_cols)}; expected={EXPECTED['common_genes']}. "
            "The locked-gene analysis will continue because the four required genes are present.",
            flush=True,
        )

    print(f"[QC] N={len(d)} GROUPS={gc} SOURCES={sc}", flush=True)
    return d, donor_col, group_col, source_col, len(numeric_gene_cols)


def build_effect_table(d, group_col, source_col, n_boot):
    rows = []
    scopes = ["ALL", "HPAP", "NPOD"]
    for gi, gene in enumerate(LOCKED_GENES):
        for si, scope in enumerate(scopes):
            x = d if scope == "ALL" else d[d[source_col] == scope]
            c = pd.to_numeric(x.loc[x[group_col] == "CONTROL", gene], errors="coerce").to_numpy()
            t = pd.to_numeric(x.loc[x[group_col] == "T1D", gene], errors="coerce").to_numpy()
            g, lo, hi = bootstrap_hedges(c, t, n_boot=n_boot, seed=20260912 + gi * 31 + si)
            rows.append({
                "gene": gene,
                "scope": scope,
                "n_control": int(np.isfinite(c).sum()),
                "n_t1d": int(np.isfinite(t).sum()),
                "hedges_g": g,
                "ci_low": lo,
                "ci_high": hi,
            })
    return pd.DataFrame(rows)


def add_panel_label(ax, label):
    ax.text(
        -0.15, 1.08, label, transform=ax.transAxes,
        fontsize=26, fontweight="bold", va="top", ha="left"
    )


def panel_a(ax):
    ax.axis("off")
    add_panel_label(ax, "a")
    ax.set_title("Discovery-to-audit redesign", fontsize=23, fontweight="bold", pad=14)

    box = dict(boxstyle="round,pad=0.45", fc="white", ec="black", lw=1.4)
    arrow = dict(arrowstyle="->", lw=1.4)

    ax.text(
        0.05, 0.72,
        "Original discovery\n67 donors\n18,598 → 17,968 → 584 → 250 → 4",
        transform=ax.transAxes, fontsize=18, va="center", ha="left", bbox=box
    )
    ax.text(
        0.55, 0.72,
        "V3 harmonized audit\n71 donors\n38 Control | 19 AAB | 14 T1D",
        transform=ax.transAxes, fontsize=18, va="center", ha="left", bbox=box
    )
    ax.annotate("", xy=(0.53, 0.72), xytext=(0.42, 0.72),
                xycoords=ax.transAxes, textcoords=ax.transAxes, arrowprops=arrow)

    ax.text(
        0.12, 0.35,
        "Prespecified locked panel\nDMRTA1 | PNOC | GTF2H1 | RELL1",
        transform=ax.transAxes, fontsize=18, va="center", ha="left", bbox=box
    )
    ax.text(
        0.57, 0.35,
        "V3 claim lock\nTransportability ≠ de novo re-discovery",
        transform=ax.transAxes, fontsize=18, va="center", ha="left", bbox=box
    )
    ax.annotate("", xy=(0.55, 0.35), xytext=(0.43, 0.35),
                xycoords=ax.transAxes, textcoords=ax.transAxes, arrowprops=arrow)

    ax.text(
        0.05, 0.08,
        "The four-gene panel is evaluated as a prespecified frozen signature; "
        "nested feature-selection stability is reported separately.",
        transform=ax.transAxes, fontsize=15, va="bottom"
    )


def panel_b(ax, effects):
    add_panel_label(ax, "b")
    ax.set_title("Source-specific disease effects", fontsize=23, fontweight="bold", pad=14)

    scopes = ["ALL", "HPAP", "NPOD"]
    offsets = [-0.22, 0.0, 0.22]
    y = np.arange(len(LOCKED_GENES))

    for scope, off in zip(scopes, offsets):
        z = effects[effects["scope"] == scope].set_index("gene").loc[LOCKED_GENES]
        x = z["hedges_g"].to_numpy(float)
        lo = z["ci_low"].to_numpy(float)
        hi = z["ci_high"].to_numpy(float)
        xerr = np.vstack([x - lo, hi - x])
        ax.errorbar(x, y + off, xerr=xerr, fmt="o", capsize=3, label=scope, lw=1.5)

    ax.axvline(0, ls="--", lw=1)
    ax.set_yticks(y, LOCKED_GENES)
    ax.invert_yaxis()
    ax.set_xlabel("Hedges' g (T1D − Control)", fontsize=23)
    ax.set_ylabel("Locked gene", fontsize=23)
    ax.legend(frameon=False, fontsize=15, title="Cohort")
    ax.spines[["top", "right"]].set_visible(False)


def panel_c(ax):
    add_panel_label(ax, "c")
    ax.set_title("Frozen-panel transportability", fontsize=23, fontweight="bold", pad=14)

    labels = ["OOF\n71 donors", "HPAP→nPOD", "nPOD→HPAP"]
    vals = [
        V3["locked_panel"]["oof_auc"],
        V3["locked_panel"]["loso_hpap_to_npod_auc"],
        V3["locked_panel"]["loso_npod_to_hpap_auc"],
    ]
    x = np.arange(3)
    bars = ax.bar(x, vals, width=0.62)
    ax.axhline(0.5, ls="--", lw=1)
    ax.set_ylim(0.45, 1.04)
    ax.set_xticks(x, labels)
    ax.set_ylabel("ROC AUC", fontsize=23)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=17, fontweight="bold")
    ax.text(
        0.02, 0.04,
        f"OOF 95% CI {V3['locked_panel']['oof_ci_low']:.3f}–{V3['locked_panel']['oof_ci_high']:.3f}\n"
        f"Matched random-4 empirical P={V3['locked_panel']['matched_random4_empirical_p']:.4g}",
        transform=ax.transAxes, fontsize=14, va="bottom"
    )
    ax.spines[["top", "right"]].set_visible(False)


def panel_d(ax):
    add_panel_label(ax, "d")
    ax.set_title("Full nested re-discovery audit", fontsize=23, fontweight="bold", pad=14)

    den = V3["nested_discovery"]["locked_selection_denominator"]
    vals = np.zeros(len(LOCKED_GENES), dtype=float)
    y = np.arange(len(LOCKED_GENES))
    ax.barh(y, vals)
    ax.set_yticks(y, LOCKED_GENES)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Outer-fold selection frequency", fontsize=23)
    ax.axvline(0, lw=1)
    for yi in y:
        ax.text(0.03, yi, f"0/{den}", va="center", fontsize=18, fontweight="bold")
    ax.text(
        0.05, 0.08,
        "None of the four locked genes was re-selected\nin the 150 nested discovery runs.",
        transform=ax.transAxes, fontsize=16,
        bbox=dict(boxstyle="round,pad=.35", fc="white", ec="0.5")
    )
    ax.spines[["top", "right"]].set_visible(False)


def panel_e(ax):
    add_panel_label(ax, "e")
    ax.set_title("Nested discovery performance and stability", fontsize=23, fontweight="bold", pad=14)

    labels = ["Permissive", "Strict"]
    auc = np.array([
        V3["nested_discovery"]["permissive_auc"],
        V3["nested_discovery"]["strict_auc"],
    ])
    jac = np.array([
        V3["nested_discovery"]["permissive_jaccard"],
        V3["nested_discovery"]["strict_jaccard"],
    ])
    x = np.arange(2)

    b1 = ax.bar(x - 0.18, auc, width=0.36, label="Nested AUC")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Nested ROC AUC", fontsize=23)
    ax.set_xticks(x, labels)

    ax2 = ax.twinx()
    b2 = ax2.bar(x + 0.18, jac, width=0.36, label="Feature-set Jaccard")
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Feature-set Jaccard", fontsize=23)

    for b, v in zip(b1, auc):
        ax.text(b.get_x()+b.get_width()/2, v+0.025, f"{v:.3f}",
                ha="center", fontsize=16, fontweight="bold")
    for b, v in zip(b2, jac):
        ax2.text(b.get_x()+b.get_width()/2, v+0.025, f"{v:.3f}",
                 ha="center", fontsize=16, fontweight="bold")

    handles = [b1[0], b2[0]]
    ax.legend(handles, ["Nested AUC", "Feature-set Jaccard"], frameon=False, fontsize=14, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)


def panel_f(ax, corr):
    add_panel_label(ax, "f")
    ax.set_title("71-donor final-panel redundancy", fontsize=23, fontweight="bold", pad=14)

    im = ax.imshow(corr.to_numpy(float), vmin=-1, vmax=1, cmap="viridis", aspect="equal")
    ax.set_xticks(range(len(LOCKED_GENES)), LOCKED_GENES, rotation=35, ha="right")
    ax.set_yticks(range(len(LOCKED_GENES)), LOCKED_GENES)

    for i in range(len(LOCKED_GENES)):
        for j in range(len(LOCKED_GENES)):
            v = float(corr.iloc[i, j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=17, color="white" if abs(v) > 0.45 else "black")

    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson r", fontsize=23)
    cb.ax.tick_params(labelsize=15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Project root")
    ap.add_argument("--out", default="15_V3_FIG4_REBUILT")
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    # Required analysis folders: fail closed if the V3 audit is not present.
    required_dirs = [
        root / "04_V3_PRIMARY71_LOCKED_PANEL",
        root / "05_V3_FULL_NESTED_DISCOVERY",
        root / "11_V3_FIG2_71DONOR_INPUT",
    ]
    missing_dirs = [str(p) for p in required_dirs if not p.exists()]
    if missing_dirs:
        raise FileNotFoundError("Required V3 result folders are missing:\n" + "\n".join(missing_dirs))

    d, donor_col, group_col, source_col, numeric_genes = load_primary71(root)

    print(f"[PANEL B] bootstrap={args.bootstrap:,}", flush=True)
    effects = build_effect_table(d, group_col, source_col, n_boot=args.bootstrap)
    effects.to_csv(out / "FIG4_PANEL_B_HEDGES_G.tsv", sep="\t", index=False)

    corr = d[LOCKED_GENES].apply(pd.to_numeric, errors="coerce").corr(method="pearson")
    corr.to_csv(out / "FIG4_PANEL_F_CORRELATION.tsv", sep="\t")

    metric_lock = {
        "expected_primary71": EXPECTED,
        "validated_v3_metrics": V3,
        "locked_genes": LOCKED_GENES,
        "interpretation": (
            "Prespecified fixed-panel transportability is separated from de novo nested re-discovery stability. "
            "The locked four-gene panel is not claimed to be reproducibly re-discovered in V3."
        ),
    }
    (out / "FIG4_METRIC_LOCK.json").write_text(
        json.dumps(metric_lock, indent=2), encoding="utf-8"
    )

    # Typography lock
    plt.rcParams.update({
        "font.size": 23,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 15,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 1.2,
    })

    fig = plt.figure(figsize=(28, 20))
    gs = fig.add_gridspec(3, 2, hspace=0.48, wspace=0.34)

    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    axe = fig.add_subplot(gs[2, 0])
    axf = fig.add_subplot(gs[2, 1])

    panel_a(axa)
    panel_b(axb, effects)
    panel_c(axc)
    panel_d(axd)
    panel_e(axe)
    panel_f(axf, corr)

    fig.suptitle(
        "Figure 4 | Nested re-discovery audit separates prespecified four-gene "
        "transportability from de novo feature-selection stability",
        fontsize=27, fontweight="bold", y=0.995
    )
    fig.subplots_adjust(top=0.94, bottom=0.06, left=0.07, right=0.96)

    stem = out / "FIG4_V3_REBUILT"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    audit = {
        "status": "PASS",
        "root": str(root),
        "output": str(out),
        "n": len(d),
        "group_counts": d[group_col].value_counts().to_dict(),
        "source_counts": d[source_col].value_counts().to_dict(),
        "numeric_gene_columns": numeric_genes,
        "locked_genes": LOCKED_GENES,
        "bootstrap_reps_panel_b": args.bootstrap,
        "main_png": str(stem.with_suffix(".png")),
        "main_pdf": str(stem.with_suffix(".pdf")),
        "main_svg": str(stem.with_suffix(".svg")),
        "claim_policy": (
            "Frozen/prespecified transportability is primary; nested re-discovery instability "
            "is shown explicitly and is not hidden or relabeled as validation."
        ),
    }
    (out / "FIG4_FINAL_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=" * 110)
    print("FIG4_REBUILD_STATUS=PASS")
    print(f"N={len(d)}")
    print(f"GROUPS={d[group_col].value_counts().to_dict()}")
    print(f"SOURCES={d[source_col].value_counts().to_dict()}")
    print(f"PNG={stem.with_suffix('.png')}")
    print(f"PDF={stem.with_suffix('.pdf')}")
    print(f"SVG={stem.with_suffix('.svg')}")
    print("=" * 110)


if __name__ == "__main__":
    main()
