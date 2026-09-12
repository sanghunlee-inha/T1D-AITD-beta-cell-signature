#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
T1D/AITD V3 — Figure 3 complete rebuild
========================================

Purpose
-------
Rebuild Figure 3 so that it matches the manuscript-supported pharmacology results
without inventing unsupported reversal scores.

Panels
------
a. LINCS Level-5 reversal screen: 591,697 signatures -> 1,034 cross-release evaluable compounds
   -> 243 concordant positive reversers.
b. Strongest cross-release reversers reported in the manuscript: SN-38, camptothecin, WZ-3105.
   This panel uses rank/order only; no unsupported numeric reversal scores are invented.
c. Mechanism/target enrichment: CDK inhibitors OR=28.89, q=0.0019; CDK1/CDK2/CDK9 enriched;
   JAK inhibitors not enriched as a class.
d. Prespecified JAK-pathway audit: ruxolitinib modest reproducible reversal; tofacitinib neutral;
   baricitinib and filgotinib no consistent reversal.
e. Independent human beta-like-cell TYK2 perturbation:
   94.4% reversal of IFNα-induced HLA-I,
   97.8% reversal of immunoproteasome,
   90.8% reversal of type-I IFN response;
   anti-cosine values 0.996–1.000.

Outputs
-------
19_V3_FIG3_REBUILT/
  FIG3_V3_REBUILT.png   (600 dpi)
  FIG3_V3_REBUILT.pdf
  FIG3_V3_REBUILT.svg
  FIG3_METRIC_LOCK.json
  FIG3_LEGEND_DRAFT.txt
  FIG3_FINAL_AUDIT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


LOCK = {
    "LINCS": {
        "level5_signatures": 591697,
        "cross_release_evaluable_compounds": 1034,
        "concordant_positive_reversers": 243,
        "strongest_reported": ["SN-38", "camptothecin", "WZ-3105"],
    },
    "mechanism": {
        "CDK_inhibitor_OR": 28.89,
        "CDK_inhibitor_q": 0.0019,
        "enriched_targets": ["CDK1", "CDK2", "CDK9"],
        "JAK_class_enriched": False,
    },
    "JAK_audit": {
        "ruxolitinib": "modest reproducible cross-release reversal",
        "tofacitinib": "neutral",
        "baricitinib": "no consistent reversal",
        "filgotinib": "no consistent reversal",
    },
    "TYK2": {
        "HLA_I_reversal_pct": 94.4,
        "immunoproteasome_reversal_pct": 97.8,
        "type_I_IFN_reversal_pct": 90.8,
        "anti_cosine_min": 0.996,
        "anti_cosine_max": 1.000,
    },
}


def panel_label(ax, label):
    ax.text(
        -0.14, 1.08, label,
        transform=ax.transAxes,
        fontsize=26,
        fontweight="bold",
        va="top",
        ha="left",
    )


def panel_a(ax):
    panel_label(ax, "a")
    ax.set_title("LINCS transcriptomic-reversal screen", fontsize=23, fontweight="bold", pad=14)

    vals = np.array([
        LOCK["LINCS"]["level5_signatures"],
        LOCK["LINCS"]["cross_release_evaluable_compounds"],
        LOCK["LINCS"]["concordant_positive_reversers"],
    ], dtype=float)
    labels = [
        "LINCS Level-5\nsignatures",
        "Cross-release\nevaluable compounds",
        "Concordant positive\nreversers",
    ]
    x = np.arange(3)

    ax.plot(x, vals, marker="o", lw=2.2, ms=10)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Count", fontsize=23)
    ax.set_ylim(100, 1_000_000)

    for xi, v in zip(x, vals):
        ax.text(xi, v * 1.32, f"{int(v):,}", ha="center", va="bottom",
                fontsize=20, fontweight="bold")

    ax.text(
        0.03, 0.05,
        "Screening unit changes from perturbational signatures\n"
        "to canonical compounds after cross-release filtering.",
        transform=ax.transAxes,
        fontsize=16,
        va="bottom",
    )
    ax.spines[["top", "right"]].set_visible(False)


def panel_b(ax):
    panel_label(ax, "b")
    ax.set_title("Leading cross-release transcriptional reversers", fontsize=23, fontweight="bold", pad=14)

    names = LOCK["LINCS"]["strongest_reported"]
    # Rank-only display: prevents invention of unsupported numeric reversal scores.
    rank_strength = np.array([3, 2, 1], dtype=float)
    y = np.arange(len(names))[::-1]
    ax.barh(y, rank_strength)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 3.35)
    ax.set_xticks([1, 2, 3], ["Top-3", "Top-2", "Top-1"])
    ax.set_xlabel("Reported rank tier", fontsize=23)

    for yi, nm, rv in zip(y, names, rank_strength):
        ax.text(rv + 0.06, yi, nm, va="center", fontsize=18, fontweight="bold")

    ax.text(
        0.03, 0.05,
        "Ranked display only; numeric connectivity scores are not reconstructed.",
        transform=ax.transAxes,
        fontsize=16,
        va="bottom",
    )
    ax.spines[["top", "right"]].set_visible(False)


def panel_c(ax):
    panel_label(ax, "c")
    ax.set_title("Mechanism and target enrichment", fontsize=23, fontweight="bold", pad=14)

    ax.axis("off")

    # Main CDK enrichment box
    box1 = FancyBboxPatch(
        (0.05, 0.54), 0.42, 0.30,
        boxstyle="round,pad=.02",
        fill=False, lw=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(box1)
    ax.text(0.26, 0.78, "CDK inhibitor class", transform=ax.transAxes,
            ha="center", va="center", fontsize=22, fontweight="bold")
    ax.text(0.26, 0.65,
            f"OR = {LOCK['mechanism']['CDK_inhibitor_OR']:.2f}\n"
            f"q = {LOCK['mechanism']['CDK_inhibitor_q']:.4f}",
            transform=ax.transAxes, ha="center", va="center", fontsize=21)

    # Enriched targets
    box2 = FancyBboxPatch(
        (0.53, 0.54), 0.42, 0.30,
        boxstyle="round,pad=.02",
        fill=False, lw=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(box2)
    ax.text(0.74, 0.78, "Enriched targets", transform=ax.transAxes,
            ha="center", va="center", fontsize=22, fontweight="bold")
    ax.text(0.74, 0.65, "CDK1   CDK2   CDK9", transform=ax.transAxes,
            ha="center", va="center", fontsize=21)

    # JAK class
    box3 = FancyBboxPatch(
        (0.18, 0.13), 0.64, 0.25,
        boxstyle="round,pad=.02",
        fill=False, lw=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(box3)
    ax.text(0.50, 0.29, "JAK inhibitor class", transform=ax.transAxes,
            ha="center", va="center", fontsize=22, fontweight="bold")
    ax.text(0.50, 0.20, "Not significantly enriched", transform=ax.transAxes,
            ha="center", va="center", fontsize=21)


def panel_d(ax):
    panel_label(ax, "d")
    ax.set_title("Prespecified JAK-pathway audit", fontsize=23, fontweight="bold", pad=14)

    ax.axis("off")

    rows = [
        ("ruxolitinib", "Modest reproducible\ncross-release reversal"),
        ("tofacitinib", "Neutral"),
        ("baricitinib", "No consistent reversal"),
        ("filgotinib", "No consistent reversal"),
    ]
    ys = [0.78, 0.58, 0.38, 0.18]

    for (drug, status), yy in zip(rows, ys):
        ax.text(0.06, yy, drug, transform=ax.transAxes,
                fontsize=21, fontweight="bold", va="center")
        ax.text(
            0.38, yy, status,
            transform=ax.transAxes,
            fontsize=19,
            va="center",
            bbox=dict(boxstyle="round,pad=.3", fc="white", ec="0.55"),
        )

    ax.text(
        0.06, 0.02,
        "Interpretation: heterogeneous individual behaviour;\n"
        "no generalized JAK-inhibitor class reversal claim.",
        transform=ax.transAxes,
        fontsize=17,
        va="bottom",
    )


def panel_e(ax):
    panel_label(ax, "e")
    ax.set_title("Independent human β-like-cell TYK2 perturbation", fontsize=23, fontweight="bold", pad=14)

    labels = ["HLA-I", "Immunoproteasome", "Type-I IFN"]
    vals = np.array([
        LOCK["TYK2"]["HLA_I_reversal_pct"],
        LOCK["TYK2"]["immunoproteasome_reversal_pct"],
        LOCK["TYK2"]["type_I_IFN_reversal_pct"],
    ])
    x = np.arange(3)

    bars = ax.bar(x, vals, width=0.62)
    ax.set_ylim(0, 105)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Reversal of IFNα-induced vector (%)", fontsize=23)

    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=20, fontweight="bold")

    ax.text(
        0.03, 0.08,
        f"Anti-cosine reversal = {LOCK['TYK2']['anti_cosine_min']:.3f}–"
        f"{LOCK['TYK2']['anti_cosine_max']:.3f}\n"
        "Genetic TYK2 loss is mechanistic support, not proof of drug efficacy.",
        transform=ax.transAxes,
        fontsize=17,
        va="bottom",
        bbox=dict(boxstyle="round,pad=.35", fc="white", ec="0.55"),
    )
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="19_V3_FIG3_REBUILT")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    # Metric lock
    (out / "FIG3_METRIC_LOCK.json").write_text(
        json.dumps({
            "metrics": LOCK,
            "claim_policy": {
                "unsupported_numeric_reversal_scores_in_panel_b": False,
                "JAK_class_enrichment_claim": False,
                "TYK2_genetic_loss_equals_drug_efficacy": False,
                "broad_reversal_equals_therapeutic_suitability": False,
            }
        }, indent=2),
        encoding="utf-8",
    )

    plt.rcParams.update({
        "font.size": 23,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 18,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 1.2,
    })

    fig = plt.figure(figsize=(30, 18))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.48, wspace=0.40)

    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])
    axd = fig.add_subplot(gs[1, 0:1])
    axe = fig.add_subplot(gs[1, 1:3])

    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    panel_d(axd)
    panel_e(axe)

    fig.suptitle(
        "Figure 3 | Pharmacological reversal separates broad transcriptomic reversibility from TYK2-dependent interferon tractability",
        fontsize=27, fontweight="bold", y=0.995
    )
    fig.subplots_adjust(top=0.93, bottom=0.07, left=0.07, right=0.97)

    stem = out / "FIG3_V3_REBUILT"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    legend = """Figure 3. Pharmacological reversal separates broad transcriptomic reversibility from TYK2-dependent interferon tractability.
a, LINCS screening funnel. A total of 591,697 Level-5 perturbational signatures were screened; after compound canonicalisation and cross-release eligibility filtering, 1,034 compounds were evaluable in both releases and 243 showed concordant positive reversal.
b, Leading cross-release reversers reported in the analysis. SN-38, camptothecin and WZ-3105 were among the strongest hits. The panel is intentionally rank-based because unsupported numeric connectivity values are not reconstructed.
c, Mechanism-of-action and target enrichment. CDK inhibitors were the dominant enriched class (OR=28.89, q=0.0019), with CDK1, CDK2 and CDK9 significantly enriched at the target level, whereas JAK inhibitors were not enriched as a class.
d, Prespecified JAK-pathway audit. Ruxolitinib showed modest but reproducible cross-release reversal, tofacitinib was neutral, and baricitinib and filgotinib showed no consistent reversal.
e, Independent human beta-like-cell TYK2 perturbation. TYK2 loss reversed 94.4% of the IFNα-induced HLA-I response, 97.8% of the immunoproteasome response and 90.8% of the type-I interferon-response vector; anti-cosine reversal values were 0.996–1.000. Genetic TYK2 loss provides pathway-specific mechanistic support but is not equivalent to pharmacological efficacy.
"""
    (out / "FIG3_LEGEND_DRAFT.txt").write_text(legend, encoding="utf-8")

    (out / "FIG3_FINAL_AUDIT.json").write_text(
        json.dumps({
            "status": "PASS",
            "png": str(stem.with_suffix(".png")),
            "pdf": str(stem.with_suffix(".pdf")),
            "svg": str(stem.with_suffix(".svg")),
            "scientific_policy": (
                "Broad LINCS reversal is separated from pathway-specific TYK2 mechanistic support; "
                "JAK inhibitors are not claimed to be enriched as a class."
            )
        }, indent=2),
        encoding="utf-8",
    )

    print("=" * 118)
    print("FIG3_REBUILD_STATUS=PASS")
    print("LINCS_SIGNATURES=591697")
    print("CROSS_RELEASE_EVALUABLE=1034")
    print("CONCORDANT_REVERSERS=243")
    print("CDK_INHIBITOR_OR=28.89")
    print("CDK_INHIBITOR_Q=0.0019")
    print("TYK2_REVERSAL=94.4|97.8|90.8")
    print(f"PNG={stem.with_suffix('.png')}")
    print(f"PDF={stem.with_suffix('.pdf')}")
    print(f"SVG={stem.with_suffix('.svg')}")
    print("=" * 118)


if __name__ == "__main__":
    main()
