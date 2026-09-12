#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
T1D/AITD V3 — Figure 8 panel G correction
==========================================

This script redraws ONLY panel G. Panels A–F are not recalculated and no values
from A–F are changed.

Why panel G must change
-----------------------
The old panel G overclaimed:
- "Human β-cell disease trajectory" despite cross-sectional AAB data.
- "Unbiased discovery" although the four-gene set is now treated as prespecified/frozen.
- "Independent thyroid validation" although HRA001684 shows inverse association and
  GSE138198 shows no significant directional transfer.
- "250,000 virtual-patient validation" although the current locked dual-engine analysis
  uses 100,000 virtual β-cell states, not synthetic clinical patients.

New panel G message
-------------------
1. Harmonized human β-cell state space (71 donors; no progression claim).
2. Direction-locked dual-engine perturbation (IFNG–HLA-I–IFN-I; 100,000 virtual states).
3. Prespecified frozen FULL4 transportability + explicit de novo rediscovery instability.
4. Frozen thyroid transfer shows context-dependent orientation, not directional validation.
5. Pediatric longitudinal registry establishes clinical thyroid-risk relevance.
6. Integrated evidence framework avoids claiming a single conserved molecular direction.

Outputs
-------
18_V3_FIG8_G_REBUILT/
  FIG8_PANEL_G_V3.png   (600 dpi)
  FIG8_PANEL_G_V3.pdf
  FIG8_PANEL_G_V3.svg
  FIG8_PANEL_G_TEXT.txt
  FIG8_PANEL_G_AUDIT.json

Optional compose mode
---------------------
If --input-figure is supplied, the script also creates a full Figure 8 PNG by
keeping the upper part of the supplied image unchanged and replacing only the
bottom panel-G region.

Example:
python T1D_AITD_V3_FIG8_G_REBUILD.py --root "." --out ".\\18_V3_FIG8_G_REBUILT"

Optional:
python T1D_AITD_V3_FIG8_G_REBUILD.py --root "." --out ".\\18_V3_FIG8_G_REBUILT" `
  --input-figure ".\\FIG8_CURRENT.png" --g-start-frac 0.73
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------
# Locked V3 facts used in the redesigned synthesis panel
# ---------------------------------------------------------------------
LOCK = {
    "beta_reference": {
        "n": 71,
        "control": 38,
        "aab": 19,
        "t1d": 14,
        "claim": "Cross-sectional human β-cell state space; no progression claim."
    },
    "perturbation": {
        "program": "IFNG–HLA-I–IFN-I",
        "virtual_states": 100000,
        "engine_concordance_rho": 0.929,
        "robust_failure_pct": 0.62,
    },
    "full4": {
        "genes": ["DMRTA1", "PNOC", "GTF2H1", "RELL1"],
        "oof_auc": 0.934,
        "mean_bidirectional_loso_auc": 0.935,
        "nested_locked_selection": "0/150 each",
        "interpretation": "Prespecified frozen panel; transportability ≠ de novo rediscovery."
    },
    "thyroid": {
        "hra_full4_auc": 0.071,
        "gse138198_full4_auc": 0.458,
        "interpretation": "Context-dependent thyroid orientation; not directional validation."
    },
    "clinical": {
        "locked_longitudinal_n": 4344,
        "tpoab_evaluable_n": 4160,
        "tgab_evaluable_n": 2772,
        "interpretation": "Baseline thyroid autoantibodies stratify subsequent thyroid outcomes."
    }
}


def panel_label(ax, text):
    ax.text(
        -0.02, 1.03, text,
        transform=ax.transAxes,
        fontsize=26,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def add_box(ax, x, y, w, h, title, lines, title_size=23, body_size=19, lw=1.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=lw,
        fill=False,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)

    ax.text(
        x + w/2, y + h - 0.06,
        title,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=title_size,
        fontweight="bold",
    )

    ax.text(
        x + w/2, y + h*0.49,
        lines,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=body_size,
        linespacing=1.25,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        xycoords=ax.transAxes, textcoords=ax.transAxes,
        arrowprops=dict(arrowstyle="->", lw=1.5),
    )


def build_panel_g(outdir: Path):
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

    fig, ax = plt.subplots(figsize=(30, 8.3))
    ax.set_axis_off()
    panel_label(ax, "G")

    ax.text(
        0.03, 1.035,
        "Integrated evidence framework linking human β-cell states, frozen molecular transport and longitudinal thyroid risk in T1D",
        transform=ax.transAxes,
        fontsize=27,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    # Layout: five evidence blocks + final synthesis box.
    y = 0.20
    h = 0.66
    gap = 0.012
    widths = [0.145, 0.155, 0.155, 0.155, 0.145, 0.185]
    xs = [0.02]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)

    add_box(
        ax, xs[0], y, widths[0], h,
        "1. Human β-cell\nstate space",
        "71 donors\n38 Control | 19 AAB | 14 T1D\n\nCross-sectional states\nNo progression claim",
    )

    add_box(
        ax, xs[1], y, widths[1], h,
        "2. Direction-locked\ndual-engine perturbation",
        "IFNG–HLA-I–IFN-I\nprogram prioritized\n\n100,000 virtual β-cell states\nEngine ρ = 0.929\nRobust failure = 0.62%",
    )

    add_box(
        ax, xs[2], y, widths[2], h,
        "3. Prespecified\nfrozen FULL4",
        "DMRTA1 | PNOC\nGTF2H1 | RELL1\n\nOOF AUC = 0.934\nMean LOSO AUC = 0.935\nDe novo rediscovery: 0/150 each",
    )

    add_box(
        ax, xs[3], y, widths[3], h,
        "4. Frozen thyroid\ntransfer tests",
        "HRA001684:\ninverse FULL4 AUC = 0.071\n\nGSE138198:\nFULL4 AUC = 0.458\n\nContext-dependent orientation",
    )

    add_box(
        ax, xs[4], y, widths[4], h,
        "5. Pediatric\nlongitudinal relevance",
        "T1D Exchange locked N = 4,344\nTPOAb evaluable N = 4,160\nTgAb evaluable N = 2,772\n\nBaseline thyroid antibodies\nstratify subsequent outcomes",
    )

    add_box(
        ax, xs[5], y, widths[5], h,
        "Integrated T1D\nβ-cell–thyroid evidence framework",
        "Within β cells:\nrobust state perturbation and\nfrozen-score transportability\n\nAcross thyroid tissue:\nnon-conserved molecular orientation\n\nClinically:\nprospective thyroid-risk stratification",
        title_size=22,
        body_size=18,
        lw=1.8,
    )

    # Arrows
    for i in range(5):
        arrow(
            ax,
            xs[i] + widths[i],
            y + h/2,
            xs[i+1],
            y + h/2,
        )

    ax.text(
        0.02, 0.055,
        "Claim boundary: the evidence supports an integrated cross-domain framework, not a single conserved causal molecular axis from β cells to thyroid tissue.",
        transform=ax.transAxes,
        fontsize=20,
        va="bottom",
        ha="left",
        fontstyle="italic",
    )

    stem = outdir / "FIG8_PANEL_G_V3"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")

    # Also return an in-memory PNG for optional composition.
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    return stem, buf


def compose_with_existing(input_path: Path, panel_buf, outdir: Path, g_start_frac: float):
    from PIL import Image

    src = Image.open(input_path).convert("RGB")
    W, H = src.size

    y0 = int(round(H * g_start_frac))
    if not (0.55 <= g_start_frac <= 0.90):
        raise ValueError("--g-start-frac should usually be between 0.55 and 0.90")

    panel = Image.open(panel_buf).convert("RGB")
    target_h = H - y0
    target_w = W

    # preserve aspect ratio and center panel in the replacement region
    scale = min(target_w / panel.width, target_h / panel.height)
    new_w = max(1, int(panel.width * scale))
    new_h = max(1, int(panel.height * scale))
    panel = panel.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), "white")
    xoff = (target_w - new_w) // 2
    yoff = (target_h - new_h) // 2
    canvas.paste(panel, (xoff, yoff))

    result = src.copy()
    result.paste(canvas, (0, y0))

    out = outdir / "FIG8_V3_G_CORRECTED_FULL.png"
    result.save(out, dpi=(600, 600))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="18_V3_FIG8_G_REBUILT")
    ap.add_argument("--input-figure", default=None,
                    help="Optional current Figure 8 PNG. If supplied, only the lower G region is replaced.")
    ap.add_argument("--g-start-frac", type=float, default=0.72,
                    help="Vertical fraction where panel G begins in the current Figure 8 image.")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    outdir = root / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    stem, buf = build_panel_g(outdir)

    text = """Figure 8G revised synthesis
1. Human β-cell state space: 71 donors (38 Control, 19 AAB, 14 T1D); cross-sectional, no progression claim.
2. Direction-locked dual-engine perturbation: IFNG–HLA-I–IFN-I; 100,000 virtual β-cell states; engine rho=0.929; robust failure=0.62%.
3. Prespecified frozen FULL4: DMRTA1, PNOC, GTF2H1, RELL1; OOF AUC=0.934; mean bidirectional LOSO AUC=0.935; each locked gene selected 0/150 times in nested rediscovery.
4. Frozen thyroid transfer: HRA001684 inverse association (FULL4 AUC=0.071); GSE138198 no significant directional transfer (FULL4 AUC=0.458).
5. Pediatric longitudinal relevance: locked N=4,344; TPOAb evaluable N=4,160; TgAb evaluable N=2,772; baseline thyroid autoantibodies stratify subsequent thyroid outcomes.
6. Integrated conclusion: strong within-beta-cell transportability, context-dependent thyroid orientation, and longitudinal clinical thyroid-risk relevance.
Claim boundary: no single conserved causal beta-cell-to-thyroid molecular axis is asserted.
"""
    (outdir / "FIG8_PANEL_G_TEXT.txt").write_text(text, encoding="utf-8")

    audit = {
        "status": "PASS",
        "panel": "G",
        "values_locked": LOCK,
        "policy": {
            "aab_progression_claim": False,
            "unbiased_rediscovery_claim": False,
            "thyroid_directional_validation_claim": False,
            "virtual_patient_claim": False,
            "causal_beta_to_thyroid_axis_claim": False,
        },
        "png": str(stem.with_suffix(".png")),
        "pdf": str(stem.with_suffix(".pdf")),
        "svg": str(stem.with_suffix(".svg")),
    }

    full = None
    if args.input_figure:
        inp = Path(args.input_figure)
        if not inp.is_absolute():
            inp = root / inp
        if not inp.exists():
            raise FileNotFoundError(inp)
        full = compose_with_existing(inp, buf, outdir, args.g_start_frac)
        audit["composed_full_figure"] = str(full)

    (outdir / "FIG8_PANEL_G_AUDIT.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 118)
    print("FIG8_G_REBUILD_STATUS=PASS")
    print(f"PANEL_G_PNG={stem.with_suffix('.png')}")
    print(f"PANEL_G_PDF={stem.with_suffix('.pdf')}")
    print(f"PANEL_G_SVG={stem.with_suffix('.svg')}")
    if full:
        print(f"FULL_FIG8_PNG={full}")
    print("=" * 118)


if __name__ == "__main__":
    main()
