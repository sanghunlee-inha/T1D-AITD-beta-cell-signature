#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

METRICS = {
    "beta_reference": {"n_total":71,"control":38,"aab":19,"t1d":14,"full4_mean_bidirectional_loso_auc":0.935185},
    "HRA001684": {
        "n_total":66,"ht":16,"non_ht":50,
        "FULL4":{"auc":0.07125,"ci_low":0.017,"ci_high":0.144,"p_one":1.000,"p_two":1e-5},
        "CORE3":{"auc":0.02375,"ci_low":0.000,"ci_high":0.066,"p_one":1.000,"p_two":1e-5},
        "gene_audit":{
            "PNOC":{"log2fc":4.86,"directed_auc":0.000},
            "DMRTA1":{"directed_auc":0.844},
            "GTF2H1":{"status":"did not support beta-cell orientation"},
            "RELL1":{"status":"did not support beta-cell orientation"}
        }
    },
    "GSE138198": {
        "ptc_with_ht":8,"ptc_without_ht":6,
        "FULL4":{"auc":0.458333,"ci_low":0.167,"ci_high":0.771,"p_one":0.623},
        "CORE3":{"auc":0.416667,"ci_low":0.125,"ci_high":0.729,"p_one":0.714}
    }
}

def lab(ax,s):
    ax.text(-0.14,1.08,s,transform=ax.transAxes,fontsize=26,fontweight="bold",va="top")

def panel_a(ax):
    lab(ax,"a"); ax.axis("off")
    ax.set_title("Frozen cross-tissue transfer design",fontsize=23,fontweight="bold",pad=14)
    box=dict(boxstyle="round,pad=.5",fc="white",ec="black",lw=1.4)
    arrow=dict(arrowstyle="->",lw=1.5)
    ax.text(.04,.67,"Beta-cell reference\n71 donors\n38 Control | 19 AAB | 14 T1D\nFULL4 frozen",
            transform=ax.transAxes,fontsize=20,va="center",bbox=box)
    ax.text(.55,.72,"HRA001684 thyroid\nHT n=16 | non-HT n=50\nFrozen-score test",
            transform=ax.transAxes,fontsize=20,va="center",bbox=box)
    ax.text(.55,.30,"GSE138198 thyroid\nPTC+HT n=8 | PTC−HT n=6\nFrozen-score test",
            transform=ax.transAxes,fontsize=20,va="center",bbox=box)
    ax.annotate("",xy=(.53,.72),xytext=(.39,.67),xycoords=ax.transAxes,textcoords=ax.transAxes,arrowprops=arrow)
    ax.annotate("",xy=(.53,.32),xytext=(.39,.63),xycoords=ax.transAxes,textcoords=ax.transAxes,arrowprops=arrow)
    ax.text(.04,.05,"Target-tissue refit = NO | coefficient re-estimation = NO | AUC flip / direction reversal = NO",
            transform=ax.transAxes,fontsize=18,va="bottom")

def bar_auc(ax,title,vals,los,his,labels,footer=None):
    ax.set_title(title,fontsize=23,fontweight="bold",pad=14)
    x=np.arange(len(vals)); bars=ax.bar(x,vals,width=.58)
    ax.axhline(.5,ls="--",lw=1.2); ax.set_ylim(0,1)
    ax.set_xticks(x,labels); ax.set_ylabel("Frozen-score ROC AUC",fontsize=23)
    for i,(v,lo,hi) in enumerate(zip(vals,los,his)):
        ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt="none",capsize=6,lw=2)
        ax.text(i,min(.95,hi+.08),f"{v:.3f}\n95% CI {lo:.3f}–{hi:.3f}",
                ha="center",va="bottom",fontsize=18,fontweight="bold")
    if footer:
        ax.text(.03,.05,footer,transform=ax.transAxes,fontsize=17,va="bottom")
    ax.spines[["top","right"]].set_visible(False)

def panel_b(ax):
    lab(ax,"b")
    h=METRICS["HRA001684"]
    bar_auc(ax,"HRA001684 frozen-score association",
            [h["FULL4"]["auc"],h["CORE3"]["auc"]],
            [h["FULL4"]["ci_low"],h["CORE3"]["ci_low"]],
            [h["FULL4"]["ci_high"],h["CORE3"]["ci_high"]],
            ["FULL4\n(primary)","CORE3\n(post hoc)"],
            "Strong inverse association relative to the prespecified beta-cell orientation.")

def panel_c(ax):
    lab(ax,"c"); ax.axis("off")
    ax.set_title("HRA001684 directionality audit",fontsize=23,fontweight="bold",pad=14)
    ax.text(.06,.72,"FULL4",transform=ax.transAxes,fontsize=23,fontweight="bold")
    ax.text(.28,.72,"Prespecified-direction P = 1.000\nTwo-sided P = 1.0×10⁻⁵",
            transform=ax.transAxes,fontsize=20,va="top")
    ax.text(.06,.42,"CORE3",transform=ax.transAxes,fontsize=23,fontweight="bold")
    ax.text(.28,.42,"Prespecified-direction P = 1.000\nTwo-sided P = 1.0×10⁻⁵",
            transform=ax.transAxes,fontsize=20,va="top")
    ax.text(.06,.08,"Interpretation: highly significant inverse discrimination,\nnot successful directional transfer.",
            transform=ax.transAxes,fontsize=21,va="bottom",
            bbox=dict(boxstyle="round,pad=.45",fc="white",ec=".4"))

def panel_d(ax):
    lab(ax,"d"); ax.axis("off")
    ax.set_title("Gene-level orientation audit in HRA001684",fontsize=23,fontweight="bold",pad=14)
    items=[
        ("PNOC","log₂FC(HT−non-HT)=+4.86\nbeta-direction-aligned AUC=0.000\nDominant inversion driver"),
        ("DMRTA1","directed AUC=0.844\nDirectionally concordant"),
        ("GTF2H1","Did not support\nbeta-cell orientation"),
        ("RELL1","Did not support\nbeta-cell orientation"),
    ]
    ys=[.76,.52,.29,.12]
    for (g,t),y in zip(items,ys):
        ax.text(.06,y,g,transform=ax.transAxes,fontsize=22,fontweight="bold",va="center")
        ax.text(.33,y,t,transform=ax.transAxes,fontsize=18,va="center",
                bbox=dict(boxstyle="round,pad=.28",fc="white",ec=".65"))
    ax.text(.06,.01,"The HRA inversion is gene-specific, not a uniform reversal of all four genes.",
            transform=ax.transAxes,fontsize=18,va="bottom")

def panel_e(ax):
    lab(ax,"e")
    g=METRICS["GSE138198"]
    bar_auc(ax,"GSE138198 frozen-score transfer",
            [g["FULL4"]["auc"],g["CORE3"]["auc"]],
            [g["FULL4"]["ci_low"],g["CORE3"]["ci_low"]],
            [g["FULL4"]["ci_high"],g["CORE3"]["ci_high"]],
            ["FULL4\n(primary)","CORE3\n(post hoc)"],
            "PTC+HT n=8 | PTC−HT n=6\nNo significant directional transfer.")
    ax.text(.5,.93,f"FULL4 P={g['FULL4']['p_one']:.3f} | CORE3 P={g['CORE3']['p_one']:.3f}",
            transform=ax.transAxes,ha="center",fontsize=17)

def panel_f(ax):
    lab(ax,"f")
    ax.set_title("Cross-context FULL4 transport landscape",fontsize=23,fontweight="bold",pad=14)
    vals=[METRICS["beta_reference"]["full4_mean_bidirectional_loso_auc"],
          METRICS["HRA001684"]["FULL4"]["auc"],
          METRICS["GSE138198"]["FULL4"]["auc"]]
    labels=["β-cell\nmean LOSO","HRA001684\nHT vs non-HT","GSE138198\nPTC+HT vs PTC−HT"]
    x=np.arange(3); bars=ax.bar(x,vals,width=.58)
    ax.axhline(.5,ls="--",lw=1.2); ax.set_ylim(0,1)
    ax.set_xticks(x,labels); ax.set_ylabel("Observed ROC AUC\n(no direction flipping)",fontsize=23)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,v+.025,f"{v:.3f}",ha="center",fontsize=21,fontweight="bold")
    ax.text(.03,.92,"β-cell: transport retained\nHRA: inverse association\nGSE138198: no directional transfer",
            transform=ax.transAxes,fontsize=17,va="top",
            bbox=dict(boxstyle="round,pad=.35",fc="white",ec=".5"))
    ax.spines[["top","right"]].set_visible(False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="17_V3_FIG6_REBUILT")
    args=ap.parse_args()
    root=Path(args.root).resolve(); out=root/args.out; out.mkdir(parents=True,exist_ok=True)

    required=[
        root/"09_V3_GSE138198_FROZEN_VALIDATION",
        root/"10_V3_HRA001684_FROZEN_VALIDATION",
        root/"04_V3_PRIMARY71_LOCKED_PANEL",
    ]
    miss=[str(p) for p in required if not p.exists()]
    if miss: raise FileNotFoundError("Missing required V3 folders:\n"+"\n".join(miss))

    (out/"FIG6_METRIC_LOCK.json").write_text(json.dumps({
        "metrics":METRICS,
        "policy":{
            "target_tissue_refit":False,
            "coefficient_reestimation":False,
            "auc_flip":False,
            "post_hoc_direction_reversal":False,
            "CORE3_status":"POST_HOC_SENSITIVITY_ONLY",
            "HRA_interpretation":"inverse association, not directional validation",
            "GSE138198_interpretation":"no significant directional transfer"
        }
    },indent=2),encoding="utf-8")

    plt.rcParams.update({
        "font.size":23,"axes.titlesize":23,"axes.labelsize":23,
        "xtick.labelsize":18,"ytick.labelsize":18,"legend.fontsize":18,
        "pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":1.2
    })

    fig=plt.figure(figsize=(30,22))
    gs=fig.add_gridspec(3,2,hspace=.52,wspace=.38)
    axs=[fig.add_subplot(gs[i,j]) for i in range(3) for j in range(2)]
    panel_a(axs[0]); panel_b(axs[1]); panel_c(axs[2]); panel_d(axs[3]); panel_e(axs[4]); panel_f(axs[5])

    fig.suptitle("Figure 6 | Frozen cross-tissue testing reveals non-conserved and context-dependent thyroid disease orientation",
                 fontsize=27,fontweight="bold",y=.995)
    fig.subplots_adjust(top=.94,bottom=.06,left=.08,right=.96)

    stem=out/"FIG6_V3_REBUILT"
    fig.savefig(stem.with_suffix(".png"),dpi=600,bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"),bbox_inches="tight")
    plt.close(fig)

    legend = """Figure 6. Frozen cross-tissue testing reveals non-conserved and context-dependent thyroid disease orientation.
a, Frozen-transfer design. The beta-cell-derived FULL4 score was carried unchanged into HRA001684 and GSE138198 without target-tissue refitting, coefficient re-estimation, AUC flipping or post hoc direction reversal.
b, HRA001684 frozen-score performance. FULL4 showed AUC=0.071 (95% CI 0.017–0.144), while post hoc CORE3 showed AUC=0.024 (95% CI 0.000–0.066), indicating strong inverse rather than successful directional transfer.
c, HRA001684 permutation audit. For both FULL4 and CORE3, the prespecified beta-cell direction was unsupported (one-sided P=1.000), whereas two-sided deviation from chance was highly significant (P=1.0×10^-5), confirming inverse discrimination.
d, Gene-level orientation audit in HRA001684. PNOC was the dominant inversion driver (reported log2FC HT vs non-HT=4.86; beta-direction-aligned thyroid AUC=0.000), whereas DMRTA1 retained concordant directionality (directed AUC=0.844); GTF2H1 and RELL1 did not support the beta-cell orientation.
e, Independent GSE138198 frozen transfer. FULL4 was non-significant (AUC=0.458, 95% CI 0.167–0.771; P=0.623) and CORE3 was likewise non-significant (AUC=0.417, 95% CI 0.125–0.729; P=0.714).
f, Cross-context FULL4 landscape without direction flipping, contrasting retained beta-cell source transportability with inverse association in HRA001684 and absent directional transfer in GSE138198.
"""
    (out/"FIG6_LEGEND_DRAFT.txt").write_text(legend,encoding="utf-8")

    (out/"FIG6_FINAL_AUDIT.json").write_text(json.dumps({
        "status":"PASS","png":str(stem.with_suffix(".png")),
        "pdf":str(stem.with_suffix(".pdf")),"svg":str(stem.with_suffix(".svg")),
        "claim_policy":"Frozen cross-tissue transfer only; no target-tissue retraining or direction flipping."
    },indent=2),encoding="utf-8")

    print("="*118)
    print("FIG6_REBUILD_STATUS=PASS")
    print("HRA001684=HT16_nonHT50")
    print("GSE138198=PTC_WITH_HT8_PTC_WITHOUT_HT6")
    print(f"PNG={stem.with_suffix('.png')}")
    print(f"PDF={stem.with_suffix('.pdf')}")
    print(f"SVG={stem.with_suffix('.svg')}")
    print("="*118)

if __name__=="__main__":
    main()
