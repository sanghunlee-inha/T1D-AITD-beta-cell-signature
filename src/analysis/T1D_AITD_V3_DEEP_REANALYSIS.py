#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
T1D–AITD V3 DEEP REANALYSIS
===========================

Publication-grade reanalysis designed to address:
1) genome-wide feature-selection optimism,
2) source/batch confounding,
3) repeated-CV pseudoreplication,
4) target-cohort refitting,
5) small external-cohort fragility,
6) cell-composition confounding,
7) target-cell localization,
8) full-pipeline null calibration,
9) reproducibility / provenance / resume.

NO POST-HOC DIRECTION FLIPPING.
NO TARGET-LABEL-GUIDED FEATURE SELECTION.
NO CELL-LEVEL PSEUDOREPLICATION FOR scRNA CLAIMS.

The script is intentionally conservative. It stops rather than silently guessing
column meanings or file identities.

Python 3.11 recommended.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Dict, Tuple, List

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from joblib import Parallel, delayed

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score, brier_score_loss,
    balanced_accuracy_score
)
from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold, GroupKFold
)
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 20260912
LOCKED_GENES = ["DMRTA1", "PNOC", "GTF2H1", "RELL1"]
DEFAULT_ROOT = Path.home() / "Desktop" / "26.09.11 소아당뇨 ADDS"
DEFAULT_OUTNAME = "T1D_AITD_V3_DEEP_REANALYSIS_RESULTS"

# Descriptive cell-composition marker modules only.
# These are NOT used for feature selection.
MARKER_MODULES = {
    "T_CELL": ["CD3D","CD3E","TRBC1","TRBC2"],
    "B_CELL": ["MS4A1","CD79A","CD37","CD74"],
    "PLASMA": ["MZB1","JCHAIN","SDC1","IGHG1"],
    "MYELOID": ["LST1","TYROBP","FCER1G","CTSS"],
    "ENDOTHELIAL": ["PECAM1","VWF","KDR","EMCN"],
    "FIBROBLAST": ["COL1A1","COL1A2","DCN","COL3A1"],
    "THYROCYTE": ["TG","TPO","SLC5A5","KRT8","KRT18"],
}

plt.rcParams.update({
    "font.size": 23,
    "axes.titlesize": 23,
    "axes.labelsize": 26,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 17,
    "figure.titlesize": 24,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ---------------------------------------------------------------------
# LOGGING / HASH / SERIALIZATION
# ---------------------------------------------------------------------
def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def log(msg: str, logfile: Optional[Path] = None):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

def sha256_file(path: Path, chunk=1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def savefig(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def dump_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
def load_config(path: Optional[str]):
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))

def cfg_get(cfg, section, key, default=None):
    return cfg.get(section, {}).get(key, default)

# ---------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------
def read_table(path: Path):
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(path)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path)
    try:
        return pd.read_csv(path, sep="\t")
    except Exception:
        return pd.read_csv(path, sep=None, engine="python")

def normalize_symbol(x):
    s = str(x).strip().upper()
    # Remove Ensembl version only if symbol-like input is not present.
    if s.startswith("ENSG") and "." in s:
        s = s.split(".")[0]
    return s

def normalize_symbols(xs):
    return [normalize_symbol(x) for x in xs]

def detect_col(df: pd.DataFrame, candidates: Sequence[str], required=True):
    norm = {re.sub(r"[^a-z0-9]+", "", str(c).lower()): c for c in df.columns}
    for cand in candidates:
        k = re.sub(r"[^a-z0-9]+", "", cand.lower())
        if k in norm:
            return norm[k]
    hits = []
    for c in df.columns:
        cc = re.sub(r"[^a-z0-9]+", "", str(c).lower())
        for cand in candidates:
            k = re.sub(r"[^a-z0-9]+", "", cand.lower())
            if len(k) >= 4 and k in cc:
                hits.append(c)
    hits = list(dict.fromkeys(hits))
    if len(hits) == 1:
        return hits[0]
    if required:
        raise ValueError(f"Ambiguous/missing required column; candidates={candidates}; columns={list(df.columns)[:60]}; hits={hits}")
    return None

def orient_expression(raw: pd.DataFrame, sample_ids: Sequence[str], explicit_gene_col=None):
    sample_ids = set(map(str, sample_ids))
    if explicit_gene_col and explicit_gene_col in raw.columns:
        x = raw.set_index(explicit_gene_col)
    else:
        first = raw.columns[0]
        if raw[first].dtype == object and raw[first].nunique(dropna=False) > 0.75*len(raw):
            x = raw.set_index(first)
        else:
            x = raw.copy()
    x.index = x.index.astype(str)
    x.columns = x.columns.astype(str)
    col_overlap = len(sample_ids & set(x.columns))
    row_overlap = len(sample_ids & set(x.index))
    if col_overlap >= max(3, row_overlap):
        gxs = x
    elif row_overlap >= 3:
        gxs = x.T
    else:
        raise ValueError(f"Could not orient expression matrix. sample overlap columns={col_overlap}, rows={row_overlap}")
    gxs.index = normalize_symbols(gxs.index)
    gxs = gxs.apply(pd.to_numeric, errors="coerce")
    gxs = gxs.groupby(level=0).mean()
    return gxs

def map_beta_stage(v):
    s = re.sub(r"[^a-z0-9+]+", " ", str(v).strip().lower())
    if any(k in s for k in ["autoantibody", "aab", "stage 1", "stage1"]):
        return "AAB"
    if any(k in s for k in ["control","ctrl","healthy","non diabetic","nondiabetic","normal"]):
        return "CONTROL"
    if any(k in s for k in ["type 1 diabetes","type1diabetes","t1d","diabetes"]):
        return "T1D"
    if str(v).strip() == "0": return "CONTROL"
    if str(v).strip() == "1": return "AAB"
    if str(v).strip() == "2": return "T1D"
    return np.nan

def map_ht(v):
    s0 = str(v).strip().lower()
    s = re.sub(r"[^a-z0-9+]+", " ", s0)
    if any(k in s for k in ["non ht","non hashimoto","nonhashimoto","control","healthy","normal","negative"]):
        return 0
    if any(k in s for k in ["hashimoto","autoimmune thyroiditis","ht case","aitd"]):
        return 1
    if s0 in {"1","case","positive"}: return 1
    if s0 in {"0","control","negative"}: return 0
    return np.nan

# ---------------------------------------------------------------------
# PREFLIGHT / FILE SCAN
# ---------------------------------------------------------------------
def scan_files(root: Path):
    pats = ["*.csv","*.tsv","*.txt","*.parquet","*.xlsx","*.csv.gz","*.tsv.gz","*.h5ad","*.h5","*.mtx","*.rds","*.rda"]
    rows = []
    for pat in pats:
        for p in root.rglob(pat):
            n = p.name.lower()
            rows.append({
                "path": str(p),
                "size_mb": round(p.stat().st_size/1024**2,3),
                "beta_hint": sum(k in n for k in ["beta","hpap","pank","273597","islet"]),
                "hra_hint": sum(k in n for k in ["hra001684","hashimoto","thyroid"]),
                "gse138198_hint": sum(k in n for k in ["gse138198","138198"]),
                "scrna_hint": sum(k in n for k in ["scrna","singlecell","single_cell","h5ad"]),
                "meta_hint": sum(k in n for k in ["meta","annot","phenotype","clinical","sample"]),
            })
    return pd.DataFrame(rows).drop_duplicates("path") if rows else pd.DataFrame()

# ---------------------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------------------
def load_beta(expr_path: Path, meta_path: Path, cfg: dict):
    meta = read_table(meta_path).copy()
    mcfg = cfg.get("beta", {})
    sample_col = mcfg.get("sample_col") or detect_col(meta, ["sample_id","sample","gsm","library_id","id"])
    donor_col = mcfg.get("donor_col") or detect_col(meta, ["donor_id","donor","subject_id","subject","participant_id"], required=False) or sample_col
    stage_col = mcfg.get("stage_col") or detect_col(meta, ["stage","disease_status","disease","group","condition","diagnosis","phenotype"])
    source_col = mcfg.get("source_col") or detect_col(meta, ["source","study","dataset","cohort","batch"], required=False)

    meta[sample_col] = meta[sample_col].astype(str)
    meta[donor_col] = meta[donor_col].astype(str)
    meta["stage"] = meta[stage_col].map(map_beta_stage)
    meta = meta[meta["stage"].notna()].copy()
    meta["stage_num"] = meta["stage"].map({"CONTROL":0,"AAB":1,"T1D":2}).astype(int)
    if not source_col:
        meta["source"] = "SOURCE1"
        source_col = "source"

    raw = read_table(expr_path)
    gxs = orient_expression(raw, meta[sample_col].astype(str), mcfg.get("gene_col"))
    keep = [s for s in meta[sample_col] if s in gxs.columns]
    if len(keep) < 20:
        raise ValueError(f"beta matched samples too small: {len(keep)}")
    gxs = gxs.loc[:, keep]
    m = meta.set_index(sample_col).loc[keep]

    # donor aggregation
    donor_expr = {}
    donor_rows = []
    for d, sub in m.groupby(donor_col, sort=False):
        ss = sub.index.tolist()
        donor_expr[str(d)] = gxs[ss].mean(axis=1)
        row = sub.iloc[0]
        donor_rows.append({
            "donor_id": str(d),
            "stage": row["stage"],
            "stage_num": int(row["stage_num"]),
            "source": str(row[source_col]),
            "n_source_samples": len(ss),
        })
    X = pd.DataFrame(donor_expr).T
    md = pd.DataFrame(donor_rows).set_index("donor_id").loc[X.index]

    # QC independent of labels
    X = X.loc[:, X.notna().mean(axis=0) >= 0.80]
    X = X.loc[:, X.var(axis=0, skipna=True) > 1e-10]
    X = X.apply(lambda c: c.fillna(c.median()), axis=0)
    return X, md

def load_external(expr_path: Path, meta_path: Path, cfg: dict, section: str):
    meta = read_table(meta_path).copy()
    sec = cfg.get(section, {})
    sample_col = sec.get("sample_col") or detect_col(meta, ["sample_id","sample","gsm","library_id","run","id"])
    label_col = sec.get("label_col") or detect_col(meta, ["hashimoto","disease_status","disease","group","condition","diagnosis","phenotype","case_control"])
    meta[sample_col] = meta[sample_col].astype(str)
    meta["y"] = meta[label_col].map(map_ht)
    meta = meta[meta["y"].notna()].copy()
    meta["y"] = meta["y"].astype(int)

    raw = read_table(expr_path)
    gxs = orient_expression(raw, meta[sample_col].astype(str), sec.get("gene_col"))
    missing = [g for g in LOCKED_GENES if g not in gxs.index]
    if missing:
        raise ValueError(f"{section} missing locked genes {missing}")
    keep = [s for s in meta[sample_col] if s in gxs.columns]
    if len(keep) < 10:
        raise ValueError(f"{section} matched samples too small: {len(keep)}")
    X = gxs.loc[:, keep].T
    md = meta.set_index(sample_col).loc[keep]
    return X, md

# ---------------------------------------------------------------------
# BASIC STATS
# ---------------------------------------------------------------------
def hedges_g(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a)<2 or len(b)<2:
        return np.nan
    s2 = ((len(a)-1)*np.var(a,ddof=1)+(len(b)-1)*np.var(b,ddof=1))/(len(a)+len(b)-2)
    if s2 <= 0:
        return 0.0
    d = (np.mean(a)-np.mean(b))/np.sqrt(s2)
    J = 1 - 3/(4*(len(a)+len(b))-9)
    return d*J

def hedges_vector(X, stage):
    y = np.asarray(stage)
    i1 = y=="T1D"
    i0 = y=="CONTROL"
    return np.array([hedges_g(X.iloc[i1,j], X.iloc[i0,j]) for j in range(X.shape[1])])

def spearman_stage_vector(X, stage_num):
    yr = stats.rankdata(np.asarray(stage_num,float))
    yr = yr - yr.mean()
    A = X.rank(axis=0, method="average").to_numpy(float)
    A -= np.nanmean(A,axis=0)
    num = np.nansum(A*yr[:,None],axis=0)
    den = np.sqrt(np.nansum(A*A,axis=0)*np.sum(yr*yr))
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)

def lodo_sign_consistency(X, stage):
    y = np.asarray(stage)
    use = np.isin(y,["T1D","CONTROL"])
    Xv = X.to_numpy(float)[use]
    yv = y[use]
    i1 = np.where(yv=="T1D")[0]
    i0 = np.where(yv=="CONTROL")[0]
    full = Xv[i1].mean(0)-Xv[i0].mean(0)
    fs = np.sign(full)
    ok = []
    for i in range(len(Xv)):
        j1 = i1[i1!=i] if yv[i]=="T1D" else i1
        j0 = i0[i0!=i] if yv[i]=="CONTROL" else i0
        if len(j1)<2 or len(j0)<2:
            continue
        d = Xv[j1].mean(0)-Xv[j0].mean(0)
        ok.append(np.sign(d)==fs)
    return np.mean(np.vstack(ok),axis=0) if ok else np.zeros(X.shape[1])

def pct_rank(x, high=True):
    x = np.asarray(x,float)
    good = np.isfinite(x)
    y = x.copy()
    if not good.any():
        return np.zeros_like(y)
    y[~good] = np.nanmin(y[good])-1 if high else np.nanmax(y[good])+1
    r = stats.rankdata(y)
    p = (r-1)/max(1,len(y)-1)
    return p if high else 1-p

def auc_safe(y,s):
    y=np.asarray(y,int); s=np.asarray(s,float)
    if len(np.unique(y))<2: return np.nan
    return roc_auc_score(y,s)

# ---------------------------------------------------------------------
# CONFOUNDING AUDIT
# ---------------------------------------------------------------------
def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    if n == 0: return np.nan
    r,k = table.shape
    return np.sqrt((chi2/n)/max(1,min(k-1,r-1)))

def confounding_audit(X: pd.DataFrame, md: pd.DataFrame, out: Path):
    rows=[]
    tab = pd.crosstab(md["source"], md["stage"])
    tab.to_csv(out/"01_SOURCE_BY_STAGE.csv")
    try:
        cv = cramers_v(tab.values)
        p = stats.chi2_contingency(tab.values)[1]
    except Exception:
        cv,p=np.nan,np.nan
    rows.append({"metric":"source_stage_cramers_v","value":cv})
    rows.append({"metric":"source_stage_chi2_p","value":p})

    # Can source alone classify T1D vs control?
    bm = md["stage"].isin(["T1D","CONTROL"])
    if bm.sum() >= 20 and md.loc[bm,"source"].nunique()>1:
        D = pd.get_dummies(md.loc[bm,"source"], drop_first=False).to_numpy(float)
        y = (md.loc[bm,"stage"]=="T1D").astype(int).to_numpy()
        skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof=np.zeros(len(y))
        for tr,te in skf.split(D,y):
            clf=LogisticRegression(max_iter=2000,solver="liblinear")
            clf.fit(D[tr],y[tr]); oof[te]=clf.predict_proba(D[te])[:,1]
        rows.append({"metric":"source_only_t1d_auc","value":auc_safe(y,oof)})
    else:
        rows.append({"metric":"source_only_t1d_auc","value":np.nan})

    # PCA/source association is descriptive
    nfeat=min(2000,X.shape[1])
    v=X.var().sort_values(ascending=False).head(nfeat).index
    Z=StandardScaler().fit_transform(X[v])
    ncomp=min(10, len(X)-1, nfeat)
    if ncomp>=2:
        pcs=PCA(n_components=ncomp,random_state=SEED).fit_transform(Z)
        pcdf=pd.DataFrame(pcs,index=X.index,columns=[f"PC{i+1}" for i in range(ncomp)])
        pcdf=pcdf.join(md[["stage","source"]])
        pcdf.to_csv(out/"01_PCA_DONOR_SCORES.csv")
        fig,ax=plt.subplots(figsize=(10,8))
        for src,sub in pcdf.groupby("source"):
            ax.scatter(sub.PC1,sub.PC2,label=str(src),s=65,alpha=.8)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Beta-cell PCA by source")
        ax.legend()
        savefig(fig,out/"FIGURES"/"V3_FigS1_PCA_source")
    pd.DataFrame(rows).to_csv(out/"01_CONFOUNDING_AUDIT.csv",index=False)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------
# TRAIN-ONLY SOURCE ADJUSTMENT
# ---------------------------------------------------------------------
def source_design(md_train, md_apply=None):
    srcs=sorted(pd.unique(md_train["source"].astype(str)))
    ref=srcs[0]
    md = md_train if md_apply is None else md_apply
    cols=[np.ones(len(md))]
    names=["Intercept"]
    for s in srcs[1:]:
        cols.append((md["source"].astype(str).values==s).astype(float))
        names.append(f"source={s}")
    return np.column_stack(cols), names, srcs

def residualize_train_apply(Xtr, mdtr, Xap=None, mdap=None):
    Dtr,_,srcs=source_design(mdtr)
    B,*_=np.linalg.lstsq(Dtr,Xtr.to_numpy(float),rcond=None)
    Rtr=Xtr.to_numpy(float)-Dtr@B
    Rtr=pd.DataFrame(Rtr,index=Xtr.index,columns=Xtr.columns)
    if Xap is None:
        return Rtr,None
    # unseen source in test cannot be adjusted; leave as intercept-only with zero dummies
    Dap=np.ones((len(mdap),1+max(0,len(srcs)-1)))
    for j,s in enumerate(srcs[1:],start=1):
        Dap[:,j]=(mdap["source"].astype(str).values==s).astype(float)
    Rap=Xap.to_numpy(float)-Dap@B
    return Rtr,pd.DataFrame(Rap,index=Xap.index,columns=Xap.columns)

# ---------------------------------------------------------------------
# FOLD DISCOVERY
# ---------------------------------------------------------------------
def enet_select_once(X,y,C,l1,seed):
    rng=np.random.default_rng(seed)
    ids=[]
    for cls in [0,1]:
        q=np.where(y==cls)[0]
        ids.extend(rng.choice(q,len(q),replace=True))
    ids=np.asarray(ids)
    sc=StandardScaler()
    Z=sc.fit_transform(X[ids])
    m=LogisticRegression(
        penalty="elasticnet",solver="saga",C=C,l1_ratio=l1,
        max_iter=6000,random_state=seed
    )
    m.fit(Z,y[ids])
    return (np.abs(m.coef_.ravel())>1e-8).astype(float), m.coef_.ravel()

def discover_train_only(Xtr,mdtr,Xte,mdte,n_candidates,n_boot,workers,seed):
    # label-independent QC inside train only
    keep=(Xtr.notna().mean(0)>=.80)&(Xtr.var(0)>1e-10)
    genes=Xtr.columns[keep]
    Xtr=Xtr[genes].apply(lambda c:c.fillna(c.median()),axis=0)
    Xte=Xte[genes].copy()
    for c in genes:
        Xte[c]=Xte[c].fillna(Xtr[c].median())

    Rtr,Rte=residualize_train_apply(Xtr,mdtr,Xte,mdte)

    g=hedges_vector(Rtr,mdtr["stage"].values)
    rho=spearman_stage_vector(Rtr,mdtr["stage_num"].values)
    lodo=lodo_sign_consistency(Rtr,mdtr["stage"].values)
    base=(pct_rank(np.abs(g))+pct_rank(np.abs(rho))+pct_rank(lodo))/3

    stable=np.where(lodo>=.80)[0]
    if len(stable)<40:
        stable=np.arange(len(genes))
    pool=stable[np.argsort(base[stable])[::-1][:min(n_candidates,len(stable))]]
    cgenes=genes[pool].tolist()

    bm=mdtr["stage"].isin(["T1D","CONTROL"]).values
    y=(mdtr.loc[bm,"stage"]=="T1D").astype(int).to_numpy()
    Xc=Rtr.loc[bm,cgenes].to_numpy(float)

    # inner model tuning
    try:
        sc=StandardScaler()
        Z=sc.fit_transform(Xc)
        cv=LogisticRegressionCV(
            Cs=np.logspace(-2,1,7),cv=3,penalty="elasticnet",solver="saga",
            l1_ratios=[.1,.5,.9],scoring="roc_auc",max_iter=6000,
            n_jobs=1,random_state=seed
        ).fit(Z,y)
        C=float(np.ravel(cv.C_)[0])
        l1=float(np.ravel(getattr(cv,"l1_ratio_",[.5]))[0])
    except Exception:
        C,l1=.5,.5

    res=Parallel(n_jobs=workers,prefer="processes")(
        delayed(enet_select_once)(Xc,y,C,l1,seed+10000+i) for i in range(n_boot)
    )
    sel=np.mean(np.vstack([r[0] for r in res]),axis=0)
    coef_abs=np.mean(np.abs(np.vstack([r[1] for r in res])),axis=0)
    final=.50*pct_rank(sel)+.25*pct_rank(coef_abs)+.25*pct_rank(base[pool])
    pick=np.argsort(final)[::-1][:4]
    chosen=[cgenes[i] for i in pick]

    # Fit final model using only training binary donors
    Xfit=Rtr.loc[bm,chosen]
    sc2=StandardScaler().fit(Xfit)
    clf=LogisticRegression(penalty="l2",C=1,solver="liblinear",max_iter=3000,random_state=seed)
    clf.fit(sc2.transform(Xfit),y)

    tmask=mdte["stage"].isin(["T1D","CONTROL"]).values
    yte=(mdte.loc[tmask,"stage"]=="T1D").astype(int).to_numpy()
    p=clf.predict_proba(sc2.transform(Rte.loc[tmask,chosen]))[:,1]

    test_ids=mdte.index[tmask].astype(str).tolist()

    details=pd.DataFrame({
        "gene":cgenes,
        "selection_frequency":sel,
        "mean_abs_bootstrap_coef":coef_abs,
        "base_rank_score":base[pool],
        "final_rank_score":final,
        "selected_final4":[g in chosen for g in cgenes],
    }).sort_values("final_rank_score",ascending=False)

    genome=pd.DataFrame({
        "gene":genes,"hedges_g":g,"stage_spearman":rho,
        "lodo_sign_consistency":lodo,"base_rank_score":base
    }).sort_values("base_rank_score",ascending=False)

    return {
        "chosen":chosen, "yte":yte, "pte":p, "test_ids":test_ids,
        "details":details, "genome":genome,
        "auc":auc_safe(yte,p),
        "ap":average_precision_score(yte,p) if len(np.unique(yte))==2 else np.nan,
    }

def aggregate_oof_predictions(pred_long: pd.DataFrame):
    # Repeats are not independent observations; aggregate per donor first.
    q=pred_long.groupby("donor_id",as_index=False).agg(
        y=("y","first"),
        p_mean=("p","mean"),
        p_median=("p","median"),
        n_predictions=("p","size")
    )
    return q

def donor_boot_ci(y,s,n=10000,seed=SEED):
    rng=np.random.default_rng(seed)
    y=np.asarray(y,int); s=np.asarray(s,float)
    i0=np.where(y==0)[0]; i1=np.where(y==1)[0]
    vals=[]
    for _ in range(n):
        ix=np.r_[rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)]
        vals.append(roc_auc_score(y[ix],s[ix]))
    return np.asarray(vals)

def run_nested(X,md,out,repeats,splits,n_candidates,n_boot,workers):
    y3=md["stage_num"].to_numpy()
    rskf=RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=SEED)
    metrics=[]; selected=[]; pred_rows=[]; fold_stability=[]
    nfold=repeats*splits

    for k,(tr,te) in enumerate(rskf.split(X,y3),1):
        log(f"NESTED {k}/{nfold}")
        r=discover_train_only(
            X.iloc[tr].copy(),md.iloc[tr].copy(),
            X.iloc[te].copy(),md.iloc[te].copy(),
            n_candidates,n_boot,workers,SEED+k*7919
        )
        metrics.append({
            "fold":k,"auc":r["auc"],"average_precision":r["ap"],
            "n_train":len(tr),"n_test":len(te),"selected_genes":";".join(r["chosen"])
        })
        selected.extend(r["chosen"])
        for did,yv,pv in zip(r["test_ids"],r["yte"],r["pte"]):
            pred_rows.append({"fold":k,"donor_id":did,"y":int(yv),"p":float(pv)})
        d=r["details"].copy(); d["fold"]=k; fold_stability.append(d)

    metrics=pd.DataFrame(metrics)
    pred_long=pd.DataFrame(pred_rows)
    pred_agg=aggregate_oof_predictions(pred_long)
    auc=auc_safe(pred_agg.y,pred_agg.p_mean)
    ap=average_precision_score(pred_agg.y,pred_agg.p_mean)
    boots=donor_boot_ci(pred_agg.y,pred_agg.p_mean,n=10000)
    ci=np.quantile(boots,[.025,.975])

    freq=pd.Series(selected).value_counts().rename_axis("gene").reset_index(name="selected_count")
    freq["selection_frequency"]=freq.selected_count/nfold
    for g in LOCKED_GENES:
        if g not in set(freq.gene):
            freq.loc[len(freq)]=[g,0,0.]
    freq["original_locked_gene"]=freq.gene.isin(LOCKED_GENES)
    freq=freq.sort_values(["selection_frequency","gene"],ascending=[False,True])

    metrics.to_csv(out/"02_NESTED_FOLD_METRICS.csv",index=False)
    pred_long.to_csv(out/"02_NESTED_OOF_PREDICTIONS_LONG.csv",index=False)
    pred_agg.to_csv(out/"02_NESTED_OOF_PREDICTIONS_DONOR_AGGREGATED.csv",index=False)
    freq.to_csv(out/"03_GENE_SELECTION_FREQUENCY.csv",index=False)
    pd.concat(fold_stability,ignore_index=True).to_csv(out/"03_FOLD_STABILITY_DETAILS.csv",index=False)
    pd.DataFrame([{
        "donor_aggregated_oof_auc":auc,"auc_ci_low":ci[0],"auc_ci_high":ci[1],
        "donor_aggregated_average_precision":ap,
        "median_fold_auc":metrics.auc.median(),
        "n_unique_binary_donors":len(pred_agg)
    }]).to_csv(out/"02_NESTED_PRIMARY_SUMMARY.csv",index=False)

    # figures
    fig,ax=plt.subplots(figsize=(10,8))
    ax.hist(metrics.auc.dropna(),bins=12)
    ax.axvline(.5,ls="--"); ax.axvline(metrics.auc.median(),ls="-")
    ax.set_xlabel("Outer-fold AUC"); ax.set_ylabel("Frequency")
    ax.set_title(f"Full nested genome-wide discovery\nDonor-aggregated OOF AUC={auc:.3f}")
    savefig(fig,out/"FIGURES"/"V3_Fig2A_nested_AUC")

    top=pd.concat([freq.head(20),freq[freq.gene.isin(LOCKED_GENES)]]).drop_duplicates("gene")
    top=top.sort_values("selection_frequency")
    fig,ax=plt.subplots(figsize=(12,max(8,.42*len(top)+2)))
    ax.barh(top.gene,top.selection_frequency)
    ax.set_xlim(0,1); ax.set_xlabel("Outer-fold selection frequency")
    ax.set_title("Genome-wide selection stability")
    savefig(fig,out/"FIGURES"/"V3_Fig2B_selection_frequency")
    return metrics,pred_agg,freq

# ---------------------------------------------------------------------
# FULL-PIPELINE NULL CALIBRATION (RESUMABLE)
# ---------------------------------------------------------------------
def permute_stage_within_source(md, rng):
    m=md.copy()
    for src,idx in m.groupby("source").groups.items():
        vals=m.loc[idx,"stage"].to_numpy().copy()
        rng.shuffle(vals)
        m.loc[idx,"stage"]=vals
    m["stage_num"]=m["stage"].map({"CONTROL":0,"AAB":1,"T1D":2}).astype(int)
    return m

def single_pipeline_null(i,X,md,splits,n_candidates,n_boot,workers,seed):
    rng=np.random.default_rng(seed+i*101)
    mp=permute_stage_within_source(md,rng)
    # one non-repeated 5-fold outer CV per null replicate to make 10k feasible.
    skf=StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed+i*17)
    rows=[]
    preds=[]
    for k,(tr,te) in enumerate(skf.split(X,mp["stage_num"]),1):
        try:
            r=discover_train_only(
                X.iloc[tr],mp.iloc[tr],X.iloc[te],mp.iloc[te],
                n_candidates,n_boot,workers=1,seed=seed+i*1000+k
            )
            for did,yv,pv in zip(r["test_ids"],r["yte"],r["pte"]):
                preds.append((did,int(yv),float(pv)))
        except Exception:
            return np.nan
    if not preds: return np.nan
    p=pd.DataFrame(preds,columns=["donor_id","y","p"])
    a=aggregate_oof_predictions(p)
    return auc_safe(a.y,a.p_mean)

def full_pipeline_null(X,md,out,n_perm,splits,n_candidates,n_boot,workers,observed_auc):
    null_dir=out/"NULL_CHECKPOINTS"; null_dir.mkdir(exist_ok=True)
    done={}
    for p in null_dir.glob("null_*.json"):
        try:
            j=json.loads(p.read_text())
            done[int(j["i"])]=float(j["auc"])
        except Exception:
            pass
    pending=[i for i in range(n_perm) if i not in done]
    log(f"FULL-PIPELINE NULL: done={len(done)} pending={len(pending)}")

    # Across permutations; inner bootstrap parallelism is forced to 1.
    batch=max(1,workers)
    for st in range(0,len(pending),batch):
        ids=pending[st:st+batch]
        vals=Parallel(n_jobs=min(workers,len(ids)),prefer="processes")(
            delayed(single_pipeline_null)(
                i,X,md,splits,n_candidates,n_boot,1,SEED+777
            ) for i in ids
        )
        for i,v in zip(ids,vals):
            (null_dir/f"null_{i:05d}.json").write_text(json.dumps({"i":i,"auc":v}))
            done[i]=v
        if (st//batch)%5==0:
            finite=[v for v in done.values() if np.isfinite(v)]
            log(f"NULL progress={len(done)}/{n_perm} finite={len(finite)}")
    arr=np.array([done[i] for i in range(n_perm)],float)
    fin=arr[np.isfinite(arr)]
    p=(1+np.sum(fin>=observed_auc))/(1+len(fin))
    pd.DataFrame({"null_auc":arr}).to_csv(out/"04_FULL_PIPELINE_NULL_AUC.csv",index=False)
    pd.DataFrame([{
        "observed_donor_aggregated_oof_auc":observed_auc,
        "n_requested":n_perm,"n_valid":len(fin),
        "null_median":np.nanmedian(arr),
        "null_q95":np.nanquantile(arr,.95),
        "empirical_p_plus_one":p
    }]).to_csv(out/"04_FULL_PIPELINE_NULL_SUMMARY.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,8))
    ax.hist(fin,bins=30)
    ax.axvline(observed_auc,ls="-",lw=2)
    ax.set_xlabel("Null full-pipeline OOF AUC"); ax.set_ylabel("Frequency")
    ax.set_title(f"Full discovery-pipeline null\nP={p:.4g}")
    savefig(fig,out/"FIGURES"/"V3_Fig3_full_pipeline_null")
    return p,arr

# ---------------------------------------------------------------------
# ORIGINAL LOCKED PANEL INTERNAL EVALUATION
# ---------------------------------------------------------------------
def locked_panel_oof(X,md,out,repeats=20,splits=5):
    missing=[g for g in LOCKED_GENES if g not in X.columns]
    if missing: raise ValueError(f"beta missing locked genes {missing}")
    bm=md.stage.isin(["T1D","CONTROL"])
    Xb=X.loc[bm,LOCKED_GENES]
    mdb=md.loc[bm]
    y=(mdb.stage=="T1D").astype(int).to_numpy()
    rskf=RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=SEED+9)
    rows=[]
    coef_rows=[]
    for k,(tr,te) in enumerate(rskf.split(Xb,y),1):
        Rtr,Rte=residualize_train_apply(Xb.iloc[tr],mdb.iloc[tr],Xb.iloc[te],mdb.iloc[te])
        sc=StandardScaler().fit(Rtr)
        clf=LogisticRegression(solver="liblinear",C=1,max_iter=3000,random_state=SEED+k)
        clf.fit(sc.transform(Rtr),y[tr])
        p=clf.predict_proba(sc.transform(Rte))[:,1]
        for did,yv,pv in zip(Xb.index[te],y[te],p):
            rows.append({"fold":k,"donor_id":str(did),"y":int(yv),"p":float(pv)})
        for g,c in zip(LOCKED_GENES,clf.coef_.ravel()):
            coef_rows.append({"fold":k,"gene":g,"coef":c})
    long=pd.DataFrame(rows); agg=aggregate_oof_predictions(long)
    auc=auc_safe(agg.y,agg.p_mean)
    boots=donor_boot_ci(agg.y,agg.p_mean,10000,SEED+10)
    ci=np.quantile(boots,[.025,.975])
    long.to_csv(out/"05_LOCKED_PANEL_INTERNAL_OOF_LONG.csv",index=False)
    agg.to_csv(out/"05_LOCKED_PANEL_INTERNAL_OOF_DONOR_AGG.csv",index=False)
    pd.DataFrame(coef_rows).to_csv(out/"05_LOCKED_PANEL_COEFFICIENT_STABILITY.csv",index=False)
    pd.DataFrame([{"auc":auc,"ci_low":ci[0],"ci_high":ci[1]}]).to_csv(out/"05_LOCKED_PANEL_INTERNAL_SUMMARY.csv",index=False)
    return auc,ci,pd.DataFrame(coef_rows)

# ---------------------------------------------------------------------
# LOCKED EXTERNAL SCORES
# ---------------------------------------------------------------------
def fit_beta_locked_weights(X,md,out):
    bm=md.stage.isin(["T1D","CONTROL"])
    Xb=X.loc[bm,LOCKED_GENES]
    mdb=md.loc[bm]
    R,_=residualize_train_apply(Xb,mdb)
    sc=StandardScaler().fit(R)
    y=(mdb.stage=="T1D").astype(int).to_numpy()
    clf=LogisticRegression(solver="liblinear",C=1,max_iter=3000,random_state=SEED)
    clf.fit(sc.transform(R),y)
    w=clf.coef_.ravel()
    w_l1=w/np.sum(np.abs(w))
    g=hedges_vector(R,mdb.stage.values)
    tab=pd.DataFrame({
        "gene":LOCKED_GENES,
        "beta_coef":w,
        "beta_weight_l1":w_l1,
        "beta_mean":sc.mean_,
        "beta_scale":sc.scale_,
        "beta_hedges_g":g,
        "beta_effect_sign":np.sign(g).astype(int)
    })
    tab.to_csv(out/"06_BETA_LOCKED_SCORE_DEFINITION.csv",index=False)
    return tab

def loo_gene_z(X):
    A=X.to_numpy(float); Z=np.zeros_like(A)
    for i in range(len(A)):
        B=np.delete(A,i,axis=0)
        mu=np.nanmean(B,axis=0); sd=np.nanstd(B,axis=0,ddof=1)
        sd[(~np.isfinite(sd))|(sd<1e-12)]=1
        Z[i]=(A[i]-mu)/sd
    return pd.DataFrame(Z,index=X.index,columns=X.columns)

def within_sample_rank_score(X, signs):
    # Platform-robust, entirely within-sample. No target labels/distribution.
    A=X.to_numpy(float)
    R=np.apply_along_axis(stats.rankdata,1,A)
    R=(R-(R.mean(1,keepdims=True)))/(R.std(1,ddof=1,keepdims=True)+1e-12)
    return R@np.asarray(signs,float)

def label_permutation_p(y,score,n=10000,seed=SEED):
    rng=np.random.default_rng(seed)
    obs=auc_safe(y,score)
    null=np.array([auc_safe(rng.permutation(y),score) for _ in range(n)])
    return obs,(1+np.sum(null>=obs))/(n+1),null

def bootstrap_auc(y,score,n=10000,seed=SEED):
    return donor_boot_ci(y,score,n,seed)

def sample_influence(y,score):
    rows=[]
    y=np.asarray(y,int); score=np.asarray(score,float)
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        rows.append({"removed_index":i,"auc":auc_safe(y[keep],score[keep])})
    return pd.DataFrame(rows)

def external_score_validation(name,X,md,beta_def,out,nperm=10000,nboot=10000):
    X4=X[LOCKED_GENES].copy()
    y=md.y.to_numpy(int)
    b=beta_def.set_index("gene").loc[LOCKED_GENES]
    w=b.beta_weight_l1.to_numpy(float)
    signs=b.beta_effect_sign.to_numpy(float)

    # PRIMARY: beta-derived weights + target label-free leave-one-sample-out z.
    Z=loo_gene_z(X4)
    primary=Z.to_numpy()@w

    # SENSITIVITY A: equal signed score after label-free LOO z.
    signed=Z.to_numpy()@signs

    # SENSITIVITY B: within-sample ranks only (no target cohort distribution).
    rank_score=within_sample_rank_score(X4,signs)

    scores={
        "primary_beta_weight_target_LOO_z":primary,
        "sensitivity_equal_sign_target_LOO_z":signed,
        "sensitivity_within_sample_rank":rank_score,
    }
    rows=[]
    for method,s in scores.items():
        auc,p,null=label_permutation_p(y,s,nperm,SEED+len(method))
        boot=bootstrap_auc(y,s,nboot,SEED+77+len(method))
        ci=np.quantile(boot,[.025,.975])
        ap=average_precision_score(y,s)
        rows.append({
            "dataset":name,"method":method,"n":len(y),"n_case":int(y.sum()),
            "auc":auc,"ci_low":ci[0],"ci_high":ci[1],
            "average_precision":ap,"perm_p_direction_locked":p,
            "score_direction_flipped_posthoc":False,
            "target_labels_used_for_score_fit":False,
        })
        sample_influence(y,s).assign(method=method).to_csv(
            out/f"07_{name}_{method}_LOO_INFLUENCE.csv",index=False
        )
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/f"07_{name}_EXTERNAL_METRICS.csv",index=False)

    pred=pd.DataFrame({"sample_id":X4.index,"y":y})
    for g in LOCKED_GENES:
        pred[f"{g}_raw"]=X4[g].values
        pred[f"{g}_loo_z"]=Z[g].values
    for k,v in scores.items():
        pred[k]=v
    pred.to_csv(out/f"07_{name}_LOCKED_SCORES.csv",index=False)

    # Gene effects / direction
    extg=[]
    for g in LOCKED_GENES:
        gv=hedges_g(X4.loc[y==1,g],X4.loc[y==0,g])
        extg.append(gv)
    eff=pd.DataFrame({
        "gene":LOCKED_GENES,
        "external_hedges_g":extg,
        "external_sign":np.sign(extg).astype(int),
        "beta_sign":signs.astype(int)
    })
    eff["direction_concordant"]=eff.external_sign==eff.beta_sign
    eff.to_csv(out/f"07_{name}_GENE_EFFECTS.csv",index=False)

    # Primary figures
    s=primary; auc=metrics.loc[metrics.method=="primary_beta_weight_target_LOO_z","auc"].iloc[0]
    ci=metrics.loc[metrics.method=="primary_beta_weight_target_LOO_z",["ci_low","ci_high"]].iloc[0]
    fpr,tpr,_=roc_curve(y,s)
    fig,ax=plt.subplots(figsize=(9,9))
    ax.plot(fpr,tpr,lw=2.5); ax.plot([0,1],[0,1],ls="--")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title(f"{name}: locked cross-tissue score\nAUC={auc:.3f} ({ci.ci_low:.3f}–{ci.ci_high:.3f})")
    savefig(fig,out/"FIGURES"/f"V3_{name}_primary_ROC")

    fig,ax=plt.subplots(figsize=(9,8))
    v0=s[y==0]; v1=s[y==1]
    ax.boxplot([v0,v1],labels=["non-HT","HT"],showfliers=False)
    rng=np.random.default_rng(SEED)
    ax.scatter(1+rng.normal(0,.03,len(v0)),v0,s=35,alpha=.75)
    ax.scatter(2+rng.normal(0,.03,len(v1)),v1,s=35,alpha=.75)
    ax.set_ylabel("Locked score"); ax.set_title(f"{name}: no supervised target refit")
    savefig(fig,out/"FIGURES"/f"V3_{name}_primary_score")

    return metrics,eff,pred

# ---------------------------------------------------------------------
# RANDOM-PANEL NEGATIVE CONTROL
# ---------------------------------------------------------------------
def match_random_panels_beta(X,md,beta_def,n_panels=5000,seed=SEED):
    bm=md.stage.isin(["T1D","CONTROL"])
    Xb=X.loc[bm].copy()
    mu=Xb.mean(0); sd=Xb.std(0).replace(0,np.nan)
    target=[]
    for g in LOCKED_GENES:
        target.append((mu.get(g,np.nan),sd.get(g,np.nan)))
    genes=[g for g in Xb.columns if g not in LOCKED_GENES and np.isfinite(mu[g]) and np.isfinite(sd[g])]
    rng=np.random.default_rng(seed)
    panels=[]
    for _ in range(n_panels):
        chosen=[]
        for tm,ts in target:
            cand=np.array([g for g in genes if g not in chosen],dtype=object)
            if len(cand)==0: break
            dist=np.abs((mu[cand]-tm)/(abs(tm)+1e-6))+np.abs((sd[cand]-ts)/(abs(ts)+1e-6))
            pool=cand[np.argsort(dist)[:min(100,len(cand))]]
            chosen.append(str(rng.choice(pool)))
        if len(chosen)==4:
            panels.append(chosen)
    return panels

def random_panel_external_null(betaX,betamd,targetX,targetmd,beta_def,out,name,n_panels=5000):
    panels=match_random_panels_beta(betaX,betamd,beta_def,n_panels)
    y=targetmd.y.to_numpy(int)
    rows=[]
    # require genes present in target
    usable=[p for p in panels if all(g in targetX.columns for g in p)]
    for i,panel in enumerate(usable):
        bm=betamd.stage.isin(["T1D","CONTROL"])
        # beta-derived effect signs only
        signs=[]
        for g in panel:
            signs.append(np.sign(hedges_g(betaX.loc[bm & (betamd.stage=="T1D"),g],
                                         betaX.loc[bm & (betamd.stage=="CONTROL"),g])))
        Z=loo_gene_z(targetX[panel])
        s=Z.to_numpy()@np.asarray(signs)
        rows.append({"panel_id":i,"genes":";".join(panel),"auc":auc_safe(y,s)})
    q=pd.DataFrame(rows)
    q.to_csv(out/f"08_{name}_MATCHED_RANDOM_PANEL_NULL.csv",index=False)
    return q

# ---------------------------------------------------------------------
# BULK CELL-COMPOSITION AUDIT
# ---------------------------------------------------------------------
def marker_module_scores(X: pd.DataFrame):
    Z=(X-X.mean(0))/X.std(0).replace(0,np.nan)
    out=pd.DataFrame(index=X.index)
    for name,genes in MARKER_MODULES.items():
        g=[x for x in genes if x in Z.columns]
        if len(g)>=2:
            out[name]=Z[g].mean(1)
    return out

def cell_composition_audit(name,X,md,pred,out):
    mods=marker_module_scores(X)
    mods.to_csv(out/f"09_{name}_MARKER_MODULE_SCORES.csv")
    primary=pred.set_index("sample_id")["primary_beta_weight_target_LOO_z"].reindex(X.index)
    rows=[]
    for m in mods.columns:
        r,p=stats.spearmanr(primary,mods[m],nan_policy="omit")
        rows.append({"module":m,"spearman_with_locked_score":r,"p":p})
    tab=pd.DataFrame(rows)
    tab.to_csv(out/f"09_{name}_SIGNATURE_CELL_COMPOSITION_CORRELATION.csv",index=False)

    # Does signature retain association after marker adjustment?
    if len(mods.columns)>=2:
        D=pd.concat([primary.rename("score"),mods,md["y"].rename("y")],axis=1).dropna()
        Xreg=StandardScaler().fit_transform(D[["score"]+list(mods.columns)])
        clf=LogisticRegression(solver="liblinear",max_iter=3000).fit(Xreg,D.y)
        co=pd.DataFrame({
            "term":["score"]+list(mods.columns),
            "coef_standardized":clf.coef_.ravel()
        })
        co.to_csv(out/f"09_{name}_MULTIVARIABLE_MARKER_ADJUSTED_COEFS.csv",index=False)
    return tab

# ---------------------------------------------------------------------
# OPTIONAL REFERENCE-BASED NNLS DECONVOLUTION
# ---------------------------------------------------------------------
def nnls_deconvolution(bulk: pd.DataFrame, ref_path: Optional[Path], out: Path, name: str):
    if not ref_path:
        return None
    ref=read_table(ref_path)
    gene_col=detect_col(ref,["gene","symbol","gene_symbol","feature"])
    ref=ref.set_index(gene_col)
    ref.index=normalize_symbols(ref.index)
    ref=ref.apply(pd.to_numeric,errors="coerce").groupby(level=0).mean()
    common=[g for g in bulk.columns if g in ref.index]
    if len(common)<50:
        raise ValueError("Reference deconvolution has <50 common genes.")
    A=ref.loc[common].to_numpy(float)  # genes x celltypes
    rows=[]
    for sid,row in bulk[common].iterrows():
        b=row.to_numpy(float)
        m=np.isfinite(b)&np.all(np.isfinite(A),axis=1)
        coef,_=nnls(A[m],b[m])
        if coef.sum()>0: coef=coef/coef.sum()
        rows.append(pd.Series(coef,index=ref.columns,name=sid))
    frac=pd.DataFrame(rows)
    frac.to_csv(out/f"09_{name}_NNLS_CELL_FRACTIONS.csv")
    return frac

# ---------------------------------------------------------------------
# scRNA DONOR-PSEUDOBULK LOCALIZATION
# ---------------------------------------------------------------------
def scrna_donor_pseudobulk(h5ad_path: Path,cfg: dict,beta_def: pd.DataFrame,out: Path):
    try:
        import anndata as ad
    except Exception as e:
        raise RuntimeError("Install anndata/scanpy for scRNA stage.") from e
    adata=ad.read_h5ad(h5ad_path)
    scfg=cfg.get("scrna",{})
    donor_col=scfg.get("donor_col") or detect_col(adata.obs,["donor","donor_id","subject","patient","participant"])
    cell_col=scfg.get("cell_type_col") or detect_col(adata.obs,["cell_type","celltype","annotation","cell_annotation"])
    disease_col=scfg.get("disease_col") or detect_col(adata.obs,["disease","condition","group","diagnosis","phenotype"])
    genes=normalize_symbols(adata.var_names)
    idx={}
    for i,g in enumerate(genes):
        if g not in idx: idx[g]=i
    missing=[g for g in LOCKED_GENES if g not in idx]
    if missing: raise ValueError(f"scRNA missing {missing}")

    M=adata.X[:,[idx[g] for g in LOCKED_GENES]]
    if hasattr(M,"toarray"): M=M.toarray()
    M=np.asarray(M,float)
    obs=adata.obs[[donor_col,cell_col,disease_col]].copy()
    obs["cell_idx"]=np.arange(len(obs))
    rows=[]
    for (donor,ctype,disease),sub in obs.groupby([donor_col,cell_col,disease_col]):
        ids=sub.cell_idx.to_numpy()
        vals=M[ids].mean(0)
        row={"donor_id":str(donor),"cell_type":str(ctype),"disease_raw":str(disease),"n_cells":len(ids)}
        row.update({g:v for g,v in zip(LOCKED_GENES,vals)})
        rows.append(row)
    pb=pd.DataFrame(rows)
    pb["y"]=pb.disease_raw.map(map_ht)
    pb.to_csv(out/"10_SCRNA_DONOR_CELLTYPE_PSEUDOBULK.csv",index=False)

    signs=beta_def.set_index("gene").loc[LOCKED_GENES,"beta_effect_sign"].to_numpy(float)
    res=[]
    for ctype,sub in pb.groupby("cell_type"):
        q=sub[sub.y.notna()].copy()
        if q.y.nunique()<2 or (q.y==1).sum()<3 or (q.y==0).sum()<3:
            continue
        # cell-type-specific label-free gene z across donors
        Z=(q[LOCKED_GENES]-q[LOCKED_GENES].mean(0))/q[LOCKED_GENES].std(0).replace(0,np.nan)
        q["score"]=Z.to_numpy()@signs
        g=hedges_g(q.loc[q.y==1,"score"],q.loc[q.y==0,"score"])
        p=stats.mannwhitneyu(q.loc[q.y==1,"score"],q.loc[q.y==0,"score"],alternative="two-sided").pvalue
        res.append({
            "cell_type":ctype,"n_donors":q.donor_id.nunique(),
            "n_case":int((q.y==1).sum()),"n_control":int((q.y==0).sum()),
            "signature_hedges_g":g,"mannwhitney_p":p,
            "median_case":q.loc[q.y==1,"score"].median(),
            "median_control":q.loc[q.y==0,"score"].median()
        })
    res=pd.DataFrame(res)
    if not res.empty:
        res["fdr_bh"]=stats.false_discovery_control(res.mannwhitney_p.to_numpy()) if hasattr(stats,"false_discovery_control") else np.nan
        res=res.sort_values("signature_hedges_g")
    res.to_csv(out/"10_SCRNA_DONOR_LEVEL_LOCALIZATION.csv",index=False)

    follic=res[res.cell_type.str.lower().str.contains("follic|thyrocy|epithel",regex=True)] if not res.empty else res
    follic.to_csv(out/"10_SCRNA_FOLLICULAR_LOCALIZATION.csv",index=False)

    if not res.empty:
        fig,ax=plt.subplots(figsize=(12,max(8,.45*len(res)+2)))
        ax.barh(res.cell_type,res.signature_hedges_g)
        ax.axvline(0,ls="--")
        ax.set_xlabel("Donor-level Hedges' g (HT - non-HT)")
        ax.set_title("Cell-type localization of locked signature")
        savefig(fig,out/"FIGURES"/"V3_Fig6_scRNA_donor_pseudobulk_localization")
    return res,follic

# ---------------------------------------------------------------------
# EXTERNAL EFFECT META-SUMMARY
# ---------------------------------------------------------------------
def gene_effect_meta(effect_tables: Dict[str,pd.DataFrame],out:Path):
    rows=[]
    for g in LOCKED_GENES:
        vals=[]
        for name,t in effect_tables.items():
            q=t[t.gene==g]
            if len(q):
                vals.append((name,float(q.external_hedges_g.iloc[0])))
        rows.append({
            "gene":g,
            "effects_json":json.dumps(dict(vals)),
            "n_external_datasets":len(vals),
            "all_external_same_direction": len(vals)>0 and len(set(np.sign([v for _,v in vals])))==1
        })
    pd.DataFrame(rows).to_csv(out/"11_EXTERNAL_GENE_EFFECT_META_SUMMARY.csv",index=False)

# ---------------------------------------------------------------------
# GATES
# ---------------------------------------------------------------------
def claim_gates(out,nested_summary,null_summary,external_metrics,external_effects,scrna_res,conf):
    gates=[]
    auc=float(nested_summary["donor_aggregated_oof_auc"].iloc[0])
    gates.append(("nested_discovery_auc",auc,">=0.75",auc>=.75))
    pnull=float(null_summary["empirical_p_plus_one"].iloc[0]) if null_summary is not None else np.nan
    gates.append(("full_pipeline_null_p",pnull,"<0.05",np.isfinite(pnull) and pnull<.05))

    src_auc=float(conf.loc[conf.metric=="source_only_t1d_auc","value"].iloc[0]) if (conf.metric=="source_only_t1d_auc").any() else np.nan
    gates.append(("source_only_auc",src_auc,"prefer <0.75; high values require source-held-out sensitivity",not np.isfinite(src_auc) or src_auc<.75))

    for name,m in external_metrics.items():
        q=m[m.method=="primary_beta_weight_target_LOO_z"].iloc[0]
        ok=float(q.auc)>=.70 and float(q.perm_p_direction_locked)<.05
        gates.append((f"{name}_primary_locked_score",float(q.auc),"AUC>=0.70 & perm P<0.05",ok))
        eff=external_effects[name]
        dc=float(eff.direction_concordant.mean())
        gates.append((f"{name}_4gene_direction",dc,">=0.75",dc>=.75))

    sc_ok=False
    if scrna_res is not None and not scrna_res.empty:
        fol=scrna_res[scrna_res.cell_type.str.lower().str.contains("follic|thyrocy|epithel",regex=True)]
        sc_ok=(not fol.empty) and (fol.signature_hedges_g.max()>0)
    gates.append(("follicular_target_cell_localization",1 if sc_ok else 0,"supportive donor-level signal",sc_ok))

    g=pd.DataFrame(gates,columns=["gate","value","criterion","pass"])
    g.to_csv(out/"99_CLAIM_GATES.csv",index=False)

    core=g[~g.gate.eq("follicular_target_cell_localization")]
    if core["pass"].all() and sc_ok:
        final="GO_STRONG_CROSS_TARGET_CELL"
    elif core["pass"].all():
        final="GO_CROSS_TISSUE_ONLY"
    elif auc>=.65:
        final="REFRAME_TO_CROSS_TISSUE_BIOLOGICAL_STATE"
    else:
        final="HOLD_4GENE_SIGNATURE_CLAIM"
    (out/"V3_DEEP_MASTER_SUMMARY.txt").write_text(
        f"FINAL_GATE={final}\n"
        f"NESTED_DONOR_AGG_OOF_AUC={auc:.6f}\n"
        f"FULL_PIPELINE_NULL_P={pnull}\n"
        f"SOURCE_ONLY_T1D_AUC={src_auc}\n"
        f"FOLLICULAR_LOCALIZATION={sc_ok}\n"
        "\nRules:\n"
        "- Do not call a target analysis 'unchanged-classifier external validation' if cohort-specific distributional normalization was required.\n"
        "- For the primary external analysis use 'locked cross-tissue score with no supervised target refit'.\n"
        "- Do not flip target score direction after labels are opened.\n"
        "- scRNA claims are donor-pseudobulk, never cell-as-replicate.\n"
        "- If source-only AUC is high, add source-held-out validation before publication.\n",
        encoding="utf-8"
    )
    return final,g

# ---------------------------------------------------------------------
# SOURCE-HELD-OUT SENSITIVITY
# ---------------------------------------------------------------------
def leave_one_source_out_locked(X,md,out):
    if md.source.nunique()<2:
        pd.DataFrame([{"status":"NOT_APPLICABLE_SINGLE_SOURCE"}]).to_csv(out/"12_LEAVE_ONE_SOURCE_OUT.csv",index=False)
        return
    bm=md.stage.isin(["T1D","CONTROL"])
    Xb=X.loc[bm,LOCKED_GENES]; mdb=md.loc[bm]
    rows=[]
    for src in sorted(mdb.source.unique()):
        tr=mdb.source!=src; te=mdb.source==src
        ytr=(mdb.loc[tr,"stage"]=="T1D").astype(int).to_numpy()
        yte=(mdb.loc[te,"stage"]=="T1D").astype(int).to_numpy()
        if len(np.unique(ytr))<2 or len(np.unique(yte))<2:
            rows.append({"heldout_source":src,"auc":np.nan,"status":"class_not_present_in_train_or_test"})
            continue
        Rtr,Rte=residualize_train_apply(Xb.loc[tr],mdb.loc[tr],Xb.loc[te],mdb.loc[te])
        sc=StandardScaler().fit(Rtr)
        clf=LogisticRegression(solver="liblinear",max_iter=3000).fit(sc.transform(Rtr),ytr)
        p=clf.predict_proba(sc.transform(Rte))[:,1]
        rows.append({"heldout_source":src,"auc":auc_safe(yte,p),"n_test":len(yte),"status":"OK"})
    pd.DataFrame(rows).to_csv(out/"12_LEAVE_ONE_SOURCE_OUT.csv",index=False)

# ---------------------------------------------------------------------
# MANIFEST
# ---------------------------------------------------------------------
def write_input_manifest(paths:dict,out:Path):
    rows=[]
    for role,p in paths.items():
        if p:
            q=Path(p)
            if q.exists() and q.is_file():
                rows.append({"role":role,"path":str(q.resolve()),"size_bytes":q.stat().st_size,"sha256":sha256_file(q)})
    pd.DataFrame(rows).to_csv(out/"00_INPUT_MANIFEST_SHA256.csv",index=False)

def write_output_manifest(out:Path):
    rows=[]
    for p in out.rglob("*"):
        if p.is_file() and p.name!="99_OUTPUT_MANIFEST_SHA256.csv":
            rows.append({"path":str(p.relative_to(out)),"size_bytes":p.stat().st_size,"sha256":sha256_file(p)})
    pd.DataFrame(rows).to_csv(out/"99_OUTPUT_MANIFEST_SHA256.csv",index=False)

# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=str(DEFAULT_ROOT))
    ap.add_argument("--out",default=None)
    ap.add_argument("--config",default=None)

    ap.add_argument("--beta-expr",default=None)
    ap.add_argument("--beta-meta",default=None)
    ap.add_argument("--hra-expr",default=None)
    ap.add_argument("--hra-meta",default=None)
    ap.add_argument("--gse-expr",default=None)
    ap.add_argument("--gse-meta",default=None)
    ap.add_argument("--scrna",default=None)
    ap.add_argument("--deconv-reference",default=None)

    ap.add_argument("--mode",choices=["preflight","full","overnight"],default="full")
    ap.add_argument("--workers",type=int,default=max(1,min(8,int((os.cpu_count() or 24)*.30))))
    ap.add_argument("--splits",type=int,default=5)
    ap.add_argument("--repeats",type=int,default=10)
    ap.add_argument("--candidate-genes",type=int,default=250)
    ap.add_argument("--selection-bootstraps",type=int,default=None)
    ap.add_argument("--pipeline-null",type=int,default=None)
    ap.add_argument("--external-permutations",type=int,default=10000)
    ap.add_argument("--external-bootstraps",type=int,default=10000)
    ap.add_argument("--random-panels",type=int,default=5000)
    args=ap.parse_args()

    root=Path(args.root)
    out=Path(args.out) if args.out else root/DEFAULT_OUTNAME
    out.mkdir(parents=True,exist_ok=True)
    (out/"FIGURES").mkdir(exist_ok=True)
    logfile=out/"V3_DEEP_RUN.log"
    cfg=load_config(args.config)

    # mode-specific depth
    if args.mode=="preflight":
        nsel=5; nnull=0
    elif args.mode=="full":
        nsel=args.selection_bootstraps or 100
        nnull=args.pipeline_null if args.pipeline_null is not None else 1000
    else:
        nsel=args.selection_bootstraps or 250
        nnull=args.pipeline_null if args.pipeline_null is not None else 10000

    log("="*78,logfile)
    log("T1D-AITD V3 DEEP REANALYSIS",logfile)
    log(f"MODE={args.mode} ROOT={root} OUT={out}",logfile)
    log(f"WORKERS={args.workers} selection_bootstraps={nsel} pipeline_null={nnull}",logfile)

    scan=scan_files(root)
    scan.to_csv(out/"00_FILE_SCAN.tsv",sep="\t",index=False)
    if args.mode=="preflight":
        log("PREFLIGHT ONLY: file scan written. Supply explicit paths/config for analysis.",logfile)
        write_output_manifest(out)
        return

    # explicit paths are mandatory for publication analysis
    required={
        "beta_expr":args.beta_expr or cfg_get(cfg,"beta","expr"),
        "beta_meta":args.beta_meta or cfg_get(cfg,"beta","meta"),
    }
    if not all(required.values()):
        raise RuntimeError(
            "Publication-grade mode refuses to guess beta input files. "
            "Supply --beta-expr/--beta-meta or config JSON. Inspect 00_FILE_SCAN.tsv."
        )
    beta_expr=Path(required["beta_expr"]); beta_meta=Path(required["beta_meta"])
    hra_expr=Path(args.hra_expr or cfg_get(cfg,"hra001684","expr")) if (args.hra_expr or cfg_get(cfg,"hra001684","expr")) else None
    hra_meta=Path(args.hra_meta or cfg_get(cfg,"hra001684","meta")) if (args.hra_meta or cfg_get(cfg,"hra001684","meta")) else None
    gse_expr=Path(args.gse_expr or cfg_get(cfg,"gse138198","expr")) if (args.gse_expr or cfg_get(cfg,"gse138198","expr")) else None
    gse_meta=Path(args.gse_meta or cfg_get(cfg,"gse138198","meta")) if (args.gse_meta or cfg_get(cfg,"gse138198","meta")) else None
    scrna=Path(args.scrna or cfg_get(cfg,"scrna","h5ad")) if (args.scrna or cfg_get(cfg,"scrna","h5ad")) else None
    deconv=Path(args.deconv_reference or cfg.get("deconv_reference")) if (args.deconv_reference or cfg.get("deconv_reference")) else None

    paths={"beta_expr":beta_expr,"beta_meta":beta_meta,"hra_expr":hra_expr,"hra_meta":hra_meta,
           "gse_expr":gse_expr,"gse_meta":gse_meta,"scrna":scrna,"deconv_reference":deconv}
    write_input_manifest(paths,out)
    dump_json({"arguments":vars(args),"resolved_paths":{k:str(v) if v else None for k,v in paths.items()},
               "locked_genes":LOCKED_GENES},out/"00_RUN_CONFIG_RESOLVED.json")

    # STAGE 1
    log("STAGE 1/12 beta load + confounding audit",logfile)
    X,md=load_beta(beta_expr,beta_meta,cfg)
    md.to_csv(out/"01_BETA_DONOR_METADATA.csv")
    pd.DataFrame([{
        "n_donors":len(md),"n_genes":X.shape[1],
        "n_control":int((md.stage=="CONTROL").sum()),
        "n_aab":int((md.stage=="AAB").sum()),
        "n_t1d":int((md.stage=="T1D").sum()),
        "n_sources":md.source.nunique()
    }]).to_csv(out/"01_BETA_SUMMARY.csv",index=False)
    conf=confounding_audit(X,md,out)

    # STAGE 2-3
    log("STAGE 2/12 FULL NESTED genome-wide discovery",logfile)
    metrics,predagg,freq=run_nested(X,md,out,args.repeats,args.splits,args.candidate_genes,nsel,args.workers)
    nested_summary=pd.read_csv(out/"02_NESTED_PRIMARY_SUMMARY.csv")
    observed=float(nested_summary.donor_aggregated_oof_auc.iloc[0])
    log(f"Nested donor-aggregated OOF AUC={observed:.4f}",logfile)

    # STAGE 4 full-pipeline null
    null_summary=None
    if nnull>0:
        log("STAGE 3/12 full discovery-pipeline null calibration",logfile)
        full_pipeline_null(X,md,out,nnull,args.splits,args.candidate_genes,max(10,nsel//5),args.workers,observed)
        null_summary=pd.read_csv(out/"04_FULL_PIPELINE_NULL_SUMMARY.csv")

    # STAGE 5 locked internal
    log("STAGE 4/12 original locked-panel internal OOF",logfile)
    locked_auc,locked_ci,coefstab=locked_panel_oof(X,md,out,20,5)

    # STAGE 6 fixed beta definition
    log("STAGE 5/12 freeze beta-cell locked score",logfile)
    beta_def=fit_beta_locked_weights(X,md,out)

    external_metrics={}
    external_effects={}
    target_objects={}

    # HRA
    if hra_expr and hra_meta:
        log("STAGE 6/12 HRA001684 locked external analysis",logfile)
        Xh,mh=load_external(hra_expr,hra_meta,cfg,"hra001684")
        mh.to_csv(out/"07_HRA001684_METADATA.csv")
        mm,ee,pp=external_score_validation(
            "HRA001684",Xh,mh,beta_def,out,args.external_permutations,args.external_bootstraps
        )
        external_metrics["HRA001684"]=mm; external_effects["HRA001684"]=ee; target_objects["HRA001684"]=(Xh,mh,pp)
        cell_composition_audit("HRA001684",Xh,mh,pp,out)
        nnls_deconvolution(Xh,deconv,out,"HRA001684")
        if args.random_panels>0:
            log("HRA001684 matched random-panel negative control",logfile)
            random_panel_external_null(X,md,Xh,mh,beta_def,out,"HRA001684",args.random_panels)
    else:
        log("HRA001684 not supplied -> HOLD external cohort 1",logfile)

    # GSE
    if gse_expr and gse_meta:
        log("STAGE 7/12 GSE138198 locked external analysis",logfile)
        Xg,mg=load_external(gse_expr,gse_meta,cfg,"gse138198")
        mg.to_csv(out/"07_GSE138198_METADATA.csv")
        mm,ee,pp=external_score_validation(
            "GSE138198",Xg,mg,beta_def,out,args.external_permutations,args.external_bootstraps
        )
        external_metrics["GSE138198"]=mm; external_effects["GSE138198"]=ee; target_objects["GSE138198"]=(Xg,mg,pp)
        cell_composition_audit("GSE138198",Xg,mg,pp,out)
        nnls_deconvolution(Xg,deconv,out,"GSE138198")
        if args.random_panels>0:
            log("GSE138198 matched random-panel negative control",logfile)
            random_panel_external_null(X,md,Xg,mg,beta_def,out,"GSE138198",args.random_panels)
    else:
        log("GSE138198 not supplied -> HOLD external cohort 2",logfile)

    # External gene effect meta
    if external_effects:
        log("STAGE 8/12 external gene-effect meta-summary",logfile)
        gene_effect_meta(external_effects,out)

    # scRNA donor pseudobulk
    scrna_res=None
    if scrna:
        log("STAGE 9/12 scRNA donor-pseudobulk localization",logfile)
        scrna_res,fol=scrna_donor_pseudobulk(scrna,cfg,beta_def,out)
    else:
        log("scRNA not supplied -> target-cell localization HOLD",logfile)

    # source-held-out
    log("STAGE 10/12 leave-one-source-out sensitivity",logfile)
    leave_one_source_out_locked(X,md,out)

    # combined external summary
    if external_metrics:
        pd.concat(external_metrics.values(),ignore_index=True).to_csv(out/"11_EXTERNAL_ALL_METHODS_SUMMARY.csv",index=False)

    # gates
    log("STAGE 11/12 claim gates",logfile)
    final,gates=claim_gates(out,nested_summary,null_summary,external_metrics,external_effects,scrna_res,conf)
    log(f"FINAL_GATE={final}",logfile)

    # integrity/provenance
    log("STAGE 12/12 output provenance manifest",logfile)
    write_output_manifest(out)
    log("V3 DEEP REANALYSIS COMPLETE",logfile)

if __name__=="__main__":
    main()
