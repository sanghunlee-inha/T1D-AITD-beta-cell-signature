#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
T1D–AITD V3 REANALYSIS
======================

Purpose
-------
Rebuild the manuscript around one auditable evidence chain:

Human beta-cell discovery
    -> fully nested genome-wide discovery validation
    -> locked beta-cell four-gene weights
    -> zero-supervised-refit thyroid validation
    -> second independent thyroid validation
    -> optional thyroid single-cell localization

Key design principles
---------------------
1) Outer-test donors are NEVER used for feature discovery.
2) Thyroid labels are NEVER used to choose genes, signs, or coefficients.
3) Target-cohort standardization is label-free and leave-one-sample-out (LOO).
4) The original locked panel is preserved:
   DMRTA1, PNOC, GTF2H1, RELL1.
5) No AUC direction is flipped after seeing target labels.
6) Every input/output is hashed and all major intermediate tables are saved.
7) Figures are regenerated into a new V3 folder; no legacy figure is overwritten.

Recommended machine
-------------------
Windows 11 / Anaconda Python 3.11.
This analysis is CPU-oriented. Default workers ~= 30% of logical cores.

Required Python packages
------------------------
numpy pandas scipy scikit-learn statsmodels matplotlib joblib

Optional:
anndata scanpy   # only for --scrna

Example
-------
python T1D_AITD_V3_REANALYSIS.py ^
  --root "C:\\Users\\c\\Desktop\\26.09.11 소아당뇨 ADDS" ^
  --beta-expr "PATH_TO_BETA_EXPRESSION.tsv" ^
  --beta-meta "PATH_TO_BETA_METADATA.tsv" ^
  --hra-expr "PATH_TO_HRA001684_EXPRESSION.tsv" ^
  --hra-meta "PATH_TO_HRA001684_METADATA.tsv" ^
  --gse-expr "PATH_TO_GSE138198_EXPRESSION.tsv" ^
  --gse-meta "PATH_TO_GSE138198_METADATA.tsv"

If explicit input paths are omitted, the script scans --root and writes
00_INPUT_CANDIDATES.tsv. If it can identify unambiguous files it proceeds;
otherwise it stops safely rather than guessing.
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
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    brier_score_loss
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------------
SEED = 20260912
LOCKED_GENES = ["DMRTA1", "PNOC", "GTF2H1", "RELL1"]
DEFAULT_OUTNAME = "T1D_AITD_V3_REANALYSIS_RESULTS"

plt.rcParams.update({
    "font.size": 23,
    "axes.titlesize": 23,
    "axes.labelsize": 26,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 18,
    "figure.titlesize": 24,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def log(msg, logfile: Optional[Path] = None):
    s = f"[{now()}] {msg}"
    print(s, flush=True)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("a", encoding="utf-8") as f:
            f.write(s + "\n")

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

def read_table(path: Path) -> pd.DataFrame:
    suf = "".join(path.suffixes).lower()
    if suf.endswith(".parquet"):
        return pd.read_parquet(path)
    if suf.endswith(".xlsx") or suf.endswith(".xls"):
        return pd.read_excel(path)
    if suf.endswith(".csv") or suf.endswith(".csv.gz"):
        return pd.read_csv(path)
    # robust TSV/TXT default
    try:
        return pd.read_csv(path, sep="\t")
    except Exception:
        return pd.read_csv(path, sep=None, engine="python")

def normalize_gene_symbol(x):
    return str(x).strip().upper().split(".")[0]

def canonicalize_genes(vals):
    return [normalize_gene_symbol(v) for v in vals]

def detect_col(df: pd.DataFrame, candidates: Sequence[str], required=True):
    norm = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]+", "", cand.lower())
        if key in norm:
            return norm[key]
    # partial match
    for c in df.columns:
        cc = re.sub(r"[^a-z0-9]+", "", c.lower())
        for cand in candidates:
            key = re.sub(r"[^a-z0-9]+", "", cand.lower())
            if key and key in cc:
                return c
    if required:
        raise ValueError(f"Could not detect required column among candidates={candidates}. Columns={list(df.columns)[:40]}")
    return None

def map_stage(v):
    s = str(v).strip().lower()
    s2 = re.sub(r"[^a-z0-9+]+", " ", s)
    if any(k in s2 for k in ["type 1 diabetes", "type1diabetes", " t1d", "diabetes"]):
        if "control" not in s2 and "non" not in s2:
            return "T1D"
    if any(k in s2 for k in ["aab", "autoantibody", "auto antibody", "stage 1", "stage1"]):
        return "AAB"
    if any(k in s2 for k in ["control", "ctrl", "healthy", "nondiabetic", "non diabetic", "normal"]):
        return "CONTROL"
    if s.strip() in {"0", "ctrl"}:
        return "CONTROL"
    if s.strip() in {"1", "aab"}:
        return "AAB"
    if s.strip() in {"2", "t1d"}:
        return "T1D"
    return np.nan

def map_ht(v):
    s = str(v).strip().lower()
    s2 = re.sub(r"[^a-z0-9+]+", " ", s)
    # positive first
    if any(k in s2 for k in ["hashimoto", "ht", "aitd", "autoimmune thyroid"]):
        if any(k in s2 for k in ["non ht", "nonhashimoto", "control", "healthy", "normal", "negative"]):
            return 0
        return 1
    if any(k in s2 for k in ["control", "healthy", "normal", "non ht", "nonhashimoto", "negative"]):
        return 0
    if s.strip() in {"1", "case", "positive"}:
        return 1
    if s.strip() in {"0", "control", "negative"}:
        return 0
    return np.nan

def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.full(n, np.nan)
    ranked = p[order]
    vals = ranked * n / (np.arange(n) + 1)
    vals = np.minimum.accumulate(vals[::-1])[::-1]
    vals = np.clip(vals, 0, 1)
    q[order] = vals
    return q

def percentile_rank(x, higher_better=True):
    x = np.asarray(x, float)
    y = x.copy()
    bad = ~np.isfinite(y)
    if np.all(bad):
        return np.zeros_like(y)
    fill = np.nanmin(y[~bad]) - 1 if higher_better else np.nanmax(y[~bad]) + 1
    y[bad] = fill
    r = rankdata(y, method="average")
    pct = (r - 1) / max(1, len(y) - 1)
    return pct if higher_better else 1 - pct

def safe_auc(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    m = np.isfinite(score) & np.isfinite(y)
    if len(np.unique(y[m])) < 2:
        return np.nan
    return roc_auc_score(y[m], score[m])

# ---------------------------------------------------------------------
# FILE DISCOVERY
# ---------------------------------------------------------------------
def scan_candidates(root: Path):
    pats = ["*.csv", "*.tsv", "*.txt", "*.parquet", "*.xlsx", "*.csv.gz", "*.tsv.gz", "*.h5ad"]
    files = []
    for pat in pats:
        files.extend(root.rglob(pat))
    rows = []
    for p in sorted(set(files)):
        name = p.name.lower()
        score_beta = sum(k in name for k in ["beta", "bcell", "pank", "hpap", "273597"])
        score_hra = sum(k in name for k in ["hra001684", "hashimoto", "thyroid"])
        score_gse = sum(k in name for k in ["gse138198", "138198"])
        score_meta = sum(k in name for k in ["meta", "phenotype", "clinical", "annot"])
        rows.append({
            "path": str(p),
            "size_mb": round(p.stat().st_size / 1024**2, 3),
            "beta_score": score_beta,
            "hra_score": score_hra,
            "gse138198_score": score_gse,
            "metadata_score": score_meta,
        })
    return pd.DataFrame(rows)

def choose_unambiguous(cand: pd.DataFrame, kind: str, want_meta=False):
    if cand.empty:
        return None
    score_col = {"beta": "beta_score", "hra": "hra_score", "gse": "gse138198_score"}[kind]
    q = cand[cand[score_col] > 0].copy()
    if want_meta:
        q = q[q["metadata_score"] > 0]
    else:
        q = q[q["metadata_score"] == 0]
    if len(q) == 1:
        return Path(q.iloc[0]["path"])
    return None

# ---------------------------------------------------------------------
# EXPRESSION / METADATA LOADING
# ---------------------------------------------------------------------
def prepare_beta(beta_expr_path: Path, beta_meta_path: Path):
    meta = read_table(beta_meta_path).copy()

    sample_col = detect_col(meta, ["sample_id", "sample", "gsm", "id", "library_id"])
    donor_col = detect_col(meta, ["donor_id", "donor", "subject_id", "subject", "participant_id"], required=False)
    if donor_col is None:
        donor_col = sample_col
    stage_col = detect_col(meta, ["stage", "disease_status", "disease", "group", "condition", "diagnosis", "phenotype"])
    source_col = detect_col(meta, ["source", "study", "dataset", "cohort", "batch"], required=False)

    meta[sample_col] = meta[sample_col].astype(str)
    meta[donor_col] = meta[donor_col].astype(str)
    meta["stage"] = meta[stage_col].map(map_stage)
    meta = meta[meta["stage"].notna()].copy()
    meta["stage_num"] = meta["stage"].map({"CONTROL":0, "AAB":1, "T1D":2}).astype(int)
    if source_col is None:
        meta["source"] = "SOURCE1"
        source_col = "source"

    raw = read_table(beta_expr_path)
    # try first column as gene index if nonnumeric and largely unique
    if raw.shape[1] > 2:
        first = raw.columns[0]
        if raw[first].dtype == object and raw[first].nunique() > 0.8 * len(raw):
            tmp = raw.set_index(first)
        else:
            tmp = raw.copy()
    else:
        tmp = raw.copy()

    tmp.index = tmp.index.astype(str)
    tmp.columns = tmp.columns.astype(str)

    sample_ids = set(meta[sample_col].astype(str))
    col_overlap = len(sample_ids.intersection(tmp.columns))
    row_overlap = len(sample_ids.intersection(tmp.index))

    if col_overlap >= max(3, row_overlap):
        expr_gxs = tmp
    elif row_overlap >= 3:
        expr_gxs = tmp.T
    else:
        # alternative: gene column may be explicit
        gene_col = detect_col(raw, ["gene", "symbol", "gene_symbol", "feature"], required=False)
        if gene_col:
            expr_gxs = raw.set_index(gene_col)
        else:
            raise ValueError(
                "Could not orient beta expression matrix against metadata sample IDs. "
                f"Column overlap={col_overlap}, row overlap={row_overlap}."
            )

    expr_gxs.index = canonicalize_genes(expr_gxs.index)
    expr_gxs = expr_gxs.apply(pd.to_numeric, errors="coerce")
    expr_gxs = expr_gxs.groupby(expr_gxs.index).mean()
    keep_samples = [s for s in meta[sample_col].astype(str) if s in expr_gxs.columns]
    if len(keep_samples) < 20:
        raise ValueError(f"Only {len(keep_samples)} beta samples matched metadata; expected many more.")

    expr_gxs = expr_gxs.loc[:, keep_samples]
    m = meta.set_index(sample_col).loc[keep_samples].copy()

    # aggregate to donor level if multiple samples/cells per donor are present
    donor_order = list(pd.unique(m[donor_col].astype(str)))
    donor_expr = {}
    donor_meta = []
    for d in donor_order:
        ss = m.index[m[donor_col].astype(str) == d].tolist()
        donor_expr[d] = expr_gxs[ss].mean(axis=1)
        mm = m.loc[ss].iloc[0]
        donor_meta.append({
            "donor_id": d,
            "stage": mm["stage"],
            "stage_num": int(mm["stage_num"]),
            "source": str(mm[source_col]),
        })
    expr = pd.DataFrame(donor_expr).T  # donors x genes
    md = pd.DataFrame(donor_meta).set_index("donor_id").loc[expr.index]

    # remove genes with too many missing values
    expr = expr.loc[:, expr.notna().mean(axis=0) >= 0.8]
    # median impute only within each gene (rare missingness)
    expr = expr.apply(lambda c: c.fillna(c.median()), axis=0)

    return expr, md

def prepare_external(expr_path: Path, meta_path: Path, required_genes=LOCKED_GENES):
    meta = read_table(meta_path).copy()
    sample_col = detect_col(meta, ["sample_id", "sample", "gsm", "id", "library_id", "run"])
    label_col = detect_col(meta, ["hashimoto", "disease_status", "disease", "group", "condition", "diagnosis", "phenotype", "case_control"])
    meta[sample_col] = meta[sample_col].astype(str)
    meta["y"] = meta[label_col].map(map_ht)
    meta = meta[meta["y"].notna()].copy()
    meta["y"] = meta["y"].astype(int)

    raw = read_table(expr_path)
    if raw.shape[1] > 2:
        first = raw.columns[0]
        if raw[first].dtype == object and raw[first].nunique() > 0.8 * len(raw):
            tmp = raw.set_index(first)
        else:
            tmp = raw.copy()
    else:
        tmp = raw.copy()

    tmp.index = tmp.index.astype(str)
    tmp.columns = tmp.columns.astype(str)
    sample_ids = set(meta[sample_col].astype(str))
    col_overlap = len(sample_ids.intersection(tmp.columns))
    row_overlap = len(sample_ids.intersection(tmp.index))

    if col_overlap >= max(2, row_overlap):
        gxs = tmp
    elif row_overlap >= 2:
        gxs = tmp.T
    else:
        gene_col = detect_col(raw, ["gene", "symbol", "gene_symbol", "feature"], required=False)
        if gene_col:
            gxs = raw.set_index(gene_col)
        else:
            raise ValueError(
                f"Could not orient external expression matrix {expr_path}. "
                f"Column overlap={col_overlap}, row overlap={row_overlap}."
            )

    gxs.index = canonicalize_genes(gxs.index)
    gxs = gxs.apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()
    missing = [g for g in required_genes if g not in gxs.index]
    if missing:
        raise ValueError(f"External dataset {expr_path.name} missing locked genes: {missing}")

    keep = [s for s in meta[sample_col].astype(str) if s in gxs.columns]
    if len(keep) < 10:
        raise ValueError(f"Only {len(keep)} external samples matched metadata.")
    x = gxs.loc[required_genes, keep].T
    m = meta.set_index(sample_col).loc[keep].copy()
    return x, m

# ---------------------------------------------------------------------
# SOURCE ADJUSTMENT AND DISCOVERY STATISTICS
# ---------------------------------------------------------------------
def residualize_train_test(Xtr: pd.DataFrame, mdtr: pd.DataFrame,
                           Xte: Optional[pd.DataFrame] = None,
                           mdte: Optional[pd.DataFrame] = None):
    sources = sorted(pd.unique(mdtr["source"].astype(str)))
    ref = sources[0]

    def design(md):
        out = [np.ones(len(md))]
        for s in sources[1:]:
            out.append((md["source"].astype(str).values == s).astype(float))
        return np.column_stack(out)

    Dtr = design(mdtr)
    B, *_ = np.linalg.lstsq(Dtr, Xtr.values, rcond=None)
    Rtr = Xtr.values - Dtr @ B
    Rtr = pd.DataFrame(Rtr, index=Xtr.index, columns=Xtr.columns)

    if Xte is None:
        return Rtr, None
    Dte = design(mdte)
    Rte = Xte.values - Dte @ B
    Rte = pd.DataFrame(Rte, index=Xte.index, columns=Xte.columns)
    return Rtr, Rte

def hedges_g_vector(X: pd.DataFrame, stage: pd.Series):
    mask1 = stage.values == "T1D"
    mask0 = stage.values == "CONTROL"
    A = X.values[mask1]
    B = X.values[mask0]
    n1, n0 = len(A), len(B)
    m1, m0 = np.nanmean(A, axis=0), np.nanmean(B, axis=0)
    v1, v0 = np.nanvar(A, axis=0, ddof=1), np.nanvar(B, axis=0, ddof=1)
    sp = np.sqrt(((n1-1)*v1 + (n0-1)*v0) / max(1, n1+n0-2))
    d = np.divide(m1-m0, sp, out=np.zeros_like(m1), where=sp > 1e-12)
    J = 1 - 3/(4*(n1+n0)-9) if (n1+n0) > 3 else 1.0
    return d * J

def stage_correlation_vector(X: pd.DataFrame, stage_num: pd.Series):
    # Pearson on ranks = Spearman; vectorized.
    y = rankdata(stage_num.values)
    Y = y - y.mean()
    A = X.rank(axis=0, method="average").values
    A = A - np.nanmean(A, axis=0)
    num = np.nansum(A * Y[:, None], axis=0)
    den = np.sqrt(np.nansum(A*A, axis=0) * np.sum(Y*Y))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

def lodo_sign_consistency(X: pd.DataFrame, stage: pd.Series):
    use = stage.isin(["T1D", "CONTROL"]).values
    X2 = X.values[use]
    y = stage.values[use]
    idx1 = np.where(y == "T1D")[0]
    idx0 = np.where(y == "CONTROL")[0]
    full = X2[idx1].mean(axis=0) - X2[idx0].mean(axis=0)
    full_sign = np.sign(full)
    signs = []
    for i in range(len(X2)):
        if y[i] == "T1D":
            ids1 = idx1[idx1 != i]
            ids0 = idx0
        else:
            ids1 = idx1
            ids0 = idx0[idx0 != i]
        if len(ids1) < 2 or len(ids0) < 2:
            continue
        diff = X2[ids1].mean(axis=0) - X2[ids0].mean(axis=0)
        signs.append(np.sign(diff) == full_sign)
    if not signs:
        return np.zeros(X.shape[1])
    return np.mean(np.vstack(signs), axis=0)

def bootstrap_enet_once(X, y, C, l1_ratio, seed):
    rng = np.random.default_rng(seed)
    # stratified bootstrap
    idx = []
    for cls in [0, 1]:
        ids = np.where(y == cls)[0]
        idx.extend(rng.choice(ids, size=len(ids), replace=True).tolist())
    idx = np.array(idx)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X[idx])
    model = LogisticRegression(
        penalty="elasticnet", solver="saga", C=C, l1_ratio=l1_ratio,
        max_iter=5000, random_state=seed
    )
    model.fit(Z, y[idx])
    return (np.abs(model.coef_.ravel()) > 1e-8).astype(float)

@dataclass
class FoldResult:
    repeat_fold: int
    auc: float
    ap: float
    n_train: int
    n_test_binary: int
    selected_genes: str

def discover_fold(Xtr: pd.DataFrame, mdtr: pd.DataFrame,
                  Xte: pd.DataFrame, mdte: pd.DataFrame,
                  n_candidates: int, n_boot: int, workers: int, seed: int):
    # train-only QC
    var = Xtr.var(axis=0).values
    finite = np.isfinite(var) & (var > 1e-8)
    genes = Xtr.columns[finite]
    Xtr = Xtr.loc[:, genes]
    Xte = Xte.loc[:, genes]

    # source-adjust using train only
    Xtr_r, Xte_r = residualize_train_test(Xtr, mdtr, Xte, mdte)

    g = hedges_g_vector(Xtr_r, mdtr["stage"])
    rho = stage_correlation_vector(Xtr_r, mdtr["stage_num"])
    lodo = lodo_sign_consistency(Xtr_r, mdtr["stage"])

    composite = (
        percentile_rank(np.abs(g)) +
        percentile_rank(np.abs(rho)) +
        percentile_rank(lodo)
    ) / 3.0

    stab_mask = lodo >= 0.80
    pool_idx = np.where(stab_mask)[0]
    if len(pool_idx) < 20:
        pool_idx = np.arange(len(genes))
    pool_idx = pool_idx[np.argsort(composite[pool_idx])[::-1][:min(n_candidates, len(pool_idx))]]
    cand_genes = genes[pool_idx].tolist()

    # binary fit set
    bin_mask = mdtr["stage"].isin(["T1D", "CONTROL"]).values
    y = (mdtr.loc[bin_mask, "stage"] == "T1D").astype(int).values
    Xc = Xtr_r.loc[bin_mask, cand_genes].values

    # tune elastic net once inside outer training
    scaler = StandardScaler()
    Z = scaler.fit_transform(Xc)
    try:
        cvm = LogisticRegressionCV(
            Cs=np.logspace(-2, 1, 8),
            cv=3,
            penalty="elasticnet",
            solver="saga",
            l1_ratios=[0.1, 0.5, 0.9],
            scoring="roc_auc",
            max_iter=5000,
            random_state=seed,
            n_jobs=1,
        )
        cvm.fit(Z, y)
        Cbest = float(np.ravel(cvm.C_)[0])
        # sklearn versions differ in the exposed attribute
        if hasattr(cvm, "l1_ratio_"):
            l1best = float(np.ravel(cvm.l1_ratio_)[0])
        elif hasattr(cvm, "l1_ratios_"):
            l1best = float(np.ravel(cvm.l1_ratios_)[0])
        else:
            l1best = 0.5
    except Exception:
        Cbest, l1best = 0.5, 0.5

    seeds = [seed + 1000 + i for i in range(n_boot)]
    sels = Parallel(n_jobs=workers, prefer="processes")(
        delayed(bootstrap_enet_once)(Xc, y, Cbest, l1best, s) for s in seeds
    )
    sel_freq = np.mean(np.vstack(sels), axis=0)

    comp_c = composite[pool_idx]
    final_rank = 0.55 * percentile_rank(sel_freq) + 0.45 * percentile_rank(comp_c)
    top4_idx = np.argsort(final_rank)[::-1][:4]
    selected = [cand_genes[i] for i in top4_idx]

    # final model in outer training
    Xfit = Xtr_r.loc[bin_mask, selected].values
    scaler2 = StandardScaler()
    Zfit = scaler2.fit_transform(Xfit)
    clf = LogisticRegression(
        penalty="l2", C=1.0, solver="liblinear", random_state=seed, max_iter=3000
    )
    clf.fit(Zfit, y)

    test_mask = mdte["stage"].isin(["T1D", "CONTROL"]).values
    yte = (mdte.loc[test_mask, "stage"] == "T1D").astype(int).values
    Xtest = Xte_r.loc[test_mask, selected].values
    p = clf.predict_proba(scaler2.transform(Xtest))[:, 1]
    auc = safe_auc(yte, p)
    ap = average_precision_score(yte, p) if len(np.unique(yte)) == 2 else np.nan

    discovery_table = pd.DataFrame({
        "gene": genes,
        "hedges_g": g,
        "stage_spearman": rho,
        "lodo_sign_consistency": lodo,
        "composite": composite,
    }).sort_values("composite", ascending=False)

    fold_sel = pd.DataFrame({
        "gene": cand_genes,
        "selection_frequency": sel_freq,
        "composite": comp_c,
        "final_rank": final_rank,
        "selected_final4": [g in selected for g in cand_genes]
    }).sort_values("final_rank", ascending=False)

    return auc, ap, selected, discovery_table, fold_sel

def nested_discovery(expr: pd.DataFrame, md: pd.DataFrame, out: Path,
                     splits=5, repeats=10, n_candidates=250, n_boot=50,
                     workers=6):
    y3 = md["stage"].map({"CONTROL":0, "AAB":1, "T1D":2}).values
    rskf = RepeatedStratifiedKFold(
        n_splits=splits, n_repeats=repeats, random_state=SEED
    )
    results = []
    all_selected = []
    fold_details = []

    for k, (itr, ite) in enumerate(rskf.split(expr, y3), start=1):
        Xtr, Xte = expr.iloc[itr].copy(), expr.iloc[ite].copy()
        mdtr, mdte = md.iloc[itr].copy(), md.iloc[ite].copy()
        log(f"NESTED fold {k}/{splits*repeats} train={len(itr)} test={len(ite)}")
        auc, ap, selected, disc, fsel = discover_fold(
            Xtr, mdtr, Xte, mdte,
            n_candidates=n_candidates, n_boot=n_boot,
            workers=workers, seed=SEED + k*97
        )
        results.append(FoldResult(
            repeat_fold=k, auc=auc, ap=ap,
            n_train=len(itr),
            n_test_binary=int(mdte["stage"].isin(["T1D","CONTROL"]).sum()),
            selected_genes=";".join(selected)
        ))
        all_selected.extend(selected)
        fsel["fold"] = k
        fold_details.append(fsel)
        log(f"NESTED fold {k}: AUC={auc:.4f} AP={ap:.4f} selected={selected}")

    res = pd.DataFrame([asdict(r) for r in results])
    res.to_csv(out / "02_NESTED_OUTER_METRICS.csv", index=False)

    freq = pd.Series(all_selected).value_counts().rename_axis("gene").reset_index(name="selected_count")
    freq["selection_frequency"] = freq["selected_count"] / (splits*repeats)
    for g in LOCKED_GENES:
        if g not in set(freq["gene"]):
            freq.loc[len(freq)] = [g, 0, 0.0]
    freq["locked_original_gene"] = freq["gene"].isin(LOCKED_GENES)
    freq = freq.sort_values(["selection_frequency","gene"], ascending=[False,True])
    freq.to_csv(out / "03_GENE_SELECTION_STABILITY.csv", index=False)

    pd.concat(fold_details, ignore_index=True).to_csv(
        out / "03B_FOLD_ELASTIC_NET_STABILITY.csv", index=False
    )

    # Figure: AUC distribution
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.hist(res["auc"].dropna(), bins=12)
    ax.axvline(0.5, linestyle="--")
    ax.axvline(res["auc"].median(), linestyle="-")
    ax.set_xlabel("Outer-fold AUC")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Fully nested discovery\nmedian AUC={res['auc'].median():.3f}")
    savefig(fig, out / "FIGURES" / "V3_Fig2A_nested_outer_AUC")

    # Figure: selection stability
    top = pd.concat([
        freq.head(16),
        freq[freq["gene"].isin(LOCKED_GENES)]
    ]).drop_duplicates("gene").sort_values("selection_frequency")
    fig, ax = plt.subplots(figsize=(12, max(8, 0.5*len(top)+2)))
    ax.barh(top["gene"], top["selection_frequency"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Outer-fold selection frequency")
    ax.set_title("Genome-wide discovery stability")
    savefig(fig, out / "FIGURES" / "V3_Fig2B_gene_selection_stability")

    return res, freq

# ---------------------------------------------------------------------
# LOCKED BETA-CELL MODEL
# ---------------------------------------------------------------------
def fit_locked_beta_weights(expr: pd.DataFrame, md: pd.DataFrame, out: Path):
    missing = [g for g in LOCKED_GENES if g not in expr.columns]
    if missing:
        raise ValueError(f"Beta-cell matrix missing locked genes: {missing}")

    mask = md["stage"].isin(["T1D","CONTROL"])
    X = expr.loc[mask, LOCKED_GENES].copy()
    y = (md.loc[mask, "stage"] == "T1D").astype(int).values

    # source adjustment on full discovery dataset only
    Xr, _ = residualize_train_test(X, md.loc[mask])
    scaler = StandardScaler()
    Z = scaler.fit_transform(Xr)
    clf = LogisticRegression(
        penalty="l2", C=1.0, solver="liblinear",
        random_state=SEED, max_iter=3000
    )
    clf.fit(Z, y)

    coef = clf.coef_.ravel().astype(float)
    if np.sum(np.abs(coef)) == 0:
        raise RuntimeError("All locked beta coefficients are zero.")
    norm_coef = coef / np.sum(np.abs(coef))

    # beta disease effects for direction audit
    g = hedges_g_vector(Xr, md.loc[mask, "stage"])
    weights = pd.DataFrame({
        "gene": LOCKED_GENES,
        "beta_standardized_logistic_coef": coef,
        "locked_weight_l1_normalized": norm_coef,
        "beta_hedges_g": g,
        "beta_effect_sign": np.sign(g).astype(int),
    })
    weights.to_csv(out / "04_LOCKED_BETA_WEIGHTS.csv", index=False)

    return dict(zip(LOCKED_GENES, norm_coef)), weights

def loo_zscore_target(X: pd.DataFrame):
    """
    Label-free leave-one-sample-out z-standardization.
    Each sample is standardized using mean/sd from all OTHER target samples.
    This avoids target-label refitting and avoids self-influence.
    """
    A = X.values.astype(float)
    n, p = A.shape
    Z = np.zeros_like(A, dtype=float)
    for i in range(n):
        other = np.delete(A, i, axis=0)
        mu = np.nanmean(other, axis=0)
        sd = np.nanstd(other, axis=0, ddof=1)
        sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
        Z[i] = (A[i] - mu) / sd
    return pd.DataFrame(Z, index=X.index, columns=X.columns)

def stratified_boot_auc(y, s, n_boot=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    out = []
    ids0 = np.where(y==0)[0]
    ids1 = np.where(y==1)[0]
    for _ in range(n_boot):
        idx = np.r_[rng.choice(ids0, len(ids0), replace=True),
                    rng.choice(ids1, len(ids1), replace=True)]
        out.append(roc_auc_score(y[idx], s[idx]))
    return np.asarray(out)

def permutation_auc(y, s, n_perm=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, s)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = roc_auc_score(rng.permutation(y), s)
    # directional test; score orientation was locked before seeing target labels
    p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    return obs, null, p

def external_validate(name: str, X: pd.DataFrame, meta: pd.DataFrame,
                      weights: dict, beta_weights_df: pd.DataFrame,
                      out: Path, n_boot=5000, n_perm=10000):
    X = X.loc[:, LOCKED_GENES].copy()
    Z = loo_zscore_target(X)
    w = np.array([weights[g] for g in LOCKED_GENES], float)
    score = Z.values @ w
    y = meta["y"].values.astype(int)

    auc, null, pperm = permutation_auc(y, score, n_perm=n_perm, seed=SEED+101)
    boots = stratified_boot_auc(y, score, n_boot=n_boot, seed=SEED+202)
    ci = np.quantile(boots, [0.025, 0.975])
    ap = average_precision_score(y, score)

    # gene-level external Hedges g, with NO reorientation based on target labels
    gg = hedges_g_vector(
        pd.DataFrame(X.values, index=X.index, columns=X.columns),
        pd.Series(np.where(y==1, "T1D", "CONTROL"), index=X.index)
    )
    beta_sign = beta_weights_df.set_index("gene").loc[LOCKED_GENES, "beta_effect_sign"].values
    ext_sign = np.sign(gg).astype(int)
    concord = np.mean(ext_sign == beta_sign)

    pred = pd.DataFrame({
        "sample_id": X.index,
        "label": y,
        "locked_score": score
    })
    for g in LOCKED_GENES:
        pred[f"{g}_raw"] = X[g].values
        pred[f"{g}_loo_z"] = Z[g].values
    pred.to_csv(out / f"05_{name}_ZERO_SUPERVISED_REFIT_SCORES.csv", index=False)

    gene_effect = pd.DataFrame({
        "gene": LOCKED_GENES,
        "external_hedges_g": gg,
        "external_sign": ext_sign,
        "beta_effect_sign": beta_sign,
        "direction_concordant": ext_sign == beta_sign,
    })
    gene_effect.to_csv(out / f"05_{name}_GENE_EFFECTS.csv", index=False)

    metric = pd.DataFrame([{
        "dataset": name,
        "n": len(y),
        "n_case": int(y.sum()),
        "n_control": int((1-y).sum()),
        "auc_locked_zero_supervised_refit": auc,
        "auc_boot_ci_low": ci[0],
        "auc_boot_ci_high": ci[1],
        "average_precision": ap,
        "permutation_p_direction_locked": pperm,
        "gene_direction_concordance": concord,
        "target_labels_used_for_gene_choice": False,
        "target_labels_used_for_weight_fit": False,
        "target_labels_used_for_score_orientation": False,
        "target_standardization": "leave-one-sample-out label-free z-score",
    }])
    metric.to_csv(out / f"05_{name}_METRICS.csv", index=False)

    # ROC
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.plot(fpr, tpr, linewidth=2.5)
    ax.plot([0,1], [0,1], linestyle="--")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title(
        f"{name}: locked zero-supervised-refit score\n"
        f"AUC={auc:.3f} ({ci[0]:.3f}–{ci[1]:.3f}), perm P={pperm:.4g}"
    )
    savefig(fig, out / "FIGURES" / f"V3_{name}_ROC")

    # Score distribution
    fig, ax = plt.subplots(figsize=(9, 8))
    vals0 = score[y==0]
    vals1 = score[y==1]
    ax.boxplot([vals0, vals1], labels=["non-HT","HT"], showfliers=False)
    rng = np.random.default_rng(SEED)
    x0 = 1 + rng.normal(0, 0.035, size=len(vals0))
    x1 = 2 + rng.normal(0, 0.035, size=len(vals1))
    ax.scatter(x0, vals0, s=35, alpha=0.75)
    ax.scatter(x1, vals1, s=35, alpha=0.75)
    ax.set_ylabel("Locked cross-tissue score")
    ax.set_title(f"{name}: target labels not used for score fitting")
    savefig(fig, out / "FIGURES" / f"V3_{name}_SCORE")

    return metric, gene_effect

# ---------------------------------------------------------------------
# OPTIONAL SINGLE-CELL LOCALIZATION
# ---------------------------------------------------------------------
def scrna_localization(h5ad_path: Path, weights: dict, out: Path):
    try:
        import anndata as ad
    except Exception as e:
        raise RuntimeError("anndata is required for --scrna. Install: pip install anndata scanpy") from e

    adata = ad.read_h5ad(h5ad_path)
    genes = canonicalize_genes(adata.var_names)
    idxmap = {}
    for i, g in enumerate(genes):
        if g not in idxmap:
            idxmap[g] = i
    missing = [g for g in LOCKED_GENES if g not in idxmap]
    if missing:
        raise ValueError(f"scRNA dataset missing locked genes: {missing}")

    obs = adata.obs.copy()
    cell_col = detect_col(obs, ["cell_type","celltype","cell type","annotation","cell_annotation"])
    disease_col = detect_col(obs, ["disease","condition","group","diagnosis","phenotype"], required=False)
    donor_col = detect_col(obs, ["donor","donor_id","subject","patient","participant"], required=False)

    Xsub = adata.X[:, [idxmap[g] for g in LOCKED_GENES]]
    if hasattr(Xsub, "toarray"):
        Xsub = Xsub.toarray()
    Xsub = np.asarray(Xsub, float)

    # gene-wise z across cells; used only for localization/descriptive scoring
    mu = np.nanmean(Xsub, axis=0)
    sd = np.nanstd(Xsub, axis=0, ddof=1)
    sd[sd < 1e-12] = 1
    Z = (Xsub - mu) / sd
    w = np.array([weights[g] for g in LOCKED_GENES])
    obs["locked_signature_score"] = Z @ w
    obs["cell_type_v3"] = obs[cell_col].astype(str)

    if disease_col:
        obs["disease_v3"] = obs[disease_col].astype(str)
    else:
        obs["disease_v3"] = "UNKNOWN"
    if donor_col:
        obs["donor_v3"] = obs[donor_col].astype(str)
    else:
        obs["donor_v3"] = np.arange(len(obs)).astype(str)

    summary = obs.groupby(["cell_type_v3","disease_v3"])["locked_signature_score"].agg(
        ["count","mean","median","std"]
    ).reset_index()
    summary.to_csv(out / "06_SCRNA_CELLTYPE_SIGNATURE_SUMMARY.csv", index=False)

    top = summary.groupby("cell_type_v3")["count"].sum().sort_values(ascending=False).head(20).index
    q = summary[summary["cell_type_v3"].isin(top)].copy()
    pivot = q.pivot_table(index="cell_type_v3", columns="disease_v3",
                          values="median", aggfunc="mean")
    pivot.to_csv(out / "06_SCRNA_CELLTYPE_SIGNATURE_MEDIAN_MATRIX.csv")

    fig, ax = plt.subplots(figsize=(13, max(8, 0.45*len(pivot)+2)))
    vals = pivot.mean(axis=1).sort_values()
    ax.barh(vals.index, vals.values)
    ax.set_xlabel("Median locked signature score")
    ax.set_title("Thyroid single-cell localization")
    savefig(fig, out / "FIGURES" / "V3_Fig6_scRNA_celltype_localization")

    # follicular keyword audit
    follic = summary[summary["cell_type_v3"].str.lower().str.contains(
        "follic|thyrocy|epithel", regex=True
    )]
    follic.to_csv(out / "06_SCRNA_FOLLICULAR_ONLY.csv", index=False)

    return summary, follic

# ---------------------------------------------------------------------
# QC / GATES / MANIFEST
# ---------------------------------------------------------------------
def write_manifest(paths: dict, out: Path):
    rows = []
    for k, p in paths.items():
        if p is None:
            continue
        p = Path(p)
        if p.exists() and p.is_file():
            rows.append({
                "role": k,
                "path": str(p.resolve()),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    pd.DataFrame(rows).to_csv(out / "00_INPUT_MANIFEST_SHA256.csv", index=False)

def build_gate(nested_metrics, stability, ext_metrics, scrna_done, out: Path):
    gates = []

    nested_median = float(nested_metrics["auc"].median())
    gates.append({
        "gate":"nested_discovery_generalization",
        "value":nested_median,
        "criterion":">=0.75",
        "pass":nested_median >= 0.75
    })

    st = stability.set_index("gene")["selection_frequency"].reindex(LOCKED_GENES).fillna(0)
    stable_n = int((st >= 0.50).sum())
    gates.append({
        "gate":"original_locked_gene_stability",
        "value":stable_n,
        "criterion":">=3 of 4 genes selected in >=50% outer folds",
        "pass":stable_n >= 3
    })

    if ext_metrics:
        for m in ext_metrics:
            r = m.iloc[0]
            gates.append({
                "gate":f"{r['dataset']}_locked_external",
                "value":float(r["auc_locked_zero_supervised_refit"]),
                "criterion":"AUC>=0.70 and directional permutation P<0.05",
                "pass":(
                    float(r["auc_locked_zero_supervised_refit"]) >= 0.70 and
                    float(r["permutation_p_direction_locked"]) < 0.05
                )
            })
            gates.append({
                "gate":f"{r['dataset']}_gene_direction",
                "value":float(r["gene_direction_concordance"]),
                "criterion":">=0.75",
                "pass":float(r["gene_direction_concordance"]) >= 0.75
            })

    gates.append({
        "gate":"thyroid_target_cell_localization",
        "value":"DONE" if scrna_done else "NOT_RUN",
        "criterion":"supportive for strongest cross-target-cell claim; otherwise claim must remain cross-tissue",
        "pass":bool(scrna_done)
    })

    gdf = pd.DataFrame(gates)
    gdf.to_csv(out / "99_V3_CLAIM_GATES.csv", index=False)

    required = gdf[~gdf["gate"].eq("thyroid_target_cell_localization")]
    n_pass = int(required["pass"].sum())
    n_total = len(required)
    if n_total > 0 and n_pass == n_total and scrna_done:
        final = "GO_STRONG_CROSS_TARGET_CELL"
    elif n_total > 0 and n_pass == n_total:
        final = "GO_CROSS_TISSUE_ONLY"
    elif nested_median >= 0.65:
        final = "REFRAME_BIOLOGICAL_STATE_NOT_CLASSIFIER"
    else:
        final = "HOLD_SIGNATURE_CLAIM"

    with (out / "V3_MASTER_SUMMARY.txt").open("w", encoding="utf-8") as f:
        f.write(f"FINAL_GATE={final}\n")
        f.write(f"NESTED_MEDIAN_AUC={nested_median:.6f}\n")
        f.write(f"LOCKED_GENES_SELECTION_FREQ={json.dumps(st.to_dict(), ensure_ascii=False)}\n")
        f.write(f"SCRNA_DONE={scrna_done}\n")
        f.write("\nInterpretation rules:\n")
        f.write("- Do not call thyroid testing external validation of an unchanged classifier unless the score and weights were locked in beta cells.\n")
        f.write("- Target labels must not be used to choose genes, coefficients, score direction, or cutoff.\n")
        f.write("- If scRNA localization is absent, use 'cross-tissue' rather than 'cross-target-cell' language.\n")
        f.write("- A target AUC below 0.5 must not be flipped post hoc.\n")
    return final, gdf

# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(Path.home() / "Desktop" / "26.09.11 소아당뇨 ADDS"))
    ap.add_argument("--out", type=str, default=None)

    ap.add_argument("--beta-expr", type=str, default=None)
    ap.add_argument("--beta-meta", type=str, default=None)

    ap.add_argument("--hra-expr", type=str, default=None)
    ap.add_argument("--hra-meta", type=str, default=None)

    ap.add_argument("--gse-expr", type=str, default=None)
    ap.add_argument("--gse-meta", type=str, default=None)

    ap.add_argument("--scrna", type=str, default=None)

    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap-selection", type=int, default=50)
    ap.add_argument("--candidate-genes", type=int, default=250)
    ap.add_argument("--external-bootstrap", type=int, default=5000)
    ap.add_argument("--external-permutations", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=max(1, min(8, int((os.cpu_count() or 8)*0.30))))
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / DEFAULT_OUTNAME
    out.mkdir(parents=True, exist_ok=True)
    (out / "FIGURES").mkdir(parents=True, exist_ok=True)
    logfile = out / "V3_RUN.log"

    log("="*72, logfile)
    log("T1D–AITD V3 REANALYSIS START", logfile)
    log(f"ROOT={root}", logfile)
    log(f"OUTPUT={out}", logfile)
    log(f"WORKERS={args.workers}", logfile)
    log(f"LOCKED_GENES={LOCKED_GENES}", logfile)

    cand = scan_candidates(root)
    cand.to_csv(out / "00_INPUT_CANDIDATES.tsv", sep="\t", index=False)

    beta_expr = Path(args.beta_expr) if args.beta_expr else choose_unambiguous(cand, "beta", False)
    beta_meta = Path(args.beta_meta) if args.beta_meta else choose_unambiguous(cand, "beta", True)
    hra_expr = Path(args.hra_expr) if args.hra_expr else choose_unambiguous(cand, "hra", False)
    hra_meta = Path(args.hra_meta) if args.hra_meta else choose_unambiguous(cand, "hra", True)
    gse_expr = Path(args.gse_expr) if args.gse_expr else choose_unambiguous(cand, "gse", False)
    gse_meta = Path(args.gse_meta) if args.gse_meta else choose_unambiguous(cand, "gse", True)
    scrna = Path(args.scrna) if args.scrna else None

    resolved = {
        "beta_expr": beta_expr, "beta_meta": beta_meta,
        "hra_expr": hra_expr, "hra_meta": hra_meta,
        "gse_expr": gse_expr, "gse_meta": gse_meta,
        "scrna": scrna
    }
    with (out / "00_RESOLVED_INPUTS.txt").open("w", encoding="utf-8") as f:
        for k,v in resolved.items():
            f.write(f"{k}={v}\n")
    write_manifest(resolved, out)

    if beta_expr is None or beta_meta is None:
        log("SAFE_STOP: beta expression/metadata not unambiguously identified.", logfile)
        log(f"Inspect {out / '00_INPUT_CANDIDATES.tsv'} and rerun with --beta-expr and --beta-meta.", logfile)
        sys.exit(2)

    # Stage 1: beta data
    log("STAGE 1: load beta-cell donor data", logfile)
    expr, md = prepare_beta(beta_expr, beta_meta)
    md.to_csv(out / "01_BETA_DONOR_METADATA_LOCKED.csv")
    pd.DataFrame({
        "metric":["n_donors","n_genes","n_control","n_aab","n_t1d"],
        "value":[len(md), expr.shape[1],
                 int((md.stage=="CONTROL").sum()),
                 int((md.stage=="AAB").sum()),
                 int((md.stage=="T1D").sum())]
    }).to_csv(out / "01_BETA_DATASET_SUMMARY.csv", index=False)
    log(f"BETA donors={len(md)} genes={expr.shape[1]} stages={md.stage.value_counts().to_dict()}", logfile)

    # Stage 2: full nested discovery
    log("STAGE 2: fully nested genome-wide discovery", logfile)
    nested_metrics, stability = nested_discovery(
        expr, md, out,
        splits=args.splits,
        repeats=args.repeats,
        n_candidates=args.candidate_genes,
        n_boot=args.bootstrap_selection,
        workers=args.workers
    )
    log(f"NESTED median AUC={nested_metrics.auc.median():.4f}", logfile)

    # Stage 3: locked panel weights derived only in beta cells
    log("STAGE 3: fit locked beta-cell weights", logfile)
    weights, weights_df = fit_locked_beta_weights(expr, md, out)
    log(f"LOCKED WEIGHTS={weights}", logfile)

    ext_metrics = []

    # Stage 4: HRA001684
    if hra_expr is not None and hra_meta is not None:
        log("STAGE 4: HRA001684 zero-supervised-refit validation", logfile)
        Xh, mh = prepare_external(hra_expr, hra_meta)
        m, ge = external_validate(
            "HRA001684", Xh, mh, weights, weights_df, out,
            n_boot=args.external_bootstrap,
            n_perm=args.external_permutations
        )
        ext_metrics.append(m)
        log(f"HRA001684 metrics={m.iloc[0].to_dict()}", logfile)
    else:
        log("STAGE 4 HOLD: HRA001684 expression/meta not resolved.", logfile)

    # Stage 5: GSE138198
    if gse_expr is not None and gse_meta is not None:
        log("STAGE 5: GSE138198 second zero-supervised-refit validation", logfile)
        Xg, mg = prepare_external(gse_expr, gse_meta)
        m, ge = external_validate(
            "GSE138198", Xg, mg, weights, weights_df, out,
            n_boot=args.external_bootstrap,
            n_perm=args.external_permutations
        )
        ext_metrics.append(m)
        log(f"GSE138198 metrics={m.iloc[0].to_dict()}", logfile)
    else:
        log("STAGE 5 HOLD: GSE138198 expression/meta not resolved.", logfile)

    # Stage 6: optional scRNA localization
    scrna_done = False
    if scrna is not None:
        log("STAGE 6: thyroid single-cell localization", logfile)
        try:
            summary, follic = scrna_localization(scrna, weights, out)
            scrna_done = True
            log(f"scRNA complete: celltype groups={summary.cell_type_v3.nunique()}, follicular_rows={len(follic)}", logfile)
        except Exception as e:
            log(f"STAGE 6 HOLD: {type(e).__name__}: {e}", logfile)
    else:
        log("STAGE 6 HOLD: --scrna not supplied.", logfile)

    # Stage 7: combined external metrics
    if ext_metrics:
        allm = pd.concat(ext_metrics, ignore_index=True)
        allm.to_csv(out / "07_EXTERNAL_VALIDATION_SUMMARY.csv", index=False)

    # Stage 8: gates
    log("STAGE 8: claim gates", logfile)
    final_gate, gates = build_gate(nested_metrics, stability, ext_metrics, scrna_done, out)
    log(f"FINAL_GATE={final_gate}", logfile)

    # output hashes
    outs = []
    for p in out.rglob("*"):
        if p.is_file() and p.name != "99_OUTPUT_MANIFEST_SHA256.csv":
            try:
                outs.append({
                    "path": str(p.relative_to(out)),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p)
                })
            except Exception:
                pass
    pd.DataFrame(outs).to_csv(out / "99_OUTPUT_MANIFEST_SHA256.csv", index=False)

    log("T1D–AITD V3 REANALYSIS COMPLETE", logfile)
    log(f"RESULTS={out}", logfile)

if __name__ == "__main__":
    main()
