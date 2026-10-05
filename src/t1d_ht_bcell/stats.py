from __future__ import annotations

import itertools
import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def dersimonian_laird(yi: Sequence[float], vi: Sequence[float]) -> dict:
    """Inverse-variance random-effects meta-analysis using DerSimonian-Laird tau²."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    if yi.ndim != 1 or len(yi) < 2 or len(yi) != len(vi):
        raise ValueError("yi and vi must be 1D arrays of equal length, k >= 2")
    if np.any(~np.isfinite(yi)) or np.any(~np.isfinite(vi)) or np.any(vi <= 0):
        raise ValueError("Effects must be finite and variances must be finite and > 0.")

    k = len(yi)
    w = 1.0 / vi
    mu_fixed = np.sum(w * yi) / np.sum(w)
    Q = float(np.sum(w * (yi - mu_fixed) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0

    wr = 1.0 / (vi + tau2)
    mu = float(np.sum(wr * yi) / np.sum(wr))
    se = float(np.sqrt(1.0 / np.sum(wr)))
    z = mu / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    ci_low = mu - 1.96 * se
    ci_high = mu + 1.96 * se
    I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0

    return {
        "k": k,
        "meta_hedges_g": mu,
        "meta_se": se,
        "meta_ci_low": ci_low,
        "meta_ci_high": ci_high,
        "meta_z": z,
        "meta_p": p,
        "Q": Q,
        "Q_df": df,
        "tau2_DL": tau2,
        "I2_percent": I2,
    }


def bh_adjust(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    return multipletests(p, method="fdr_bh")[1]


def empirical_p(null: Sequence[float], observed: float, two_sided: bool = False,
                plus_one: bool = True) -> float:
    arr = np.asarray(null, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Null distribution is empty.")
    if two_sided:
        hits = np.sum(np.abs(arr) >= abs(observed))
    else:
        hits = np.sum(arr >= observed)
    return float((hits + int(plus_one)) / (arr.size + int(plus_one)))


def exact_slide_label_permutation(
    values: pd.DataFrame,
    disease: Sequence[int],
    topic_cols: Sequence[str],
    n_case: int,
) -> pd.DataFrame:
    """
    Enumerate all slide-level disease assignments with n_case case slides.
    Returns each assignment and topic-specific case-control contrasts.
    """
    X = values.loc[:, list(topic_cols)].to_numpy(float)
    disease = np.asarray(disease, dtype=int)
    n = len(disease)
    if X.shape[0] != n:
        raise ValueError("Topic table and disease labels have different lengths.")
    if not (0 < n_case < n):
        raise ValueError("n_case must be between 1 and n-1.")

    rows = []
    for case_idx in itertools.combinations(range(n), n_case):
        y = np.zeros(n, dtype=int)
        y[list(case_idx)] = 1
        d = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
        row = {"case_indices": ",".join(map(str, case_idx))}
        row.update({t: float(v) for t, v in zip(topic_cols, d)})
        row["aggregate_mean"] = float(np.mean(d))
        row["aggregate_sum"] = float(np.sum(d))
        rows.append(row)
    return pd.DataFrame(rows)
