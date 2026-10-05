#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", type=Path, required=True)
    ap.add_argument("--signature", type=Path, default=Path("data/processed/single_cell_signature.tsv"))
    ap.add_argument("--donor-col", default="donor")
    ap.add_argument("--celltype-col", default="cell_type")
    ap.add_argument("--output", type=Path, default=Path("results/SINGLE_CELL_DONOR_CELLTYPE_SIGNATURE.tsv"))
    args = ap.parse_args()

    if not args.h5ad.exists() or not args.signature.exists():
        raise SystemExit("SAFE_STOP: h5ad and frozen signature table are both required.")

    import anndata as ad
    from scipy import sparse

    sig = pd.read_csv(args.signature, sep="\t")
    if not {"gene","weight"} <= set(sig.columns):
        raise SystemExit("Signature must contain gene and weight columns.")

    adata = ad.read_h5ad(args.h5ad)
    for c in [args.donor_col, args.celltype_col]:
        if c not in adata.obs:
            raise SystemExit(f"{c!r} not found in adata.obs")

    available = sig[sig["gene"].isin(adata.var_names)].copy()
    if available.empty:
        raise SystemExit("None of the signature genes are present.")
    idx = [adata.var_names.get_loc(g) for g in available["gene"]]
    X = adata.X[:, idx]
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=float)

    # Target-label-free gene standardization across all cells for localization only.
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    score = Z @ available["weight"].to_numpy(float)

    tab = adata.obs[[args.donor_col,args.celltype_col]].copy()
    tab["signature_score"] = score
    out = (tab.groupby([args.donor_col,args.celltype_col], observed=True)
              .agg(n_cells=("signature_score","size"),
                   mean_signature=("signature_score","mean"),
                   median_signature=("signature_score","median"))
              .reset_index())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
