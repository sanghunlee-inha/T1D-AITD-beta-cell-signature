#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discovery", type=Path, default=Path("data/processed/discovery_topic_loadings.tsv"))
    ap.add_argument("--external", type=Path, default=Path("data/processed/external_topic_loadings.tsv"))
    ap.add_argument("--output", type=Path, default=Path("results/EXTERNAL_TOPIC_COSINE_MAPPING.tsv"))
    args = ap.parse_args()

    if not args.discovery.exists() or not args.external.exists():
        raise SystemExit(
            "SAFE_STOP: topic loading matrices are missing. "
            "Use the templates in data/templates/ and preserve RNA-first topic definitions."
        )

    A = pd.read_csv(args.discovery, sep="\t").set_index("gene")
    B = pd.read_csv(args.external, sep="\t").set_index("gene")
    genes = A.index.intersection(B.index)
    if len(genes) < 10:
        raise SystemExit(f"Only {len(genes)} common genes; verify harmonization.")

    sim = cosine_similarity(A.loc[genes].T.to_numpy(float), B.loc[genes].T.to_numpy(float))
    rows = []
    for i, ta in enumerate(A.columns):
        j = int(np.nanargmax(sim[i]))
        rows.append({
            "discovery_topic": ta,
            "external_topic": B.columns[j],
            "cosine_similarity": float(sim[i,j]),
            "n_common_genes": len(genes)
        })
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
