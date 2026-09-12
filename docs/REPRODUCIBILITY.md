# Reproducibility guide

## Analysis levels

### 1. Beta-cell source reconstruction
Reconstruct donor-level beta-cell profiles using the same prespecified inclusion criterion across sources.

### 2. Prespecified FULL4 analysis
Evaluate DMRTA1, PNOC, GTF2H1 and RELL1 as a frozen panel using donor-level out-of-fold and true leave-source-out procedures.

### 3. Fully nested de novo audit
Repeat every label-dependent discovery step inside outer training folds. The locked four-gene identities must not be supplied to the selector.

### 4. Frozen thyroid transfer
Apply beta-cell-derived scoring rules without supervised target-tissue refitting, coefficient re-estimation, or post hoc direction flipping.

### 5. Mechanistic analysis
Treat LINCS broad transcriptomic reversal and TYK2 pathway dependence as distinct analyses.

### 6. Clinical analysis
Treat T1D Exchange thyroid outcomes as independent clinical relevance analyses. The four genes were not measured in that registry cohort.

## Independent statistical unit

Use donor/sample/participant as the independent unit, as appropriate. Do not treat individual single cells as independent biological replicates for donor-level inference.

## Archival release

Before Zenodo deposition, archive:
- source code commit hash;
- exact environment lock;
- input accession list and checksums where permitted;
- machine-readable metric lock;
- figure-generation scripts;
- claim-boundary statement.
