# T1D–HT B-cell program: reproducibility code

Code release accompanying the manuscript:

**Cross-Tissue Preservation and Spatial Localization of a Systemic B-Cell Program in Type 1 Diabetes and Hashimoto Thyroiditis**

Authors: Eun Young Joo and Sang Hun Lee

## Scope

This repository implements the statistical/reproducibility layer described in the manuscript:

1. Random-effects meta-analysis of prespecified immune programs across GSE30210, GSE9006, and GSE156035.
2. HC3 regression for cross-tissue evaluation in HRA001684.
3. Evaluation of competitive matched-gene null distributions.
4. Exact slide-label permutation for the GSE248205 spatial analysis.
5. External topic matching to GSE230424 by cosine similarity.
6. Donor-aware single-cell localization summaries for GSE192580.
7. Leave-one-slide-out H&E added-value summaries using Spearman correlation.
8. Audit against the numerical results reported in the manuscript.

No participant-level private data are distributed here. Public source data remain under their original repository accessions.

## Public datasets

- GSE30210 — systemic T1D transcriptomics
- GSE9006 — systemic T1D transcriptomics
- GSE156035 — systemic T1D transcriptomics
- HRA001684 — bulk thyroid RNA-seq, HT and non-HT
- GSE192580 — thyroid single-cell RNA-seq
- GSE248205 — discovery spatial transcriptomics
- GSE230424 — external spatial transcriptomics

## Python

The manuscript reports **Python 3.11.16**.

The repository provides a compatible environment specification. Because the exact historical package lock file was not available in the manuscript text, package versions are constrained rather than falsely presented as the original frozen package versions. Before archival/Zenodo release, replace them with the original `pip freeze` if that environment is still available.

## Quick start

```bash
conda env create -f environment.yml
conda activate t1d_ht_bcell
python scripts/01_t1d_random_effects_meta.py
python scripts/99_audit_expected_results.py
```

The meta-analysis script is immediately runnable because the retained cohort-level effect table is included in `data/derived/t1d_pathway_cohort_effects.tsv`.

The remaining scripts intentionally **safe-stop** if the required processed public-data table is not present. This prevents fabrication or silent substitution of unpublished intermediate data.

## Required processed input schemas

Templates are provided in `data/templates/`.

- `hra001684_scores.tsv`: `sample_id`, `ht`, `bcell_score`, and optionally `age`
- `matched_null_statistics.tsv`: one column named `stat`
- `gse248205_slide_topics.tsv`: `slide_id`, `disease`, `T1` ... `T12`
- `discovery_topic_loadings.tsv` / `external_topic_loadings.tsv`: first column `gene`, remaining columns topics
- `single_cell_signature.tsv`: `gene`, `weight`
- `he_predictions.tsv`: `slide_id`, `topic`, `observed`, `rna_only`, `rna_he`

## Prespecified spatial topics

For the current manuscript wording, **T8 and T9 are explicitly treated as the prespecified B/plasma-cell-associated spatial topics** in the Figure 2E analysis. The spatial script therefore defaults to `T8 T9`, but the topic identities remain user-overridable from the command line.

## Important gene-count provenance note

The retained cross-cohort systemic competitive-null output reports **14 mapped genes** for `B_CELL`, whereas the manuscript's HRA001684 matched-null analysis refers to a **15-gene B-cell program**. These values are not silently forced to agree here. A prespecified program can contain 15 genes while only 14 are mapped/available in a particular cross-platform analysis. The exact gene membership and dataset-specific mapping table should be added before public archival.

## Expected manuscript results

The audit file stores the reported targets, including:

- B-cell pooled Hedges' g = 0.514716 (reported 0.51)
- 95% CI = 0.177885 to 0.851547
- BH q = 0.021948 (reported 0.022)
- I² = 0%
- HRA001684 adjusted beta = 2.70, 95% CI 2.41–2.99
- HRA matched-null empirical P = 2.0e-5
- Spatial T8/T9 aggregate difference = 0.139
- Exact slide-label permutation P = 0.10

## Reproducibility principle

Participant identity is preserved for repeated-measure analyses, donor identity is preserved for single-cell summaries, and slide identity is preserved for spatial inference. Individual cells and spatial spots are never treated as independent disease-level replicates.
