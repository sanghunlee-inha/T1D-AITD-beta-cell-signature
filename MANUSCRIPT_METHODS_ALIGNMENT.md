# Manuscript-to-code alignment

| Manuscript method | Repository implementation |
|---|---|
| 4.3 Cross-cohort systemic T1D programs | `scripts/01_t1d_random_effects_meta.py` |
| 4.4 Cross-tissue HT evaluation | `scripts/02_ht_hc3_regression.py` |
| 4.4 Competitive matched-gene null | `scripts/03_matched_gene_null.py` |
| 4.5 Spatial frozen-score comparison / exact label reassignment | `scripts/04_spatial_exact_permutation.py` |
| 4.6 Single-cell localization | `scripts/06_single_cell_localization.py` |
| 4.8 External spatial topic mapping | `scripts/05_external_topic_mapping.py` |
| 4.9 H&E added-value analysis | `scripts/07_he_added_value.py` |
| 4.11 Reproducibility audit | `scripts/99_audit_expected_results.py` |

## Boundaries

This release does not claim that missing raw-to-processed transformations were reconstructed from prose alone. Where the original processed table is required, the corresponding script fails with an explicit message rather than guessing.
