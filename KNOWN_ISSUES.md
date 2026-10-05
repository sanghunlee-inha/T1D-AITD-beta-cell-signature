# Known issues / items to verify before public release

1. **B-cell gene count**
   - Retained systemic competitive-null table: 14 mapped genes.
   - Manuscript HRA matched-null wording: 15-gene B-cell program.
   - Action: add the original prespecified 15-gene list plus per-dataset mapping/availability table.

2. **Matched-gene null generation**
   - This repository includes the null-distribution evaluator.
   - The exact historical gene-matching strata/rules should be copied from the original analysis environment before claiming raw-to-result regeneration.

3. **Spatial T8/T9 aggregation**
   - The current manuscript explicitly identifies T8 and T9 as B/plasma-cell-associated topics.
   - The script reports both the mean and sum of T8/T9 HT-control contrasts and exact one-/two-sided permutation probabilities so the historical aggregation convention can be verified rather than assumed.

4. **Package lock**
   - Python 3.11.16 is fixed from the analysis record.
   - Exact historical package versions should be exported from the original environment if still available.
