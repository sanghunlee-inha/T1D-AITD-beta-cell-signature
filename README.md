# T1D–AITD beta-cell signature: cross-source robustness and cross-tissue directionality

This repository accompanies the manuscript:

**Cross-source robustness but non-conserved cross-tissue orientation of a beta-cell-derived four-gene signature in type 1 diabetes and autoimmune thyroid disease**

## Study question

The study asks three analytically distinct questions:

1. **Mechanistic tractability** — does the human T1D-associated beta-cell state contain an interferon-centred programme with independently supported pathway dependence?
2. **Molecular transportability** — does a prespecified beta-cell-derived four-gene score remain robust across independent beta-cell sources, and what happens to its disease orientation after frozen transfer to thyroid datasets?
3. **Clinical relevance** — does thyroid autoimmunity in paediatric T1D have longitudinal clinical consequences?

The analytical design explicitly separates these questions and prohibits target-tissue label leakage, target-label refitting, coefficient re-estimation, and post hoc AUC direction flipping in frozen thyroid transfer.

## Main findings represented by the current V3 release

- Prespecified panel: **DMRTA1, PNOC, GTF2H1, RELL1**
- Harmonised beta-cell cohort: **71 donors** (38 control, 19 AAB, 14 T1D)
- Primary supervised T1D-vs-control analysis: **N=52**
- Frozen FULL4 out-of-fold AUC: **0.934** (95% CI 0.857–0.985)
- Bidirectional leave-source-out AUCs: **1.000** and **0.870** (mean 0.935)
- Matched random four-gene panels: **2,000**; empirical **P=0.00050**
- Fully nested de novo rediscovery: locked genes selected **0/150 outer models**
- HRA001684 frozen FULL4: **AUC=0.071** (95% CI 0.017–0.144), inverse to the beta-cell direction
- GSE138198 frozen FULL4: **AUC=0.458** (95% CI 0.167–0.771), no significant directional transfer
- Direction-locked dual-engine perturbation: **Spearman rho=0.929**, robust failure **0.62%** across 100,000 virtual beta-cell states
- Independent TYK2 perturbation reversed **94.4% HLA-I**, **97.8% immunoproteasome**, and **90.8% type-I IFN** responses

## Repository structure

```text
src/
  analysis/       core V3 nested-discovery and frozen-transfer analyses
  data/           input reconstruction / audit helpers
  perturbation/   perturbation modelling components currently available
  figures/        figure-generation scripts
configs/          analysis configuration templates
scripts/          portable PowerShell launchers and public-data helper
figures/          representative manuscript figures
docs/             reproducibility, data-availability, and release notes
```

## Important reproducibility note

This package contains the analysis files available in the current V3 working set. It is **not yet the final archival release**. Before making the repository public, add the exact source files used for:

- the final **C17_50 direction-locked dual-engine runner**;
- the upstream **LINCS scoring / MoA enrichment** analysis that produced the manuscript Fig. 3 statistics;
- the exact **TYK2 module-reversal** analysis script;
- the final **T1D Exchange paediatric cross-sectional and longitudinal** analysis scripts;
- any final Fig. 1 and Fig. 7/8A–F figure-generation scripts not already represented here.

See `docs/RELEASE_CHECKLIST.md` and `docs/CODE_MANIFEST.tsv`.

## Environment

Recommended: Python 3.11.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

For exact archival reproducibility, capture the final environment used for the submitted analyses (for example, `pip freeze > environment.lock.txt`) and archive it with the code release.

## Running the core V3 analysis

```powershell
cd T1D-AITD-beta-cell-signature
python .\src\analysis\T1D_AITD_V3_REANALYSIS.py --root .
```

The script is designed to stop safely rather than guess when required inputs cannot be unambiguously resolved. Explicit input paths are recommended for the final archival run.

## Data

Raw molecular datasets should not be redistributed if repository or source terms prohibit redistribution. The repository should instead provide accession numbers, download instructions, and derived non-identifiable outputs where permitted.

Public resources used in the manuscript include GEO, HPAP/PanKbase, HRA001684, and LINCS. T1D Exchange participant-level data are governed by the applicable data-use agreement and must not be uploaded to this public repository.

See `docs/DATA_AVAILABILITY.md`.

## Claim boundary

The current evidence supports:

- robust transportability of a **prespecified beta-cell score across beta-cell sources**;
- **non-conserved directional behaviour across thyroid contexts**;
- an independently supported **IFN–JAK/TYK2–HLA-I mechanistic programme**;
- independent longitudinal clinical relevance of thyroid autoimmunity in paediatric T1D.

It does **not** support:

- a universal organ-independent thyroid classifier;
- post hoc flipping of inverse thyroid AUCs into successful validation;
- stable de novo rediscovery of the same four genes;
- equivalence of genetic TYK2 loss with pharmacological or clinical efficacy;
- prospective validation of the four-gene score in the T1D Exchange cohort.

## Contact

For manuscript correspondence and access questions, use the corresponding-author information in the submitted manuscript.

