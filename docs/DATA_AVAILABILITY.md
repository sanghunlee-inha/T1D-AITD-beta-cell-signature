# Data availability

This repository is intended to contain analysis code and permitted derived outputs, not restricted participant-level data.

## Public molecular resources

The manuscript uses public molecular resources from repositories including:

- GEO / NCBI Gene Expression Omnibus
- Human Pancreas Analysis Program / PanKbase
- LINCS L1000
- HRA001684
- GSE138198
- GSE190726

Accession-specific download and preprocessing steps should be documented with the final release.

## T1D Exchange Registry

Participant-level T1D Exchange Registry data are subject to the applicable data-use agreement and should **not** be redistributed through this public GitHub repository.

Only non-identifiable aggregate results, code, and documentation permitted by the data-use conditions should be made public.

## Frozen transfer principle

Target labels must not be used to:
- choose the four genes;
- re-estimate beta-cell coefficients;
- reverse score direction;
- flip AUCs after observing thyroid labels.

This rule is part of the scientific design, not merely an implementation detail.
