# Result 3 pharmacological analysis — Methods

## LINCS signature reversal
LINCS Level-5 perturbational profiles from GSE92742 and GSE70138 were queried against the prespecified T1D-associated beta-cell disease vector. Weighted cosine reversal was calculated over N=100, 250 and 500 disease-gene sets; positive values indicate movement opposite to the disease state. The median of N100/N250/N500 reversal scores was used as the consensus reversal score.

Only `trt_cp` profiles were used for compound ranking. Vehicle/control perturbations were excluded. Multiple BRD identifiers were collapsed by canonical perturbagen name.

## Cross-release aggregation
Profiles were summarized within each release at canonical compound level. Eligibility required representation in both releases, at least six profiles and at least two distinct cellular contexts. Robust reversers required positive median reversal in both releases.

## MoA and target enrichment
Annotations were derived from the Broad Drug Repurposing Hub. One-sided Fisher exact tests were performed against the matched eligible two-release background, followed by Benjamini–Hochberg correction.

## Prespecified JAK/TYK2 anchors
JAK-pathway compounds were examined independently of the unbiased ranking. Absence from a release was treated as lack of representation rather than evidence of no effect.

## GSE190726 TYK2 validation
Processed differential-expression results were used to evaluate S6 human beta-like cells. Primary contrasts were WT+IFNα versus WT control and TYK2-KO+IFNα versus WT+IFNα. HLA class-I, immunoproteasome and type-I interferon-response modules were assessed using oriented log fold-change, anti-cosine reversal and projection-based rescue fraction.

These analyses were interpreted as directional mechanistic validation; individual cells were not treated as independent biological replicates.

## Analytical boundary
LINCS connectivity reversal was not interpreted as proof of therapeutic efficacy. The locked DMRTA1/PNOC/GTF2H1/RELL1 panel was not considered a pharmacodynamic marker because its components did not show significant normalization in the TYK2 perturbation dataset.
