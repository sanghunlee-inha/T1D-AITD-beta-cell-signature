$ErrorActionPreference="Stop"
$ProjectRoot="D:\26.08.20 소아 당뇨 면역원성 갑상선질환 마커 분석\C17_49_FIG3_DEEP_PHARMACOLOGY"
$RepoRoot=Join-Path $env:USERPROFILE "T1D-AITD-beta-cell-signature"

if (-not (Test-Path $RepoRoot)) {
    git clone "https://github.com/sanghunlee-inha/T1D-AITD-beta-cell-signature.git" $RepoRoot
}
git -C $RepoRoot pull

$R3=Join-Path $RepoRoot "public_outputs\result3_pharmacology"
$C3=Join-Path $RepoRoot "code\result3_pharmacology"
New-Item -ItemType Directory -Force -Path $R3,$C3 | Out-Null

$results=@(
"$ProjectRoot\RESULTS\03B_CANONICAL_COMPOUND_AGGREGATION\01_CANONICAL_BY_RELEASE.csv",
"$ProjectRoot\RESULTS\03B_CANONICAL_COMPOUND_AGGREGATION\02_CANONICAL_ALL.csv",
"$ProjectRoot\RESULTS\03B_CANONICAL_COMPOUND_AGGREGATION\03_CANONICAL_ELIGIBLE_BACKGROUND.csv",
"$ProjectRoot\RESULTS\03B_CANONICAL_COMPOUND_AGGREGATION\04_CANONICAL_ROBUST_REVERSERS.csv",
"$ProjectRoot\RESULTS\04B_CANONICAL_MOA_ENRICHMENT\01_CANONICAL_MOA_ENRICHMENT.csv",
"$ProjectRoot\RESULTS\04B_CANONICAL_MOA_ENRICHMENT\02_CANONICAL_TARGET_ENRICHMENT.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\00_COMPARISON_MAP.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\01_ORIENTED_PRIMARY_EFFECTS.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\02_MODULE_RESCUE_SUMMARY.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\03_KEY_GENE_RESCUE.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\04_FOUR_GENE_COMPONENT_RESPONSE.csv",
"$ProjectRoot\RESULTS\05_TYK2_BETACELL_VALIDATION\GSE190726\ANALYSIS\05_VALIDATION_STATUS.txt"
)
foreach($f in $results){if(Test-Path $f){Copy-Item $f $R3 -Force}else{Write-Warning "MISSING $f"}}

$scripts=@(
"$ProjectRoot\CODE\resume_fig3_compound_aggregation.py",
"$ProjectRoot\CODE\repair_fig3_canonical_compounds.py",
"$ProjectRoot\CODE\fig3_canonical_moa_enrichment.py",
"$ProjectRoot\CODE\fig3e_gse190726_tyk2_validation.py",
"$ProjectRoot\CODE\make_figure3_nature_final.py"
)
foreach($f in $scripts){if(Test-Path $f){Copy-Item $f $C3 -Force}else{Write-Warning "MISSING $f"}}

git -C $RepoRoot add .
git -C $RepoRoot status --short
Write-Host "`nReview, then run:"
Write-Host "git -C `"$RepoRoot`" commit -m `"Add Result 3 LINCS pharmacology and TYK2 validation`""
Write-Host "git -C `"$RepoRoot`" push origin main"
