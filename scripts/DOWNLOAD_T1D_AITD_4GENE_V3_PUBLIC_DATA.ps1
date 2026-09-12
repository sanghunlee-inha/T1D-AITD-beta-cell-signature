$ErrorActionPreference = "Stop"

$ROOT = (Get-Location).Path
$RAW  = Join-Path $ROOT "00_RAW_PUBLIC"

$dirs = @(
    "GSE273597",
    "HRA001684",
    "GSE138198",
    "GSE190726",
    "HPAP_PanKbase",
    "MANIFEST"
)

foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $RAW $d) | Out-Null
}

function Download-Resume {
    param(
        [Parameter(Mandatory=$true)][string]$Url,
        [Parameter(Mandatory=$true)][string]$OutFile
    )

    $dest = Join-Path $RAW $OutFile
    $destDir = Split-Path $dest -Parent
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "DOWNLOAD"
    Write-Host "URL=$Url"
    Write-Host "OUT=$dest"
    Write-Host "============================================================"

    # curl.exe -C - resumes partial downloads when the server supports ranges.
    & curl.exe `
        -L `
        --fail `
        --retry 8 `
        --retry-delay 5 `
        --connect-timeout 30 `
        -C - `
        -o $dest `
        $Url

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "DOWNLOAD_FAILED: $Url"
        return
    }

    if (Test-Path $dest) {
        $h = Get-FileHash -Algorithm SHA256 -Path $dest
        "$($h.Hash)`t$OutFile" | Out-File `
            -FilePath (Join-Path $RAW "MANIFEST\SHA256_DOWNLOADED.tsv") `
            -Append -Encoding utf8
        Write-Host "SHA256=$($h.Hash)"
    }
}

Set-Location $ROOT

Write-Host "============================================================"
Write-Host " T1D/AITD 4-GENE V3 CLEAN PUBLIC-DATA DOWNLOAD"
Write-Host " ROOT=$ROOT"
Write-Host "============================================================"

# ------------------------------------------------------------
# 1. GSE273597 — pancreatic snRNA-seq / multiome source
# ------------------------------------------------------------
Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273597/suppl/GSE273597_RAW.tar" `
  "GSE273597\GSE273597_RAW.tar"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE273nnn/GSE273597/soft/GSE273597_family.soft.gz" `
  "GSE273597\GSE273597_family.soft.gz"

# ------------------------------------------------------------
# 2. GSE138198 — Hashimoto thyroid microarray
# ------------------------------------------------------------
Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138198/suppl/GSE138198_RAW.tar" `
  "GSE138198\GSE138198_RAW.tar"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138198/soft/GSE138198_family.soft.gz" `
  "GSE138198\GSE138198_family.soft.gz"

# ------------------------------------------------------------
# 3. GSE190726 — TYK2 scRNA-seq perturbation validation
# ------------------------------------------------------------
Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190726/suppl/GSE190726_RAW.tar" `
  "GSE190726\GSE190726_RAW.tar"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190726/suppl/GSE190726_metadata.csv.gz" `
  "GSE190726\GSE190726_metadata.csv.gz"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190726/suppl/GSE190726_DE_results_celltypes.csv.gz" `
  "GSE190726\GSE190726_DE_results_celltypes.csv.gz"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190726/suppl/GSE190726_DE_results_simpletypes.csv.gz" `
  "GSE190726\GSE190726_DE_results_simpletypes.csv.gz"

Download-Resume `
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190726/soft/GSE190726_family.soft.gz" `
  "GSE190726\GSE190726_family.soft.gz"

# ------------------------------------------------------------
# 4. HRA001684
# Do not automatically mirror all human sequencing files here.
# Save authoritative download endpoints and retrieve metadata first.
# ------------------------------------------------------------
@"
HRA001684
=========
Study page:
https://ngdc.cncb.ac.cn/gsa-human/browse/HRA001684

Official download root:
https://download.cncb.ac.cn/gsa-human/HRA001684

This dataset is open access.
The study contains Hashimoto thyroid scRNA-seq and a 66-sample bulk RNA-seq
validation cohort. Before downloading the full raw human-sequencing archive,
retrieve the official metadata and identify the 16 HT and 50 non-HT thyroid
bulk samples. Then download only the required thyroid files for the locked
external validation.

Do not mix PBMC single-cell files into the bulk thyroid cohort.
"@ | Set-Content -Encoding utf8 (Join-Path $RAW "HRA001684\HRA001684_DOWNLOAD_INFO.txt")

# ------------------------------------------------------------
# 5. HPAP / PanKbase
# ------------------------------------------------------------
@"
HPAP / PanKbase
===============
Program page:
https://pankbase.org/hpap-program.html

Use this as an independent human-islet/pancreas source only after donor-level
metadata and disease stage are explicitly resolved. Do not silently merge
cell-level observations with GSE273597 donors.
"@ | Set-Content -Encoding utf8 (Join-Path $RAW "HPAP_PanKbase\HPAP_PANKBASE_INFO.txt")

Write-Host ""
Write-Host "============================================================"
Write-Host "DOWNLOAD PHASE COMPLETE"
Write-Host "RAW=$RAW"
Write-Host "============================================================"

Get-ChildItem $RAW -Recurse -File |
    Select-Object FullName, Length, LastWriteTime |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Next: send the final download output before extraction/analysis."
