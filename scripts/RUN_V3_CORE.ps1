param(
    [string]$Root = (Get-Location).Path
)
$ErrorActionPreference = "Stop"
python "$PSScriptRoot\..\src\analysis\T1D_AITD_V3_REANALYSIS.py" --root $Root
