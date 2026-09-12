param(
    [string]$Root = (Get-Location).Path,
    [string]$Config = "$PSScriptRoot\..\configs\T1D_AITD_V3_DEEP_CONFIG_TEMPLATE.json"
)
$ErrorActionPreference = "Stop"
python "$PSScriptRoot\..\src\analysis\T1D_AITD_V3_DEEP_REANALYSIS.py" --root $Root --config $Config
