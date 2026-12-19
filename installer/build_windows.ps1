$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

python installer/make_icon.py
python -m PyInstaller --noconfirm --clean installer/aave_predictor.spec

$Exe = Join-Path $Root "dist/AaveLiquidationPredictor.exe"
if (-not (Test-Path $Exe)) {
    throw "Expected executable was not produced: $Exe"
}

& $Exe --smoke
if ($LASTEXITCODE -ne 0) {
    throw "Desktop executable smoke check failed"
}

Write-Host "Built $Exe"
