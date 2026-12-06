param(
    [string]$ExperimentRoot,
    [string]$Python = "python",
    [ValidateSet("cpu", "cuda")][string]$Device = "cuda"
)

$ErrorActionPreference = "Continue"
$Code = $PSScriptRoot
$RepoRoot = Split-Path $Code -Parent
if (-not $ExperimentRoot) {
    if ($env:EXP_ROOT) {
        $ExperimentRoot = $env:EXP_ROOT
    } elseif (Test-Path (Join-Path (Split-Path $RepoRoot -Parent) "02_processed")) {
        $ExperimentRoot = Split-Path $RepoRoot -Parent
    } else {
        throw "Pass -ExperimentRoot or set `$env:EXP_ROOT pointing to directory containing 02_processed/."
    }
}
$env:EXP_ROOT = (Resolve-Path -LiteralPath $ExperimentRoot).Path
Set-Location $RepoRoot
Write-Host "EXP_ROOT = $env:EXP_ROOT"

Write-Host "===== [1/4] D7 formal confirmation, seed 42 ====="
& $Python "03_code\d7_formal_confirm.py" --root $env:EXP_ROOT --seed 42 --device $Device
if ($LASTEXITCODE -ne 0) { Write-Host "!! FAILED seed42" }

Write-Host "===== [2/4] D7 formal confirmation, seed 123 ====="
& $Python "03_code\d7_formal_confirm.py" --root $env:EXP_ROOT --seed 123 --device $Device
if ($LASTEXITCODE -ne 0) { Write-Host "!! FAILED seed123" }

Write-Host "===== [3/4] D7 formal confirmation, seed 2024 ====="
& $Python "03_code\d7_formal_confirm.py" --root $env:EXP_ROOT --seed 2024 --device $Device
if ($LASTEXITCODE -ne 0) { Write-Host "!! FAILED seed2024" }

Write-Host "===== [4/4] D7 three-seed summary + 10,000x paired frame bootstrap ====="
& $Python "03_code\d7_formal_confirm.py" --root $env:EXP_ROOT --summarize

Write-Host "===== DONE ====="
Write-Host "Result: $env:EXP_ROOT\05_results\d7_formal_confirm.json"
Write-Host "GO requires: ray_joint > baseline AND ray_joint > mtl across seeds on val, consistent on test with positive paired 95% CI."
