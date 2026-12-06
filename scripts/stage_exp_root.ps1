param(
    [Parameter(Mandatory=$true)][string]$CloudRoot,
    [Parameter(Mandatory=$true)][string]$LocalRoot,
    [Parameter(Mandatory=$true)][ValidateSet("sync_in", "sync_out")][string]$Mode
)

$ErrorActionPreference = "Stop"

function Invoke-Robocopy($Src, $Dst) {
    if (-not (Test-Path -LiteralPath $Src)) { return }
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    & robocopy $Src $Dst /E /MT:8 /R:2 /W:3 /NP | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed ($LASTEXITCODE): $Src -> $Dst"
    }
}

if ($Mode -eq "sync_in") {
    Write-Host "[sync_in] $CloudRoot -> $LocalRoot"
    Invoke-Robocopy (Join-Path $CloudRoot "02_processed") (Join-Path $LocalRoot "02_processed")
    Invoke-Robocopy (Join-Path $CloudRoot "04_runs") (Join-Path $LocalRoot "04_runs")
    New-Item -ItemType Directory -Force -Path (Join-Path $LocalRoot "05_results") | Out-Null
    Write-Host "Done. Set `$env:EXP_ROOT = `"$LocalRoot`""
} else {
    Write-Host "[sync_out] salsa_guided outputs: $LocalRoot -> $CloudRoot"
    Invoke-Robocopy (Join-Path $LocalRoot "04_runs\salsa_guided") (Join-Path $CloudRoot "04_runs\salsa_guided")
    Invoke-Robocopy (Join-Path $LocalRoot "05_results\salsa_guided") (Join-Path $CloudRoot "05_results\salsa_guided")
    Write-Host "Done."
}
