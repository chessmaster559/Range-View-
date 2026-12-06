param(
    [Parameter(Mandatory=$true)][string]$ExperimentRoot,
    [ValidateSet("preflight", "diagnose", "train", "all")][string]$Stage = "preflight",
    [ValidateSet("cpu", "cuda")][string]$Device = "cuda",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$expRoot = (Resolve-Path -LiteralPath $ExperimentRoot).Path
$repoDir = Split-Path -Parent $PSScriptRoot
Push-Location $repoDir

function Invoke-Step([string[]]$Arguments) {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $($Arguments -join ' ')"
    }
}

try {
    if ($Stage -in @("preflight", "all")) {
        Invoke-Step @("rv_experiment.py", "smoke", "--root", ".", "--device", $Device)
        Invoke-Step @("tests_salsa_guided.py")
        Invoke-Step @("rv_experiment.py", "check", "--root", $expRoot, "--weather", "dense_fog")
    }
    if ($Stage -in @("diagnose", "all")) {
        Invoke-Step @(
            "rv_experiment.py", "diagnose",
            "--root", $expRoot, "--model", "SALSA-full", "--weather", "dense_fog",
            "--split", "val", "--seeds", "42", "123", "2024", "--source", "legacy", "--device", $Device
        )
        Invoke-Step @(
            "rv_experiment.py", "intervene",
            "--root", $expRoot, "--model", "SALSA-full", "--weather", "dense_fog",
            "--split", "val", "--seeds", "42", "123", "2024", "--tau", "0.20", "--blend-a", "0.50",
            "--source", "legacy", "--device", $Device
        )
    }
    if ($Stage -in @("train", "all")) {
        Invoke-Step @(
            "rv_experiment.py", "fit",
            "--root", $expRoot, "--models", "SALSA-full", "SALSA-guided", "--weather", "dense_fog",
            "--seeds", "42", "123", "2024", "--epochs", "50", "--batch", "8", "--lr", "1e-4",
            "--tau", "0.20", "--device", $Device
        )
        Invoke-Step @(
            "rv_experiment.py", "confirm",
            "--root", $expRoot, "--models", "SALSA-full", "SALSA-guided", "--baseline", "SALSA-full",
            "--weather", "dense_fog", "--weathers", "dense_fog", "light_fog", "rain", "snow",
            "--split", "test", "--seeds", "42", "123", "2024", "--repeats", "10000",
            "--source", "guided", "--device", $Device
        )
        Invoke-Step @(
            "rv_experiment.py", "bench",
            "--root", $expRoot, "--models", "SALSA-full", "SALSA-guided",
            "--seed", "42", "--repeats", "200", "--source", "guided", "--device", $Device
        )
    }
}
finally {
    Pop-Location
}
