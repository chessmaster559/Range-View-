param(
    [Parameter(Mandatory=$true)][string]$ExperimentRoot,
    [ValidateSet(1,2,4)][int]$Batch = 4,
    [string]$Python = "python",
    [string]$RawDir
)
$ErrorActionPreference = "Stop"
$rvRoot = (Resolve-Path -LiteralPath $ExperimentRoot).Path
$rvEntry = Join-Path $PSScriptRoot "rv_experiment.py"
function Invoke-Experiment([string[]]$Arguments) {
    & $Python $rvEntry @Arguments --root $rvRoot --device cuda
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment stopped during $($Arguments[0]) (exit $LASTEXITCODE)."
    }
}
Invoke-Experiment -Arguments @("smoke")
Invoke-Experiment -Arguments @("check")
Invoke-Experiment -Arguments @("baseline")
Invoke-Experiment -Arguments @("screen", "--batch", "$Batch")
Invoke-Experiment -Arguments @("confirm")
$rvBench = @("bench")
if ($RawDir) { $rvBench += @("--raw-dir", $RawDir) }
Invoke-Experiment -Arguments $rvBench
