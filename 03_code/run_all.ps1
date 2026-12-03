# run_all.ps1 - Full retrain + eval pipeline, unattended.
# Waits for s13 pretraining (3 seeds), then runs every remaining stage in order:
#   s04 -> s07 -> s14(--only) -> s17 -> s23 -> s24 -> s08 eval -> s16 -> s20
# Only controls execution order. No training math changed (batch/lr/epochs/patience frozen).
# A failing run does NOT abort the pipeline; every failure is recorded in run_all.log + final summary.

$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$PY       = "D:\Compiler\Anaconda\APP\python.exe"
$prog     = Join-Path $PSScriptRoot ".progress_s13.json"
$log      = Join-Path $PSScriptRoot "run_all.log"
$script:failList = @()
$script:bad      = 0

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line
}

# Run one python invocation; record failure but keep going.
function Run($scriptArgs) {
    & $PY @scriptArgs
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        $script:bad++
        Log ("    [run-fail] " + ($scriptArgs -join " ") + "  exit=" + $LASTEXITCODE)
    }
}

# Stage wrapper: log start/end and snapshot the failure counter.
function Stage($name, $block) {
    Log "==== START $name ===="
    $before = $script:bad
    & $block
    $delta = $script:bad - $before
    if ($delta -gt 0) {
        Log "!!!! FAIL $name ($delta run(s) failed)"
        $script:failList += $name
    } else {
        Log "---- DONE  $name"
    }
}

Log "======== PIPELINE START ========"

# ---------- 0. wait for s13 (3 seeds) ----------
Log "[wait] polling s13 progress; start after 3 seeds complete"
$waited = 0
while ($true) {
    $done = $false
    if (Test-Path $prog) {
        try {
            $n = (Get-Content $prog -Raw | ConvertFrom-Json).next
            if ($null -ne $n -and [int]$n -ge 3) { $done = $true }
        } catch { }
    }
    if ($done) { break }
    Start-Sleep -Seconds 60
    $waited++
    if ($waited -gt 720) { Log "[warn] waited 12h, s13 still not done; continue anyway"; break }
}
Log "[ready] s13 finished; sleeping 30s for GPU to settle"
Start-Sleep -Seconds 30

# ---------- 1. s04 B series ----------
Stage "s04_B_series" {
    foreach ($S in 42,123,2024) {
        Run @("s04_train_baseline.py","--exp_id","B1","--seed","$S","--train_weather","dense_fog")
        Run @("s04_train_baseline.py","--exp_id","B2","--seed","$S","--train_weather","dense_fog","--prefilter","stat")
        Run @("s04_train_baseline.py","--exp_id","B3","--seed","$S","--train_weather","dense_fog")
        Run @("s04_train_baseline.py","--exp_id","B5","--seed","$S","--train_weather","dense_fog","--aug","point_drop")
    }
}

# ---------- 2. s07 main + ablation ----------
Stage "s07_main_ablation" {
    foreach ($E in "O1","A1","A2","A3","A4","A7","A8") {
        foreach ($S in 42,123,2024) {
            Run @("s07_train_joint.py","--exp_id","$E","--seed","$S","--train_weather","dense_fog")
        }
    }
}

# ---------- 3. s14 second round (only configs cited in the paper) ----------
Stage "s14_second_round" {
    Run @("s14_joint_train.py","--only","B1joint,O1joint,A3joint,B1pt,O1pt,O1lightfog")
}

# ---------- 4. heavy baseline ----------
Stage "s17_heavy" { Run @("s17_train_heavy_baseline.py","--all") }

# ---------- 5. SalsaNext-style method baseline ----------
Stage "s23_salsa" { Run @("s23_train_method_baseline.py","--all") }

# ---------- 6. B1-XYZ channel ablation ----------
Stage "s24_xyz" { Run @("s24_ablation_xyz.py","--all") }

# ---------- 7. evaluation: all cited configs x 4 weathers x 3 seeds ----------
Stage "s08_eval" {
    $weathers = "dense_fog","light_fog","rain","snow"
    $mainCfg  = "B1","B2","B3","B5","A1","A2","A3","A4","A7","A8","O1"
    $extraCfg = "HEAVY","SALSA","B1XYZ"
    $round2   = "B1joint","O1joint","A3joint","B1pt","O1pt","O1lightfog"
    foreach ($E in ($mainCfg + $extraCfg + $round2)) {
        foreach ($W in $weathers) {
            foreach ($S in 42,123,2024) {
                Run @("s08_eval.py","--exp_id","$E","--seed","$S","--test_weather","$W")
            }
        }
    }
}

# ---------- 8. calibration ----------
Stage "s16_calibration" { Run @("s16_calibration.py") }

# ---------- 9. selective prediction ----------
Stage "s20_selective" { Run @("s20_selective_prediction.py") }

Log "======== PIPELINE END ========"
if ($script:failList.Count -eq 0) {
    Log "ALL STAGES OK. Next: review results, then figures + docs."
} else {
    Log ("FAILED STAGES: " + ($script:failList -join ", "))
}
Log ("Total failed runs: " + $script:bad)
Log ("Full log: " + $log)
