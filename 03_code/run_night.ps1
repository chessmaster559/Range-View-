# run_night.ps1 - Wait for s13 pretraining to finish, then run s04 (B series) and s07 (main/ablation) back to back.
# Safe to launch while s13 is still running: it polls .progress_s13.json and starts only after all 3 seeds are done.
# Only controls execution order; does not change any training math (batch/lr/epochs/windows unchanged).

Set-Location $PSScriptRoot
$PY   = "D:\Compiler\Anaconda\APP\python.exe"
$prog = Join-Path $PSScriptRoot ".progress_s13.json"

Write-Host "[wait] polling s13 progress; will start after 3 seeds complete..."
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
    if ($waited -gt 600) { Write-Host "[warn] waited 10h without s13 finishing; continuing anyway"; break }
}
Write-Host "[ready] s13 finished. Sleeping 30s to let GPU settle, then launching s04 + s07."
Start-Sleep -Seconds 30

Write-Host "[stage 1/2] s04 baselines: B1 B2 B3 B5 x seeds 42/123/2024"
foreach ($S in 42,123,2024) {
    & $PY s04_train_baseline.py --exp_id B1 --seed $S --train_weather dense_fog
    & $PY s04_train_baseline.py --exp_id B2 --seed $S --train_weather dense_fog --prefilter stat
    & $PY s04_train_baseline.py --exp_id B3 --seed $S --train_weather dense_fog
    & $PY s04_train_baseline.py --exp_id B5 --seed $S --train_weather dense_fog --aug point_drop
}

Write-Host "[stage 2/2] s07 main/ablation: O1 A1 A2 A3 A4 A7 A8 x seeds 42/123/2024"
foreach ($E in "O1","A1","A2","A3","A4","A7","A8") {
    foreach ($S in 42,123,2024) {
        & $PY s07_train_joint.py --exp_id $E --seed $S --train_weather dense_fog
    }
}

Write-Host "[done] s04 + s07 finished. Next: stage 3 (s14 --only) when you wake up."
