param(
    [string]$OutFile
)

$ErrorActionPreference = "Stop"
$repoDir = Split-Path -Parent $PSScriptRoot
if (-not $OutFile) {
    $OutFile = Join-Path $repoDir "requirements-lock.txt"
}

$header = python -c "import platform, torch; print(f'# python={platform.python_version()} torch={torch.__version__} cuda={torch.version.cuda} host={platform.node()}')"
if ($LASTEXITCODE -ne 0) { throw "Failed to query python/torch" }
$pkgs = python -m pip freeze
if ($LASTEXITCODE -ne 0) { throw "Failed to run pip freeze" }

@($header) + @($pkgs) | Set-Content -Path $OutFile -Encoding UTF8
Write-Host "Wrote locked dependencies to $OutFile"
