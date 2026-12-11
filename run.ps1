# SIGNAL-SENSE launcher for Windows. Double-click run.bat, or in PowerShell:
#   powershell -ExecutionPolicy Bypass -File run.ps1            install if needed, start the dashboard
#   powershell -ExecutionPolicy Bypass -File run.ps1 check      install if needed, run one short simulation
#   powershell -ExecutionPolicy Bypass -File run.ps1 test       install the dev tools and run every test
# Needs Python 3.11, 3.12 or 3.13 from python.org (no admin rights needed; tick "Add python.exe to PATH").
param([string]$Command = "dashboard", [int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Find-Python {
    foreach ($v in @("3.12", "3.13", "3.11")) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py "-$v" -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) { return @("py", "-$v") }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python -c "import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { return @("python") }
    }
    Write-Host "Python 3.11-3.13 not found. Install Python 3.12 from https://www.python.org/downloads/windows/" -ForegroundColor Red
    Write-Host "and tick 'Add python.exe to PATH' in the installer, then run this again." -ForegroundColor Red
    exit 1
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $py = Find-Python
    Write-Host "[signal-sense] creating .venv with $($py -join ' ') ..."
    if ($py.Count -gt 1) { & $py[0] $py[1] -m venv .venv } else { & $py[0] -m venv .venv }
}

$extra = if ($Command -eq "test") { ".[dev]" } else { "." }
& $venvPy -c "import signalsense, libsumo, fastapi, uvicorn" 2>$null
if ($LASTEXITCODE -ne 0 -or $Command -eq "test") {
    Write-Host "[signal-sense] installing dependencies (first run downloads about 300 MB, a few minutes) ..."
    & $venvPy -m pip install --quiet --upgrade pip
    & $venvPy -m pip install --quiet -e $extra
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed" -ForegroundColor Red; exit 1 }
}

switch ($Command) {
    "dashboard" {
        Write-Host "[signal-sense] dashboard on http://localhost:$Port  (press Ctrl+C to stop)"
        Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", "Start-Sleep 6; Start-Process http://localhost:$Port"
        & $venvPy -m signalsense dashboard --host 127.0.0.1 --port $Port
    }
    "check" {
        & $venvPy -m signalsense run --controller ua_actuated --scenario moderate --seed 0 | Select-String "mean_delay_s|conflict_violations"
        if ($LASTEXITCODE -ne 0) { exit 1 }
        Write-Host "[signal-sense] check passed" -ForegroundColor Green
    }
    "test" { & $venvPy -m pytest; exit $LASTEXITCODE }
    default { Write-Host "usage: run.ps1 [dashboard|check|test]"; exit 2 }
}
