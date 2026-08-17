$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required for the locked ALFWorld environment: https://docs.astral.sh/uv/"
}

& uv sync --project alfworld-recap --python 3.9.6 --locked

$env:ALFWORLD_DATA = Join-Path $RootDir "alfworld-recap\alfworld_data"
& uv run --project alfworld-recap alfworld-download --data-dir $env:ALFWORLD_DATA

Write-Host "ALFWorld environment and data are ready."
Write-Host "Activate it with: ./alfworld-recap/.venv/Scripts/Activate.ps1"
