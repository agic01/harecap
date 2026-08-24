$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required for the locked ALFWorld environment: https://docs.astral.sh/uv/"
}

$AlfworldDir = Join-Path $RootDir "experiments\alfworld"
& uv sync --project $AlfworldDir --python 3.9.6 --locked

$env:ALFWORLD_DATA = Join-Path $AlfworldDir "alfworld_data"
& uv run --project $AlfworldDir alfworld-download --data-dir $env:ALFWORLD_DATA

Write-Host "ALFWorld environment and data are ready."
Write-Host "Activate it with: ./experiments/alfworld/.venv/Scripts/Activate.ps1"
