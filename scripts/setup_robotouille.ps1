$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$RobotouilleDir = Join-Path $RootDir "experiments\robotouille"
Set-Location $RobotouilleDir

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.10 -m venv .venv
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python -m venv .venv
} else {
    throw "Python 3.10 was not found. Install it or add it to PATH."
}

$Python = Join-Path $RobotouilleDir ".venv\Scripts\python.exe"
& $Python -m pip install --upgrade pip setuptools wheel
& $Python -m pip install -r requirements.txt

Write-Host "Robotouille environment is ready."
Write-Host "Activate it with: ./experiments/robotouille/.venv/Scripts/Activate.ps1"
Write-Host "Then copy .env.example to .env and configure the LLM endpoint."
