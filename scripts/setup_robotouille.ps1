$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.10 -m venv .venv-robotouille
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python -m venv .venv-robotouille
} else {
    throw "Python 3.10 was not found. Install it or add it to PATH."
}

$Python = Join-Path $RootDir ".venv-robotouille\Scripts\python.exe"
& $Python -m pip install --upgrade pip setuptools wheel
& $Python -m pip install -r requirements-robotouille.lock.txt

Write-Host "Robotouille environment is ready."
Write-Host "Activate it with: ./.venv-robotouille/Scripts/Activate.ps1"
Write-Host "Then copy .env.example to .env and configure the LLM endpoint."

