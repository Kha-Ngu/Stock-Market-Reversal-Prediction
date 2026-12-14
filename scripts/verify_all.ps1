$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (!(Test-Path .\.venv\Scripts\python.exe)) { throw 'First run: powershell -ExecutionPolicy Bypass -File scripts/setup.ps1' }
& .\.venv\Scripts\python.exe run.py verify --full
exit $LASTEXITCODE
