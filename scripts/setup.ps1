# PowerShell: powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python py launcher not found: install Python 3.11/3.12/3.13 with py launcher.' }
$interpreter = $null
foreach ($version in @('3.12','3.11','3.13')) {
    & py "-$version" -c "import sys" 2>$null
    if ($LASTEXITCODE -eq 0) { $interpreter = "-$version"; break }
}
if ($null -eq $interpreter) { throw 'Install Python 3.11, 3.12, or 3.13 from python.org (enable py launcher), then rerun.' }
& py $interpreter -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Could not create Python virtual environment' }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& .\.venv\Scripts\python.exe -c 'import numpy,pandas,sklearn,matplotlib; print("Setup OK: core imports succeeded")'
if ($LASTEXITCODE -ne 0) { throw 'Imports failed' }
Write-Host 'Environment installed. Next: .\.venv\Scripts\python.exe run.py verify --full'
