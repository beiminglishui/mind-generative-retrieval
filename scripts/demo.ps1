$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { '.venv/Scripts/python.exe' } else { 'python' }
    & $python -m mind_retrieval.cli demo --out runs/demo
    if ($LASTEXITCODE -ne 0) { throw 'The offline demo failed.' }
} finally { Pop-Location }

