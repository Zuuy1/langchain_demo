$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonPath)) {
    throw "Project virtual environment not found: $pythonPath"
}

Set-Location $projectRoot
& $pythonPath -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
