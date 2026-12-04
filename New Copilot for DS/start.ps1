param([int]$Port = 8765)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$interpreter = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $interpreter)) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment." }
    & $interpreter -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Could not install the application dependencies." }
}
Write-Host "Copilot for DS is starting at http://127.0.0.1:$Port"
& $interpreter -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
