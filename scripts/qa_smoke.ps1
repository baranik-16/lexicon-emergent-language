# Starts FastAPI + built frontend (vite preview), runs a Playwright script against them,
# then stops both cleanly without leaving orphan processes.
# Usage: .\scripts\qa_smoke.ps1 [-Script web\scripts\qa_smoke.mjs]
param(
    [string]$Script = "web\scripts\qa_smoke.mjs"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

New-Item -ItemType Directory -Force (Join-Path $root "logs") | Out-Null
$python = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = Join-Path $root "src"

$viteCli = Join-Path $root "web\node_modules\vite\bin\vite.js"
$api = Start-Process -FilePath $python -ArgumentList "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru -WindowStyle Hidden -RedirectStandardOutput "logs\api_qa.out.log" -RedirectStandardError "logs\api_qa.err.log"
$web = Start-Process -FilePath "node.exe" -ArgumentList $viteCli, "preview", "--host", "127.0.0.1", "--port", "4173", "--strictPort" -WorkingDirectory (Join-Path $root "web") -PassThru -WindowStyle Hidden -RedirectStandardOutput "logs\web_qa.out.log" -RedirectStandardError "logs\web_qa.err.log"

$exitCode = 1
try {
    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $null = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
            $null = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:4173/" -TimeoutSec 2
            $ready = $true
            break
        } catch { }
    }
    if (-not $ready) { throw "Servers did not become ready within 12s (see logs\*_qa.*.log)" }

    Push-Location (Join-Path $root "web")
    & node (Join-Path $root $Script)
    $exitCode = $LASTEXITCODE
    Pop-Location
}
finally {
    foreach ($p in @($web, $api)) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
exit $exitCode
