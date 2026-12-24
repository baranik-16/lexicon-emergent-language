# scripts/dev.ps1 — Launch LEXICON FastAPI backend and Vite React frontend in separate PowerShell windows.
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 5173
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvUvicorn = Join-Path $ProjectRoot ".venv\Scripts\uvicorn.exe"
$WebDir = Join-Path $ProjectRoot "web"

if (-not (Test-Path $VenvUvicorn)) {
    Write-Error "Virtual environment uvicorn not found at $VenvUvicorn. Run venv setup first."
    exit 1
}

Write-Host "Starting LEXICON FastAPI backend on http://127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $ProjectRoot -ArgumentList @(
    "-NoExit",
    "-Command",
    "& '$VenvUvicorn' api.main:app --reload --host 127.0.0.1 --port $ApiPort"
)

if (Test-Path (Join-Path $WebDir "package.json")) {
    Write-Host "Starting LEXICON React frontend on http://localhost:$WebPort ..." -ForegroundColor Green
    Start-Process powershell -WorkingDirectory $WebDir -ArgumentList @(
        "-NoExit",
        "-Command",
        "npm run dev -- --port $WebPort"
    )
} else {
    Write-Host "Note: /web directory not scaffolded yet (created in Phase 11)." -ForegroundColor Yellow
}
