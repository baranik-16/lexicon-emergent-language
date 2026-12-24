<#
.SYNOPSIS
    End-to-end reproduction and verification orchestrator for LEXICON.
.DESCRIPTION
    Supports two modes:
      -Quick (or --quick): Fast smoke test verifying ruff, pytest (unit + metrics + API demo-pack),
        metrics synthetic proof, and frontend eslint + production build (< 60s).
      Default (no flag): Runs the full Phases 1-10 training, analysis, and artifact export pipeline
        followed by all tests and frontend verification.
.EXAMPLE
    .\scripts\reproduce_all.ps1 -Quick
    .\scripts\reproduce_all.ps1 --quick
    .\scripts\reproduce_all.ps1
#>
param(
    [switch]$Quick
)

# Also accept GNU-style `--quick` passed via $args
if ($args -contains "--quick") {
    $Quick = $true
}

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv\Scripts\python.exe"
$ruff = Join-Path $root ".venv\Scripts\ruff.exe"
$pytest = Join-Path $root ".venv\Scripts\pytest.exe"
$env:PYTHONPATH = Join-Path $root "src"

if (-not (Test-Path $py)) {
    throw "Virtual environment not found at .venv. Run: python -m venv .venv ; .venv\Scripts\Activate.ps1 ; pip install -r requirements.txt"
}

function Invoke-Step {
    param([string]$Title, [scriptblock]$Action)
    Write-Host "`n==> $Title" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE): $Title"
    }
}

if ($Quick) {
    Write-Host "Running LEXICON in QUICK SMOKE-TEST mode..." -ForegroundColor Green
    Invoke-Step "1/5 Ruff lint check" { & $ruff check . }
    Invoke-Step "2/5 Core unit, metrics & demo-pack API pytest suite" {
        & $pytest tests\test_phase0_scaffold.py tests\test_phase1_data.py tests\test_phase2_envs_and_splits.py tests\test_phase3_metrics.py tests\test_phase8_tuning_and_stats.py tests\test_phase9_interpretability.py tests\test_phase10_api.py -q
    }
    Invoke-Step "3/5 Verify synthetic language metrics table" { & $py scripts\verify_phase3_metrics.py }
    Invoke-Step "4/5 Frontend ESLint + TypeScript + Vite build" {
        Push-Location (Join-Path $root "web")
        npm run lint
        if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
        npm run build
        $code = $LASTEXITCODE
        Pop-Location
        exit $code
    }
    Invoke-Step "5/5 Verify committed /artifacts size (< 50 MB) and zero raw images" {
        & $py -c "import json, pathlib; m=json.loads(pathlib.Path('artifacts/manifest.json').read_text()); assert m['total_size_mb'] < 50.0 and not m['contains_raw_dataset_photos']; print(f'Artifacts OK: {m[\"total_size_mb\"]} MB, {m[\"num_featured_runs\"]} featured runs')"
    }
    Write-Host "`nQUICK SMOKE TEST PASSED." -ForegroundColor Green
    exit 0
}

Write-Host "Running LEXICON FULL REPRODUCTION pipeline (Phases 1-10 + Verification)..." -ForegroundColor Yellow
Invoke-Step "Phase 1: Data & frozen ResNet-50 embeddings" { & $py scripts\prepare_phase1_data.py }
Invoke-Step "Phase 2: Sanity baselines" { & $py scripts\run_baselines.py }
Invoke-Step "Phase 3: Synthetic language metrics verification" { & $py scripts\verify_phase3_metrics.py }
Invoke-Step "Phase 4: Tier A REINFORCE & Gumbel-Softmax (10 seeds)" { & $py scripts\run_phase4_tier_a.py }
Invoke-Step "Phase 5: Game 2 MAPPO/IPPO & TarMAC (5 seeds)" { & $py scripts\run_phase5_game2.py }
Invoke-Step "Phase 6: Populations & Iterated Learning" { & $py scripts\run_phase6_cultural.py }
Invoke-Step "Phase 7: Tier B CUB-200-2011 unseen bird species (5 seeds)" { & $py scripts\run_phase7_tier_b.py }
Invoke-Step "Phase 8: Optuna tuning, 9 ablations & final leaderboard" { & $py scripts\run_phase8_tuning_and_ablations.py }
Invoke-Step "Phase 9: Language interpretability analysis" { & $py scripts\run_phase9_analysis.py }
Invoke-Step "Phase 10: Export /artifacts demo pack" { & $py scripts\export_phase10_artifacts.py }
Invoke-Step "Final full pytest + ruff + web build" {
    & $ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $pytest -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Push-Location (Join-Path $root "web")
    npm run lint
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    npm run build
    $code = $LASTEXITCODE
    Pop-Location
    exit $code
}
Write-Host "`nFULL REPRODUCTION COMPLETE." -ForegroundColor Green
