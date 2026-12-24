"""Unit tests for Phase 10: /artifacts demo-pack size/licence rules and all 16 FastAPI endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path

from api.main import create_app
from api.store import ArtifactStore
from fastapi.testclient import TestClient

from lexicon.utils.paths import ARTIFACTS_DIR


def test_artifacts_demo_pack_under_50mb_and_no_raw_photos() -> None:
    assert (ARTIFACTS_DIR / "manifest.json").exists(), "Run scripts/export_phase10_artifacts.py first"
    files = [p for p in ARTIFACTS_DIR.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024.0 * 1024.0)
    assert total_mb < 50.0, f"Demo pack {total_mb:.2f} MB exceeded 50 MB limit!"

    # Verify zero dataset photographs (.jpg / .jpeg / .png) are bundled in /artifacts
    photo_exts = {".jpg", ".jpeg", ".png", ".webp"}
    bundled_photos = [p.name for p in files if p.suffix.lower() in photo_exts]
    assert bundled_photos == [], f"Licence violation: found image files in /artifacts: {bundled_photos}"


def test_all_fastapi_endpoints_in_isolated_demo_pack_mode(tmp_path: Path) -> None:
    # Copy ONLY /artifacts into an isolated temp directory (no data/raw, no data/processed, no results/)
    # to prove 100% standalone demo-pack operation + live PyTorch Playground inference!
    isolated_artifacts = tmp_path / "artifacts_only"
    shutil.copytree(ARTIFACTS_DIR, isolated_artifacts)

    store = ArtifactStore(isolated_artifacts)
    client = TestClient(create_app(custom_store=store))

    # 1. /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h_json = r_health.json()
    assert h_json["status"] == "ok"
    assert h_json["demo_pack_mode"] is True
    assert h_json["artifacts_size_mb"] < 50.0
    assert "tierA_M6_iterated" in h_json["live_inference_runs"]
    assert "tierB_M6_iterated_cub" in h_json["live_inference_runs"]

    # 2. /overview
    r_ov = client.get("/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["stats"]["num_games"] == 2

    # 3. /runs (with filtering & pagination)
    r_runs = client.get("/runs?tier=tier_a&limit=5")
    assert r_runs.status_code == 200
    assert r_runs.json()["total"] >= 4

    # 4. /runs/{id}
    r_det = client.get("/runs/tierA_M6_iterated")
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["vocab_size"] == 16
    assert len(det["checkpoints"]) >= 6

    # 5. /runs/{id}/language (initial vs latest checkpoint)
    ckpt0 = det["checkpoints"][0]["checkpoint_id"]
    r_lang0 = client.get(f"/runs/tierA_M6_iterated/language?checkpoint={ckpt0}")
    r_lang_last = client.get("/runs/tierA_M6_iterated/language?checkpoint=latest")
    assert r_lang0.status_code == 200 and r_lang_last.status_code == 200
    assert len(r_lang_last.json()["objects"]) > 50

    # 6. /runs/{id}/episodes (both Game 1 referential and Game 2 navigation)
    r_ep1 = client.get("/runs/tierA_M6_iterated/episodes?limit=6")
    r_ep2 = client.get("/runs/game2_M4_tarmac_2w/episodes?limit=4")
    assert r_ep1.status_code == 200 and len(r_ep1.json()["items"]) == 6
    assert r_ep2.status_code == 200 and r_ep2.json()["game"] == "navigation"

    # 7. /runs/{id}/reward
    r_rew = client.get("/runs/tierA_M6_iterated/reward")
    assert r_rew.status_code == 200
    assert len(r_rew.json()["curve"]) > 10

    # 8. /leaderboard
    r_lb = client.get("/leaderboard?benchmark=TierA_Symbolic")
    assert r_lb.status_code == 200
    assert len(r_lb.json()["entries"]) >= 4

    # 9. /ablations
    r_ab = client.get("/ablations")
    assert r_ab.status_code == 200
    assert "vocab_size" in r_ab.json()["sweeps"]

    # 10. /crossplay
    r_cp = client.get("/crossplay?matrix_id=intra_pop_N8")
    assert r_cp.status_code == 200
    assert "intra_pop_N8" in r_cp.json()["matrices"]

    # 11. /populations
    r_pop = client.get("/populations")
    assert r_pop.status_code == 200
    assert len(r_pop.json()["dialect_map"]) > 10

    # 12. /symbols/{id}
    r_sym = client.get("/symbols/tierA_M6_iterated?symbol_id=1")
    assert r_sym.status_code == 200
    assert r_sym.json()["symbol"]["symbol_id"] == 1

    # 13 & 14. /playground/next & /playground/answer (live PyTorch inference on BOTH Tier A and Tier B CUB!)
    for pg_run in ("tierA_M6_iterated", "tierB_M6_iterated_cub"):
        r_next = client.get(f"/playground/next?run_id={pg_run}&num_candidates=4&seed=77")
        assert r_next.status_code == 200
        nxt = r_next.json()
        assert nxt["live_inference"] is True
        assert len(nxt["candidates"]) == 4

        r_ans = client.post(
            "/playground/answer",
            json={"challenge_token": nxt["challenge_token"], "chosen_slot": 0},
        )
        assert r_ans.status_code == 200
        assert len(r_ans.json()["agent_confidences"]) == 4

    # 15. /playground/message ("Write a Message" live listener inference)
    r_msg = client.post(
        "/playground/message",
        json={"run_id": "tierA_M6_iterated", "message": [3, 9, 13, 0], "seed": 99},
    )
    assert r_msg.status_code == 200
    assert r_msg.json()["live_inference"] is True
    assert 0 <= r_msg.json()["picked_slot"] < len(r_msg.json()["candidates"])

    # 16. /metrics-info + 404 verification
    r_mi = client.get("/metrics-info")
    assert r_mi.status_code == 200 and len(r_mi.json()["metrics"]) >= 5
    assert client.get("/runs/nonexistent_run_xyz").status_code == 404
