"""FastAPI application serving precomputed LEXICON artefacts and live Playground neural inference."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    LanguageCheckpointResponse,
    OverviewResponse,
    PaginatedEpisodesResponse,
    PaginatedRunsResponse,
    PlaygroundAnswerRequest,
    PlaygroundAnswerResponse,
    PlaygroundComposeRequest,
    PlaygroundComposeResponse,
    PlaygroundNextResponse,
    RewardTimelineResponse,
    RunDetailResponse,
)
from api.store import ArtifactStore, get_store

STORE_DEP = Depends(get_store)


def create_app(custom_store: ArtifactStore | None = None) -> FastAPI:
    app = FastAPI(
        title="LEXICON — Emergent Language Explorer API",
        version="1.0.0",
        description="Serves precomputed MARL language tables, compositionality metrics, cross-play matrices, and live PyTorch Playground inference.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if custom_store is not None:
        app.dependency_overrides[get_store] = lambda: custom_store

    @app.get("/health", response_model=HealthResponse)
    def health(store: ArtifactStore = STORE_DEP) -> HealthResponse:
        manifest = store.get_manifest()
        return HealthResponse(
            status="ok",
            demo_pack_mode=bool(manifest.get("demo_pack_complete", True)),
            live_inference_runs=store.list_live_weight_runs(),
            artifacts_size_mb=float(manifest.get("total_size_mb", 0.0)),
            num_featured_runs=int(manifest.get("num_featured_runs", 0)),
        )

    @app.get("/overview", response_model=OverviewResponse)
    def overview(store: ArtifactStore = STORE_DEP) -> OverviewResponse:
        return OverviewResponse(**store.get_overview())

    @app.get("/runs", response_model=PaginatedRunsResponse)
    def list_runs(
        game: str | None = Query(default=None),
        tier: str | None = Query(default=None),
        method: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=100),
        store: ArtifactStore = STORE_DEP,
    ) -> PaginatedRunsResponse:
        items = store.get_runs_index()
        if game:
            items = [r for r in items if r["game"] == game]
        if tier:
            items = [r for r in items if r["tier"] == tier]
        if method:
            items = [r for r in items if method.lower() in r["method"].lower()]
        total = len(items)
        return PaginatedRunsResponse(
            total=total,
            offset=offset,
            limit=limit,
            items=items[offset : offset + limit],
        )

    @app.get("/runs/{run_id}", response_model=RunDetailResponse)
    def get_run_detail(run_id: str, store: ArtifactStore = STORE_DEP) -> RunDetailResponse:
        try:
            bundle = store.get_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc

        ckpt_summaries = [
            {
                "checkpoint_id": c["checkpoint_id"],
                "step_index": c["step_index"],
                "step_label": c["step_label"],
                "metrics": c["metrics"],
            }
            for c in bundle["checkpoints"]
        ]
        return RunDetailResponse(
            run_id=bundle["run_id"],
            title=bundle["title"],
            game=bundle["game"],
            tier=bundle["tier"],
            method=bundle["method"],
            vocab_size=bundle["vocab_size"],
            max_len=bundle["max_len"],
            num_candidates=bundle["num_candidates"],
            use_eos=bundle.get("use_eos", True),
            has_live_weights=bundle["has_live_weights"],
            summary=bundle["summary"],
            checkpoints=ckpt_summaries,
            symbol_legend=bundle["symbol_legend"],
        )

    @app.get("/runs/{run_id}/language", response_model=LanguageCheckpointResponse)
    def get_run_language(
        run_id: str,
        checkpoint: str | None = Query(default=None, description="checkpoint_id or 'latest'"),
        store: ArtifactStore = STORE_DEP,
    ) -> LanguageCheckpointResponse:
        try:
            bundle = store.get_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc

        ckpts = bundle["checkpoints"]
        if not ckpts:
            raise HTTPException(status_code=404, detail="No checkpoints recorded for run")

        if checkpoint is None or checkpoint == "latest":
            chosen = ckpts[-1]
        else:
            matches = [c for c in ckpts if str(c["checkpoint_id"]) == str(checkpoint)]
            if not matches:
                raise HTTPException(status_code=404, detail=f"Checkpoint '{checkpoint}' not found")
            chosen = matches[0]

        return LanguageCheckpointResponse(
            run_id=bundle["run_id"],
            checkpoint_id=chosen["checkpoint_id"],
            step_index=chosen["step_index"],
            step_label=chosen["step_label"],
            vocab_size=bundle["vocab_size"],
            max_len=bundle["max_len"],
            metrics=chosen["metrics"],
            mi_matrix=chosen["mi_matrix"],
            attribute_names=chosen["attribute_names"],
            message_meaning_matrix=chosen["message_meaning_matrix"],
            objects=chosen["objects"],
            symbol_legend=bundle["symbol_legend"],
        )

    @app.get("/runs/{run_id}/episodes", response_model=PaginatedEpisodesResponse)
    def get_run_episodes(
        run_id: str,
        split: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=12, ge=1, le=64),
        store: ArtifactStore = STORE_DEP,
    ) -> PaginatedEpisodesResponse:
        try:
            bundle = store.get_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc

        eps = bundle["episodes"]
        if split:
            eps = [e for e in eps if e.get("split") == split]
        return PaginatedEpisodesResponse(
            run_id=bundle["run_id"],
            game=bundle["game"],
            total=len(eps),
            offset=offset,
            limit=limit,
            items=eps[offset : offset + limit],
        )

    @app.get("/runs/{run_id}/reward", response_model=RewardTimelineResponse)
    def get_run_reward(run_id: str, store: ArtifactStore = STORE_DEP) -> RewardTimelineResponse:
        try:
            bundle = store.get_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc

        return RewardTimelineResponse(
            run_id=bundle["run_id"],
            title=bundle["title"],
            game=bundle["game"],
            method=bundle["method"],
            curve=bundle["reward_curve"],
            phase_markers=bundle["phase_markers"],
        )

    @app.get("/leaderboard")
    def get_leaderboard(
        benchmark: str | None = Query(default=None),
        store: ArtifactStore = STORE_DEP,
    ) -> dict[str, Any]:
        data = store.get_leaderboard()
        entries = data["entries"]
        paired = data["paired_tests"]
        if benchmark:
            entries = [e for e in entries if e["benchmark"] == benchmark]
            paired = [p for p in paired if p["benchmark"] == benchmark]
        return {
            "entries": entries,
            "paired_tests": paired,
            "baselines": data["baselines"],
            "selection": data["selection"],
            "interpretability": data["interpretability"],
        }

    @app.get("/ablations")
    def get_ablations(
        sweep: str | None = Query(default=None),
        store: ArtifactStore = STORE_DEP,
    ) -> dict[str, Any]:
        data = store.get_ablations()
        if sweep:
            if sweep not in data:
                raise HTTPException(status_code=404, detail=f"Sweep '{sweep}' not found")
            return {"sweeps": {sweep: data[sweep]}, "available_sweeps": list(data.keys())}
        return {"sweeps": data, "available_sweeps": list(data.keys())}

    @app.get("/crossplay")
    def get_crossplay(
        matrix_id: str | None = Query(default=None),
        store: ArtifactStore = STORE_DEP,
    ) -> dict[str, Any]:
        data = store.get_crossplay()
        if matrix_id:
            if matrix_id not in data:
                raise HTTPException(status_code=404, detail=f"Cross-play matrix '{matrix_id}' not found")
            return {"matrices": {matrix_id: data[matrix_id]}, "available_matrices": list(data.keys())}
        return {"matrices": data, "available_matrices": list(data.keys())}

    @app.get("/populations")
    def get_populations(store: ArtifactStore = STORE_DEP) -> dict[str, Any]:
        return store.get_populations()

    @app.get("/symbols/{run_id}")
    def get_symbols(
        run_id: str,
        symbol_id: int | None = Query(default=None, ge=0),
        store: ArtifactStore = STORE_DEP,
    ) -> dict[str, Any]:
        try:
            bundle = store.get_run(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found") from exc

        legend = bundle["symbol_legend"]
        latest_objs = bundle["checkpoints"][-1]["objects"]
        if symbol_id is not None:
            matches = [s for s in legend if int(s["symbol_id"]) == symbol_id]
            if not matches:
                raise HTTPException(status_code=404, detail=f"Symbol {symbol_id} not found in run '{run_id}'")
            matching_objs = [o for o in latest_objs if symbol_id in o["message"]]
            return {
                "run_id": run_id,
                "symbol": matches[0],
                "matching_objects_count": len(matching_objs),
                "matching_objects": matching_objs[:36],
            }
        return {"run_id": run_id, "vocab_size": bundle["vocab_size"], "symbols": legend}

    @app.get("/playground/next", response_model=PlaygroundNextResponse)
    def playground_next(
        run_id: str = Query(default="tierA_M6_iterated"),
        num_candidates: int = Query(default=4, ge=2, le=8),
        seed: int | None = Query(default=None),
        store: ArtifactStore = STORE_DEP,
    ) -> PlaygroundNextResponse:
        try:
            payload = store.sample_playground_task(run_id=run_id, num_candidates=num_candidates, seed=seed)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return PlaygroundNextResponse(**payload)

    @app.post("/playground/answer", response_model=PlaygroundAnswerResponse)
    def playground_answer(
        req: PlaygroundAnswerRequest,
        store: ArtifactStore = STORE_DEP,
    ) -> PlaygroundAnswerResponse:
        try:
            graded = store.grade_playground_answer(req.challenge_token, req.chosen_slot)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PlaygroundAnswerResponse(**graded)

    @app.post("/playground/message", response_model=PlaygroundComposeResponse)
    def playground_compose_message(
        req: PlaygroundComposeRequest,
        store: ArtifactStore = STORE_DEP,
    ) -> PlaygroundComposeResponse:
        try:
            out = store.run_custom_message_inference(
                run_id=req.run_id,
                message=req.message,
                candidate_ids=req.candidate_ids,
                seed=req.seed,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return PlaygroundComposeResponse(**out)

    @app.get("/metrics-info")
    def get_metrics_info(store: ArtifactStore = STORE_DEP) -> dict[str, Any]:
        return {"metrics": store.get_metrics_info()}

    return app


app = create_app()
