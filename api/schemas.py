"""Typed Pydantic v2 schemas for the LEXICON FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    demo_pack_mode: bool
    live_inference_runs: list[str]
    artifacts_size_mb: float
    num_featured_runs: int


class OverviewResponse(BaseModel):
    headline: str
    subheadline: str
    stats: dict[str, Any]
    headline_finding: dict[str, Any]
    default_featured_run_id: str
    symbol_palette: list[dict[str, Any]]


class RunListItem(BaseModel):
    run_id: str
    title: str
    game: str
    tier: str
    method: str
    vocab_size: int
    max_len: int
    num_candidates: int
    has_live_weights: bool
    num_checkpoints: int
    summary: dict[str, Any]


class PaginatedRunsResponse(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[RunListItem]


class RunDetailResponse(BaseModel):
    run_id: str
    title: str
    game: str
    tier: str
    method: str
    vocab_size: int
    max_len: int
    num_candidates: int
    use_eos: bool
    has_live_weights: bool
    summary: dict[str, Any]
    checkpoints: list[dict[str, Any]]
    symbol_legend: list[dict[str, Any]]


class LanguageCheckpointResponse(BaseModel):
    run_id: str
    checkpoint_id: str
    step_index: int
    step_label: str
    vocab_size: int
    max_len: int
    metrics: dict[str, Any]
    mi_matrix: list[list[float]]
    attribute_names: list[str]
    message_meaning_matrix: dict[str, Any]
    objects: list[dict[str, Any]]
    symbol_legend: list[dict[str, Any]]


class PaginatedEpisodesResponse(BaseModel):
    run_id: str
    game: str
    total: int
    offset: int
    limit: int
    items: list[dict[str, Any]]


class RewardTimelineResponse(BaseModel):
    run_id: str
    title: str
    game: str
    method: str
    curve: list[dict[str, Any]]
    phase_markers: list[dict[str, Any]]


class PlaygroundChallengeCandidate(BaseModel):
    slot: int
    item_id: int
    label: str
    attributes: dict[str, str]
    factors: list[int]


class PlaygroundNextResponse(BaseModel):
    challenge_token: str
    run_id: str
    tier: str
    live_inference: bool
    message: list[int]
    symbols: list[dict[str, Any]]
    candidates: list[PlaygroundChallengeCandidate]


class PlaygroundAnswerRequest(BaseModel):
    challenge_token: str
    chosen_slot: int = Field(ge=0, le=31)


class PlaygroundAnswerResponse(BaseModel):
    correct: bool
    target_slot: int
    chosen_slot: int
    agent_choice: int
    agent_correct: bool
    agent_confidences: list[float]
    explanation: str


class PlaygroundComposeRequest(BaseModel):
    run_id: str = "tierA_M6_iterated"
    message: list[int] = Field(min_length=1, max_length=8)
    candidate_ids: list[int] | None = None
    seed: int = 42


class PlaygroundComposeResponse(BaseModel):
    run_id: str
    live_inference: bool
    message: list[int]
    symbols: list[dict[str, Any]]
    picked_slot: int
    candidates: list[dict[str, Any]]
