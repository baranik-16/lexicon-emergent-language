"""Sanity baselines for Game 1 (Referential) and Game 2 (Guide-and-Navigate)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lexicon.envs.gridworld import ACTION_DELTAS, BatchedGuideNavigateEnv, GridworldConfig
from lexicon.envs.referential import ReferentialBatch, TierAReferentialEnv, TierBReferentialEnv


def _encode_factors_multihot(factors: torch.Tensor, cardinalities: list[int]) -> torch.Tensor:
    """Convert integer factor tensor (..., F) into concatenated one-hot float32 vector."""
    blocks = [
        F.one_hot(factors[..., f].clamp(min=0, max=card - 1), num_classes=card).to(torch.float32)
        for f, card in enumerate(cardinalities)
    ]
    return torch.cat(blocks, dim=-1)


class _BaselineCandidateScorer(nn.Module):
    """Lightweight neural scorer used for best-prior, random-speaker, oracle, and supervised bounds."""

    def __init__(self, query_dim: int, cand_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.query_net = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cand_net = nn.Sequential(
            nn.Linear(cand_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.query_net(query), dim=-1)  # (B, H)
        c = F.normalize(self.cand_net(candidates), dim=-1)  # (B, C, H)
        return torch.einsum("bh,bch->bc", q, c) * 10.0


class _PriorOnlyScorer(nn.Module):
    """No-communication listener scoring candidates purely by prior suitability without speaker input."""

    def __init__(self, cand_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cand_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidates: torch.Tensor) -> torch.Tensor:
        return self.net(candidates).squeeze(-1)  # (B, C)


def evaluate_referential_baselines(
    env: TierAReferentialEnv | TierBReferentialEnv,
    factor_cardinalities: list[int],
    vocab_size: int = 16,
    max_len: int = 4,
    train_steps: int = 350,
    eval_batches: int = 25,
    batch_size: int = 256,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Run all 5 sanity baselines on a Referential Game environment across train, val, and test splits."""
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    cand_dim = env.input_dim
    factor_dim = sum(factor_cardinalities)
    rand_msg_dim = max_len * vocab_size

    def _eval_fn(predict_fn) -> dict[str, float]:
        out: dict[str, float] = {}
        eval_rng = np.random.default_rng(seed + 999)
        with torch.no_grad():
            for split_name in ("train", "val", "test"):
                correct = 0
                total = 0
                for _ in range(eval_batches):
                    batch: ReferentialBatch = env.sample_batch(
                        split_name, batch_size=batch_size, rng=eval_rng, device=dev
                    )
                    preds = predict_fn(batch, eval_rng)
                    correct += int((preds == batch.target_pos).sum().item())
                    total += batch_size
                out[f"{split_name}_acc"] = round(correct / max(total, 1), 4)
        return out

    results: list[dict[str, Any]] = []

    # 1. Uniform No-Communication Chance Listener
    chance_scores = _eval_fn(
        lambda batch, r: torch.from_numpy(
            r.integers(0, env.num_candidates, size=batch.target_pos.shape[0])
        ).to(dev)
    )
    results.append({"baseline": "no_comm_chance", **chance_scores})

    # 2. No-Communication Best-Prior Listener (trained on candidates alone, zero message)
    prior_model = _PriorOnlyScorer(cand_dim=cand_dim).to(dev)
    opt_prior = torch.optim.Adam(prior_model.parameters(), lr=1e-3)
    for _ in range(train_steps):
        batch = env.sample_batch("train", batch_size=batch_size, rng=rng, device=dev)
        logits = prior_model(batch.candidates)
        loss = F.cross_entropy(logits, batch.target_pos)
        opt_prior.zero_grad()
        loss.backward()
        opt_prior.step()
    prior_model.eval()
    prior_scores = _eval_fn(lambda batch, r: prior_model(batch.candidates).argmax(dim=-1))
    results.append({"baseline": "no_comm_best_prior", **prior_scores})

    # 3. Random Speaker + Trained Listener
    rand_spk_model = _BaselineCandidateScorer(query_dim=rand_msg_dim, cand_dim=cand_dim).to(dev)
    opt_rand = torch.optim.Adam(rand_spk_model.parameters(), lr=1e-3)
    for _ in range(train_steps):
        batch = env.sample_batch("train", batch_size=batch_size, rng=rng, device=dev)
        rand_tokens = torch.randint(0, vocab_size, (batch_size, max_len), device=dev)
        msg_flat = F.one_hot(rand_tokens, num_classes=vocab_size).to(torch.float32).reshape(batch_size, -1)
        logits = rand_spk_model(msg_flat, batch.candidates)
        loss = F.cross_entropy(logits, batch.target_pos)
        opt_rand.zero_grad()
        loss.backward()
        opt_rand.step()
    rand_spk_model.eval()

    def _pred_rand_spk(batch: ReferentialBatch, r: np.random.Generator) -> torch.Tensor:
        bsz = batch.target_pos.shape[0]
        toks = torch.from_numpy(r.integers(0, vocab_size, size=(bsz, max_len))).to(dev)
        flat = F.one_hot(toks, num_classes=vocab_size).to(torch.float32).reshape(bsz, -1)
        return rand_spk_model(flat, batch.candidates).argmax(dim=-1)

    results.append({"baseline": "random_speaker", **_eval_fn(_pred_rand_spk)})

    # 4. Oracle Listener (receives ground-truth target factor vector directly)
    oracle_model = _BaselineCandidateScorer(query_dim=factor_dim, cand_dim=cand_dim).to(dev)
    opt_oracle = torch.optim.Adam(oracle_model.parameters(), lr=2e-3)
    for _ in range(train_steps):
        batch = env.sample_batch("train", batch_size=batch_size, rng=rng, device=dev)
        q_fac = _encode_factors_multihot(batch.target_factors, factor_cardinalities)
        logits = oracle_model(q_fac, batch.candidates)
        loss = F.cross_entropy(logits, batch.target_pos)
        opt_oracle.zero_grad()
        loss.backward()
        opt_oracle.step()
    oracle_model.eval()
    oracle_scores = _eval_fn(
        lambda batch, r: oracle_model(
            _encode_factors_multihot(batch.target_factors, factor_cardinalities),
            batch.candidates,
        ).argmax(dim=-1)
    )
    results.append({"baseline": "oracle_listener", **oracle_scores})

    # 5. Supervised Upper Bound (sees continuous target input directly without discrete bottleneck)
    sup_model = _BaselineCandidateScorer(query_dim=cand_dim, cand_dim=cand_dim).to(dev)
    opt_sup = torch.optim.Adam(sup_model.parameters(), lr=2e-3)
    for _ in range(train_steps):
        batch = env.sample_batch("train", batch_size=batch_size, rng=rng, device=dev)
        logits = sup_model(batch.target_inputs, batch.candidates)
        loss = F.cross_entropy(logits, batch.target_pos)
        opt_sup.zero_grad()
        loss.backward()
        opt_sup.step()
    sup_model.eval()
    sup_scores = _eval_fn(lambda batch, r: sup_model(batch.target_inputs, batch.candidates).argmax(dim=-1))
    results.append({"baseline": "supervised_upper_bound", **sup_scores})

    return results


def _greedy_action_toward(
    env: BatchedGuideNavigateEnv,
    walker_pos: np.ndarray,
    target_pos: np.ndarray,
) -> np.ndarray:
    """Choose shortest-path valid grid step toward `target_pos` avoiding pillar walls."""
    bsz = walker_pos.shape[0]
    g = env.cfg.grid_size
    best_act = np.zeros(bsz, dtype=np.int64)
    best_dist = np.full(bsz, 1e9, dtype=np.float32)

    for act_id in (1, 2, 3, 4, 0):
        dr, dc = ACTION_DELTAS[act_id]
        nr = walker_pos[:, 0] + dr
        nc = walker_pos[:, 1] + dc
        in_b = (nr >= 0) & (nr < g) & (nc >= 0) & (nc < g)
        sr = np.clip(nr, 0, g - 1)
        sc = np.clip(nc, 0, g - 1)
        valid = in_b & (~env.walls[sr, sc])
        dist = np.abs(nr - target_pos[:, 0]) + np.abs(nc - target_pos[:, 1])
        improve = valid & (dist < best_dist)
        best_dist = np.where(improve, dist, best_dist)
        best_act = np.where(improve, act_id, best_act)
    return best_act


def evaluate_gridworld_baselines(
    cfg: GridworldConfig | None = None,
    num_episodes: int = 512,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run Game 2 sanity checks: random walker, blind landmark guesser (no-comm), and goal-oracle walker."""
    grid_cfg = cfg or GridworldConfig(num_walkers=1)
    env = BatchedGuideNavigateEnv(config=grid_cfg, batch_size=num_episodes)
    k = grid_cfg.num_walkers
    zero_msgs = np.zeros((num_episodes, grid_cfg.msg_len), dtype=np.int64)

    def _rollout(policy_mode: str) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        env.reset(rng)
        total_return = np.zeros(num_episodes, dtype=np.float32)
        active_ep = np.ones(num_episodes, dtype=bool)
        # For blind landmark commitment: pick one landmark index uniformly at t=0 without guide message
        guessed_landmarks = rng.integers(0, 4, size=(num_episodes, k))

        for _ in range(grid_cfg.max_steps):
            if not np.any(active_ep):
                break
            actions = np.zeros((num_episodes, k), dtype=np.int64)
            for w in range(k):
                if policy_mode == "random_walker":
                    actions[:, w] = rng.integers(0, 5, size=num_episodes)
                elif policy_mode == "no_comm_blind_nav":
                    tgt = env.landmark_pos[np.arange(num_episodes), guessed_landmarks[:, w]]
                    actions[:, w] = _greedy_action_toward(env, env.walker_pos[:, w], tgt)
                elif policy_mode == "oracle_goal_visible":
                    tgt = env.landmark_pos[np.arange(num_episodes), env.goal_landmark[:, w]]
                    actions[:, w] = _greedy_action_toward(env, env.walker_pos[:, w], tgt)
                else:
                    raise ValueError(policy_mode)

            _, rews, dones, _ = env.step(zero_msgs, actions)
            total_return += np.where(active_ep, rews, 0.0)
            active_ep = active_ep & (~dones)

        return {
            "baseline": policy_mode,
            "success_rate": round(float(env.walker_success.mean()), 4),
            "mean_return": round(float(total_return.mean()), 4),
            "mean_steps": round(float(env.step_count.mean()), 2),
        }

    return [
        _rollout("random_walker"),
        _rollout("no_comm_blind_nav"),
        _rollout("oracle_goal_visible"),
    ]
