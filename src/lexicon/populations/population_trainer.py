"""M5: Population Training (N Speakers x N Listeners) with random pairing and periodic partner resets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from lexicon.agents.referential_agents import (
    ReferentialListener,
    ReferentialSpeaker,
    ValueBaseline,
)
from lexicon.algos.referential_trainers import evaluate_referential_pair, extract_language_table
from lexicon.envs.referential import (
    TierAReferentialEnv,
    TierBReferentialEnv,
    compute_referential_reward_breakdown,
)
from lexicon.metrics import analyze_language, evaluate_crossplay_pairs
from lexicon.utils.seed import seed_everything


@dataclass
class PopulationTrainConfig:
    """Configuration for M5 community/population training."""

    pop_size: int = 4  # N speakers x N listeners
    base_method: str = "gumbel"  # "gumbel" or "reinforce"
    vocab_size: int = 16
    max_len: int = 4
    num_candidates: int = 8
    use_eos: bool = True
    eos_token_id: int = 0
    hidden_dim: int = 128
    embed_dim: int = 64
    lr: float = 1.6e-3
    batch_size: int = 256
    epochs: int = 85
    batches_per_agent_per_epoch: int = 12  # total updates per epoch = pop_size * batches_per_agent
    eval_batches: int = 15
    speaker_entropy_coef: float = 0.02
    listener_entropy_coef: float = 0.004
    length_penalty: float = 0.004
    gumbel_tau_start: float = 2.0
    gumbel_tau_end: float = 0.5
    partner_reset: bool = False
    reset_mode: str = "listener"  # "listener" (ease-of-teaching, Li & Bowling 2019) or "alternating"
    reset_interval_epochs: int = 15
    grad_clip: float = 1.0
    seed: int = 300


def _make_speaker(env: TierAReferentialEnv | TierBReferentialEnv, cfg: PopulationTrainConfig, dev: torch.device) -> ReferentialSpeaker:
    return ReferentialSpeaker(
        input_dim=env.input_dim,
        vocab_size=cfg.vocab_size,
        max_len=cfg.max_len,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        use_eos=cfg.use_eos,
        eos_token_id=cfg.eos_token_id,
    ).to(dev)


def _make_listener(env: TierAReferentialEnv | TierBReferentialEnv, cfg: PopulationTrainConfig, dev: torch.device) -> ReferentialListener:
    return ReferentialListener(
        cand_dim=env.input_dim,
        vocab_size=cfg.vocab_size,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
    ).to(dev)


def compute_agent_dialect_fingerprints(
    env: TierAReferentialEnv | TierBReferentialEnv,
    speakers: list[ReferentialSpeaker],
    vocab_size: int,
    max_len: int,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Compute position-by-symbol marginal distributions `(L * V,)` per speaker for UMAP dialect maps."""
    fingerprints: list[dict[str, Any]] = []
    for idx, spk in enumerate(speakers):
        tbl = extract_language_table(env, spk, split="val", device=device)
        msgs = tbl["messages"]  # (M, L)
        pos_hist = np.zeros((max_len, vocab_size), dtype=np.float32)
        for pos in range(max_len):
            bc = np.bincount(msgs[:, pos], minlength=vocab_size).astype(np.float32)
            pos_hist[pos] = bc / max(float(len(msgs)), 1.0)
        fingerprints.append(
            {
                "speaker_index": idx,
                "position_symbol_probs": pos_hist.tolist(),
                "flat_vector": pos_hist.reshape(-1).tolist(),
            }
        )
    return fingerprints


def train_population(
    env: TierAReferentialEnv | TierBReferentialEnv,
    cfg: PopulationTrainConfig,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train a community of N Speakers and N Listeners via random episode pairing and optional resets."""
    if cfg.base_method not in {"gumbel", "reinforce"}:
        raise ValueError(f"Unsupported base_method '{cfg.base_method}'")

    rng = seed_everything(cfg.seed)
    dev = torch.device(device)
    n = cfg.pop_size

    speakers = [_make_speaker(env, cfg, dev) for _ in range(n)]
    listeners = [_make_listener(env, cfg, dev) for _ in range(n)]
    spk_baselines = [ValueBaseline(cfg.hidden_dim).to(dev) for _ in range(n)]
    lst_baselines = [ValueBaseline(cfg.hidden_dim).to(dev) for _ in range(n)]

    spk_opts = [
        torch.optim.Adam(
            list(speakers[i].parameters()) + list(spk_baselines[i].parameters()),
            lr=cfg.lr,
        )
        for i in range(n)
    ]
    lst_opts = [
        torch.optim.Adam(
            list(listeners[j].parameters()) + list(lst_baselines[j].parameters()),
            lr=cfg.lr,
        )
        for j in range(n)
    ]

    reset_events: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    reset_counter = 0
    last_allowed_reset = int(cfg.epochs * 0.78)

    for epoch in range(1, cfg.epochs + 1):
        # Optional periodic partner reset (stop resets in final 22% of epochs so fresh agent converges)
        if (
            cfg.partner_reset
            and cfg.reset_interval_epochs > 0
            and epoch > 1
            and (epoch % cfg.reset_interval_epochs == 0)
            and epoch <= last_allowed_reset
        ):
            target_idx = reset_counter % n
            reset_speaker = (cfg.reset_mode == "alternating") and (reset_counter % 2 == 1) and (n >= 2)
            if reset_speaker:
                speakers[target_idx] = _make_speaker(env, cfg, dev)
                spk_baselines[target_idx] = ValueBaseline(cfg.hidden_dim).to(dev)
                spk_opts[target_idx] = torch.optim.Adam(
                    list(speakers[target_idx].parameters()) + list(spk_baselines[target_idx].parameters()),
                    lr=cfg.lr * 1.25,
                )
                reset_events.append({"epoch": epoch, "role": "speaker", "agent_idx": target_idx})
            else:
                listeners[target_idx] = _make_listener(env, cfg, dev)
                lst_baselines[target_idx] = ValueBaseline(cfg.hidden_dim).to(dev)
                lst_opts[target_idx] = torch.optim.Adam(
                    list(listeners[target_idx].parameters()) + list(lst_baselines[target_idx].parameters()),
                    lr=cfg.lr * 1.25,
                )
                reset_events.append({"epoch": epoch, "role": "listener", "agent_idx": target_idx})
            reset_counter += 1

        progress = (epoch - 1) / max(cfg.epochs - 1, 1)
        tau = cfg.gumbel_tau_start + (cfg.gumbel_tau_end - cfg.gumbel_tau_start) * progress

        total_pair_steps = n * cfg.batches_per_agent_per_epoch
        ep_acc, ep_len, ep_s_ent, ep_l_ent, ep_loss = 0.0, 0.0, 0.0, 0.0, 0.0
        for _ in range(total_pair_steps):
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            spk = speakers[i]
            lst = listeners[j]
            spk.train()
            lst.train()

            batch = env.sample_batch("train", batch_size=cfg.batch_size, rng=rng, device=dev)
            spk_opts[i].zero_grad()
            lst_opts[j].zero_grad()

            if cfg.base_method == "reinforce":
                spk_out = spk.forward_reinforce(batch.target_inputs, greedy=False)
                logits, msg_repr = lst(batch.candidates, messages=spk_out.messages)
                lst_dist = Categorical(logits=logits)
                choices = lst_dist.sample()
                rew = compute_referential_reward_breakdown(
                    listener_choices=choices,
                    target_pos=batch.target_pos,
                    effective_lengths=spk_out.effective_lengths,
                    speaker_entropy=spk_out.entropy.mean(),
                    listener_entropy=lst_dist.entropy().mean(),
                    length_penalty_coef=cfg.length_penalty,
                    speaker_entropy_coef=cfg.speaker_entropy_coef,
                    listener_entropy_coef=cfg.listener_entropy_coef,
                )
                returns = rew["shaped_reward"].detach()
                v_s = spk_baselines[i](spk_out.state_encoding.detach())
                v_l = lst_baselines[j](msg_repr.detach())
                adv_s = (returns - v_s.detach()) / ((returns - v_s.detach()).std().clamp(min=0.15))
                adv_l = (returns - v_l.detach()) / ((returns - v_l.detach()).std().clamp(min=0.15))
                loss = (
                    -(adv_s * spk_out.log_probs).mean()
                    - (adv_l * lst_dist.log_prob(choices)).mean()
                    + 0.5 * (F.mse_loss(v_s, returns) + F.mse_loss(v_l, returns))
                    - cfg.speaker_entropy_coef * spk_out.entropy.mean()
                    - cfg.listener_entropy_coef * lst_dist.entropy().mean()
                )
                step_acc = float(rew["accuracy"].item())
                step_lent = float(lst_dist.entropy().mean().item())
            else:
                spk_out = spk.forward_gumbel(batch.target_inputs, tau=tau)
                logits, _ = lst(batch.candidates, messages_onehot=spk_out.onehot)
                ce_loss = F.cross_entropy(logits, batch.target_pos)
                lst_probs = F.softmax(logits, dim=-1)
                lst_ent = -(lst_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                loss = (
                    ce_loss
                    + cfg.length_penalty * spk_out.effective_lengths.mean()
                    - cfg.speaker_entropy_coef * spk_out.entropy.mean()
                    - cfg.listener_entropy_coef * lst_ent.mean()
                )
                step_acc = float((logits.argmax(dim=-1) == batch.target_pos).to(torch.float32).mean().item())
                step_lent = float(lst_ent.mean().item())

            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(speakers[i].parameters(), cfg.grad_clip)
                torch.nn.utils.clip_grad_norm_(listeners[j].parameters(), cfg.grad_clip)
            spk_opts[i].step()
            lst_opts[j].step()

            ep_acc += step_acc
            ep_len += float(spk_out.effective_lengths.mean().item())
            ep_s_ent += float(spk_out.entropy.mean().item())
            ep_l_ent += step_lent
            ep_loss += float(loss.item())

        denom_p = float(max(total_pair_steps, 1))
        val_ep = None
        if epoch % 6 == 0 or epoch == cfg.epochs:
            val_ep = round(
                evaluate_referential_pair(env, speakers[0], listeners[0], "val", 8, cfg.batch_size, cfg.seed + epoch, device=dev)["accuracy"],
                4,
            )
        history.append(
            {
                "step": epoch,
                "train_acc": round(ep_acc / denom_p, 4),
                "val_acc": val_ep,
                "task_reward": round(ep_acc / denom_p, 4),
                "length_penalty": round(-cfg.length_penalty * (ep_len / denom_p), 5),
                "entropy_bonus": round(
                    cfg.speaker_entropy_coef * (ep_s_ent / denom_p)
                    + cfg.listener_entropy_coef * (ep_l_ent / denom_p),
                    5,
                ),
                "speaker_entropy": round(ep_s_ent / denom_p, 4),
                "listener_entropy": round(ep_l_ent / denom_p, 4),
                "mean_length": round(ep_len / denom_p, 3),
                "loss": round(ep_loss / denom_p, 4),
            }
        )

    # Evaluate intra-population cross-play on validation and locked held-out test sets
    val_cp = evaluate_crossplay_pairs(
        speakers,
        listeners,
        lambda s_ag, l_ag: evaluate_referential_pair(
            env, s_ag, l_ag, split="val", num_batches=cfg.eval_batches, batch_size=cfg.batch_size, seed=cfg.seed + 11_000, device=dev
        )["accuracy"],
    )
    test_cp = evaluate_crossplay_pairs(
        speakers,
        listeners,
        lambda s_ag, l_ag: evaluate_referential_pair(
            env, s_ag, l_ag, split="test", num_batches=cfg.eval_batches, batch_size=cfg.batch_size, seed=cfg.seed + 22_000, device=dev
        )["accuracy"],
    )

    # Compute language structure metrics across every speaker in the community
    per_speaker_metrics: list[dict[str, Any]] = []
    for spk in speakers:
        tbl = extract_language_table(env, spk, split=None, device=dev)
        rep = analyze_language(
            factors=tbl["factors"],
            messages=tbl["messages"],
            vocab_size=cfg.vocab_size,
            meaning_ids=tbl["meaning_ids"],
            continuous_embeddings=tbl.get("continuous_embeddings"),
            use_eos=cfg.use_eos,
            eos_token_id=cfg.eos_token_id,
            topsim_max_samples=1024,
            seed=cfg.seed,
        )["metrics"]
        per_speaker_metrics.append(rep)

    def _mean_metric(key: str) -> float:
        vals = [m[key] for m in per_speaker_metrics if m.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    summary = {
        "pop_size": cfg.pop_size,
        "base_method": cfg.base_method,
        "partner_reset": cfg.partner_reset,
        "reset_mode": cfg.reset_mode if cfg.partner_reset else "none",
        "seed": cfg.seed,
        "val_acc": round(float(np.mean(val_cp["matrix"])), 4),
        "test_self_play_acc": round(test_cp["self_play_mean"], 4),
        "test_intra_pop_cross_play_acc": round(test_cp["cross_play_mean"], 4),
        "test_acc": round(float(np.mean(test_cp["matrix"])), 4),
        "topsim": _mean_metric("topsim"),
        "embedding_topsim": (
            _mean_metric("embedding_topsim")
            if per_speaker_metrics[0].get("embedding_topsim") is not None
            else None
        ),
        "posdis": _mean_metric("posdis"),
        "bosdis": _mean_metric("bosdis"),
        "composite_structure": _mean_metric("composite_structure"),
        "vocab_usage": _mean_metric("vocab_usage"),
        "distinct_messages": round(_mean_metric("distinct_messages"), 1),
        "homonymy": _mean_metric("homonymy_meanings_per_msg"),
        "num_resets": len(reset_events),
    }

    fingerprints = compute_agent_dialect_fingerprints(
        env, speakers, vocab_size=cfg.vocab_size, max_len=cfg.max_len, device=dev
    )

    return {
        "config": asdict(cfg),
        "summary": summary,
        "intra_pop_crossplay": test_cp,
        "fingerprints": fingerprints,
        "reset_events": reset_events,
        "history": history,
        "speakers": speakers,
        "listeners": listeners,
    }
