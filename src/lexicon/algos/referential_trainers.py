"""From-scratch training loops for M1 (REINFORCE + learned baseline) and M2 (Gumbel-Softmax ST)."""

from __future__ import annotations

from copy import deepcopy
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
from lexicon.envs.referential import (
    TierAReferentialEnv,
    TierBReferentialEnv,
    compute_referential_reward_breakdown,
)
from lexicon.metrics.analyzer import analyze_language
from lexicon.utils.seed import seed_everything


@dataclass
class ReferentialTrainConfig:
    """Hyperparameters and logging schedule for Game 1 (Referential Game)."""

    method: str = "reinforce"  # "reinforce" (M1) or "gumbel" (M2)
    vocab_size: int = 16
    max_len: int = 4
    num_candidates: int = 8
    use_eos: bool = True
    eos_token_id: int = 0
    hidden_dim: int = 128
    embed_dim: int = 64
    lr: float = 1.5e-3
    batch_size: int = 256
    epochs: int = 120
    batches_per_epoch: int = 25
    eval_batches: int = 20
    eval_every: int = 5
    patience: int = 35  # early stopping in epochs on validation accuracy
    speaker_entropy_coef: float = 0.03
    listener_entropy_coef: float = 0.005
    length_penalty: float = 0.005
    gumbel_tau_start: float = 2.0
    gumbel_tau_end: float = 0.5
    grad_clip: float = 1.0
    reinforce_hybrid_listener: bool = False  # False = pure RL policy gradient for BOTH agents per Section 5
    seed: int = 0


@torch.no_grad()
def evaluate_referential_pair(
    env: TierAReferentialEnv | TierBReferentialEnv,
    speaker: ReferentialSpeaker,
    listener: ReferentialListener,
    split: str,
    num_batches: int = 20,
    batch_size: int = 256,
    seed: int = 12345,
    length_penalty: float = 0.0,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Evaluate Speaker + Listener using strictly discrete greedy symbol tokens on `split`."""
    speaker.eval()
    listener.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    total_correct = 0
    total_count = 0
    lengths_sum = 0.0
    spk_ent_sum = 0.0
    lst_ent_sum = 0.0

    for _ in range(num_batches):
        batch = env.sample_batch(split, batch_size=batch_size, rng=rng, device=dev)
        spk_out = speaker.forward_reinforce(batch.target_inputs, greedy=True)
        logits, _ = listener(batch.candidates, messages=spk_out.messages)
        preds = logits.argmax(dim=-1)
        lst_dist = Categorical(logits=logits)

        total_correct += int((preds == batch.target_pos).sum().item())
        total_count += batch_size
        lengths_sum += float(spk_out.effective_lengths.mean().item())
        spk_ent_sum += float(spk_out.entropy.mean().item())
        lst_ent_sum += float(lst_dist.entropy().mean().item())

    acc = total_correct / max(total_count, 1)
    mean_len = lengths_sum / max(num_batches, 1)
    return {
        "accuracy": float(acc),
        "mean_length": float(mean_len),
        "shaped_reward": float(acc - length_penalty * mean_len),
        "speaker_entropy": float(spk_ent_sum / max(num_batches, 1)),
        "listener_entropy": float(lst_ent_sum / max(num_batches, 1)),
    }


@torch.no_grad()
def extract_language_table(
    env: TierAReferentialEnv | TierBReferentialEnv,
    speaker: ReferentialSpeaker,
    split: str | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Extract deterministic discrete `object/class -> message` table for language metrics & UI."""
    speaker.eval()
    dev = torch.device(device)

    if isinstance(env, TierAReferentialEnv):
        if split is None:
            inputs = torch.from_numpy(env.dataset.one_hot).to(dev)
            factors = env.dataset.factors.copy()
            ids = env.dataset.object_ids.copy()
            cont_emb = None
        else:
            inp_t, fac_t, id_t = env.get_split_tensors(split, device=dev)
            inputs = inp_t
            factors = fac_t.cpu().numpy()
            ids = id_t.cpu().numpy()
            cont_emb = None
    else:
        # Tier B: evaluate on class centroid prototypes AND/OR sampled images; prototypes give clean 200-species table
        inp_t, fac_t, id_t = env.get_class_prototypes(split=split, device=dev)
        inputs = inp_t
        factors = fac_t.cpu().numpy()
        ids = id_t.cpu().numpy()
        cont_emb = inp_t.cpu().numpy()

    chunks: list[np.ndarray] = []
    chunk_size = 1024
    for start in range(0, inputs.shape[0], chunk_size):
        msgs = speaker.greedy_messages(inputs[start : start + chunk_size])
        chunks.append(msgs.cpu().numpy().astype(np.int64))

    messages = np.concatenate(chunks, axis=0)
    out = {
        "messages": messages,
        "factors": factors,
        "meaning_ids": ids,
    }
    if cont_emb is not None:
        out["continuous_embeddings"] = cont_emb
    return out


def train_referential_pair(
    env: TierAReferentialEnv | TierBReferentialEnv,
    cfg: ReferentialTrainConfig,
    device: torch.device | str = "cpu",
    snapshot_epochs: tuple[int, ...] = (0, 5, 15, 30, 60, 90, 120),
    compute_test_at_end: bool = True,
    track_val_structure: bool = True,
) -> dict[str, Any]:
    """Train a Speaker-Listener pair with M1 (REINFORCE + baseline) or M2 (Gumbel-Softmax ST).

    Guarantees:
      - Zero test leakage: early stopping and checkpoint selection inspect `val` accuracy ONLY.
      - Logs decomposed reward curves (`task_reward`, `length_penalty`, `entropy_bonus`, etc.) per epoch.
      - Captures discrete language-table checkpoints for the Language Lab evolution scrubber.
    """
    if cfg.method not in {"reinforce", "gumbel"}:
        raise ValueError(f"Unsupported referential method '{cfg.method}'")

    rng = seed_everything(cfg.seed)
    dev = torch.device(device)

    speaker = ReferentialSpeaker(
        input_dim=env.input_dim,
        vocab_size=cfg.vocab_size,
        max_len=cfg.max_len,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        use_eos=cfg.use_eos,
        eos_token_id=cfg.eos_token_id,
    ).to(dev)
    listener = ReferentialListener(
        cand_dim=env.input_dim,
        vocab_size=cfg.vocab_size,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
    ).to(dev)

    spk_baseline = ValueBaseline(state_dim=cfg.hidden_dim).to(dev)
    lst_baseline = ValueBaseline(state_dim=cfg.hidden_dim).to(dev)

    params = list(speaker.parameters()) + list(listener.parameters())
    if cfg.method == "reinforce":
        params += list(spk_baseline.parameters()) + list(lst_baseline.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    history: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    snapshot_set = set(snapshot_epochs)

    best_val_acc = -1.0
    best_epoch = 0
    best_speaker_state = deepcopy(speaker.state_dict())
    best_listener_state = deepcopy(listener.state_dict())
    epochs_since_improve = 0

    # Epoch 0 (untrained) snapshot & validation score
    init_val = evaluate_referential_pair(
        env,
        speaker,
        listener,
        split="val",
        num_batches=cfg.eval_batches,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 10_000,
        length_penalty=cfg.length_penalty,
        device=dev,
    )
    if 0 in snapshot_set:
        tbl0 = extract_language_table(env, speaker, split="val", device=dev)
        ana0 = analyze_language(
            factors=tbl0["factors"],
            messages=tbl0["messages"],
            vocab_size=cfg.vocab_size,
            use_eos=cfg.use_eos,
            eos_token_id=cfg.eos_token_id,
            topsim_max_samples=410,
            seed=cfg.seed,
        )["metrics"]
        snapshots.append(
            {
                "epoch": 0,
                "val_acc": init_val["accuracy"],
                "topsim": ana0["topsim"],
                "posdis": ana0["posdis"],
                "bosdis": ana0["bosdis"],
                "messages_sample": tbl0["messages"][:128].tolist(),
                "factors_sample": tbl0["factors"][:128].tolist(),
            }
        )

    for epoch in range(1, cfg.epochs + 1):
        speaker.train()
        listener.train()
        spk_baseline.train()
        lst_baseline.train()

        progress = (epoch - 1) / max(cfg.epochs - 1, 1)
        tau = cfg.gumbel_tau_start + (cfg.gumbel_tau_end - cfg.gumbel_tau_start) * progress

        ep_task_rew = 0.0
        ep_len_pen = 0.0
        ep_ent_bonus = 0.0
        ep_spk_ent = 0.0
        ep_lst_ent = 0.0
        ep_len = 0.0
        ep_loss = 0.0

        for _ in range(cfg.batches_per_epoch):
            batch = env.sample_batch("train", batch_size=cfg.batch_size, rng=rng, device=dev)
            optimizer.zero_grad()

            if cfg.method == "reinforce":
                spk_out = speaker.forward_reinforce(batch.target_inputs, greedy=False)
                logits, msg_repr = listener(batch.candidates, messages=spk_out.messages)
                lst_dist = Categorical(logits=logits)
                if cfg.reinforce_hybrid_listener:
                    lst_choices = logits.argmax(dim=-1)
                else:
                    lst_choices = lst_dist.sample()
                lst_log_prob = lst_dist.log_prob(lst_choices)
                lst_entropy = lst_dist.entropy()

                rew = compute_referential_reward_breakdown(
                    listener_choices=lst_choices,
                    target_pos=batch.target_pos,
                    effective_lengths=spk_out.effective_lengths,
                    speaker_entropy=spk_out.entropy.mean(),
                    listener_entropy=lst_entropy.mean(),
                    length_penalty_coef=cfg.length_penalty,
                    speaker_entropy_coef=cfg.speaker_entropy_coef,
                    listener_entropy_coef=cfg.listener_entropy_coef,
                )
                returns = rew["shaped_reward"].detach()  # (B,)

                v_spk = spk_baseline(spk_out.state_encoding.detach())
                v_lst = lst_baseline(msg_repr.detach())
                adv_spk = returns - v_spk.detach()
                adv_lst = returns - v_lst.detach()
                # Mild advantage scaling prevents early flat-plateau stalls while remaining unbiased in sign
                adv_spk = adv_spk / (adv_spk.std().clamp(min=0.15))
                adv_lst = adv_lst / (adv_lst.std().clamp(min=0.15))

                spk_pg_loss = -(adv_spk * spk_out.log_probs).mean()
                if cfg.reinforce_hybrid_listener:
                    lst_pg_loss = F.cross_entropy(logits, batch.target_pos)
                else:
                    lst_pg_loss = -(adv_lst * lst_log_prob).mean()

                value_loss = 0.5 * (F.mse_loss(v_spk, returns) + F.mse_loss(v_lst, returns))
                entropy_reg = (
                    cfg.speaker_entropy_coef * spk_out.entropy.mean()
                    + cfg.listener_entropy_coef * lst_entropy.mean()
                )
                loss = spk_pg_loss + lst_pg_loss + value_loss - entropy_reg

            else:
                # M2: Gumbel-Softmax Straight-Through differentiable discrete channel
                spk_out = speaker.forward_gumbel(batch.target_inputs, tau=tau)
                logits, _ = listener(batch.candidates, messages_onehot=spk_out.onehot)
                ce_loss = F.cross_entropy(logits, batch.target_pos)
                lst_probs = F.softmax(logits, dim=-1)
                lst_entropy = -(lst_probs * F.log_softmax(logits, dim=-1)).sum(dim=-1)

                preds = logits.argmax(dim=-1)
                rew = compute_referential_reward_breakdown(
                    listener_choices=preds,
                    target_pos=batch.target_pos,
                    effective_lengths=spk_out.effective_lengths,
                    speaker_entropy=spk_out.entropy.mean(),
                    listener_entropy=lst_entropy.mean(),
                    length_penalty_coef=cfg.length_penalty,
                    speaker_entropy_coef=cfg.speaker_entropy_coef,
                    listener_entropy_coef=cfg.listener_entropy_coef,
                )

                len_loss = cfg.length_penalty * spk_out.effective_lengths.mean()
                entropy_reg = (
                    cfg.speaker_entropy_coef * spk_out.entropy.mean()
                    + cfg.listener_entropy_coef * lst_entropy.mean()
                )
                loss = ce_loss + len_loss - entropy_reg

            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()

            ep_task_rew += float(rew["accuracy"].item())
            ep_len_pen += float(rew["length_penalty_term"].mean().item())
            ep_ent_bonus += float(rew["entropy_bonus"].item())
            ep_spk_ent += float(rew["speaker_entropy"].item())
            ep_lst_ent += float(rew["listener_entropy"].item())
            ep_len += float(rew["mean_length"].item())
            ep_loss += float(loss.item())

        denom = float(cfg.batches_per_epoch)
        log_row: dict[str, Any] = {
            "epoch": epoch,
            "train_acc": round(ep_task_rew / denom, 4),
            "task_reward": round(ep_task_rew / denom, 4),
            "length_penalty_term": round(ep_len_pen / denom, 5),
            "entropy_bonus": round(ep_ent_bonus / denom, 5),
            "speaker_entropy": round(ep_spk_ent / denom, 4),
            "listener_entropy": round(ep_lst_ent / denom, 4),
            "mean_length": round(ep_len / denom, 3),
            "loss": round(ep_loss / denom, 4),
            "gumbel_tau": round(tau, 4) if cfg.method == "gumbel" else None,
        }

        should_eval = (epoch % cfg.eval_every == 0) or (epoch == cfg.epochs) or (epoch in snapshot_set)
        if should_eval:
            val_res = evaluate_referential_pair(
                env,
                speaker,
                listener,
                split="val",
                num_batches=cfg.eval_batches,
                batch_size=cfg.batch_size,
                seed=cfg.seed + 10_000,
                length_penalty=cfg.length_penalty,
                device=dev,
            )
            log_row["val_acc"] = round(val_res["accuracy"], 4)
            if track_val_structure or (epoch in snapshot_set):
                val_tbl = extract_language_table(env, speaker, split="val", device=dev)
                val_ana = analyze_language(
                    factors=val_tbl["factors"],
                    messages=val_tbl["messages"],
                    vocab_size=cfg.vocab_size,
                    use_eos=cfg.use_eos,
                    eos_token_id=cfg.eos_token_id,
                    topsim_max_samples=410,
                    seed=cfg.seed,
                )["metrics"]
                log_row["val_topsim"] = round(val_ana["topsim"], 4)
                log_row["val_posdis"] = round(val_ana["posdis"], 4)
                log_row["val_bosdis"] = round(val_ana["bosdis"], 4)
                log_row["val_vocab_usage"] = round(val_ana["vocab_usage"], 4)

                if epoch in snapshot_set:
                    snapshots.append(
                        {
                            "epoch": epoch,
                            "val_acc": log_row["val_acc"],
                            "topsim": log_row["val_topsim"],
                            "posdis": log_row["val_posdis"],
                            "bosdis": log_row["val_bosdis"],
                            "messages_sample": val_tbl["messages"][:128].tolist(),
                            "factors_sample": val_tbl["factors"][:128].tolist(),
                        }
                    )

            if val_res["accuracy"] > best_val_acc + 1e-5:
                best_val_acc = val_res["accuracy"]
                best_epoch = epoch
                best_speaker_state = deepcopy(speaker.state_dict())
                best_listener_state = deepcopy(listener.state_dict())
                epochs_since_improve = 0
            else:
                epochs_since_improve += cfg.eval_every

        history.append(log_row)
        if epochs_since_improve >= cfg.patience:
            break

    # Restore best validation weights prior to final locked assessment
    speaker.load_state_dict(best_speaker_state)
    listener.load_state_dict(best_listener_state)
    speaker.eval()
    listener.eval()

    final_train = evaluate_referential_pair(
        env,
        speaker,
        listener,
        split="train",
        num_batches=cfg.eval_batches,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 20_000,
        length_penalty=cfg.length_penalty,
        device=dev,
    )
    final_val = evaluate_referential_pair(
        env,
        speaker,
        listener,
        split="val",
        num_batches=cfg.eval_batches,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 30_000,
        length_penalty=cfg.length_penalty,
        device=dev,
    )
    final_test = (
        evaluate_referential_pair(
            env,
            speaker,
            listener,
            split="test",
            num_batches=cfg.eval_batches,
            batch_size=cfg.batch_size,
            seed=cfg.seed + 40_000,
            length_penalty=cfg.length_penalty,
            device=dev,
        )
        if compute_test_at_end
        else {"accuracy": float("nan"), "mean_length": float("nan")}
    )

    full_table = extract_language_table(env, speaker, split=None, device=dev)
    lang_report = analyze_language(
        factors=full_table["factors"],
        messages=full_table["messages"],
        vocab_size=cfg.vocab_size,
        meaning_ids=full_table["meaning_ids"],
        continuous_embeddings=full_table.get("continuous_embeddings"),
        use_eos=cfg.use_eos,
        eos_token_id=cfg.eos_token_id,
        topsim_max_samples=1024,
        seed=cfg.seed,
    )

    summary = {
        "method": cfg.method,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "train_acc": round(final_train["accuracy"], 4),
        "val_acc": round(final_val["accuracy"], 4),
        "test_acc": round(final_test["accuracy"], 4) if compute_test_at_end else None,
        "mean_emitted_length": round(lang_report["metrics"]["mean_emitted_length"], 3),
        "mean_content_length": round(lang_report["metrics"]["mean_content_length"], 3),
        "topsim": round(lang_report["metrics"]["topsim"], 4),
        "embedding_topsim": (
            round(lang_report["metrics"]["embedding_topsim"], 4)
            if lang_report["metrics"]["embedding_topsim"] is not None
            else None
        ),
        "posdis": round(lang_report["metrics"]["posdis"], 4),
        "bosdis": round(lang_report["metrics"]["bosdis"], 4),
        "composite_structure": round(lang_report["metrics"]["composite_structure"], 4),
        "message_entropy_bits": round(lang_report["metrics"]["message_entropy_bits"], 4),
        "mutual_info_bits": round(lang_report["metrics"]["mutual_info_meaning_message_bits"], 4),
        "vocab_usage": round(lang_report["metrics"]["vocab_usage"], 4),
        "distinct_messages": int(lang_report["metrics"]["distinct_messages"]),
        "homonymy": round(lang_report["metrics"]["homonymy_meanings_per_msg"], 4),
        "collision_rate": round(lang_report["metrics"]["collision_rate"], 4),
        "zipf_slope": round(lang_report["metrics"]["zipf_slope"], 4),
    }

    return {
        "config": asdict(cfg),
        "summary": summary,
        "history": history,
        "snapshots": snapshots,
        "language_report": lang_report,
        "full_language_table": full_table,
        "speaker": speaker,
        "listener": listener,
    }
