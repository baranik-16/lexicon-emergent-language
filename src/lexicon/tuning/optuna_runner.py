"""Optuna TPE + MedianPruner hyperparameter tuning strictly on validation accuracy (zero test leakage)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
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
from lexicon.metrics.information import compute_lexicon_information_metrics
from lexicon.populations import (
    IteratedLearningConfig,
    PopulationTrainConfig,
    train_iterated_learning,
    train_population,
)
from lexicon.utils.seed import seed_everything


def _compute_validation_objective(
    val_acc: float,
    vocab_usage: float,
    min_vocab_usage: float = 0.15,
    degenerate_penalty: float = 0.05,
) -> float:
    """Pre-registered validation tuning objective (`docs/decisions.md` Section 2.1).

    Maximises validation accuracy with a small `-0.05` penalty only when vocabulary usage
    collapses below 15%, never touching test split accuracy or test compositionality metrics.
    """
    penalty = degenerate_penalty if vocab_usage < min_vocab_usage else 0.0
    return float(val_acc - penalty)


def _run_prunable_two_agent_trial(
    trial: optuna.Trial,
    env: TierAReferentialEnv | TierBReferentialEnv,
    method: str,
    vocab_size: int,
    max_len: int,
    use_eos: bool,
    epochs: int,
    batches_per_epoch: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> float:
    """Run a fast prunable validation-only trial for M1 (`reinforce`) or M2 (`gumbel`)."""
    lr = trial.suggest_float("lr", 5e-4, 3.5e-3, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [96, 128, 192, 256])
    spk_ent = trial.suggest_float("speaker_entropy_coef", 0.004, 0.06, log=True)
    lst_ent = trial.suggest_float("listener_entropy_coef", 0.001, 0.015, log=True)
    len_pen = trial.suggest_float("length_penalty", 0.0, 0.012)
    tau_start = trial.suggest_float("gumbel_tau_start", 1.2, 2.8) if method == "gumbel" else 2.0
    tau_end = trial.suggest_float("gumbel_tau_end", 0.35, 1.1) if method == "gumbel" else 0.5

    rng = seed_everything(seed + trial.number)
    speaker = ReferentialSpeaker(
        input_dim=env.input_dim,
        vocab_size=vocab_size,
        max_len=max_len,
        hidden_dim=hidden_dim,
        embed_dim=64,
        use_eos=use_eos,
    ).to(device)
    listener = ReferentialListener(
        cand_dim=env.input_dim,
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        embed_dim=64,
    ).to(device)
    spk_base = ValueBaseline(hidden_dim).to(device)
    lst_base = ValueBaseline(hidden_dim).to(device)

    params = list(speaker.parameters()) + list(listener.parameters())
    if method == "reinforce":
        params += list(spk_base.parameters()) + list(lst_base.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    best_val_obj = -1.0
    for ep in range(1, epochs + 1):
        speaker.train()
        listener.train()
        progress = (ep - 1) / max(epochs - 1, 1)
        tau = tau_start + (tau_end - tau_start) * progress

        for _ in range(batches_per_epoch):
            batch = env.sample_batch("train", batch_size=batch_size, rng=rng, device=device)
            opt.zero_grad()
            if method == "reinforce":
                spk_out = speaker.forward_reinforce(batch.target_inputs, greedy=False)
                logits, msg_repr = listener(batch.candidates, messages=spk_out.messages)
                dist = Categorical(logits=logits)
                choices = dist.sample()
                rew = compute_referential_reward_breakdown(
                    listener_choices=choices,
                    target_pos=batch.target_pos,
                    effective_lengths=spk_out.effective_lengths,
                    speaker_entropy=spk_out.entropy.mean(),
                    listener_entropy=dist.entropy().mean(),
                    length_penalty_coef=len_pen,
                    speaker_entropy_coef=spk_ent,
                    listener_entropy_coef=lst_ent,
                )
                ret = rew["shaped_reward"].detach()
                vs = spk_base(spk_out.state_encoding.detach())
                vl = lst_base(msg_repr.detach())
                adv_s = (ret - vs.detach()) / ((ret - vs.detach()).std().clamp(min=0.15))
                adv_l = (ret - vl.detach()) / ((ret - vl.detach()).std().clamp(min=0.15))
                loss = (
                    -(adv_s * spk_out.log_probs).mean()
                    - (adv_l * dist.log_prob(choices)).mean()
                    + 0.5 * (F.mse_loss(vs, ret) + F.mse_loss(vl, ret))
                    - spk_ent * spk_out.entropy.mean()
                    - lst_ent * dist.entropy().mean()
                )
            else:
                spk_out = speaker.forward_gumbel(batch.target_inputs, tau=tau)
                logits, _ = listener(batch.candidates, messages_onehot=spk_out.onehot)
                ce = F.cross_entropy(logits, batch.target_pos)
                lp = F.softmax(logits, dim=-1)
                lent = -(lp * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                loss = (
                    ce
                    + len_pen * spk_out.effective_lengths.mean()
                    - spk_ent * spk_out.entropy.mean()
                    - lst_ent * lent.mean()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if ep % 15 == 0 or ep == epochs:
            val_acc = evaluate_referential_pair(
                env, speaker, listener, split="val", num_batches=12, batch_size=batch_size, seed=seed + 5000, device=device
            )["accuracy"]
            val_tbl = extract_language_table(env, speaker, split="val", device=device)
            v_usage = compute_lexicon_information_metrics(
                val_tbl["messages"], vocab_size=vocab_size, use_eos=use_eos
            )["vocab_usage"]
            val_obj = _compute_validation_objective(val_acc, v_usage)
            best_val_obj = max(best_val_obj, val_obj)

            trial.report(val_obj, step=ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_val_obj


def run_optuna_study_for_method(
    method_key: str,
    env: TierAReferentialEnv,
    storage_db_path: Path,
    n_trials: int = 30,
    vocab_size: int = 16,
    max_len: int = 4,
    use_eos: bool = True,
    trial_epochs: int = 60,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run a seeded Optuna TPE + MedianPruner study on `val` ONLY for `method_key`."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev = torch.device(device)
    storage_url = f"sqlite:///{storage_db_path.resolve().as_posix()}"

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=15)
    study = optuna.create_study(
        study_name=f"lexicon_{method_key}_v1",
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    remaining = max(0, n_trials - len(study.trials))

    def objective(trial: optuna.Trial) -> float:
        if method_key in {"M1_REINFORCE", "M2_Gumbel"}:
            base_m = "reinforce" if method_key == "M1_REINFORCE" else "gumbel"
            return _run_prunable_two_agent_trial(
                trial=trial,
                env=env,
                method=base_m,
                vocab_size=vocab_size,
                max_len=max_len,
                use_eos=use_eos,
                epochs=trial_epochs,
                batches_per_epoch=20,
                batch_size=256,
                seed=seed,
                device=dev,
            )

        if method_key == "M5_Pop_N4_Reset":
            lr = trial.suggest_float("lr", 7e-4, 3.0e-3, log=True)
            hidden_dim = trial.suggest_categorical("hidden_dim", [96, 128, 192])
            spk_ent = trial.suggest_float("speaker_entropy_coef", 0.005, 0.04, log=True)
            reset_int = trial.suggest_categorical("reset_interval_epochs", [12, 16, 22])
            tau_end = trial.suggest_float("gumbel_tau_end", 0.4, 1.0)

            p_cfg = PopulationTrainConfig(
                pop_size=4,
                base_method="gumbel",
                vocab_size=vocab_size,
                max_len=max_len,
                use_eos=use_eos,
                hidden_dim=hidden_dim,
                lr=lr,
                epochs=40,
                batches_per_agent_per_epoch=8,
                eval_batches=8,
                speaker_entropy_coef=spk_ent,
                gumbel_tau_end=tau_end,
                partner_reset=True,
                reset_mode="listener",
                reset_interval_epochs=reset_int,
                seed=seed + trial.number,
            )
            out = train_population(env, p_cfg, device=dev)
            return _compute_validation_objective(out["summary"]["val_acc"], out["summary"]["vocab_usage"])

        if method_key == "M6_IteratedLearning":
            bn_size = trial.suggest_categorical("bottleneck_size", [192, 320, 512, 768])
            hidden_dim = trial.suggest_categorical("hidden_dim", [96, 128, 192])
            spk_lr = trial.suggest_float("speaker_interaction_lr", 4e-4, 1.6e-3, log=True)
            lst_lr = trial.suggest_float("listener_interaction_lr", 1.0e-3, 3.0e-3, log=True)
            imit_steps = trial.suggest_categorical("imitation_steps", [140, 200, 260])

            il_cfg = IteratedLearningConfig(
                num_generations=5,
                bottleneck_size=bn_size,
                base_method="gumbel",
                vocab_size=vocab_size,
                max_len=max_len,
                use_eos=use_eos,
                hidden_dim=hidden_dim,
                imitation_steps=imit_steps,
                interaction_epochs=18,
                batches_per_epoch=14,
                speaker_interaction_lr=spk_lr,
                listener_interaction_lr=lst_lr,
                eval_batches=8,
                seed=seed + trial.number,
            )
            out = train_iterated_learning(env, il_cfg, device=dev)
            # Evaluate strictly on validation accuracy!
            return _compute_validation_objective(out["summary"]["val_acc"], out["summary"]["vocab_usage"])

        raise ValueError(f"Unknown Optuna method_key: {method_key}")

    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    _ = np.mean([t.value for t in completed if t.value is not None]) if completed else 0.0

    return {
        "method": method_key,
        "total_trials": len(study.trials),
        "completed_trials": len(completed),
        "pruned_trials": len(pruned),
        "best_val_objective": round(float(study.best_value), 4),
        "best_params": dict(study.best_params),
    }
