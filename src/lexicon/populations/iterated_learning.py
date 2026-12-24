"""M6: Neural Iterated Learning — cultural transmission across generations through a data bottleneck."""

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
from lexicon.metrics import analyze_language
from lexicon.utils.seed import seed_everything


@dataclass
class IteratedLearningConfig:
    """Configuration for M6 Neural Iterated Learning (Kirby et al., 2014; Ren et al., 2020)."""

    num_generations: int = 8
    bottleneck_size: int = 192  # limited number of training examples transmitted from S_{g-1} -> S_g
    base_method: str = "gumbel"  # "gumbel" or "reinforce" during interaction phase
    vocab_size: int = 16
    max_len: int = 4
    num_candidates: int = 8
    use_eos: bool = True
    eos_token_id: int = 0
    hidden_dim: int = 128
    embed_dim: int = 64
    imitation_steps: int = 180
    imitation_batch_size: int = 64
    imitation_lr: float = 2.5e-3
    interaction_epochs: int = 32
    batches_per_epoch: int = 20
    batch_size: int = 256
    speaker_interaction_lr: float = 8e-4  # slightly gentler speaker LR preserves transmitted grammar
    listener_interaction_lr: float = 2.0e-3
    speaker_entropy_coef: float = 0.015
    listener_entropy_coef: float = 0.003
    length_penalty: float = 0.004
    gumbel_tau: float = 1.0
    eval_batches: int = 15
    grad_clip: float = 1.0
    seed: int = 400


def _sample_train_only_bottleneck_inputs(
    env: TierAReferentialEnv | TierBReferentialEnv,
    bottleneck_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Sample `bottleneck_size` inputs strictly from the `train` partition (zero val/test leakage)."""
    if isinstance(env, TierAReferentialEnv):
        train_pool = env.splits.train_idx
        replace = bottleneck_size > len(train_pool)
        chosen = rng.choice(train_pool, size=bottleneck_size, replace=replace)
        return torch.from_numpy(env.dataset.one_hot[chosen]).to(device)

    # Tier B CUB: sample photographs strictly from `train` bird species
    train_classes = env.splits.train_classes
    chosen_cls = rng.choice(train_classes, size=bottleneck_size, replace=True)
    img_idxs = np.array(
        [int(rng.choice(env.splits.class_to_images[int(c)])) for c in chosen_cls],
        dtype=np.int64,
    )
    return torch.from_numpy(env.splits.embeddings[img_idxs]).to(device)


def _imitate_teacher_on_bottleneck(
    student: ReferentialSpeaker,
    bottleneck_inputs: torch.Tensor,
    teacher_messages: torch.Tensor,
    cfg: IteratedLearningConfig,
    rng: np.random.Generator,
) -> float:
    """Train fresh `student` speaker via teacher-forced token cross-entropy on the B bottleneck pairs."""
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=cfg.imitation_lr)
    n_examples = bottleneck_inputs.shape[0]
    mb = min(cfg.imitation_batch_size, n_examples)
    last_loss = 0.0

    for _ in range(cfg.imitation_steps):
        idx = rng.integers(0, n_examples, size=mb)
        x_mb = bottleneck_inputs[idx]
        target_toks = teacher_messages[idx]  # (mb, L)

        opt.zero_grad()
        h = student.object_encoder(x_mb)
        prev_emb = student.bos_embed.expand(mb, -1)
        step_losses: list[torch.Tensor] = []

        # Teacher-forced autoregressive imitation across active message positions
        for pos in range(student.max_len):
            h = student.gru_cell(prev_emb, h)
            logits = student.vocab_head(h)
            step_losses.append(F.cross_entropy(logits, target_toks[:, pos]))
            prev_emb = student.token_embed(target_toks[:, pos])

        loss = torch.stack(step_losses).mean()
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
        opt.step()
        last_loss = float(loss.item())

    return last_loss


def train_iterated_learning(
    env: TierAReferentialEnv | TierBReferentialEnv,
    cfg: IteratedLearningConfig,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run G generations of Neural Iterated Learning (imitation bottleneck + cooperative interaction)."""
    if cfg.base_method not in {"gumbel", "reinforce"}:
        raise ValueError(f"Unsupported base_method '{cfg.base_method}'")

    rng = seed_everything(cfg.seed)
    dev = torch.device(device)

    generation_logs: list[dict[str, Any]] = []
    prev_speaker: ReferentialSpeaker | None = None
    final_speaker: ReferentialSpeaker | None = None
    final_listener: ReferentialListener | None = None

    for gen in range(cfg.num_generations):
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

        imitation_loss = None
        pre_interaction_topsim = None
        if prev_speaker is not None:
            bn_inputs = _sample_train_only_bottleneck_inputs(env, cfg.bottleneck_size, rng, dev)
            with torch.no_grad():
                teacher_msgs = prev_speaker.greedy_messages(bn_inputs)
            imitation_loss = _imitate_teacher_on_bottleneck(
                student=speaker,
                bottleneck_inputs=bn_inputs,
                teacher_messages=teacher_msgs,
                cfg=cfg,
                rng=rng,
            )
            pre_tbl = extract_language_table(env, speaker, split="val", device=dev)
            pre_interaction_topsim = analyze_language(
                factors=pre_tbl["factors"],
                messages=pre_tbl["messages"],
                vocab_size=cfg.vocab_size,
                use_eos=cfg.use_eos,
                eos_token_id=cfg.eos_token_id,
                topsim_max_samples=410,
                seed=cfg.seed + gen,
            )["metrics"]["topsim"]

        # Phase 2 of Generation g: Cooperative Referential Interaction
        spk_base = ValueBaseline(cfg.hidden_dim).to(dev)
        lst_base = ValueBaseline(cfg.hidden_dim).to(dev)
        spk_lr = cfg.listener_interaction_lr if gen == 0 else cfg.speaker_interaction_lr
        opt = torch.optim.Adam(
            [
                {"params": speaker.parameters(), "lr": spk_lr},
                {"params": listener.parameters(), "lr": cfg.listener_interaction_lr},
                {"params": spk_base.parameters(), "lr": cfg.listener_interaction_lr},
                {"params": lst_base.parameters(), "lr": cfg.listener_interaction_lr},
            ]
        )

        # Warm up fresh listener for 4 quick epochs when gen >= 1 so noisy random listener gradients
        # do not erase the freshly transmitted speaker protocol before grounding!
        warmup_epochs = 4 if gen >= 1 else 0
        for ep in range(1, cfg.interaction_epochs + 1):
            freeze_spk = ep <= warmup_epochs
            speaker.train(not freeze_spk)
            listener.train()

            for _ in range(cfg.batches_per_epoch):
                batch = env.sample_batch("train", batch_size=cfg.batch_size, rng=rng, device=dev)
                opt.zero_grad()

                if cfg.base_method == "reinforce" or freeze_spk:
                    if freeze_spk:
                        with torch.no_grad():
                            msgs = speaker.greedy_messages(batch.target_inputs)
                        logits, _ = listener(batch.candidates, messages=msgs)
                        loss = F.cross_entropy(logits, batch.target_pos)
                    else:
                        spk_out = speaker.forward_reinforce(batch.target_inputs, greedy=False)
                        logits, msg_repr = listener(batch.candidates, messages=spk_out.messages)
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
                        ret = rew["shaped_reward"].detach()
                        vs = spk_base(spk_out.state_encoding.detach())
                        vl = lst_base(msg_repr.detach())
                        adv_s = (ret - vs.detach()) / ((ret - vs.detach()).std().clamp(min=0.15))
                        adv_l = (ret - vl.detach()) / ((ret - vl.detach()).std().clamp(min=0.15))
                        loss = (
                            -(adv_s * spk_out.log_probs).mean()
                            - (adv_l * lst_dist.log_prob(choices)).mean()
                            + 0.5 * (F.mse_loss(vs, ret) + F.mse_loss(vl, ret))
                            - cfg.speaker_entropy_coef * spk_out.entropy.mean()
                            - cfg.listener_entropy_coef * lst_dist.entropy().mean()
                        )
                else:
                    spk_out = speaker.forward_gumbel(batch.target_inputs, tau=cfg.gumbel_tau)
                    logits, _ = listener(batch.candidates, messages_onehot=spk_out.onehot)
                    ce = F.cross_entropy(logits, batch.target_pos)
                    lp = F.softmax(logits, dim=-1)
                    lent = -(lp * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                    loss = (
                        ce
                        + cfg.length_penalty * spk_out.effective_lengths.mean()
                        - cfg.speaker_entropy_coef * spk_out.entropy.mean()
                        - cfg.listener_entropy_coef * lent.mean()
                    )

                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(speaker.parameters()) + list(listener.parameters()),
                        cfg.grad_clip,
                    )
                opt.step()

        # Evaluate Generation g
        val_eval = evaluate_referential_pair(
            env, speaker, listener, split="val", num_batches=cfg.eval_batches, batch_size=cfg.batch_size, seed=cfg.seed + 10_000 + gen, device=dev
        )
        test_eval = evaluate_referential_pair(
            env, speaker, listener, split="test", num_batches=cfg.eval_batches, batch_size=cfg.batch_size, seed=cfg.seed + 20_000 + gen, device=dev
        )
        inter_gen_acc = None
        if prev_speaker is not None:
            inter_gen_acc = evaluate_referential_pair(
                env, prev_speaker, listener, split="test", num_batches=cfg.eval_batches, batch_size=cfg.batch_size, seed=cfg.seed + 30_000 + gen, device=dev
            )["accuracy"]

        full_tbl = extract_language_table(env, speaker, split=None, device=dev)
        rep = analyze_language(
            factors=full_tbl["factors"],
            messages=full_tbl["messages"],
            vocab_size=cfg.vocab_size,
            meaning_ids=full_tbl["meaning_ids"],
            continuous_embeddings=full_tbl.get("continuous_embeddings"),
            use_eos=cfg.use_eos,
            eos_token_id=cfg.eos_token_id,
            topsim_max_samples=1024,
            seed=cfg.seed + gen,
        )["metrics"]

        gen_row = {
            "generation": gen,
            "bottleneck_size": cfg.bottleneck_size,
            "base_method": cfg.base_method,
            "seed": cfg.seed,
            "imitation_loss": round(imitation_loss, 4) if imitation_loss is not None else None,
            "pre_interaction_topsim": (
                round(pre_interaction_topsim, 4) if pre_interaction_topsim is not None else None
            ),
            "val_acc": round(val_eval["accuracy"], 4),
            "test_acc": round(test_eval["accuracy"], 4),
            "inter_generation_acc": round(inter_gen_acc, 4) if inter_gen_acc is not None else None,
            "topsim": round(rep["topsim"], 4),
            "embedding_topsim": (
                round(rep["embedding_topsim"], 4) if rep["embedding_topsim"] is not None else None
            ),
            "posdis": round(rep["posdis"], 4),
            "bosdis": round(rep["bosdis"], 4),
            "composite_structure": round(rep["composite_structure"], 4),
            "vocab_usage": round(rep["vocab_usage"], 4),
            "distinct_messages": int(rep["distinct_messages"]),
            "homonymy": round(rep["homonymy_meanings_per_msg"], 4),
        }
        generation_logs.append(gen_row)
        prev_speaker = speaker
        final_speaker = speaker
        final_listener = listener

    assert final_speaker is not None and final_listener is not None
    gen0 = generation_logs[0]
    gen_last = generation_logs[-1]
    summary = {
        **gen_last,
        "gen0_test_acc": gen0["test_acc"],
        "gen0_topsim": gen0["topsim"],
        "gen0_posdis": gen0["posdis"],
        "topsim_gain_over_gen0": round(gen_last["topsim"] - gen0["topsim"], 4),
        "posdis_gain_over_gen0": round(gen_last["posdis"] - gen0["posdis"], 4),
        "structure_gain_over_gen0": round(
            gen_last["composite_structure"] - gen0["composite_structure"], 4
        ),
    }

    return {
        "config": asdict(cfg),
        "summary": summary,
        "generations": generation_logs,
        "speaker": final_speaker,
        "listener": final_listener,
    }
