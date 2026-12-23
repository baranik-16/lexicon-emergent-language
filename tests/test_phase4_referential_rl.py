"""Unit tests for Phase 4: Speaker/Listener architectures, REINFORCE (M1), and Gumbel-Softmax (M2)."""

from __future__ import annotations

import torch

from lexicon.agents import ReferentialListener, ReferentialSpeaker
from lexicon.algos import ReferentialTrainConfig, train_referential_pair
from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.envs import TierAReferentialEnv


def test_gumbel_straight_through_is_discrete_forward_and_differentiable_backward() -> None:
    torch.manual_seed(7)
    speaker = ReferentialSpeaker(input_dim=16, vocab_size=8, max_len=3, hidden_dim=32, embed_dim=16)
    listener = ReferentialListener(cand_dim=16, vocab_size=8, hidden_dim=32, embed_dim=16)

    x = torch.randn(10, 16)
    cands = torch.randn(10, 4, 16)
    targets = torch.zeros(10, dtype=torch.int64)

    out = speaker.forward_gumbel(x, tau=1.2)
    assert out.onehot is not None
    # Forward pass one-hot vectors must be exact {0, 1} discrete selections
    assert torch.allclose(out.onehot.sum(dim=-1), torch.ones(10, 3))
    assert torch.all((out.onehot == 0.0) | (out.onehot == 1.0))

    logits, _ = listener(cands, messages_onehot=out.onehot)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    # Backward pass must deliver non-zero gradients all the way into speaker's first linear layer
    first_linear = speaker.object_encoder[0]
    assert isinstance(first_linear, torch.nn.Linear)
    assert first_linear.weight.grad is not None
    assert float(first_linear.weight.grad.abs().sum().item()) > 0.0


def test_reinforce_and_gumbel_beat_chance_on_mini_tier_a() -> None:
    ds = generate_tier_a(num_attributes=3, num_values=4, seed=21)  # 64 objects, C=4 -> 25% chance
    splits = build_tier_a_splits(ds, train_ratio=0.75, val_ratio=0.125, seed=21)
    env = TierAReferentialEnv(splits, num_candidates=4)

    for method in ("reinforce", "gumbel"):
        cfg = ReferentialTrainConfig(
            method=method,
            vocab_size=10,
            max_len=3,
            num_candidates=4,
            use_eos=False,
            hidden_dim=64,
            embed_dim=32,
            lr=3e-3,
            batch_size=128,
            epochs=35,
            batches_per_epoch=15,
            eval_batches=8,
            eval_every=7,
            speaker_entropy_coef=0.02,
            listener_entropy_coef=0.005,
            length_penalty=0.0,
            seed=5,
        )
        res = train_referential_pair(env, cfg, device="cpu")
        assert res["summary"]["val_acc"] > 0.60, (
            f"{method} failed to learn well above 0.25 chance: {res['summary']}"
        )
        assert len(res["history"]) >= 7
