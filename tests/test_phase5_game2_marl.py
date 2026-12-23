"""Unit tests for Phase 5: TarMAC discrete attention, GAE, IPPO vs MAPPO critics, and channel ablation."""

from __future__ import annotations

import torch

from lexicon.agents import TarMACDiscreteAttention, WalkerPolicy
from lexicon.algos import Game2TrainConfig, compute_episodic_gae, train_game2_marl


def test_tarmac_attention_weights_and_silenced_mode() -> None:
    torch.manual_seed(13)
    tarmac = TarMACDiscreteAttention(vocab_size=12, msg_len=4, walker_hidden_dim=64)
    walker_h = torch.randn(8, 2, 64)
    msgs = torch.randint(0, 12, (8, 2, 4))

    ctx, weights = tarmac(walker_h, msgs, silenced=False)
    assert ctx.shape == (8, 2, 64)
    assert weights.shape == (8, 2, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(8, 2), atol=1e-5)

    ctx_zero, weights_zero = tarmac(walker_h, msgs, silenced=True)
    assert torch.allclose(ctx_zero, torch.zeros_like(ctx))
    assert torch.allclose(weights_zero, torch.full((8, 2, 4), 0.25))


def test_walker_policy_modes_and_episodic_gae() -> None:
    pol_flat = WalkerPolicy(obs_dim=48, num_actions=5, vocab_size=10, msg_len=2, use_tarmac_attention=False)
    pol_attn = WalkerPolicy(obs_dim=49, num_actions=5, vocab_size=10, msg_len=4, use_tarmac_attention=True)

    logits_f, attn_f = pol_flat(torch.randn(4, 1, 48), torch.randint(0, 10, (4, 1, 2)))
    assert logits_f.shape == (4, 1, 5) and attn_f is None

    logits_a, attn_a = pol_attn(torch.randn(4, 2, 49), torch.randint(0, 10, (4, 2, 4)))
    assert logits_a.shape == (4, 2, 5) and attn_a is not None and attn_a.shape == (4, 2, 4)

    # Verify GAE zeroes post-termination steps strictly
    rews = torch.tensor([[0.0], [1.0], [5.0]], dtype=torch.float32)  # step 2 inactive
    vals = torch.tensor([[0.2], [0.4], [9.9]], dtype=torch.float32)
    mask = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float32)
    adv, ret = compute_episodic_gae(rews, vals, mask, gamma=0.9, gae_lambda=1.0)
    assert float(adv[2, 0].item()) == 0.0
    assert float(ret[2, 0].item()) == 0.0
    # At step 1 (terminal active step), return must be exact reward 1.0 without step-2 9.9 leakage
    assert abs(float(ret[1, 0].item()) - 1.0) < 1e-6


def test_game2_mappo_smoke_beats_blind_ceiling_and_drops_on_ablation() -> None:
    cfg = Game2TrainConfig(
        method="mappo",
        grid_size=7,
        num_walkers=1,
        max_steps=16,
        vocab_size=8,
        msg_len=2,
        hidden_dim=64,
        lr=3e-3,
        episodes_per_update=128,
        num_updates=65,
        eval_every=65,
        eval_episodes=256,
        seed=303,
    )
    out = train_game2_marl(cfg, device="cpu")
    s = out["summary"]
    assert s["normal_success_rate"] > 0.45, f"Expected MAPPO > 0.45 (vs 0.25 blind), got {s}"
    assert s["comm_gain_vs_shuffled"] > 0.15, f"Expected positive channel ablation drop, got {s}"
    assert len(out["replays"]) == 6
