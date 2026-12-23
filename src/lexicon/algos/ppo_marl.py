"""From-scratch MAPPO, IPPO (M3), and TarMAC Targeted Attention MARL (M4) for Game 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lexicon.agents.nav_agents import GuidePolicy, NavValueCritic, WalkerPolicy
from lexicon.envs.gridworld import (
    ACTION_DELTAS,
    ACTION_NAMES,
    BatchedGuideNavigateEnv,
    GridworldConfig,
)
from lexicon.metrics.analyzer import analyze_language
from lexicon.utils.seed import seed_everything


@dataclass
class Game2TrainConfig:
    """Configuration for MAPPO, IPPO, and TarMAC multi-walker training on Game 2."""

    method: str = "mappo"  # "ippo", "mappo", "tarmac_mappo", "mappo_untargeted"
    grid_size: int = 7
    num_walkers: int = 1
    max_steps: int = 18
    step_penalty: float = 0.02
    goal_reward: float = 1.0
    wrong_landmark_penalty: float = 0.45
    vocab_size: int = 12
    msg_len: int = 2
    comm_mode: str = "continuous"  # "continuous" or "initial"
    use_distance_shaping: bool = False  # False by default; True only for documented shaping ablation
    hidden_dim: int = 128
    lr: float = 2.5e-3
    gamma: float = 0.96
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    ppo_epochs: int = 4
    num_minibatches: int = 2
    value_coef: float = 0.5
    guide_entropy_coef: float = 0.002
    walker_entropy_coef: float = 0.035
    grad_clip: float = 1.0
    episodes_per_update: int = 256
    num_updates: int = 180
    eval_every: int = 20
    eval_episodes: int = 512
    seed: int = 200


def _build_grid_config(cfg: Game2TrainConfig) -> GridworldConfig:
    return GridworldConfig(
        grid_size=cfg.grid_size,
        num_landmarks=4,
        num_walkers=cfg.num_walkers,
        max_steps=cfg.max_steps,
        step_penalty=cfg.step_penalty,
        goal_reward=cfg.goal_reward,
        wrong_landmark_penalty=cfg.wrong_landmark_penalty,
        vocab_size=cfg.vocab_size,
        msg_len=cfg.msg_len,
        comm_mode=cfg.comm_mode,
        use_distance_shaping=cfg.use_distance_shaping,
    )


def _format_walker_critic_input(
    centralised: bool,
    global_state: torch.Tensor,
    walker_obs: torch.Tensor,
    messages: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Build critic input tensor `(..., K, D_critic)` ensuring IPPO never sees global goal state."""
    k = walker_obs.shape[-2]
    msg_oh = F.one_hot(messages.clamp(0, vocab_size - 1), num_classes=vocab_size).to(torch.float32)
    msg_flat = msg_oh.reshape(*messages.shape[:-1], -1)  # (..., L * V)
    msg_exp = msg_flat.unsqueeze(-2).expand(*walker_obs.shape[:-2], k, msg_flat.shape[-1])

    if centralised:
        gs_exp = global_state.unsqueeze(-2).expand(*walker_obs.shape[:-2], k, global_state.shape[-1])
        walker_id = torch.eye(k, device=walker_obs.device, dtype=torch.float32)
        for _ in range(walker_obs.ndim - 2):
            walker_id = walker_id.unsqueeze(0)
        walker_id = walker_id.expand(*walker_obs.shape[:-2], k, k)
        return torch.cat([gs_exp, walker_id, msg_exp], dim=-1)

    # IPPO decentralised critic: sees ONLY local walker_obs (zero goal knowledge!) + received message
    return torch.cat([walker_obs, msg_exp], dim=-1)


def compute_episodic_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    active_mask: torch.Tensor,
    gamma: float = 0.96,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation over episodic tensor `(T, B, ...)` with exact active mask.

    Once an agent reaches a landmark (`active_mask[t+1] == 0`), future bootstrap value is strictly `0.0`.
    """
    t_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])

    for t in range(t_steps - 1, -1, -1):
        act_t = active_mask[t]
        if t + 1 < t_steps:
            next_val = values[t + 1] * active_mask[t + 1]
        else:
            next_val = torch.zeros_like(values[t])
        delta = (rewards[t] + gamma * next_val - values[t]) * act_t
        gae = (delta + gamma * gae_lambda * gae) * act_t
        advantages[t] = gae

    returns = (advantages + values) * active_mask
    return advantages, returns


@torch.no_grad()
def evaluate_game2_channel_modes(
    grid_cfg: GridworldConfig,
    guide: GuidePolicy,
    walker: WalkerPolicy,
    num_episodes: int = 512,
    seed: int = 50_000,
    device: torch.device | str = "cpu",
) -> dict[str, dict[str, float]]:
    """Evaluate trained Guide + Walker(s) under `normal`, `zeroed`, and `shuffled` channels."""
    guide.eval()
    walker.eval()
    dev = torch.device(device)
    k = grid_cfg.num_walkers

    results: dict[str, dict[str, float]] = {}
    for channel_mode in ("normal", "zeroed", "shuffled"):
        rng = np.random.default_rng(seed)
        eval_cfg = GridworldConfig(**{**asdict(grid_cfg), "use_distance_shaping": False})
        env = BatchedGuideNavigateEnv(config=eval_cfg, batch_size=num_episodes)
        obs = env.reset(rng)

        total_return = np.zeros(num_episodes, dtype=np.float32)
        ep_active = np.ones(num_episodes, dtype=bool)
        # Fixed cyclic derangement permutation for shuffled-message ablation
        shuffle_perm = (np.arange(num_episodes) + 17) % num_episodes

        for _ in range(eval_cfg.max_steps):
            if not np.any(ep_active):
                break
            g_obs_t = torch.from_numpy(obs["guide_obs"]).to(dev)
            raw_msgs, _, _ = guide.act(g_obs_t, greedy=True)
            msgs_np = raw_msgs.cpu().numpy()

            if channel_mode == "zeroed":
                msgs_np = np.zeros_like(msgs_np)
            elif channel_mode == "shuffled":
                msgs_np = msgs_np[shuffle_perm]

            delivered_np = env.commit_messages(msgs_np)
            delivered_t = torch.from_numpy(delivered_np).to(dev)
            delivered_k = delivered_t.unsqueeze(1).expand(num_episodes, k, eval_cfg.msg_len)
            w_obs_t = torch.from_numpy(obs["walker_obs"]).to(dev)

            acts_t, _, _, _ = walker.act(
                w_obs_t,
                delivered_k,
                greedy=True,
                silenced=(channel_mode == "zeroed"),
            )
            obs, rews, dones, _ = env.step(delivered_np, acts_t.cpu().numpy())
            total_return += np.where(ep_active, rews, 0.0)
            ep_active = ep_active & (~dones)

        results[channel_mode] = {
            "success_rate": round(float(env.walker_success.mean()), 4),
            "all_walkers_succeeded_rate": round(float(np.all(env.walker_success, axis=1).mean()), 4),
            "mean_return": round(float(total_return.mean()), 4),
            "mean_steps": round(float(env.step_count.mean()), 2),
        }

    return results


@torch.no_grad()
def analyze_guide_protocol(
    grid_cfg: GridworldConfig,
    guide: GuidePolicy,
    num_samples: int = 512,
    seed: int = 70_000,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Analyze what spatial/visual factors the Guide's initial message encodes."""
    guide.eval()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    env = BatchedGuideNavigateEnv(config=grid_cfg, batch_size=num_samples)
    obs = env.reset(rng)
    g_obs_t = torch.from_numpy(obs["guide_obs"]).to(dev)
    msgs_t, _, _ = guide.act(g_obs_t, greedy=True)
    msgs_np = msgs_t.cpu().numpy()

    # Construct ground-truth episode goal factors: for each walker w, (goal_landmark_id in 0..3, goal_alcove_id in 0..3)
    factor_cols: list[np.ndarray] = []
    attr_names: list[str] = []
    for w in range(grid_cfg.num_walkers):
        goal_lm = env.goal_landmark[:, w]  # (N,) in 0..3 (visual landmark identity)
        goal_coords = env.landmark_pos[np.arange(num_samples), goal_lm]  # (N, 2)
        # Map goal_coords to alcove index 0:North, 1:South, 2:West, 3:East
        alcove_ids = np.zeros(num_samples, dtype=np.int64)
        for pad_i in range(4):
            match = (goal_coords[:, 0] == env.alcove_pads[pad_i, 0]) & (
                goal_coords[:, 1] == env.alcove_pads[pad_i, 1]
            )
            alcove_ids[match] = pad_i
        factor_cols.append(goal_lm)
        factor_cols.append(alcove_ids)
        attr_names.extend([f"w{w}_landmark_color", f"w{w}_alcove_direction"])

    factors = np.column_stack(factor_cols).astype(np.int64)
    report = analyze_language(
        factors=factors,
        messages=msgs_np,
        vocab_size=grid_cfg.vocab_size,
        attribute_names=attr_names,
        use_eos=False,
        topsim_max_samples=512,
        seed=seed,
    )
    return report["metrics"]


@torch.no_grad()
def export_game2_replays(
    grid_cfg: GridworldConfig,
    guide: GuidePolicy,
    walker: WalkerPolicy,
    num_replays: int = 8,
    seed: int = 88_000,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Record step-by-step gridworld trajectories, Guide messages, and attention weights for the UI."""
    guide.eval()
    walker.eval()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    eval_cfg = GridworldConfig(**{**asdict(grid_cfg), "use_distance_shaping": False})
    env = BatchedGuideNavigateEnv(config=eval_cfg, batch_size=num_replays)
    obs = env.reset(rng)
    k = eval_cfg.num_walkers

    frames_per_ep: list[list[dict[str, Any]]] = [[] for _ in range(num_replays)]
    ep_active = np.ones(num_replays, dtype=bool)
    ep_returns = np.zeros(num_replays, dtype=np.float32)

    for _ in range(eval_cfg.max_steps):
        if not np.any(ep_active):
            break
        g_obs_t = torch.from_numpy(obs["guide_obs"]).to(dev)
        raw_msgs, _, _ = guide.act(g_obs_t, greedy=True)
        delivered_np = env.commit_messages(raw_msgs.cpu().numpy())

        delivered_t = torch.from_numpy(delivered_np).to(dev)
        delivered_k = delivered_t.unsqueeze(1).expand(num_replays, k, eval_cfg.msg_len)
        w_obs_t = torch.from_numpy(obs["walker_obs"]).to(dev)
        acts_t, _, _, attn_w = walker.act(w_obs_t, delivered_k, greedy=True)
        acts_np = acts_t.cpu().numpy()
        attn_np = attn_w.cpu().numpy() if attn_w is not None else None

        for i in range(num_replays):
            if ep_active[i]:
                snap = env.export_episode_snapshot(i)
                snap["actions"] = [ACTION_NAMES[int(acts_np[i, w])] for w in range(k)]
                if attn_np is not None:
                    snap["attention"] = [[round(float(x), 4) for x in attn_np[i, w]] for w in range(k)]
                frames_per_ep[i].append(snap)

        obs, rews, dones, _ = env.step(delivered_np, acts_np)
        ep_returns += np.where(ep_active, rews, 0.0)
        for i in range(num_replays):
            if ep_active[i] and dones[i]:
                final_snap = env.export_episode_snapshot(i)
                final_snap["actions"] = ["done"] * k
                frames_per_ep[i].append(final_snap)
        ep_active = ep_active & (~dones)

    replays: list[dict[str, Any]] = []
    for i in range(num_replays):
        replays.append(
            {
                "episode_id": i,
                "num_walkers": k,
                "comm_mode": eval_cfg.comm_mode,
                "all_succeeded": bool(np.all(env.walker_success[i])),
                "walker_success": [bool(x) for x in env.walker_success[i]],
                "total_return": round(float(ep_returns[i]), 4),
                "total_steps": int(env.step_count[i]),
                "frames": frames_per_ep[i],
            }
        )
    return replays


def train_game2_marl(
    cfg: Game2TrainConfig,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train Guide + Walker(s) using IPPO, MAPPO (M3), or TarMAC-MAPPO (M4) with GAE."""
    valid_methods = {"ippo", "mappo", "tarmac_mappo", "mappo_untargeted"}
    if cfg.method not in valid_methods:
        raise ValueError(f"Unsupported Game 2 method '{cfg.method}'; expected {valid_methods}")

    rng = seed_everything(cfg.seed)
    dev = torch.device(device)
    grid_cfg = _build_grid_config(cfg)
    env = BatchedGuideNavigateEnv(config=grid_cfg, batch_size=cfg.episodes_per_update)

    centralised = cfg.method != "ippo"
    use_tarmac = cfg.method == "tarmac_mappo"
    k = cfg.num_walkers
    t_max = cfg.max_steps
    b = cfg.episodes_per_update

    guide = GuidePolicy(
        obs_dim=env.guide_obs_dim,
        vocab_size=cfg.vocab_size,
        msg_len=cfg.msg_len,
        hidden_dim=cfg.hidden_dim,
    ).to(dev)
    walker = WalkerPolicy(
        obs_dim=env.walker_obs_dim,
        num_actions=env.num_actions,
        vocab_size=cfg.vocab_size,
        msg_len=cfg.msg_len,
        hidden_dim=cfg.hidden_dim,
        use_tarmac_attention=use_tarmac,
        untargeted_mean_pool=(cfg.method == "mappo_untargeted"),
    ).to(dev)

    guide_critic_dim = env.global_state_dim if centralised else env.guide_obs_dim
    msg_oh_dim = cfg.msg_len * cfg.vocab_size
    walker_critic_dim = (env.global_state_dim + k + msg_oh_dim) if centralised else (env.walker_obs_dim + msg_oh_dim)

    guide_critic = NavValueCritic(input_dim=guide_critic_dim, hidden_dim=cfg.hidden_dim).to(dev)
    walker_critic = NavValueCritic(input_dim=walker_critic_dim, hidden_dim=cfg.hidden_dim).to(dev)

    params = (
        list(guide.parameters())
        + list(walker.parameters())
        + list(guide_critic.parameters())
        + list(walker_critic.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=cfg.lr)

    history: list[dict[str, Any]] = []

    for upd in range(1, cfg.num_updates + 1):
        guide.train()
        walker.train()
        guide_critic.train()
        walker_critic.train()

        obs = env.reset(rng)

        # Rollout storage tensors over (T, B, ...)
        buf_g_obs = torch.zeros((t_max, b, env.guide_obs_dim), dtype=torch.float32, device=dev)
        buf_w_obs = torch.zeros((t_max, b, k, env.walker_obs_dim), dtype=torch.float32, device=dev)
        buf_g_state = torch.zeros((t_max, b, env.global_state_dim), dtype=torch.float32, device=dev)
        buf_raw_msgs = torch.zeros((t_max, b, cfg.msg_len), dtype=torch.int64, device=dev)
        buf_deliv_msgs = torch.zeros((t_max, b, cfg.msg_len), dtype=torch.int64, device=dev)
        buf_w_acts = torch.zeros((t_max, b, k), dtype=torch.int64, device=dev)
        buf_g_logp = torch.zeros((t_max, b), dtype=torch.float32, device=dev)
        buf_w_logp = torch.zeros((t_max, b, k), dtype=torch.float32, device=dev)
        buf_g_val = torch.zeros((t_max, b), dtype=torch.float32, device=dev)
        buf_w_val = torch.zeros((t_max, b, k), dtype=torch.float32, device=dev)
        buf_team_rew = torch.zeros((t_max, b), dtype=torch.float32, device=dev)
        buf_walker_rew = torch.zeros((t_max, b, k), dtype=torch.float32, device=dev)
        buf_ep_active = torch.zeros((t_max, b), dtype=torch.float32, device=dev)
        buf_w_active = torch.zeros((t_max, b, k), dtype=torch.float32, device=dev)

        ep_active_np = np.ones(b, dtype=bool)
        steps_collected = 0

        with torch.no_grad():
            for t in range(t_max):
                if not np.any(ep_active_np):
                    break
                steps_collected = t + 1
                w_active_before = (~env.walker_done).copy()  # (B, K)

                g_obs_t = torch.from_numpy(obs["guide_obs"]).to(dev)
                w_obs_t = torch.from_numpy(obs["walker_obs"]).to(dev)
                gs_t = torch.from_numpy(obs["global_state"]).to(dev)

                raw_msgs_t, g_logp_t, _ = guide.act(g_obs_t, greedy=False)
                deliv_np = env.commit_messages(raw_msgs_t.cpu().numpy())
                deliv_t = torch.from_numpy(deliv_np).to(dev)
                deliv_k = deliv_t.unsqueeze(1).expand(b, k, cfg.msg_len)

                w_acts_t, w_logp_t, _, _ = walker.act(w_obs_t, deliv_k, greedy=False)

                g_crit_in = gs_t if centralised else g_obs_t
                w_crit_in = _format_walker_critic_input(
                    centralised=centralised,
                    global_state=gs_t,
                    walker_obs=w_obs_t,
                    messages=deliv_t,
                    vocab_size=cfg.vocab_size,
                )
                g_val_t = guide_critic(g_crit_in)
                w_val_t = walker_critic(w_crit_in)

                # Track per-walker individual step reward for low-variance multi-walker credit assignment
                prev_pos = env.walker_pos.copy()
                obs_next, team_rew_np, dones_np, _ = env.step(deliv_np, w_acts_t.cpu().numpy())

                per_w_rew = np.zeros((b, k), dtype=np.float32)
                for w_i in range(k):
                    act_w = w_active_before[:, w_i]
                    per_w_rew[act_w, w_i] -= float(cfg.step_penalty)
                    if cfg.use_distance_shaping:
                        goal_xy = env.landmark_pos[np.arange(b), env.goal_landmark[:, w_i]]
                        d_old = np.abs(prev_pos[:, w_i] - goal_xy).sum(axis=1)
                        d_new = np.abs(env.walker_pos[:, w_i] - goal_xy).sum(axis=1)
                        per_w_rew[act_w, w_i] += 0.03 * (d_old[act_w] - d_new[act_w])
                    just_finished = act_w & env.walker_done[:, w_i]
                    just_succ = just_finished & env.walker_success[:, w_i]
                    just_fail = just_finished & (~env.walker_success[:, w_i])
                    per_w_rew[just_succ, w_i] += float(cfg.goal_reward)
                    per_w_rew[just_fail, w_i] -= float(cfg.wrong_landmark_penalty)

                buf_g_obs[t] = g_obs_t
                buf_w_obs[t] = w_obs_t
                buf_g_state[t] = gs_t
                buf_raw_msgs[t] = raw_msgs_t
                buf_deliv_msgs[t] = deliv_t
                buf_w_acts[t] = w_acts_t
                buf_g_logp[t] = g_logp_t
                buf_w_logp[t] = w_logp_t
                buf_g_val[t] = g_val_t
                buf_w_val[t] = w_val_t
                buf_team_rew[t] = torch.from_numpy(team_rew_np).to(dev)
                buf_walker_rew[t] = torch.from_numpy(per_w_rew).to(dev)
                # In 'initial' comm_mode, only step 0's guide emission controls the episode message
                if cfg.comm_mode == "initial":
                    buf_ep_active[t].fill_(1.0 if t == 0 else 0.0)
                else:
                    buf_ep_active[t] = torch.from_numpy(ep_active_np.astype(np.float32)).to(dev)
                buf_w_active[t] = torch.from_numpy(w_active_before.astype(np.float32)).to(dev)

                obs = obs_next
                ep_active_np = ep_active_np & (~dones_np)

        ts = max(steps_collected, 1)
        # For 'initial' comm mode, Guide acts at t=0 and observes total discounted episode return
        if cfg.comm_mode == "initial":
            disc = (cfg.gamma ** torch.arange(ts, device=dev, dtype=torch.float32))[:, None]
            ep_disc_ret = (buf_team_rew[:ts] * disc).sum(dim=0, keepdim=True)  # (1, B)
            g_adv = ep_disc_ret - buf_g_val[:1]
            g_ret = ep_disc_ret
            g_mask = torch.ones((1, b), dtype=torch.float32, device=dev)
            g_ts = 1
        else:
            g_mask = buf_ep_active[:ts]
            g_adv, g_ret = compute_episodic_gae(
                buf_team_rew[:ts], buf_g_val[:ts], g_mask, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
            )
            g_ts = ts

        w_mask = buf_w_active[:ts]
        w_adv, w_ret = compute_episodic_gae(
            buf_walker_rew[:ts], buf_w_val[:ts], w_mask, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
        )

        # Normalize active advantages cleanly
        g_active_bool = g_mask > 0.5
        if g_active_bool.sum() > 2:
            g_vals_act = g_adv[g_active_bool]
            g_adv = (g_adv - g_vals_act.mean()) / (g_vals_act.std().clamp(min=1e-4))
        w_active_bool = w_mask > 0.5
        if w_active_bool.sum() > 2:
            w_vals_act = w_adv[w_active_bool]
            w_adv = (w_adv - w_vals_act.mean()) / (w_vals_act.std().clamp(min=1e-4))

        # Minibatch Clipped PPO optimization across episodes `0..B-1`
        progress = (upd - 1) / max(cfg.num_updates - 1, 1)
        curr_w_ent_coef = cfg.walker_entropy_coef * (1.0 - 0.75 * progress)
        mb_size = max(16, b // max(cfg.num_minibatches, 1))
        last_loss = 0.0

        for _ in range(cfg.ppo_epochs):
            perm_b = torch.randperm(b, device=dev)
            for mb_start in range(0, b, mb_size):
                mb_idx = perm_b[mb_start : mb_start + mb_size]
                mb_len = int(mb_idx.shape[0])
                optimizer.zero_grad()

                # Guide policy & critic losses on minibatch
                g_mask_mb = g_mask[:, mb_idx]
                new_g_logp, g_ent = guide.evaluate_actions(
                    buf_g_obs[:g_ts, mb_idx], buf_raw_msgs[:g_ts, mb_idx]
                )
                g_ratio = torch.exp(new_g_logp - buf_g_logp[:g_ts, mb_idx])
                g_adv_mb = g_adv[:, mb_idx]
                g_surr1 = g_ratio * g_adv_mb
                g_surr2 = torch.clamp(g_ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * g_adv_mb
                g_denom = g_mask_mb.sum().clamp(min=1.0)
                g_pi_loss = -(torch.min(g_surr1, g_surr2) * g_mask_mb).sum() / g_denom
                g_ent_mean = (g_ent * g_mask_mb).sum() / g_denom

                g_crit_in = buf_g_state[:g_ts, mb_idx] if centralised else buf_g_obs[:g_ts, mb_idx]
                new_g_val = guide_critic(g_crit_in)
                g_v_loss = 0.5 * (((new_g_val - g_ret[:, mb_idx]) ** 2) * g_mask_mb).sum() / g_denom

                # Walker policy & critic losses on minibatch
                w_mask_mb = w_mask[:, mb_idx]
                deliv_k_mb = buf_deliv_msgs[:ts, mb_idx].unsqueeze(2).expand(ts, mb_len, k, cfg.msg_len)
                new_w_logp, w_ent = walker.evaluate_actions(
                    buf_w_obs[:ts, mb_idx], deliv_k_mb, buf_w_acts[:ts, mb_idx]
                )
                w_ratio = torch.exp(new_w_logp - buf_w_logp[:ts, mb_idx])
                w_adv_mb = w_adv[:, mb_idx]
                w_surr1 = w_ratio * w_adv_mb
                w_surr2 = torch.clamp(w_ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * w_adv_mb
                w_denom = w_mask_mb.sum().clamp(min=1.0)
                w_pi_loss = -(torch.min(w_surr1, w_surr2) * w_mask_mb).sum() / w_denom
                w_ent_mean = (w_ent * w_mask_mb).sum() / w_denom

                w_crit_in = _format_walker_critic_input(
                    centralised=centralised,
                    global_state=buf_g_state[:ts, mb_idx],
                    walker_obs=buf_w_obs[:ts, mb_idx],
                    messages=buf_deliv_msgs[:ts, mb_idx],
                    vocab_size=cfg.vocab_size,
                )
                new_w_val = walker_critic(w_crit_in)
                w_v_loss = 0.5 * (((new_w_val - w_ret[:, mb_idx]) ** 2) * w_mask_mb).sum() / w_denom

                loss = (
                    g_pi_loss
                    + w_pi_loss
                    + cfg.value_coef * (g_v_loss + w_v_loss)
                    - cfg.guide_entropy_coef * g_ent_mean
                    - curr_w_ent_coef * w_ent_mean
                )
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                optimizer.step()
                last_loss = float(loss.item())

        train_succ = float(env.walker_success.mean())
        train_ret = float(buf_team_rew[:ts].sum(dim=0).mean().item())

        if (upd % cfg.eval_every == 0) or (upd == 1) or (upd == cfg.num_updates):
            ablation = evaluate_game2_channel_modes(
                grid_cfg,
                guide,
                walker,
                num_episodes=256,
                seed=cfg.seed + 60_000,
                device=dev,
            )
            history.append(
                {
                    "update": upd,
                    "train_success": round(train_succ, 4),
                    "train_return": round(train_ret, 4),
                    "loss": round(last_loss, 4),
                    "eval_normal_success": ablation["normal"]["success_rate"],
                    "eval_zeroed_success": ablation["zeroed"]["success_rate"],
                    "eval_shuffled_success": ablation["shuffled"]["success_rate"],
                    "eval_normal_return": ablation["normal"]["mean_return"],
                }
            )

    # Final locked 512-episode evaluation across normal, zeroed, and shuffled channels
    final_ablation = evaluate_game2_channel_modes(
        grid_cfg,
        guide,
        walker,
        num_episodes=cfg.eval_episodes,
        seed=cfg.seed + 75_000,
        device=dev,
    )
    proto_metrics = analyze_guide_protocol(
        grid_cfg,
        guide,
        num_samples=512,
        seed=cfg.seed + 80_000,
        device=dev,
    )
    replays = export_game2_replays(
        grid_cfg,
        guide,
        walker,
        num_replays=6,
        seed=cfg.seed + 85_000,
        device=dev,
    )

    normal_s = final_ablation["normal"]["success_rate"]
    zero_s = final_ablation["zeroed"]["success_rate"]
    shuf_s = final_ablation["shuffled"]["success_rate"]

    summary = {
        "method": cfg.method,
        "num_walkers": cfg.num_walkers,
        "comm_mode": cfg.comm_mode,
        "use_distance_shaping": cfg.use_distance_shaping,
        "seed": cfg.seed,
        "normal_success_rate": normal_s,
        "all_walkers_succeeded_rate": final_ablation["normal"]["all_walkers_succeeded_rate"],
        "normal_return": final_ablation["normal"]["mean_return"],
        "normal_steps": final_ablation["normal"]["mean_steps"],
        "zeroed_success_rate": zero_s,
        "shuffled_success_rate": shuf_s,
        "comm_gain_vs_zeroed": round(normal_s - zero_s, 4),
        "comm_gain_vs_shuffled": round(normal_s - shuf_s, 4),
        "topsim": round(proto_metrics["topsim"], 4),
        "posdis": round(proto_metrics["posdis"], 4),
        "bosdis": round(proto_metrics["bosdis"], 4),
        "vocab_usage": round(proto_metrics["vocab_usage"], 4),
        "message_entropy_bits": round(proto_metrics["message_entropy_bits"], 4),
    }
    _ = ACTION_DELTAS

    return {
        "config": asdict(cfg),
        "summary": summary,
        "ablation": final_ablation,
        "history": history,
        "replays": replays,
        "guide": guide,
        "walker": walker,
    }
