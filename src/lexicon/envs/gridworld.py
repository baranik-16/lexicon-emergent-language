"""Game 2: Guide-and-Navigate multi-landmark cooperative gridworld (1 Guide + 1..3 Walkers)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ACTION_DELTAS = np.array(
    [
        [0, 0],   # 0: stay
        [-1, 0],  # 1: up
        [1, 0],   # 2: down
        [0, -1],  # 3: left
        [0, 1],   # 4: right
    ],
    dtype=np.int32,
)
ACTION_NAMES = ["stay", "up", "down", "left", "right"]
LANDMARK_COLORS = ["crimson", "amber", "emerald", "cobalt"]
LANDMARK_SHAPES = ["shrine", "beacon", "obelisk", "arch"]


@dataclass
class GridworldConfig:
    """Configuration for the multi-room / multi-landmark Guide-and-Navigate gridworld."""

    grid_size: int = 7
    num_landmarks: int = 4
    num_walkers: int = 1
    max_steps: int = 18
    step_penalty: float = 0.02
    goal_reward: float = 1.0
    wrong_landmark_penalty: float = 0.45
    vocab_size: int = 12
    msg_len: int = 2
    comm_mode: str = "continuous"  # "continuous" (every step) or "initial" (step 0 held constant)
    use_distance_shaping: bool = False  # documented optional ablation; False by default


class BatchedGuideNavigateEnv:
    """Vectorized cooperative Guide-and-Navigate gridworld in NumPy.

    Layout (default 7x7):
      - Four room alcoves separated by 4 interior pillar walls at (1,1), (1,5), (5,1), (5,5).
      - Each episode places 4 visual landmarks (characterised by distinct color & shape one-hots)
        onto a random permutation of the 4 alcove pads `[(0, 3), (6, 3), (3, 0), (3, 6)]`.
      - Walker(s) spawn near the central hall and observe their own position, wall sensors, and
        all landmark locations + visual features, WITHOUT knowing which landmark is their goal.
      - Stationary Guide observes all landmark locations + each walker's assigned goal landmark
        and current position, and emits discrete message symbol(s).
      - Stepping onto any landmark commits that walker's destination:
          * Assigned goal landmark -> `+goal_reward`, walker marked finished (`succeeded=True`).
          * Wrong landmark -> `-wrong_landmark_penalty`, walker marked finished (`succeeded=False`).
        This prevents blind walkers from sweeping all 4 landmarks without communicating, enforcing
        an exact `1 / num_landmarks` (`25%`) non-communicating success ceiling.
    """

    def __init__(self, config: GridworldConfig | None = None, batch_size: int = 32) -> None:
        self.cfg = config or GridworldConfig()
        if self.cfg.grid_size < 5:
            raise ValueError("grid_size must be >= 5.")
        if self.cfg.num_landmarks != 4:
            raise ValueError("Standard room layout expects num_landmarks == 4.")
        if self.cfg.num_walkers < 1 or self.cfg.num_walkers > 3:
            raise ValueError("num_walkers must be in {1, 2, 3}.")
        if self.cfg.comm_mode not in {"continuous", "initial"}:
            raise ValueError("comm_mode must be 'continuous' or 'initial'.")

        self.batch_size = batch_size
        g = self.cfg.grid_size
        mid = g // 2

        self.walls = np.zeros((g, g), dtype=bool)
        # Symmetrical interior room pillars leaving clear corridors to all 4 alcoves
        for wr in (1, g - 2):
            for wc in (1, g - 2):
                self.walls[wr, wc] = True

        self.alcove_pads = np.array(
            [
                [0, mid],
                [g - 1, mid],
                [mid, 0],
                [mid, g - 1],
            ],
            dtype=np.int32,
        )
        self.spawn_pads = np.array(
            [
                [mid, mid],
                [mid - 1, mid],
                [mid + 1, mid],
                [mid, mid - 1],
                [mid, mid + 1],
            ],
            dtype=np.int32,
        )

        # Persistent episode state arrays
        self.landmark_pos = np.zeros((batch_size, 4, 2), dtype=np.int32)
        self.walker_pos = np.zeros((batch_size, self.cfg.num_walkers, 2), dtype=np.int32)
        self.goal_landmark = np.zeros((batch_size, self.cfg.num_walkers), dtype=np.int64)
        self.walker_done = np.zeros((batch_size, self.cfg.num_walkers), dtype=bool)
        self.walker_success = np.zeros((batch_size, self.cfg.num_walkers), dtype=bool)
        self.active_messages = np.zeros(
            (batch_size, self.cfg.msg_len),
            dtype=np.int64,
        )
        self.step_count = np.zeros(batch_size, dtype=np.int32)

    @property
    def num_actions(self) -> int:
        return 5

    @property
    def landmark_feature_dim(self) -> int:
        #Per landmark: (norm_r, norm_c) + 4-dim color one-hot + 4-dim shape one-hot = 10; x4 = 40
        return 4 * (2 + 4 + 4)

    @property
    def guide_obs_dim(self) -> int:
        # Landmark descriptions (40) + per-walker (norm_r, norm_c, goal_rel_dr, goal_rel_dc, 4-dim goal one-hot, done = 9)
        return self.landmark_feature_dim + self.cfg.num_walkers * 9

    @property
    def walker_obs_dim(self) -> int:
        # Own (norm_r, norm_c) (2) + 4 wall sensors (4) + ego relative (dr, dc) to 4 visible landmarks (8)
        # + walker_id one-hot (K) + landmarks (40) + step_frac (1) — ZERO goal identity!
        return 2 + 4 + 8 + self.cfg.num_walkers + self.landmark_feature_dim + 1

    @property
    def global_state_dim(self) -> int:
        return self.guide_obs_dim + self.cfg.num_walkers * (2 + 4)

    def reset(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Reset all `batch_size` parallel gridworld episodes deterministically from `rng`."""
        b = self.batch_size
        k = self.cfg.num_walkers

        pad_perms = np.argsort(rng.random((b, 4)), axis=1)
        self.landmark_pos = self.alcove_pads[pad_perms].astype(np.int32)
        spawn_choices = rng.integers(0, len(self.spawn_pads), size=(b, k))
        self.walker_pos = self.spawn_pads[spawn_choices].astype(np.int32)
        # Assign distinct target landmarks across walkers when K > 1 so targeted messages matter!
        self.goal_landmark = np.argsort(rng.random((b, 4)), axis=1)[:, :k].astype(np.int64)

        self.walker_done.fill(False)
        self.walker_success.fill(False)
        self.active_messages.fill(0)
        self.step_count.fill(0)
        return self._build_observations()

    def _encode_landmarks(self) -> np.ndarray:
        """Encode the 4 landmarks (positions + fixed color/shape identity) -> (B, 40) float32."""
        b = self.batch_size
        denom = float(self.cfg.grid_size - 1)
        feats = np.zeros((b, 4, 10), dtype=np.float32)
        feats[:, :, 0:2] = self.landmark_pos.astype(np.float32) / denom
        eye4 = np.eye(4, dtype=np.float32)
        feats[:, :, 2:6] = eye4[None, :, :]  # color identity
        feats[:, :, 6:10] = eye4[None, :, :]  # shape identity
        return feats.reshape(b, 40)

    def _build_observations(self) -> dict[str, np.ndarray]:
        b = self.batch_size
        k = self.cfg.num_walkers
        denom = float(self.cfg.grid_size - 1)
        lm_flat = self._encode_landmarks()  # (B, 40)
        eye4 = np.eye(4, dtype=np.float32)
        eye_k = np.eye(k, dtype=np.float32)

        # Guide observation: landmarks + each walker's position, goal delta, goal one-hot, and done flag
        walker_blocks: list[np.ndarray] = []
        rows_b = np.arange(b)
        for w in range(k):
            w_pos = self.walker_pos[:, w, :].astype(np.float32)
            w_pos_norm = w_pos / denom  # (B, 2)
            g_pos = self.landmark_pos[rows_b, self.goal_landmark[:, w]].astype(np.float32)
            g_rel = (g_pos - w_pos) / denom  # (B, 2) goal direction visible ONLY to Guide
            w_goal_oh = eye4[self.goal_landmark[:, w]]  # (B, 4)
            w_done = self.walker_done[:, w : w + 1].astype(np.float32)  # (B, 1)
            walker_blocks.append(np.concatenate([w_pos_norm, g_rel, w_goal_oh, w_done], axis=1))
        guide_obs = np.concatenate([lm_flat, *walker_blocks], axis=1).astype(np.float32)

        # Walker observations: (B, K, walker_obs_dim) — STRICTLY ZERO goal_landmark info!
        walker_obs = np.zeros((b, k, self.walker_obs_dim), dtype=np.float32)
        step_frac = (self.step_count.astype(np.float32) / float(self.cfg.max_steps))[:, None]
        g = self.cfg.grid_size

        for w in range(k):
            pos = self.walker_pos[:, w, :]  # (B, 2)
            pos_norm = pos.astype(np.float32) / denom
            # Ego-centric vectors to ALL 4 visible landmarks (independent of which one is the goal)
            rel_lms = ((self.landmark_pos.astype(np.float32) - pos[:, None, :].astype(np.float32)) / denom).reshape(b, 8)
            wall_sens = np.zeros((b, 4), dtype=np.float32)
            for d_idx, (dr, dc) in enumerate(ACTION_DELTAS[1:]):
                nr = pos[:, 0] + dr
                nc = pos[:, 1] + dc
                oob = (nr < 0) | (nr >= g) | (nc < 0) | (nc >= g)
                safe_r = np.clip(nr, 0, g - 1)
                safe_c = np.clip(nc, 0, g - 1)
                wall_sens[:, d_idx] = (oob | self.walls[safe_r, safe_c]).astype(np.float32)

            w_id_oh = np.broadcast_to(eye_k[w], (b, k))
            walker_obs[:, w, :] = np.concatenate(
                [pos_norm, wall_sens, rel_lms, w_id_oh, lm_flat, step_frac],
                axis=1,
            )

        # Centralised global state for MAPPO critic
        wall_all = walker_obs[:, :, 0:6].reshape(b, k * 6)
        global_state = np.concatenate([guide_obs, wall_all], axis=1).astype(np.float32)

        return {
            "guide_obs": guide_obs,
            "walker_obs": walker_obs,
            "global_state": global_state,
            "messages": self.active_messages.copy(),
        }

    def commit_messages(self, messages: np.ndarray) -> np.ndarray:
        """Apply guide messages according to `comm_mode` ('continuous' vs 'initial')."""
        if messages.shape != (self.batch_size, self.cfg.msg_len):
            raise ValueError(f"Expected messages shape {(self.batch_size, self.cfg.msg_len)}, got {messages.shape}")
        if self.cfg.comm_mode == "continuous":
            self.active_messages = messages.astype(np.int64).copy()
        else:
            first_step_mask = (self.step_count == 0)[:, None]
            self.active_messages = np.where(first_step_mask, messages.astype(np.int64), self.active_messages)
        return self.active_messages.copy()

    def step(
        self,
        messages: np.ndarray,
        walker_actions: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance all `batch_size` environments by one step.

        Args:
          messages: (B, msg_len) int64 discrete symbols from Guide.
          walker_actions: (B, K) int64 movement actions in [0..4].

        Returns:
          obs_dict, team_rewards (B,), episode_dones (B,), info_dict
        """
        b = self.batch_size
        k = self.cfg.num_walkers
        g = self.cfg.grid_size

        self.commit_messages(messages)
        if walker_actions.shape != (b, k):
            raise ValueError(f"Expected walker_actions shape {(b, k)}, got {walker_actions.shape}")

        rewards = np.zeros(b, dtype=np.float32)
        prev_dists = np.zeros((b, k), dtype=np.float32)
        for w in range(k):
            goal_coords = self.landmark_pos[np.arange(b), self.goal_landmark[:, w]]
            prev_dists[:, w] = np.abs(self.walker_pos[:, w] - goal_coords).sum(axis=1)

        was_ep_running = ~np.all(self.walker_done, axis=1)
        for w in range(k):
            active = ~self.walker_done[:, w]
            if not np.any(active):
                continue

            rewards[active] -= float(self.cfg.step_penalty) / float(k)
            acts = walker_actions[:, w]
            deltas = ACTION_DELTAS[acts]
            cand_pos = self.walker_pos[:, w] + deltas
            in_bounds = (
                (cand_pos[:, 0] >= 0)
                & (cand_pos[:, 0] < g)
                & (cand_pos[:, 1] >= 0)
                & (cand_pos[:, 1] < g)
            )
            safe_r = np.clip(cand_pos[:, 0], 0, g - 1)
            safe_c = np.clip(cand_pos[:, 1], 0, g - 1)
            valid_move = active & in_bounds & (~self.walls[safe_r, safe_c])
            self.walker_pos[valid_move, w] = cand_pos[valid_move]

            if self.cfg.use_distance_shaping:
                goal_coords = self.landmark_pos[np.arange(b), self.goal_landmark[:, w]]
                new_dist = np.abs(self.walker_pos[:, w] - goal_coords).sum(axis=1)
                rewards[active] += 0.03 * (prev_dists[active, w] - new_dist[active]) / float(k)

            # Check if walker stepped onto ANY landmark pad
            for lm_id in range(4):
                on_lm = (
                    active
                    & (self.walker_pos[:, w, 0] == self.landmark_pos[:, lm_id, 0])
                    & (self.walker_pos[:, w, 1] == self.landmark_pos[:, lm_id, 1])
                )
                if not np.any(on_lm):
                    continue
                is_goal = on_lm & (self.goal_landmark[:, w] == lm_id)
                is_wrong = on_lm & (self.goal_landmark[:, w] != lm_id)

                rewards[is_goal] += float(self.cfg.goal_reward) / float(k)
                rewards[is_wrong] -= float(self.cfg.wrong_landmark_penalty) / float(k)
                self.walker_success[is_goal, w] = True
                self.walker_done[on_lm, w] = True

        self.step_count[was_ep_running] += 1
        timed_out = self.step_count >= self.cfg.max_steps
        all_walkers_done = np.all(self.walker_done, axis=1)
        episode_dones = all_walkers_done | timed_out

        obs = self._build_observations()
        info = {
            "walker_success": self.walker_success.copy(),
            "mean_success_rate": float(self.walker_success.mean()),
            "timed_out": timed_out.copy(),
            "step_count": self.step_count.copy(),
        }
        return obs, rewards, episode_dones, info

    def export_episode_snapshot(self, env_idx: int = 0) -> dict[str, Any]:
        """Export single-step serialisable grid snapshot for Game 2 UI replay cards."""
        landmarks = [
            {
                "landmark_id": lm_id,
                "color": LANDMARK_COLORS[lm_id],
                "shape": LANDMARK_SHAPES[lm_id],
                "pos": [int(self.landmark_pos[env_idx, lm_id, 0]), int(self.landmark_pos[env_idx, lm_id, 1])],
            }
            for lm_id in range(4)
        ]
        walkers = [
            {
                "walker_id": w,
                "pos": [int(self.walker_pos[env_idx, w, 0]), int(self.walker_pos[env_idx, w, 1])],
                "goal_landmark_id": int(self.goal_landmark[env_idx, w]),
                "done": bool(self.walker_done[env_idx, w]),
                "success": bool(self.walker_success[env_idx, w]),
            }
            for w in range(self.cfg.num_walkers)
        ]
        wall_coords = [
            [int(r), int(c)]
            for r in range(self.cfg.grid_size)
            for c in range(self.cfg.grid_size)
            if self.walls[r, c]
        ]
        return {
            "grid_size": self.cfg.grid_size,
            "step": int(self.step_count[env_idx]),
            "walls": wall_coords,
            "landmarks": landmarks,
            "walkers": walkers,
            "message": [int(s) for s in self.active_messages[env_idx]],
        }
