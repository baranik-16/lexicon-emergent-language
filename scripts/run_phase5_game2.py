"""Phase 5 CLI: 5-seed Game 2 (Guide-and-Navigate) study for MAPPO, IPPO, and TarMAC Attention Comms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lexicon.algos import Game2TrainConfig, train_game2_marl
from lexicon.utils import CONFIGS_DIR, RESULTS_DIR, get_device, get_logger, load_config


def _plot_game2_results(df: pd.DataFrame, histories: dict[str, list[list[dict]]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Channel Ablation Figure (Normal vs Zeroed vs Shuffled across conditions)
    conditions = list(dict.fromkeys(df["condition"].tolist()))
    x = np.arange(len(conditions))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12.2, 4.6), dpi=160)
    bar_specs = [
        ("normal_success_rate", "Normal Channel", "#2563eb", -width),
        ("zeroed_success_rate", "Zeroed Channel (Silenced)", "#94a3b8", 0.0),
        ("shuffled_success_rate", "Shuffled Messages (Mismatched)", "#e11d48", width),
    ]
    for col, label, color, offset in bar_specs:
        means, errs = [], []
        for cond in conditions:
            sub = df[df["condition"] == cond][col]
            means.append(float(sub.mean()))
            errs.append(1.96 * float(sub.std(ddof=0)) / max(np.sqrt(len(sub)), 1.0))
        ax.bar(x + offset, means, width=width, yerr=errs, capsize=3, color=color, alpha=0.9, label=label)

    ax.axhline(0.25, color="#475569", ls="--", lw=1.2, label="Blind Ceiling (1/4 = 0.25)")
    ax.set_xticks(x, labels=conditions, rotation=16, ha="right")
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Goal Landmark Success Rate")
    ax.set_title("Game 2 Communication Ablation (5 Seeds, Mean ± 95% CI): Causal Reliance on Guide Messages")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "game2_channel_ablation.png")
    plt.close(fig)

    # 2. Learning Curves: 1-Walker (MAPPO vs IPPO vs Initial-Comm) & Multi-Walker (TarMAC vs Untargeted)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=160)
    palette = {
        "M3_IPPO_1W": "#d97706",
        "M3_MAPPO_1W": "#2563eb",
        "M3_MAPPO_1W_InitialComm": "#7c3aed",
        "M3_MAPPO_1W_ShapedAblation": "#059669",
        "MAPPO_2W_Untargeted": "#64748b",
        "M4_TarMAC_2W": "#059669",
        "M4_TarMAC_3W": "#2563eb",
    }
    for cond, seed_hists in histories.items():
        ax = axes[0] if "1W" in cond else axes[1]
        upd_grid = [row["update"] for row in seed_hists[0]]
        mat = np.array([[row["eval_normal_success"] for row in h] for h in seed_hists])
        mean = mat.mean(axis=0)
        sem = mat.std(axis=0) / max(np.sqrt(mat.shape[0]), 1.0)
        c = palette.get(cond, "#334155")
        ax.plot(upd_grid, mean, lw=2.0, color=c, label=cond)
        ax.fill_between(upd_grid, mean - 1.96 * sem, mean + 1.96 * sem, color=c, alpha=0.16)

    for idx, title in enumerate(
        [
            "Game 2 (1 Guide + 1 Walker): MAPPO vs IPPO",
            "Game 2 Multi-Walker: TarMAC Attention vs Untargeted",
        ]
    ):
        axes[idx].axhline(0.25, color="#475569", ls="--", lw=1.0, label="Blind Ceiling (0.25)")
        axes[idx].set_ylim(0.0, 1.05)
        axes[idx].set_xlabel("PPO Update")
        axes[idx].set_ylabel("Eval Success Rate")
        axes[idx].set_title(title)
        axes[idx].grid(alpha=0.25)
        axes[idx].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "game2_learning_curves.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 5-seed Game 2 MARL experiments.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--updates-1w", type=int, default=110)
    parser.add_argument("--updates-mw", type=int, default=140)
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="CPU avoids per-timestep NumPy<->CUDA PCIe sync overhead on small 7x7 gridworld MLPs.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device)
    logger = get_logger("lexicon.phase5")

    specs: list[tuple[str, dict[str, Any]]] = [
        (
            "M3_IPPO_1W",
            {"method": "ippo", "num_walkers": 1, "msg_len": 2, "comm_mode": "continuous", "num_updates": args.updates_1w},
        ),
        (
            "M3_MAPPO_1W",
            {"method": "mappo", "num_walkers": 1, "msg_len": 2, "comm_mode": "continuous", "num_updates": args.updates_1w},
        ),
        (
            "M3_MAPPO_1W_InitialComm",
            {"method": "mappo", "num_walkers": 1, "msg_len": 2, "comm_mode": "initial", "num_updates": args.updates_1w},
        ),
        (
            "M3_MAPPO_1W_ShapedAblation",
            {
                "method": "mappo",
                "num_walkers": 1,
                "msg_len": 2,
                "comm_mode": "continuous",
                "use_distance_shaping": True,
                "num_updates": args.updates_1w,
            },
        ),
        (
            "MAPPO_2W_Untargeted",
            {"method": "mappo_untargeted", "num_walkers": 2, "msg_len": 4, "comm_mode": "continuous", "num_updates": args.updates_mw},
        ),
        (
            "M4_TarMAC_2W",
            {"method": "tarmac_mappo", "num_walkers": 2, "msg_len": 4, "comm_mode": "continuous", "num_updates": args.updates_mw},
        ),
        (
            "M4_TarMAC_3W",
            {"method": "tarmac_mappo", "num_walkers": 3, "msg_len": 6, "comm_mode": "continuous", "num_updates": args.updates_mw},
        ),
    ]

    rows: list[dict[str, Any]] = []
    histories: dict[str, list[list[dict]]] = {name: [] for name, _ in specs}
    saved_replays: dict[str, list[dict[str, Any]]] = {}
    agg_summary: dict[str, Any] = {}

    for cond_name, overrides in specs:
        cond_rows: list[dict[str, Any]] = []
        for s in range(args.num_seeds):
            seed = 200 + s
            logger.info("Training Game 2 %s (seed %d/%d) on %s ...", cond_name, s + 1, args.num_seeds, device)
            t_cfg = Game2TrainConfig(
                grid_size=int(cfg["navigation_game"]["grid_size"]),
                max_steps=18,
                step_penalty=float(cfg["navigation_game"]["step_penalty"]),
                goal_reward=float(cfg["navigation_game"]["goal_reward"]),
                vocab_size=int(cfg["navigation_game"]["vocab_size"]),
                seed=seed,
                **overrides,
            )
            out = train_game2_marl(t_cfg, device=device)
            row = {"condition": cond_name, **out["summary"]}
            rows.append(row)
            cond_rows.append(row)
            histories[cond_name].append(out["history"])
            if s == 0:
                saved_replays[cond_name] = out["replays"]

        agg_summary[cond_name] = {
            "num_seeds": args.num_seeds,
            "normal_success_mean": round(float(np.mean([r["normal_success_rate"] for r in cond_rows])), 4),
            "zeroed_success_mean": round(float(np.mean([r["zeroed_success_rate"] for r in cond_rows])), 4),
            "shuffled_success_mean": round(float(np.mean([r["shuffled_success_rate"] for r in cond_rows])), 4),
            "comm_gain_vs_shuffled_mean": round(float(np.mean([r["comm_gain_vs_shuffled"] for r in cond_rows])), 4),
            "normal_return_mean": round(float(np.mean([r["normal_return"] for r in cond_rows])), 4),
            "topsim_mean": round(float(np.mean([r["topsim"] for r in cond_rows])), 4),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "game2.csv", index=False)
    (RESULTS_DIR / "game2_summary.json").write_text(json.dumps(agg_summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "game2_replays.json").write_text(json.dumps(saved_replays, indent=2), encoding="utf-8")
    _plot_game2_results(df, histories, RESULTS_DIR)

    print("\n=== PHASE 5 GAME 2 SUMMARY (5 SEEDS PER CONDITION) ===")
    print(json.dumps(agg_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
