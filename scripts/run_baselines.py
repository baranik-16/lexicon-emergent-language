"""Phase 2 CLI: run sanity baselines across Tier A, Tier B (CUB-200-2011), and Game 2 Gridworld."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from lexicon.algos.baselines import evaluate_gridworld_baselines, evaluate_referential_baselines
from lexicon.data import build_tier_a_splits, generate_tier_a, load_tier_b_splits
from lexicon.envs import GridworldConfig, TierAReferentialEnv, TierBReferentialEnv
from lexicon.utils import (
    CONFIGS_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    get_device,
    get_logger,
    load_config,
    seed_everything,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 sanity baselines.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    device = get_device(str(cfg["project"]["device"]))
    logger = get_logger("lexicon.phase2")

    rows: list[dict] = []

    # 1. Tier A (Standard Compositional Split + Harder Pair-Holdout Split)
    tier_a_ds = generate_tier_a(
        num_attributes=int(cfg["tier_a"]["num_attributes"]),
        num_values=int(cfg["tier_a"]["num_values"]),
        seed=seed,
    )
    tier_a_cards = [tier_a_ds.num_values] * tier_a_ds.num_attributes

    for split_mode in ("compositional", "hard_pairs"):
        logger.info("Running Referential sanity baselines on Tier A (%s) ...", split_mode)
        splits_a = build_tier_a_splits(
            tier_a_ds,
            train_ratio=float(cfg["tier_a"]["train_ratio"]),
            val_ratio=float(cfg["tier_a"]["val_ratio"]),
            seed=int(cfg["tier_a"]["split_seed"]),
            mode=split_mode,
        )
        env_a = TierAReferentialEnv(splits_a, num_candidates=int(cfg["referential_game"]["num_candidates"]))
        res_a = evaluate_referential_baselines(
            env=env_a,
            factor_cardinalities=tier_a_cards,
            vocab_size=int(cfg["referential_game"]["vocab_size"]),
            max_len=int(cfg["referential_game"]["max_len"]),
            train_steps=400,
            eval_batches=25,
            batch_size=256,
            seed=seed,
            device=device,
        )
        for item in res_a:
            rows.append({"setting": f"tier_a_{split_mode}", **item})

    # 2. Tier B (CUB-200-2011 Disjoint Species Split)
    if (PROCESSED_DATA_DIR / "cub_resnet50_fp16.npz").exists():
        logger.info("Running Referential sanity baselines on Tier B (CUB-200-2011) ...")
        splits_b = load_tier_b_splits(PROCESSED_DATA_DIR)
        tier_b_cards = [len(vals) for vals in splits_b.group_value_names]
        env_b = TierBReferentialEnv(
            splits_b,
            num_candidates=int(cfg["referential_game"]["num_candidates"]),
            same_image_target=False,
        )
        res_b = evaluate_referential_baselines(
            env=env_b,
            factor_cardinalities=tier_b_cards,
            vocab_size=int(cfg["referential_game"]["vocab_size"]),
            max_len=int(cfg["referential_game"]["max_len"]),
            train_steps=500,
            eval_batches=25,
            batch_size=128,
            seed=seed,
            device=device,
        )
        for item in res_b:
            rows.append({"setting": "tier_b_cub_unseen_species", **item})

    # 3. Game 2 (Guide-and-Navigate Gridworld)
    logger.info("Running Game 2 (Guide-and-Navigate) sanity baselines ...")
    grid_cfg = GridworldConfig(
        grid_size=int(cfg["navigation_game"]["grid_size"]),
        num_landmarks=int(cfg["navigation_game"]["num_landmarks"]),
        num_walkers=1,
        max_steps=int(cfg["navigation_game"]["max_steps"]),
        step_penalty=float(cfg["navigation_game"]["step_penalty"]),
        goal_reward=float(cfg["navigation_game"]["goal_reward"]),
    )
    res_g2 = evaluate_gridworld_baselines(cfg=grid_cfg, num_episodes=1024, seed=seed)
    for item in res_g2:
        rows.append(
            {
                "setting": "game2_gridworld_1walker",
                "baseline": item["baseline"],
                "train_acc": item["success_rate"],
                "val_acc": item["success_rate"],
                "test_acc": item["success_rate"],
                "mean_return": item["mean_return"],
                "mean_steps": item["mean_steps"],
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "baselines.csv"
    json_path = RESULTS_DIR / "baselines.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== PHASE 2 SANITY BASELINES ===")
    print(df.to_string(index=False))
    print(f"\nSaved baseline table to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
