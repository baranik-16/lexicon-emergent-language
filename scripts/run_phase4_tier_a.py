"""Phase 4 CLI: 10-seed Tier A Referential Game study comparing M1 (REINFORCE) and M2 (Gumbel-Softmax)."""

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

from lexicon.algos import ReferentialTrainConfig, evaluate_referential_pair, train_referential_pair
from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.envs import TierAReferentialEnv
from lexicon.metrics import evaluate_crossplay_pairs
from lexicon.utils import CONFIGS_DIR, RESULTS_DIR, get_device, get_logger, load_config


def _bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(values) <= 1:
        val = float(values[0]) if len(values) == 1 else 0.0
        return val, val
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def _plot_phase4_dynamics(
    histories_by_method: dict[str, list[list[dict]]],
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"reinforce": "#2563eb", "gumbel": "#059669"}
    labels = {"reinforce": "M1: REINFORCE + Baseline", "gumbel": "M2: Gumbel-Softmax ST"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=160)
    for method, seed_hists in histories_by_method.items():
        # Collect validation checkpoints across seeds
        epoch_grid = sorted(
            {
                row["epoch"]
                for hist in seed_hists
                for row in hist
                if "val_acc" in row
            }
        )
        acc_mat = []
        topsim_mat = []
        posdis_mat = []
        for hist in seed_hists:
            by_ep = {row["epoch"]: row for row in hist if "val_acc" in row}
            last_row = next(iter(by_ep.values()))
            accs, tops, posd = [], [], []
            for ep in epoch_grid:
                if ep in by_ep:
                    last_row = by_ep[ep]
                accs.append(last_row["val_acc"])
                tops.append(last_row["val_topsim"])
                posd.append(last_row["val_posdis"])
            acc_mat.append(accs)
            topsim_mat.append(tops)
            posdis_mat.append(posd)

        for ax, mat, title, ylabel in [
            (axes[0], np.array(acc_mat), "Validation Accuracy Over Training", "Accuracy"),
            (axes[1], np.array(topsim_mat), "Topographic Similarity Over Training", "TopSim (Spearman)"),
            (axes[2], np.array(posdis_mat), "Positional Disentanglement Over Training", "PosDis"),
        ]:
            mean = mat.mean(axis=0)
            sem = mat.std(axis=0) / max(np.sqrt(mat.shape[0]), 1.0)
            ax.plot(epoch_grid, mean, color=colors[method], lw=2.1, label=labels[method])
            ax.fill_between(epoch_grid, mean - 1.96 * sem, mean + 1.96 * sem, color=colors[method], alpha=0.18)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

    axes[0].axhline(0.125, color="#64748b", ls="--", lw=1.1, label="Chance (1/8)")
    axes[0].set_ylim(0.0, 1.03)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "tierA_training_dynamics.png")
    plt.close(fig)

    # Bar summary of final held-out accuracy & structure metrics
    metrics_to_plot = ["test_acc", "hard_pairs_test_acc", "topsim", "posdis", "bosdis", "cross_play_acc"]
    metric_titles = ["Held-Out Test Acc", "Hard-Pairs Acc", "TopSim", "PosDis", "BosDis", "Cross-Play Acc"]
    x = np.arange(len(metrics_to_plot))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11.0, 4.3), dpi=160)
    for idx, method in enumerate(["reinforce", "gumbel"]):
        sub = df[df["method"] == method]
        means = [float(sub[m].mean()) for m in metrics_to_plot]
        errs = [1.96 * float(sub[m].std(ddof=0)) / max(np.sqrt(len(sub)), 1.0) for m in metrics_to_plot]
        offset = -width / 2 if idx == 0 else width / 2
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=errs,
            capsize=3,
            color=colors[method],
            alpha=0.9,
            label=labels[method],
        )
    ax.set_xticks(x, labels=metric_titles)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Tier A Core Comparison (10 Seeds, Mean ± 95% CI): REINFORCE vs Gumbel-Softmax")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "tierA_m1_vs_m2_comparison.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 10-seed Tier A Referential Game study.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(str(cfg["project"]["device"]))
    logger = get_logger("lexicon.phase4")

    ds = generate_tier_a(
        num_attributes=int(cfg["tier_a"]["num_attributes"]),
        num_values=int(cfg["tier_a"]["num_values"]),
        seed=int(cfg["project"]["seed"]),
    )
    splits_comp = build_tier_a_splits(
        ds,
        train_ratio=float(cfg["tier_a"]["train_ratio"]),
        val_ratio=float(cfg["tier_a"]["val_ratio"]),
        seed=int(cfg["tier_a"]["split_seed"]),
        mode="compositional",
    )
    splits_pairs = build_tier_a_splits(
        ds,
        train_ratio=float(cfg["tier_a"]["train_ratio"]),
        val_ratio=float(cfg["tier_a"]["val_ratio"]),
        seed=int(cfg["tier_a"]["split_seed"]),
        mode="hard_pairs",
    )
    env_comp = TierAReferentialEnv(splits_comp, num_candidates=int(cfg["referential_game"]["num_candidates"]))
    env_pairs = TierAReferentialEnv(splits_pairs, num_candidates=int(cfg["referential_game"]["num_candidates"]))

    cache_dir = RESULTS_DIR / "phase4_runs"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    histories_by_method: dict[str, list[list[dict]]] = {"reinforce": [], "gumbel": []}
    aggregate_summary: dict[str, Any] = {}

    for method in ("reinforce", "gumbel"):
        speakers = []
        listeners = []
        method_rows: list[dict] = []

        for s in range(args.num_seeds):
            seed = 100 + s
            logger.info("Training Tier A %s (seed %d/%d) on %s ...", method, s + 1, args.num_seeds, device)
            train_cfg = ReferentialTrainConfig(
                method=method,
                vocab_size=int(cfg["referential_game"]["vocab_size"]),
                max_len=int(cfg["referential_game"]["max_len"]),
                num_candidates=int(cfg["referential_game"]["num_candidates"]),
                use_eos=bool(cfg["referential_game"]["use_eos"]),
                hidden_dim=int(cfg["referential_game"]["hidden_dim"]),
                embed_dim=int(cfg["referential_game"]["embed_dim"]),
                lr=1.8e-3 if method == "reinforce" else 1.5e-3,
                batch_size=int(cfg["referential_game"]["batch_size"]),
                epochs=args.epochs,
                batches_per_epoch=25,
                eval_batches=20,
                eval_every=5,
                patience=45,
                speaker_entropy_coef=0.035 if method == "reinforce" else 0.015,
                listener_entropy_coef=0.008 if method == "reinforce" else 0.002,
                length_penalty=0.004,
                gumbel_tau_start=float(cfg["referential_game"]["gumbel_tau_start"]),
                gumbel_tau_end=float(cfg["referential_game"]["gumbel_tau_end"]),
                seed=seed,
            )
            out = train_referential_pair(env_comp, train_cfg, device=device)
            speakers.append(out["speaker"])
            listeners.append(out["listener"])
            histories_by_method[method].append(out["history"])

            # Also evaluate zero-shot transfer on the hard_pairs held-out test set!
            hard_eval = evaluate_referential_pair(
                env_pairs,
                out["speaker"],
                out["listener"],
                split="test",
                num_batches=20,
                batch_size=256,
                seed=seed + 55_000,
                device=device,
            )

            row = {
                **out["summary"],
                "hard_pairs_test_acc": round(hard_eval["accuracy"], 4),
            }
            method_rows.append(row)

            # Persist featured seed 0 trajectory & checkpoints for UI export in Phase 10
            if s == 0:
                run_dump = {
                    "run_id": f"tierA_{method}_s{seed}",
                    "config": out["config"],
                    "summary": row,
                    "history": out["history"],
                    "snapshots": out["snapshots"],
                }
                (cache_dir / f"featured_tierA_{method}.json").write_text(
                    json.dumps(run_dump, indent=2), encoding="utf-8"
                )

        # Cross-play across all 10 independently trained seeds!
        cp = evaluate_crossplay_pairs(
            speakers,
            listeners,
            lambda spk, lst: evaluate_referential_pair(
                env_comp,
                spk,
                lst,
                split="test",
                num_batches=10,
                batch_size=256,
                seed=90_000,
                device=device,
            )["accuracy"],
        )
        for idx, row in enumerate(method_rows):
            row["cross_play_acc"] = round(cp["speaker_clarity"][idx], 4)
            rows.append(row)

        arr_test = np.array([r["test_acc"] for r in method_rows])
        arr_topsim = np.array([r["topsim"] for r in method_rows])
        arr_posdis = np.array([r["posdis"] for r in method_rows])
        arr_bosdis = np.array([r["bosdis"] for r in method_rows])
        ci_test = _bootstrap_ci(arr_test)
        ci_topsim = _bootstrap_ci(arr_topsim)

        aggregate_summary[method] = {
            "num_seeds": args.num_seeds,
            "test_acc_mean": round(float(arr_test.mean()), 4),
            "test_acc_ci95": [round(ci_test[0], 4), round(ci_test[1], 4)],
            "hard_pairs_acc_mean": round(float(np.mean([r["hard_pairs_test_acc"] for r in method_rows])), 4),
            "topsim_mean": round(float(arr_topsim.mean()), 4),
            "topsim_ci95": [round(ci_topsim[0], 4), round(ci_topsim[1], 4)],
            "posdis_mean": round(float(arr_posdis.mean()), 4),
            "bosdis_mean": round(float(arr_bosdis.mean()), 4),
            "self_play_mean": round(cp["self_play_mean"], 4),
            "cross_play_mean": round(cp["cross_play_mean"], 4),
            "crossplay_matrix": cp["matrix"],
        }

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "tierA_core.csv"
    summary_path = RESULTS_DIR / "tierA_core_summary.json"
    df.to_csv(csv_path, index=False)
    summary_path.write_text(json.dumps(aggregate_summary, indent=2), encoding="utf-8")
    _plot_phase4_dynamics(histories_by_method, df, RESULTS_DIR)

    print("\n=== PHASE 4 TIER A CORE SUMMARY (10 SEEDS) ===")
    print(json.dumps({k: {m: v for m, v in d.items() if m != "crossplay_matrix"} for k, d in aggregate_summary.items()}, indent=2))
    print(f"\nSaved per-seed results to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
