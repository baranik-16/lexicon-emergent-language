"""Phase 7 CLI: 5-seed CUB-200-2011 (Tier B) real-image emergent communication study across M1, M2, M5, M6."""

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

from lexicon.algos import (
    ReferentialTrainConfig,
    evaluate_referential_pair,
    extract_language_table,
    train_referential_pair,
)
from lexicon.data import load_tier_b_splits
from lexicon.envs import TierBReferentialEnv
from lexicon.metrics import analyze_language, evaluate_crossplay_pairs
from lexicon.populations import (
    IteratedLearningConfig,
    PopulationTrainConfig,
    train_iterated_learning,
    train_population,
)
from lexicon.utils import (
    CONFIGS_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    get_device,
    get_logger,
    load_config,
)


def _bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    if len(values) <= 1:
        v = float(values[0]) if len(values) == 1 else 0.0
        return [round(v, 4), round(v, 4)]
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _plot_tier_b_results(
    df: pd.DataFrame,
    mean_nmi_by_method: dict[str, np.ndarray],
    group_names: list[str],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = ["M1_REINFORCE", "M2_Gumbel", "M5_Pop_N4_Reset", "M6_Iterated_B280"]
    short_labels = ["M1: REINFORCE", "M2: Gumbel-ST", "M5: Pop N=4+Reset", "M6: Iterated IL"]
    colors = ["#2563eb", "#059669", "#7c3aed", "#d97706"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), dpi=160)

    # Panel 1: Unseen Bird Species Accuracy & Interoperability vs Baselines
    x = np.arange(len(methods))
    width = 0.34
    test_means = [float(df[df["method_label"] == m]["test_acc"].mean()) for m in methods]
    test_errs = [
        1.96 * float(df[df["method_label"] == m]["test_acc"].std(ddof=0)) / max(np.sqrt(5), 1.0)
        for m in methods
    ]
    cp_means = [float(df[df["method_label"] == m]["cross_play_acc"].mean()) for m in methods]

    axes[0].bar(x - width / 2, test_means, width=width, yerr=test_errs, capsize=3, color=colors, alpha=0.92, label="Unseen Species Acc")
    axes[0].bar(x + width / 2, cp_means, width=width, color="#94a3b8", alpha=0.85, label="Stranger Cross-Play Acc")
    axes[0].axhline(0.7544, color="#0f766e", ls="--", lw=1.3, label="Continuous ResNet-50 Bound (0.754)")
    axes[0].axhline(0.4806, color="#b45309", ls=":", lw=1.3, label="7-Factor Discrete Oracle (0.481)")
    axes[0].axhline(0.125, color="#64748b", ls="-.", lw=1.0, label="Chance (0.125)")
    axes[0].set_xticks(x, labels=short_labels, rotation=14, ha="right")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Accuracy (30 Unseen Bird Species)")
    axes[0].set_title("Tier B (CUB-200-2011): Zero-Shot Unseen Species Generalisation")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.8, loc="upper right")

    # Panel 2: Derived-Factor TopSim vs Continuous Visual Embedding TopSim
    f_top = [float(df[df["method_label"] == m]["topsim"].mean()) for m in methods]
    e_top = [float(df[df["method_label"] == m]["embedding_topsim"].mean()) for m in methods]
    axes[1].bar(x - width / 2, e_top, width=width, color="#2563eb", alpha=0.9, label="Visual Embedding TopSim (ResNet Cosine)")
    axes[1].bar(x + width / 2, f_top, width=width, color="#d97706", alpha=0.9, label="Approximate 7-Factor TopSim (Hamming)")
    axes[1].set_xticks(x, labels=short_labels, rotation=14, ha="right")
    axes[1].set_ylabel("Topographic Similarity (Spearman)")
    axes[1].set_title("Tier B Structure: Continuous Visual Geometry vs Approximate Factors")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "tierB_comparison.png")
    plt.close(fig)

    # Figure 2: Which biological bird traits do symbol positions encode? (NMI heatmap)
    clean_groups = [g.replace("has_", "") for g in group_names]
    fig, axes2 = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=160)
    for ax, m_key, title in [
        (axes2[0], "M2_Gumbel", "M2 Gumbel-ST: Position × Bird Trait NMI"),
        (axes2[1], "M6_Iterated_B280", "M6 Iterated Learning: Position × Bird Trait NMI"),
    ]:
        mat = mean_nmi_by_method[m_key]  # (L, 7)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(0.25, float(mat.max())))
        ax.set_yticks(range(mat.shape[0]), labels=[f"Pos {j}" for j in range(mat.shape[0])])
        ax.set_xticks(range(len(clean_groups)), labels=clean_groups, rotation=24, ha="right")
        ax.set_title(title)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=8, color="#0f172a")
        plt.colorbar(im, ax=ax, shrink=0.84, label="Normalized MI")

    fig.tight_layout()
    fig.savefig(out_dir / "tierB_trait_mi_heatmap.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 5-seed Tier B (CUB-200-2011) experiments.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    parser.add_argument("--num-seeds", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(str(cfg["project"]["device"]))
    logger = get_logger("lexicon.phase7")

    splits_b = load_tier_b_splits(PROCESSED_DATA_DIR)
    env_b = TierBReferentialEnv(
        splits_b,
        num_candidates=int(cfg["referential_game"]["num_candidates"]),
        same_image_target=False,
    )

    run_cache_dir = RESULTS_DIR / "phase7_runs"
    run_cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    summary_by_method: dict[str, Any] = {}
    mean_nmi_by_method: dict[str, np.ndarray] = {}

    # Vocabulary V=20, L=4 gives ample capacity for 200 natural visual bird categories
    vocab_b = 20
    len_b = 4
    hidden_b = 192

    method_runners = ["M1_REINFORCE", "M2_Gumbel", "M5_Pop_N4_Reset", "M6_Iterated_B280"]

    for m_label in method_runners:
        speakers = []
        listeners = []
        m_rows: list[dict[str, Any]] = []
        nmi_accum: list[np.ndarray] = []

        for s in range(args.num_seeds):
            seed = 500 + s
            logger.info("Training Tier B CUB %s (seed %d/%d) on %s ...", m_label, s + 1, args.num_seeds, device)

            if m_label in {"M1_REINFORCE", "M2_Gumbel"}:
                base_m = "reinforce" if m_label == "M1_REINFORCE" else "gumbel"
                t_cfg = ReferentialTrainConfig(
                    method=base_m,
                    vocab_size=vocab_b,
                    max_len=len_b,
                    num_candidates=8,
                    use_eos=True,
                    hidden_dim=hidden_b,
                    embed_dim=64,
                    lr=1.2e-3,
                    batch_size=256,
                    epochs=95,
                    batches_per_epoch=25,
                    eval_batches=20,
                    eval_every=5,
                    patience=35,
                    speaker_entropy_coef=0.035 if base_m == "reinforce" else 0.015,
                    listener_entropy_coef=0.008 if base_m == "reinforce" else 0.003,
                    length_penalty=0.003,
                    seed=seed,
                )
                out = train_referential_pair(
                    env_b,
                    t_cfg,
                    device=device,
                    snapshot_epochs=(0, 10, 25, 50, 75, 95),
                    track_val_structure=(s == 0),
                )
                spk, lst = out["speaker"], out["listener"]
                row = {"method_label": m_label, **out["summary"]}
                nmi_accum.append(out["language_report"]["nmi_matrix"])

                if s == 0:
                    feat_dump = {
                        "run_id": f"tierB_{base_m}_s{seed}",
                        "config": out["config"],
                        "summary": row,
                        "history": out["history"],
                        "snapshots": out["snapshots"],
                    }
                    (run_cache_dir / f"featured_tierB_{base_m}.json").write_text(
                        json.dumps(feat_dump, indent=2), encoding="utf-8"
                    )

            elif m_label == "M5_Pop_N4_Reset":
                p_cfg = PopulationTrainConfig(
                    pop_size=4,
                    base_method="gumbel",
                    vocab_size=vocab_b,
                    max_len=len_b,
                    num_candidates=8,
                    use_eos=True,
                    hidden_dim=hidden_b,
                    embed_dim=64,
                    lr=1.3e-3,
                    batch_size=256,
                    epochs=75,
                    batches_per_agent_per_epoch=12,
                    eval_batches=15,
                    partner_reset=True,
                    reset_mode="listener",
                    reset_interval_epochs=15,
                    seed=seed,
                )
                out = train_population(env_b, p_cfg, device=device)
                spk, lst = out["speakers"][0], out["listeners"][0]
                tbl = extract_language_table(env_b, spk, split=None, device=device)
                ana = analyze_language(
                    factors=tbl["factors"],
                    messages=tbl["messages"],
                    vocab_size=vocab_b,
                    continuous_embeddings=tbl["continuous_embeddings"],
                    use_eos=True,
                    seed=seed,
                )
                nmi_accum.append(ana["nmi_matrix"])
                row = {
                    "method_label": m_label,
                    "method": "population_gumbel_reset",
                    "seed": seed,
                    "train_acc": round(
                        evaluate_referential_pair(env_b, spk, lst, "train", 15, 256, seed + 1, device=device)["accuracy"],
                        4,
                    ),
                    "val_acc": out["summary"]["val_acc"],
                    "test_acc": out["summary"]["test_acc"],
                    "topsim": out["summary"]["topsim"],
                    "embedding_topsim": out["summary"]["embedding_topsim"],
                    "posdis": out["summary"]["posdis"],
                    "bosdis": out["summary"]["bosdis"],
                    "composite_structure": out["summary"]["composite_structure"],
                    "vocab_usage": out["summary"]["vocab_usage"],
                    "distinct_messages": out["summary"]["distinct_messages"],
                    "homonymy": out["summary"]["homonymy"],
                    "intra_pop_cross_play": out["summary"]["test_intra_pop_cross_play_acc"],
                }

            else:
                il_cfg = IteratedLearningConfig(
                    num_generations=6,
                    bottleneck_size=280,  # ~2 photographs per train species across 140 species
                    base_method="gumbel",
                    vocab_size=vocab_b,
                    max_len=len_b,
                    num_candidates=8,
                    use_eos=True,
                    hidden_dim=hidden_b,
                    embed_dim=64,
                    imitation_steps=160,
                    interaction_epochs=28,
                    batches_per_epoch=20,
                    batch_size=256,
                    speaker_interaction_lr=7e-4,
                    listener_interaction_lr=1.5e-3,
                    seed=seed,
                )
                out = train_iterated_learning(env_b, il_cfg, device=device)
                spk, lst = out["speaker"], out["listener"]
                tbl = extract_language_table(env_b, spk, split=None, device=device)
                ana = analyze_language(
                    factors=tbl["factors"],
                    messages=tbl["messages"],
                    vocab_size=vocab_b,
                    continuous_embeddings=tbl["continuous_embeddings"],
                    use_eos=True,
                    seed=seed,
                )
                nmi_accum.append(ana["nmi_matrix"])
                row = {
                    "method_label": m_label,
                    "method": "iterated_gumbel",
                    "seed": seed,
                    "train_acc": round(
                        evaluate_referential_pair(env_b, spk, lst, "train", 15, 256, seed + 2, device=device)["accuracy"],
                        4,
                    ),
                    "val_acc": out["summary"]["val_acc"],
                    "test_acc": out["summary"]["test_acc"],
                    "topsim": out["summary"]["topsim"],
                    "embedding_topsim": out["summary"]["embedding_topsim"],
                    "posdis": out["summary"]["posdis"],
                    "bosdis": out["summary"]["bosdis"],
                    "composite_structure": out["summary"]["composite_structure"],
                    "vocab_usage": out["summary"]["vocab_usage"],
                    "distinct_messages": out["summary"]["distinct_messages"],
                    "homonymy": out["summary"]["homonymy"],
                    "intra_pop_cross_play": None,
                }

            speakers.append(spk)
            listeners.append(lst)
            m_rows.append(row)

        cp = evaluate_crossplay_pairs(
            speakers,
            listeners,
            lambda s_ag, l_ag: evaluate_referential_pair(
                env_b, s_ag, l_ag, split="test", num_batches=12, batch_size=256, seed=77_777, device=device
            )["accuracy"],
        )
        for idx, r in enumerate(m_rows):
            # For M5 Population, social interoperability is measured within the community; also save inter-seed play
            r["inter_seed_cross_play"] = round(cp["speaker_clarity"][idx], 4)
            r["cross_play_acc"] = (
                r["intra_pop_cross_play"]
                if r.get("intra_pop_cross_play") is not None
                else r["inter_seed_cross_play"]
            )
            rows.append(r)

        mean_nmi = np.mean(np.stack(nmi_accum, axis=0), axis=0)
        mean_nmi_by_method[m_label] = mean_nmi

        test_arr = np.array([r["test_acc"] for r in m_rows])
        ft_arr = np.array([r["topsim"] for r in m_rows])
        et_arr = np.array([r["embedding_topsim"] for r in m_rows])

        top_traits_per_pos = [
            {
                "position": int(pos),
                "top_group": splits_b.selected_groups[int(np.argmax(mean_nmi[pos]))],
                "nmi": round(float(np.max(mean_nmi[pos])), 4),
            }
            for pos in range(mean_nmi.shape[0])
        ]

        summary_by_method[m_label] = {
            "num_seeds": args.num_seeds,
            "train_acc_mean": round(float(np.mean([r["train_acc"] for r in m_rows])), 4),
            "val_acc_mean": round(float(np.mean([r["val_acc"] for r in m_rows])), 4),
            "unseen_species_test_acc_mean": round(float(test_arr.mean()), 4),
            "unseen_species_test_acc_ci95": _bootstrap_ci(test_arr),
            "factor_topsim_mean": round(float(ft_arr.mean()), 4),
            "embedding_topsim_mean": round(float(et_arr.mean()), 4),
            "posdis_mean": round(float(np.mean([r["posdis"] for r in m_rows])), 4),
            "bosdis_mean": round(float(np.mean([r["bosdis"] for r in m_rows])), 4),
            "cross_play_mean": round(float(np.mean([r["cross_play_acc"] for r in m_rows])), 4),
            "inter_seed_cross_play_mean": round(cp["cross_play_mean"], 4),
            "top_biological_trait_per_position": top_traits_per_pos,
        }

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "tierB.csv", index=False)
    (RESULTS_DIR / "tierB_summary.json").write_text(json.dumps(summary_by_method, indent=2), encoding="utf-8")
    _plot_tier_b_results(df, mean_nmi_by_method, splits_b.selected_groups, RESULTS_DIR)

    print("\n=== PHASE 7 TIER B (CUB-200-2011) SUMMARY (5 SEEDS) ===")
    print(json.dumps(summary_by_method, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
