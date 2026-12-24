"""Phase 6 CLI: Population Training (M5) & Neural Iterated Learning (M6) sweeps and dialect analysis."""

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
from sklearn.decomposition import PCA

from lexicon.algos.referential_trainers import evaluate_referential_pair
from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.envs import TierAReferentialEnv
from lexicon.metrics import evaluate_crossplay_pairs
from lexicon.populations import (
    IteratedLearningConfig,
    PopulationTrainConfig,
    train_iterated_learning,
    train_population,
)
from lexicon.utils import CONFIGS_DIR, RESULTS_DIR, get_device, get_logger, load_config


def _build_dialect_map(dialect_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project per-agent symbol-position probability fingerprints into 2D coordinates (UMAP/PCA)."""
    if len(dialect_records) < 4:
        return dialect_records
    mat = np.array([r["flat_vector"] for r in dialect_records], dtype=np.float32)
    try:
        import umap

        n_neighbors = min(10, len(dialect_records) - 1)
        coords = umap.UMAP(n_neighbors=max(2, n_neighbors), min_dist=0.2, random_state=42).fit_transform(mat)
    except Exception:
        coords = PCA(n_components=2, random_state=42).fit_transform(mat)

    enriched: list[dict[str, Any]] = []
    for i, rec in enumerate(dialect_records):
        item = {k: v for k, v in rec.items() if k != "flat_vector"}
        item["x"] = round(float(coords[i, 0]), 4)
        item["y"] = round(float(coords[i, 1]), 4)
        enriched.append(item)
    return enriched


def _plot_population_results(df_pop: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)

    size_sub = df_pop[(df_pop["base_method"] == "gumbel") & (~df_pop["partner_reset"])]
    ns = sorted(size_sub["pop_size"].unique().tolist())

    for ax, col, title, ylabel, color in [
        (axes[0], "test_acc", "Held-Out Compositional Acc vs Pop Size", "Test Accuracy", "#2563eb"),
        (axes[1], "intra_pop_interop", "Community Interoperability vs Pop Size", "Cross-Play Accuracy", "#059669"),
        (axes[2], "topsim", "Topographic Similarity vs Pop Size & Resets", "TopSim", "#7c3aed"),
    ]:
        means = [float(size_sub[size_sub["pop_size"] == n][col].mean()) for n in ns]
        errs = [
            1.96 * float(size_sub[size_sub["pop_size"] == n][col].std(ddof=0)) / max(np.sqrt(5), 1.0)
            for n in ns
        ]
        ax.errorbar(ns, means, yerr=errs, marker="o", lw=2.1, capsize=4, color=color, label="Gumbel Pop (no reset)")

        reset_sub = df_pop[(df_pop["pop_size"] == 4) & (df_pop["partner_reset"]) & (df_pop["base_method"] == "gumbel")]
        if len(reset_sub) > 0:
            r_mean = float(reset_sub[col].mean())
            ax.scatter([4], [r_mean], s=85, marker="D", color="#e11d48", zorder=5, label="N=4 + Partner Reset")

        reinf_sub = df_pop[(df_pop["pop_size"] == 4) & (df_pop["partner_reset"]) & (df_pop["base_method"] == "reinforce")]
        if len(reinf_sub) > 0:
            rf_mean = float(reinf_sub[col].mean())
            ax.scatter([4], [rf_mean], s=85, marker="^", color="#d97706", zorder=5, label="N=4 REINFORCE + Reset")

        ax.set_xticks(ns)
        ax.set_xlabel("Population Size N (Speakers = Listeners = N)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / "population_effects.png")
    plt.close(fig)


def _plot_iterated_results(df_gen: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), dpi=160)

    palette = {
        "gumbel_B64": "#e11d48",
        "gumbel_B192": "#059669",
        "gumbel_B512": "#2563eb",
        "gumbel_B1500": "#64748b",
        "reinforce_B192": "#d97706",
    }
    for cond in dict.fromkeys(df_gen["condition"].tolist()):
        sub = df_gen[df_gen["condition"] == cond]
        gens = sorted(sub["generation"].unique().tolist())
        c = palette.get(cond, "#334155")
        for ax, col, title, ylabel in [
            (axes[0], "topsim", "TopSim Across Cultural Generations", "TopSim"),
            (axes[1], "posdis", "PosDis Across Cultural Generations", "PosDis"),
            (axes[2], "test_acc", "Held-Out Test Acc Across Generations", "Test Accuracy"),
        ]:
            means = [float(sub[sub["generation"] == g][col].mean()) for g in gens]
            sems = [
                float(sub[sub["generation"] == g][col].std(ddof=0)) / max(np.sqrt(len(sub[sub["generation"] == g])), 1.0)
                for g in gens
            ]
            ax.plot(gens, means, marker="o", markersize=4, lw=2.0, color=c, label=cond)
            ax.fill_between(gens, np.array(means) - 1.96 * np.array(sems), np.array(means) + 1.96 * np.array(sems), color=c, alpha=0.14)
            ax.set_xlabel("Generation g")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.25)

    axes[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "iterated_evolution.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 M5 Populations & M6 Iterated Learning.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    parser.add_argument("--num-seeds", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(str(cfg["project"]["device"]))
    logger = get_logger("lexicon.phase6")

    ds = generate_tier_a(
        num_attributes=int(cfg["tier_a"]["num_attributes"]),
        num_values=int(cfg["tier_a"]["num_values"]),
        seed=int(cfg["project"]["seed"]),
    )
    splits = build_tier_a_splits(
        ds,
        train_ratio=float(cfg["tier_a"]["train_ratio"]),
        val_ratio=float(cfg["tier_a"]["val_ratio"]),
        seed=int(cfg["tier_a"]["split_seed"]),
        mode="compositional",
    )
    env = TierAReferentialEnv(splits, num_candidates=int(cfg["referential_game"]["num_candidates"]))

    pop_dir = RESULTS_DIR / "populations"
    il_dir = RESULTS_DIR / "iterated"
    pop_dir.mkdir(parents=True, exist_ok=True)
    il_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART A: M5 POPULATION TRAINING & PARTNER RESETS
    # =========================================================================
    pop_specs = [
        ("pop_N1_gumbel", {"pop_size": 1, "base_method": "gumbel", "partner_reset": False, "epochs": 80}),
        ("pop_N2_gumbel", {"pop_size": 2, "base_method": "gumbel", "partner_reset": False, "epochs": 80}),
        ("pop_N4_gumbel", {"pop_size": 4, "base_method": "gumbel", "partner_reset": False, "epochs": 80}),
        ("pop_N8_gumbel", {"pop_size": 8, "base_method": "gumbel", "partner_reset": False, "epochs": 80}),
        (
            "pop_N4_gumbel_reset",
            {
                "pop_size": 4,
                "base_method": "gumbel",
                "partner_reset": True,
                "reset_mode": "listener",
                "reset_interval_epochs": 15,
                "epochs": 85,
            },
        ),
        (
            "pop_N4_reinforce_reset",
            {
                "pop_size": 4,
                "base_method": "reinforce",
                "partner_reset": True,
                "reset_mode": "listener",
                "reset_interval_epochs": 15,
                "speaker_entropy_coef": 0.035,
                "epochs": 90,
            },
        ),
    ]

    pop_rows: list[dict[str, Any]] = []
    pop_summary: dict[str, Any] = {}
    dialect_records: list[dict[str, Any]] = []
    featured_crossplay: dict[str, Any] = {}

    for cond_name, overrides in pop_specs:
        cond_cache = pop_dir / f"cache_{cond_name}.json"
        if cond_cache.exists():
            cached = json.loads(cond_cache.read_text(encoding="utf-8"))
            pop_rows.extend(cached["rows"])
            pop_summary[cond_name] = cached["summary"]
            dialect_records.extend(cached["dialects"])
            featured_crossplay.update(cached["featured_cp"])
            logger.info("Loaded cached M5 condition %s", cond_name)
            continue

        rep_speakers = []
        rep_listeners = []
        cond_rows: list[dict[str, Any]] = []
        cond_dialects: list[dict[str, Any]] = []
        cond_cp: dict[str, Any] = {}

        for s in range(args.num_seeds):
            seed = 300 + s
            logger.info("Training M5 %s (seed %d/%d) on %s ...", cond_name, s + 1, args.num_seeds, device)
            p_cfg = PopulationTrainConfig(
                vocab_size=int(cfg["referential_game"]["vocab_size"]),
                max_len=int(cfg["referential_game"]["max_len"]),
                num_candidates=int(cfg["referential_game"]["num_candidates"]),
                use_eos=bool(cfg["referential_game"]["use_eos"]),
                hidden_dim=int(cfg["referential_game"]["hidden_dim"]),
                embed_dim=int(cfg["referential_game"]["embed_dim"]),
                seed=seed,
                **overrides,
            )
            out = train_population(env, p_cfg, device=device)
            rep_speakers.append(out["speakers"][0])
            rep_listeners.append(out["listeners"][0])

            # For N=1, there are no intra-pop strangers; record cross-seed stranger play below
            intra_interop = (
                out["summary"]["test_intra_pop_cross_play_acc"]
                if p_cfg.pop_size > 1
                else None
            )
            row = {
                "condition": cond_name,
                **out["summary"],
                "intra_pop_interop": intra_interop,
            }
            cond_rows.append(row)

            if p_cfg.pop_size in {4, 8}:
                for fp in out["fingerprints"]:
                    cond_dialects.append(
                        {
                            "condition": cond_name,
                            "community_seed": seed,
                            "speaker_index": fp["speaker_index"],
                            "agent_label": f"{cond_name}_s{seed}_spk{fp['speaker_index']}",
                            "flat_vector": fp["flat_vector"],
                        }
                    )
            if cond_name == "pop_N8_gumbel" and s == 0:
                cond_cp["intra_pop_N8"] = out["intra_pop_crossplay"]
            if cond_name == "pop_N4_gumbel_reset" and s == 0:
                cond_cp["intra_pop_N4_reset"] = out["intra_pop_crossplay"]

        # Cross-community (inter-seed) cross-play between independent populations
        inter_cp = evaluate_crossplay_pairs(
            rep_speakers,
            rep_listeners,
            lambda s_ag, l_ag: evaluate_referential_pair(
                env, s_ag, l_ag, split="test", num_batches=10, batch_size=256, seed=99_100, device=device
            )["accuracy"],
        )
        if cond_name == "pop_N4_gumbel":
            cond_cp["inter_community_5seeds"] = inter_cp

        for idx, row in enumerate(cond_rows):
            row["inter_seed_cross_play_acc"] = round(inter_cp["speaker_clarity"][idx], 4)
            if row["intra_pop_interop"] is None:
                row["intra_pop_interop"] = row["inter_seed_cross_play_acc"]
            pop_rows.append(row)

        pop_summary[cond_name] = {
            "num_seeds": args.num_seeds,
            "test_acc_mean": round(float(np.mean([r["test_acc"] for r in cond_rows])), 4),
            "intra_pop_cross_play_mean": round(float(np.mean([r["intra_pop_interop"] for r in cond_rows])), 4),
            "inter_seed_cross_play_mean": round(inter_cp["cross_play_mean"], 4),
            "topsim_mean": round(float(np.mean([r["topsim"] for r in cond_rows])), 4),
            "posdis_mean": round(float(np.mean([r["posdis"] for r in cond_rows])), 4),
            "bosdis_mean": round(float(np.mean([r["bosdis"] for r in cond_rows])), 4),
        }
        dialect_records.extend(cond_dialects)
        featured_crossplay.update(cond_cp)
        cond_cache.write_text(
            json.dumps(
                {
                    "rows": cond_rows,
                    "summary": pop_summary[cond_name],
                    "dialects": cond_dialects,
                    "featured_cp": cond_cp,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(pop_dir / "population_sweep.csv", index=False)
    (pop_dir / "population_summary.json").write_text(json.dumps(pop_summary, indent=2), encoding="utf-8")
    (pop_dir / "featured_crossplay_matrices.json").write_text(
        json.dumps(featured_crossplay, indent=2), encoding="utf-8"
    )
    dialect_2d = _build_dialect_map(dialect_records)
    (pop_dir / "dialect_map.json").write_text(json.dumps(dialect_2d, indent=2), encoding="utf-8")
    _plot_population_results(df_pop, pop_dir)

    # =========================================================================
    # PART B: M6 ITERATED LEARNING & BOTTLENECK SWEEP
    # =========================================================================
    il_specs = [
        ("gumbel_B64", {"base_method": "gumbel", "bottleneck_size": 64}),
        ("gumbel_B192", {"base_method": "gumbel", "bottleneck_size": 192}),
        ("gumbel_B512", {"base_method": "gumbel", "bottleneck_size": 512}),
        ("gumbel_B1500", {"base_method": "gumbel", "bottleneck_size": 1500}),
        ("reinforce_B192", {"base_method": "reinforce", "bottleneck_size": 192, "speaker_entropy_coef": 0.03}),
    ]

    il_gen_rows: list[dict[str, Any]] = []
    il_final_rows: list[dict[str, Any]] = []
    il_summary: dict[str, Any] = {}

    for cond_name, overrides in il_specs:
        il_cache = il_dir / f"cache_{cond_name}.json"
        if il_cache.exists():
            cached = json.loads(il_cache.read_text(encoding="utf-8"))
            il_gen_rows.extend(cached["gen_rows"])
            il_final_rows.extend(cached["final_rows"])
            il_summary[cond_name] = cached["summary"]
            logger.info("Loaded cached M6 condition %s", cond_name)
            continue

        cond_finals: list[dict[str, Any]] = []
        cond_gens: list[dict[str, Any]] = []
        final_spks = []
        final_lsts = []

        for s in range(args.num_seeds):
            seed = 400 + s
            logger.info("Training M6 Iterated Learning %s (seed %d/%d) on %s ...", cond_name, s + 1, args.num_seeds, device)
            il_cfg = IteratedLearningConfig(
                num_generations=8,
                vocab_size=int(cfg["referential_game"]["vocab_size"]),
                max_len=int(cfg["referential_game"]["max_len"]),
                num_candidates=int(cfg["referential_game"]["num_candidates"]),
                use_eos=bool(cfg["referential_game"]["use_eos"]),
                hidden_dim=int(cfg["referential_game"]["hidden_dim"]),
                embed_dim=int(cfg["referential_game"]["embed_dim"]),
                seed=seed,
                **overrides,
            )
            out = train_iterated_learning(env, il_cfg, device=device)
            for g_row in out["generations"]:
                rec = {"condition": cond_name, **g_row}
                cond_gens.append(rec)
                il_gen_rows.append(rec)

            f_row = {"condition": cond_name, **out["summary"]}
            cond_finals.append(f_row)
            final_spks.append(out["speaker"])
            final_lsts.append(out["listener"])

        il_cp = evaluate_crossplay_pairs(
            final_spks,
            final_lsts,
            lambda s_ag, l_ag: evaluate_referential_pair(
                env, s_ag, l_ag, split="test", num_batches=10, batch_size=256, seed=99_200, device=device
            )["accuracy"],
        )
        for idx, f_row in enumerate(cond_finals):
            f_row["cross_seed_play_acc"] = round(il_cp["speaker_clarity"][idx], 4)
            il_final_rows.append(f_row)

        il_summary[cond_name] = {
            "num_seeds": args.num_seeds,
            "gen0_topsim_mean": round(float(np.mean([r["gen0_topsim"] for r in cond_finals])), 4),
            "final_topsim_mean": round(float(np.mean([r["topsim"] for r in cond_finals])), 4),
            "topsim_gain_mean": round(float(np.mean([r["topsim_gain_over_gen0"] for r in cond_finals])), 4),
            "gen0_posdis_mean": round(float(np.mean([r["gen0_posdis"] for r in cond_finals])), 4),
            "final_posdis_mean": round(float(np.mean([r["posdis"] for r in cond_finals])), 4),
            "final_bosdis_mean": round(float(np.mean([r["bosdis"] for r in cond_finals])), 4),
            "final_test_acc_mean": round(float(np.mean([r["test_acc"] for r in cond_finals])), 4),
            "inter_generation_acc_mean": round(
                float(np.mean([r["inter_generation_acc"] for r in cond_finals if r["inter_generation_acc"] is not None])),
                4,
            ),
            "cross_seed_play_mean": round(il_cp["cross_play_mean"], 4),
        }
        il_cache.write_text(
            json.dumps(
                {
                    "gen_rows": cond_gens,
                    "final_rows": cond_finals,
                    "summary": il_summary[cond_name],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    df_il_gen = pd.DataFrame(il_gen_rows)
    df_il_final = pd.DataFrame(il_final_rows)
    df_il_gen.to_csv(il_dir / "iterated_generations.csv", index=False)
    df_il_final.to_csv(il_dir / "iterated_bottleneck_sweep.csv", index=False)
    (il_dir / "iterated_summary.json").write_text(json.dumps(il_summary, indent=2), encoding="utf-8")
    _plot_iterated_results(df_il_gen, il_dir)

    print("\n=== PHASE 6 POPULATIONS SUMMARY ===")
    print(json.dumps(pop_summary, indent=2))
    print("\n=== PHASE 6 ITERATED LEARNING SUMMARY ===")
    print(json.dumps(il_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
