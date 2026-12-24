"""Phase 9 CLI: deep language interpretability, symbol legends, homonym/synonym & Zipf diagnostics, compositional template R2, and cross-seed RSA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lexicon.agents import ReferentialListener, ReferentialSpeaker
from lexicon.algos import ReferentialTrainConfig, extract_language_table, train_referential_pair
from lexicon.analysis import (
    analyze_homonym_locality_and_synonyms,
    build_symbol_legend,
    compare_languages_across_seeds,
    quantify_compositional_template_fit,
)
from lexicon.data import build_tier_a_splits, generate_tier_a, load_tier_b_splits
from lexicon.envs import TierAReferentialEnv, TierBReferentialEnv
from lexicon.metrics import analyze_language
from lexicon.populations import IteratedLearningConfig, train_iterated_learning
from lexicon.utils import (
    CONFIGS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    get_device,
    get_logger,
    load_config,
)


def _load_saved_pair(weight_path: Path, device: torch.device) -> tuple[ReferentialSpeaker, ReferentialListener, dict]:
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    spk = ReferentialSpeaker(
        input_dim=int(ckpt["input_dim"]),
        vocab_size=int(ckpt["vocab_size"]),
        max_len=int(ckpt["max_len"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        embed_dim=int(ckpt["embed_dim"]),
        use_eos=bool(ckpt["use_eos"]),
    ).to(device)
    lst = ReferentialListener(
        cand_dim=int(ckpt["input_dim"]),
        vocab_size=int(ckpt["vocab_size"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        embed_dim=int(ckpt["embed_dim"]),
    ).to(device)
    spk.load_state_dict(ckpt["speaker_state_dict"])
    lst.load_state_dict(ckpt["listener_state_dict"])
    spk.eval()
    lst.eval()
    return spk, lst, ckpt


def _plot_phase9_figures(
    template_results: dict[str, dict[str, Any]],
    homonym_results: dict[str, dict[str, Any]],
    zipf_freqs_by_method: dict[str, list[int]],
    il_mm_matrix: dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list(template_results.keys())
    x = np.arange(len(methods))
    width = 0.26

    # 1. Compositional Template Explained Variance & Out-of-Sample Token Predictability
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), dpi=160)
    slot_acc = [template_results[m]["single_factor_slot_token_acc"] for m in methods]
    add_acc = [template_results[m]["additive_template_token_acc"] for m in methods]
    r2_vals = [template_results[m]["additive_entropy_explained_r2"] for m in methods]

    axes[0].bar(x - width, slot_acc, width=width, color="#d97706", label="1-Factor Slot Grammar Acc")
    axes[0].bar(x, add_acc, width=width, color="#2563eb", label="Additive Factor Template Acc")
    axes[0].bar(x + width, r2_vals, width=width, color="#059669", label="Additive Entropy Explained (R²)")
    axes[0].axhline(1.0 / 16.0, color="#64748b", ls="--", lw=1.0, label="Random Symbol Chance (1/16)")
    axes[0].set_xticks(x, labels=methods, rotation=14, ha="right")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_ylabel("Out-of-Sample Score")
    axes[0].set_title("How Much Structure Is Explained by Compositional Templates?")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")

    # Panel 2: Homonym Semantic Locality (Mean Hamming distance inside colliding messages vs random pairs)
    hom_d = [homonym_results[m]["mean_homonym_hamming_distance"] for m in methods]
    rand_d = homonym_results[methods[0]]["random_pair_hamming_distance"]
    axes[1].bar(x, hom_d, width=0.45, color="#7c3aed", alpha=0.88, label="Colliding Homonyms Mean Hamming Dist")
    axes[1].axhline(rand_d, color="#e11d48", ls="--", lw=1.4, label=f"Random Object Pair Dist ({rand_d:.2f})")
    axes[1].axhline(1.0, color="#059669", ls=":", lw=1.3, label="Nearest-Neighbor Distance (1.00)")
    axes[1].set_xticks(x, labels=methods, rotation=14, ha="right")
    axes[1].set_ylim(0.0, 4.0)
    axes[1].set_ylabel("Meaning-Space Hamming Distance")
    axes[1].set_title("Homonym Semantic Locality: Collisions Group Neighboring Meanings")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "compositional_template_and_homonyms.png")
    plt.close(fig)

    # 2. Zipf Rank-Frequency & Message-Meaning Dominant Probability Heatmap for Winner (M6 Iterated Learning)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
    palette = {
        "M1_REINFORCE": "#2563eb",
        "M2_Gumbel": "#059669",
        "M5_Pop_N4_Reset": "#7c3aed",
        "M6_IteratedLearning": "#d97706",
        "M6_IL_REINFORCE_B192": "#e11d48",
    }
    for m, freqs in zipf_freqs_by_method.items():
        sorted_f = np.sort(np.array([f for f in freqs if f > 0], dtype=np.float64))[::-1]
        if len(sorted_f) == 0:
            continue
        probs = sorted_f / sorted_f.sum()
        ranks = np.arange(1, len(probs) + 1)
        axes2[0].plot(ranks, probs, marker="o", markersize=4, lw=1.9, color=palette.get(m, "#334155"), label=m)
    axes2[0].set_xscale("log")
    axes2[0].set_yscale("log")
    axes2[0].set_xlabel("Symbol Rank (log scale)")
    axes2[0].set_ylabel("Relative Frequency (log scale)")
    axes2[0].set_title("Symbol Rank–Frequency Distribution (Zipf Diagnostic)")
    axes2[0].grid(True, which="both", alpha=0.22)
    axes2[0].legend(fontsize=8)

    dom_prob = il_mm_matrix["dominant_prob_grid"]  # (32, 4)
    row_labels = il_mm_matrix["row_labels"]
    im = axes2[1].imshow(dom_prob, aspect="auto", cmap="Magma" if False else "viridis", vmin=0.0, vmax=1.0)
    axes2[1].set_xticks(range(dom_prob.shape[1]), labels=[f"Pos {j}" for j in range(dom_prob.shape[1])])
    axes2[1].set_yticks(range(0, len(row_labels), 2), labels=[row_labels[i] for i in range(0, len(row_labels), 2)], fontsize=7.5)
    axes2[1].set_title("M6 Iterated Learning: Peak P(Symbol | Attribute=Value)")
    plt.colorbar(im, ax=axes2[1], shrink=0.86, label="Dominant Symbol Probability")

    fig2.tight_layout()
    fig2.savefig(out_dir / "zipf_and_message_meaning_heatmap.png")
    plt.close(fig2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 9 deep language interpretability analysis.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(str(cfg["project"]["device"]))
    logger = get_logger("lexicon.phase9")

    ds = generate_tier_a(
        num_attributes=int(cfg["tier_a"]["num_attributes"]),
        num_values=int(cfg["tier_a"]["num_values"]),
        seed=int(cfg["project"]["seed"]),
    )
    splits = build_tier_a_splits(ds, 0.80, 0.10, seed=int(cfg["tier_a"]["split_seed"]), mode="compositional")
    env_a = TierAReferentialEnv(splits, num_candidates=8)

    analysis_dir = RESULTS_DIR / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = RESULTS_DIR / "featured_weights"

    featured_methods = [
        "M1_REINFORCE",
        "M2_Gumbel",
        "M5_Pop_N4_Reset",
        "M6_IteratedLearning",
        "M6_IL_REINFORCE_B192",
    ]

    legends_by_method: dict[str, list[dict[str, Any]]] = {}
    template_by_method: dict[str, dict[str, Any]] = {}
    homonym_by_method: dict[str, dict[str, Any]] = {}
    zipf_by_method: dict[str, dict[str, Any]] = {}
    zipf_freqs_by_method: dict[str, list[int]] = {}
    winner_mm_matrix: dict[str, Any] | None = None

    for m_key in featured_methods:
        w_path = weights_dir / f"tierA_{m_key}_seed800.pt"
        if not w_path.exists():
            logger.info("Training quick featured checkpoint for %s ...", m_key)
            t_cfg = ReferentialTrainConfig(method="gumbel" if "REINFORCE" not in m_key else "reinforce", epochs=80, seed=800)
            out = train_referential_pair(env_a, t_cfg, device=device, track_val_structure=False)
            spk = out["speaker"]
        else:
            spk, _, _ = _load_saved_pair(w_path, device=device)

        tbl = extract_language_table(env_a, spk, split=None, device=device)
        full_ana = analyze_language(
            factors=tbl["factors"],
            messages=tbl["messages"],
            vocab_size=16,
            meaning_ids=tbl["meaning_ids"],
            factor_cardinalities=[ds.num_values] * ds.num_attributes,
            attribute_names=ds.attribute_names,
            value_names=ds.value_names,
            use_eos=True,
            eos_token_id=0,
            seed=42,
        )

        # Sample K=8 stochastic rollouts per object for synonymy measurement
        all_inputs = torch.from_numpy(ds.one_hot).to(device)
        sampled_runs = []
        with torch.no_grad():
            for _ in range(8):
                s_msgs = spk.forward_reinforce(all_inputs, greedy=False).messages.cpu().numpy()
                sampled_runs.append(s_msgs)
        sampled_stack = np.stack(sampled_runs, axis=0)  # (8, N, L)

        legend = build_symbol_legend(
            factors=tbl["factors"],
            messages=tbl["messages"],
            vocab_size=16,
            attribute_names=ds.attribute_names,
            value_names=ds.value_names,
            use_eos=True,
            eos_token_id=0,
        )
        legends_by_method[m_key] = legend

        hom_res = analyze_homonym_locality_and_synonyms(
            factors=tbl["factors"],
            greedy_messages=tbl["messages"],
            sampled_messages_multi=sampled_stack,
            use_eos=True,
            eos_token_id=0,
        )
        homonym_by_method[m_key] = hom_res

        tmpl_res = quantify_compositional_template_fit(
            factors=tbl["factors"],
            messages=tbl["messages"],
            train_indices=splits.train_idx,
            test_indices=splits.test_idx,
            vocab_size=16,
            use_eos=True,
            eos_token_id=0,
        )
        template_by_method[m_key] = tmpl_res

        m_info = full_ana["metrics"]
        zipf_by_method[m_key] = {
            "zipf_slope": round(m_info["zipf_slope"], 4),
            "zipf_r2": round(m_info["zipf_r2"], 4),
            "length_frequency_spearman": round(m_info["length_frequency_spearman"], 4),
            "mean_content_length": round(m_info["mean_content_length"], 3),
            "vocab_usage": round(m_info["vocab_usage"], 4),
        }
        zipf_freqs_by_method[m_key] = m_info["symbol_frequencies"]

        if m_key == "M6_IteratedLearning":
            winner_mm_matrix = full_ana["message_meaning_matrix"]

    # Cross-seed alignment analysis across 4 independent seeds of M2_Gumbel vs M6_IteratedLearning
    logger.info("Computing cross-seed RSA and Hungarian symbol alignment across independent seeds ...")
    cross_seed_alignment: dict[str, Any] = {}
    for m_align in ("M2_Gumbel", "M6_IteratedLearning"):
        seed_tables = []
        for s_i in range(4):
            if m_align == "M2_Gumbel":
                c_g = ReferentialTrainConfig(method="gumbel", epochs=70, batches_per_epoch=20, seed=910 + s_i)
                o_s = train_referential_pair(env_a, c_g, device=device, snapshot_epochs=(), track_val_structure=False)
                spk_s = o_s["speaker"]
            else:
                c_il = IteratedLearningConfig(num_generations=6, bottleneck_size=320, interaction_epochs=24, seed=920 + s_i)
                o_s = train_iterated_learning(env_a, c_il, device=device)
                spk_s = o_s["speaker"]
            seed_tables.append(extract_language_table(env_a, spk_s, split=None, device=device)["messages"])
        cross_seed_alignment[m_align] = compare_languages_across_seeds(
            seed_tables, vocab_size=16, use_eos=True, eos_token_id=0
        )

    # Also build Tier B CUB-200-2011 symbol legend from a quick featured M6 run (and save weights for Phase 10!)
    tier_b_legend_summary: list[dict[str, Any]] = []
    if (PROCESSED_DATA_DIR / "cub_resnet50_fp16.npz").exists():
        logger.info("Training featured Tier B CUB-200-2011 M6 checkpoint for symbol legend & Phase 10 demo pack ...")
        splits_b = load_tier_b_splits(PROCESSED_DATA_DIR)
        env_b = TierBReferentialEnv(splits_b, num_candidates=8, same_image_target=False)
        il_b_cfg = IteratedLearningConfig(
            num_generations=6,
            bottleneck_size=280,
            vocab_size=20,
            max_len=4,
            hidden_dim=192,
            embed_dim=64,
            imitation_steps=160,
            interaction_epochs=28,
            batches_per_epoch=20,
            speaker_interaction_lr=7e-4,
            listener_interaction_lr=1.5e-3,
            seed=500,
        )
        out_b = train_iterated_learning(env_b, il_b_cfg, device=device)
        torch.save(
            {
                "method": "TierB_M6_Iterated_B280",
                "input_dim": env_b.input_dim,
                "vocab_size": 20,
                "max_len": 4,
                "hidden_dim": 192,
                "embed_dim": 64,
                "use_eos": True,
                "speaker_state_dict": {k: v.cpu() for k, v in out_b["speaker"].state_dict().items()},
                "listener_state_dict": {k: v.cpu() for k, v in out_b["listener"].state_dict().items()},
            },
            weights_dir / "tierB_M6_Iterated_B280_seed500.pt",
        )
        tbl_b = extract_language_table(env_b, out_b["speaker"], split=None, device=device)
        tier_b_legend_summary = build_symbol_legend(
            factors=tbl_b["factors"],
            messages=tbl_b["messages"],
            vocab_size=20,
            attribute_names=[g.replace("has_", "") for g in splits_b.selected_groups],
            value_names=splits_b.group_value_names,
            use_eos=True,
            eos_token_id=0,
        )

    assert winner_mm_matrix is not None
    _plot_phase9_figures(
        template_results=template_by_method,
        homonym_results=homonym_by_method,
        zipf_freqs_by_method=zipf_freqs_by_method,
        il_mm_matrix=winner_mm_matrix,
        out_dir=analysis_dir,
    )

    full_payload = {
        "symbol_legends_tier_a": legends_by_method,
        "symbol_legend_tier_b_m6": tier_b_legend_summary,
        "compositional_template_fit": template_by_method,
        "homonym_and_synonym_analysis": homonym_by_method,
        "zipf_diagnostics": zipf_by_method,
        "cross_seed_alignment": cross_seed_alignment,
    }
    (analysis_dir / "interpretability_summary.json").write_text(
        json.dumps(full_payload, indent=2), encoding="utf-8"
    )

    # Write data-driven `reports/language_analysis.md`
    lines = [
        "# Emergent Language Analysis & Symbol Interpretability (`language_analysis.md`)",
        "",
        "This report dissects *what* the invented discrete languages encode across our selected Tier A and Tier B runs, generated directly from [`results/analysis/interpretability_summary.json`](../results/analysis/interpretability_summary.json).",
        "",
        "---",
        "",
        "## 1. How Much Structure Is Explained by Simple Compositional Templates?",
        "",
        "We fit two strictly out-of-sample compositional models on the 80% `train` language table and evaluate how accurately they predict the speaker's discrete tokens on the 10% held-out `test` combinations (chance = `1/16 = 0.0625`):",
        "1. **1-Factor Slot Grammar:** Each position $j$ predicts tokens from a single attribute $f^*(j)$.",
        "2. **Additive Multi-Factor Template:** Multinomial logistic regression over one-hot marginal attributes $\\sum_f W_{j,f}[a_f]$ with **zero conjunctive interaction terms**.",
        "",
        "| Method | 1-Factor Slot Token Acc | Additive Template Token Acc | Additive Exact Message Match | Additive Entropy Explained ($R^2$) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m_k, t_res in template_by_method.items():
        lines.append(
            f"| `{m_k}` | `{t_res['single_factor_slot_token_acc']:.4f}` | **`{t_res['additive_template_token_acc']:.4f}`** | `{t_res['additive_template_exact_msg_acc']:.4f}` | **`{t_res['additive_entropy_explained_r2']:.4f}`** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Homonym Semantic Locality & Stochastic Synonymy",
            "",
            "When two distinct objects map to the exact same discrete message (a **homonym**), is it an unstructured collision or local semantic compression? We compare the mean meaning-space Hamming distance inside homonym buckets against random object pairs (`~3.50` differing attributes out of 4):",
            "",
            "| Method | Distinct Messages (of 4,096) | Homonym Buckets | Mean Homonym Hamming Dist | Random Pair Dist | Locality Ratio | Stochastic Synonymy ($K=8$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m_k, h_res in homonym_by_method.items():
        lines.append(
            f"| `{m_k}` | `{h_res['num_distinct_messages']}` | `{h_res['num_homonym_messages']}` | **`{h_res['mean_homonym_hamming_distance']:.3f}`** | `{h_res['random_pair_hamming_distance']:.3f}` | `{h_res['homonym_locality_ratio']:.3f}` | `{h_res['stochastic_synonymy_mean']:.3f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Cross-Seed Structural Alignment (RSA & Hungarian Relabelling)",
            "",
            "| Method | Raw Cross-Seed Token Match | Hungarian 1-to-1 Symbol Relabelled Match | Message-Space RSA (Spearman $\\rho$) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for m_k, a_res in cross_seed_alignment.items():
        lines.append(
            f"| `{m_k}` | `{a_res['raw_token_agreement']:.4f}` | `{a_res['hungarian_aligned_token_agreement']:.4f}` | **`{a_res['message_space_rsa_spearman']:.4f}`** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Featured Symbol Lexicon (`M6_IteratedLearning`, Top Active Symbols)",
            "",
            "| Symbol | Glyph | Usage Freq | Peak Pos | Top Tracked Attribute=Value | MI (bits) | Precision | Lift |",
            "| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    il_leg = sorted(
        [s for s in legends_by_method["M6_IteratedLearning"] if not s["is_eos"] and s["total_count"] > 0],
        key=lambda item: item["mi_bits"],
        reverse=True,
    )
    for s_item in il_leg[:12]:
        lines.append(
            f"| `{s_item['symbol_id']}` | {s_item['glyph']} | `{s_item['utterance_frequency']:.3f}` | `Pos {s_item['dominant_position']}` | `{s_item['top_attribute']}={s_item['top_value']}` | **`{s_item['mi_bits']:.4f}`** | `{s_item['precision']:.3f}` | `{s_item['lift']:.2f}x` |"
        )

    if tier_b_legend_summary:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Featured Real-Image Bird Lexicon (`Tier B CUB-200-2011 M6`, Top Active Symbols)",
                "",
                "| Symbol | Glyph | Species Freq | Peak Pos | Top Ornithological Trait | MI (bits) | Precision | Lift |",
                "| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
            ]
        )
        tb_leg = sorted(
            [s for s in tier_b_legend_summary if not s["is_eos"] and s["total_count"] > 0],
            key=lambda item: item["mi_bits"],
            reverse=True,
        )
        for s_item in tb_leg[:10]:
            lines.append(
                f"| `{s_item['symbol_id']}` | {s_item['glyph']} | `{s_item['utterance_frequency']:.3f}` | `Pos {s_item['dominant_position']}` | `{s_item['top_attribute']}={s_item['top_value']}` | **`{s_item['mi_bits']:.4f}`** | `{s_item['precision']:.3f}` | `{s_item['lift']:.2f}x` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Zipf Rank–Frequency & Brevity Diagnostics",
            "",
            "| Method | Zipf Slope $s$ | Log-Log $R^2$ | Length–Frequency Spearman | Mean Content Length | Active Vocab Usage |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m_k, z_res in zipf_by_method.items():
        lines.append(
            f"| `{m_k}` | `{z_res['zipf_slope']:.4f}` | `{z_res['zipf_r2']:.4f}` | `{z_res['length_frequency_spearman']:.4f}` | `{z_res['mean_content_length']:.3f}` | `{z_res['vocab_usage']:.4f}` |"
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "language_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== PHASE 9 LANGUAGE INTERPRETABILITY SUMMARY ===")
    print("Compositional Template Fit:", json.dumps(template_by_method, indent=2))
    print("Cross-Seed Alignment:", json.dumps(cross_seed_alignment, indent=2))
    print(f"Saved report to {REPORTS_DIR / 'language_analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
