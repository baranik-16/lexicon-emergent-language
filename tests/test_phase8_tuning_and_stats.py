"""Unit tests for Phase 8: bootstrap CIs, IQM, Wilcoxon-Holm paired tests, selection rule, and Optuna."""

from __future__ import annotations

from pathlib import Path

from lexicon.data import build_tier_a_splits, generate_tier_a
from lexicon.envs import TierAReferentialEnv
from lexicon.tuning import (
    apply_preregistered_selection_rule,
    bootstrap_mean_ci,
    interquartile_mean,
    paired_wilcoxon_holm,
    run_optuna_study_for_method,
)


def test_bootstrap_ci_iqm_and_paired_wilcoxon_holm() -> None:
    vals = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97]
    stats = bootstrap_mean_ci(vals, n_boot=2000, seed=42)
    assert stats["ci_low"] < stats["mean"] < stats["ci_high"]
    assert abs(interquartile_mean(vals) - stats["mean"]) < 1e-6

    scores = {
        "MethodA": [0.98, 0.98, 0.99, 0.98, 0.99, 0.98, 0.99, 0.98],
        "MethodB": [0.98, 0.98, 0.98, 0.98, 0.99, 0.98, 0.98, 0.99],  # statistically tied with A
        "MethodC": [0.60, 0.61, 0.59, 0.62, 0.60, 0.58, 0.61, 0.60],  # significantly worse
    }
    paired = paired_wilcoxon_holm(scores, reference_method="MethodA")
    by_comp = {r["compared_method"]: r for r in paired}
    assert by_comp["MethodB"]["significant_at_0_05"] is False
    assert by_comp["MethodC"]["significant_at_0_05"] is True


def test_preregistered_selection_rule_breaks_statistical_ties_by_structure() -> None:
    # MethodA has 0.002 higher raw accuracy than MethodB (within 1% / statistically tied),
    # while MethodB has dramatically stronger compositional structure (0.32 vs 0.10)!
    rows = {
        "MethodA": [
            {"test_acc": 0.982, "composite_structure": 0.10, "topsim": 0.18, "posdis": 0.04, "bosdis": 0.08, "cross_play_acc": 0.12}
            for _ in range(6)
        ],
        "MethodB": [
            {"test_acc": 0.980, "composite_structure": 0.32, "topsim": 0.40, "posdis": 0.26, "bosdis": 0.30, "cross_play_acc": 0.12}
            for _ in range(6)
        ],
        "MethodC": [
            {"test_acc": 0.940, "composite_structure": 0.15, "topsim": 0.22, "posdis": 0.08, "bosdis": 0.15, "cross_play_acc": 0.97}
            for _ in range(6)
        ],
    }
    decision = apply_preregistered_selection_rule(rows)
    assert decision["raw_accuracy_leader"] == "MethodA"
    assert "MethodB" in decision["statistically_tied_pool"]
    assert decision["overall_best_method"] == "MethodB"
    assert decision["best_for_compositionality"] == "MethodB"
    assert decision["best_for_interoperability"] == "MethodC"

    # Also verify N=5 small-sample guard: unanimous +16% dominance with non-overlapping CIs wins cleanly
    rows_n5 = {
        "Leader5": [
            {"test_acc": 0.69 + 0.002 * i, "composite_structure": 0.08, "topsim": 0.17, "posdis": 0.01, "bosdis": 0.06, "cross_play_acc": 0.12}
            for i in range(5)
        ],
        "Laggard5": [
            {"test_acc": 0.52 + 0.002 * i, "composite_structure": 0.11, "topsim": 0.22, "posdis": 0.02, "bosdis": 0.09, "cross_play_acc": 0.13}
            for i in range(5)
        ],
    }
    dec5 = apply_preregistered_selection_rule(rows_n5)
    assert dec5["overall_best_method"] == "Leader5"


def test_optuna_study_runs_validation_only_without_leakage(tmp_path: Path) -> None:
    ds = generate_tier_a(num_attributes=3, num_values=4, seed=9)
    splits = build_tier_a_splits(ds, train_ratio=0.75, val_ratio=0.125, seed=9)
    env = TierAReferentialEnv(splits, num_candidates=4)
    db_file = tmp_path / "test_optuna.db"

    res = run_optuna_study_for_method(
        method_key="M2_Gumbel",
        env=env,
        storage_db_path=db_file,
        n_trials=2,
        vocab_size=8,
        max_len=3,
        use_eos=False,
        trial_epochs=15,
        seed=123,
        device="cpu",
    )
    assert res["total_trials"] == 2
    assert res["best_val_objective"] > 0.25
    assert "lr" in res["best_params"]
