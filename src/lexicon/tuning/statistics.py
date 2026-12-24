"""Bootstrap CIs, Interquartile Mean (IQM), paired Wilcoxon-Holm tests, and pre-registered selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import trim_mean, wilcoxon
from statsmodels.stats.multitest import multipletests


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    n_boot: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean, std, IQM, and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty array.")
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    iqm_val = interquartile_mean(arr)

    if arr.size == 1:
        return {
            "mean": mean_val,
            "iqm": iqm_val,
            "std": 0.0,
            "ci_low": mean_val,
            "ci_high": mean_val,
        }

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[boot_indices].mean(axis=1)
    alpha = 1.0 - ci_level
    lo, hi = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean": mean_val,
        "iqm": iqm_val,
        "std": std_val,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def interquartile_mean(values: list[float] | np.ndarray) -> float:
    """Compute Interquartile Mean (25% trimmed mean per Agarwal et al., 2021)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 4:
        return float(np.mean(arr))
    return float(trim_mean(arr, proportiontocut=0.25))


def paired_wilcoxon_holm(
    scores_by_method: dict[str, list[float] | np.ndarray],
    reference_method: str | None = None,
) -> list[dict[str, Any]]:
    """Run paired two-sided Wilcoxon signed-rank tests against `reference_method` with Holm correction."""
    if not scores_by_method:
        return []

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in scores_by_method.items()}
    if reference_method is None:
        reference_method = max(arrays, key=lambda m: float(np.mean(arrays[m])))

    ref_scores = arrays[reference_method]
    others = [m for m in arrays if m != reference_method]
    if not others:
        return []

    raw_pvals: list[float] = []
    diffs_list: list[float] = []
    stats_list: list[float] = []

    for m in others:
        cand = arrays[m]
        if cand.shape != ref_scores.shape:
            raise ValueError(
                f"Matched-seed paired test requires equal lengths; {reference_method}={len(ref_scores)} vs {m}={len(cand)}"
            )
        diff = ref_scores - cand
        diffs_list.append(float(np.mean(diff)))
        if np.allclose(diff, 0.0):
            stats_list.append(0.0)
            raw_pvals.append(1.0)
        else:
            res = wilcoxon(ref_scores, cand, zero_method="zsplit", alternative="two-sided")
            stats_list.append(float(res.statistic))
            raw_pvals.append(float(res.pvalue))

    reject, pvals_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")

    records: list[dict[str, Any]] = []
    for idx, m in enumerate(others):
        records.append(
            {
                "reference_method": reference_method,
                "compared_method": m,
                "mean_diff_ref_minus_comp": round(diffs_list[idx], 4),
                "wilcoxon_statistic": round(stats_list[idx], 4),
                "p_value_raw": round(raw_pvals[idx], 6),
                "p_value_holm": round(float(pvals_holm[idx]), 6),
                "significant_at_0_05": bool(reject[idx]),
            }
        )
    return records


def apply_preregistered_selection_rule(
    method_seed_rows: dict[str, list[dict[str, Any]]],
    primary_metric: str = "test_acc",
    tie_margin: float = 0.01,
) -> dict[str, Any]:
    """Apply the pre-registered model selection rule from `docs/decisions.md` Section 2.

    1. Primary criterion: highest mean held-out compositional accuracy (`primary_metric`).
    2. Statistical tie window: methods within `tie_margin` (1.0 percentage point) OR with paired
       Wilcoxon-Holm p >= 0.05 against the raw-accuracy leader enter the tie-break pool.
    3. First tie-breaker: highest mean `composite_structure` = (TopSim + PosDis + BosDis) / 3.
    4. Second tie-breaker: highest mean `cross_play_acc`.
    """
    primary_scores = {
        m: [float(r[primary_metric]) for r in rows]
        for m, rows in method_seed_rows.items()
    }
    raw_leader = max(primary_scores, key=lambda m: float(np.mean(primary_scores[m])))
    leader_mean = float(np.mean(primary_scores[raw_leader]))

    paired = paired_wilcoxon_holm(primary_scores, reference_method=raw_leader)
    pval_by_method = {rec["compared_method"]: rec["p_value_holm"] for rec in paired}

    summaries: dict[str, dict[str, Any]] = {}
    for m, rows in method_seed_rows.items():
        acc_stats = bootstrap_mean_ci([float(r[primary_metric]) for r in rows])
        struct_mean = float(np.mean([float(r["composite_structure"]) for r in rows]))
        topsim_mean = float(np.mean([float(r["topsim"]) for r in rows]))
        posdis_mean = float(np.mean([float(r["posdis"]) for r in rows]))
        bosdis_mean = float(np.mean([float(r["bosdis"]) for r in rows]))
        cp_mean = float(np.mean([float(r["cross_play_acc"]) for r in rows]))
        summaries[m] = {
            "primary_mean": round(acc_stats["mean"], 4),
            "primary_iqm": round(acc_stats["iqm"], 4),
            "primary_ci95": [round(acc_stats["ci_low"], 4), round(acc_stats["ci_high"], 4)],
            "composite_structure_mean": round(struct_mean, 4),
            "topsim_mean": round(topsim_mean, 4),
            "posdis_mean": round(posdis_mean, 4),
            "bosdis_mean": round(bosdis_mean, 4),
            "cross_play_mean": round(cp_mean, 4),
        }

    n_seeds = len(primary_scores[raw_leader])
    leader_ci_low = summaries[raw_leader]["primary_ci95"][0]
    tied_pool: list[str] = [raw_leader]
    for m in method_seed_rows:
        if m == raw_leader:
            continue
        gap = leader_mean - summaries[m]["primary_mean"]
        p_holm = pval_by_method.get(m, 0.0)
        cand_ci_high = summaries[m]["primary_ci95"][1]
        # Note: for N < 6 paired seeds (e.g. N=5), two-sided Wilcoxon has p_min = 2 / 2^5 = 0.0625 > 0.05
        # even under 5/5 unanimous dominance (W=0); use 95% bootstrap CI overlap when N < 6.
        statistically_indistinguishable = (
            (p_holm >= 0.05) if n_seeds >= 6 else (cand_ci_high >= leader_ci_low)
        )
        if gap < tie_margin or statistically_indistinguishable:
            tied_pool.append(m)

    overall_winner = max(
        tied_pool,
        key=lambda m: (
            summaries[m]["composite_structure_mean"],
            summaries[m]["cross_play_mean"],
            summaries[m]["primary_mean"],
        ),
    )
    best_compositionality = max(
        summaries,
        key=lambda m: (summaries[m]["composite_structure_mean"], summaries[m]["topsim_mean"]),
    )
    best_interoperability = max(
        summaries,
        key=lambda m: (summaries[m]["cross_play_mean"], summaries[m]["primary_mean"]),
    )

    return {
        "raw_accuracy_leader": raw_leader,
        "statistically_tied_pool": tied_pool,
        "overall_best_method": overall_winner,
        "best_for_compositionality": best_compositionality,
        "best_for_interoperability": best_interoperability,
        "paired_wilcoxon_holm": paired,
        "method_summaries": summaries,
    }
