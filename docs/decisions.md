# Architectural & Pre-Registered Scientific Decisions (`decisions.md`)

This document records all pre-registered experimental rules, split policies, statistical procedures, and technical decisions for **LEXICON** *before* any model training or hyperparameter tuning takes place.

---

## 1. Pre-Registered Data Split Policy (Zero Test Leakage)

### 1.1 Tier A — Procedural Factor-Value Objects
- **Default Meaning Space:** $F = 4$ attributes (factors), each taking $V_{\text{val}} = 8$ discrete values, yielding $8^4 = 4{,}096$ unique objects represented as concatenated one-hot vectors of dimension $4 \times 8 = 32$. Ground-truth meaning distance is exact factor-level Hamming distance $d_H(x, x') \in \{0, 1, 2, 3, 4\}$.
- **Primary Compositional Split (`compositional`):**
  - **80% Train ($3{,}276$ combinations):** Used for gradient updates and episode sampling (both targets and distractors during training are drawn strictly from Train). We verify programmatically that every individual factor-value $(f, v)$ appears in Train so zero-shot combination generalisation is well-posed.
  - **10% Validation ($410$ combinations):** Used *exclusively* for early stopping, learning-curve monitoring, and Optuna TPE hyperparameter selection. Distractors during validation evaluation are drawn from Train $\cup$ Validation (excluding target) or within-split candidates as specified cleanly in config, never touching Test.
  - **10% Compositional Test ($410$ combinations):** Held-out attribute-value tuples **never seen during training or hyperparameter tuning**. Evaluated only once configurations are locked.
- **Hard Subspace Split (`hard_pairs`):**
  - Holds out a designated set of attribute-value *pairs* on the first two factors — specifically pairs $(a_0 = v, a_1 = v)$ for $v \in \{0, \dots, V_{\text{val}}-1\}$ — into the hard compositional test set, while ensuring every marginal value $a_0 = v$ and $a_1 = v$ still occurs frequently with other partner values in Train. This tests systematic recombination under structured subspace hold-out (cf. Schott et al., 2022; Lazaridou & Baroni, 2020).

### 1.2 Tier B — Real Photographs (CUB-200-2011)
- **Disjoint Species Split (`200` classes total, seeded with `split_seed = 2026`):**
  - **140 Train species** (~8,250 images)
  - **30 Validation species** (~1,770 images) — used *only* for early stopping and validation model selection.
  - **30 Unseen Test species** (~1,770 images) — completely unseen bird species at test time; evaluates whether the emergent visual-attribute protocol generalises zero-shot to novel biological categories.
- **Derived Approximate Ground-Truth Factors:**
  - Selected deterministically from the 28 named attribute groups in CUB-200-2011 by filtering to groups with moderate cardinality ($4 \le |\mathcal{G}| \le 15$) and ranking by mean peak class-level attribute certainty (`class_attribute_labels_continuous.txt`) to select 7 diverse morphological/chromatic axes.
  - Because birds within a species vary by sex, plumage, pose, and lighting, this class-level factor vector is an *approximate* ground truth; within-class image consistency is audited and reported explicitly in Phase 1 and Phase 7.

---

## 2. Pre-Registered "Best Method" Selection Rule

To prevent post-hoc cherry-picking across multiple accuracy and compositionality metrics, we pre-register the following hierarchy prior to running experiments:

1. **Tuning Objective (Validation Only):**
   - Hyperparameter tuning via Optuna (seeded TPE sampler + MedianPruner, 30 trials per method on Tier A) maximises **Validation Accuracy** (with a small penalty $-0.05 \cdot \mathbb{I}[\text{vocab\_usage} < 0.15]$ only to break degenerate constant-symbol ties during failed trials, never referencing test data or test structure metrics).
2. **Primary Overall Winner Criterion (Locked Multi-Seed Evaluation):**
   - Highest mean **Held-Out Compositional Test Accuracy** (`test_acc` on unseen combinations for Tier A; unseen species accuracy for Tier B) across matched random seeds (`10` seeds for Tier A, `5` seeds for Tier B, `5` seeds for Game 2), accompanied by 95%percentile/BCa bootstrap confidence intervals ($10{,}000$ resamples) and Interquartile Mean (IQM).
3. **Statistical Tie-Breaking Rule:**
   - If two or more methods are within $1.0$ percentage point in mean held-out test accuracy **or** their paired two-sided Wilcoxon signed-rank test (after Holm-Bonferroni multiple-comparison correction across matched seeds) yields $p \ge 0.05$:
     1. **First Tie-Breaker:** Composite Compositional Structure Score $S_{\text{struct}} = \frac{1}{3}(\text{TopSim} + \text{PosDis} + \text{BosDis})$ evaluated on the full meaning table.
     2. **Second Tie-Breaker:** Mean off-diagonal **Cross-Play Interoperability Accuracy** across independent seeds/agents.
4. **Category Leaders Reported Alongside Overall Winner:**
   - Because high communicative accuracy in emergent communication often diverges from human-like compositionality (Chaabouni et al., 2020; Rita et al., 2022), `reports/model_selection.md` will explicitly name:
     - **Overall Best Method** (by the pre-registered primary rule above)
     - **Best Method for Compositional Structure** (highest $S_{\text{struct}}$ / `posdis` / `topsim`)
     - **Best Method for Interoperability** (highest cross-play accuracy)
     - **Best Method for Navigation MARL (Game 2)** (highest episodic return & largest positive channel-ablation delta).

---

## 3. Environment & Engineering Decisions

- **Python Runtime:** The host Windows workstation provides `Python 3.12.10` (`cpython-3.12.10-windows-x86_64`) and an `NVIDIA GeForce RTX 4050 Laptop GPU`. `pyproject.toml` targets `>=3.11` (`ruff` `target-version = "py311"`) so the codebase is compatible with both Python 3.11 and 3.12+. Dependencies are pinned in `requirements.txt`.
- **Dataset Licensing & Privacy Guardrail:** Raw CUB-200-2011 photographs (`data/raw/`) and cached embeddings (`data/processed/`) are strictly git-ignored. Committed `/artifacts` and `docs/screenshots/` use semantic attribute cards and species names only — never raw dataset photographs.
- **Channel Discreteness:** Even for differentiable training methods (M2 Gumbel-Softmax, M4 TarMAC discrete-key variant), **all validation and test evaluations enforce strictly discrete greedy/sampled integer tokens** ($m \in \{0, \dots, V-1\}^L$) with zero continuous leakage across the channel.
