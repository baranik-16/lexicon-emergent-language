# Pre-Registered Model Selection & Statistical Leaderboard (`model_selection.md`)

This report applies the **pre-registered selection hierarchy** documented in [`docs/decisions.md`](../docs/decisions.md) *prior* to experimentation. All Optuna TPE hyperparameter studies (`30` trials per method with MedianPruner) optimised **validation accuracy only** (`val` split, with `-0.05` degenerate-vocabulary penalty below 15% symbol usage), never referencing compositional test combinations or unseen test species.

---

## 1. Executive Selection Verdict

- **Overall Best Method — Symbolic Compositional Referential Game (Tier A, 10 Seeds):** **`M6_IteratedLearning`**
  - *Raw Held-Out Accuracy Leader:* `gumbel` (`0.9928`, 95% CI `[0.9918, 0.9938]`)
  - *Statistically Tied Top Pool ($\Delta < 1.0\%$ or non-significant paired test):* `['gumbel', 'M5_Pop_N4_Reset', 'M6_IteratedLearning']`
  - *Best for Compositional Structure (Tier A):* **`M6_IteratedLearning`** (`Composite = 0.2189`, `TopSim = 0.2907`)
  - *Best for Social Interoperability (Tier A):* **`M5_Pop_N4_Reset`** (`Cross-Play = 0.9865`)
- **Overall Best Method — Real Photographs Unseen Bird Species (Tier B CUB-200-2011, 5 Seeds):** **`M6_Iterated_B280`** (`Unseen Species Acc = 0.6918`, 95% CI `[0.687, 0.6987]`)
  - *Best for Social Interoperability (Tier B):* **`M5_Pop_N4_Reset`** (`Cross-Play = 0.6045`)
- **Best Multi-Agent Spatial Navigation Method (Game 2, 5 Seeds):** **`M3_MAPPO_1W`** (1-Walker) and **`M4_TarMAC_2W`** (`98.89%` success, `TopSim = 0.4871` on multi-walker targeted comms).

---

## 2. Validation-Only Optuna TPE Study Winners (30 Trials / Method)

| Method | Trials (Complete / Pruned) | Best Validation Objective | Selected Hyperparameters |
| :--- | :---: | :---: | :--- |
| `M1_REINFORCE` | `30 (12 / 18)` | `0.9684` | `lr=0.0007`, `hidden_dim=256`, `speaker_entropy_coef=0.03451`, `listener_entropy_coef=0.00109`, `length_penalty=0.00742` |
| `M2_Gumbel` | `30 (13 / 17)` | `0.9971` | `lr=0.00066`, `hidden_dim=256`, `speaker_entropy_coef=0.01694`, `listener_entropy_coef=0.00119`, `length_penalty=0.00768`, `gumbel_tau_start=1.38906`, `gumbel_tau_end=0.89274` |
| `M5_Pop_N4_Reset` | `30 (30 / 0)` | `0.9828` | `lr=0.00089`, `hidden_dim=192`, `speaker_entropy_coef=0.01913`, `reset_interval_epochs=12`, `gumbel_tau_end=0.90591` |
| `M6_IteratedLearning` | `30 (30 / 0)` | `0.9917` | `bottleneck_size=320`, `hidden_dim=192`, `speaker_interaction_lr=0.00103`, `listener_interaction_lr=0.00177`, `imitation_steps=260` |

---

## 3. Unified Final Leaderboard (Mean, IQM & 95% Bootstrap CIs)

| Benchmark | Method | Seeds | Held-Out Acc Mean | IQM | 95% Bootstrap CI | TopSim | PosDis | BosDis | Cross-Play |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TierA_Symbolic` | `reinforce` | `10` | **`0.9726`** | `0.9729` | `[0.9689, 0.9759]` | `0.1849` | `0.0406` | `0.0748` | `0.1203` |
| `TierA_Symbolic` | `gumbel` | `10` | **`0.9928`** | `0.9930` | `[0.9918, 0.9938]` | `0.2144` | `0.0189` | `0.1126` | `0.1221` |
| `TierA_Symbolic` | `M5_Pop_N4_Reset` | `10` | **`0.9864`** | `0.9865` | `[0.9852, 0.9874]` | `0.2192` | `0.0309` | `0.1404` | `0.9865` |
| `TierA_Symbolic` | `M6_IteratedLearning` | `10` | **`0.9835`** | `0.9841` | `[0.9806, 0.9863]` | `0.2907` | `0.0583` | `0.3079` | `0.1229` |
| `TierA_Symbolic` | `M6_IL_REINFORCE_B192` | `10` | **`0.9630`** | `0.9640` | `[0.9587, 0.9663]` | `0.2658` | `0.0411` | `0.2470` | `0.1238` |
| `TierB_CUB200` | `M1_REINFORCE` | `5` | **`0.5314`** | `0.5530` | `[0.4508, 0.5918]` | `0.2206` | `0.0238` | `0.0830` | `0.1283` |
| `TierB_CUB200` | `M2_Gumbel` | `5` | **`0.6290`** | `0.6300` | `[0.6187, 0.6392]` | `0.1797` | `0.0097` | `0.0538` | `0.1463` |
| `TierB_CUB200` | `M5_Pop_N4_Reset` | `5` | **`0.6038`** | `0.6038` | `[0.5983, 0.6093]` | `0.1813` | `0.0192` | `0.0631` | `0.6045` |
| `TierB_CUB200` | `M6_Iterated_B280` | `5` | **`0.6918`** | `0.6893` | `[0.6870, 0.6987]` | `0.1661` | `0.0141` | `0.0697` | `0.1185` |
| `Game2_Gridworld` | `M3_IPPO_1W` | `5` | **`1.0000`** | `1.0000` | `[1.0000, 1.0000]` | `0.5802` | `0.5433` | `0.4154` | `0.8594` |
| `Game2_Gridworld` | `M3_MAPPO_1W` | `5` | **`0.9976`** | `0.9987` | `[0.9949, 0.9996]` | `0.5860` | `0.5617` | `0.4127` | `0.8472` |
| `Game2_Gridworld` | `M3_MAPPO_1W_InitialComm` | `5` | **`0.9812`** | `0.9948` | `[0.9504, 0.9996]` | `0.6032` | `0.7730` | `0.6784` | `0.7176` |
| `Game2_Gridworld` | `M3_MAPPO_1W_ShapedAblation` | `5` | **`1.0000`** | `1.0000` | `[1.0000, 1.0000]` | `0.5548` | `0.4887` | `0.3677` | `0.8578` |
| `Game2_Gridworld` | `MAPPO_2W_Untargeted` | `5` | **`0.9924`** | `0.9915` | `[0.9896, 0.9959]` | `0.4530` | `0.1223` | `0.1507` | `0.7726` |
| `Game2_Gridworld` | `M4_TarMAC_2W` | `5` | **`0.9889`** | `0.9906` | `[0.9807, 0.9957]` | `0.4871` | `0.2537` | `0.2786` | `0.7603` |
| `Game2_Gridworld` | `M4_TarMAC_3W` | `5` | **`0.8003`** | `0.8238` | `[0.7036, 0.8771]` | `0.3749` | `0.1205` | `0.1314` | `0.5752` |

---

## 4. Paired Wilcoxon Signed-Rank Tests (Holm-Bonferroni Corrected)

### Tier A (10 Matched Seeds vs Accuracy Leader)
| Reference | Compared Method | Mean $\Delta$ | Wilcoxon Stat | Raw $p$ | Holm-Adjusted $p$ | Significant ($\alpha=0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gumbel` | `reinforce` | `+0.0202` | `0.0` | `0.00195` | `0.00781` | `True` |
| `gumbel` | `M5_Pop_N4_Reset` | `+0.0065` | `0.0` | `0.00195` | `0.00781` | `True` |
| `gumbel` | `M6_IteratedLearning` | `+0.0093` | `0.0` | `0.00195` | `0.00781` | `True` |
| `gumbel` | `M6_IL_REINFORCE_B192` | `+0.0299` | `0.0` | `0.00195` | `0.00781` | `True` |

### Tier B CUB-200-2011 (5 Matched Seeds vs Accuracy Leader)
> *Statistical Note:* For $N=5$ paired seeds, the minimum attainable two-sided Wilcoxon signed-rank raw $p$-value under unanimous $5/5$ seed dominance ($W=0$) is $2/2^5 = 0.0625$; non-overlapping 95% bootstrap CIs confirm clear separation where $W=0$.

| Reference | Compared Method | Mean $\Delta$ | Wilcoxon Stat | Raw $p$ | Holm-Adjusted $p$ | Significant ($\alpha=0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `M6_Iterated_B280` | `M1_REINFORCE` | `+0.1604` | `0.0` | `0.06250` | `0.18750` | `False` |
| `M6_Iterated_B280` | `M2_Gumbel` | `+0.0628` | `0.0` | `0.06250` | `0.18750` | `False` |
| `M6_Iterated_B280` | `M5_Pop_N4_Reset` | `+0.0879` | `0.0` | `0.06250` | `0.18750` | `False` |
