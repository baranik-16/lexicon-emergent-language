# Emergent Language Analysis & Symbol Interpretability (`language_analysis.md`)

This report dissects *what* the invented discrete languages encode across our selected Tier A and Tier B runs, generated directly from [`results/analysis/interpretability_summary.json`](../results/analysis/interpretability_summary.json).

---

## 1. How Much Structure Is Explained by Simple Compositional Templates?

We fit two strictly out-of-sample compositional models on the 80% `train` language table and evaluate how accurately they predict the speaker's discrete tokens on the 10% held-out `test` combinations (chance = `1/16 = 0.0625`):
1. **1-Factor Slot Grammar:** Each position $j$ predicts tokens from a single attribute $f^*(j)$.
2. **Additive Multi-Factor Template:** Multinomial logistic regression over one-hot marginal attributes $\sum_f W_{j,f}[a_f]$ with **zero conjunctive interaction terms**.

| Method | 1-Factor Slot Token Acc | Additive Template Token Acc | Additive Exact Message Match | Additive Entropy Explained ($R^2$) |
| :--- | :---: | :---: | :---: | :---: |
| `M1_REINFORCE` | `0.2402` | **`0.4535`** | `0.0342` | **`0.4239`** |
| `M2_Gumbel` | `0.1852` | **`0.4095`** | `0.0073` | **`0.4215`** |
| `M5_Pop_N4_Reset` | `0.2078` | **`0.4322`** | `0.0098` | **`0.4375`** |
| `M6_IteratedLearning` | `0.2818` | **`0.4731`** | `0.0367` | **`0.4836`** |
| `M6_IL_REINFORCE_B192` | `0.3551` | **`0.5422`** | `0.0538` | **`0.4804`** |

---

## 2. Homonym Semantic Locality & Stochastic Synonymy

When two distinct objects map to the exact same discrete message (a **homonym**), is it an unstructured collision or local semantic compression? We compare the mean meaning-space Hamming distance inside homonym buckets against random object pairs (`~3.50` differing attributes out of 4):

| Method | Distinct Messages (of 4,096) | Homonym Buckets | Mean Homonym Hamming Dist | Random Pair Dist | Locality Ratio | Stochastic Synonymy ($K=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_REINFORCE` | `2127` | `855` | **`2.645`** | `3.501` | `0.756` | `6.874` |
| `M2_Gumbel` | `3283` | `617` | **`2.077`** | `3.501` | `0.593` | `7.273` |
| `M5_Pop_N4_Reset` | `3067` | `756` | **`2.418`** | `3.501` | `0.691` | `7.339` |
| `M6_IteratedLearning` | `3030` | `688` | **`2.071`** | `3.501` | `0.592` | `6.227` |
| `M6_IL_REINFORCE_B192` | `1803` | `896` | **`2.071`** | `3.501` | `0.592` | `4.027` |

---

## 3. Cross-Seed Structural Alignment (RSA & Hungarian Relabelling)

| Method | Raw Cross-Seed Token Match | Hungarian 1-to-1 Symbol Relabelled Match | Message-Space RSA (Spearman $\rho$) |
| :--- | :---: | :---: | :---: |
| `M2_Gumbel` | `0.0650` | `0.1067` | **`0.0365`** |
| `M6_IteratedLearning` | `0.0684` | `0.1159` | **`0.0538`** |

---

## 4. Featured Symbol Lexicon (`M6_IteratedLearning`, Top Active Symbols)

| Symbol | Glyph | Usage Freq | Peak Pos | Top Tracked Attribute=Value | MI (bits) | Precision | Lift |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `3` | ▲ | `0.264` | `Pos 0` | `pattern=dotted` | **`0.4885`** | `0.437` | `3.50x` |
| `9` | ✦ | `0.163` | `Pos 1` | `size=tiny` | **`0.4564`** | `0.689` | `5.51x` |
| `13` | ✧ | `0.163` | `Pos 2` | `shape=triangle` | **`0.4126`** | `0.554` | `4.43x` |
| `1` | ◆ | `0.109` | `Pos 1` | `size=tall` | **`0.3106`** | `0.821` | `6.57x` |
| `4` | ■ | `0.163` | `Pos 1` | `shape=star` | **`0.2509`** | `0.632` | `5.05x` |
| `2` | ● | `0.264` | `Pos 3` | `pattern=striped` | **`0.2180`** | `0.370` | `2.96x` |
| `5` | ★ | `0.317` | `Pos 0` | `pattern=hatched` | **`0.2178`** | `0.297` | `2.38x` |
| `8` | ⬡ | `0.151` | `Pos 0` | `size=compact` | **`0.2082`** | `0.622` | `4.98x` |
| `12` | ⬢ | `0.225` | `Pos 3` | `pattern=solid` | **`0.2050`** | `0.446` | `3.57x` |
| `15` | ⊗ | `0.132` | `Pos 0` | `shape=circle` | **`0.2045`** | `0.657` | `5.26x` |
| `7` | ▼ | `0.272` | `Pos 3` | `shape=diamond` | **`0.1936`** | `0.338` | `2.70x` |
| `14` | ⊕ | `0.202` | `Pos 0` | `pattern=checkered` | **`0.1853`** | `0.352` | `2.82x` |

---

## 5. Featured Real-Image Bird Lexicon (`Tier B CUB-200-2011 M6`, Top Active Symbols)

| Symbol | Glyph | Species Freq | Peak Pos | Top Ornithological Trait | MI (bits) | Precision | Lift |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `4` | ■ | `0.185` | `Pos 2` | `breast_color=yellow` | **`0.2764`** | `0.540` | `3.86x` |
| `5` | ★ | `0.110` | `Pos 1` | `bill_shape=hooked_seabird` | **`0.2480`** | `0.500` | `6.25x` |
| `12` | ⬢ | `0.165` | `Pos 1` | `throat_color=black` | **`0.2268`** | `0.636` | `2.89x` |
| `16` | ⟐ | `0.175` | `Pos 3` | `breast_color=yellow` | **`0.1860`** | `0.543` | `3.88x` |
| `1` | ◆ | `0.165` | `Pos 3` | `back_pattern=striped` | **`0.1796`** | `0.636` | `3.54x` |
| `9` | ✦ | `0.185` | `Pos 2` | `bill_shape=all-purpose` | **`0.1623`** | `0.405` | `0.85x` |
| `14` | ⊕ | `0.130` | `Pos 2` | `breast_pattern=striped` | **`0.1555`** | `0.462` | `4.40x` |
| `2` | ● | `0.145` | `Pos 3` | `bill_shape=dagger` | **`0.1372`** | `0.310` | `2.96x` |
| `6` | ◈ | `0.085` | `Pos 2` | `bill_shape=hooked_seabird` | **`0.1343`** | `0.412` | `5.15x` |
| `7` | ▼ | `0.100` | `Pos 3` | `bill_shape=all-purpose` | **`0.1206`** | `0.400` | `0.84x` |

---

## 6. Zipf Rank–Frequency & Brevity Diagnostics

| Method | Zipf Slope $s$ | Log-Log $R^2$ | Length–Frequency Spearman | Mean Content Length | Active Vocab Usage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1_REINFORCE` | `0.4642` | `0.8378` | `-0.1163` | `3.798` | `1.0000` |
| `M2_Gumbel` | `0.1719` | `0.9747` | `-0.0780` | `3.861` | `1.0000` |
| `M5_Pop_N4_Reset` | `0.2113` | `0.8277` | `-0.0457` | `3.894` | `1.0000` |
| `M6_IteratedLearning` | `0.4134` | `0.7876` | `-0.1159` | `3.813` | `1.0000` |
| `M6_IL_REINFORCE_B192` | `0.4920` | `0.8515` | `0.0000` | `4.000` | `0.7333` |
