# LEXICON: Emergent Communication, Compositional Structure, and Social Interoperability in Multi-Agent Reinforcement Learning

**Technical Research Report (`reports/REPORT.md`)**

---

## Abstract

We investigate whether cooperative neural agents communicating across a discrete symbol bottleneck invent structured, compositional, and mutually intelligible languages — and which reinforcement learning, architectural, social, and cultural pressures govern that emergence. Implementing six learning paradigms strictly from scratch in PyTorch (`REINFORCE + baseline`, `Gumbel-Softmax ST`, `MAPPO/IPPO`, `TarMAC` discrete targeted attention, `Population Training` with partner resets, and `Neural Iterated Learning`) alongside four sanity baselines, we conduct **311 controlled training runs** and **120 validation-only Optuna TPE trials** across three benchmarks: a procedural 4-factor symbolic referential game (`Tier A`, `4,096` objects), a real-photograph zero-shot bird species referential game (`Tier B`, `CUB-200-2011`, `11,788` images across `140/30/30` disjoint species), and a multi-walker spatial `Guide-and-Navigate` gridworld (`Game 2`).

Under our pre-registered zero-leakage selection protocol, **Neural Iterated Learning (`M6`)** emerges as the overall best method on both symbolic (`98.35%` held-out test accuracy `[98.06%, 98.63%]`, `TopSim = 0.2907`, `BosDis = 0.3079` — nearly `3×` standard Gumbel-Softmax) and real-image unseen-species benchmarks (`69.18%` `[68.70%, 69.87%]`, reaching `91.7%` of the continuous ResNet-50 supervised ceiling). Conversely, isolated two-agent pairs universally collapse into mutually unintelligible private dialects (`12.0%–12.3%` stranger cross-play), a failure resolved only by community population pairing (`M5`, `98.65%` Tier A / `60.45%` CUB-200 cross-play). Out-of-sample additive template analysis explains why high-accuracy neural codes score low on strict positional disentanglement (`PosDis < 0.06`): autoregressive GRU speakers converge to **hierarchical prefix-tree codes** where Position 0 cleanly partitions a primary attribute (`85.7%–90.0%` entropy explained) while subsequent slots branch contextually.

---

## 1. Introduction & Related Work

Emergent communication studies how decentralised agents invent discrete signalling conventions purely from shared task reward (Lazaridou et al., 2017; Havrylov & Titov, 2017; Lazaridou & Baroni, 2020). Early work established that discrete channels solved with score-function estimators (`REINFORCE`, Williams, 1992) or continuous relaxations (`Gumbel-Softmax`, Jang et al., 2017; Maddison et al., 2017) generalise well to unseen combinations, yet Chaabouni et al. (2020) demonstrated that generalisation does *not* require human-like positional disentanglement. Subsequent research proposed three structural pressures:

1. **Cultural transmission bottlenecks (`Neural Iterated Learning`):** Inspired by iterated learning in cognitive science (Brighton & Kirby, 2006; Kirby et al., 2014), Ren et al. (2020) showed that forcing naive student generations to imitate teacher speakers from a small data bottleneck filters out arbitrary holistic mappings in favour of compressible compositional regularities.
2. **Social populations & ease-of-teaching resets:** Training $N \times N$ speaker–listener communities with random partner matching and periodic agent resets pressures languages toward stranger interoperability and learnability (Li & Bowling, 2019; Chaabouni et al., 2022).
3. **Embodied sequential MARL & targeted attention:** In multi-agent navigation where communication directly shapes action trajectories, centralised-critic PPO (`MAPPO`, Yu et al., 2022) paired with targeted signature-key attention (`TarMAC`, Das et al., 2019) enables selective coordination across multiple listeners.

**LEXICON** unifies all three threads under a single leak-free evaluation harness, paired with an interactive visual laboratory (`React + FastAPI`) that renders every symbol with an equal-luminance OKLCH colour and geometric glyph.

---

## 2. Environments, Data Audit, and Zero-Leakage Splits

All split policies and selection rules were pre-registered in [`docs/decisions.md`](../docs/decisions.md) before training.

### 2.1 Game 1 — Referential Game (Tier A Symbolic & Tier B Real Images)

- **Protocol:** Speaker observes target input $x^*$ and autoregressively emits discrete tokens $m = (s_0, \dots, s_{L-1}) \in \{0, \dots, V-1\}^L$ (with `<EOS>` masking after token `0`). Listener observes $m$ and $C=8$ candidate inputs $\{x_1, \dots, x_C\}$ and scores candidates via inner product between GRU message encoding and candidate projections. Shared reward decomposes cleanly into logged components: $r_{\text{total}} = \mathbb{I}[\hat{y} = y^*] - \lambda_{\text{len}} L_{\text{eff}}(m) + \beta_H H(\pi_S)$.
- **Tier A (Procedural Symbolic):** $F=4$ attributes (`shape`, `color`, `size`, `pattern`) $\times$ $V_{\text{val}}=8$ values $= 4{,}096$ objects (32-d one-hot). Primary split: `80%` train (`3,276`), `10%` validation (`410`), `10%` compositional test (`410`). A secondary `hard_pairs` split holds out all diagonal pairs $(a_0 = v, a_1 = v)$ to test structured subspace recombination.
- **Tier B (Real Photographs — `CUB-200-2011`):** Official `11,788` images across `200` bird species and `312` binary attributes in `28` named groups (Wah et al., 2011). Images are encoded via frozen `torchvision` `ResNet-50 (IMAGENET1K_V2)` into `(11788, 2048)` `float16` features (`0` NaNs). Species are partitioned strictly disjointly into **140 Train (`8,250` images) / 30 Validation (`1,767`) / 30 Unseen Test (`1,771`)**.
  - *Derived Approximate Factors:* Ranking attribute groups with $4 \le |\mathcal{G}| \le 15$ by mean peak certainty selected 7 morphological axes (`wing_pattern`, `bill_shape`, `breast_pattern`, `back_pattern`, `belly_pattern`, `throat_color`, `breast_color`), yielding `134/200` distinct factor tuples. Auditing photo-level consistency reveals **`60.61%`** mean agreement with the species-level dominant value — quantifying explicitly why CUB factors represent an *approximate* ground truth.

### 2.2 Game 2 — Guide-and-Navigate Multi-Agent Gridworld

In a vectorized $7\times 7$ gridworld containing 4 alcove landmarks (`crimson shrine`, `amber beacon`, `emerald obelisk`, `cobalt arch`) and 4 interior pillars, a stationary **Guide** observes each Walker's hidden target landmark and emits discrete tokens ($V=12$, $L=2$ for 1 walker, $L=4$ for 2 walkers, $L=6$ for 3 walkers). **Walkers** observe only their local position, landmark coordinates, and the Guide's discrete message (modulated via FiLM gating; Perez et al., 2018), never seeing goal IDs. Rewards combine `+1.0` goal arrival, `-0.02` per-step penalty, and `-0.45` wrong-landmark penalty. Channel reliance is verified causally by zeroing or shuffling messages at evaluation time.

---

## 3. Methods (Implemented From Scratch in PyTorch)

1. **M1 — `REINFORCE` + Learned Value Baseline:** Policy-gradient updates for both discrete Speaker tokens and sampled Listener choices with separate MLP state baselines, advantage normalization, and separate speaker/listener entropy bonuses.
2. **M2 — `Gumbel-Softmax` Straight-Through:** Annealed temperature $\tau_{\text{start}} \to \tau_{\text{end}}$ during training with hard one-hot forward pass; strictly discrete argmax tokens at validation/test time.
3. **M3 — `MAPPO` & `IPPO` (Game 2):** Clipped PPO objective with Generalised Advantage Estimation (GAE, $\gamma=0.98, \lambda=0.95$). `MAPPO` feeds global joint state into a centralised value critic; `IPPO` trains decentralised per-agent critics. Guide output heads use orthogonal gain `1.8` symmetry breaking (Eccles et al., 2019).
4. **M4 — `TarMAC` Discrete Signature-Key Attention:** Guide emits discrete message symbols paired with learned signature keys; each Walker computes scaled dot-product query attention over incoming message slots to isolate its own goal instruction.
5. **M5 — Population Training + Periodic Partner Resets:** $N$ Speakers and $N$ Listeners ($N \in \{1,2,4,8\}$) are paired randomly every batch; in reset variants, one listener is re-initialised every 12 epochs and must rapidly acquire the community convention.
6. **M6 — Neural Iterated Learning:** Across $G \in \{6, 8\}$ generations, generation $k$'s naive student Speaker imitates generation $k-1$'s greedy messages on a training-only bottleneck of $B$ objects ($B \in \{64, 192, 280, 320, 512, 1500\}$) via cross-entropy before entering interactive fine-tuning (4-epoch listener warmup + joint interaction).

---

## 4. Experimental Protocol & Validation-Only Tuning

- **Sanity Baselines:** Random speaker, no-communication chance & best-prior listeners, discrete ground-truth oracle, and continuous ResNet-50 supervised upper bound (`results/baselines.csv`).
- **Optuna TPE Tuning:** Exactly `30` seeded trials per primary method (`120` trials total, MedianPruner) optimising validation accuracy only (with a `-0.05` penalty if vocabulary usage drops below `15%`). Compositional test combinations and unseen test species were never queried during tuning (`results/optuna_tuning_summary.json`).
- **Locked Multi-Seed Statistics:** `10` matched seeds on Tier A, `5` matched seeds on Tier B and Game 2. We report arithmetic mean, Interquartile Mean (`IQM`, Agarwal et al., 2021), `95%` bootstrap CIs (`10,000` resamples), and paired two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction.

---

## 5. Empirical Results

### 5.1 Sanity Baselines

| Benchmark | Chance / Blind Ceiling | Random Speaker | Discrete Factor Oracle | Continuous Supervised Upper Bound |
| :--- | :---: | :---: | :---: | :---: |
| Tier A (`compositional` & `hard_pairs`, $C=8$) | `12.73%` | `12.84%` | `100.00%` | `100.00%` |
| Tier B (`CUB-200` unseen species, $C=8$) | `11.78%` | `12.66%` | `48.06%` | `75.44%` |
| Game 2 (`7×7` Gridworld, 4 landmarks) | `25.29%` (blind nav) | `12.30%` (random walk) | `100.00%` (`+0.932` ret) | `100.00%` |

### 5.2 Locked Multi-Seed Leaderboards

Full statistical tables and paired tests reside in [`reports/model_selection.md`](model_selection.md) and [`results/leaderboard.csv`](../results/leaderboard.csv):

- **Tier A Symbolic (10 seeds):** `M2_Gumbel` achieves the highest raw accuracy (`99.28% [99.18%, 99.38%]`), closely followed within `< 1.0%` by `M5_Pop_N4_Reset` (`98.64%`, **`98.65%` community cross-play**) and **`M6_IteratedLearning`** (`98.35% [98.06%, 98.63%]`, **`TopSim = 0.2907`**, **`BosDis = 0.3079`**). `M1_REINFORCE` trails at `97.26%` (`p_Holm = 0.0078`). Applying our pre-registered tie-breaker selects **`M6_IteratedLearning`** as Overall Best & Compositionality Leader and **`M5_Pop_N4_Reset`** as Interoperability Leader.
- **Tier B Real Images CUB-200-2011 (5 seeds):** **`M6_Iterated_B280`** wins decisively on all 5/5 matched seeds with **`69.18% [68.70%, 69.87%]`** zero-shot accuracy on 30 completely unseen bird species (`+6.28%` over `M2_Gumbel` `62.90%`, `+8.80%` over `M5_Pop_N4_Reset` `60.38%`, `+16.04%` over `M1_REINFORCE` `53.14%`), recovering `91.7%` of the continuous ResNet-50 ceiling (`75.44%`) through a 4-symbol discrete bottleneck! Notably, **Visual Embedding TopSim** (`0.218–0.331`) consistently exceeds noisy **7-Factor TopSim** (`0.166–0.221`), proving that speakers ground tokens directly in visual similarity (e.g., `NMI(Pos 0; bill_shape) = 0.5316`, `breast_color=yellow` `3.86×` lift, `bill_shape=hooked_seabird` `6.25×` lift).
- **Game 2 Gridworld MARL (5 seeds):** 1-Walker `M3_IPPO` (`100.0%`) and `M3_MAPPO` (`99.76%`) both depend causally on the discrete channel (collapsing to `14.06%–15.04%` under shuffled messages). Restricting communication to the initial step only (`M3_MAPPO_1W_InitialComm`) yields the cleanest compositional protocol in the entire study (**`TopSim = 0.6032`**, **`PosDis = 0.7730`**, **`BosDis = 0.6784`** at `98.12%` success). With 2 Walkers, `M4_TarMAC_2W` (`98.89%`) more than doubles `PosDis` (`0.2537 vs 0.1223`) and `BosDis` (`0.2786 vs 0.1507`) over untargeted `MAPPO_2W`, while 3-Walker `M4_TarMAC_3W` reaches `80.03%` (`+57.5%` communication gain).

---

## 6. Controlled 9-Axis Ablations (`results/ablations/`)

1. **Vocabulary Size ($V \in \{4, 8, 16, 32, 64\}$):** Severe bottleneck ($V=4$) collapses accuracy (`44.94%`) while forcing high per-slot disentanglement (`PosDis = 0.241`); expanding to $V=64$ raises accuracy (`99.10%`) while depressing `TopSim` from `0.211` ($V=8$) down to `0.147` as holistic memorisation becomes cheap.
2. **Message Length ($L \in \{1, 2, 3, 4, 6\}$):** Accuracy rises steeply from `66.40%` ($L=1$) to `98.22%` ($L=4$), saturating at $L=6$ (`98.76%`) while `TopSim` peaks at $L=4$ (`0.205`).
3. **Iterated Bottleneck ($B \in \{64, 192, 512, 1500\}$):** Confirms Kirby's classic **inverted-U transmission curve** — $B=64$ causes expressivity collapse (`test_acc` drops), $B=1500$ lets arbitrary exceptions survive (`TopSim = 0.217`), while intermediate bottlenecks ($B=192\text{–}320$) maximise both compositionality (`TopSim 0.279–0.291`) and zero-shot generalisation.
4. **Population Size ($N \in \{1, 2, 4, 8\}$) & Partner Resets:** Moving from $N=1$ to $N=2$ jumps within-community stranger cross-play from `12.24%` to `97.46%` (peaking at `98.11%` for $N=4$), while cross-community comprehension between independent societies stays at chance (`12.2%–13.1%`). Periodic listener resets further boost `TopSim` (`0.226` Gumbel) and `PosDis` (`0.159` REINFORCE).
5. **Distractors ($C$), Hidden Capacity ($H$), World Complexity ($F \times V_{\text{val}}$), and Entropy ($\beta_H$):** Higher distractor pressure ($C$) and moderate entropy regularisation ($\beta_H \approx 0.015\text{–}0.035$) prevent early mode collapse without degrading listener discrimination.

---

## 7. Language Interpretability & Metric Disagreements

Detailed in [`reports/language_analysis.md`](language_analysis.md):

- **Prefix-Tree Compositional Templates:** Fitting strictly out-of-sample additive multinomial models (zero pairwise interaction terms) on `train` predicts held-out `test` tokens at **`47.31%` (`M6`)** and **`54.22%` (`M6_IL_REINFORCE`)** — `~8×` random symbol chance (`6.25%`) — explaining **`48.36%`** of total token entropy and **`85.7%–90.0%` at Position 0**. Position 0 acts as a clean root split while Positions 1–3 encode conditioned branches.
- **Homonym Semantic Locality:** Colliding homonym messages group nearby meanings (`Hamming = 2.071` in `M6` vs `3.501` random pairs; locality ratio `0.592`), confirming structured neighbourhood compression rather than random hash collisions.
- **Zipf & Brevity:** Active vocabulary reaches `100%` usage with power-law rank-frequency decay (`R² = 0.79–0.97`), and weak negative length-frequency correlations (`-0.05` to `-0.12`) consistent with mild length penalties.
- **Metric Disagreement Warning:** High `TopSim` or `BosDis` can coexist with low `PosDis` (`M6`: `TopSim = 0.291`, `BosDis = 0.308`, `PosDis = 0.058`) whenever symbols track attributes flexibly across positions. Reporting multiple metrics jointly alongside held-out accuracy and template $R^2$ is essential.

---

## 8. Threats to Validity & Limitations

1. **Noisy CUB-200 Ground Truth:** Species-level dominant attributes disagree with individual images `39.4%` of the time due to sexual dimorphism, juvenile plumage, and pose.
2. **Small Model & Toy Scale:** All speakers/listeners are `128–256` hidden-unit GRUs trained for fast multi-seed feasibility; findings may differ for billion-parameter vision-language agents.
3. **Small-Sample Nonparametric Power ($N=5$):** On Tier B and Game 2, the minimum two-sided Wilcoxon $p$-value is `0.0625`, so conclusions rely jointly on unanimous seed dominance ($W=0$) and non-overlapping 95% bootstrap CIs.
4. **Closed-World Distractors:** Evaluation uses uniform in-split distractors rather than adversarially hard minimal-pair distractors.

---

## 9. Conclusion

Cooperative RL agents reliably invent high-accuracy communication codes — even over real bird photographs and multi-walker spatial navigation — but **task reward alone does not yield human-like syntax or social interoperability**. Combining **cultural transmission bottlenecks** (`M6 Iterated Learning`, driving compositionality and `69.2%` unseen-species generalisation) with **social community pairing** (`M5 Populations + Resets`, driving `98.7%` stranger comprehension) and **targeted attention** (`M4 TarMAC`) provides concrete, empirically verified mechanisms for shaping emergent machine languages.

---

## References

1. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. (2021). Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS 2021*.
2. Brighton, H., & Kirby, S. (2006). Understanding linguistic evolution by visualizing the emergence of topographic mappings. *Artificial Life*, 12(2), 229–242.
3. Chaabouni, R., Kharitonov, E., Bouchacourt, D., Dupoux, E., & Baroni, M. (2020). Compositionality and generalization in emergent languages. *ACL 2020*.
4. Chaabouni, R., Strub, F., Altché, F., Tarassov, E., Tallec, C., Davoodi, E., Mathewson, K. W., Tieleman, O., Lazaridou, A., & Piot, B. (2022). Emergent communication at scale. *ICLR 2022*.
5. Das, A., Gervet, T., Romoff, J., Batra, D., Parikh, D., Rabbat, M., & Pineau, J. (2019). TarMAC: Targeted multi-agent communication. *ICML 2019*.
6. Eccles, T., Bachrach, Y., Lever, G., Lazaridou, A., & Graepel, T. (2019). Biases for emergent communication in multi-agent reinforcement learning. *NeurIPS 2019*.
7. Havrylov, S., & Titov, I. (2017). Emergence of language with multi-agent games: Learning to communicate with sequences of symbols. *NeurIPS 2017*.
8. Jang, E., Gu, S., & Poole, B. (2017). Categorical reparameterization with Gumbel-Softmax. *ICLR 2017*.
9. Kharitonov, E., Chaabouni, R., Bouchacourt, D., & Baroni, M. (2019). EGG: a toolkit for research on Emergence of lanGuage in Games. *EMNLP-IJCNLP 2019 System Demonstrations*.
10. Kirby, S., Griffiths, T., & Smith, K. (2014). Iterated learning and the evolution of language. *Current Opinion in Neurobiology*, 28, 108–114.
11. Lazaridou, A., & Baroni, M. (2020). Emergent multi-agent communication in the deep learning era. *arXiv:2006.02419*.
12. Lazaridou, A., Hermann, K. M., Tuyls, K., & Clark, S. (2018). Emergence of linguistic communication from referential games with symbolic and pixel input. *ICLR 2018*.
13. Lazaridou, A., Peysakhovich, A., & Baroni, M. (2017). Multi-agent cooperation and the emergence of (natural) language. *ICLR 2017*.
14. Li, F., & Bowling, M. (2019). Ease-of-teaching and language structure from emergent communication. *NeurIPS 2019*.
15. Maddison, C. J., Mnih, A., & Teh, Y. W. (2017). The Concrete Distribution: A continuous relaxation of discrete random variables. *ICLR 2017*.
16. Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual reasoning with a general conditioning layer. *AAAI 2018*.
17. Ren, Y., Guo, S., Labeau, M., Cohen, S. B., & Kirby, S. (2020). Compositional languages emerge in a neural iterated learning model. *ICLR 2020*.
18. Rita, M., Strub, F., Grill, J.-B., Pietquin, O., & Dupoux, E. (2022). On the role of population heterogeneity in emergent communication. *ICLR 2022*.
19. Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset.* Tech Report CNS-TR-2011-001, Caltech.
20. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
21. Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., & Wu, Y. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. *NeurIPS 2022*.
