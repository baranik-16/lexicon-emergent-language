# Phase 4 Empirical Interpretation — Tier A Referential Game (M1 vs M2, 10 Seeds)

## Summary Table (`F=4, V=8, C=8`, `V_vocab=16, L=4`, `use_eos=True`)

| Method | Held-Out Test Acc (95% CI) | Hard-Pairs Acc | TopSim (95% CI) | PosDis | BosDis | Self-Play | Cross-Play |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sanity: Random Speaker** | `0.1284` | `0.1253` | `~0.000` | `~0.000` | `~0.004` | — | — |
| **M1: REINFORCE + Baseline** | `0.9612 [0.9535, 0.9684]` | `0.9589` | `0.1766 [0.1659, 0.1883]` | `0.0633` | `0.0822` | `0.9604` | `0.1219` |
| **M2: Gumbel-Softmax ST** | `0.9866 [0.9822, 0.9897]` | `0.9855` | `0.1912 [0.1834, 0.1983]` | `0.0372` | `0.0847` | `0.9867` | `0.1232` |

## Key Findings

1. **Emergence & Compositional Generalisation:** Both from-scratch methods reliably invent high-utility discrete protocols from `12.5%` chance, generalising zero-shot to unseen attribute combinations (`96.12%` for REINFORCE, `98.66%` for Gumbel-Softmax) and unseen factor pairs (`95.89%` and `98.55%`). Passing straight-through gradients through the discrete channel (M2) accelerates convergence and improves held-out accuracy by `+2.54` percentage points over pure two-agent policy gradients (M1).
2. **Generalisation Without Clean Axis-Aligned Disentanglement:** Reproducing the core phenomenon reported by Chaabouni et al. (2020), high compositional test accuracy does **not** require human-like factor-per-position disentanglement (`PosDis = 0.0633` for M1 and `0.0372` for M2). Both protocols exhibit statistically significant topographic similarity (`TopSim = 0.177` and `0.191` vs `0.0005` holistic), showing that nearby meanings map to nearby strings via distributed multi-attribute symbol combinations rather than strict slot-by-slot words. Interestingly, REINFORCE produces higher `PosDis` (`0.0633` vs `0.0372`) than Gumbel-Softmax because stochastic discrete sampling penalises brittle multi-slot bit-packing.
3. **Private Dialects Across Independent Runs:** Cross-play accuracy across the 10 independently seeded dyads sits at exact chance (`12.19%` for M1, `12.32%` for M2), confirming that isolated pairs settle into mutually unintelligible arbitrary symbol conventions — motivating population training (M5) and cultural iterated learning (M6) in Phase 6.
