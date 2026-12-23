# LEXICON — Do Agents *Invent* a Language?

> **Emergent Communication in Multi-Agent Reinforcement Learning** — investigating whether cooperative neural agents invent structured, compositional languages or arbitrary codes across symbolic meaning spaces, real photographs (CUB-200-2011), and multi-agent spatial navigation, paired with an interactive OKLCH language laboratory.

---

## Status

Currently building phase-by-phase following the pre-registered research and engineering protocol in [`docs/decisions.md`](docs/decisions.md) and [`docs/PROGRESS.md`](docs/PROGRESS.md).

### Planned Scope

1. **Environments & Data**
   - **Game 1 (Referential Game):** Speaker encodes target object/photo into discrete message $m \in \mathcal{V}^L$; Listener selects target among $C$ candidates.
   - **Game 2 (Guide-and-Navigate):** Stationary Guide sees goal landmark and communicates via discrete symbols to mobile Walker(s) in a multi-landmark gridworld.
   - **Tier A:** Procedural $F$-factor $\times$ $V$-value symbolic objects with exact ground-truth structure and compositional hold-out splits.
   - **Tier B:** Real bird photographs from **CUB-200-2011** via frozen ResNet-50 features and derived morphological attribute-group factors across class-disjoint splits.
2. **From-Scratch MARL & Cultural Learning Methods (PyTorch)**
   - **M1:** REINFORCE with learned value baseline & entropy regularisation
   - **M2:** Gumbel-Softmax straight-through differentiable discrete communication
   - **M3:** MAPPO (centralised critic) & IPPO (decentralised critic) with GAE
   - **M4:** TarMAC-style attention-targeted communication for $1\text{ Guide} + K\text{ Walkers}$
   - **M5:** Population training ($N \times N$ random pairing + periodic partner resets)
   - **M6:** Iterated Learning (cultural transmission across generations through a data bottleneck)
3. **Language Metrics & Statistical Rigour**
   - Topographic similarity (`topsim`), Positional & Bag-of-Symbols Disentanglement (`posdis`, `bosdis`), Mutual Information matrices, Zipf diagnostics, synonymy/homonymy, held-out compositional accuracy, and cross-play interoperability.
   - Strict zero-test-leakage Optuna TPE tuning on validation only; multi-seed bootstrap 95% CIs and paired Wilcoxon-Holm comparisons.
4. **Interactive Web Instrument (`FastAPI` + `React` + `Tailwind v4 OKLCH`)**
   - Nine interactive views including Language Lab message-meaning heatmaps, training checkpoint evolution scrubber, Conversation Replay, Method Arena, Population Lab, live human-vs-agent Playground, Reward Lens, and Researcher Notebook.

---

## License

MIT License — see [`LICENSE`](LICENSE). Dataset terms for CUB-200-2011 and ImageNet pretrained weights are documented in `data/README.md` (added in Phase 1).
