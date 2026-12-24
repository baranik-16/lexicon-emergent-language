# Project LEXICON — Build & Research Progress (`PROGRESS.md`)

> Updated at the end of every phase before committing and pushing. Start every new session by reading this file and `docs/decisions.md`.

## Phase Checklist

- [x] **Implementation Plan** — Approved architecture covering Phases 0–14.
- [x] **Phase 0: Scaffold, Tooling and Git** — Repository structure, `.venv` with CUDA PyTorch (`torch 2.14.1+cu126`), pinned `requirements.txt`, config/seed/logging utilities, pre-registered `docs/decisions.md`, `ruff` + `pytest` green (`667587e`).
- [x] **Phase 1: Data Acquisition, Embeddings and Factor Structure** — Tier A (`4,096` objects, $F=4, V=8$), official CUB-200-2011 (`11,788` images, `200` species, `312` attributes across `28` groups), frozen ResNet-50 `float16` embeddings `(11788, 2048)`, 7-group approximate factor derivation (`0.606` within-species image agreement), disjoint species splits (`140/30/30`), `data/README.md`, and `results/audit/` plots & JSON (`45d9836`).
- [x] **Phase 2: Environments, Splits and Sanity Baselines** — Vectorized Referential Game (Tier A & Tier B) with post-`<EOS>` masking and decomposed rewards, multi-walker Guide-and-Navigate Gridworld (`7x7`, 4 landmarks, continuous & initial comm modes), zero-leakage compositional & hard-pair splits, 13 unit tests green, and sanity baselines recorded in `results/baselines.csv` (`3d4759e`).
- [x] **Phase 3: Language Metrics Library** — Implemented `topsim` (Numba-accelerated Levenshtein + Hamming/cosine), `posdis`, `bosdis`, Mutual Information matrix, entropy, vocabulary usage, Zipf diagnostics, synonymy/homonymy, cross-play matrix, unified `analyze_language` & Message-Meaning matrix builder, `docs/metrics_explained.md`, and verified on 6 hand-made languages in `results/synthetic_metrics_verification.csv` (`1e3ec6f`).
- [x] **Phase 4: Referential Game — REINFORCE and Gumbel-Softmax** — Implemented Speaker/Listener GRU architectures + learned baselines, M1 (`REINFORCE`) and M2 (`Gumbel-Softmax ST`), 10-seed Tier A evaluation (`96.12%` vs `98.66%` held-out test accuracy; `TopSim` `0.1766` vs `0.1912`; `12.2%–12.3%` cross-play private dialects), periodic UI snapshots, figures, and `results/tierA_core.csv` (`faf068b`).
- [x] **Phase 5: Guide-and-Navigate — MAPPO, IPPO and Attention Comms** — Implemented M3 (`IPPO` & `MAPPO` with GAE + FiLM conditioning) and M4 (`TarMAC` discrete signature-key attention for 2 & 3 walkers), 5-seed evaluations across 7 conditions (`98.1%–100%` 1W, `98.9%` 2W TarMAC, `80.0%` 3W TarMAC; dropping to `14%–26%` under channel zero/shuffle ablations; `TopSim` up to `0.6032` in `InitialComm`), saved `results/game2.csv`, ablation/curve figures, and `results/game2_replays.json` (`a90c597`).
- [x] **Phase 6: Populations and Iterated Learning** — Implemented M5 (`Population Training` $N \in \{1,2,4,8\}$ + periodic partner resets) and M6 (`Neural Iterated Learning` across $G=8$ generations & bottlenecks $B \in \{64,192,512,1500\}$), computed intra-community (`97.5%–98.1%`) vs inter-community (`12.2%–13.1%`) cross-play & UMAP dialect maps, demonstrated the inverted-U cultural bottleneck (`reinforce_B192` lifting `TopSim` to `0.2789` and `BosDis` to `0.2653` at `96.39%` test accuracy), and saved `results/populations/` + `results/iterated/` (`b51f0a9`).
- [x] **Phase 7: Real Images (Tier B — CUB-200-2011)** — Ran 5-seed evaluations of `M1`, `M2`, `M5`, and `M6` on frozen ResNet-50 CUB-200-2011 photographs across disjoint species (`140/30/30`): `M6 Iterated Learning` achieved **`69.18%` (`[68.7%, 69.9%]`)** zero-shot unseen-species accuracy (`91.7%` of the `75.44%` continuous ResNet-50 ceiling, beating `M2 Gumbel` `62.90%`, `M5 Pop+Reset` `60.38%` with `60.45%` community cross-play, and `M1 REINFORCE` `53.14%`), with `Visual Embedding TopSim` (`0.218–0.331`) exceeding noisy `7-Factor TopSim` (`0.166–0.221`) and Position 0 tracking `has_bill_shape` (`NMI = 0.5316`) (`e847691`).
- [x] **Phase 8: Tuning, Ablations and Model Selection** — Completed 30-trial validation-only Optuna TPE + MedianPruner studies per method (`120` trials total), all 9 controlled ablation sweeps (`results/ablations/`), 10-seed locked Tier A evaluations (`M2_Gumbel` `99.28%`, `M5_Pop_N4_Reset` `98.64%` with `98.65%` cross-play, `M6_IteratedLearning` `98.35%` with `TopSim = 0.2907` & `BosDis = 0.3079`), bootstrap 95% CIs, IQM, paired Wilcoxon-Holm tests, and `reports/model_selection.md` (`95526c4`).
- [x] **Phase 9: Language Analysis and Interpretability** — Built symbol-to-attribute MI & precision/lift legends (Tier A & Tier B CUB-200-2011), demonstrated hierarchical prefix-tree compositionality (`Position 0` additive $R^2 = 0.857\text{–}0.900$; `M6` lifting out-of-sample additive token predictability to `54.22%` vs `6.25%` chance), verified homonym semantic locality, Zipf diagnostics, and cross-seed RSA/Hungarian alignment, and wrote `reports/language_analysis.md` + `results/analysis/` (`1fd0bcf`).
- [x] **Phase 10: Demo Pack and FastAPI Service** — Exported standalone `13.40 MB` licence-safe demo pack to `/artifacts` (`8` featured runs across Tier A, Tier B CUB-200-2011, and Game 2 Gridworld + `6` `fp16` live PyTorch weight checkpoints, `0` raw photographs), built typed FastAPI service (`api/`) with all 16 endpoints, `scripts/dev.ps1`, and isolated demo-pack API test suite (`tests/test_phase10_api.py`) (`01e82b8`).
- [x] **Phase 11: Frontend Design System and Dark Mode Wipe** — Scaffolded `/web` (`Vite + React 19 + TypeScript + Tailwind CSS v4`), native OKLCH warm-paper & obsidian-ink tokens with alpha-only borders, golden-angle 24-symbol hue/glyph wheel, circular `document.startViewTransition` Dark Mode Wipe + inline anti-FOUC script, all design primitives (`<Icon />` 1.75, `<SwapIcon />`, `DecodeText`, `MaskReveal`, `MaskedScroller`, `ProgressButton`, `HoldButton`, `RubberSlider`, `OriginPopover`, `PillGroup` handoff, `SymbolChip`, `MessageString`), and `/design` showcase route (`npm run lint` & `npm run build` green).
- [x] **Phase 12: Frontend Screens** — Built all 9 interactive screens (`Overview`, `Language Lab`, `Conversation Replay`, `Method Arena`, `Population Lab`, `Playground`, `Reward Lens`, `Notebook`, `About / Method`) wired to FastAPI via TanStack Query (`web/src/lib/api.ts`), HiDPI Canvas Message-Meaning matrix with Stage-the-Focus, shared-layout expandable episodes & animated `7×7` Gridworld trajectories, live PyTorch `fp16` Playground inference, and responsive Fitts's-Law mobile bottom tab bar; verified `60/60` (`10 routes × 2 themes × 3 viewports`) with zero console errors or overflow.
- [x] **Phase 13: Motion Polish, UX Laws Audit, Accessibility, QA** — Code-split Vite production bundle (`0` chunk warnings; max chunk `374.9 kB` / `112.7 kB` gzip), tuned WCAG AA light/dark OKLCH muted text ramps, enforced Fitts `>= 44px` touch targets, added arrow-key traversal on both Message-Meaning & Cross-Play matrices and `<SwapIcon />` on mobile drawer, verified `22/22` interactive Playwright E2E flows (`web/scripts/qa_interactive.mjs`) with `0` console errors, and wrote `docs/ux_decisions.md`.
- [x] **Phase 14: Screenshots, README, Report and Release (`v1.0.0`)** — Captured `29` desktop (`1440×900`) & mobile (`390×844`) Light/Dark PNGs plus `dark_mode_wipe.gif` and `language_evolution.gif` in `docs/screenshots/`, authored flagship `README.md` (with all `24` asset links verified), `reports/REPORT.md`, `reports/MODEL_CARD.md`, and `scripts/reproduce_all.ps1` (`-Quick` verified green), committed, pushed, and tagged `v1.0.0`.

## Latest Key Results
- **Phase 0 (`667587e`):** Pre-registered split policy and best-method rule documented in `docs/decisions.md`; CUDA RTX 4050 verified.
- **Phase 1:**
  - **Tier A:** `4,096` unique objects ($4 \times 8$), exact uniform marginals, 32-d one-hot representation.
  - **Tier B (CUB-200-2011):** `11,788` images across `200` bird species (`312` attributes in `28` groups); cached frozen ResNet-50 `IMAGENET1K_V2` embeddings of shape `(11788, 2048)` in `float16` (`0` NaNs).
  - **Derived 7-Factor Table:** `['has_wing_pattern', 'has_bill_shape', 'has_breast_pattern', 'has_back_pattern', 'has_belly_pattern', 'has_throat_color', 'has_breast_color']` yielding `134/200` distinct species factor vectors and `0.606` mean within-species image-level agreement.
  - **Class-Disjoint Splits:** Train `140` species (`8,250` imgs), Val `30` species (`1,767` imgs), Test `30` unseen species (`1,771` imgs).
- **Phase 2:**
  - **Tier A Sanity Baselines ($C=8$):** Chance `12.73%`, Best-Prior `12.37%`, Random Speaker `12.84%`, Oracle Listener `100.00%`, Supervised Upper Bound `100.00%` (holds on both `compositional` and `hard_pairs`).
  - **Tier B CUB Sanity Baselines ($C=8$, unseen species):** Chance `11.78%`, Best-Prior `11.81%`, Random Speaker `12.66%`, 7-Factor Oracle Listener `48.06%` (reflecting approximate species-level factor ambiguity), Supervised Continuous ResNet-50 Upper Bound `75.44%`.
  - **Game 2 Gridworld Baselines:** Random Walker `12.30%` (`-0.257` return), Blind No-Comm Landmark Navigator `25.29%` (`+0.035` return — exact $1/4$ non-comm ceiling), Goal-Visible Oracle `100.00%` (`+0.932` return in `4.0` steps).
- **Phase 3 (`1e3ec6f`):**
  - Verified synthetic languages (`F=4, V=6`, `1,296` objects): `perfectly_compositional` (`topsim=1.0000, posdis=1.0000, bosdis=1.0000`), `positional_shared_vocab` (`topsim=0.9015, posdis=1.0000, bosdis=0.0000`), `bag_of_symbols_scrambled` (`topsim=0.4849, posdis=0.0047, bosdis=1.0000`), `holistic_bijection` (`topsim=0.0005, posdis=0.0028, bosdis=0.0028`), `uniform_random` (`topsim=-0.0001`), `degenerate_single_message` (`topsim=0.0000, homonymy=1296.0`).
- **Phase 4 (`faf068b`, 10 seeds, Tier A `F=4, V=8, C=8`):**
  - **M1 (`REINFORCE + learned baseline`):** Held-out `test_acc = 0.9612` (`95% CI [0.9535, 0.9684]`), `hard_pairs = 0.9589`, `TopSim = 0.1766`, `PosDis = 0.0633`, `BosDis = 0.0822`, `Cross-Play = 0.1219`.
  - **M2 (`Gumbel-Softmax ST`):** Held-out `test_acc = 0.9866` (`95% CI [0.9822, 0.9897]`), `hard_pairs = 0.9855`, `TopSim = 0.1912`, `PosDis = 0.0372`, `BosDis = 0.0847`, `Cross-Play = 0.1232`.
- **Phase 5 (5 seeds, Game 2 `7x7` Multi-Landmark Guide-and-Navigate):**
  - **1-Walker (`M3`):** `MAPPO` `99.76%` (`shuffled = 15.04%`, `TopSim = 0.5860`), `IPPO` `100.00%` (`shuffled = 14.06%`, `TopSim = 0.5802`), `MAPPO InitialComm` `98.12%` (`shuffled = 26.37%`, highest `TopSim = 0.6032`), `MAPPO ShapedAblation` `100.00%` (`TopSim = 0.5548`).
  - **Multi-Walker (`M4 TarMAC`):** `TarMAC 2-Walkers` `98.89%` (`shuffled = 22.85%`, `TopSim = 0.4871` vs untargeted `0.4530`), `TarMAC 3-Walkers` `80.03%` (`shuffled = 22.51%`, `+57.5%` communication gain).
- **Phase 6 (5 seeds, Tier A Cultural & Social Pressures):**
  - **M5 Populations:** Community pairing raises stranger interoperability from `12.24%` ($N=1$) to `98.11%` ($N=4$) within communities (while cross-community dialects remain `13.08%`); periodic listener resets lift `TopSim` to `0.2258` (Gumbel) and `PosDis` to `0.1585` (REINFORCE).
  - **M6 Iterated Learning (8 generations):** Revealed classic inverted-U bottleneck curve — `reinforce_B192` reaches **`TopSim = 0.2789`** (`+0.0895` over Gen 0), **`BosDis = 0.2653`**, and `96.39%` held-out accuracy; `gumbel_B512` reaches `98.54%` held-out accuracy with `TopSim = 0.2453` and `95.12%` inter-generational comprehension.
- **Phase 7 (5 seeds, Tier B CUB-200-2011 Unseen Bird Species, $C=8$):**
  - `M6_Iterated_B280`: **`69.18%` (`95% CI [68.70%, 69.88%]`)** zero-shot unseen-species accuracy (`Emb TopSim = 0.3122`, `Factor TopSim = 0.1661`, `NMI(Pos 0; bill_shape) = 0.5316`).
  - `M2_Gumbel`: `62.90%` (`[61.87%, 63.89%]`, `Emb TopSim = 0.2180`); `M5_Pop_N4_Reset`: `60.38%` (`60.45%` intra-community cross-play, `Emb TopSim = 0.2852`); `M1_REINFORCE`: `53.14%` (`Emb TopSim = 0.3314`, `Factor TopSim = 0.2206`).
- **Phase 8 (120 Optuna Trials + 9 Ablation Sweeps + 10-Seed Tuned Final Leaderboard):**
  - **Pre-Registered Selection Verdict (`reports/model_selection.md`):**
    - **Tier A Overall & Best Compositionality:** **`M6_IteratedLearning`** (`test_acc = 98.35% [98.06%, 98.63%]`, within `<1%` equivalence of `M2_Gumbel` `99.28%`, winning via `TopSim = 0.2907`, `BosDis = 0.3079`, `Composite = 0.2189`).
    - **Tier A Best Interoperability:** **`M5_Pop_N4_Reset`** (`test_acc = 98.64%`, `Cross-Play = 98.65%`).
    - **Tier B Unseen Bird Species Overall Winner:** **`M6_Iterated_B280`** (`69.18% [68.70%, 69.87%]`, unanimous 5/5 seed dominance over all competitors).
- **Phase 9 (Deep Language Interpretability):**
  - **Compositional Template Fit:** Pure additive factor templates explain `48.4%` of total token entropy in `M6_IteratedLearning` (and **`85.7%–90.0%` at Position 0**!), achieving `47.3%–54.2%` out-of-sample token accuracy (`~8x` random symbol chance `6.25%`) and revealing an autoregressive prefix-tree code.
  - **Homonym Locality:** Colliding homonym messages group near-neighbor meanings (`Hamming ~ 2.1–2.4` vs `3.50` random pairs).
- **Phase 10 (Demo Pack & FastAPI Service):**
  - Exported `/artifacts` (`13.398 MB` total `< 50 MB`, zero raw dataset images, `8` featured multi-checkpoint runs, `6` live `fp16` PyTorch models including 200-species CUB prototype matcher).
  - Verified all `16` FastAPI endpoints in isolated demo-pack-only mode (`TestClient` against temp copy of `/artifacts`).
- **Phase 11 (Frontend Design System & Dark Mode Wipe):**
  - Built complete OKLCH design system, circular View Transition dark-mode wipe, anti-FOUC `index.html` script, all required motion/UX primitives, and `/design` showcase route (`0` vulnerabilities, `npm run lint` & `npm run build` passing).

- **Phase 12 (Frontend Screens):**
  - Implemented all 9 screens + `/design` route against live FastAPI `/artifacts` endpoints; verified `eslint`, `tsc -b && vite build`, and automated Playwright QA (`10 routes × 2 themes × 3 viewports = 60/60 passed` with `0` console errors and `0px` horizontal overflow).

- **Phase 13 (Motion Polish, UX Laws Audit, Accessibility & QA):**
  - Passed `22/22` automated interactive E2E Playwright checks (Dark Mode Wipe + zero-flash reload persistence, OriginPopover + Escape, Canvas Matrix arrow+Enter Stage-the-Focus, live PyTorch `fp16` Playground listener & message composer, `7×7` Gridworld replay, Hold-to-Confirm Notebook clear, Fitts `>= 44px` touch targets, `0` console errors) and documented every UX technique in `docs/ux_decisions.md`.

- **Phase 14 (Release `v1.0.0`):**
  - Generated `29` automated Playwright visual assets (light & dark across all 9 screens, Stage-the-Focus, expanded Replay, Game 2 Gridworld, mobile `390×844`, mid-transition Dark Mode Wipe, `dark_mode_wipe.gif`, `language_evolution.gif`), wrote flagship `README.md`, `reports/REPORT.md`, `reports/MODEL_CARD.md`, and verified `scripts/reproduce_all.ps1 -Quick` (`ruff`, `23` pytest checks, metrics verification, `eslint`, `vite build`, `< 50 MB` zero-photo `/artifacts` manifest).

## Open Issues
- None — all Phases 0–14 complete and tagged `v1.0.0`.

## Exact Next Step
- Release `v1.0.0` complete. Optional future work: Tier C (`Shapes3D`) or heterogeneous-capacity community studies.
