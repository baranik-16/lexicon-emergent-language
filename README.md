# LEXICON — Do Agents *Invent* a Language?

**Emergent Communication in Multi-Agent Reinforcement Learning across Symbolic Worlds, Real Bird Photographs (`CUB-200-2011`), and Spatial Navigation — paired with an Interactive Language Explorer.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![React 19 + Vite](https://img.shields.io/badge/React%2019-Tailwind%20v4%20OKLCH-149ECA?logo=react&logoColor=white)](./web)
[![FastAPI](https://img.shields.io/badge/FastAPI-16%20Endpoints-009688?logo=fastapi&logoColor=white)](./api)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-6366f1)](https://github.com/baranik-16/lexicon-emergent-language/releases/tag/v1.0.0)

<p align="center">
  <img src="docs/screenshots/overview_dark.png" alt="LEXICON Overview in Dark Mode" width="100%" />
</p>

<p align="center">
  <img src="docs/screenshots/dark_mode_wipe.gif" alt="Mandatory Circular View Transition Dark Mode Wipe" width="49%" />
  <img src="docs/screenshots/language_evolution.gif" alt="Language Evolution Replay across 8 Cultural Generations" width="49%" />
</p>
<p align="center">
  <em>Left: Circular <code>document.startViewTransition</code> Dark Mode Wipe from toggle origin. Right: Language Lab scrubbing cultural emergence (Gen 0 → Gen 7) in M6 Iterated Learning.</em>
</p>

---

## Why This Project?

When cooperative AI agents cannot share weights or raw observations and must coordinate through a **discrete symbol channel** ($m \in \{0, \dots, V-1\}^L$), they reliably invent a communication protocol to solve the task. Yet a subtle scientific question remains:

> **Is an emergent neural code truly *compositional* — combining reusable morphemes that generalise systematically to unseen concepts and strange partners — or is it merely an idiosyncratic private hash table?**

Human languages are structured so that understanding *"spotted crimson circle"* and *"striped cobalt square"* lets you immediately decode *"striped crimson circle"* — even from a stranger you never trained with. **LEXICON** puts six from-scratch multi-agent reinforcement learning (MARL) and cultural transmission algorithms under rigorous, zero-test-leakage scientific scrutiny across **311 trained runs** and **120 Optuna trials**, then lets you *read* and *speak* the invented languages directly in a modern web instrument.

```mermaid
flowchart LR
  O["Objects / Real Photos / Gridworld Goals"] --> S["Speaker / Guide (GRU / Policy)"]
  S -->|"Discrete Symbols m ∈ {0..V-1}^L"| C["Noisy / Bottlenecked Channel"]
  C --> L["Listener / Walkers (GRU / FiLM / TarMAC)"]
  L --> R["Decomposed Shared Reward\n(Task + Entropy - Length/Step)"]
  R --> M["6 From-Scratch Methods\n(M1 REINFORCE • M2 Gumbel • M3 MAPPO/IPPO\nM4 TarMAC • M5 Populations • M6 Iterated Learning)"]
  M --> A["Language Metrics & Interpretability\n(TopSim, PosDis, BosDis, MI, Cross-Play, Template R²)"]
  A --> API["FastAPI + 13.4 MB Demo Pack\n(/artifacts + Live fp16 Weights)"]
  API --> UI["React + OKLCH Web Lab\n(9 Interactive Screens)"]
```

---

## Key Empirical Results (Strictly From `/results`)

Every number below is produced directly by our reproducible experiment scripts and stored in [`results/leaderboard.csv`](results/leaderboard.csv), [`results/baselines.csv`](results/baselines.csv), and [`reports/model_selection.md`](reports/model_selection.md). **No hyperparameter tuning ever touched held-out test combinations or unseen bird species.**

### 1. Game 1 — Referential Signalling: Symbolic Tier A (`10` Matched Seeds, $C=8$ Candidates, Chance = `12.5%`)

| Method | Held-Out Test Acc (Mean) | IQM | 95% Bootstrap CI | TopSim ($\rho$) | PosDis | BosDis | Cross-Play | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Sanity: Random Speaker* | `12.84%` | — | — | `0.000` | `0.000` | `0.000` | `12.5%` | Chance floor |
| *Sanity: Oracle / Supervised Bound* | `100.00%` | — | — | — | — | — | — | Ceiling |
| `M1_REINFORCE` (+ Baseline) | `97.26%` | `97.29%` | `[96.89%, 97.59%]` | `0.1849` | `0.0406` | `0.0748` | `12.03%` | Private dialect |
| `M2_Gumbel` (Straight-Through) | **`99.28%`** | `99.30%` | `[99.18%, 99.38%]` | `0.2144` | `0.0189` | `0.1126` | `12.21%` | Raw accuracy leader |
| `M5_Pop_N4_Reset` (Population + Resets) | `98.64%` | `98.65%` | `[98.52%, 98.74%]` | `0.2192` | `0.0309` | `0.1404` | **`98.65%`** | **Best Interoperability** |
| **`M6_IteratedLearning` ($B=320$)** | **`98.35%`** | `98.41%` | `[98.06%, 98.63%]` | **`0.2907`** | **`0.0583`** | **`0.3079`** | `12.29%` | **Overall Best & Best Compositionality** |
| `M6_IL_REINFORCE_B192` | `96.30%` | `96.40%` | `[95.87%, 96.63%]` | `0.2658` | `0.0411` | `0.2470` | `12.38%` | Strongest additive $R^2$ token acc (`54.2%`) |

> **Pre-Registered Selection Rule ([`docs/decisions.md`](docs/decisions.md)):** Because `M2_Gumbel` (`99.28%`), `M5_Pop_N4_Reset` (`98.64%`), and `M6_IteratedLearning` (`98.35%`) lie within the pre-registered `< 1.0%` practical equivalence band on held-out accuracy, the primary tie-breaker selects the highest composite compositional structure score — **`M6_IteratedLearning`** (`Composite = 0.2189`, `BosDis = 0.3079`, nearly `3×` Gumbel's `0.1126`).

### 2. Game 1 — Real Photographs: `CUB-200-2011` Unseen Bird Species (`5` Matched Seeds, $C=8$, `140/30/30` Species Split)

| Method | Unseen-Species Test Acc | 95% Bootstrap CI | Visual Emb TopSim | 7-Factor TopSim | Cross-Play | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *Sanity: Chance / Random Speaker* | `11.78%` / `12.66%` | — | — | — | — | Floor |
| *Sanity: 7-Factor Discrete Oracle* | `48.06%` | — | — | — | — | Approximate species-factor limit |
| *Sanity: Continuous ResNet-50 Bound* | `75.44%` | — | — | — | — | Full 2048-d visual ceiling |
| `M1_REINFORCE` | `53.14%` | `[45.08%, 59.18%]` | **`0.3314`** | **`0.2206`** | `12.83%` | Highest visual topography |
| `M2_Gumbel` | `62.90%` | `[61.87%, 63.92%]` | `0.2180` | `0.1797` | `14.63%` | Overfits seen species relative to M6 |
| `M5_Pop_N4_Reset` | `60.38%` | `[59.83%, 60.93%]` | `0.2852` | `0.1813` | **`60.45%`** | **Best real-image interoperability** |
| **`M6_Iterated_B280`** | **`69.18%`** | **`[68.70%, 69.87%]`** | `0.3122` | `0.1661` | `11.85%` | **Overall Tier B Winner** (`91.7%` of ResNet ceiling; `NMI(Pos 0; bill_shape) = 0.532`) |

### 3. Game 2 — Guide-and-Navigate Multi-Agent Gridworld (`5` Matched Seeds, $7\times 7$ Four-Landmark World)

| Condition | Normal Success | Shuffled-Channel Ablation | Comm Gain ($\Delta$) | TopSim | PosDis | BosDis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Sanity: Blind No-Comm Navigator* | `25.29%` | `25.29%` | `0.00%` | — | — | — |
| `M3_IPPO_1W` | **`100.00%`** | `14.06%` | `+85.94%` | `0.5802` | `0.5433` | `0.4154` |
| `M3_MAPPO_1W` | `99.76%` | `15.04%` | `+84.72%` | `0.5860` | `0.5617` | `0.4127` |
| `M3_MAPPO_1W_InitialComm` | `98.12%` | `26.37%` | `+71.75%` | **`0.6032`** | **`0.7730`** | **`0.6784`** |
| `MAPPO_2W_Untargeted` | `99.24%` | `21.98%` | `+77.26%` | `0.4530` | `0.1223` | `0.1507` |
| **`M4_TarMAC_2W`** (Targeted Attention) | `98.89%` | `22.85%` | `+76.03%` | `0.4871` | `0.2537` | `0.2786` |
| `M4_TarMAC_3W` (Targeted Attention) | `80.03%` | `22.51%` | `+57.52%` | `0.3749` | `0.1205` | `0.1314` |

---

## Feature Tour (Light & Dark Side-by-Side)

Every screenshot below is captured automatically by Playwright against live FastAPI `/artifacts` outputs (`scripts/capture_screenshots.mjs`) with zero raw dataset photographs.

<table>
  <thead>
    <tr>
      <th width="50%">Light Theme (Warm Paper OKLCH)</th>
      <th width="50%">Dark Theme (Obsidian Ink OKLCH)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2"><strong>1. Overview</strong> — Glyph-decoded headline with single italic serif word (<em>invent</em>), live empirical stat strip, and max-3 Hick's-Law primary actions.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/overview_light.png" alt="Overview Light" /></td>
      <td><img src="docs/screenshots/overview_dark.png" alt="Overview Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>2. Language Lab (Hero) — Stage the Focus</strong> — HiDPI Canvas Message-Meaning Matrix, NMI table, rubber-band checkpoint scrubber, and symbol focus dimming non-matching objects while revealing MI bits + inline Notebook naming.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/language_lab_focus_light.png" alt="Language Lab Stage the Focus Light" /></td>
      <td><img src="docs/screenshots/language_lab_focus_dark.png" alt="Language Lab Stage the Focus Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>3. Conversation Replay (Game 1 Referential)</strong> — Shared-layout in-place card expansion (no modal), glyph-decoded message, listener softmax bars, reward breakdown, swipe bookmark/dismiss, and origin-aware action menu.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/replay_light.png" alt="Conversation Replay Light" /></td>
      <td><img src="docs/screenshots/replay_dark.png" alt="Conversation Replay Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>3b. Conversation Replay (Game 2 Gridworld)</strong> — Animated 7×7 spatial replay showing walls, coloured landmarks, step-by-step Guide broadcasts, and 2-Walker TarMAC paths.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/replay_gridworld_light.png" alt="Gridworld Replay Light" /></td>
      <td><img src="docs/screenshots/replay_gridworld_dark.png" alt="Gridworld Replay Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>4. Method Arena</strong> — Ranked multi-seed leaderboard with 95% bootstrap CI whiskers, paired Wilcoxon-Holm tests, expanding side-by-side method comparator, and 9-axis rubber-band ablation explorer.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/arena_light.png" alt="Method Arena Light" /></td>
      <td><img src="docs/screenshots/arena_dark.png" alt="Method Arena Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>5. Population Lab</strong> — Interactive Cross-Play interoperability heatmaps, 2D UMAP regional dialect map, stranger comprehension vs <em>N</em>, and 8-generation iterated learning timeline.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/populations_light.png" alt="Population Lab Light" /></td>
      <td><img src="docs/screenshots/populations_dark.png" alt="Population Lab Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>6. Playground ("Be the Listener" & "Write a Message")</strong> — Swipe/click candidates to race the trained GRU Listener or compose custom discrete symbol strings for live PyTorch <code>fp16</code> inference.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/playground_light.png" alt="Playground Light" /></td>
      <td><img src="docs/screenshots/playground_dark.png" alt="Playground Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>7. Reward Lens</strong> — Synchronized multi-track SVG timeline of task reward, entropy bonus, length penalty, accuracy, and loss with vertical emergence & bottleneck phase markers.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/rewards_light.png" alt="Reward Lens Light" /></td>
      <td><img src="docs/screenshots/rewards_dark.png" alt="Reward Lens Dark" /></td>
    </tr>
    <tr>
      <td colspan="2"><strong>8. Notebook & 9. About / Method</strong> — Local symbol lexicon & bookmarked episodes with <em>Hold-to-Confirm</em> clear, plus plain-language Metrics Encyclopedia & citations.</td>
    </tr>
    <tr>
      <td><img src="docs/screenshots/notebook_light.png" alt="Notebook Light" /></td>
      <td><img src="docs/screenshots/about_dark.png" alt="About Method Dark" /></td>
    </tr>
  </tbody>
</table>

### Responsive Mobile Views (`390×844` with Fitts's-Law Bottom Tab Bar)

<table>
  <tr>
    <td><img src="docs/screenshots/mobile_overview_light.png" alt="Mobile Overview Light" /></td>
    <td><img src="docs/screenshots/mobile_overview_dark.png" alt="Mobile Overview Dark" /></td>
    <td><img src="docs/screenshots/mobile_language_lab_dark.png" alt="Mobile Language Lab Dark" /></td>
    <td><img src="docs/screenshots/mobile_playground_light.png" alt="Mobile Playground Light" /></td>
  </tr>
</table>

---

## The Visual Instrument Idea: OKLCH + Geometric Glyphs

A raw integer string like `[3, 9, 13, 0]` hides patterns from human eyes. In **LEXICON**, every vocabulary symbol $s \in \{0, \dots, V-1\}$ receives:
1. A deterministic **golden-angle OKLCH hue** (`hue = (s * 137.508 + 18) % 360`) at **fixed perceptual lightness and chroma** (`oklch(0.54 0.165 H)` light / `oklch(0.76 0.155 H)` dark), so no token dominates visually by luminance.
2. A distinct **geometric glyph** (`⊘ ◆ ● ▲ ■ ★ ◈ ▼ ⬡ ✦ ◉ ⬟ ⬢ ✧ ⊕ ⊗ ...`) paired with its index (`s3` or `EOS`), ensuring full colour-blind and print readability.

All UI surfaces use warm paper / obsidian ink OKLCH ramps, **alpha-only borders** (`oklch(... / alpha)`), matched `1.75` Lucide stroke weights (`<Icon />`), and `<SwapIcon />` blurred transitions. See [`docs/ux_decisions.md`](docs/ux_decisions.md) for the complete UX Laws & motion audit.

---

## Data & Licensing

| Tier | Dataset | Objects / Images | Factors & Splits | License / Terms |
| :--- | :--- | :--- | :--- | :--- |
| **Tier A** | Procedural Symbolic Objects (`src/lexicon/data/tier_a.py`) | `4,096` objects ($F=4, V=8$, 32-d one-hot) | Exact ground-truth Hamming distance; `80% / 10% / 10%` compositional split + `hard_pairs` subspace split | Generated deterministically (MIT) |
| **Tier B** | **Caltech-UCSD Birds-200-2011 (`CUB-200-2011`)** | `11,788` photos of `200` bird species (`312` binary attributes in `28` groups) | Frozen `torchvision` ResNet-50 `IMAGENET1K_V2` `(11788, 2048)` `float16` embeddings; `7` derived morphological groups (`60.61%` mean within-species photo agreement); **`140 / 30 / 30` disjoint species split** | Non-commercial academic research use (Wah et al., 2011). **Zero raw photos are committed** — `/artifacts` and screenshots use semantic attribute cards and species names only. |
| **Game 2** | Multi-Landmark Gridworld (`src/lexicon/envs/gridworld.py`) | $7 \times 7$ grid, 4 coloured/shaped landmarks in N/S/W/E alcoves | 1 Guide + 1–3 Walkers; continuous & initial-comm modes | Custom vectorized NumPy (MIT) |

### Downloading CUB-200-2011 Locally (Optional — App Runs Without Raw Data!)

The web explorer runs out of the box in **Demo Pack mode** using only the committed `13.40 MB` `/artifacts` folder. To re-run Tier B training from raw photographs:
1. Download `CUB_200_2011.tgz` (`1.15 GB`) from the official Caltech Data archive: `https://data.caltech.edu/records/65de6-vp158`
2. Extract into `Lexicon\data\raw\` so the folder matches:
   ```text
   Lexicon/data/raw/CUB_200_2011/
     ├── images/
     ├── attributes/
     ├── classes.txt
     ├── images.txt
     ├── image_class_labels.txt
     └── train_test_split.txt
   ```
3. Run `.venv\Scripts\python.exe scripts\prepare_phase1_data.py` to extract and cache frozen ResNet-50 embeddings (`data/processed/cub_resnet50_fp16.npz`). Full licensing and audit notes live in [`data/README.md`](data/README.md).

---

## Scientific Findings (Honest Summary)

1. **Accuracy $\neq$ Human-Like Compositionality:** Standard `M2 Gumbel-Softmax` solves `99.28%` of unseen symbolic combinations with `TopSim = 0.214` and `PosDis = 0.019`. Out-of-sample additive template fitting ([`reports/language_analysis.md`](reports/language_analysis.md)) reveals *how*: speakers build an **autoregressive prefix-tree code** where Position 0 encodes a single primary factor (`85.7%–90.0%` additive entropy explained) and later slots refine contextually (`48.4%` overall entropy explained in `M6`, `54.2%` out-of-sample token accuracy vs `6.25%` chance).
2. **Cultural Bottlenecks Amplify Structure *and* Real-Image Generalisation:** Passing languages through an `M6 Iterated Learning` transmission bottleneck (`B=320` on Tier A, `B=280` on Tier B) filters out holistic exceptions — raising Tier A `TopSim` to `0.2907` and `BosDis` nearly `3×` to `0.3079`, and boosting zero-shot accuracy on **30 unseen real bird species** from `62.90%` to **`69.18%`** (`91.7%` of the continuous ResNet-50 upper bound).
3. **Private Dialects Collapse Without Social Communities:** Independently trained two-agent pairs invent mutually unintelligible codes (`12.2%` stranger cross-play, indistinguishable from `1/8 = 12.5%` chance). Community `N×N` pairing with periodic partner resets (`M5`) solves interoperability (`98.65%` within-community cross-play on Tier A, `60.45%` on CUB-200), while disconnected societies still diverge into separate regional dialect clusters visible on our UMAP map.
4. **Targeted Attention Scales Multi-Walker Navigation:** In Game 2 (`7×7` gridworld), `M3 MAPPO/IPPO` achieves `99.8%–100%` navigation (dropping to `14.1%–15.0%` when messages are shuffled). Adding `M4 TarMAC` discrete signature-key attention doubles positional & bag-of-symbols disentanglement over untargeted 2-walker MAPPO (`PosDis 0.254 vs 0.122`, `BosDis 0.279 vs 0.151`) at `98.89%` success.

---

## Project Structure

```text
Lexicon/
├── api/                    FastAPI app (16 typed endpoints, live fp16 Playground inference)
├── artifacts/              Committed 13.4 MB licence-safe demo pack (0 raw photos)
├── configs/                YAML experiment configuration (default.yaml)
├── data/                   README.md + git-ignored raw/ and processed/ directories
├── docs/                   PROGRESS.md, decisions.md, metrics_explained.md, ux_decisions.md, screenshots/
├── reports/                REPORT.md, MODEL_CARD.md, model_selection.md, language_analysis.md
├── results/                Committed CSV/JSON tables and publication figures (Phases 1–9)
├── scripts/                CLI experiment runners, dev.ps1, qa_smoke.ps1, capture_screenshots.mjs, reproduce_all.ps1
├── src/lexicon/            From-scratch PyTorch package (data, envs, agents, algos, populations, metrics, analysis, tuning, utils)
├── tests/                  Comprehensive pytest suite (Phases 0–10, zero-leakage & synthetic-language proofs)
└── web/                    Vite + React 19 + TypeScript + Tailwind CSS v4 (OKLCH) frontend
```

---

## Step-by-Step Setup (Windows PowerShell)

```powershell
# 1. Clone and create Python virtual environment
git clone https://github.com/baranik-16/lexicon-emergent-language.git
cd lexicon-emergent-language
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Install frontend dependencies
Push-Location web
npm ci
Pop-Location

# 3. Launch API (port 8000) + React Frontend (port 5173) in separate terminals
.\scripts\dev.ps1

# 4. Run full verification smoke test (ruff, pytest, API demo-pack tests, web lint & build)
.\scripts\reproduce_all.ps1 -Quick
```

### Reproducing Individual Research Phases

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe scripts\prepare_phase1_data.py              # Phase 1: Tier A & CUB-200 embeddings + audit
.venv\Scripts\python.exe scripts\run_baselines.py                    # Phase 2: Sanity baselines (Tier A, B, Game 2)
.venv\Scripts\python.exe scripts\verify_phase3_metrics.py            # Phase 3: Synthetic language metric proofs
.venv\Scripts\python.exe scripts\run_phase4_tier_a.py                # Phase 4: 10-seed M1 REINFORCE vs M2 Gumbel
.venv\Scripts\python.exe scripts\run_phase5_game2.py                 # Phase 5: 5-seed M3 MAPPO/IPPO & M4 TarMAC
.venv\Scripts\python.exe scripts\run_phase6_cultural.py              # Phase 6: M5 Populations & M6 Iterated Learning
.venv\Scripts\python.exe scripts\run_phase7_tier_b.py                # Phase 7: 5-seed CUB-200 unseen species study
.venv\Scripts\python.exe scripts\run_phase8_tuning_and_ablations.py  # Phase 8: 120 Optuna trials + 9 ablations + leaderboard
.venv\Scripts\python.exe scripts\run_phase9_analysis.py              # Phase 9: Interpretability, template R², Zipf, RSA
.venv\Scripts\python.exe scripts\export_phase10_artifacts.py         # Phase 10: Export <50 MB demo pack + fp16 weights
```

---

## Limitations & Roadmap

- **Approximate Real-Image Ground Truth:** CUB-200-2011 class-level dominant attributes match individual photos `60.61%` of the time; hence visual embedding TopSim (`0.22–0.33`) is a cleaner fidelity signal than 7-factor TopSim (`0.17–0.22`).
- **Small Simulation Scale:** Agents are compact GRUs (`hidden_dim` `128–256`) operating in controlled games rather than open-ended physical or LLM ecosystems.
- **5-Seed Exact Wilcoxon Floor:** On 5-seed benchmarks (Tier B and Game 2), two-sided Wilcoxon cannot go below $p = 2/2^5 = 0.0625$, so non-overlapping 95% bootstrap CIs complement paired tests.
- **Future Roadmap:** Add Tier C (`Shapes3D` continuous visual factors), heterogeneous-capacity speaker/listener communities, and multi-round interactive dialogue.

---

## Key Citations

- **Brighton & Kirby (2006).** *Understanding linguistic evolution by visualizing the emergence of topographic mappings.* Artificial Life, 12(2).
- **Wah et al. (2011).** *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech CNS-TR-2011-001.
- **Jang, Gu & Poole (2017).** *Categorical Reparameterization with Gumbel-Softmax.* ICLR 2017.
- **Lazaridou et al. (2018).** *Emergence of Linguistic Communication from Referential Games with Symbolic and Pixel Input.* ICLR 2018.
- **Das et al. (2019).** *TarMAC: Targeted Multi-Agent Communication.* ICML 2019.
- **Li & Bowling (2019).** *Ease-of-Teaching and Language Structure from Emergent Communication.* NeurIPS 2019.
- **Chaabouni et al. (2020).** *Compositionality and Generalization in Emergent Languages.* ACL 2020.
- **Ren et al. (2020).** *Compositional Languages Emerge in a Neural Iterated Learning Model.* ICLR 2020.
- **Yu et al. (2022).** *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.* NeurIPS 2022.
- **Chaabouni et al. (2022).** *Emergent Communication at Scale.* ICLR 2022.
- **Kharitonov et al. (2019).** *EGG: a toolkit for research on Emergence of lanGuage in Games.* EMNLP 2019 *(consulted conceptually; all LEXICON algorithms are implemented from scratch).*

---

## License & Author

Released under the **[MIT License](LICENSE)**. Built by **Baranikumar** (Final-Year B.Tech CS, AI/ML Specialization). Full scientific write-up in [`reports/REPORT.md`](reports/REPORT.md) and [`reports/MODEL_CARD.md`](reports/MODEL_CARD.md).
