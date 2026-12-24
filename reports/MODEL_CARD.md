# Model Card — LEXICON Emergent Communication Agents (`MODEL_CARD.md`)

## 1. Model Details

- **Project:** LEXICON — Emergent Communication in Multi-Agent Reinforcement Learning (`v1.0.0`)
- **Author:** Baranikumar (B.Tech CS, AI/ML Specialization)
- **License:** MIT License (code & trained demo weights); underlying CUB-200-2011 dataset is for non-commercial academic research only.
- **Architecture Families (Implemented From Scratch in PyTorch):**
  - *Game 1 Referential Agents (`ReferentialSpeaker`, `ReferentialListener`):* Lightweight 1-layer GRU encoders/decoders (`hidden_dim` `192–256`, `embed_dim = 64`), outputting strictly discrete messages $m \in \{0, \dots, V-1\}^L$ (`V=16` on Tier A, `V=20` on Tier B, `L=4`, `<EOS>=0`). Exported demo weights in `/artifacts/weights/*.pt` are `fp16`-cast checkpoints (`0.38–1.24 MB` each).
  - *Game 2 Guide-and-Navigate Agents (`GuidePolicy`, `WalkerPolicy`, `TarMAC`):* MLP/GRU Guide emitting discrete tokens (`V=12`, `L=2..6`) and FiLM-conditioned Walkers with optional scaled dot-product signature-key attention.

---

## 2. Intended Use & Out-of-Scope Uses

- **Intended Use:** Academic research, educational exploration, and interactive visualization of emergent discrete communication protocols, compositionality metrics, cultural transmission bottlenecks, and multi-agent social interoperability.
- **Out-of-Scope Uses:** Not intended for production ornithological species identification, safety-critical robotics, real-world natural language processing, or deployment outside simulated referential/gridworld testbeds.

---

## 3. Training & Evaluation Data

| Benchmark | Source | Split Protocol (Zero Leakage) | Preprocessing & Licensing Notes |
| :--- | :--- | :--- | :--- |
| **Tier A (Symbolic)** | Deterministic procedural generator (`F=4, V=8`, `4,096` objects) | `80%` train (`3,276`), `10%` val (`410`), `10%` held-out test (`410`) + `hard_pairs` subspace hold-out | Exact one-hot vectors; MIT licensed |
| **Tier B (`CUB-200-2011`)** | Caltech-UCSD Birds-200-2011 (`11,788` photos, `200` species) | Strictly species-disjoint `140` train / `30` val / `30` unseen test species | Frozen `torchvision` ResNet-50 `IMAGENET1K_V2` `(2048,)` features; **no raw photographs are redistributed** in `/artifacts` or screenshots. |
| **Game 2 (Gridworld)** | Vectorized $7\times 7$ multi-landmark simulator | Randomized landmark alcove permutations & walker spawns per episode | Synthetic coordinates & discrete actions |

---

## 4. Quantitative Evaluation Summary

All metrics below are locked multi-seed evaluations (`10` seeds Tier A; `5` seeds Tier B & Game 2) taken directly from [`results/leaderboard.csv`](../results/leaderboard.csv):

| Featured Model | Domain | Held-Out Test Acc | 95% Bootstrap CI | TopSim | PosDis | BosDis | Cross-Play / Comm Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M6_IteratedLearning`** | Tier A Symbolic | `98.35%` | `[98.06%, 98.63%]` | `0.2907` | `0.0583` | `0.3079` | `12.29%` (single-pair) |
| `M2_Gumbel` | Tier A Symbolic | `99.28%` | `[99.18%, 99.38%]` | `0.2144` | `0.0189` | `0.1126` | `12.21%` |
| `M5_Pop_N4_Reset` | Tier A Symbolic | `98.64%` | `[98.52%, 98.74%]` | `0.2192` | `0.0309` | `0.1404` | **`98.65%`** (within society) |
| **`M6_Iterated_B280`** | Tier B CUB-200 Unseen Birds | **`69.18%`** | `[68.70%, 69.87%]` | `0.1661` (fac) / `0.3122` (emb) | `0.0141` | `0.0697` | `11.85%` |
| `M5_Pop_N4_Reset` | Tier B CUB-200 Unseen Birds | `60.38%` | `[59.83%, 60.93%]` | `0.1813` (fac) / `0.2852` (emb) | `0.0192` | `0.0631` | **`60.45%`** |
| `M3_MAPPO_1W` | Game 2 Gridworld | `99.76%` | `[99.49%, 99.96%]` | `0.5860` | `0.5617` | `0.4127` | `+84.72%` vs shuffled |
| `M4_TarMAC_2W` | Game 2 Gridworld (2W) | `98.89%` | `[98.07%, 99.57%]` | `0.4871` | `0.2537` | `0.2786` | `+76.03%` vs shuffled |

---

## 5. Caveats, Limitations & Ethical Considerations

- **No Human-Readable Guarantee:** Emergent neural codes optimise discriminative success, not linguistic transparency. Even `M6` relies on autoregressive prefix-tree branching rather than clean slot-by-slot grammar (`PosDis = 0.058`).
- **Approximate Ornithological Labels:** CUB-200-2011 species-level dominant attributes agree with individual photos `60.61%` of the time; low factor-based `PosDis` on CUB reflects both visual richness and label approximation.
- **Privacy & Content Safety:** No human subjects, personally identifiable information (PII), or copyrighted photographs are stored in the repository or demo pack. All Tier B live Playground inference runs on 200 anonymized species centroid embeddings (`tierB_species_prototypes_fp16.npz`, `0.8 MB`) paired with public ornithological trait tables.
- **Compute Footprint:** All 311 runs and 120 Optuna trials were executed locally on a single consumer laptop GPU (`NVIDIA RTX 4050 Laptop GPU`) in minutes per phase, keeping energy consumption low and full reproduction accessible to students.
