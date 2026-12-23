# Project LEXICON — Build & Research Progress (`PROGRESS.md`)

> Updated at the end of every phase before committing and pushing. Start every new session by reading this file and `docs/decisions.md`.

## Phase Checklist

- [x] **Implementation Plan** — Approved architecture covering Phases 0–14.
- [x] **Phase 0: Scaffold, Tooling and Git** — Repository structure, `.venv` with CUDA PyTorch (`torch 2.14.1+cu126`), pinned `requirements.txt`, config/seed/logging utilities, pre-registered `docs/decisions.md`, `ruff` + `pytest` green (`667587e`).
- [x] **Phase 1: Data Acquisition, Embeddings and Factor Structure** — Tier A (`4,096` objects, $F=4, V=8$), official CUB-200-2011 (`11,788` images, `200` species, `312` attributes across `28` groups), frozen ResNet-50 `float16` embeddings `(11788, 2048)`, 7-group approximate factor derivation (`0.606` within-species image agreement), disjoint species splits (`140/30/30`), `data/README.md`, and `results/audit/` plots & JSON.
- [ ] **Phase 2: Environments, Splits and Sanity Baselines** *(next)*
- [ ] **Phase 3: Language Metrics Library**
- [ ] **Phase 4: Referential Game — REINFORCE and Gumbel-Softmax**
- [ ] **Phase 5: Guide-and-Navigate — MAPPO, IPPO and Attention Comms**
- [ ] **Phase 6: Populations and Iterated Learning**
- [ ] **Phase 7: Real Images (Tier B — CUB-200-2011)**
- [ ] **Phase 8: Tuning, Ablations and Model Selection**
- [ ] **Phase 9: Language Analysis and Interpretability**
- [ ] **Phase 10: Demo Pack and FastAPI Service**
- [ ] **Phase 11: Frontend Design System and Dark Mode Wipe**
- [ ] **Phase 12: Frontend Screens**
- [ ] **Phase 13: Motion Polish, UX Laws Audit, Accessibility, QA**
- [ ] **Phase 14: Screenshots, README, Report and Release (`v1.0.0`)**

## Latest Key Results
- **Phase 0 (`667587e`):** Pre-registered split policy and best-method rule documented in `docs/decisions.md`; CUDA RTX 4050 verified.
- **Phase 1:**
  - **Tier A:** `4,096` unique objects ($4 \times 8$), exact uniform marginals, 32-d one-hot representation.
  - **Tier B (CUB-200-2011):** `11,788` images across `200` bird species (`312` attributes in `28` groups); cached frozen ResNet-50 `IMAGENET1K_V2` embeddings of shape `(11788, 2048)` in `float16` (`0` NaNs).
  - **Derived 7-Factor Table:** `['has_wing_pattern', 'has_bill_shape', 'has_breast_pattern', 'has_back_pattern', 'has_belly_pattern', 'has_throat_color', 'has_breast_color']` yielding `134/200` distinct species factor vectors and `0.606` mean within-species image-level agreement.
  - **Class-Disjoint Splits:** Train `140` species (`8,250` imgs), Val `30` species (`1,767` imgs), Test `30` unseen species (`1,771` imgs).

## Open Issues
- None. Both Tier A and CUB-200-2011 (`data/processed/cub_resnet50_fp16.npz`) are verified and ready.

## Exact Next Step
- Execute **Phase 2**: implement Referential Game (Tier A & Tier B), Guide-and-Navigate Gridworld (Game 2), leakage-free compositional & hard-pair splits, unit tests, and sanity baselines (`random speaker`, `no-comm listener`, `oracle listener`, `supervised upper bound`).
