# Project LEXICON — Build & Research Progress (`PROGRESS.md`)

> Updated at the end of every phase before committing and pushing. Start every new session by reading this file and `docs/decisions.md`.

## Phase Checklist

- [x] **Implementation Plan** — Approved architecture covering Phases 0–14.
- [x] **Phase 0: Scaffold, Tooling and Git** — Repository structure, `.venv` with CUDA PyTorch (`torch 2.14.1+cu126`), pinned `requirements.txt`, config/seed/logging utilities, pre-registered `docs/decisions.md`, `ruff` + `pytest` green.
- [ ] **Phase 1: Data Acquisition, Embeddings and Factor Structure** *(next)*
- [ ] **Phase 2: Environments, Splits and Sanity Baselines**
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
- Pre-registered data split policy and best-method selection rule documented in `docs/decisions.md`.
- Verified Phase 0 scaffold (`5/5` unit tests passing, `ruff` clean, CUDA GPU available via `torch 2.14.1+cu126`).

## Open Issues
- None. CUB-200-2011 availability/download will be checked in Phase 1.

## Exact Next Step
- Execute **Phase 1**: implement Tier A procedural factor-value generator, execute CUB-200-2011 acquisition/verification protocol, extract frozen ResNet-50 `float16` embeddings, derive 7-group approximate factor structure, build disjoint species splits, and populate `results/audit/` + `data/README.md`.
