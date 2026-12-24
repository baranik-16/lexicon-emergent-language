# Phase 7 Empirical Analysis — Real Photographs (`CUB-200-2011` Unseen Bird Species, 5 Seeds)

## 1. Main Results (`140` Train / `30` Val / `30` Unseen Test Species, $C=8, V=20, L=4$)

| Method / Bound | Seen Species Train Acc | Unseen Val Acc | **Unseen Test Species Acc (95% CI)** | Visual Emb TopSim | 7-Factor TopSim | PosDis | BosDis | Stranger Cross-Play |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Sanity: Chance ($1/8$)* | `0.1269` | `0.1269` | `0.1178` | — | — | — | — | — |
| *Sanity: 7-Factor Discrete Oracle* | `0.9416` | `0.5650` | `0.4806` | — | — | — | — | — |
| *Sanity: Continuous ResNet-50 Bound* | `0.9072` | `0.7491` | `0.7544` | — | — | — | — | — |
| **M1: REINFORCE + Baseline** | `0.6312` | `0.5707` | `0.5314 [0.4499, 0.5918]` | **`0.3314`** | **`0.2206`** | **`0.0238`** | **`0.0830`** | `0.1283` |
| **M2: Gumbel-Softmax ST** | **`0.8791`** | `0.6630` | `0.6290 [0.6187, 0.6389]` | `0.2180` | `0.1797` | `0.0097` | `0.0538` | `0.1463` |
| **M5: Population ($N=4$ + Resets)** | `0.7834` | `0.6355` | `0.6038 [0.5983, 0.6093]` | `0.2852` | `0.1813` | `0.0192` | `0.0631` | **`0.6045`** *(community)* |
| **M6: Iterated Learning ($B=280$)** | `0.8711` | **`0.7041`** | **`0.6918 [0.6870, 0.6988]`** | `0.3122` | `0.1661` | `0.0141` | `0.0697` | `0.1185` |

---

## 2. Scientific Findings & Comparison With Symbolic Tier A

1. **Cultural Iterated Learning (`M6`) Dramatically Boosts Zero-Shot Transfer to Unseen Biological Species:**
   - Standard two-agent Gumbel-Softmax (`M2`) reaches `87.91%` on the 140 training bird species but drops `25.0` points to `62.90%` on the 30 unseen test species due to overfitting onto species-specific shortcuts (`Visual Emb TopSim = 0.2180`).
   - Passing the language across 6 generations through a `280`-image transmission bottleneck (`M6`, ~2 images per training species) strips away idiosyncratic species codes, raising `Visual Emb TopSim` by **`+43.2%` (`0.2180 -> 0.3122`)** and driving zero-shot unseen-species accuracy up to **`69.18%` (`95% CI [68.70%, 69.88%]`)** — recovering **`91.7%` of the continuous 2048-d ResNet-50 upper bound (`75.44%`)** across a ~7-bit discrete symbol bottleneck!
2. **Emergent Visual Lexicons Outperform the 7-Factor Human Attribute Oracle (`69.18%` vs `48.06%`):**
   - When given only the 7 discretized human attribute groups, even an Oracle Listener reaches only `48.06%` on unseen species because 200 species overlap across 7 discrete categories (`134/200` unique profiles) and real bird photos vary across pose, sex, and lighting. Agents operating directly on ResNet-50 visual embeddings invent finer-grained taxonomic prototypes (`~140–170` distinct messages) that preserve richer visual distinctions.
3. **What Biological Traits Do Emergent Symbols Track?**
   - Position-by-trait Normalized Mutual Information (`results/tierB_trait_mi_heatmap.png`) reveals that `has_bill_shape` (curved, dagger, hooked seabird, cone, needle — the primary anatomical marker separating avian families/orders) is consistently the single highest-NMI ornithological group across positions (`NMI = 0.41` in M2, rising to **`0.5316`** at Position 0 under M6 Iterated Learning), alongside `throat_color` and `breast_color`.
4. **Honest Caveat on Approximate Ground-Truth Factors (`PosDis` & `BosDis` Near Zero):**
   - Unlike symbolic Tier A where ground-truth factors are orthogonal and noise-free, `PosDis` (`0.010–0.024`) and `BosDis` (`0.054–0.083`) against the 7 derived CUB attribute groups remain near zero for all methods, and `Visual Embedding TopSim` (`0.218–0.331`) consistently exceeds `7-Factor TopSim` (`0.166–0.221`). This confirms two things simultaneously: (a) the derived 7-group factor table is only an approximate projection (`60.61%` within-species photo consistency), and (b) over continuous visual manifolds, neural agents invent **topographically smooth prototype codes** (taxonomic clusters) rather than orthogonal slot-per-human-word feature checklists.
