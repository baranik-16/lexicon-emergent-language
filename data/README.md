# Data Documentation, Acquisition Protocol & Licensing (`data/README.md`)

This directory stores raw and processed datasets for **LEXICON**. Both `data/raw/` and `data/processed/` are **strictly git-ignored** so raw photographs and large tensor caches are never committed to version control.

---

## 1. Tier A — Procedural Factor-Value Objects (No Download Required)

- **Generator:** [`src/lexicon/data/tier_a.py`](../src/lexicon/data/tier_a.py)
- **Structure:** Exact Cartesian product of $F$ discrete attributes (default $F = 4$: `shape`, `color`, `pattern`, `size`; configurable $F \in [3..6]$) each taking $V$ values (default $V = 8$; configurable $V \in [4..10]$), yielding $8^4 = 4{,}096$ objects encoded as $32$-dimensional concatenated one-hot vectors.
- **Ground-Truth Metric:** Exact factor-level Hamming distance $d_H(x, x') \in \{0, \dots, F\}$.
- **Licence:** 100% synthetic procedural data generated deterministically from a random seed; released under this repository's MIT License.

---

## 2. Tier B — Caltech-UCSD Birds-200-2011 (`CUB-200-2011`)

### 2.1 Official Source & Citation
- **Official Repository Page (CaltechDATA):** https://data.caltech.edu/records/65de6-vp158
- **Direct Official Archive (`~1.15 GB`):** https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1
- **Contents:** $11{,}788$ photographs across $200$ bird species, annotated with $312$ binary visual attributes grouped into $28$ morphological/chromatic categories (`has_bill_shape::*`, `has_wing_color::*`, `has_size::*`, `has_shape::*`, etc.) and continuous class-level attribute certainty scores (`class_attribute_labels_continuous.txt`).
- **Citation:**
  > Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. Computation & Neural Systems Technical Report `CNS-TR-2011-001`, California Institute of Technology.

### 2.2 Dataset & Pretrained Weights Terms / Licensing Guardrails
1. **CUB-200-2011 Image Terms:** As stated by the Caltech Vision Lab on the official dataset page, *"We do not own the copyrights to these images. Their use is restricted to non-commercial research and educational purposes."*
2. **Pretrained Feature Extractor (`torchvision` ResNet-50 `IMAGENET1K_V2`):** TorchVision code and model checkpoints are licensed under the **BSD 3-Clause License**; underlying ImageNet-1K training data carries non-commercial academic research terms.
3. **Strict Repository Policy:**
   - **Never commit** raw CUB photographs (`data/raw/`) or cached embeddings (`data/processed/`).
   - **Never bundle** CUB photographs into the committed `/artifacts` demo pack or committed UI screenshots (`docs/screenshots/`).
   - Committed artefacts and screenshots represent Tier B episodes via **generated semantic attribute cards and species common names** (e.g., *Black-footed Albatross — curved bill, large body, long-winged shape*), displaying local photographs only during un-committed local runs when `data/raw/CUB_200_2011/images/` is present on disk.

### 2.3 Automated & Manual Setup Steps

Run the Phase 1 preparation script from the project root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_phase1_data.py
```

If automated download is unavailable on your network, download `CUB_200_2011.tgz` manually from `https://data.caltech.edu/records/65de6-vp158` and extract it into `data\raw\` so the directory tree matches:

```text
Lexicon/
  data/
    raw/
      CUB_200_2011/
        images/                                    # 200 species folders, 11,788 .jpg files
        attributes/
          class_attribute_labels_continuous.txt    # 200 x 312 continuous class certainties
          image_attribute_labels.txt               # image-level binary attribute annotations
          certainties.txt
        attributes.txt                             # 312 named group::value definitions
        classes.txt                                # 200 species IDs & names
        images.txt                                 # 11,788 image IDs & relative paths
        image_class_labels.txt                     # image -> species mapping
        train_test_split.txt
        bounding_boxes.txt
    processed/
      cub_resnet50_fp16.npz                        # cached (11788, 2048) float16 embeddings
      cub_derived_factors.json                     # 7-group approximate factor metadata & splits
```

---

## 3. Derived Factor Structure Rule (Approximate Ground Truth)

To evaluate compositional metrics (`topsim`, `posdis`, `bosdis`, Mutual Information) on real bird photographs, `parse_and_derive_cub_factors` deterministically selects **7 attribute groups** from the 28 CUB groups:
1. Filter groups to moderate cardinality $4 \le |\mathcal{G}| \le 15$ so each axis has a compact, interpretable set of values.
2. Enforce morphological diversity by capping pure `*_color` groups at $\le 2$, ensuring shape, size, pattern, and structural anatomy are represented alongside plumage colour.
3. Rank eligible groups by $\text{quality} = \text{mean\_dominance\_ratio} \times \text{normalized\_class\_entropy} \times (\text{mean\_peak\_certainty}/100)$, assigning each of the 200 species its `argmax` attribute value per group.
4. Audit within-class image-level agreement from `image_attribute_labels.txt` and report it in `results/audit/audit_summary.json` — explicitly acknowledging that real biological categories exhibit within-species polymorphism, sexual dimorphism, and viewpoint occlusion.
