# Emergent Language Metrics Explained (`metrics_explained.md`)

When two neural agents solve a cooperative task using discrete symbols (`◆ ● ▲ ■`), **high task accuracy alone does not mean they invented a human-like language**. With enough symbols, agents can succeed using an unstructured **holistic hash table** — memorising an arbitrary code for every seen object while failing on new combinations or new partners.

The **LEXICON** metrics library (`src/lexicon/metrics/`) measures *how* a protocol organises meaning, structure, efficiency, and social interoperability.

---

## 1. Compositional vs. Holistic Protocols at a Glance

```mermaid
flowchart LR
    subgraph Compositional["Structured Compositional Protocol"]
        C1["Crimson Circle  →  ◆ ●"]
        C2["Crimson Square  →  ◆ ■"]
        C3["Cobalt Circle   →  ▲ ●"]
        C4["Cobalt Square   →  ▲ ■  (Zero-Shot!)"]
    end

    subgraph Holistic["Unstructured Holistic Code"]
        H1["Crimson Circle  →  ★ ▼"]
        H2["Crimson Square  →  ● ◈"]
        H3["Cobalt Circle   →  ■ ◆"]
        H4["Cobalt Square   →  ? ?  (Cannot Generalise)"]
    end
```

- In a **compositional** protocol, message parts systematically correspond to meaning parts (`pos 0` = colour, `pos 1` = shape). Nearby meanings produce nearby messages, enabling zero-shot generalisation to held-out combinations.
- In a **holistic** code, every distinct object gets a unique arbitrary string: training accuracy is `100%`, yet held-out accuracy and structural scores collapse.

---

## 2. Core Structure Metrics

### 2.1 Topographic Similarity (`topsim`)
- **Intuition:** *Do similar objects get similar-sounding names?*
- **Definition (Brighton & Kirby, 2006; Lazaridou et al., 2018):** Spearman rank correlation $\rho \in [-1, 1]$ across all object pairs $(x_i, x_j)$ between:
  1. **Meaning distance** $d_{\mathcal{X}}(x_i, x_j)$ — factor Hamming distance (Tier A & CUB derived factors) or ResNet-50 cosine distance (Tier B continuous check).
  2. **Message distance** $d_{\mathcal{M}}(m_i, m_j)$ — exact Levenshtein edit distance over active symbol sequences.
- **Range:** `1.0` for an exact order-preserving factor-to-position code; `~0.0` for random or holistic codes; explicitly set to `0.0` (`is_degenerate=True`) when a speaker collapses to a single constant message.

### 2.2 Positional Disentanglement (`posdis`)
- **Intuition:** *Does each slot in the message talk about one specific attribute (like fixed word order)?*
- **Definition (Chaabouni et al., 2020):** For each non-constant message position $j$ with entropy $H(S_j) > 0$, let $A_{f_1}$ and $A_{f_2}$ be the two attributes sharing the highest Mutual Information $I(S_j; A_f)$ with symbol $S_j$:
  $$\text{posdis}_j = \frac{I(S_j; A_{f_1}) - I(S_j; A_{f_2})}{H(S_j)}$$
  Averaged over active positions $j$.
- **Range:** `[0, 1]`. Scores `1.0` when every position exclusively tracks a single factor.

### 2.3 Bag-of-Symbols Disentanglement (`bosdis`)
- **Intuition:** *Does each vocabulary symbol carry a dedicated attribute meaning regardless of word order?*
- **Definition (Chaabouni et al., 2020):** Replaces position $S_j$ with per-symbol count $N_w(m)$ across the message:
  $$\text{bosdis}_w = \frac{I(N_w; A_{f_1}) - I(N_w; A_{f_2})}{H(N_w)}$$
  Averaged over active symbols $w$ with $H(N_w) > 0$.

---

## 3. Why Reporting One Metric Alone Is Dangerous (Metric Pitfalls)

```mermaid
flowchart TD
    L["Invented Language Table\n(Objects → Messages)"] --> T["TopSim"]
    L --> P["PosDis"]
    L --> B["BosDis"]
    L --> H["Homonymy & Held-Out Acc"]
    T --> D{"Cross-Metric Diagnosis"}
    P --> D
    B --> D
    H --> D
```

Different structural regimes separate cleanly **only when all metrics are read together**:

| Language Archetype | `TopSim` | `PosDis` | `BosDis` | `Homonymy` | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dedicated Morphemes + Fixed Syntax** | `1.00` | `1.00` | `1.00` | `1.0` | Full compositional grammar + lexicon |
| **Positional Digit Syntax** (`"1234"` vs `"2341"`) | `~0.90` | `1.00` | `0.00` | `1.0` | Position encodes role; symbol reuse creates Levenshtein shift shortcuts (`"1234"→"2341"` edit dist 2 vs Hamming 4) |
| **Free-Word-Order Morphemes** | `~0.48` | `~0.00` | `1.00` | `1.0` | Compositional words without fixed positional syntax |
| **Single-Factor Partial Code** *(Pitfall!)* | `> 0.3` | `1.0` | `1.0` | `High!` | Agent encodes *only 1 attribute* cleanly and ignores the rest — caught immediately by high homonymy & low accuracy! |
| **Holistic Lookup Table** | `~0.0` | `~0.0` | `~0.0` | `1.0` | High train accuracy, poor zero-shot compositional generalisation |

---

## 4. Information, Efficiency & Ambiguity Metrics

- **Message Entropy $H(M)$ & Mutual Information $I(X; M)$:** Quantifies how many bits of meaning pass through the discrete bottleneck (`max = log2(N)` bits).
- **Vocabulary Usage:** Fraction of available content symbols actively used by the speaker.
- **Synonymy (`synonymy_msgs_per_meaning`):** Mean number of distinct messages emitted for the same meaning (e.g., under stochastic sampling or across different photographs of the same bird species).
- **Homonymy (`homonymy_meanings_per_msg`):** Mean number of distinct meanings colliding onto the same message (`1.0` = unambiguous; `N` = total collapse).
- **Zipf Diagnostics (`zipf_slope`, `length_frequency_spearman`):** Checks whether symbol rank-frequency follows a power law and whether frequent messages are shorter when `<EOS>` variable-length messaging is active.

---

## 5. Social Interoperability: Cross-Play Matrix

Given $K$ independently trained (or population-trained) Speaker–Listener pairs $(S_i, L_i)$, the **Cross-Play Matrix** evaluates every pairing $A_{ij} = \text{Acc}(S_i, L_j)$:
- **Diagonal ($i = j$):** Self-play accuracy with one's training partner.
- **Off-Diagonal ($i \ne j$):** Zero-shot interoperability between strangers.
  - Independent two-agent RL runs typically invent incompatible private dialects ($A_{i \ne j} \approx 1/C$ chance), whereas shared population pressure can align an entire community onto a shared convention.
