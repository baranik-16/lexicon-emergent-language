"""Phase 3 CLI: verify all language metrics on synthetic benchmark languages and save comparison table."""

from __future__ import annotations

import json

import pandas as pd

from lexicon.data import generate_tier_a
from lexicon.metrics import analyze_language, generate_synthetic_benchmark_languages
from lexicon.utils import RESULTS_DIR, seed_everything


def main() -> int:
    seed_everything(42)
    # Use F=4, V=6 (1,296 objects, V_vocab = 24) so holistic & compositional tables evaluate in <1s
    ds = generate_tier_a(num_attributes=4, num_values=6, seed=42)
    languages, vocab_size = generate_synthetic_benchmark_languages(
        factors=ds.factors,
        num_values=ds.num_values,
        seed=42,
    )

    rows: list[dict] = []
    for name, msg_table in languages.items():
        report = analyze_language(
            factors=ds.factors,
            messages=msg_table,
            vocab_size=vocab_size,
            factor_cardinalities=[ds.num_values] * ds.num_attributes,
            attribute_names=ds.attribute_names,
            value_names=ds.value_names,
            use_eos=False,
            topsim_max_samples=None,  # exact over all 1,296 objects
            seed=42,
        )
        m = report["metrics"]
        rows.append(
            {
                "language": name,
                "topsim": round(m["topsim"], 4),
                "posdis": round(m["posdis"], 4),
                "bosdis": round(m["bosdis"], 4),
                "composite_structure": round(m["composite_structure"], 4),
                "message_entropy_bits": round(m["message_entropy_bits"], 3),
                "vocab_usage": round(m["vocab_usage"], 4),
                "distinct_messages": m["distinct_messages"],
                "synonymy": round(m["synonymy_msgs_per_meaning"], 3),
                "homonymy": round(m["homonymy_meanings_per_msg"], 3),
                "collision_rate": round(m["collision_rate"], 4),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "synthetic_metrics_verification.csv"
    json_path = RESULTS_DIR / "synthetic_metrics_verification.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== PHASE 3 SYNTHETIC LANGUAGE METRICS DEMO TABLE ===")
    print(df.to_string(index=False))
    print(f"\nSaved verification table to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
