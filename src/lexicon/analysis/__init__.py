"""Symbol interpretability, Zipfian statistics, and compositional residual analysis."""

from lexicon.analysis.interpretability import (
    SYMBOL_GLYPHS,
    analyze_homonym_locality_and_synonyms,
    build_symbol_legend,
    compare_languages_across_seeds,
    quantify_compositional_template_fit,
    symbol_visual_identity,
)

__all__ = [
    "SYMBOL_GLYPHS",
    "analyze_homonym_locality_and_synonyms",
    "build_symbol_legend",
    "compare_languages_across_seeds",
    "quantify_compositional_template_fit",
    "symbol_visual_identity",
]
