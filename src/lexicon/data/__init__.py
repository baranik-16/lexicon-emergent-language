"""Data generators, CUB-200-2011 loader, embeddings, and compositional splits."""

from lexicon.data.cub import (
    OFFICIAL_CALTECH_RECORD_URL,
    OFFICIAL_CUB_TGZ_URL,
    CUBDownloadBlockedError,
    CUBMetadata,
    build_cub_class_splits,
    download_and_extract_cub,
    extract_or_load_cub_embeddings,
    format_manual_cub_guide,
    parse_and_derive_cub_factors,
    verify_cub_directory,
)
from lexicon.data.splits import (
    TierASplits,
    TierBSplits,
    build_tier_a_splits,
    load_tier_b_splits,
)
from lexicon.data.tier_a import TierADataset, generate_tier_a, pairwise_hamming_distance

__all__ = [
    "CUBDownloadBlockedError",
    "CUBMetadata",
    "OFFICIAL_CALTECH_RECORD_URL",
    "OFFICIAL_CUB_TGZ_URL",
    "TierADataset",
    "TierASplits",
    "TierBSplits",
    "build_cub_class_splits",
    "build_tier_a_splits",
    "download_and_extract_cub",
    "extract_or_load_cub_embeddings",
    "format_manual_cub_guide",
    "generate_tier_a",
    "load_tier_b_splits",
    "parse_and_derive_cub_factors",
    "pairwise_hamming_distance",
    "verify_cub_directory",
]
