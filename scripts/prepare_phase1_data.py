"""Phase 1 CLI: verify/download CUB-200-2011, extract frozen ResNet-50 fp16 embeddings, derive factors, and save audit figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lexicon.data import (
    CUBDownloadBlockedError,
    build_cub_class_splits,
    download_and_extract_cub,
    extract_or_load_cub_embeddings,
    generate_tier_a,
    pairwise_hamming_distance,
    parse_and_derive_cub_factors,
)
from lexicon.data.cub import download_cub_archive_only, ensure_resnet50_weights_cached
from lexicon.utils import (
    CONFIGS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    get_logger,
    load_config,
    seed_everything,
)


def _save_tier_a_audit_plot(factors: np.ndarray, attr_names: list[str], out_path: Path) -> None:
    num_attrs = factors.shape[1]
    num_vals = int(factors.max()) + 1
    counts = np.zeros((num_attrs, num_vals), dtype=np.int64)
    for f in range(num_attrs):
        counts[f] = np.bincount(factors[:, f], minlength=num_vals)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    im = axes[0].imshow(counts, aspect="auto", cmap="Blues")
    axes[0].set_yticks(range(num_attrs), labels=attr_names)
    axes[0].set_xticks(range(num_vals), labels=[f"v{i}" for i in range(num_vals)])
    axes[0].set_title("Tier A Marginal Value Counts (Exact Uniformity)")
    axes[0].set_xlabel("Value Index")
    plt.colorbar(im, ax=axes[0], shrink=0.85, label="Objects")

    sample_dists = pairwise_hamming_distance(factors[:512]).ravel()
    dist_bins = np.bincount(sample_dists, minlength=num_attrs + 1)
    axes[1].bar(range(num_attrs + 1), dist_bins / dist_bins.sum(), color="#2563eb", alpha=0.88)
    axes[1].set_xticks(range(num_attrs + 1))
    axes[1].set_xlabel("Factor Hamming Distance")
    axes[1].set_ylabel("Pairwise Fraction")
    axes[1].set_title("Tier A Pairwise Meaning Distance Distribution")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _save_cub_audit_plots(
    metadata,
    embeddings: np.ndarray,
    class_splits: dict[str, np.ndarray],
    audit_dir: Path,
    seed: int = 42,
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Images per class across splits
    imgs_per_class = np.bincount(metadata.image_class_idx, minlength=len(metadata.class_names))
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=160)
    split_colors = {"train": "#2563eb", "val": "#d97706", "test": "#059669"}
    for split_name, cls_idxs in class_splits.items():
        ax.scatter(
            cls_idxs,
            imgs_per_class[cls_idxs],
            s=18,
            alpha=0.85,
            color=split_colors[split_name],
            label=f"{split_name.capitalize()} ({len(cls_idxs)} species, {int(imgs_per_class[cls_idxs].sum())} imgs)",
        )
    ax.set_title("CUB-200-2011 Images per Species Across Disjoint Class Splits")
    ax.set_xlabel("Species Index (0..199)")
    ax.set_ylabel("Photograph Count")
    ax.set_ylim(0, max(70, int(imgs_per_class.max()) + 5))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(audit_dir / "cub_images_per_class.png")
    plt.close(fig)

    # 2. Factor group consistency & noise diagnostic
    groups_short = [g.replace("has_", "") for g in metadata.selected_groups]
    dom_ratios = [d["mean_dominance_ratio"] for d in metadata.group_diagnostics]
    img_agreements = [d.get("within_class_image_agreement", 0.0) for d in metadata.group_diagnostics]
    norm_entropies = [d["normalized_class_entropy"] for d in metadata.group_diagnostics]

    x = np.arange(len(groups_short))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=160)
    ax.bar(x - width, img_agreements, width=width, label="Within-Species Image Agreement", color="#2563eb")
    ax.bar(x, dom_ratios, width=width, label="Class Dominant Mass Ratio", color="#059669")
    ax.bar(x + width, norm_entropies, width=width, label="Normalized Entropy Across Species", color="#7c3aed")
    ax.set_xticks(x, labels=groups_short, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score in [0, 1]")
    ax.set_title("CUB-200-2011 Derived 7-Factor Ground-Truth Audit (Consistency vs Diversity)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(audit_dir / "cub_factor_consistency.png")
    plt.close(fig)

    # 3. UMAP of frozen ResNet-50 embeddings coloured by top-2 derived factors (subsampled for crispness & speed)
    import umap

    rng = np.random.default_rng(seed)
    sample_size = min(3000, embeddings.shape[0])
    sample_idx = np.sort(rng.choice(embeddings.shape[0], size=sample_size, replace=False))
    sample_emb = embeddings[sample_idx].astype(np.float32)
    reducer = umap.UMAP(n_neighbors=20, min_dist=0.18, metric="cosine", random_state=seed)
    coords = reducer.fit_transform(sample_emb)

    sample_classes = metadata.image_class_idx[sample_idx]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    for plot_i, factor_col in enumerate([0, 1]):
        g_name = metadata.selected_groups[factor_col].replace("has_", "")
        val_labels = metadata.group_value_names[factor_col]
        img_factor_vals = metadata.class_factors[sample_classes, factor_col]
        cmap = plt.get_cmap("tab10")
        unique_vals = np.unique(img_factor_vals)
        for u_i, val_id in enumerate(unique_vals):
            mask = img_factor_vals == val_id
            axes[plot_i].scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=8,
                alpha=0.68,
                color=cmap(u_i % 10),
                label=val_labels[int(val_id)][:18],
            )
        axes[plot_i].set_title(f"ResNet-50 UMAP coloured by `{g_name}`")
        axes[plot_i].set_xlabel("UMAP-1")
        axes[plot_i].set_ylabel("UMAP-2")
        axes[plot_i].legend(markerscale=2.0, fontsize=7.5, loc="best", framealpha=0.85)

    fig.tight_layout()
    fig.savefig(audit_dir / "cub_embeddings_umap.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and audit Phase 1 Tier A and Tier B (CUB) data.")
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "default.yaml")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download CUB_200_2011.tgz and cache ResNet-50 weights without running processing.",
    )
    args = parser.parse_args()

    if args.download_only:
        try:
            download_cub_archive_only(RAW_DATA_DIR)
            ensure_resnet50_weights_cached(PROCESSED_DATA_DIR / ".torch_cache")
        except CUBDownloadBlockedError as blocked:
            print(str(blocked), file=sys.stderr)
            return 2
        return 0

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    logger = get_logger("lexicon.phase1")
    audit_dir = RESULTS_DIR / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tier A generation & audit
    tier_a = generate_tier_a(
        num_attributes=int(cfg["tier_a"]["num_attributes"]),
        num_values=int(cfg["tier_a"]["num_values"]),
        seed=seed,
    )
    _save_tier_a_audit_plot(tier_a.factors, tier_a.attribute_names, audit_dir / "tier_a_factor_balance.png")
    logger.info(
        "Tier A verified: F=%d, V=%d, objects=%d, input_dim=%d",
        tier_a.num_attributes,
        tier_a.num_values,
        tier_a.num_objects,
        tier_a.input_dim,
    )

    # 2. Tier B CUB-200-2011 acquisition / verification
    try:
        cub_dir = download_and_extract_cub(RAW_DATA_DIR)
    except CUBDownloadBlockedError as blocked:
        print(str(blocked), file=sys.stderr)
        return 2

    metadata = parse_and_derive_cub_factors(
        cub_dir=cub_dir,
        num_groups=int(cfg["tier_b"]["num_factor_groups"]),
        compute_image_consistency=True,
    )
    class_splits = build_cub_class_splits(
        num_classes=len(metadata.class_names),
        train_classes=int(cfg["tier_b"]["train_classes"]),
        val_classes=int(cfg["tier_b"]["val_classes"]),
        test_classes=int(cfg["tier_b"]["test_classes"]),
        seed=int(cfg["tier_b"]["split_seed"]),
    )

    cache_path = PROCESSED_DATA_DIR / "cub_resnet50_fp16.npz"
    emb_bundle = extract_or_load_cub_embeddings(
        metadata=metadata,
        cache_path=cache_path,
        class_splits=class_splits,
        batch_size=args.batch_size,
        device=str(cfg["project"]["device"]),
    )
    embeddings = emb_bundle["embeddings"]

    # Save derived factor metadata to data/processed for fast loading in later phases
    derived_meta_path = PROCESSED_DATA_DIR / "cub_derived_factors.json"
    derived_payload = {
        "selected_groups": metadata.selected_groups,
        "group_value_names": metadata.group_value_names,
        "class_names": metadata.class_names,
        "class_factors": metadata.class_factors.tolist(),
        "splits": {k: v.tolist() for k, v in class_splits.items()},
        "group_diagnostics": metadata.group_diagnostics,
    }
    derived_meta_path.write_text(json.dumps(derived_payload, indent=2), encoding="utf-8")

    # Save audit figures
    logger.info("Generating CUB audit plots and UMAP projection in %s ...", audit_dir)
    _save_cub_audit_plots(metadata, embeddings, class_splits, audit_dir, seed=seed)

    imgs_per_class = np.bincount(metadata.image_class_idx, minlength=len(metadata.class_names))
    split_img_counts = {
        split_name: int(np.isin(metadata.image_class_idx, cls_ids).sum())
        for split_name, cls_ids in class_splits.items()
    }
    unique_factor_tuples = int(len(np.unique(metadata.class_factors, axis=0)))
    mean_img_agreement = float(
        np.mean([d.get("within_class_image_agreement", 0.0) for d in metadata.group_diagnostics])
    )

    audit_summary = {
        "tier_a": {
            "num_attributes": tier_a.num_attributes,
            "num_values": tier_a.num_values,
            "num_objects": tier_a.num_objects,
            "one_hot_dim": tier_a.input_dim,
            "attribute_names": tier_a.attribute_names,
        },
        "tier_b_cub": {
            "num_images": int(len(metadata.image_ids)),
            "num_classes": int(len(metadata.class_names)),
            "num_binary_attributes": int(len(metadata.attribute_names)),
            "num_total_attribute_groups": int(len(metadata.all_group_stats)),
            "images_per_class_min": int(imgs_per_class.min()),
            "images_per_class_median": float(np.median(imgs_per_class)),
            "images_per_class_max": int(imgs_per_class.max()),
            "embedding_backbone": "torchvision.models.resnet50(IMAGENET1K_V2, frozen)",
            "embedding_shape": list(embeddings.shape),
            "embedding_dtype": str(embeddings.dtype),
            "embedding_nan_count": int(np.isnan(embeddings).sum()),
            "class_splits": {
                k: {"num_classes": int(len(v)), "num_images": split_img_counts[k]}
                for k, v in class_splits.items()
            },
            "derived_factor_structure": {
                "num_selected_groups": len(metadata.selected_groups),
                "selected_groups": metadata.selected_groups,
                "group_cardinalities": [len(v) for v in metadata.group_value_names],
                "unique_class_factor_combinations_out_of_200": unique_factor_tuples,
                "mean_within_class_image_agreement": round(mean_img_agreement, 4),
                "groups": metadata.group_diagnostics,
            },
        },
    }
    summary_path = audit_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 DATA VERIFICATION SUMMARY ===")
    print(f"Tier A: {tier_a.num_objects} objects ({tier_a.num_attributes} attrs x {tier_a.num_values} vals, dim={tier_a.input_dim})")
    print(
        f"Tier B (CUB-200-2011): {len(metadata.image_ids)} images, {len(metadata.class_names)} classes, "
        f"{len(metadata.attribute_names)} attributes across {len(metadata.all_group_stats)} groups"
    )
    print(f"Embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}, NaNs={int(np.isnan(embeddings).sum())}")
    print(
        f"Derived Factors: {len(metadata.selected_groups)} groups {metadata.selected_groups}, "
        f"{unique_factor_tuples}/200 distinct class factor vectors, "
        f"mean within-class image agreement = {mean_img_agreement:.3f}"
    )
    print(f"Class Splits: {audit_summary['tier_b_cub']['class_splits']}")
    print(f"Saved audit summary to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
