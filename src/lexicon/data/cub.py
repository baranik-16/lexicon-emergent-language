"""Tier B: Caltech-UCSD Birds-200-2011 (CUB-200-2011) acquisition, factor derivation, and frozen embeddings."""

from __future__ import annotations

import os
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

from lexicon.utils.logging import get_logger
from lexicon.utils.seed import get_device

OFFICIAL_CALTECH_RECORD_URL = "https://data.caltech.edu/records/65de6-vp158"
OFFICIAL_CUB_TGZ_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
EXPECTED_NUM_IMAGES = 11788
EXPECTED_NUM_CLASSES = 200
EXPECTED_NUM_ATTRIBUTES = 312


class CUBDownloadBlockedError(RuntimeError):
    """Raised when automated CUB-200-2011 download fails and user guidance is required."""


@dataclass
class CUBMetadata:
    """Parsed metadata, derived factor table, and disjoint species splits for CUB-200-2011."""

    cub_dir: Path
    image_ids: np.ndarray  # (11788,) int64, 1-based CUB IDs
    image_rel_paths: list[str]  # length 11788
    image_class_idx: np.ndarray  # (11788,) int64 in [0, 199]
    class_names: list[str]  # length 200, e.g. "Black_footed_Albatross"
    raw_class_codes: list[str]  # length 200, e.g. "001.Black_footed_Albatross"
    attribute_names: list[str]  # length 312
    class_attr_matrix: np.ndarray  # (200, 312) float32 in [0, 100]
    selected_groups: list[str]  # length G (default 7)
    group_value_names: list[list[str]]  # per group list of attribute suffixes
    class_factors: np.ndarray  # (200, G) int64 dominant value per class
    group_diagnostics: list[dict[str, Any]]
    all_group_stats: list[dict[str, Any]]


def format_manual_cub_guide(raw_dir: Path) -> str:
    """Format the beginner-clear 4-step manual download guide per Section 1."""
    cub_target = (raw_dir / "CUB_200_2011").resolve()
    raw_resolved = raw_dir.resolve()
    return (
        "\n=====================================================================\n"
        "MANUAL DOWNLOAD REQUIRED: Caltech-UCSD Birds-200-2011 (CUB-200-2011)\n"
        "=====================================================================\n"
        f"1. Open the official CaltechDATA repository page for CUB-200-2011:\n"
        f"   {OFFICIAL_CALTECH_RECORD_URL}\n"
        f"   (Direct file link: {OFFICIAL_CUB_TGZ_URL})\n"
        "2. Download the archive file named `CUB_200_2011.tgz` (~1.15 GB).\n"
        f"3. Extract `CUB_200_2011.tgz` into `{raw_resolved}` so the exact folder\n"
        f"   `{cub_target}` exists with this tree:\n"
        f"     {cub_target}\\\n"
        "       images\\                  (200 species subfolders, 11,788 .jpg files)\n"
        "       attributes\\\n"
        "         class_attribute_labels_continuous.txt\n"
        "         image_attribute_labels.txt\n"
        "         certainties.txt\n"
        "       attributes.txt           (may extract next to CUB_200_2011\\; either location works)\n"
        "       classes.txt\n"
        "       images.txt\n"
        "       image_class_labels.txt\n"
        "       train_test_split.txt\n"
        "       bounding_boxes.txt\n"
        '4. Reply with: "data ready"\n'
        "=====================================================================\n"
    )


def _locate_attributes_txt(cub_dir: Path) -> Path | None:
    """Locate attributes.txt across standard Caltech tarball extraction locations."""
    candidates = [
        cub_dir / "attributes.txt",
        cub_dir / "attributes" / "attributes.txt",
        cub_dir.parent / "attributes.txt",
    ]
    for path in candidates:
        if path.exists():
            if path != cub_dir / "attributes.txt":
                shutil.copy2(path, cub_dir / "attributes.txt")
            return cub_dir / "attributes.txt"
    return None


def verify_cub_directory(cub_dir: Path) -> dict[str, Any]:
    """Verify CUB_200_2011 directory completeness and return basic file verification counts."""
    required_files = [
        cub_dir / "classes.txt",
        cub_dir / "images.txt",
        cub_dir / "image_class_labels.txt",
        cub_dir / "attributes" / "class_attribute_labels_continuous.txt",
        cub_dir / "attributes" / "image_attribute_labels.txt",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    attr_txt = _locate_attributes_txt(cub_dir)
    if attr_txt is None:
        missing.append(str(cub_dir / "attributes.txt"))
    images_dir = cub_dir / "images"
    if not images_dir.is_dir():
        missing.append(str(images_dir))

    if missing:
        return {"valid": False, "missing": missing}

    with (cub_dir / "images.txt").open("r", encoding="utf-8") as f:
        image_lines = [line.strip() for line in f if line.strip()]
    with (cub_dir / "classes.txt").open("r", encoding="utf-8") as f:
        class_lines = [line.strip() for line in f if line.strip()]
    assert attr_txt is not None
    with attr_txt.open("r", encoding="utf-8") as f:
        attr_lines = [line.strip() for line in f if line.strip()]

    # Spot-check first and last referenced image files exist on disk
    first_rel = image_lines[0].split(maxsplit=1)[1]
    last_rel = image_lines[-1].split(maxsplit=1)[1]
    if not (images_dir / first_rel).exists() or not (images_dir / last_rel).exists():
        return {
            "valid": False,
            "missing": [str(images_dir / first_rel), str(images_dir / last_rel)],
        }

    valid_counts = (
        len(image_lines) == EXPECTED_NUM_IMAGES
        and len(class_lines) == EXPECTED_NUM_CLASSES
        and len(attr_lines) == EXPECTED_NUM_ATTRIBUTES
    )
    return {
        "valid": valid_counts,
        "num_images": len(image_lines),
        "num_classes": len(class_lines),
        "num_attributes": len(attr_lines),
        "missing": [],
    }


def download_cub_archive_only(raw_dir: Path, timeout_sec: int = 60) -> Path:
    """Download CUB_200_2011.tgz from official CaltechDATA without extracting yet."""
    logger = get_logger("lexicon.data.cub")
    raw_dir.mkdir(parents=True, exist_ok=True)
    cub_dir = raw_dir / "CUB_200_2011"
    if verify_cub_directory(cub_dir)["valid"]:
        return cub_dir

    tgz_path = raw_dir / "CUB_200_2011.tgz"
    if tgz_path.exists() and tgz_path.stat().st_size >= 1_000_000_000:
        logger.info("Found existing CUB_200_2011.tgz (%d bytes)", tgz_path.stat().st_size)
        return tgz_path

    try:
        logger.info("Downloading CUB_200_2011.tgz from official CaltechDATA: %s", OFFICIAL_CUB_TGZ_URL)
        with requests.get(OFFICIAL_CUB_TGZ_URL, stream=True, timeout=timeout_sec) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("content-length", 0))
            tmp_path = raw_dir / "CUB_200_2011.tgz.part"
            with (
                tmp_path.open("wb") as out_file,
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    desc="CUB_200_2011.tgz",
                ) as pbar,
            ):
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out_file.write(chunk)
                        pbar.update(len(chunk))
            tmp_path.replace(tgz_path)
    except Exception as exc:
        guide = format_manual_cub_guide(raw_dir)
        raise CUBDownloadBlockedError(f"Automated CUB-200-2011 download failed ({exc}).\n{guide}") from exc
    return tgz_path


def ensure_resnet50_weights_cached(torch_cache_dir: Path) -> None:
    """Ensure frozen ResNet-50 IMAGENET1K_V2 weights are cached inside workspace."""
    torch_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(torch_cache_dir)
    _ = ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True, check_hash=True)


def download_and_extract_cub(raw_dir: Path, timeout_sec: int = 60) -> Path:
    """Ensure CUB_200_2011 exists in raw_dir, downloading from official CaltechDATA if missing."""
    logger = get_logger("lexicon.data.cub")
    raw_dir.mkdir(parents=True, exist_ok=True)
    cub_dir = raw_dir / "CUB_200_2011"

    status = verify_cub_directory(cub_dir)
    if status["valid"]:
        logger.info(
            "Verified existing CUB-200-2011 dataset at %s (%d images, %d classes, %d attributes)",
            cub_dir,
            status["num_images"],
            status["num_classes"],
            status["num_attributes"],
        )
        return cub_dir

    tgz_path = download_cub_archive_only(raw_dir, timeout_sec=timeout_sec)
    try:
        logger.info("Extracting %s into %s ...", tgz_path, raw_dir)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=raw_dir, filter="data")
    except Exception as exc:
        guide = format_manual_cub_guide(raw_dir)
        raise CUBDownloadBlockedError(f"CUB-200-2011 extraction failed ({exc}).\n{guide}") from exc

    post_status = verify_cub_directory(cub_dir)
    if not post_status["valid"]:
        guide = format_manual_cub_guide(raw_dir)
        raise CUBDownloadBlockedError(
            f"Extracted CUB-200-2011 failed verification ({post_status}).\n{guide}"
        )
    logger.info("Successfully extracted and verified CUB-200-2011 at %s", cub_dir)
    return cub_dir


def _compute_image_level_group_consistency(
    image_attr_path: Path,
    image_class_idx: np.ndarray,
    group_attr_indices: dict[str, list[int]],
    dominant_by_group: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute within-class image-level agreement with the class-dominant attribute per group.

    Note: CUB's `image_attribute_labels.txt` contains ~20 malformed lines with extra trailing tokens
    in the timestamp column; reading the first 3 integer fields per line avoids parser failures.
    """
    attr_to_group_pos: dict[int, tuple[str, int]] = {}
    for g_name, idxs in group_attr_indices.items():
        for local_pos, attr_idx in enumerate(idxs):
            attr_to_group_pos[attr_idx] = (g_name, local_pos)

    matches = {g: 0 for g in group_attr_indices}
    totals = {g: 0 for g in group_attr_indices}

    with image_attr_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            is_present = int(parts[2])
            if is_present != 1:
                continue
            attr_idx = int(parts[1]) - 1
            mapped = attr_to_group_pos.get(attr_idx)
            if mapped is None:
                continue
            img_idx = int(parts[0]) - 1
            cls_idx = int(image_class_idx[img_idx])
            g_name, local_pos = mapped
            totals[g_name] += 1
            if int(dominant_by_group[g_name][cls_idx]) == local_pos:
                matches[g_name] += 1

    return {
        g: (matches[g] / totals[g] if totals[g] > 0 else 0.0)
        for g in group_attr_indices
    }


def parse_and_derive_cub_factors(
    cub_dir: Path,
    num_groups: int = 7,
    min_group_values: int = 4,
    max_group_values: int = 15,
    compute_image_consistency: bool = True,
) -> CUBMetadata:
    """Parse CUB metadata and derive approximate class-level factor vectors from attribute groups.

    Selection rule for the `num_groups` attribute groups (default 7, within 6..8):
      1. Group all 312 binary attributes by prefix `<group>::<value>` (28 groups total).
      2. Filter to groups with moderate cardinality `min_group_values <= |G| <= max_group_values`
         (4..15 values), keeping compact interpretable factor spaces and excluding 15-colour
         high-cardinality groups unless needed, or keeping <=15 with diversity constraint.
      3. Enforce morphological diversity: at most 2 pure `*_color` groups so the derived meaning
         space spans shape, pattern, size, and plumage colour rather than 7 redundant colour axes.
      4. Rank candidate groups by `quality_score = mean_dominance_ratio * normalized_class_entropy`,
         rewarding groups that have both confident species-dominant values AND balanced variation
         across the 200 species.
    """
    status = verify_cub_directory(cub_dir)
    if not status["valid"]:
        raise FileNotFoundError(f"Invalid CUB directory {cub_dir}: {status}")

    image_ids_list: list[int] = []
    image_rel_paths: list[str] = []
    with (cub_dir / "images.txt").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                img_id_str, rel_path = line.strip().split(maxsplit=1)
                image_ids_list.append(int(img_id_str))
                image_rel_paths.append(rel_path)

    raw_class_codes: list[str] = []
    class_names: list[str] = []
    with (cub_dir / "classes.txt").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                _, code = line.strip().split(maxsplit=1)
                raw_class_codes.append(code)
                clean_name = code.split(".", 1)[1] if "." in code else code
                class_names.append(clean_name)

    image_class_idx = np.zeros(len(image_ids_list), dtype=np.int64)
    with (cub_dir / "image_class_labels.txt").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                img_id_str, cls_id_str = line.strip().split()
                image_class_idx[int(img_id_str) - 1] = int(cls_id_str) - 1

    attr_txt = _locate_attributes_txt(cub_dir)
    assert attr_txt is not None
    attribute_names: list[str] = []
    groups_map: dict[str, list[tuple[int, str]]] = {}
    with attr_txt.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                idx_str, full_name = line.strip().split(maxsplit=1)
                attr_idx = int(idx_str) - 1
                attribute_names.append(full_name)
                group_name, val_name = full_name.split("::", 1)
                groups_map.setdefault(group_name, []).append((attr_idx, val_name))

    class_attr_matrix = np.loadtxt(
        cub_dir / "attributes" / "class_attribute_labels_continuous.txt",
        dtype=np.float32,
    )
    if class_attr_matrix.shape != (EXPECTED_NUM_CLASSES, EXPECTED_NUM_ATTRIBUTES):
        raise ValueError(f"Unexpected class attribute matrix shape: {class_attr_matrix.shape}")

    all_group_stats: list[dict[str, Any]] = []
    dominant_lookup: dict[str, np.ndarray] = {}
    group_indices_lookup: dict[str, list[int]] = {}
    group_values_lookup: dict[str, list[str]] = {}

    for g_name, items in groups_map.items():
        idxs = [i for i, _ in items]
        vals = [v for _, v in items]
        sub = class_attr_matrix[:, idxs]  # (200, K)
        dom = np.argmax(sub, axis=1).astype(np.int64)
        peak = np.max(sub, axis=1)
        row_sum = np.maximum(np.sum(sub, axis=1), 1e-6)
        dominance_ratio = float(np.mean(peak / row_sum))
        mean_peak_pct = float(np.mean(peak))

        counts = np.bincount(dom, minlength=len(idxs)).astype(np.float64)
        probs = counts / counts.sum()
        nonzero = probs[probs > 0]
        entropy = float(-np.sum(nonzero * np.log2(nonzero)))
        max_entropy = float(np.log2(len(idxs))) if len(idxs) > 1 else 1.0
        norm_entropy = entropy / max_entropy

        eligible = min_group_values <= len(idxs) <= max_group_values
        quality_score = dominance_ratio * norm_entropy * (mean_peak_pct / 100.0)

        dominant_lookup[g_name] = dom
        group_indices_lookup[g_name] = idxs
        group_values_lookup[g_name] = vals
        all_group_stats.append(
            {
                "group": g_name,
                "num_values": len(idxs),
                "eligible_cardinality": eligible,
                "mean_peak_certainty_pct": round(mean_peak_pct, 3),
                "mean_dominance_ratio": round(dominance_ratio, 4),
                "normalized_class_entropy": round(norm_entropy, 4),
                "active_dominant_values": int(np.sum(counts > 0)),
                "quality_score": round(quality_score, 4),
            }
        )

    eligible_sorted = sorted(
        [g for g in all_group_stats if g["eligible_cardinality"]],
        key=lambda item: item["quality_score"],
        reverse=True,
    )

    selected_stats: list[dict[str, Any]] = []
    color_count = 0
    for item in eligible_sorted:
        is_color = item["group"].endswith("_color")
        if is_color and color_count >= 2:
            continue
        selected_stats.append(item)
        if is_color:
            color_count += 1
        if len(selected_stats) == num_groups:
            break

    # Fallback if fewer than num_groups matched colour cap
    if len(selected_stats) < num_groups:
        chosen_names = {s["group"] for s in selected_stats}
        for item in eligible_sorted:
            if item["group"] not in chosen_names:
                selected_stats.append(item)
                if len(selected_stats) == num_groups:
                    break

    selected_groups = [s["group"] for s in selected_stats]
    selected_idx_map = {g: group_indices_lookup[g] for g in selected_groups}
    selected_dom_map = {g: dominant_lookup[g] for g in selected_groups}

    img_consistency: dict[str, float] = {}
    if compute_image_consistency:
        img_consistency = _compute_image_level_group_consistency(
            cub_dir / "attributes" / "image_attribute_labels.txt",
            image_class_idx=image_class_idx,
            group_attr_indices=selected_idx_map,
            dominant_by_group=selected_dom_map,
        )

    group_diagnostics: list[dict[str, Any]] = []
    for stat in selected_stats:
        g_name = stat["group"]
        diag = dict(stat)
        if g_name in img_consistency:
            diag["within_class_image_agreement"] = round(img_consistency[g_name], 4)
        diag["value_names"] = group_values_lookup[g_name]
        group_diagnostics.append(diag)

    class_factors = np.column_stack([dominant_lookup[g] for g in selected_groups]).astype(np.int64)
    group_value_names = [group_values_lookup[g] for g in selected_groups]

    return CUBMetadata(
        cub_dir=cub_dir,
        image_ids=np.array(image_ids_list, dtype=np.int64),
        image_rel_paths=image_rel_paths,
        image_class_idx=image_class_idx,
        class_names=class_names,
        raw_class_codes=raw_class_codes,
        attribute_names=attribute_names,
        class_attr_matrix=class_attr_matrix,
        selected_groups=selected_groups,
        group_value_names=group_value_names,
        class_factors=class_factors,
        group_diagnostics=group_diagnostics,
        all_group_stats=all_group_stats,
    )


def build_cub_class_splits(
    num_classes: int = 200,
    train_classes: int = 140,
    val_classes: int = 30,
    test_classes: int = 30,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Deterministically partition species into disjoint train, validation, and unseen test classes."""
    if train_classes + val_classes + test_classes != num_classes:
        raise ValueError("Class split counts must sum to num_classes.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_classes).astype(np.int64)
    train_idx = np.sort(perm[:train_classes])
    val_idx = np.sort(perm[train_classes : train_classes + val_classes])
    test_idx = np.sort(perm[train_classes + val_classes :])
    return {"train": train_idx, "val": val_idx, "test": test_idx}


class _CUBImageDataset(Dataset):
    """Minimal Torch Dataset loading RGB CUB images with pretrained ResNet transforms."""

    def __init__(self, images_root: Path, rel_paths: list[str], transform: Any) -> None:
        self.images_root = images_root
        self.rel_paths = rel_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rel_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        img_path = self.images_root / self.rel_paths[index]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            return self.transform(rgb)


def extract_or_load_cub_embeddings(
    metadata: CUBMetadata,
    cache_path: Path,
    class_splits: dict[str, np.ndarray],
    batch_size: int = 128,
    num_workers: int = 0,
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """Extract frozen ResNet-50 (IMAGENET1K_V2) 2048-d embeddings and cache in float16."""
    logger = get_logger("lexicon.data.cub")
    if cache_path.exists():
        loaded = dict(np.load(cache_path, allow_pickle=False))
        if loaded["embeddings"].shape == (len(metadata.image_ids), 2048):
            logger.info(
                "Loaded cached CUB float16 embeddings from %s %s",
                cache_path,
                loaded["embeddings"].shape,
            )
            return loaded

    os.environ["TORCH_HOME"] = str(cache_path.parent / ".torch_cache")
    torch_device = get_device(device)
    logger.info("Loading frozen ResNet-50 (IMAGENET1K_V2) on %s ...", torch_device)
    weights = ResNet50_Weights.IMAGENET1K_V2
    backbone = resnet50(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone.eval()
    backbone.to(torch_device)
    for param in backbone.parameters():
        param.requires_grad_(False)

    transform = weights.transforms()
    dataset = _CUBImageDataset(metadata.cub_dir / "images", metadata.image_rel_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(torch_device.type == "cuda"),
    )

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Extracting CUB ResNet-50 embeddings"):
            batch = batch.to(torch_device, non_blocking=True)
            if torch_device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    feats = backbone(batch)
            else:
                feats = backbone(batch)
            chunks.append(feats.detach().cpu().numpy().astype(np.float16))

    embeddings = np.concatenate(chunks, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embeddings": embeddings,
        "image_ids": metadata.image_ids,
        "image_class_idx": metadata.image_class_idx,
        "class_factors": metadata.class_factors,
        "train_classes": class_splits["train"],
        "val_classes": class_splits["val"],
        "test_classes": class_splits["test"],
    }
    np.savez_compressed(cache_path, **payload)
    logger.info("Saved CUB float16 embeddings %s to %s", embeddings.shape, cache_path)
    return payload
