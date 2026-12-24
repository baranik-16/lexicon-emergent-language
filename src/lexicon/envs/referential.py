"""Game 1: Cooperative Referential Game environment for Tier A (symbolic) and Tier B (CUB visual)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from lexicon.data.splits import TierASplits, TierBSplits


@dataclass
class ReferentialBatch:
    """A batch of referential game episodes with strictly isolated split provenance."""

    target_inputs: torch.Tensor  # (B, D) float32 seen by Speaker
    candidates: torch.Tensor  # (B, C, D) float32 seen by Listener
    target_pos: torch.Tensor  # (B,) int64 index in [0, C-1]
    target_factors: torch.Tensor  # (B, F) int64 ground-truth/derived factors (analysis & oracle only)
    candidate_factors: torch.Tensor  # (B, C, F) int64
    target_ids: torch.Tensor  # (B,) int64 object_id (Tier A) or class_id (Tier B)
    candidate_ids: torch.Tensor  # (B, C) int64
    split: str


def mask_messages_after_eos(
    messages: torch.Tensor,
    eos_token_id: int = 0,
    use_eos: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero/pad all tokens strictly after the first <EOS> so listeners cannot read post-EOS leakage.

    Returns:
      masked_messages: (B, L) int64 with tokens after first EOS replaced by `eos_token_id`.
      effective_lengths: (B,) float32 number of tokens up to and including first EOS (or L if no EOS).
    """
    bsz, max_len = messages.shape
    if not use_eos:
        lengths = torch.full((bsz,), float(max_len), dtype=torch.float32, device=messages.device)
        return messages, lengths

    is_eos = messages == eos_token_id
    # Cumulative sum >= 1 marks first EOS and everything after; shift right by 1 to find strictly-after-EOS
    eos_cumsum = torch.cumsum(is_eos.to(torch.int32), dim=1)
    strictly_after_eos = (eos_cumsum - is_eos.to(torch.int32)) > 0
    masked = torch.where(strictly_after_eos, torch.full_like(messages, eos_token_id), messages)

    # Effective length counts active tokens emitted (1 if first token is EOS, ..., L if no EOS)
    active_tokens = (~strictly_after_eos).to(torch.float32)
    lengths = active_tokens.sum(dim=1)
    return masked, lengths


def compute_referential_reward_breakdown(
    listener_choices: torch.Tensor,
    target_pos: torch.Tensor,
    effective_lengths: torch.Tensor,
    speaker_entropy: torch.Tensor,
    listener_entropy: torch.Tensor,
    length_penalty_coef: float = 0.0,
    speaker_entropy_coef: float = 0.0,
    listener_entropy_coef: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute task reward, length penalty, and entropy regularisation components separately."""
    task_reward = (listener_choices == target_pos).to(torch.float32)
    length_penalty_term = -float(length_penalty_coef) * effective_lengths
    shaped_episode_reward = task_reward + length_penalty_term
    entropy_bonus = (
        float(speaker_entropy_coef) * speaker_entropy
        + float(listener_entropy_coef) * listener_entropy
    )
    total_objective_reward = shaped_episode_reward.mean() + entropy_bonus
    return {
        "task_reward": task_reward,
        "accuracy": task_reward.mean(),
        "length_penalty_term": length_penalty_term,
        "shaped_reward": shaped_episode_reward,
        "speaker_entropy": speaker_entropy,
        "listener_entropy": listener_entropy,
        "entropy_bonus": entropy_bonus,
        "mean_length": effective_lengths.mean(),
        "total_reward_mean": total_objective_reward,
    }


class TierAReferentialEnv:
    """Vectorized Referential Game sampler over Tier A symbolic factor-value objects."""

    def __init__(self, splits: TierASplits, num_candidates: int = 8) -> None:
        if num_candidates < 2:
            raise ValueError("num_candidates C must be >= 2.")
        self.splits = splits
        self.dataset = splits.dataset
        self.num_candidates = num_candidates
        self._tensor_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

        for name in ("train", "val", "test"):
            pool = splits.get_indices(name)
            if len(pool) < num_candidates:
                raise ValueError(
                    f"Split '{name}' has only {len(pool)} objects, fewer than C={num_candidates}."
                )

    @property
    def input_dim(self) -> int:
        return self.dataset.input_dim

    @property
    def num_factors(self) -> int:
        return self.dataset.num_attributes

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
    ) -> ReferentialBatch:
        """Sample `batch_size` episodes strictly from `split` (both targets and distractors)."""
        pool = self.splits.get_indices(split)
        pool_len = len(pool)
        c = self.num_candidates

        # Exact uniform without-replacement sampling via vectorized rejection of rare (<1%) collision rows
        cand_pool_offsets = rng.integers(0, pool_len, size=(batch_size, c), dtype=np.int64)
        sorted_offsets = np.sort(cand_pool_offsets, axis=1)
        dup_rows = np.nonzero(np.any(sorted_offsets[:, 1:] == sorted_offsets[:, :-1], axis=1))[0]
        for b in dup_rows:
            cand_pool_offsets[b] = rng.choice(pool_len, size=c, replace=False)

        cand_obj_indices = pool[cand_pool_offsets]  # (B, C)
        target_pos_np = rng.integers(0, c, size=batch_size, dtype=np.int64)
        row_arange = np.arange(batch_size, dtype=np.int64)
        target_obj_indices = cand_obj_indices[row_arange, target_pos_np]  # (B,)

        dev = torch.device(device)
        if dev not in self._tensor_cache:
            self._tensor_cache[dev] = (
                torch.from_numpy(self.dataset.one_hot).to(dev),
                torch.from_numpy(self.dataset.factors).to(dev),
            )
        oh_dev, fac_dev = self._tensor_cache[dev]
        t_idx_t = torch.from_numpy(target_obj_indices).to(dev)
        c_idx_t = torch.from_numpy(cand_obj_indices).to(dev)

        return ReferentialBatch(
            target_inputs=oh_dev[t_idx_t],
            candidates=oh_dev[c_idx_t],
            target_pos=torch.from_numpy(target_pos_np).to(dev),
            target_factors=fac_dev[t_idx_t],
            candidate_factors=fac_dev[c_idx_t],
            target_ids=t_idx_t,
            candidate_ids=c_idx_t,
            split=split,
        )

    def get_split_tensors(
        self,
        split: str,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (inputs, factors, object_ids) for every object in `split` (for language tables)."""
        idxs = self.splits.get_indices(split)
        dev = torch.device(device)
        return (
            torch.from_numpy(self.dataset.one_hot[idxs]).to(dev),
            torch.from_numpy(self.dataset.factors[idxs]).to(dev),
            torch.from_numpy(idxs).to(dev),
        )


class TierBReferentialEnv:
    """Vectorized Referential Game over CUB-200-2011 frozen ResNet-50 embeddings.

    Protocol (Section 1):
      - Speaker sees the embedding of a sampled photograph of the target bird species.
      - Listener sees candidate photograph embeddings: ANOTHER photograph of the target species
        (or a sampled photograph of the target species; configurable `same_image_target=False`
        by default so the speaker must communicate species/attribute semantics rather than
        instance-level background quirks, with `same_image_target` configurable!) plus C-1
        photographs drawn from C-1 distinct distractor species in the same split.
    """

    def __init__(
        self,
        splits: TierBSplits,
        num_candidates: int = 8,
        same_image_target: bool = False,
    ) -> None:
        if num_candidates < 2:
            raise ValueError("num_candidates C must be >= 2.")
        self.splits = splits
        self.num_candidates = num_candidates
        self.same_image_target = same_image_target
        self._tensor_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

        for name in ("train", "val", "test"):
            cls_pool = splits.get_classes(name)
            if len(cls_pool) < num_candidates:
                raise ValueError(
                    f"CUB split '{name}' has {len(cls_pool)} classes, fewer than C={num_candidates}."
                )

        num_total_cls = len(splits.class_names)
        max_imgs = max(len(splits.class_to_images[c]) for c in range(num_total_cls))
        self._padded_cls_imgs = np.zeros((num_total_cls, max_imgs), dtype=np.int64)
        self._cls_img_counts = np.zeros(num_total_cls, dtype=np.int64)
        for c_id in range(num_total_cls):
            imgs = splits.class_to_images[c_id]
            self._cls_img_counts[c_id] = len(imgs)
            self._padded_cls_imgs[c_id, : len(imgs)] = imgs

    @property
    def input_dim(self) -> int:
        return self.splits.input_dim

    @property
    def num_factors(self) -> int:
        return self.splits.num_factors

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
    ) -> ReferentialBatch:
        """Sample `batch_size` CUB episodes strictly from species belonging to `split`."""
        cls_pool = self.splits.get_classes(split)
        num_cls = len(cls_pool)
        c = self.num_candidates

        # Vectorized exact uniform sampling of C distinct classes per episode
        cls_perm = np.argsort(rng.random((batch_size, num_cls)), axis=1)[:, :c]
        cand_classes = cls_pool[cls_perm]  # (B, C)
        target_pos_np = rng.integers(0, c, size=batch_size, dtype=np.int64)
        rows = np.arange(batch_size, dtype=np.int64)

        counts = self._cls_img_counts[cand_classes]  # (B, C)
        cand_local = (rng.random((batch_size, c)) * counts).astype(np.int64)
        cand_img_idxs = self._padded_cls_imgs[cand_classes, cand_local]

        target_classes = cand_classes[rows, target_pos_np]
        t_counts = counts[rows, target_pos_np]
        t_cand_local = cand_local[rows, target_pos_np]
        if not self.same_image_target:
            shift = 1 + (rng.random(batch_size) * np.maximum(t_counts - 1, 1)).astype(np.int64)
            spk_local = np.where(t_counts >= 2, (t_cand_local + shift) % t_counts, t_cand_local)
            speaker_img_idxs = self._padded_cls_imgs[target_classes, spk_local]
        else:
            speaker_img_idxs = cand_img_idxs[rows, target_pos_np]
        dev = torch.device(device)
        if dev not in self._tensor_cache:
            self._tensor_cache[dev] = (
                torch.from_numpy(self.splits.embeddings).to(dev),
                torch.from_numpy(self.splits.class_factors).to(dev),
            )
        emb_dev, cfac_dev = self._tensor_cache[dev]
        spk_img_t = torch.from_numpy(speaker_img_idxs).to(dev)
        cand_img_t = torch.from_numpy(cand_img_idxs).to(dev)
        t_cls_t = torch.from_numpy(target_classes).to(dev)
        c_cls_t = torch.from_numpy(cand_classes).to(dev)

        return ReferentialBatch(
            target_inputs=emb_dev[spk_img_t],
            candidates=emb_dev[cand_img_t],
            target_pos=torch.from_numpy(target_pos_np).to(dev),
            target_factors=cfac_dev[t_cls_t],
            candidate_factors=cfac_dev[c_cls_t],
            target_ids=t_cls_t,
            candidate_ids=c_cls_t,
            split=split,
        )

    def get_class_prototypes(
        self,
        split: str | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return L2-normalized class-centroid embeddings, derived factors, and class IDs."""
        if split is None:
            cls_ids = np.arange(len(self.splits.class_names), dtype=np.int64)
        else:
            cls_ids = self.splits.get_classes(split)

        protos = np.zeros((len(cls_ids), self.input_dim), dtype=np.float32)
        for i, cls_id in enumerate(cls_ids):
            imgs = self.splits.class_to_images[int(cls_id)]
            mean_vec = self.splits.embeddings[imgs].mean(axis=0)
            protos[i] = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8)

        dev = torch.device(device)
        return (
            torch.from_numpy(protos).to(dev),
            torch.from_numpy(self.splits.class_factors[cls_ids]).to(dev),
            torch.from_numpy(cls_ids).to(dev),
        )
