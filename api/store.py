"""Artifact store with caching, demo-pack resilience, and live PyTorch Playground inference."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lexicon.agents import ReferentialListener, ReferentialSpeaker
from lexicon.analysis import symbol_visual_identity
from lexicon.data.tier_a import generate_tier_a
from lexicon.envs.referential import mask_messages_after_eos
from lexicon.utils.paths import ARTIFACTS_DIR


class ArtifactStore:
    """Thread-safe reader for `/artifacts` supporting zero-raw-data demo-pack operation + live weights."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self._json_cache: dict[str, Any] = {}
        self._model_cache: dict[str, tuple[ReferentialSpeaker, ReferentialListener, dict[str, Any]]] = {}
        self._tier_a_ds = None
        self._tier_b_protos: np.ndarray | None = None

    def _read_json(self, rel_path: str) -> Any:
        if rel_path in self._json_cache:
            return self._json_cache[rel_path]
        target = self.artifacts_dir / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Artifact not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        self._json_cache[rel_path] = data
        return data

    def get_manifest(self) -> dict[str, Any]:
        return self._read_json("manifest.json")

    def get_overview(self) -> dict[str, Any]:
        return self._read_json("overview.json")

    def get_runs_index(self) -> list[dict[str, Any]]:
        return self._read_json("runs_index.json")

    def get_run(self, run_id: str) -> dict[str, Any]:
        safe_id = Path(run_id).name
        return self._read_json(f"runs/{safe_id}.json")

    def get_leaderboard(self) -> dict[str, Any]:
        return self._read_json("leaderboard.json")

    def get_ablations(self) -> dict[str, Any]:
        return self._read_json("ablations.json")

    def get_crossplay(self) -> dict[str, Any]:
        return self._read_json("crossplay.json")

    def get_populations(self) -> dict[str, Any]:
        return self._read_json("populations.json")

    def get_metrics_info(self) -> list[dict[str, Any]]:
        return self._read_json("metrics_info.json")

    def list_live_weight_runs(self) -> list[str]:
        w_dir = self.artifacts_dir / "weights"
        if not w_dir.exists():
            return []
        return sorted(p.stem for p in w_dir.glob("*.pt"))

    def _load_live_pair(self, run_id: str) -> tuple[ReferentialSpeaker, ReferentialListener, dict[str, Any]] | None:
        if run_id in self._model_cache:
            return self._model_cache[run_id]
        pt_path = self.artifacts_dir / "weights" / f"{Path(run_id).name}.pt"
        if not pt_path.exists():
            return None

        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        spk = ReferentialSpeaker(
            input_dim=int(ckpt["input_dim"]),
            vocab_size=int(ckpt["vocab_size"]),
            max_len=int(ckpt["max_len"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            embed_dim=int(ckpt["embed_dim"]),
            use_eos=bool(ckpt["use_eos"]),
            eos_token_id=int(ckpt.get("eos_token_id", 0)),
        )
        lst = ReferentialListener(
            cand_dim=int(ckpt["input_dim"]),
            vocab_size=int(ckpt["vocab_size"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            embed_dim=int(ckpt["embed_dim"]),
        )
        spk.load_state_dict({k: v.to(torch.float32) for k, v in ckpt["speaker_state_fp16"].items()})
        lst.load_state_dict({k: v.to(torch.float32) for k, v in ckpt["listener_state_fp16"].items()})
        spk.eval()
        lst.eval()
        self._model_cache[run_id] = (spk, lst, ckpt)
        return spk, lst, ckpt

    def _get_tier_a_dataset(self):
        if self._tier_a_ds is None:
            cat = self._read_json("tier_a_catalog.json")
            self._tier_a_ds = generate_tier_a(
                num_attributes=int(cat["num_attributes"]),
                num_values=int(cat["num_values"]),
                seed=42,
            )
        return self._tier_a_ds

    def _get_tier_b_prototypes(self) -> np.ndarray:
        if self._tier_b_protos is None:
            npz_path = self.artifacts_dir / "weights" / "tierB_species_prototypes_fp16.npz"
            bundle = np.load(npz_path, allow_pickle=False)
            self._tier_b_protos = bundle["prototypes"].astype(np.float32)
        return self._tier_b_protos

    def _enrich_symbols(self, message: list[int], run_bundle: dict[str, Any]) -> list[dict[str, Any]]:
        legend_map = {int(s["symbol_id"]): s for s in run_bundle["symbol_legend"]}
        v_sz = int(run_bundle["vocab_size"])
        use_eos = bool(run_bundle.get("use_eos", True))

        out: list[dict[str, Any]] = []
        for pos, tok in enumerate(message):
            t_id = int(tok)
            meta = legend_map.get(t_id) or symbol_visual_identity(t_id, v_sz, use_eos=use_eos)
            out.append(
                {
                    "position": pos,
                    "symbol_id": t_id,
                    "glyph": meta["glyph"],
                    "is_eos": bool(meta.get("is_eos", False)),
                    "oklch_light": meta["oklch_light"],
                    "oklch_dark": meta["oklch_dark"],
                    "top_attribute": meta.get("top_attribute"),
                    "top_value": meta.get("top_value"),
                    "summary": meta.get("summary", ""),
                }
            )
            if use_eos and meta.get("is_eos", False):
                break
        return out

    @torch.no_grad()
    def sample_playground_task(
        self,
        run_id: str = "tierA_M6_iterated",
        num_candidates: int = 4,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Sample a human-vs-agent listener challenge (live PyTorch inference when weights exist)."""
        run_bundle = self.get_run(run_id)
        if run_bundle["game"] != "referential":
            run_id = "tierA_M6_iterated"
            run_bundle = self.get_run(run_id)

        rng = np.random.default_rng(seed)
        c_count = max(2, min(int(num_candidates), 8))
        live_pair = self._load_live_pair(run_id)

        if live_pair is not None:
            spk, lst, _ = live_pair
            tier = run_bundle["tier"]
            if tier == "tier_a":
                cat = self._read_json("tier_a_catalog.json")
                ds = self._get_tier_a_dataset()
                pool = np.array(cat["test_indices"], dtype=np.int64)
                chosen_ids = rng.choice(pool, size=c_count, replace=False)
                cands_np = ds.one_hot[chosen_ids]
                cards = [
                    {"slot": s_i, "item_id": int(cid), **ds.describe_object(int(cid))}
                    for s_i, cid in enumerate(chosen_ids)
                ]
            else:
                cat_b = self._read_json("tier_b_catalog.json")
                protos = self._get_tier_b_prototypes()
                pool = np.array(cat_b["test_classes"], dtype=np.int64)
                chosen_ids = rng.choice(pool, size=c_count, replace=False)
                cands_np = protos[chosen_ids]
                species_map = {int(c["item_id"]): c for c in cat_b["species_cards"]}
                cards = [
                    {"slot": s_i, **species_map[int(cid)]}
                    for s_i, cid in enumerate(chosen_ids)
                ]

            target_slot = int(rng.integers(0, c_count))
            target_t = torch.from_numpy(cands_np[target_slot : target_slot + 1])
            cands_t = torch.from_numpy(cands_np[None, :, :])

            msg_t = spk.greedy_messages(target_t)
            logits, _ = lst(cands_t, messages=msg_t)
            probs = F.softmax(logits[0], dim=-1).numpy().round(4).tolist()
            agent_choice = int(logits[0].argmax().item())
            msg_list = [int(x) for x in msg_t[0].tolist()]
            is_live = True
        else:
            # Precomputed episode fallback when `.pt` weights are absent
            ep = run_bundle["episodes"][int(rng.integers(0, len(run_bundle["episodes"])))]
            cards_full = ep["candidates"][:c_count]
            if not any(c["is_target"] for c in cards_full):
                cards_full[0] = ep["candidates"][ep["target_slot"]]
            target_slot = next(i for i, c in enumerate(cards_full) if c["is_target"])
            cards = [
                {
                    "slot": i,
                    "item_id": int(c["item_id"]),
                    "label": c["label"],
                    "attributes": c["attributes"],
                    "factors": c["factors"],
                }
                for i, c in enumerate(cards_full)
            ]
            raw_p = np.array([float(c["confidence"]) for c in cards_full], dtype=np.float64)
            probs = (raw_p / max(raw_p.sum(), 1e-8)).round(4).tolist()
            agent_choice = int(np.argmax(probs))
            msg_list = list(ep["message"])
            is_live = False

        token_payload = {
            "r": run_id,
            "t": target_slot,
            "a": agent_choice,
            "p": probs,
            "lbl": cards[target_slot]["label"],
        }
        token = base64.urlsafe_b64encode(json.dumps(token_payload).encode("utf-8")).decode("ascii")

        clean_cards = [
            {
                "slot": c["slot"],
                "item_id": c["item_id"],
                "label": c["label"],
                "attributes": c["attributes"],
                "factors": c["factors"],
            }
            for c in cards
        ]
        return {
            "challenge_token": token,
            "run_id": run_id,
            "tier": run_bundle["tier"],
            "live_inference": is_live,
            "message": msg_list,
            "symbols": self._enrich_symbols(msg_list, run_bundle),
            "candidates": clean_cards,
        }

    def grade_playground_answer(self, challenge_token: str, chosen_slot: int) -> dict[str, Any]:
        """Decode challenge token and compare visitor's guess with the trained neural listener."""
        try:
            raw = base64.urlsafe_b64decode(challenge_token.encode("ascii")).decode("utf-8")
            state = json.loads(raw)
        except Exception as exc:
            raise ValueError("Invalid challenge_token") from exc

        t_slot = int(state["t"])
        a_slot = int(state["a"])
        probs = [float(x) for x in state["p"]]
        user_ok = chosen_slot == t_slot
        agent_ok = a_slot == t_slot

        if user_ok and agent_ok:
            expl = f"Both you and the trained listener identified `{state['lbl']}` ({probs[t_slot]*100:.1f}% agent confidence)."
        elif user_ok and not agent_ok:
            expl = f"You outperformed the neural listener! Target was `{state['lbl']}`."
        elif not user_ok and agent_ok:
            expl = f"The trained listener decoded the speaker's convention (`{state['lbl']}`, {probs[t_slot]*100:.1f}% confidence)."
        else:
            expl = f"Ambiguous message: target was `{state['lbl']}`."

        return {
            "correct": user_ok,
            "target_slot": t_slot,
            "chosen_slot": chosen_slot,
            "agent_choice": a_slot,
            "agent_correct": agent_ok,
            "agent_confidences": probs,
            "explanation": expl,
        }

    @torch.no_grad()
    def run_custom_message_inference(
        self,
        run_id: str,
        message: list[int],
        candidate_ids: list[int] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """'Write a Message' mode: run live neural Listener inference on visitor-composed symbol strings."""
        run_bundle = self.get_run(run_id)
        if run_bundle["game"] != "referential":
            run_id = "tierA_M6_iterated"
            run_bundle = self.get_run(run_id)

        v_sz = int(run_bundle["vocab_size"])
        max_len = int(run_bundle["max_len"])
        use_eos = bool(run_bundle.get("use_eos", True))

        # Pad / clamp composed message to `(1, max_len)`
        padded = [max(0, min(v_sz - 1, int(x))) for x in message[:max_len]]
        while len(padded) < max_len:
            padded.append(0)
        msg_t = torch.tensor([padded], dtype=torch.int64)
        msg_masked, _ = mask_messages_after_eos(msg_t, eos_token_id=0, use_eos=use_eos)
        clean_msg = [int(x) for x in msg_masked[0].tolist()]

        rng = np.random.default_rng(seed)
        live_pair = self._load_live_pair(run_id)

        if live_pair is not None:
            _, lst, _ = live_pair
            if run_bundle["tier"] == "tier_a":
                ds = self._get_tier_a_dataset()
                cat = self._read_json("tier_a_catalog.json")
                if candidate_ids and len(candidate_ids) >= 2:
                    c_ids = np.array([max(0, min(ds.num_objects - 1, int(i))) for i in candidate_ids[:8]], dtype=np.int64)
                else:
                    c_ids = rng.choice(np.array(cat["test_indices"], dtype=np.int64), size=6, replace=False)
                cands_t = torch.from_numpy(ds.one_hot[c_ids][None, :, :])
                raw_cards = [ds.describe_object(int(i)) for i in c_ids]
            else:
                cat_b = self._read_json("tier_b_catalog.json")
                protos = self._get_tier_b_prototypes()
                if candidate_ids and len(candidate_ids) >= 2:
                    c_ids = np.array([max(0, min(len(protos) - 1, int(i))) for i in candidate_ids[:8]], dtype=np.int64)
                else:
                    c_ids = rng.choice(np.array(cat_b["test_classes"], dtype=np.int64), size=6, replace=False)
                cands_t = torch.from_numpy(protos[c_ids][None, :, :])
                s_map = {int(c["item_id"]): c for c in cat_b["species_cards"]}
                raw_cards = [s_map[int(i)] for i in c_ids]

            logits, _ = lst(cands_t, messages=msg_masked)
            probs = F.softmax(logits[0], dim=-1).numpy().round(4).tolist()
            picked = int(logits[0].argmax().item())
            cards = [
                {
                    "slot": idx,
                    "item_id": int(c_ids[idx]),
                    "label": raw_cards[idx]["label"],
                    "attributes": raw_cards[idx]["attributes"],
                    "factors": raw_cards[idx]["factors"],
                    "confidence": probs[idx],
                }
                for idx in range(len(c_ids))
            ]
            is_live = True
        else:
            # Nearest-Hamming precomputed table fallback
            objs = run_bundle["checkpoints"][-1]["objects"][:6]
            scores = np.array(
                [sum(1.0 for a, b in zip(clean_msg, o["message"], strict=False) if a == b) for o in objs],
                dtype=np.float64,
            )
            exp_s = np.exp(scores)
            probs = (exp_s / exp_s.sum()).round(4).tolist()
            picked = int(np.argmax(probs))
            cards = [
                {
                    "slot": idx,
                    "item_id": int(o["item_id"]),
                    "label": o["label"],
                    "attributes": o["attributes"],
                    "factors": o["factors"],
                    "confidence": probs[idx],
                }
                for idx, o in enumerate(objs)
            ]
            is_live = False

        return {
            "run_id": run_id,
            "live_inference": is_live,
            "message": clean_msg,
            "symbols": self._enrich_symbols(clean_msg, run_bundle),
            "picked_slot": picked,
            "candidates": cards,
        }


@lru_cache(maxsize=1)
def get_store() -> ArtifactStore:
    """Singleton cached ArtifactStore instance for FastAPI dependency injection."""
    return ArtifactStore(ARTIFACTS_DIR)
