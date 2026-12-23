"""Speaker and Listener neural architectures for Game 1 (Referential Game)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from lexicon.envs.referential import mask_messages_after_eos


@dataclass
class SpeakerOutput:
    """Outputs of a discrete or straight-through Gumbel speaker rollout."""

    messages: torch.Tensor  # (B, L) int64 post-EOS-masked discrete token IDs
    onehot: torch.Tensor | None  # (B, L, V) float32 straight-through one-hot (Gumbel mode)
    log_probs: torch.Tensor  # (B,) float32 sum of active token log-probs
    entropy: torch.Tensor  # (B,) float32 sum of active step entropies (in nats)
    effective_lengths: torch.Tensor  # (B,) float32 active token count
    state_encoding: torch.Tensor  # (B, H) float32 speaker object encoding (for baseline)
    step_logits: torch.Tensor  # (B, L, V) float32 raw step logits (for imitation / analysis)


class ReferentialSpeaker(nn.Module):
    """Object encoder + autoregressive GRU message decoder emitting discrete symbol strings."""

    def __init__(
        self,
        input_dim: int,
        vocab_size: int = 16,
        max_len: int = 4,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        use_eos: bool = True,
        eos_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.use_eos = use_eos
        self.eos_token_id = eos_token_id

        self.object_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        # Shared weight matrix for both discrete token embedding and one-hot Gumbel feedback
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.bos_embed = nn.Parameter(torch.randn(1, embed_dim) * 0.05)
        self.gru_cell = nn.GRUCell(embed_dim, hidden_dim)
        self.vocab_head = nn.Linear(hidden_dim, vocab_size)

    def forward_reinforce(self, x: torch.Tensor, greedy: bool = False) -> SpeakerOutput:
        """Sample discrete symbols autoregressively (or argmax when `greedy=True`)."""
        bsz = x.shape[0]
        device = x.device
        h_init = self.object_encoder(x)
        h = h_init
        prev_emb = self.bos_embed.expand(bsz, -1)

        tokens_list: list[torch.Tensor] = []
        log_probs_list: list[torch.Tensor] = []
        entropies_list: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []

        for _ in range(self.max_len):
            h = self.gru_cell(prev_emb, h)
            logits = self.vocab_head(h)
            logits_list.append(logits)
            dist = Categorical(logits=logits)
            tok = logits.argmax(dim=-1) if greedy else dist.sample()
            tokens_list.append(tok)
            log_probs_list.append(dist.log_prob(tok))
            entropies_list.append(dist.entropy())
            prev_emb = self.token_embed(tok)

        raw_messages = torch.stack(tokens_list, dim=1)  # (B, L)
        step_log_probs = torch.stack(log_probs_list, dim=1)  # (B, L)
        step_entropies = torch.stack(entropies_list, dim=1)  # (B, L)
        all_logits = torch.stack(logits_list, dim=1)  # (B, L, V)

        masked_messages, lengths = mask_messages_after_eos(
            raw_messages, eos_token_id=self.eos_token_id, use_eos=self.use_eos
        )
        # Mask gradients for steps strictly after first EOS
        pos_idx = torch.arange(self.max_len, device=device, dtype=torch.float32)[None, :]
        active_mask = (pos_idx < lengths[:, None]).to(torch.float32)

        total_log_prob = (step_log_probs * active_mask).sum(dim=1)
        total_entropy = (step_entropies * active_mask).sum(dim=1)

        return SpeakerOutput(
            messages=masked_messages,
            onehot=None,
            log_probs=total_log_prob,
            entropy=total_entropy,
            effective_lengths=lengths,
            state_encoding=h_init,
            step_logits=all_logits,
        )

    def forward_gumbel(self, x: torch.Tensor, tau: float = 1.0) -> SpeakerOutput:
        """Sample differentiable Straight-Through Gumbel-Softmax one-hot symbols during training."""
        bsz = x.shape[0]
        device = x.device
        h_init = self.object_encoder(x)
        h = h_init
        prev_emb = self.bos_embed.expand(bsz, -1)

        eos_onehot = F.one_hot(
            torch.tensor(self.eos_token_id, device=device),
            num_classes=self.vocab_size,
        ).to(torch.float32)[None, :].expand(bsz, -1)

        alive = torch.ones((bsz, 1), dtype=torch.float32, device=device)
        onehot_steps: list[torch.Tensor] = []
        entropies_list: list[torch.Tensor] = []
        alive_steps: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []

        for _ in range(self.max_len):
            h = self.gru_cell(prev_emb, h)
            logits = self.vocab_head(h)
            logits_list.append(logits)

            probs = F.softmax(logits, dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            step_ent = -(probs * log_p).sum(dim=-1)
            entropies_list.append(step_ent * alive.squeeze(-1))
            alive_steps.append(alive.squeeze(-1))

            y_st = F.gumbel_softmax(logits, tau=max(tau, 1e-3), hard=True, dim=-1)
            if self.use_eos:
                y_masked = alive * y_st + (1.0 - alive) * eos_onehot
                is_eos_step = y_st[:, self.eos_token_id : self.eos_token_id + 1]
                alive = alive * (1.0 - is_eos_step)
            else:
                y_masked = y_st

            onehot_steps.append(y_masked)
            prev_emb = y_masked @ self.token_embed.weight

        onehot_seq = torch.stack(onehot_steps, dim=1)  # (B, L, V)
        discrete_ids = onehot_seq.argmax(dim=-1)
        total_entropy = torch.stack(entropies_list, dim=1).sum(dim=1)
        eff_lengths = torch.stack(alive_steps, dim=1).sum(dim=1)
        all_logits = torch.stack(logits_list, dim=1)

        return SpeakerOutput(
            messages=discrete_ids,
            onehot=onehot_seq,
            log_probs=torch.zeros(bsz, dtype=torch.float32, device=device),
            entropy=total_entropy,
            effective_lengths=eff_lengths,
            state_encoding=h_init,
            step_logits=all_logits,
        )

    @torch.no_grad()
    def greedy_messages(self, x: torch.Tensor) -> torch.Tensor:
        """Emit deterministic discrete argmax messages (B, L) for evaluation and language tables."""
        was_training = self.training
        self.eval()
        out = self.forward_reinforce(x, greedy=True).messages
        if was_training:
            self.train()
        return out


class ReferentialListener(nn.Module):
    """GRU message encoder + dot-product candidate scorer."""

    def __init__(
        self,
        cand_dim: int,
        vocab_size: int = 16,
        hidden_dim: int = 128,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.cand_dim = cand_dim
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.msg_gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.msg_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.cand_encoder = nn.Sequential(
            nn.Linear(cand_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def encode_message(
        self,
        messages: torch.Tensor | None = None,
        messages_onehot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode either discrete integer tokens (B, L) or straight-through one-hot (B, L, V)."""
        if messages_onehot is not None:
            emb = messages_onehot @ self.token_embed.weight
        elif messages is not None:
            emb = self.token_embed(messages)
        else:
            raise ValueError("Provide either `messages` or `messages_onehot`.")

        _, h_last = self.msg_gru(emb)  # (1, B, H)
        return self.msg_proj(h_last.squeeze(0))

    def forward(
        self,
        candidates: torch.Tensor,
        messages: torch.Tensor | None = None,
        messages_onehot: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score C candidates via scaled dot product with the message representation.

        Returns:
          logits: (B, C) candidate score logits
          msg_repr: (B, H) message vector (usable for learned listener value baseline)
        """
        msg_repr = self.encode_message(messages=messages, messages_onehot=messages_onehot)  # (B, H)
        cand_repr = self.cand_encoder(candidates)  # (B, C, H)
        scale = 1.0 / math.sqrt(float(self.hidden_dim))
        logits = torch.einsum("bh,bch->bc", msg_repr, cand_repr) * scale
        return logits, msg_repr


class ValueBaseline(nn.Module):
    """Learned state-value MLP baseline V(s) for variance reduction in REINFORCE."""

    def __init__(self, state_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
