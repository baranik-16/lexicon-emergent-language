"""Guide, Walker, Centralised/Decentralised Critics, and TarMAC Attention architectures for Game 2."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class GuidePolicy(nn.Module):
    """Stationary Guide actor emitting `msg_len` discrete vocabulary symbols per step."""

    def __init__(
        self,
        obs_dim: int,
        vocab_size: int = 12,
        msg_len: int = 2,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.vocab_size = vocab_size
        self.msg_len = msg_len
        self.hidden_dim = hidden_dim

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.msg_head = nn.Linear(hidden_dim, msg_len * vocab_size)
        # Symmetry-breaking orthogonal init (Eccles et al., 2019) so I(M; Goal) > 0 at Update 1
        nn.init.orthogonal_(self.msg_head.weight, gain=1.8)
        nn.init.zeros_(self.msg_head.bias)

    def forward(self, guide_obs: torch.Tensor) -> torch.Tensor:
        """Return categorical logits of shape (..., msg_len, vocab_size)."""
        h = self.backbone(guide_obs)
        logits = self.msg_head(h)
        return logits.view(*guide_obs.shape[:-1], self.msg_len, self.vocab_size)

    def act(
        self,
        guide_obs: torch.Tensor,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) discrete messages and return (messages, joint_log_prob, sum_entropy)."""
        logits = self.forward(guide_obs)
        dist = Categorical(logits=logits)
        msgs = logits.argmax(dim=-1) if greedy else dist.sample()
        log_prob = dist.log_prob(msgs).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return msgs, log_prob, entropy

    def evaluate_actions(
        self,
        guide_obs: torch.Tensor,
        messages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute log_prob and entropy of stored discrete messages `(..., msg_len)`."""
        logits = self.forward(guide_obs)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(messages).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class TarMACDiscreteAttention(nn.Module):
    """TarMAC-style (Das et al., 2019) signature-key / query attention over discrete message slots.

    Each discrete message slot `s in 0..L-1` carries a symbol embedding plus a learned slot embedding,
    projected into a Signature Key `k_s` and Value `v_s`. Each receiving Walker `w` forms a Query `q_w`
    from its local observation encoding (including its walker identity & spatial state) and attends
    selectively across message slots via scaled dot-product attention.
    """

    def __init__(
        self,
        vocab_size: int,
        msg_len: int,
        walker_hidden_dim: int,
        embed_dim: int = 48,
        attn_dim: int = 48,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.msg_len = msg_len
        self.attn_dim = attn_dim

        # Reserve index `vocab_size` as a zero-vector silent pad token for channel-zeroed ablations
        self.sym_embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=vocab_size)
        self.slot_embed = nn.Parameter(torch.randn(1, msg_len, embed_dim) * 0.05)

        self.query_proj = nn.Linear(walker_hidden_dim, attn_dim)
        self.key_proj = nn.Linear(embed_dim, attn_dim)
        self.value_proj = nn.Linear(embed_dim, walker_hidden_dim)

    def forward(
        self,
        walker_h: torch.Tensor,
        messages: torch.Tensor,
        silenced: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend over `messages` (..., L) given `walker_h` (..., H).

        Returns:
          context: (..., H) attended communication vector
          attn_weights: (..., L) normalized attention weights summing to 1.0
        """
        if silenced:
            context = torch.zeros_like(walker_h)
            uniform_w = torch.full(
                (*walker_h.shape[:-1], self.msg_len),
                1.0 / float(self.msg_len),
                dtype=walker_h.dtype,
                device=walker_h.device,
            )
            return context, uniform_w

        tok_e = self.sym_embed(messages) + self.slot_embed  # (..., L, E)
        keys = self.key_proj(tok_e)  # (..., L, A)
        vals = self.value_proj(tok_e)  # (..., L, H)
        query = self.query_proj(walker_h).unsqueeze(-2)  # (..., 1, A)

        scores = torch.matmul(query, keys.transpose(-2, -1)).squeeze(-2) / math.sqrt(float(self.attn_dim))
        weights = F.softmax(scores, dim=-1)  # (..., L)
        context = torch.einsum("...l,...lh->...h", weights, vals)
        return context, weights


class WalkerPolicy(nn.Module):
    """Decentralised Walker movement policy conditioned on local observation + discrete Guide message."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 5,
        vocab_size: int = 12,
        msg_len: int = 2,
        hidden_dim: int = 128,
        use_tarmac_attention: bool = False,
        untargeted_mean_pool: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.vocab_size = vocab_size
        self.msg_len = msg_len
        self.hidden_dim = hidden_dim
        self.use_tarmac_attention = use_tarmac_attention
        self.untargeted_mean_pool = untargeted_mean_pool

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        if use_tarmac_attention:
            self.tarmac = TarMACDiscreteAttention(
                vocab_size=vocab_size,
                msg_len=msg_len,
                walker_hidden_dim=hidden_dim,
            )
            self.msg_flat_proj = None
        else:
            self.tarmac = None
            self.sym_embed = nn.Embedding(vocab_size + 1, 32, padding_idx=vocab_size)
            in_msg_dim = 32 if untargeted_mean_pool else (msg_len * 32)
            self.msg_flat_proj = nn.Sequential(
                nn.Linear(in_msg_dim, hidden_dim),
                nn.Tanh(),
            )

        self.film_gamma = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.film_beta = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(
        self,
        walker_obs: torch.Tensor,
        messages: torch.Tensor,
        silenced: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute movement logits `(..., 5)` and optional TarMAC attention weights `(..., L)`."""
        h_obs = self.obs_encoder(walker_obs)
        if self.use_tarmac_attention:
            assert self.tarmac is not None
            msg_ctx, attn_w = self.tarmac(h_obs, messages, silenced=silenced)
        else:
            assert self.msg_flat_proj is not None
            if silenced:
                msg_ctx = torch.zeros_like(h_obs)
            elif self.untargeted_mean_pool:
                emb = self.sym_embed(messages).mean(dim=-2)
                msg_ctx = self.msg_flat_proj(emb)
            else:
                emb = self.sym_embed(messages).reshape(*messages.shape[:-1], -1)
                msg_ctx = self.msg_flat_proj(emb)
            attn_w = None

        # Multiplicative FiLM conditioning lets discrete message symbols gate visible landmark directions
        h_mod = h_obs * (1.0 + self.film_gamma(msg_ctx)) + self.film_beta(msg_ctx)
        joint = torch.cat([h_mod, msg_ctx], dim=-1)
        return self.action_head(joint), attn_w

    def act(
        self,
        walker_obs: torch.Tensor,
        messages: torch.Tensor,
        greedy: bool = False,
        silenced: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, attn_w = self.forward(walker_obs, messages, silenced=silenced)
        dist = Categorical(logits=logits)
        acts = logits.argmax(dim=-1) if greedy else dist.sample()
        return acts, dist.log_prob(acts), dist.entropy(), attn_w

    def evaluate_actions(
        self,
        walker_obs: torch.Tensor,
        messages: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward(walker_obs, messages, silenced=False)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy()


class NavValueCritic(nn.Module):
    """State-value critic V(s) used in either Decentralised (IPPO) or Centralised (MAPPO) mode."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
