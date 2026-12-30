"""Llama-style Transformer baseline with RoPE, RMSNorm, SwiGLU, and SDPA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch import Tensor

from streammind.model.mamba_block import RMSNorm


@dataclass
class TransformerConfig:
    """Configuration for TransformerLM."""

    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    head_dim: int = 64
    mlp_hidden_dim: int = 2048
    rope_theta: float = 10000.0
    vocab_size: int = 50257
    tie_embeddings: bool = True
    use_sdpa: bool = True
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_yaml(cls, path: str | Path) -> TransformerConfig:
        """Load TransformerConfig from a YAML file with a top-level ``model`` mapping."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        model_cfg = dict(raw.get("model", raw))
        model_cfg.pop("arch", None)
        return cls(**model_cfg)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)
        cos = freqs.cos()[None, None, :, :].to(dtype)
        sin = freqs.sin()[None, None, :, :].to(dtype)
        return cos, sin


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embeddings to a ``(B, H, L, head_dim)`` tensor."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and SDPA/vanilla attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_sdpa = use_sdpa
        inner_dim = n_heads * head_dim

        self.qkv_proj = nn.Linear(d_model, 3 * inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, d_model, bias=False)
        self.rope = RotaryEmbedding(head_dim, theta=rope_theta)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.use_sdpa:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=1,
            )
            attn_weights = F.softmax(scores + mask, dim=-1)
            attn_out = torch.matmul(attn_weights, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style transformer block."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            use_sdpa=config.use_sdpa,
        )
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config.d_model, config.mlp_hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class TransformerLM(nn.Module):
    """Llama-style Transformer language model baseline."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, only_trainable: bool = True) -> int:
        """Return unique parameter count (automatically deduplicating tied weights)."""
        return sum(
            p.numel() for p in self.parameters() if (not only_trainable or p.requires_grad)
        )

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Compute next-token logits and optional cross-entropy loss."""
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
