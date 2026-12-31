"""Hybrid Mamba + Transformer attention language model (stretch deliverable)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch import Tensor

from streammind.model.mamba_block import MambaBlock, RMSNorm
from streammind.model.transformer_baseline import TransformerBlock, TransformerConfig
from streammind.ops.scan_reference import selective_scan_ref


@dataclass
class HybridConfig:
    """Configuration for HybridLM (Mamba layers with periodic attention layers)."""

    d_model: int = 256
    n_layers: int = 8
    attn_every: int = 4
    n_heads: int = 4
    head_dim: int = 64
    mlp_hidden_dim: int = 688
    rope_theta: float = 10000.0
    d_state: int = 16
    expand: int = 2
    d_conv: int = 4
    dt_rank: int | None = None
    vocab_size: int = 50257
    tie_embeddings: bool = True
    use_sdpa: bool = True
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_yaml(cls, path: str | Path) -> HybridConfig:
        """Load HybridConfig from a YAML file with a top-level ``model`` mapping."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        model_cfg = dict(raw.get("model", raw))
        model_cfg.pop("arch", None)
        return cls(**model_cfg)


class HybridLM(nn.Module):
    """Mamba-based LM with one Transformer attention block every ``attn_every`` layers."""

    def __init__(
        self,
        config: HybridConfig,
        scan_fn: Callable[..., Tensor] = selective_scan_ref,
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)

        tf_cfg = TransformerConfig(
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            mlp_hidden_dim=config.mlp_hidden_dim,
            rope_theta=config.rope_theta,
            vocab_size=config.vocab_size,
            tie_embeddings=config.tie_embeddings,
            use_sdpa=config.use_sdpa,
            rms_norm_eps=config.rms_norm_eps,
        )

        layers: list[nn.Module] = []
        self.layer_types: list[str] = []
        for idx in range(config.n_layers):
            if config.attn_every > 0 and (idx + 1) % config.attn_every == 0:
                layers.append(TransformerBlock(tf_cfg))
                self.layer_types.append("attention")
            else:
                layers.append(
                    MambaBlock(
                        d_model=config.d_model,
                        d_state=config.d_state,
                        expand=config.expand,
                        d_conv=config.d_conv,
                        dt_rank=config.dt_rank,
                        rms_norm_eps=config.rms_norm_eps,
                        scan_fn=scan_fn,
                    )
                )
                self.layer_types.append("mamba")

        self.layers = nn.ModuleList(layers)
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
