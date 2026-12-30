"""Constant-state recurrent single-step inference mode for StreamMind."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from streammind.model.mamba_block import MambaBlock
    from streammind.model.mamba_lm import MambaLM


@dataclass
class MambaBlockState:
    """Recurrent state for a single MambaBlock."""

    conv_state: Tensor  # (batch, d_inner, d_conv)
    ssm_state: Tensor  # (batch, d_inner, d_state), fp32


@dataclass
class MambaLMState:
    """Recurrent state across all layers of MambaLM."""

    layer_states: list[MambaBlockState]


def selective_scan_step(
    x_t: Tensor,
    delta_t: Tensor,
    A: Tensor,
    B_t: Tensor,
    C_t: Tensor,
    state: Tensor,
    D: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Perform a single recurrent selective-scan step.

    Args:
        x_t: Input at step ``t`` of shape ``(batch, d_inner)``.
        delta_t: Step size at step ``t`` of shape ``(batch, d_inner)``.
        A: Diagonal state matrix of shape ``(d_inner, d_state)``.
        B_t: Input projection at step ``t`` of shape ``(batch, d_state)``.
        C_t: Output projection at step ``t`` of shape ``(batch, d_state)``.
        state: Previous hidden state of shape ``(batch, d_inner, d_state)``.
        D: Optional skip connection of shape ``(d_inner,)``.

    Returns:
        ``(y_t, next_state)`` where ``y_t`` has shape ``(batch, d_inner)``
        in ``x_t.dtype`` and ``next_state`` has shape ``(batch, d_inner, d_state)``.
    """
    out_dtype = x_t.dtype
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    x_f = x_t.to(acc_dtype)
    delta_f = delta_t.to(acc_dtype)
    A_f = A.to(acc_dtype)
    B_f = B_t.to(acc_dtype)
    C_f = C_t.to(acc_dtype)
    state_f = state.to(acc_dtype)

    delta_A = torch.exp(delta_f.unsqueeze(-1) * A_f)
    delta_B_x = (delta_f * x_f).unsqueeze(-1) * B_f.unsqueeze(1)

    next_state = delta_A * state_f + delta_B_x
    y_t = (next_state * C_f.unsqueeze(1)).sum(dim=-1)
    if D is not None:
        y_t = y_t + x_f * D.to(acc_dtype)

    return y_t.to(out_dtype), next_state


def init_block_state(
    block: MambaBlock,
    batch_size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> MambaBlockState:
    """Allocate zero-initialized recurrent state for a MambaBlock."""
    conv_state = torch.zeros(
        (batch_size, block.d_inner, block.d_conv), device=device, dtype=dtype
    )
    ssm_state = torch.zeros(
        (batch_size, block.d_inner, block.d_state), device=device, dtype=torch.float32
    )
    return MambaBlockState(conv_state=conv_state, ssm_state=ssm_state)


def init_lm_state(
    model: MambaLM,
    batch_size: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> MambaLMState:
    """Allocate zero-initialized recurrent state for all layers in MambaLM."""
    if device is None:
        device = model.embedding.weight.device
    if dtype is None:
        dtype = model.embedding.weight.dtype
    return MambaLMState(
        layer_states=[
            init_block_state(layer, batch_size=batch_size, device=device, dtype=dtype)
            for layer in model.layers
        ]
    )


def mamba_block_step(
    block: MambaBlock,
    x_t: Tensor,
    state: MambaBlockState,
) -> tuple[Tensor, MambaBlockState]:
    """Run one token through a MambaBlock using its constant-size recurrent state.

    Args:
        block: The :class:`MambaBlock` module.
        x_t: Token hidden state of shape ``(batch, d_model)``.
        state: Previous :class:`MambaBlockState`.

    Returns:
        ``(out_t, next_state)`` where ``out_t`` has shape ``(batch, d_model)``.
    """
    residual = x_t
    x_norm = block.norm(x_t)

    xz = block.in_proj(x_norm)
    x_branch, z_branch = xz.chunk(2, dim=-1)

    # Shift sliding conv buffer left and append current x_branch: (B, D, d_conv)
    conv_state = torch.cat([state.conv_state[:, :, 1:], x_branch.unsqueeze(-1)], dim=-1)
    # Depthwise conv1d weight has shape (d_inner, 1, d_conv)
    conv_weight = block.conv1d.weight.squeeze(1)
    x_conv = (conv_state * conv_weight).sum(dim=-1)
    if block.conv1d.bias is not None:
        x_conv = x_conv + block.conv1d.bias
    x_conv = F.silu(x_conv)

    x_dbl = block.x_proj(x_conv)
    dt_raw, B_t, C_t = torch.split(
        x_dbl, [block.dt_rank, block.d_state, block.d_state], dim=-1
    )
    delta_t = F.softplus(block.dt_proj(dt_raw).float())
    A = -torch.exp(block.A_log.float())

    y_t, next_ssm_state = selective_scan_step(
        x_conv, delta_t, A, B_t, C_t, state.ssm_state, D=block.D.float()
    )
    y_t = y_t * F.silu(z_branch)
    out_t = residual + block.out_proj(y_t)
    return out_t, MambaBlockState(conv_state=conv_state, ssm_state=next_ssm_state)


def mamba_lm_step(
    model: MambaLM,
    token_id: Tensor,
    state: MambaLMState,
) -> tuple[Tensor, MambaLMState]:
    """Run one token ID through MambaLM and return ``(logits, next_state)``.

    Args:
        model: The :class:`MambaLM` module.
        token_id: Token IDs of shape ``(batch,)`` or ``(batch, 1)``.
        state: Previous :class:`MambaLMState`.

    Returns:
        ``(logits, next_state)`` where ``logits`` has shape ``(batch, vocab_size)``.
    """
    if token_id.ndim == 2:
        if token_id.shape[1] != 1:
            raise ValueError(f"Expected token_id shape (B,) or (B, 1), got {tuple(token_id.shape)}")
        token_id = token_id.squeeze(1)

    x = model.embedding(token_id)
    next_layer_states: list[MambaBlockState] = []
    for layer, layer_state in zip(model.layers, state.layer_states):
        x, next_layer_state = mamba_block_step(layer, x, layer_state)
        next_layer_states.append(next_layer_state)

    x = model.norm_f(x)
    logits = model.lm_head(x)
    return logits, MambaLMState(layer_states=next_layer_states)


@torch.no_grad()
def generate_recurrent(
    model: MambaLM,
    prompt_ids: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Autoregressively generate tokens using constant-size recurrent state.

    Args:
        model: Trained :class:`MambaLM`.
        prompt_ids: Prompt token IDs of shape ``(batch, prompt_len)``.
        max_new_tokens: Number of new tokens to generate.
        temperature: Sampling temperature (``0.0`` for greedy decoding).
        top_k: Optional top-k filtering before sampling.

    Returns:
        Token IDs of shape ``(batch, prompt_len + max_new_tokens)``.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[1] == 0:
        raise ValueError(
            f"Expected prompt_ids of shape (batch, prompt_len >= 1), got {tuple(prompt_ids.shape)}"
        )

    batch_size, prompt_len = prompt_ids.shape
    state = init_lm_state(model, batch_size=batch_size)

    logits = None
    for t in range(prompt_len):
        logits, state = mamba_lm_step(model, prompt_ids[:, t], state)

    generated = [prompt_ids]
    for _ in range(max_new_tokens):
        assert logits is not None
        if temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            scaled = logits / temperature
            if top_k is not None and top_k > 0:
                values, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled = scaled.masked_fill(scaled < values[:, [-1]], float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated.append(next_token)
        logits, state = mamba_lm_step(model, next_token, state)

    return torch.cat(generated, dim=1)
