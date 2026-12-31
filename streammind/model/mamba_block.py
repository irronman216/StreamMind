"""Mamba block and RMSNorm building blocks."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from streammind.ops.scan_reference import selective_scan_ref


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class MambaBlock(nn.Module):
    """Single Mamba selective state space block with pre-norm and residual connection."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        dt_rank: int | None = None,
        rms_norm_eps: float = 1e-5,
        selective: bool = True,
        use_conv: bool = True,
        scan_fn: Callable[..., Tensor] = selective_scan_ref,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = expand * d_model
        self.d_conv = d_conv
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank
        self.selective = selective
        self.use_conv = use_conv
        self.scan_fn = scan_fn

        self.norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        if use_conv:
            # Depthwise causal convolution over the sequence dimension.
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                bias=True,
            )
        else:
            self.conv1d = None

        if selective:
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            self._init_dt_bias()
        else:
            # Fixed (LTI) SSM ablation: input-independent Delta, B, C.
            self.dt_const = nn.Parameter(torch.zeros(self.d_inner, dtype=torch.float32))
            self.B_const = nn.Parameter(torch.randn(d_state) * 0.02)
            self.C_const = nn.Parameter(torch.randn(d_state) * 0.02)

        # Keep SSM parameters (A_log, D) initialized in fp32.
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _init_dt_bias(self, dt_min: float = 0.001, dt_max: float = 0.1) -> None:
        """Initialize dt_proj bias so softplus(bias) lies in [dt_min, dt_max]."""
        with torch.no_grad():
            dt = torch.exp(
                torch.rand(self.d_inner, dtype=torch.float32)
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            inv_softplus = dt + torch.log(-torch.expm1(-dt))
            self.dt_proj.bias.copy_(inv_softplus)

    def forward(self, x: Tensor) -> Tensor:
        """Apply Mamba block with pre-norm and residual connection.

        Args:
            x: Input tensor of shape ``(batch, length, d_model)``.

        Returns:
            Output tensor of shape ``(batch, length, d_model)``.
        """
        batch, seq_len, _ = x.shape
        residual = x
        x_norm = self.norm(x)

        xz = self.in_proj(x_norm)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        if self.conv1d is not None:
            # Causal depthwise conv1d: (B, L, D) -> (B, D, L) -> slice to L -> (B, L, D)
            x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        else:
            x_conv = x_branch
        x_conv = F.silu(x_conv)

        if self.selective:
            x_dbl = self.x_proj(x_conv)
            dt_raw, B_param, C_param = torch.split(
                x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            delta = F.softplus(self.dt_proj(dt_raw).float())
        else:
            delta = F.softplus(self.dt_const.float()).view(1, 1, -1).expand(batch, seq_len, -1)
            B_param = self.B_const.view(1, 1, -1).expand(batch, seq_len, -1)
            C_param = self.C_const.view(1, 1, -1).expand(batch, seq_len, -1)

        A = -torch.exp(self.A_log.float())

        y = self.scan_fn(x_conv, delta, A, B_param, C_param, self.D.float())
        y = y * F.silu(z_branch)

        return residual + self.out_proj(y)
