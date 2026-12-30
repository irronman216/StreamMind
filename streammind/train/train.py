"""Training loop for StreamMind (MambaLM and TransformerLM baseline)."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from streammind.model import MambaConfig, MambaLM, TransformerConfig, TransformerLM
from streammind.ops import selective_scan_parallel_torch, selective_scan_ref
from streammind.train.data import SyntheticTokenDataset, create_dataloader


@dataclass
class TrainConfig:
    """Shared training recipe for Mamba and Transformer baseline runs."""

    arch: str = "mamba"
    model_config_path: str = "configs/tiny.yaml"
    scan_backend: str = "parallel_torch"
    seq_len: int = 256
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    dtype: str = "float32"
    log_interval: int = 10
    save_interval: int = 0
    checkpoint_dir: str | None = None
    resume_from: str | None = None
    use_wandb: bool = False


def set_seed(seed: int) -> None:
    """Set Python/PyTorch RNG seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    """Compute learning rate with linear warmup followed by cosine decay."""
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def build_model(
    arch: str,
    config_path: str | Path,
    scan_backend: str = "parallel_torch",
) -> nn.Module:
    """Instantiate MambaLM or TransformerLM from a YAML config."""
    if arch == "mamba":
        scan_fn = (
            selective_scan_parallel_torch
            if scan_backend == "parallel_torch"
            else selective_scan_ref
        )
        return MambaLM(MambaConfig.from_yaml(config_path), scan_fn=scan_fn)
    if arch == "transformer":
        return TransformerLM(TransformerConfig.from_yaml(config_path))
    raise ValueError(f"Unknown arch {arch!r}; expected 'mamba' or 'transformer'")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: TrainConfig,
) -> None:
    """Save model, optimizer, step, and config to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
        },
        out_path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> int:
    """Load model (and optional optimizer) state, returning the saved step."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"])


def train(
    model: nn.Module,
    dataloader: DataLoader[Any],
    cfg: TrainConfig,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run the training loop and return summary metrics."""
    set_seed(cfg.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    start_step = 0
    if cfg.resume_from is not None:
        start_step = load_checkpoint(cfg.resume_from, model, optimizer, map_location=device)

    use_autocast = device.type == "cuda" and cfg.dtype == "bfloat16"
    autocast_ctx = torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_autocast,
    )

    wandb_run = None
    if cfg.use_wandb:
        import wandb

        wandb_run = wandb.init(project="streammind", config=asdict(cfg))

    data_iter = iter(dataloader)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, y = next(data_iter)
        return x.to(device), y.to(device)

    losses: list[float] = []
    t0 = time.perf_counter()
    total_tokens = 0

    for step in range(start_step, cfg.max_steps):
        lr_now = cosine_lr(step, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            x, y = next_batch()
            total_tokens += x.numel()
            with autocast_ctx:
                _, loss = model(x, targets=y)
                scaled_loss = loss / cfg.grad_accum_steps
            scaled_loss.backward()
            step_loss += float(loss.detach()) / cfg.grad_accum_steps

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        losses.append(step_loss)

        if cfg.log_interval > 0 and ((step + 1) % cfg.log_interval == 0 or step == start_step):
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_s = total_tokens / elapsed
            print(
                f"step {step + 1}/{cfg.max_steps} | loss {step_loss:.4f} | "
                f"lr {lr_now:.2e} | grad_norm {grad_norm:.2f} | tok/s {tok_s:.0f}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": step_loss,
                        "train/lr": lr_now,
                        "train/grad_norm": grad_norm,
                        "train/tok_per_sec": tok_s,
                    },
                    step=step + 1,
                )

        if (
            cfg.save_interval > 0
            and cfg.checkpoint_dir is not None
            and (step + 1) % cfg.save_interval == 0
        ):
            save_checkpoint(
                Path(cfg.checkpoint_dir) / f"step_{step + 1}.pt",
                model,
                optimizer,
                step + 1,
                cfg,
            )

    elapsed = max(1e-6, time.perf_counter() - t0)
    if wandb_run is not None:
        wandb_run.finish()

    return {
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "steps_completed": len(losses),
        "tokens_per_sec": total_tokens / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StreamMind or Transformer baseline.")
    parser.add_argument("--arch", choices=["mamba", "transformer"], default="mamba")
    parser.add_argument("--model-config", default="configs/tiny.yaml")
    parser.add_argument(
        "--scan-backend", choices=["reference", "parallel_torch"], default="parallel_torch"
    )
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()

    cfg = TrainConfig(
        arch=args.arch,
        model_config_path=args.model_config,
        scan_backend=args.scan_backend,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
    )
    model = build_model(cfg.arch, cfg.model_config_path, scan_backend=cfg.scan_backend)
    vocab_size = model.config.vocab_size
    dataset = SyntheticTokenDataset(
        num_samples=max(cfg.batch_size * 4, 32),
        seq_len=cfg.seq_len,
        vocab_size=vocab_size,
        seed=cfg.seed,
    )
    loader = create_dataloader(dataset, batch_size=cfg.batch_size)
    train(model, loader, cfg)


if __name__ == "__main__":
    main()
