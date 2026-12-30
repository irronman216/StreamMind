"""Data loading utilities for StreamMind training and sanity checks."""

from __future__ import annotations

from typing import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, IterableDataset


class PackedTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Fixed-length (input, target) slices from a flat 1D token tensor."""

    def __init__(self, tokens: Tensor, seq_len: int) -> None:
        if tokens.ndim != 1:
            raise ValueError(f"Expected 1D token tensor, got shape {tuple(tokens.shape)}")
        if tokens.numel() < seq_len + 1:
            raise ValueError(
                f"Need at least seq_len + 1 ({seq_len + 1}) tokens, got {tokens.numel()}"
            )
        self.tokens = tokens.long()
        self.seq_len = seq_len
        self.n_chunks = (self.tokens.numel() - 1) // seq_len

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        start = idx * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


class SyntheticTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Deterministic synthetic token dataset for offline sanity checks."""

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        vocab_size: int,
        seed: int = 42,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        # Repeat a learnable motif mixed with noise so loss clearly drops.
        motif_len = min(16, seq_len)
        motif = torch.randint(0, vocab_size, (motif_len,), generator=gen)
        data = motif.repeat((seq_len + 1) // motif_len + 1)[: seq_len + 1]
        self.data = data.unsqueeze(0).repeat(num_samples, 1)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        row = self.data[idx]
        return row[:-1], row[1:]


class StreamingHFDataset(IterableDataset[tuple[Tensor, Tensor]]):
    """Streaming packed token dataset backed by Hugging Face ``datasets``."""

    def __init__(
        self,
        dataset_name: str,
        tokenizer_name: str = "gpt2",
        seq_len: int = 1024,
        split: str = "train",
        subset: str | None = None,
        text_field: str = "text",
        seed: int = 42,
        shuffle_buffer: int = 1000,
    ) -> None:
        self.dataset_name = dataset_name
        self.tokenizer_name = tokenizer_name
        self.seq_len = seq_len
        self.split = split
        self.subset = subset
        self.text_field = text_field
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        eos_id = tokenizer.eos_token_id
        ds = load_dataset(
            self.dataset_name,
            self.subset,
            split=self.split,
            streaming=True,
        )
        if self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)

        buffer: list[int] = []
        for row in ds:
            text = row.get(self.text_field, "")
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids.append(eos_id)
            buffer.extend(ids)
            while len(buffer) >= self.seq_len + 1:
                chunk = torch.tensor(buffer[: self.seq_len + 1], dtype=torch.long)
                buffer = buffer[self.seq_len :]
                yield chunk[:-1], chunk[1:]


def create_dataloader(
    dataset: Dataset[tuple[Tensor, Tensor]] | IterableDataset[tuple[Tensor, Tensor]],
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Create a DataLoader handling both map-style and streaming datasets."""
    is_iterable = isinstance(dataset, IterableDataset)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and not is_iterable),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
