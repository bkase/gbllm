"""Memmapped uint16 token dataset + BPTT & causal-window batchers (PyTorch).

Exact on-disk format parity with ``gbtrain/data.py`` (``train.npy``, ``val.npy``,
``meta.json``), using ``np.load(..., mmap_mode='r')`` so multi-hundred-million
token corpora stream cleanly without loading the full array into host RAM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class Dataset:
    train: np.ndarray  # uint16 (memmap or in-memory)
    val: np.ndarray  # uint16 (memmap or in-memory)
    vocab_size: int

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "train.npy", np.asarray(self.train, dtype=np.uint16))
        np.save(out / "val.npy", np.asarray(self.val, dtype=np.uint16))
        (out / "meta.json").write_text(
            json.dumps(
                {
                    "vocab_size": int(self.vocab_size),
                    "train_tokens": int(self.train.size),
                    "val_tokens": int(self.val.size),
                    "dtype": "uint16",
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, out_dir: str | Path, mmap: bool = True) -> "Dataset":
        out = Path(out_dir)
        meta = json.loads((out / "meta.json").read_text())
        mode = "r" if mmap else None
        return cls(
            train=np.load(out / "train.npy", mmap_mode=mode),
            val=np.load(out / "val.npy", mmap_mode=mode),
            vocab_size=int(meta["vocab_size"]),
        )


def bptt_num_steps(n_tokens: int, seq_len: int, lanes: int) -> int:
    """Number of truncated-BPTT windows in one pass over ``n_tokens``."""
    if seq_len < 1 or lanes < 1:
        raise ValueError("seq_len and lanes must be >= 1")
    per_lane = n_tokens // lanes
    if per_lane < seq_len + 1:
        raise ValueError(
            f"stream too short: {n_tokens} tokens, {lanes} lanes -> "
            f"{per_lane}/lane < seq_len+1={seq_len + 1}"
        )
    return (per_lane - 1) // seq_len


def iter_bptt_batches(
    tokens: np.ndarray,
    seq_len: int,
    lanes: int,
    start_step: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(x, y)`` int64 arrays of shape ``(lanes, seq_len)``.

    Exact lane layout parity with ``gbtrain.data.iter_bptt_batches``, slicing
    from a zero-copy reshaped memmap view so RAM stays O(lanes * seq_len).
    """
    n_steps = bptt_num_steps(int(tokens.size), seq_len, lanes)
    per_lane = int(tokens.size) // lanes
    grid = tokens[: lanes * per_lane].reshape(lanes, per_lane)
    for t in range(start_step % max(1, n_steps), n_steps):
        lo = t * seq_len
        x = np.asarray(grid[:, lo : lo + seq_len], dtype=np.int64)
        y = np.asarray(grid[:, lo + 1 : lo + seq_len + 1], dtype=np.int64)
        yield x, y


def iter_causal_batches(
    tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    seed: int = 0,
    start_step: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Infinite deterministic random causal window iterator for Transformer teacher.

    Yields ``(x, y)`` int64 arrays of shape ``(batch_size, seq_len)`` sampled
    directly from the memmapped token stream.
    """
    if seq_len < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be >= 1")
    max_start = int(tokens.size) - seq_len - 1
    if max_start < 0:
        raise ValueError(
            f"stream too short for causal windows: {tokens.size} < seq_len+1={seq_len + 1}"
        )
    rng = np.random.default_rng(seed)
    # Fast-forward deterministically if resuming.
    if start_step > 0:
        for _ in range(start_step):
            rng.integers(0, max_start + 1, size=batch_size)
    offsets = np.arange(seq_len, dtype=np.int64)[None, :]
    while True:
        starts = rng.integers(0, max_start + 1, size=batch_size, dtype=np.int64)[:, None]
        idx = starts + offsets
        x = np.asarray(tokens[idx], dtype=np.int64)
        y = np.asarray(tokens[idx + 1], dtype=np.int64)
        yield x, y


def iter_sequential_windows(
    tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Non-overlapping sequential causal windows for deterministic teacher val eval."""
    if seq_len < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be >= 1")
    stride = seq_len
    n_windows = (int(tokens.size) - 1) // stride
    if n_windows < batch_size:
        # Fall back to lane-partitioned eval if stream is tiny.
        safe_lanes = min(batch_size, max(1, int(tokens.size) // (seq_len + 1)))
        yield from iter_bptt_batches(tokens, seq_len, safe_lanes)
        return
    n_batches = n_windows // batch_size
    offsets = np.arange(seq_len, dtype=np.int64)[None, :]
    for b in range(n_batches):
        starts = (np.arange(b * batch_size, (b + 1) * batch_size, dtype=np.int64) * stride)[:, None]
        idx = starts + offsets
        x = np.asarray(tokens[idx], dtype=np.int64)
        y = np.asarray(tokens[idx + 1], dtype=np.int64)
        yield x, y


def byte_len_table_from_vocab_json(vocab_json: str | Path) -> np.ndarray:
    """Build ``[V]`` int32 raw-byte length table directly from ``gbllm_bpe.v2`` JSON."""
    obj = json.loads(Path(vocab_json).read_text())
    vocab_size = int(obj["vocab_size"])
    table = obj["id_bytes_hex"]
    return np.array(
        [len(bytes.fromhex(table[str(i)])) for i in range(vocab_size)],
        dtype=np.int32,
    )


def load_bpe_model(vocab_json: str | Path):
    """Load ``gbtrain.tokenizer.BPEModel`` (pure stdlib, no MLX required)."""
    from gbtrain.tokenizer import BPEModel

    return BPEModel.load(vocab_json)
