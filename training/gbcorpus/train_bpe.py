"""Fast exact byte-level BPE trainer and cached encoder emitting ``gbllm_bpe.v2``.

Produces the EXACT ``gbllm_bpe.v2`` JSON schema accepted by both:
  * ``training/gbtrain/tokenizer.py::BPEModel.from_json``
  * ``gbf-data/src/bpe.rs::BpeModel::from_json``

Algorithm:
  Uses an inverted pair-to-word index and a lazy min-heap keyed by
  ``(-count, -a, -b)`` so tie-breaking matches ``gbtrain.tokenizer.train_bpe``
  (``max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))``) bit-for-bit
  while running ~100-300x faster on 50-100 MB corpora.
"""

from __future__ import annotations

import heapq
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from gbtrain.conformance import save_vectors, verify_vectors
from gbtrain.tokenizer import BASE_VOCAB, BPEModel, _PATTERN


def count_pretokens(
    texts: Iterable[str],
    *,
    pattern: str = _PATTERN,
    doc_separator: str | None = None,
) -> Counter[bytes]:
    """Stream-count unique pre-token UTF-8 byte chunks across ``texts``."""
    rx = re.compile(pattern)
    word_counts: Counter[bytes] = Counter()
    sep_chunks: list[bytes] | None = None
    if doc_separator:
        sep_chunks = [c.encode("utf-8") for c in rx.findall(doc_separator)]

    first = True
    for text in texts:
        if not text:
            continue
        if not first and sep_chunks:
            for sc in sep_chunks:
                word_counts[sc] += 1
        first = False
        for chunk in rx.findall(text):
            word_counts[chunk.encode("utf-8")] += 1
    return word_counts


def find_safe_chunk_split(buf: bytes) -> int:
    """Return a byte index ``cut > 0`` where splitting never tears a pre-token or UTF-8 char.

    A cut immediately after ``\\n`` and before a non-whitespace ASCII byte
    (``0x21..0x7E``) or UTF-8 lead byte (``>= 0xC0``) preserves ``\\n\\n`` runs
    and optional-leading-space tokens identically to whole-file tokenization.
    Returns ``0`` if no safe split point exists in ``buf``.
    """
    pos = len(buf) - 1
    while pos > 0:
        nl = buf.rfind(b"\n", 0, pos)
        if nl == -1:
            return 0
        nxt = buf[nl + 1]
        if (0x21 <= nxt <= 0x7E) or nxt >= 0xC0:
            return nl + 1
        pos = nl
    return 0


def count_pretokens_from_file(
    path: str | Path,
    *,
    byte_cap: int | None = None,
    pattern: str = _PATTERN,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[Counter[bytes], int]:
    """Stream-count pre-tokens from a UTF-8 text file up to ``byte_cap`` bytes.

    Splits reads on safe newline-to-non-whitespace boundaries so pre-token
    chunks (including ``\\n\\n``) are never torn across buffer edges.
    Returns ``(word_counts, bytes_read)``.
    """
    rx = re.compile(pattern)
    word_counts: Counter[bytes] = Counter()
    total_read = 0
    file_path = Path(path)

    with file_path.open("rb") as f:
        buf = b""
        while True:
            if byte_cap is not None and byte_cap > 0:
                remaining = byte_cap - total_read
                if remaining <= 0:
                    break
                to_read = min(chunk_bytes, remaining)
            else:
                to_read = chunk_bytes

            data = f.read(to_read)
            if not data:
                break
            total_read += len(data)
            buf += data

            cut = find_safe_chunk_split(buf)
            if cut > 0:
                piece = buf[:cut]
                buf = buf[cut:]
                text = piece.decode("utf-8", errors="replace")
                for chunk in rx.findall(text):
                    word_counts[chunk.encode("utf-8")] += 1

        if buf:
            # Trim incomplete trailing UTF-8 sequence if capped mid-char
            end = len(buf)
            while end > 0 and (buf[end - 1] & 0xC0) == 0x80:
                end -= 1
            if end > 0 and buf[end - 1] >= 0xC0:
                # Check if leading byte has enough continuation bytes
                lead = buf[end - 1]
                expected_len = (
                    2 if (lead & 0xE0) == 0xC0 else 3 if (lead & 0xF0) == 0xE0 else 4
                )
                if len(buf) - (end - 1) < expected_len:
                    buf = buf[: end - 1]
            text = buf.decode("utf-8", errors="replace")
            for chunk in rx.findall(text):
                word_counts[chunk.encode("utf-8")] += 1

    return word_counts, total_read


def train_bpe_from_counts(
    word_counts: Counter[bytes],
    vocab_size: int,
    *,
    pattern: str = _PATTERN,
) -> BPEModel:
    """Train byte-level BPE from pre-token frequency counts using an incremental heap.

    Produces the exact same merge sequence as ``gbtrain.tokenizer.train_bpe``.
    """
    if vocab_size < BASE_VOCAB:
        raise ValueError(f"vocab_size must be >= {BASE_VOCAB}, got {vocab_size}")
    if vocab_size > 65536:
        raise ValueError(f"vocab_size must fit uint16 (<= 65536), got {vocab_size}")

    n_merges = vocab_size - BASE_VOCAB
    if n_merges == 0 or not word_counts:
        return BPEModel(merges=[], pattern=pattern)

    words: list[list[int]] = []
    freqs: list[int] = []
    pair_counts: dict[tuple[int, int], int] = {}
    pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

    for raw_word, freq in word_counts.items():
        if freq <= 0 or len(raw_word) < 2:
            continue
        wi = len(words)
        ids = list(raw_word)
        words.append(ids)
        freqs.append(freq)
        for j in range(len(ids) - 1):
            pair = (ids[j], ids[j + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + freq
            pair_to_words[pair].add(wi)

    # Min-heap on (-count, -a, -b) -> pops largest (count, (a, b))
    heap: list[tuple[int, int, int]] = [
        (-cnt, -p[0], -p[1]) for p, cnt in pair_counts.items() if cnt > 0
    ]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    for step in range(n_merges):
        best_pair: tuple[int, int] | None = None
        while heap:
            neg_cnt, neg_a, neg_b = heapq.heappop(heap)
            cand = (-neg_a, -neg_b)
            cur = pair_counts.get(cand, 0)
            if cur == -neg_cnt and cur > 0:
                best_pair = cand
                break
        if best_pair is None:
            break

        a, b = best_pair
        new_id = BASE_VOCAB + step
        merges.append(best_pair)

        affected = list(pair_to_words.pop(best_pair, ()))
        dirty_pairs: set[tuple[int, int]] = set()

        for wi in affected:
            ids = words[wi]
            n = len(ids)
            if n < 2:
                continue

            merged: list[int] = []
            i = 0
            changed = False
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                    changed = True
                else:
                    merged.append(ids[i])
                    i += 1

            if not changed:
                continue

            freq = freqs[wi]
            # Subtract every old adjacent pair with multiplicity
            for j in range(n - 1):
                p = (ids[j], ids[j + 1])
                pair_counts[p] = pair_counts.get(p, 0) - freq
                dirty_pairs.add(p)

            # Add every new adjacent pair with multiplicity
            m = len(merged)
            for j in range(m - 1):
                p = (merged[j], merged[j + 1])
                pair_counts[p] = pair_counts.get(p, 0) + freq
                pair_to_words[p].add(wi)
                dirty_pairs.add(p)

            words[wi] = merged

        # Ensure merged pair is cleaned up and push updated counts once per step
        for p in dirty_pairs:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, -p[0], -p[1]))
            else:
                pair_counts.pop(p, None)
                pair_to_words.pop(p, None)

        # Explicitly drop best_pair if any zero residue remained
        if pair_counts.get(best_pair, 0) <= 0:
            pair_counts.pop(best_pair, None)

    return BPEModel(merges=merges, pattern=pattern)


def train_bpe_fast(
    text: str,
    vocab_size: int,
    *,
    pattern: str = _PATTERN,
) -> BPEModel:
    """Fast exact drop-in replacement for ``gbtrain.tokenizer.train_bpe``."""
    counts = count_pretokens([text], pattern=pattern)
    return train_bpe_from_counts(counts, vocab_size, pattern=pattern)


def train_bpe_from_texts(
    texts: Iterable[str],
    vocab_size: int,
    *,
    pattern: str = _PATTERN,
    doc_separator: str | None = "\n\n",
) -> BPEModel:
    """Train byte-level BPE directly from a stream of documents."""
    counts = count_pretokens(texts, pattern=pattern, doc_separator=doc_separator)
    return train_bpe_from_counts(counts, vocab_size, pattern=pattern)


def train_bpe_from_file(
    path: str | Path,
    vocab_size: int,
    *,
    byte_cap: int | None = None,
    pattern: str = _PATTERN,
) -> BPEModel:
    """Stream-read ``path`` up to ``byte_cap`` bytes and train byte-level BPE."""
    counts, _ = count_pretokens_from_file(path, byte_cap=byte_cap, pattern=pattern)
    return train_bpe_from_counts(counts, vocab_size, pattern=pattern)


class FastBPEEncoder:
    """Chunk-cached wrapper around ``BPEModel`` for fast, bit-exact encoding.

    Because canonical BPE encodes each pre-token chunk independently, caching
    ``chunk -> tuple[int, ...]`` produces token IDs identical to
    ``BPEModel.encode`` and Rust ``gbf-data::bpe::BpeModel::encode`` at ~20-50x
    higher throughput on prose corpora.
    """

    def __init__(self, model: BPEModel, max_cache_size: int = 262_144) -> None:
        self.model = model
        self._re = model._re
        self._max_cache_size = max_cache_size
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._cache
        merge_chunk = self.model._merge_chunk
        max_cache = self._max_cache_size
        for chunk in self._re.findall(text):
            cached = cache.get(chunk)
            if cached is None:
                cached = tuple(merge_chunk(list(chunk.encode("utf-8"))))
                if len(cache) < max_cache:
                    cache[chunk] = cached
            out.extend(cached)
        return out

    def encode_uint16(self, text: str) -> np.ndarray:
        if self.model.vocab_size > 65536:
            raise ValueError(f"vocab_size {self.model.vocab_size} exceeds uint16")
        return np.asarray(self.encode(text), dtype=np.uint16)

    def decode(self, ids: list[int]) -> str:
        return self.model.decode(ids)


def validate_bpe_v2_json(text: str) -> BPEModel:
    """Validate ``gbllm_bpe.v2`` JSON against BOTH Python and Rust ``gbf-data`` rules."""
    obj = json.loads(text)
    if obj.get("format") != "gbllm_bpe.v2":
        raise ValueError(f"unexpected format: {obj.get('format')!r} != 'gbllm_bpe.v2'")
    if obj.get("base_vocab") != BASE_VOCAB:
        raise ValueError(f"base_vocab mismatch: {obj.get('base_vocab')} != {BASE_VOCAB}")
    vocab_size = obj.get("vocab_size")
    if not isinstance(vocab_size, int) or vocab_size < BASE_VOCAB or vocab_size > 65536:
        raise ValueError(f"vocab_size out of u16 range: {vocab_size!r}")
    merges = obj.get("merges")
    if not isinstance(merges, list) or BASE_VOCAB + len(merges) != vocab_size:
        raise ValueError("merges length disagrees with vocab_size")
    for step, pair in enumerate(merges):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"malformed merge at step {step}: {pair!r}")
        a, b = pair
        defined = BASE_VOCAB + step
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < defined and 0 <= b < defined):
            raise ValueError(f"merge {step} references undefined or negative id: ({a}, {b})")

    model = BPEModel.from_json(text)
    if obj.get("max_token_len") != model.max_token_len:
        raise ValueError(
            f"max_token_len mismatch: {obj.get('max_token_len')} != {model.max_token_len}"
        )
    return model


def save_bpe_artifact(
    model: BPEModel,
    out_path: str | Path,
    *,
    conformance_path: str | Path | None = None,
) -> Path:
    """Save ``model`` in validated ``gbllm_bpe.v2`` JSON (plus optional conformance vectors)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = model.to_json()
    validate_bpe_v2_json(payload)
    out.write_text(payload)
    if conformance_path is not None:
        cpath = Path(conformance_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        save_vectors(model, cpath)
        verify_vectors(model, cpath)
    return out


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Fast exact byte-BPE trainer emitting gbllm_bpe.v2 JSON"
    )
    ap.add_argument("--input", required=True, help="Input UTF-8/ASCII corpus text file")
    ap.add_argument("--vocab-size", type=int, default=1024, help="Target vocabulary size (>=256)")
    ap.add_argument(
        "--sample-mb",
        type=float,
        default=50.0,
        help="Max MB to read from input (0 = entire file)",
    )
    ap.add_argument("--out", required=True, help="Output gbllm_bpe.v2 JSON path")
    ap.add_argument(
        "--conformance-out",
        default=None,
        help="Optional path to write frozen conformance vectors JSON",
    )
    args = ap.parse_args()

    byte_cap = None if args.sample_mb <= 0 else int(args.sample_mb * 1024 * 1024)
    t0 = time.perf_counter()
    counts, bytes_read = count_pretokens_from_file(args.input, byte_cap=byte_cap)
    t_count = time.perf_counter() - t0

    t1 = time.perf_counter()
    model = train_bpe_from_counts(counts, args.vocab_size)
    t_train = time.perf_counter() - t1

    save_bpe_artifact(model, args.out, conformance_path=args.conformance_out)
    print(
        f"trained vocab_size={model.vocab_size} merges={len(model.merges)} "
        f"max_token_len={model.max_token_len} on {bytes_read / (1024 * 1024):.2f} MB "
        f"({len(counts):,} unique pre-tokens) in {t_count:.2f}s count + {t_train:.2f}s merge "
        f"-> {args.out}"
    )


if __name__ == "__main__":
    _main()
