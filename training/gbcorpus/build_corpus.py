"""Streaming HuggingFace general-knowledge corpus mixer & uint16 dataset builder.

Streams directly from HuggingFace Hub (``streaming=True`` — no giant local raw
downloads) across three curated general-knowledge sources:

  1. ``HuggingFaceFW/fineweb-edu`` (``sample-10BT``, filtered by ``int_score``)
  2. ``wikimedia/wikipedia`` (``20231101.simple`` — Simple English Wikipedia)
  3. ``HuggingFaceTB/cosmopedia`` (clean explanatory subsets: ``wikihow``,
     ``web_samples_v2``, optionally ``openstax``, ``stanford``, ``khanacademy``)

Key properties:
  * **100% printable ASCII** output via :mod:`gbcorpus.normalize`.
  * **Deterministic hash-based train/val split** + exact canonical deduplication
    so train and val have provably zero document overlap.
  * **Deficit round-robin mixing** with graceful budget redistribution if a
    smaller source (e.g. Simple Wikipedia on multi-GB runs) exhausts early.
  * **O(1)-RAM streaming ``uint16`` ``.npy`` output** compatible with
    ``training/gbtrain/data.py::Dataset.load`` and ``iter_bptt_batches``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import struct
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib import format as np_format

from gbtrain.tokenizer import BPEModel

from .normalize import (
    DEFAULT_DOC_SEPARATOR,
    FilterConfig,
    FilterStats,
    clean_document,
    format_wikipedia_article,
)
from .train_bpe import FastBPEEncoder, find_safe_chunk_split

DEFAULT_MIX_WEIGHTS: dict[str, float] = {
    "fineweb_edu": 0.45,
    "simple_wiki": 0.25,
    "cosmopedia": 0.30,
}

COSMOPEDIA_VALID_SUBSETS: tuple[str, ...] = (
    "wikihow",
    "web_samples_v2",
    "web_samples_v1",
    "openstax",
    "stanford",
    "khanacademy",
    "stories",
    "auto_math_text",
)

DEFAULT_COSMOPEDIA_SUBSETS: tuple[str, ...] = ("wikihow", "web_samples_v2")

# Curated Sci-Fi, Fantasy, Mystery & Adventure topics from SimpleStories/SimpleStories
# (drops mundane everyday topics like school life, sports, holidays, sibling rivalry).
SCIFI_FANTASY_TOPICS: frozenset[str] = frozenset(
    {
        # Sci-Fi
        "alien encounters",
        "outer space",
        "space exploration",
        "robots and technology",
        "time travel",
        "virtual worlds",
        "invisibility",
        "superheroes",
        "unusual vehicles",
        # Fantasy & Myth
        "enchanted forests",
        "fairy tales",
        "fantasy worlds",
        "giant creatures",
        "haunted places",
        "magical lands",
        "magical objects",
        "miniature worlds",
        "mystical creatures",
        "royal kingdoms",
        "shape-shifting",
        "dream worlds",
        "dinosaurs",
        # Adventure & Mystery
        "hidden treasures",
        "island adventures",
        "lost cities",
        "lost civilizations",
        "mysterious maps",
        "pirates",
        "riddles",
        "secret societies",
        "subterranean worlds",
        "treasure hunts",
        "undercover missions",
        "underwater adventures",
    }
)


@dataclass(frozen=True)
class HFSourceSpec:
    """Declarative HuggingFace streaming source specification."""

    name: str
    repo_id: str
    config_names: tuple[str | None, ...]
    split: str = "train"
    min_int_score: int | None = None
    is_wikipedia: bool = False
    text_field: str = "text"
    topic_field: str | None = None
    allowed_topics: frozenset[str] | None = None


def scifi_fantasy_hf_sources(
    *,
    allowed_topics: Iterable[str] = SCIFI_FANTASY_TOPICS,
) -> dict[str, HFSourceSpec]:
    """Return HuggingFace streaming spec for curated Sci-Fi & Fantasy stories."""
    topics = frozenset(t.strip().lower() for t in allowed_topics if t.strip())
    return {
        "simple_stories_scifi_fantasy": HFSourceSpec(
            name="simple_stories_scifi_fantasy",
            repo_id="SimpleStories/SimpleStories",
            config_names=(None,),
            split="train",
            text_field="story",
            topic_field="topic",
            allowed_topics=topics if topics else None,
        ),
    }


def default_hf_sources(
    *,
    fineweb_min_score: int = 3,
    fineweb_config: str = "sample-10BT",
    wiki_config: str = "20231101.simple",
    cosmopedia_subsets: Iterable[str] = DEFAULT_COSMOPEDIA_SUBSETS,
) -> dict[str, HFSourceSpec]:
    """Return the default 3-source HuggingFace streaming specs."""
    subsets = tuple(s.strip() for s in cosmopedia_subsets if s.strip())
    if not subsets:
        raise ValueError("cosmopedia_subsets must contain at least one subset name")
    for sub in subsets:
        if sub not in COSMOPEDIA_VALID_SUBSETS:
            raise ValueError(
                f"unknown Cosmopedia subset {sub!r}; valid: {COSMOPEDIA_VALID_SUBSETS}"
            )
    return {
        "fineweb_edu": HFSourceSpec(
            name="fineweb_edu",
            repo_id="HuggingFaceFW/fineweb-edu",
            config_names=(fineweb_config,),
            split="train",
            min_int_score=fineweb_min_score,
        ),
        "simple_wiki": HFSourceSpec(
            name="simple_wiki",
            repo_id="wikimedia/wikipedia",
            config_names=(wiki_config,),
            split="train",
            is_wikipedia=True,
        ),
        "cosmopedia": HFSourceSpec(
            name="cosmopedia",
            repo_id="HuggingFaceTB/cosmopedia",
            config_names=subsets,
            split="train",
        ),
    }


def extract_row_text(row: dict, spec: HFSourceSpec) -> str | None:
    """Extract candidate raw text from one HF dataset row, or ``None`` to skip."""
    if spec.min_int_score is not None:
        raw_score = row.get("int_score")
        if raw_score is None:
            raw_score = row.get("score")
        if raw_score is None or float(raw_score) < spec.min_int_score:
            return None

    if spec.topic_field is not None and spec.allowed_topics is not None:
        raw_topic = row.get(spec.topic_field)
        if not isinstance(raw_topic, str) or raw_topic.strip().lower() not in spec.allowed_topics:
            return None

    text = row.get(spec.text_field)
    if not isinstance(text, str) or not text:
        return None

    if spec.is_wikipedia:
        title = row.get("title")
        return format_wikipedia_article(title if isinstance(title, str) else None, text)

    return text


def _close_iterator(it: object) -> None:
    """Best-effort close of a generator/streaming iterator before interpreter exit."""
    close = getattr(it, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def iter_hf_source(
    spec: HFSourceSpec,
    *,
    shuffle_buffer: int = 0,
    seed: int = 0,
) -> Iterator[str]:
    """Stream raw text documents from one ``HFSourceSpec`` via ``datasets``."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Streaming HuggingFace corpora requires the `datasets` package "
            "(install with `pip install datasets`)."
        ) from exc

    sub_iters: list[Iterator[dict]] = []
    try:
        for idx, cfg_name in enumerate(spec.config_names):
            ds = load_dataset(spec.repo_id, name=cfg_name, split=spec.split, streaming=True)
            if shuffle_buffer > 0:
                ds = ds.shuffle(seed=seed + idx, buffer_size=shuffle_buffer)
            sub_iters.append(iter(ds))

        # Round-robin across configured sub-streams (e.g. Cosmopedia subsets)
        active = list(range(len(sub_iters)))
        cursor = 0
        while active:
            slot = active[cursor % len(active)]
            try:
                row = next(sub_iters[slot])
            except StopIteration:
                _close_iterator(sub_iters[slot])
                active.pop(cursor % len(active))
                continue
            cursor += 1
            extracted = extract_row_text(row, spec)
            if extracted is not None:
                yield extracted
    finally:
        for sub_it in sub_iters:
            _close_iterator(sub_it)
        sub_iters.clear()


# ---------------------------------------------------------------------------
# Deterministic hash split & canonical deduplication
# ---------------------------------------------------------------------------


def canonical_doc_hash(text: str) -> bytes:
    """16-byte canonical content digest (case & whitespace normalized)."""
    canonical = " ".join(text.lower().split()).encode("utf-8")
    return hashlib.blake2b(canonical, digest_size=16).digest()


def assign_split(
    doc_hash: bytes,
    *,
    val_fraction: float = 0.02,
    seed: int = 0,
) -> str:
    """Deterministically map a document digest to ``'train'`` or ``'val'``."""
    if not (0.0 <= val_fraction <= 0.5):
        raise ValueError(f"val_fraction must be in [0.0, 0.5], got {val_fraction}")
    if val_fraction == 0.0:
        return "train"
    h = hashlib.sha256(struct.pack("<Q", seed & 0xFFFFFFFFFFFFFFFF) + doc_hash).digest()
    bucket = int.from_bytes(h[:8], "little") % 100_000
    threshold = int(round(val_fraction * 100_000))
    return "val" if bucket < threshold else "train"


# ---------------------------------------------------------------------------
# O(1)-RAM streaming uint16 .npy writer
# ---------------------------------------------------------------------------


class StreamingUint16NpyWriter:
    """Stream arbitrary numbers of ``uint16`` token IDs into a standard ``.npy`` file.

    Writes buffered little-endian ``<u2`` chunks to a temporary raw file, then
    prepends a standard NumPy ``.npy`` v1.0 header on ``close()``. Peak RAM is
    bounded by ``buffer_tokens * 2`` bytes regardless of dataset size.
    """

    def __init__(self, final_path: str | Path, *, buffer_tokens: int = 65_536) -> None:
        self.final_path = Path(final_path)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.final_path.with_suffix(self.final_path.suffix + ".tmp.u16")
        self._buffer_tokens = max(1024, buffer_tokens)
        self._buf: list[int] = []
        self._fp = self._tmp_path.open("wb")
        self.count: int = 0
        self._closed = False

    def write_ids(self, ids: Iterable[int]) -> int:
        if self._closed:
            raise ValueError("cannot write to closed StreamingUint16NpyWriter")
        added = 0
        buf = self._buf
        limit = self._buffer_tokens
        for tid in ids:
            if tid < 0 or tid > 65535:
                raise ValueError(f"token id {tid} out of uint16 range")
            buf.append(tid)
            added += 1
            if len(buf) >= limit:
                self._flush_buf()
        self.count += added
        return added

    def _flush_buf(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype="<u2")
        self._fp.write(arr.tobytes())
        self._buf.clear()

    def close(self) -> Path:
        if self._closed:
            return self.final_path
        self._closed = True
        try:
            self._flush_buf()
            self._fp.close()
            with self.final_path.open("wb") as out_f:
                np_format.write_array_header_1_0(
                    out_f,
                    {
                        "descr": "<u2",
                        "fortran_order": False,
                        "shape": (self.count,),
                    },
                )
                with self._tmp_path.open("rb") as tmp_f:
                    shutil.copyfileobj(tmp_f, out_f, length=4 * 1024 * 1024)
        finally:
            if not self._fp.closed:
                self._fp.close()
            if self._tmp_path.exists():
                self._tmp_path.unlink()
        return self.final_path

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._fp.closed:
            self._fp.close()
        if self._tmp_path.exists():
            self._tmp_path.unlink()

    def __enter__(self) -> "StreamingUint16NpyWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


# ---------------------------------------------------------------------------
# Corpus mixer
# ---------------------------------------------------------------------------


@dataclass
class MixReport:
    """Summary of a completed corpus build."""

    out_dir: str
    target_bytes: int
    total_bytes: int
    train_bytes: int
    val_bytes: int
    train_docs: int
    val_docs: int
    train_tokens: int | None = None
    val_tokens: int | None = None
    vocab_size: int | None = None
    doc_separator: str = DEFAULT_DOC_SEPARATOR
    val_fraction: float = 0.02
    seed: int = 0
    elapsed_sec: float = 0.0
    source_bytes: dict[str, int] = field(default_factory=dict)
    source_docs: dict[str, int] = field(default_factory=dict)
    source_exhausted: list[str] = field(default_factory=list)
    filter_stats: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "out_dir": self.out_dir,
            "target_bytes": self.target_bytes,
            "total_bytes": self.total_bytes,
            "train_bytes": self.train_bytes,
            "val_bytes": self.val_bytes,
            "train_docs": self.train_docs,
            "val_docs": self.val_docs,
            "train_tokens": self.train_tokens,
            "val_tokens": self.val_tokens,
            "vocab_size": self.vocab_size,
            "doc_separator": self.doc_separator,
            "val_fraction": self.val_fraction,
            "seed": self.seed,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "source_bytes": dict(self.source_bytes),
            "source_docs": dict(self.source_docs),
            "source_exhausted": list(self.source_exhausted),
            "filter_stats": dict(self.filter_stats),
        }


def _normalize_weights(
    sources: dict[str, Iterable[str]],
    weights: dict[str, float],
) -> dict[str, float]:
    active: dict[str, float] = {}
    for name in sources:
        w = float(weights.get(name, 0.0))
        if w < 0.0:
            raise ValueError(f"negative mix weight for source {name!r}: {w}")
        if w > 0.0:
            active[name] = w
    total = sum(active.values())
    if total <= 0.0:
        raise ValueError("at least one source must have a positive mix weight")
    return {k: v / total for k, v in active.items()}


def mix_corpus(
    sources: dict[str, Iterable[str]],
    weights: dict[str, float],
    out_dir: str | Path,
    *,
    target_bytes: int,
    val_fraction: float = 0.02,
    seed: int = 0,
    filter_cfg: FilterConfig | None = None,
    doc_separator: str = DEFAULT_DOC_SEPARATOR,
    tokenizer: BPEModel | None = None,
    write_text: bool | None = None,
    log_every_docs: int = 0,
) -> MixReport:
    """Mix streaming sources into ASCII-clean ``train``/``val`` text and/or ``uint16`` ``.npy``.

    If ``tokenizer`` is provided, streams directly into ``train.npy``,
    ``val.npy``, and ``meta.json`` matching ``gbtrain.data.Dataset.load()``.
    """
    if target_bytes <= 0:
        raise ValueError(f"target_bytes must be > 0, got {target_bytes}")

    if write_text is None:
        write_text = tokenizer is None

    if not write_text and tokenizer is None:
        raise ValueError("either write_text=True or a tokenizer must be provided")

    norm_weights = _normalize_weights(sources, weights)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = filter_cfg if filter_cfg is not None else FilterConfig()

    iters: dict[str, Iterator[str]] = {name: iter(sources[name]) for name in norm_weights}
    active_sources: list[str] = list(norm_weights.keys())
    exhausted: list[str] = []

    source_bytes: dict[str, int] = {name: 0 for name in norm_weights}
    source_docs: dict[str, int] = {name: 0 for name in norm_weights}
    source_stats: dict[str, FilterStats] = {name: FilterStats() for name in norm_weights}

    seen_hashes: set[bytes] = set()
    split_bytes = {"train": 0, "val": 0}
    split_docs = {"train": 0, "val": 0}

    encoder = FastBPEEncoder(tokenizer) if tokenizer is not None else None
    sep_bytes = doc_separator.encode("utf-8")
    sep_ids = encoder.encode(doc_separator) if encoder is not None and doc_separator else []

    train_txt_fp = (out / "train.txt").open("wb") if write_text else None
    val_txt_fp = (out / "val.txt").open("wb") if write_text else None
    train_npy = StreamingUint16NpyWriter(out / "train.npy") if encoder is not None else None
    val_npy = StreamingUint16NpyWriter(out / "val.npy") if encoder is not None else None

    t0 = time.perf_counter()
    try:
        while (split_bytes["train"] + split_bytes["val"]) < target_bytes and active_sources:
            # Deficit round-robin: select source furthest behind its target share
            chosen = min(
                active_sources,
                key=lambda s: (source_bytes[s] / norm_weights[s], s),
            )
            src_iter = iters[chosen]
            st = source_stats[chosen]

            accepted_one = False
            while not accepted_one:
                try:
                    raw_doc = next(src_iter)
                except StopIteration:
                    active_sources.remove(chosen)
                    exhausted.append(chosen)
                    break

                st.seen += 1
                res = clean_document(raw_doc, cfg)
                if not res.accepted or res.text is None:
                    assert res.drop_reason is not None
                    st.record_drop(res.drop_reason)
                    continue

                doc_hash = canonical_doc_hash(res.text)
                if doc_hash in seen_hashes:
                    st.duplicate += 1
                    continue
                seen_hashes.add(doc_hash)

                split = assign_split(doc_hash, val_fraction=val_fraction, seed=seed)
                is_first_in_split = split_docs[split] == 0
                encoded_text = res.text.encode("utf-8")
                added_bytes = len(encoded_text) + (0 if is_first_in_split else len(sep_bytes))

                if write_text:
                    fp = train_txt_fp if split == "train" else val_txt_fp
                    assert fp is not None
                    if not is_first_in_split and sep_bytes:
                        fp.write(sep_bytes)
                    fp.write(encoded_text)

                if encoder is not None:
                    writer = train_npy if split == "train" else val_npy
                    assert writer is not None
                    if not is_first_in_split and sep_ids:
                        writer.write_ids(sep_ids)
                    writer.write_ids(encoder.encode(res.text))

                split_docs[split] += 1
                split_bytes[split] += added_bytes
                source_docs[chosen] += 1
                source_bytes[chosen] += added_bytes
                st.accepted += 1
                accepted_one = True

                total_docs = split_docs["train"] + split_docs["val"]
                if log_every_docs > 0 and total_docs % log_every_docs == 0:
                    tot_mb = (split_bytes["train"] + split_bytes["val"]) / (1024 * 1024)
                    tgt_mb = target_bytes / (1024 * 1024)
                    print(
                        f"[gbcorpus] docs={total_docs:,} ({split_docs['train']:,} train / "
                        f"{split_docs['val']:,} val) {tot_mb:.2f}/{tgt_mb:.2f} MB "
                        f"in {time.perf_counter() - t0:.1f}s"
                    )
    except BaseException:
        if train_npy is not None:
            train_npy.abort()
        if val_npy is not None:
            val_npy.abort()
        raise
    finally:
        for src_it in iters.values():
            _close_iterator(src_it)
        iters.clear()
        active_sources.clear()
        if train_txt_fp is not None:
            train_txt_fp.close()
        if val_txt_fp is not None:
            val_txt_fp.close()
        gc.collect()

    train_tokens: int | None = None
    val_tokens: int | None = None
    vocab_size: int | None = None
    if train_npy is not None and val_npy is not None and tokenizer is not None:
        train_npy.close()
        val_npy.close()
        train_tokens = train_npy.count
        val_tokens = val_npy.count
        vocab_size = tokenizer.vocab_size

    elapsed = time.perf_counter() - t0
    report = MixReport(
        out_dir=str(out),
        target_bytes=target_bytes,
        total_bytes=split_bytes["train"] + split_bytes["val"],
        train_bytes=split_bytes["train"],
        val_bytes=split_bytes["val"],
        train_docs=split_docs["train"],
        val_docs=split_docs["val"],
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        vocab_size=vocab_size,
        doc_separator=doc_separator,
        val_fraction=val_fraction,
        seed=seed,
        elapsed_sec=elapsed,
        source_bytes=source_bytes,
        source_docs=source_docs,
        source_exhausted=exhausted,
        filter_stats={name: st.to_dict() for name, st in source_stats.items()},
    )

    (out / "corpus_meta.json").write_text(json.dumps(report.to_dict(), indent=2))

    # Write gbtrain.data.Dataset-compatible meta.json when tokenizing to .npy
    if tokenizer is not None and train_tokens is not None and val_tokens is not None:
        dataset_meta = {
            "vocab_size": tokenizer.vocab_size,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "dtype": "uint16",
            "corpus": report.to_dict(),
        }
        (out / "meta.json").write_text(json.dumps(dataset_meta, indent=2))

    return report


def tokenize_text_file_to_npy(
    model: BPEModel,
    src_txt: str | Path,
    dst_npy: str | Path,
    *,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> int:
    """Stream-tokenize a UTF-8/ASCII text file directly into a ``uint16`` ``.npy`` file.

    Splits reads on newline boundaries so pre-token chunks are preserved
    identically to whole-file encoding. Returns total tokens written.
    """
    encoder = FastBPEEncoder(model)
    src = Path(src_txt)
    with StreamingUint16NpyWriter(dst_npy) as writer, src.open("rb") as f:
        buf = b""
        while True:
            data = f.read(chunk_bytes)
            if not data:
                break
            buf += data
            cut = find_safe_chunk_split(buf)
            if cut > 0:
                piece = buf[:cut]
                buf = buf[cut:]
                writer.write_ids(encoder.encode(piece.decode("utf-8", errors="replace")))
        if buf:
            writer.write_ids(encoder.encode(buf.decode("utf-8", errors="replace")))
        return writer.count


def tokenize_text_split_dir(
    model: BPEModel,
    text_dir: str | Path,
    out_dir: str | Path,
) -> dict:
    """Convert ``train.txt`` + ``val.txt`` in ``text_dir`` to a ``gbtrain.data.Dataset`` dir."""
    src = Path(text_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    train_tokens = tokenize_text_file_to_npy(model, src / "train.txt", dst / "train.npy")
    val_tokens = tokenize_text_file_to_npy(model, src / "val.txt", dst / "val.npy")
    meta = {
        "vocab_size": model.vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "dtype": "uint16",
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_hf_corpus(
    out_dir: str | Path,
    *,
    preset: str = "general-knowledge",
    target_mb: float = 50.0,
    weights: dict[str, float] | None = None,
    val_fraction: float = 0.02,
    seed: int = 0,
    fineweb_min_score: int = 3,
    fineweb_config: str = "sample-10BT",
    wiki_config: str = "20231101.simple",
    cosmopedia_subsets: Iterable[str] = DEFAULT_COSMOPEDIA_SUBSETS,
    shuffle_buffer: int = 0,
    filter_cfg: FilterConfig | None = None,
    tokenizer: BPEModel | None = None,
    write_text: bool | None = None,
    log_every_docs: int = 1000,
) -> MixReport:
    """High-level entry point: stream from HuggingFace and build mixed corpus/dataset."""
    if preset == "scifi-fantasy":
        specs = scifi_fantasy_hf_sources()
        mix_weights = (
            {name: 1.0 for name in specs} if weights is None else dict(weights)
        )
    elif preset == "general-knowledge":
        mix_weights = dict(DEFAULT_MIX_WEIGHTS if weights is None else weights)
        specs = default_hf_sources(
            fineweb_min_score=fineweb_min_score,
            fineweb_config=fineweb_config,
            wiki_config=wiki_config,
            cosmopedia_subsets=cosmopedia_subsets,
        )
    else:
        raise ValueError(
            f"unknown corpus preset {preset!r}; expected 'general-knowledge' or 'scifi-fantasy'"
        )
    active_streams = {
        name: iter_hf_source(spec, shuffle_buffer=shuffle_buffer, seed=seed)
        for name, spec in specs.items()
        if mix_weights.get(name, 0.0) > 0.0
    }
    target_bytes = int(round(target_mb * 1024 * 1024))
    try:
        return mix_corpus(
            active_streams,
            mix_weights,
            out_dir,
            target_bytes=target_bytes,
            val_fraction=val_fraction,
            seed=seed,
            filter_cfg=filter_cfg,
            tokenizer=tokenizer,
            write_text=write_text,
            log_every_docs=log_every_docs,
        )
    finally:
        for stream in active_streams.values():
            _close_iterator(stream)
        active_streams.clear()
        gc.collect()


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Stream & mix curated HuggingFace corpora into ASCII corpus or uint16 .npy"
    )
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument(
        "--preset",
        choices=("general-knowledge", "scifi-fantasy"),
        default="general-knowledge",
        help="Corpus source preset",
    )
    ap.add_argument("--target-mb", type=float, default=50.0, help="Target total corpus size in MB")
    ap.add_argument("--fineweb-weight", type=float, default=0.45)
    ap.add_argument("--wiki-weight", type=float, default=0.25)
    ap.add_argument("--cosmopedia-weight", type=float, default=0.30)
    ap.add_argument("--fineweb-min-score", type=int, default=3)
    ap.add_argument("--fineweb-config", default="sample-10BT")
    ap.add_argument("--wiki-config", default="20231101.simple")
    ap.add_argument(
        "--cosmopedia-subsets",
        default=",".join(DEFAULT_COSMOPEDIA_SUBSETS),
        help="Comma-separated Cosmopedia subset names",
    )
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument(
        "--tokenizer",
        default=None,
        help="Optional gbllm_bpe.v2 JSON path to stream directly into train.npy / val.npy / meta.json",
    )
    ap.add_argument(
        "--keep-text",
        action="store_true",
        help="Also write train.txt / val.txt when --tokenizer is provided",
    )
    ap.add_argument(
        "--prose-only",
        action="store_true",
        help="Apply stricter prose filtering (reject list pages, geo stubs, bullet dumps)",
    )
    ap.add_argument("--log-every-docs", type=int, default=1000)
    args = ap.parse_args()

    model = BPEModel.load(args.tokenizer) if args.tokenizer else None
    write_text = True if (model is None or args.keep_text) else False
    subsets = [s.strip() for s in args.cosmopedia_subsets.split(",") if s.strip()]
    weights = (
        None
        if args.preset == "scifi-fantasy"
        else {
            "fineweb_edu": args.fineweb_weight,
            "simple_wiki": args.wiki_weight,
            "cosmopedia": args.cosmopedia_weight,
        }
    )
    filter_cfg = (
        FilterConfig(
            min_chars=350 if args.preset == "general-knowledge" else 250,
            min_words=60 if args.preset == "general-knowledge" else 45,
            min_alpha_ratio=0.72,
            max_digit_ratio=0.10,
            max_symbol_ratio=0.08,
            prose_only=True,
        )
        if args.prose_only
        else None
    )

    report = build_hf_corpus(
        args.out,
        preset=args.preset,
        target_mb=args.target_mb,
        weights=weights,
        val_fraction=args.val_fraction,
        seed=args.seed,
        fineweb_min_score=args.fineweb_min_score,
        fineweb_config=args.fineweb_config,
        wiki_config=args.wiki_config,
        cosmopedia_subsets=subsets,
        shuffle_buffer=args.shuffle_buffer,
        filter_cfg=filter_cfg,
        tokenizer=model,
        write_text=write_text,
        log_every_docs=args.log_every_docs,
    )
    print(json.dumps(report.to_dict(), indent=2), flush=True)
    sys.stderr.flush()


if __name__ == "__main__":
    import os

    _main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
