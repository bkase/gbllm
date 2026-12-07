"""Benchmark ``V=1024`` vs ``V=2048`` byte-BPE vocabularies for Game Boy throughput.

On stock DMG (with lossless PR A1 kernel speedups), the non-head body takes
~9.77 s/token and the full Int8 ``SramFull`` head scales linearly with ``V``
(~4.03 s at ``V=1024`` -> ~13.80 s/token; ~8.06 s at ``V=2048`` -> ~17.83 s/token).
Therefore ``V=2048`` only increases Game Boy ``chars/second`` if its
``chars/token`` on held-out text exceeds ``V=1024`` by more than
``17.83 / 13.80 = 1.292x``.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from gbtrain.tokenizer import BPEModel

from .build_corpus import (
    DEFAULT_COSMOPEDIA_SUBSETS,
    DEFAULT_MIX_WEIGHTS,
    build_hf_corpus,
)
from .train_bpe import (
    FastBPEEncoder,
    count_pretokens_from_file,
    save_bpe_artifact,
    train_bpe_from_counts,
)


@dataclass(frozen=True)
class DmgThroughputModel:
    """Linear DMG per-token latency model as a function of vocabulary size."""

    base_body_sec: float = 9.77
    head_sec_per_1024: float = 4.03

    def head_sec(self, vocab_size: int) -> float:
        return self.head_sec_per_1024 * (vocab_size / 1024.0)

    def sec_per_token(self, vocab_size: int) -> float:
        return self.base_body_sec + self.head_sec(vocab_size)


@dataclass(frozen=True)
class VocabBenchRow:
    """Measured compression & estimated Game Boy throughput for one vocab size."""

    vocab_size: int
    n_merges: int
    train_time_sec: float
    encode_time_sec: float
    max_token_bytes: int
    val_chars: int
    val_bytes: int
    val_tokens: int
    chars_per_token: float
    bytes_per_token: float
    est_head_sec: float
    est_sec_per_token: float
    est_chars_per_sec: float
    est_sec_per_char: float
    cpt_ratio_vs_baseline: float
    breakeven_ratio_vs_baseline: float
    longest_tokens: list[str]

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "n_merges": self.n_merges,
            "train_time_sec": round(self.train_time_sec, 3),
            "encode_time_sec": round(self.encode_time_sec, 3),
            "max_token_bytes": self.max_token_bytes,
            "val_chars": self.val_chars,
            "val_bytes": self.val_bytes,
            "val_tokens": self.val_tokens,
            "chars_per_token": round(self.chars_per_token, 4),
            "bytes_per_token": round(self.bytes_per_token, 4),
            "est_head_sec": round(self.est_head_sec, 3),
            "est_sec_per_token": round(self.est_sec_per_token, 3),
            "est_chars_per_sec": round(self.est_chars_per_sec, 5),
            "est_sec_per_char": round(self.est_sec_per_char, 4),
            "cpt_ratio_vs_baseline": round(self.cpt_ratio_vs_baseline, 4),
            "breakeven_ratio_vs_baseline": round(self.breakeven_ratio_vs_baseline, 4),
            "longest_tokens": list(self.longest_tokens),
        }


def _top_longest_tokens(model: BPEModel, k: int = 10) -> list[str]:
    ranked = sorted(
        ((len(b), tid, b) for tid, b in model.vocab.items()),
        key=lambda item: (-item[0], item[1]),
    )
    return [repr(b.decode("utf-8", errors="replace")) for _, _, b in ranked[:k]]


def benchmark_vocab_sizes(
    train_txt_path: str | Path,
    val_txt_path: str | Path,
    *,
    vocab_sizes: Sequence[int] = (1024, 2048),
    train_byte_cap: int | None = None,
    val_byte_cap: int | None = None,
    dmg_model: DmgThroughputModel | None = None,
    save_tokenizers_dir: str | Path | None = None,
) -> dict:
    """Train and evaluate BPE tokenizers across ``vocab_sizes`` on a corpus split.

    Pre-token counts are computed ONCE from ``train_txt_path`` and reused for
    each vocabulary size so comparison is fast and uses identical training input.
    """
    if not vocab_sizes:
        raise ValueError("vocab_sizes must be non-empty")

    throughput = dmg_model if dmg_model is not None else DmgThroughputModel()

    t0 = time.perf_counter()
    word_counts, train_bytes_read = count_pretokens_from_file(
        train_txt_path, byte_cap=train_byte_cap
    )
    count_sec = time.perf_counter() - t0

    val_raw = Path(val_txt_path).read_bytes()
    if val_byte_cap is not None and val_byte_cap > 0 and len(val_raw) > val_byte_cap:
        val_raw = val_raw[:val_byte_cap]
    val_text = val_raw.decode("utf-8", errors="replace")
    if not val_text:
        raise ValueError(f"validation file {val_txt_path} is empty")
    val_chars = len(val_text)
    val_bytes = len(val_text.encode("utf-8"))

    # Train and evaluate each vocab size
    raw_results: list[tuple[int, BPEModel, float, float, int]] = []
    for vs in vocab_sizes:
        t_train0 = time.perf_counter()
        model = train_bpe_from_counts(word_counts, vs)
        t_train = time.perf_counter() - t_train0

        if save_tokenizers_dir is not None:
            out_dir = Path(save_tokenizers_dir)
            save_bpe_artifact(
                model,
                out_dir / f"gk_bpe_{vs}.json",
                conformance_path=out_dir / f"gk_bpe_{vs}.conformance.json",
            )

        enc = FastBPEEncoder(model)
        t_enc0 = time.perf_counter()
        ids = enc.encode(val_text)
        t_enc = time.perf_counter() - t_enc0
        raw_results.append((vs, model, t_train, t_enc, len(ids)))

    # Baseline is V=1024 if present, else the first entry
    baseline_idx = 0
    for idx, (vs, *_rest) in enumerate(raw_results):
        if vs == 1024:
            baseline_idx = idx
            break
    base_vs, _bm, _bt, _be, base_tokens = raw_results[baseline_idx]
    base_cpt = val_chars / max(1, base_tokens)
    base_sec_tok = throughput.sec_per_token(base_vs)

    rows: list[VocabBenchRow] = []
    for vs, model, t_train, t_enc, n_tokens in raw_results:
        cpt = val_chars / max(1, n_tokens)
        bpt = val_bytes / max(1, n_tokens)
        head_s = throughput.head_sec(model.vocab_size)
        sec_tok = throughput.sec_per_token(model.vocab_size)
        cps = cpt / sec_tok
        spc = sec_tok / max(1e-9, cpt)
        rows.append(
            VocabBenchRow(
                vocab_size=model.vocab_size,
                n_merges=len(model.merges),
                train_time_sec=t_train,
                encode_time_sec=t_enc,
                max_token_bytes=model.max_token_len,
                val_chars=val_chars,
                val_bytes=val_bytes,
                val_tokens=n_tokens,
                chars_per_token=cpt,
                bytes_per_token=bpt,
                est_head_sec=head_s,
                est_sec_per_token=sec_tok,
                est_chars_per_sec=cps,
                est_sec_per_char=spc,
                cpt_ratio_vs_baseline=cpt / max(1e-9, base_cpt),
                breakeven_ratio_vs_baseline=sec_tok / max(1e-9, base_sec_tok),
                longest_tokens=_top_longest_tokens(model, k=10),
            )
        )

    winner = max(rows, key=lambda r: r.est_chars_per_sec)
    return {
        "train_txt": str(train_txt_path),
        "val_txt": str(val_txt_path),
        "train_bytes_read": train_bytes_read,
        "unique_pretokens": len(word_counts),
        "pretoken_count_sec": round(count_sec, 3),
        "val_chars": val_chars,
        "val_bytes": val_bytes,
        "baseline_vocab_size": base_vs,
        "dmg_model": {
            "base_body_sec": throughput.base_body_sec,
            "head_sec_per_1024": throughput.head_sec_per_1024,
        },
        "winner_vocab_size": winner.vocab_size,
        "rows": [r.to_dict() for r in rows],
    }


def format_benchmark_table(report: dict) -> str:
    """Format a human-readable Markdown summary table for stdout/board posts."""
    lines = [
        f"Train bytes: {report['train_bytes_read'] / (1024 * 1024):.2f} MB "
        f"({report['unique_pretokens']:,} unique pre-tokens, "
        f"counted in {report['pretoken_count_sec']:.2f}s)",
        f"Val size:    {report['val_bytes'] / 1024:.1f} KiB ({report['val_chars']:,} chars)",
        "",
        "| Vocab | Merges | MaxTokB | Chars/Tok | Bytes/Tok | Est s/tok | Est chars/s | CPT Ratio | Breakeven | Train s |",
        "|------:|-------:|--------:|----------:|----------:|----------:|------------:|----------:|----------:|--------:|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['vocab_size']:5d} | {r['n_merges']:6d} | {r['max_token_bytes']:7d} | "
            f"{r['chars_per_token']:9.3f} | {r['bytes_per_token']:9.3f} | "
            f"{r['est_sec_per_token']:9.2f} | {r['est_chars_per_sec']:11.4f} | "
            f"{r['cpt_ratio_vs_baseline']:8.3f}x | {r['breakeven_ratio_vs_baseline']:8.3f}x | "
            f"{r['train_time_sec']:7.2f} |"
        )
    lines.append("")
    lines.append(f"Winner on estimated DMG chars/sec: V={report['winner_vocab_size']}")
    return "\n".join(lines)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Benchmark V=1024 vs V=2048 byte-BPE compression and DMG chars/sec"
    )
    ap.add_argument(
        "--corpus-dir",
        default=None,
        help="Existing directory containing train.txt and val.txt",
    )
    ap.add_argument(
        "--live-mb",
        type=float,
        default=0.0,
        help="If > 0 and --corpus-dir has no train.txt, stream this many MB live from HF",
    )
    ap.add_argument(
        "--out-dir",
        default="artifacts/vocab_bench",
        help="Output dir for live corpus sample, saved tokenizers, and JSON report",
    )
    ap.add_argument(
        "--vocab-sizes",
        default="1024,2048",
        help="Comma-separated vocabulary sizes to benchmark",
    )
    ap.add_argument("--train-mb", type=float, default=0.0, help="Optional MB cap on train.txt")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--fineweb-min-score", type=int, default=3)
    ap.add_argument(
        "--cosmopedia-subsets",
        default=",".join(DEFAULT_COSMOPEDIA_SUBSETS),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-tokenizers", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else out_dir / "corpus"
    corpus_report = None
    if not (corpus_dir / "train.txt").exists() or not (corpus_dir / "val.txt").exists():
        if args.live_mb <= 0:
            raise SystemExit(
                f"No train.txt/val.txt in {corpus_dir}; pass --corpus-dir or --live-mb > 0"
            )
        subsets = [s.strip() for s in args.cosmopedia_subsets.split(",") if s.strip()]
        corpus_report = build_hf_corpus(
            corpus_dir,
            target_mb=args.live_mb,
            weights=DEFAULT_MIX_WEIGHTS,
            val_fraction=args.val_fraction,
            seed=args.seed,
            fineweb_min_score=args.fineweb_min_score,
            cosmopedia_subsets=subsets,
            write_text=True,
            log_every_docs=250,
        )

    vocab_sizes = [int(v.strip()) for v in args.vocab_sizes.split(",") if v.strip()]
    train_cap = None if args.train_mb <= 0 else int(args.train_mb * 1024 * 1024)
    tok_dir = (out_dir / "tokenizers") if args.save_tokenizers else None

    bench = benchmark_vocab_sizes(
        corpus_dir / "train.txt",
        corpus_dir / "val.txt",
        vocab_sizes=vocab_sizes,
        train_byte_cap=train_cap,
        save_tokenizers_dir=tok_dir,
    )
    if corpus_report is not None:
        bench["corpus_mix"] = corpus_report.to_dict()

    print(format_benchmark_table(bench), flush=True)

    json_path = Path(args.json_out) if args.json_out else out_dir / "benchmark_report.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(bench, indent=2))
    print(f"\nWrote JSON report -> {json_path}", flush=True)
    sys.stderr.flush()
    gc.collect()


if __name__ == "__main__":
    import os

    _main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
