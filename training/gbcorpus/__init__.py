"""Curated general-knowledge ASCII corpus mixer and fast byte-BPE tokenizer pipeline.

Uses PEP 562 lazy attribute resolution so invoking CLI submodules via
``python -m gbcorpus.benchmark_vocab`` / ``python -m gbcorpus.build_corpus`` /
``python -m gbcorpus.train_bpe`` never triggers ``RuntimeWarning`` from eager
submodule pre-loading.
"""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, tuple[str, str]] = {
    # benchmark_vocab
    "DmgThroughputModel": (".benchmark_vocab", "DmgThroughputModel"),
    "VocabBenchRow": (".benchmark_vocab", "VocabBenchRow"),
    "benchmark_vocab_sizes": (".benchmark_vocab", "benchmark_vocab_sizes"),
    "format_benchmark_table": (".benchmark_vocab", "format_benchmark_table"),
    # build_corpus
    "COSMOPEDIA_VALID_SUBSETS": (".build_corpus", "COSMOPEDIA_VALID_SUBSETS"),
    "DEFAULT_COSMOPEDIA_SUBSETS": (".build_corpus", "DEFAULT_COSMOPEDIA_SUBSETS"),
    "DEFAULT_MIX_WEIGHTS": (".build_corpus", "DEFAULT_MIX_WEIGHTS"),
    "HFSourceSpec": (".build_corpus", "HFSourceSpec"),
    "MixReport": (".build_corpus", "MixReport"),
    "StreamingUint16NpyWriter": (".build_corpus", "StreamingUint16NpyWriter"),
    "assign_split": (".build_corpus", "assign_split"),
    "build_hf_corpus": (".build_corpus", "build_hf_corpus"),
    "canonical_doc_hash": (".build_corpus", "canonical_doc_hash"),
    "default_hf_sources": (".build_corpus", "default_hf_sources"),
    "extract_row_text": (".build_corpus", "extract_row_text"),
    "iter_hf_source": (".build_corpus", "iter_hf_source"),
    "mix_corpus": (".build_corpus", "mix_corpus"),
    "tokenize_text_file_to_npy": (".build_corpus", "tokenize_text_file_to_npy"),
    "tokenize_text_split_dir": (".build_corpus", "tokenize_text_split_dir"),
    # normalize
    "DEFAULT_DOC_SEPARATOR": (".normalize", "DEFAULT_DOC_SEPARATOR"),
    "CleanResult": (".normalize", "CleanResult"),
    "DropReason": (".normalize", "DropReason"),
    "FilterConfig": (".normalize", "FilterConfig"),
    "FilterStats": (".normalize", "FilterStats"),
    "NormalizationResult": (".normalize", "NormalizationResult"),
    "clean_document": (".normalize", "clean_document"),
    "format_wikipedia_article": (".normalize", "format_wikipedia_article"),
    "is_printable_ascii_text": (".normalize", "is_printable_ascii_text"),
    "normalize_ascii": (".normalize", "normalize_ascii"),
    "strip_wiki_trailing_sections": (".normalize", "strip_wiki_trailing_sections"),
    # train_bpe
    "FastBPEEncoder": (".train_bpe", "FastBPEEncoder"),
    "count_pretokens": (".train_bpe", "count_pretokens"),
    "count_pretokens_from_file": (".train_bpe", "count_pretokens_from_file"),
    "find_safe_chunk_split": (".train_bpe", "find_safe_chunk_split"),
    "save_bpe_artifact": (".train_bpe", "save_bpe_artifact"),
    "train_bpe_fast": (".train_bpe", "train_bpe_fast"),
    "train_bpe_from_counts": (".train_bpe", "train_bpe_from_counts"),
    "train_bpe_from_file": (".train_bpe", "train_bpe_from_file"),
    "train_bpe_from_texts": (".train_bpe", "train_bpe_from_texts"),
    "validate_bpe_v2_json": (".train_bpe", "validate_bpe_v2_json"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
