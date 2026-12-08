"""Unit and integration tests for ``gbcorpus`` (PR B2: corpus & byte-BPE pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gbcorpus.benchmark_vocab import (
    DmgThroughputModel,
    benchmark_vocab_sizes,
    format_benchmark_table,
)
from gbcorpus.build_corpus import (
    DEFAULT_MIX_WEIGHTS,
    StreamingUint16NpyWriter,
    assign_split,
    canonical_doc_hash,
    default_hf_sources,
    extract_row_text,
    mix_corpus,
    tokenize_text_file_to_npy,
    tokenize_text_split_dir,
)
from gbcorpus.normalize import (
    DEFAULT_DOC_SEPARATOR,
    DropReason,
    FilterConfig,
    clean_document,
    format_wikipedia_article,
    is_printable_ascii_text,
    normalize_ascii,
    strip_wiki_trailing_sections,
)
from gbcorpus.train_bpe import (
    FastBPEEncoder,
    find_safe_chunk_split,
    save_bpe_artifact,
    train_bpe_fast,
    train_bpe_from_file,
    validate_bpe_v2_json,
)
from gbtrain.conformance import CONFORMANCE_TEXTS, verify_vectors
from gbtrain.data import Dataset, iter_bptt_batches, tokenize_text
from gbtrain.tokenizer import BASE_VOCAB, BPEModel, train_bpe


# ---------------------------------------------------------------------------
# Helpers for generating realistic, distinct, clean prose fixtures
# ---------------------------------------------------------------------------

_SUBJECTS = (
    "astronomy",
    "botany",
    "chemistry",
    "geology",
    "oceanography",
    "meteorology",
    "acoustics",
    "optics",
    "thermodynamics",
    "cartography",
    "archaeology",
    "ecology",
)

_REGIONS = (
    "northern plains",
    "coastal valleys",
    "alpine ridges",
    "temperate forests",
    "river deltas",
    "volcanic islands",
    "arid plateaus",
    "polar basins",
)

_INSTRUMENTS = (
    "barometers",
    "spectrometers",
    "compasses",
    "microscopes",
    "telescopes",
    "seismographs",
    "chronometers",
    "hygrometers",
)


def _make_clean_doc(source_tag: str, idx: int) -> str:
    subj = _SUBJECTS[idx % len(_SUBJECTS)]
    reg = _REGIONS[(idx * 3 + 1) % len(_REGIONS)]
    inst = _INSTRUMENTS[(idx * 5 + 2) % len(_INSTRUMENTS)]
    year = 1750 + (idx * 7) % 260
    return (
        f"Chapter {idx + 1}: Field Notes on {subj.title()} ({source_tag})\n\n"
        f"Researchers studying {subj} across the {reg} around {year} relied on carefully "
        f"calibrated {inst} to record subtle seasonal patterns. By comparing observations "
        f"gathered over several decades, historians and scientists uncovered how local "
        f"geography shapes climate, energy transport, and biological diversity.\n\n"
        f"In record #{idx + 101} from the {source_tag} archive, careful measurement showed "
        f"that small shifts in temperature or pressure propagate smoothly across neighboring "
        f"regions, offering clear evidence for practical forecasting models."
    )


# ---------------------------------------------------------------------------
# 1. ASCII normalization & quality filter tests
# ---------------------------------------------------------------------------


def test_normalize_ascii_folds_typography_and_accents() -> None:
    raw = (
        "“Smart quotes” and ‘single quotes’ — with en–dash, ellipsis… "
        "non\u00a0breaking\u200b space, café, résumé, naïve, façade, über, "
        "Ångström, Æther, œuvre, Straße, ½ cup, 25°C, and 90°.\r\n\r\n\r\n"
        "### Heading\n"
        "---\n"
        "A **bold** statement\twith   extra   spaces.  "
    )
    res = normalize_ascii(raw)
    assert is_printable_ascii_text(res.text)
    assert res.raw_non_ascii_count > 0
    assert res.unmappable_count == 0
    assert '"Smart quotes"' in res.text
    assert "'single quotes'" in res.text
    assert " - with en-dash, ellipsis..." in res.text
    assert "non breaking space" in res.text
    assert "cafe, resume, naive, facade, uber" in res.text
    assert "Angstrom, AEther, oeuvre, Strasse" in res.text
    assert "1/2 cup, 25 deg C, and 90 deg." in res.text
    assert "\n\n\n" not in res.text
    assert "Heading" in res.text and "###" not in res.text
    assert "A bold statement with extra spaces." in res.text


def test_normalize_ascii_always_emits_printable_ascii_plus_newline() -> None:
    adversarial = "Hello 🌍 世界 Привет \x00\x07\x0b\x1f\x7f café — done!\r\nNext line."
    res = normalize_ascii(adversarial)
    assert is_printable_ascii_text(res.text)
    assert res.unmappable_count > 0
    assert "Hello" in res.text
    assert "cafe - done!\nNext line." in res.text


def test_clean_document_accepts_clean_prose_with_normal_typography() -> None:
    doc = (
        "“Photosynthesis” is the process by which green plants convert sunlight into "
        "chemical energy — a foundation of Earth’s biosphere. In leaves, specialized "
        "structures called chloroplasts capture photons from visible light and drive "
        "reactions that combine water with carbon dioxide.\n\n"
        "The resulting sugars fuel plant growth, while oxygen is released back into "
        "the atmosphere. From tiny marine algae to towering forest trees, this pathway "
        "sustains almost every food web on the planet, including café crops and grain."
    )
    res = clean_document(doc)
    assert res.accepted
    assert res.text is not None
    assert is_printable_ascii_text(res.text)
    assert '"Photosynthesis"' in res.text
    assert "Earth's biosphere" in res.text
    assert "cafe crops" in res.text


def test_clean_document_rejects_high_raw_non_ascii() -> None:
    doc = (
        "Это длинный текст на русском языке с несколькими словами на английском. "
        "Многие предложения содержат кириллицу и должны быть отфильтрованы сразу, "
        "потому что консоль поддерживает только символы ASCII. " * 3
    )
    res = clean_document(doc)
    assert not res.accepted
    assert res.drop_reason == DropReason.RAW_NON_ASCII


def test_clean_document_rejects_unmappable_chars_below_raw_cap() -> None:
    # ~3% emoji: below 8% raw non-ASCII cap, above 1% unmappable cap
    base = _make_clean_doc("test", 0)
    polluted = base + " " + ("🚀" * 15)
    res = clean_document(polluted)
    assert not res.accepted
    assert res.drop_reason == DropReason.UNMAPPABLE_ASCII


def test_clean_document_rejects_short_and_empty() -> None:
    assert clean_document("").drop_reason == DropReason.EMPTY
    assert clean_document("   \n\t  ").drop_reason == DropReason.EMPTY
    assert clean_document("Too short to learn much.").drop_reason == DropReason.TOO_SHORT


def test_clean_document_rejects_excessive_urls() -> None:
    doc = _make_clean_doc("urls", 1) + (
        "\nSee https://example.com/a https://example.com/b "
        "http://example.org/c and www.example.net/d for more."
    )
    res = clean_document(doc)
    assert not res.accepted
    assert res.drop_reason == DropReason.EXCESSIVE_URLS


def test_clean_document_rejects_markup() -> None:
    doc = (
        "<div class='main'><p>This article explains gravity and orbital motion across "
        "planetary systems in detail.</p><span>More text inside HTML tags</span>"
        "<table><tr><td>Value</td></tr></table></div> " + _make_clean_doc("markup", 2)
    )
    res = clean_document(doc)
    assert not res.accepted
    assert res.drop_reason == DropReason.EXCESSIVE_MARKUP


def test_clean_document_rejects_tables_and_code() -> None:
    table_doc = "\n".join(
        [
            "Planet Name | Relative Mass | Surface Type | Orbital Period | Primary Atmosphere",
            "Mercury | very small | rocky craters | eighty eight days | trace sodium vapor",
            "Venus | earth sized | volcanic plains | two hundred twenty five days | carbon dioxide",
            "Earth | standard unit | liquid oceans | three hundred sixty five days | nitrogen oxygen",
            "Mars | small world | rusty desert | six hundred eighty seven days | thin carbon dioxide",
            "Jupiter | massive giant | swirling bands | twelve earth years | hydrogen and helium",
            "Saturn | ringed giant | pale clouds | twenty nine earth years | hydrogen and helium",
            "Uranus | ice giant | tilted axis | eighty four earth years | hydrogen helium methane",
            "Neptune | distant giant | deep winds | one hundred sixty five years | hydrogen helium methane",
        ]
    )
    assert clean_document(table_doc).drop_reason == DropReason.EXCESSIVE_TABLES

    code_doc = "\n".join(
        [
            "This module defines a helper class for simulating particle trajectories across steps.",
            "import math",
            "import collections",
            "def computeEnergy(mass, velocity):",
            "    return mass * velocity",
            "def advancePosition(position, velocity, step):",
            "    return position + velocity * step",
            "class ParticleSimulator:",
            "    def updateState(self, deltaTime):",
            "        return self.position + self.velocity * deltaTime",
            "    def resetSimulation(self, origin):",
            "        return origin",
        ]
    )
    assert clean_document(code_doc).drop_reason == DropReason.EXCESSIVE_CODE


def test_clean_document_rejects_boilerplate_and_disambiguation() -> None:
    boiler = (
        _make_clean_doc("web", 3)
        + "\nAll rights reserved. Read our Privacy Policy and Terms of Service. "
        "Subscribe to our newsletter or click here to continue."
    )
    assert clean_document(boiler).drop_reason == DropReason.BOILERPLATE

    disambig = (
        "Mercury may refer to:\n\n"
        "Mercury (planet), the smallest planet in the Solar System and closest to the Sun. "
        "Mercury (element), a heavy silvery chemical element with symbol Hg. "
        "Mercury (mythology), a major Roman god of commerce, travel, and communication."
    )
    assert clean_document(disambig).drop_reason == DropReason.BOILERPLATE


def test_clean_document_rejects_repetitive_text() -> None:
    repeated_sentence = (
        "The quick brown fox jumps over the lazy sleeping dog by the river bank. "
    )
    assert clean_document(repeated_sentence * 10).drop_reason == DropReason.REPETITIVE

    char_spam = _make_clean_doc("spam", 4) + "\n" + ("A" * 20)
    assert clean_document(char_spam).drop_reason == DropReason.REPETITIVE


def test_clean_document_custom_filter_config_and_composition_guards() -> None:
    clean = _make_clean_doc("cfg", 5)
    assert clean_document(clean, FilterConfig(max_chars=250)).drop_reason == DropReason.TOO_LONG

    # High digit ratio (but >= 60% alpha so it specifically triggers HIGH_DIGIT_RATIO)
    digit_heavy = (
        "Measured station readings across counties in northern valleys: "
        + " ".join(f"station{i} value 10{i}23" for i in range(10, 45))
    )
    assert clean_document(digit_heavy).drop_reason == DropReason.HIGH_DIGIT_RATIO

    # High symbol ratio (but >= 60% alpha so it specifically triggers HIGH_SYMBOL_RATIO)
    symbol_heavy = (
        "Notes on chemical symbols and bracketed terms: "
        + " ".join(f"[term({i}):alpha/beta]" for i in range(10, 40))
    )
    assert clean_document(symbol_heavy).drop_reason == DropReason.HIGH_SYMBOL_RATIO


def test_wikipedia_formatting_and_trailing_section_strip() -> None:
    raw_body = (
        "Water is a transparent liquid that forms Earth's streams, lakes, and oceans. "
        "Every known form of life depends on liquid water as a solvent for chemical "
        "reactions inside living cells.\n\n"
        "Related pages\n"
        "* Ice\n"
        "* Steam\n\n"
        "References\n"
        "1. Textbook of Chemistry."
    )
    stripped = strip_wiki_trailing_sections(raw_body)
    assert "Related pages" not in stripped
    assert "References" not in stripped
    assert "living cells." in stripped

    formatted = format_wikipedia_article("Water", raw_body)
    # Body already begins with "Water", so title is not duplicated
    assert formatted.startswith("Water is a transparent")

    formatted2 = format_wikipedia_article("Hydrology", raw_body)
    assert formatted2.startswith("Hydrology\n\nWater is a transparent")


# ---------------------------------------------------------------------------
# 2. Deterministic split, corpus mixer, and streaming uint16 .npy tests
# ---------------------------------------------------------------------------


def test_assign_split_is_deterministic_and_balanced() -> None:
    hashes = [canonical_doc_hash(f"unique document {i}") for i in range(500)]
    s1 = [assign_split(h, val_fraction=0.10, seed=42) for h in hashes]
    s2 = [assign_split(h, val_fraction=0.10, seed=42) for h in hashes]
    assert s1 == s2
    val_count = sum(1 for s in s1 if s == "val")
    assert 20 <= val_count <= 90  # ~50 expected for 10% of 500
    assert all(assign_split(h, val_fraction=0.0, seed=42) == "train" for h in hashes[:20])


def test_mix_corpus_zero_overlap_deterministic_and_ratio_balanced(tmp_path: Path) -> None:
    # Include shared duplicate docs across sources to verify zero train/val leakage
    shared_dupes = [_make_clean_doc("shared", i) for i in range(5)]
    sources_a = {
        "fineweb_edu": shared_dupes + [_make_clean_doc("fw", i) for i in range(60)],
        "simple_wiki": shared_dupes + [_make_clean_doc("wiki", i) for i in range(60)],
        "cosmopedia": shared_dupes + [_make_clean_doc("cosmo", i) for i in range(60)],
    }
    sources_b = {k: list(v) for k, v in sources_a.items()}

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = mix_corpus(
        sources_a,
        DEFAULT_MIX_WEIGHTS,
        out1,
        target_bytes=25_000,
        val_fraction=0.20,
        seed=7,
    )
    r2 = mix_corpus(
        sources_b,
        DEFAULT_MIX_WEIGHTS,
        out2,
        target_bytes=25_000,
        val_fraction=0.20,
        seed=7,
    )

    assert r1.total_bytes >= 25_000
    assert r1.train_docs > 0 and r1.val_docs > 0
    assert (out1 / "train.txt").read_bytes() == (out2 / "train.txt").read_bytes()
    assert (out1 / "val.txt").read_bytes() == (out2 / "val.txt").read_bytes()

    train_txt = (out1 / "train.txt").read_text()
    val_txt = (out1 / "val.txt").read_text()
    assert is_printable_ascii_text(train_txt)
    assert is_printable_ascii_text(val_txt)

    # Zero document leakage: compare canonical hashes of doc headers/blocks
    # Every generated doc has 3 paragraphs separated by \n\n; check unique "Chapter" markers
    train_markers = {ln for ln in train_txt.splitlines() if ln.startswith("Chapter ")}
    val_markers = {ln for ln in val_txt.splitlines() if ln.startswith("Chapter ")}
    assert train_markers and val_markers
    assert train_markers.isdisjoint(val_markers)

    # Check deduplication caught the cross-source duplicates
    total_dupes = sum(st["duplicate"] for st in r1.filter_stats.values())
    assert total_dupes >= 5

    # Mix ratios should closely track 45 / 25 / 30
    total = float(r1.total_bytes)
    assert abs(r1.source_bytes["fineweb_edu"] / total - 0.45) < 0.08
    assert abs(r1.source_bytes["simple_wiki"] / total - 0.25) < 0.08
    assert abs(r1.source_bytes["cosmopedia"] / total - 0.30) < 0.08


def test_mix_corpus_handles_source_exhaustion_gracefully(tmp_path: Path) -> None:
    sources = {
        "fineweb_edu": [_make_clean_doc("fw", i) for i in range(40)],
        "simple_wiki": [_make_clean_doc("wiki", i) for i in range(2)],  # exhausts early
        "cosmopedia": [_make_clean_doc("cosmo", i) for i in range(40)],
    }
    report = mix_corpus(
        sources,
        DEFAULT_MIX_WEIGHTS,
        tmp_path,
        target_bytes=20_000,
        val_fraction=0.10,
        seed=1,
    )
    assert "simple_wiki" in report.source_exhausted
    assert report.source_docs["simple_wiki"] == 2
    assert report.total_bytes >= 20_000


def test_streaming_npy_writer_round_trip_and_mmap(tmp_path: Path) -> None:
    # Empty stream
    empty_path = tmp_path / "empty.npy"
    with StreamingUint16NpyWriter(empty_path) as w:
        pass
    arr_empty = np.load(empty_path)
    assert arr_empty.dtype == np.uint16
    assert arr_empty.shape == (0,)

    # Multi-flush stream (> buffer_tokens)
    multi_path = tmp_path / "multi.npy"
    expected = np.arange(5000, dtype=np.uint16) % 2048
    with StreamingUint16NpyWriter(multi_path, buffer_tokens=1024) as w:
        w.write_ids(expected[:1500].tolist())
        w.write_ids(expected[1500:3700].tolist())
        w.write_ids(expected[3700:].tolist())
    loaded = np.load(multi_path, mmap_mode="r")
    assert loaded.dtype == np.uint16
    assert loaded.shape == (5000,)
    assert np.array_equal(loaded, expected)


def test_direct_streaming_tokenization_matches_dataset_contract(tmp_path: Path) -> None:
    docs = [_make_clean_doc("mix", i) for i in range(45)]
    sample_corpus = DEFAULT_DOC_SEPARATOR.join(docs[:15])
    model = train_bpe_fast(sample_corpus, vocab_size=384)

    sources = {
        "fineweb_edu": docs[:20],
        "simple_wiki": docs[20:32],
        "cosmopedia": docs[32:],
    }
    report = mix_corpus(
        sources,
        DEFAULT_MIX_WEIGHTS,
        tmp_path,
        target_bytes=18_000,
        val_fraction=0.20,
        seed=3,
        tokenizer=model,
        write_text=True,
    )

    assert report.train_tokens is not None and report.train_tokens > 0
    assert report.val_tokens is not None and report.val_tokens > 0
    assert report.vocab_size == model.vocab_size

    # Round-trip via gbtrain.data.Dataset.load
    ds = Dataset.load(tmp_path)
    assert ds.vocab_size == model.vocab_size
    assert ds.train.dtype == np.uint16
    assert ds.val.dtype == np.uint16
    assert ds.train.size == report.train_tokens
    assert ds.val.size == report.val_tokens

    # Bit-exact parity with whole-file tokenize_text
    train_txt = (tmp_path / "train.txt").read_text()
    val_txt = (tmp_path / "val.txt").read_text()
    assert np.array_equal(ds.train, tokenize_text(model, train_txt))
    assert np.array_equal(ds.val, tokenize_text(model, val_txt))

    # Exact text round-trip through decode
    assert model.decode(ds.train.tolist()) == train_txt
    assert model.decode(ds.val.tolist()) == val_txt

    # Compatible with gbtrain.data.iter_bptt_batches
    batches = list(iter_bptt_batches(ds.train, seq_len=16, lanes=4))
    assert len(batches) > 0
    x0, y0 = batches[0]
    assert x0.shape == (4, 16) and y0.shape == (4, 16)


def test_tokenize_text_file_to_npy_preserves_boundaries_with_tiny_chunks(tmp_path: Path) -> None:
    text = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("chunk", i) for i in range(6))
    model = train_bpe_fast(text, vocab_size=340)
    txt_dir = tmp_path / "txt"
    txt_dir.mkdir()
    (txt_dir / "train.txt").write_text(text)
    (txt_dir / "val.txt").write_text(text[:1000])

    # Tiny chunk_bytes=64 forces splits right next to \n\n and spaces
    out_npy = tmp_path / "train_chunked.npy"
    n_tok = tokenize_text_file_to_npy(model, txt_dir / "train.txt", out_npy, chunk_bytes=64)
    expected = tokenize_text(model, text)
    actual = np.load(out_npy)
    assert n_tok == expected.size
    assert np.array_equal(actual, expected)

    # Full directory helper
    ds_dir = tmp_path / "ds"
    meta = tokenize_text_split_dir(model, txt_dir, ds_dir)
    ds = Dataset.load(ds_dir)
    assert meta["train_tokens"] == ds.train.size
    assert np.array_equal(ds.train, expected)


def test_find_safe_chunk_split_never_splits_double_newline() -> None:
    buf = b"hello\n\nworld"
    cut = find_safe_chunk_split(buf)
    assert buf[:cut] == b"hello\n\n"
    assert buf[cut:] == b"world"
    assert find_safe_chunk_split(b"hello\n\n") == 0
    assert find_safe_chunk_split(b"single line no newline") == 0


# ---------------------------------------------------------------------------
# 3. Fast BPE trainer, cached encoder & gbllm_bpe.v2 schema conformance tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "corpus,vocab_size",
    [
        ("aaaaabbbbbababab aaaaabbbb abab " * 15, 290),
        (
            "Once upon a time, there was a robot named Bolt. "
            "Bolt counted 1, 2, 3, 42! snake_case __init__.\n\n" * 20,
            340,
        ),
        (DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("bpe", i) for i in range(8)), 380),
    ],
)
def test_train_bpe_fast_exact_parity_with_reference(corpus: str, vocab_size: int) -> None:
    ref = train_bpe(corpus, vocab_size=vocab_size)
    fast = train_bpe_fast(corpus, vocab_size=vocab_size)
    assert fast.merges == ref.merges
    assert fast.vocab == ref.vocab
    assert fast.to_json() == ref.to_json()


def test_train_bpe_from_file_matches_in_memory(tmp_path: Path) -> None:
    corpus = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("file", i) for i in range(6))
    p = tmp_path / "corpus.txt"
    p.write_text(corpus)
    m_mem = train_bpe_fast(corpus, vocab_size=330)
    m_file = train_bpe_from_file(p, vocab_size=330)
    assert m_file.merges == m_mem.merges
    assert m_file.to_json() == m_mem.to_json()


def test_fast_encoder_matches_canonical_and_round_trips() -> None:
    corpus = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("enc", i) for i in range(10))
    model = train_bpe_fast(corpus, vocab_size=400)
    fast = FastBPEEncoder(model)

    for text in list(CONFORMANCE_TEXTS) + [corpus[:2000]]:
        expected = model.encode(text)
        got = fast.encode(text)
        assert got == expected
        assert fast.decode(got) == text


def test_gbllm_bpe_v2_schema_validation_and_conformance_artifact(tmp_path: Path) -> None:
    corpus = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("schema", i) for i in range(8))
    model = train_bpe_fast(corpus, vocab_size=350)

    bpe_path = tmp_path / "gk_bpe_350.json"
    conf_path = tmp_path / "gk_bpe_350.conformance.json"
    save_bpe_artifact(model, bpe_path, conformance_path=conf_path)

    raw_json = bpe_path.read_text()
    parsed = json.loads(raw_json)
    assert parsed["format"] == "gbllm_bpe.v2"
    assert parsed["base_vocab"] == BASE_VOCAB
    assert parsed["vocab_size"] == model.vocab_size
    assert parsed["max_token_len"] == model.max_token_len
    assert len(parsed["merges"]) == model.vocab_size - BASE_VOCAB
    assert len(parsed["id_bytes_hex"]) == model.vocab_size

    # Validate via BOTH gbcorpus validator and gbtrain.tokenizer.BPEModel.load
    validated = validate_bpe_v2_json(raw_json)
    loaded = BPEModel.load(bpe_path)
    assert validated.merges == loaded.merges == model.merges
    verify_vectors(loaded, conf_path)

    # Corruption checks
    bad_fmt = dict(parsed, format="wrong.v1")
    with pytest.raises(ValueError):
        validate_bpe_v2_json(json.dumps(bad_fmt))

    bad_hex = json.loads(raw_json)
    bad_hex["id_bytes_hex"][str(BASE_VOCAB)] = "00"
    with pytest.raises(ValueError):
        validate_bpe_v2_json(json.dumps(bad_hex))


# ---------------------------------------------------------------------------
# 4. Vocab benchmark & HF source spec tests
# ---------------------------------------------------------------------------


def test_benchmark_vocab_sizes_and_dmg_throughput_model(tmp_path: Path) -> None:
    dmg = DmgThroughputModel()
    assert dmg.sec_per_token(1024) == pytest.approx(13.80, abs=1e-6)
    assert dmg.sec_per_token(2048) == pytest.approx(17.83, abs=1e-6)
    assert dmg.sec_per_token(2048) / dmg.sec_per_token(1024) == pytest.approx(1.2920, abs=1e-3)

    train_txt = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("tr", i) for i in range(25))
    val_txt = DEFAULT_DOC_SEPARATOR.join(_make_clean_doc("va", i) for i in range(5))
    (tmp_path / "train.txt").write_text(train_txt)
    (tmp_path / "val.txt").write_text(val_txt)

    tok_dir = tmp_path / "toks"
    report = benchmark_vocab_sizes(
        tmp_path / "train.txt",
        tmp_path / "val.txt",
        vocab_sizes=(320, 384),
        save_tokenizers_dir=tok_dir,
    )
    assert len(report["rows"]) == 2
    r320, r384 = report["rows"]
    assert r320["vocab_size"] == 320
    assert r384["vocab_size"] == 384
    assert r384["chars_per_token"] >= r320["chars_per_token"]
    assert r320["max_token_bytes"] >= 2
    assert r384["max_token_bytes"] >= r320["max_token_bytes"]
    assert report["winner_vocab_size"] in (320, 384)

    # Saved tokenizer artifacts validate cleanly
    for vs in (320, 384):
        m = validate_bpe_v2_json((tok_dir / f"gk_bpe_{vs}.json").read_text())
        assert m.vocab_size == vs
        verify_vectors(m, tok_dir / f"gk_bpe_{vs}.conformance.json")

    table = format_benchmark_table(report)
    assert "| Vocab |" in table
    assert "Winner on estimated DMG chars/sec:" in table


def test_default_hf_sources_and_row_extraction() -> None:
    specs = default_hf_sources(fineweb_min_score=4)
    assert specs["fineweb_edu"].repo_id == "HuggingFaceFW/fineweb-edu"
    assert specs["fineweb_edu"].config_names == ("sample-10BT",)
    assert specs["simple_wiki"].repo_id == "wikimedia/wikipedia"
    assert specs["simple_wiki"].config_names == ("20231101.simple",)
    assert specs["cosmopedia"].repo_id == "HuggingFaceTB/cosmopedia"
    assert "wikihow" in specs["cosmopedia"].config_names
    assert "web_samples_v2" in specs["cosmopedia"].config_names

    # FineWeb-Edu int_score filter
    assert extract_row_text({"text": "hello", "int_score": 3}, specs["fineweb_edu"]) is None
    assert extract_row_text({"text": "hello", "int_score": 4}, specs["fineweb_edu"]) == "hello"

    # Simple Wikipedia title + trailing section stripping
    wiki_text = extract_row_text(
        {
            "title": "Gravity",
            "text": "A fundamental force of nature that pulls masses together across space "
            "and keeps planets orbiting stars cleanly.\n\nReferences\n1. Newton",
        },
        specs["simple_wiki"],
    )
    assert wiki_text is not None
    assert wiki_text.startswith("Gravity\n\nA fundamental force")
    assert "References" not in wiki_text

    # Cosmopedia text extraction & invalid subset check
    assert extract_row_text({"text": "guide body"}, specs["cosmopedia"]) == "guide body"
    with pytest.raises(ValueError):
        default_hf_sources(cosmopedia_subsets=["not_a_real_subset"])


def test_mix_corpus_closes_source_generators_on_early_stop(tmp_path: Path) -> None:
    closed: list[str] = []

    def make_gen(name: str):
        try:
            for i in range(100):
                yield _make_clean_doc(name, i)
        finally:
            closed.append(name)

    sources = {
        "fineweb_edu": make_gen("fw"),
        "simple_wiki": make_gen("wiki"),
        "cosmopedia": make_gen("cosmo"),
    }
    report = mix_corpus(
        sources,
        DEFAULT_MIX_WEIGHTS,
        tmp_path,
        target_bytes=3_000,
        val_fraction=0.10,
        seed=0,
    )
    assert report.total_bytes >= 3_000
    assert set(closed) == {"fw", "wiki", "cosmo"}


def test_package_lazy_exports_resolve_cleanly() -> None:
    import gbcorpus

    assert gbcorpus.clean_document is clean_document
    assert gbcorpus.mix_corpus is mix_corpus
    assert gbcorpus.train_bpe_fast is train_bpe_fast
    assert gbcorpus.benchmark_vocab_sizes is benchmark_vocab_sizes
    with pytest.raises(AttributeError):
        _ = gbcorpus.nonexistent_symbol_xyz  # type: ignore[attr-defined]


def test_prose_only_rejects_lists_and_stubs_while_keeping_encyclopedia_prose() -> None:
    cfg = FilterConfig(
        min_chars=200,
        min_words=35,
        prose_only=True,
    )
    stub = (
        "Saint-Test is a commune in the northern part of France. "
        "It lies near a small river and had a small population in the most recent census. "
        "Visitors pass through on rural roads linking nearby villages and local farms across the valley."
    )
    res_stub = clean_document(stub, cfg)
    assert not res_stub.accepted
    assert res_stub.drop_reason == DropReason.LIST_OR_STUB

    bullet_dump = (
        "Timeline of events\n"
        "- 1981 - First event happened in spring\n"
        "- 1982 - Second event happened in summer\n"
        "- 1983 - Third event happened in autumn\n"
        "- 1984 - Fourth event happened in winter\n"
        "- 1985 - Fifth event happened in spring\n"
        "- 1986 - Sixth event happened in summer\n"
    )
    res_bullets = clean_document(bullet_dump, cfg)
    assert not res_bullets.accepted
    assert res_bullets.drop_reason == DropReason.LIST_OR_STUB

    good_prose = (
        "The Solar System consists of the Sun and the objects that orbit around it due to gravity. "
        "Eight major planets travel in elliptical paths around the central star, along with dwarf planets, "
        "moons, asteroids, and comets. Earth is the third planet from the Sun and the only known world "
        "with liquid surface water and a breathable atmosphere capable of supporting life."
    )
    res_good = clean_document(good_prose, cfg)
    assert res_good.accepted
    assert res_good.text is not None


def test_scifi_fantasy_source_filters_topics_and_reads_story_field() -> None:
    from gbcorpus.build_corpus import scifi_fantasy_hf_sources

    specs = scifi_fantasy_hf_sources()
    spec = specs["simple_stories_scifi_fantasy"]
    assert spec.text_field == "story"
    assert spec.topic_field == "topic"

    assert (
        extract_row_text(
            {"topic": "alien encounters", "story": "A silver starship descended over the crater."},
            spec,
        )
        == "A silver starship descended over the crater."
    )
    assert (
        extract_row_text(
            {"topic": "school life", "story": "Tim forgot his lunchbox in the hallway."},
            spec,
        )
        is None
    )
