"""Tests for the MLX hardened -> Rust artifact export bridge (bd-3mzda).

These prove the bridge is a faithful, byte-exact re-serialization of the
hardened student: every ternary/scale/router/embedding tensor reaches disk in
the little-endian, row-major layout the Rust loader expects, with a matching
per-tensor sha256, and the MoE router carries the full low-rank
``router.rs`` form (not s8's flat router).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from gbtrain.bridge import (
    BRIDGE_SCHEMA_DENSE,
    BRIDGE_SCHEMA_MOE,
    _read_safetensors,
    bridge_hardened_export,
)


def _tiny_hardened(tmp_path: Path, n_experts: int, vocab: int = 48) -> Path:
    """Build a tiny model, harden it, return the hardened dir (MLX only)."""
    mx = pytest.importorskip("mlx.core")
    from gbtrain.export import export_hardened
    from gbtrain.model import GBModel, ModelConfig

    cfg = ModelConfig(
        d_model=16,
        d_ff=32,
        n_blocks=2,
        state_slots=16,
        n_experts=n_experts,
        vocab=vocab,
        qat_weights=True,
        qat_acts=True,
    )
    model = GBModel(cfg)
    mx.eval(model.parameters())
    hardened = tmp_path / "hardened"
    export_hardened(model, hardened)
    return hardened


def _read_bin(export: Path, rel: str) -> bytes:
    return (export / rel).read_bytes()


def test_moe_bridge_produces_expected_schema_and_files(tmp_path: Path) -> None:
    hardened = _tiny_hardened(tmp_path, n_experts=4)
    out = bridge_hardened_export(hardened, tmp_path / "rust_ckpt")
    man = json.loads((out / "manifest.json").read_text())

    assert man["schema"] == BRIDGE_SCHEMA_MOE
    assert man["topology"]["moe"] is True
    assert man["topology"]["n_experts_per_block"] == 4
    assert man["router_semantics"]["kind"].startswith("top1_lowrank")

    # Every tensor listed exists, and its sha256 matches the file bytes.
    for t in man["tensors"]:
        payload = _read_bin(out, t["file"])
        assert hashlib.sha256(payload).hexdigest() == t["sha256"], t["name"]

    # Expected per-block router + expert tensor names are present.
    names = {t["name"] for t in man["tensors"]}
    for bi in range(2):
        assert f"block{bi}_router_input_projection" in names
        assert f"block{bi}_router_input_bias" in names
        assert f"block{bi}_router_expert_projection" in names
        assert f"block{bi}_router_expert_bias" in names
        for ei in range(4):
            assert f"block{bi}_expert{ei}_up.ternary" in names
            assert f"block{bi}_expert{ei}_up.scales" in names
            assert f"block{bi}_expert{ei}_down.ternary" in names
            assert f"block{bi}_expert{ei}_down.scales" in names


def test_dense_bridge_uses_s5_schema(tmp_path: Path) -> None:
    hardened = _tiny_hardened(tmp_path, n_experts=1)
    out = bridge_hardened_export(hardened, tmp_path / "rust_ckpt")
    man = json.loads((out / "manifest.json").read_text())
    assert man["schema"] == BRIDGE_SCHEMA_DENSE
    assert man["topology"]["moe"] is False
    assert man["router_semantics"] is None
    names = {t["name"] for t in man["tensors"]}
    assert "block0_up.ternary" in names
    assert "block0_down.scales" in names
    assert not any("router" in n for n in names)


def test_bridged_tensors_byte_match_hardened_source(tmp_path: Path) -> None:
    """The bridge must not alter tensor values -- ternary i8, u16 scales, and
    f32 embedding/router bytes must round-trip from the hardened safetensors."""
    hardened = _tiny_hardened(tmp_path, n_experts=4)
    src = _read_safetensors(hardened / "hardened.safetensors")
    out = bridge_hardened_export(hardened, tmp_path / "rust_ckpt")

    # Embedding f32 bytes identical.
    emb_disk = np.frombuffer(_read_bin(out, "tensors/embedding.f32.bin"), dtype="<f4")
    np.testing.assert_array_equal(emb_disk, np.ascontiguousarray(src["embedding"], dtype="<f4").ravel())

    # A ternary matrix: i8 with -1 -> 0xFF.
    w = np.ascontiguousarray(src["state_block.state_in.w_tern"]).astype(np.int8)
    disk = np.frombuffer(_read_bin(out, "tensors/state_input_to_state.ternary.i8.bin"), dtype=np.int8)
    np.testing.assert_array_equal(disk, w.ravel())
    assert set(np.unique(disk).tolist()) <= {-1, 0, 1}

    # Scales: u16 LE.
    s = np.ascontiguousarray(src["state_block.state_in.scale_raw"]).astype(np.uint16)
    disk_s = np.frombuffer(_read_bin(out, "tensors/state_input_to_state.scales.q8_8_u16le.bin"), dtype="<u2")
    np.testing.assert_array_equal(disk_s, s.ravel())

    # Router low-rank tensor bytes identical.
    rip = np.ascontiguousarray(src["blocks.0.router.input_projection"], dtype="<f4").ravel()
    disk_r = np.frombuffer(_read_bin(out, "tensors/block0_router_input_projection.f32.bin"), dtype="<f4")
    np.testing.assert_array_equal(disk_r, rip)


def test_decay_expands_to_per_slot(tmp_path: Path) -> None:
    hardened = _tiny_hardened(tmp_path, n_experts=4)
    man_h = json.loads((hardened / "manifest.json").read_text())
    raws = man_h["decay_raws"]
    slots = man_h["topology"]["state_slots"]
    out = bridge_hardened_export(hardened, tmp_path / "rust_ckpt")
    decay = np.frombuffer(_read_bin(out, "tensors/state_decay.q8_8_u16le.bin"), dtype="<u2")
    assert decay.shape[0] == slots
    # 4 equal contiguous bands.
    per = slots // len(raws)
    for band, raw in enumerate(raws):
        assert np.all(decay[band * per : (band + 1) * per] == raw)


def test_safetensors_reader_matches_shapes(tmp_path: Path) -> None:
    hardened = _tiny_hardened(tmp_path, n_experts=4)
    t = _read_safetensors(hardened / "hardened.safetensors")
    assert t["embedding"].shape == (48, 16)
    assert t["state_block.state_in.w_tern"].dtype == np.int8
    assert t["state_block.state_in.scale_raw"].dtype == np.uint16


def test_rejects_wrong_source_format(tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "manifest.json").write_text(json.dumps({"format": "not_hardened"}))
    with pytest.raises(ValueError, match="unexpected hardened format"):
        bridge_hardened_export(bad, tmp_path / "out")


_NP_TO_ST_DTYPE = {
    np.dtype("<f4"): "F32",
    np.dtype("i1"): "I8",
    np.dtype("<u2"): "U16",
    np.dtype("<i2"): "I16",
}


def _write_safetensors_np(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        dt_key = np.dtype(c_arr.dtype).newbyteorder("<") if c_arr.dtype.itemsize > 1 else c_arr.dtype
        c_arr = np.ascontiguousarray(c_arr, dtype=dt_key)
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": _NP_TO_ST_DTYPE[c_arr.dtype],
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(blobs))


def _make_ternary_norm_hardened(
    base_dir: Path,
    *,
    d_model: int = 16,
    d_ff: int = 32,
    n_blocks: int = 2,
    state_slots: int = 16,
    n_experts: int = 4,
    vocab: int = 48,
    router_type: str | None = "ternary_norm",
    router_rank: int | None = None,
    router_dtype: np.dtype = np.dtype("i1"),
    router_bad_value: int | None = None,
    add_legacy_router_key: bool = False,
) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(12345)
    base_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {
        "embedding": rng.standard_normal((vocab, d_model)).astype("<f4"),
    }

    def add_tern(prefix: str, rows: int, cols: int) -> None:
        tensors[f"{prefix}.w_tern"] = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(rows, cols))
        tensors[f"{prefix}.scale_raw"] = rng.integers(8, 128, size=(rows,), dtype=np.uint16)

    add_tern("state_block.state_in", state_slots, d_model)
    add_tern("state_block.state_out", d_model, state_slots)
    routers_manifest: list[dict] = []
    for bi in range(n_blocks):
        w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_experts, d_model))
        if router_bad_value is not None and bi == 0:
            w = w.astype(np.int16)
            w[0, 0] = router_bad_value
            if router_dtype == np.dtype("i1"):
                w = w.astype(np.int8)
        else:
            w = w.astype(router_dtype)
        tkey = f"blocks.{bi}.router.w_tern"
        tensors[tkey] = w
        if add_legacy_router_key and bi == 0:
            tensors[f"blocks.{bi}.router.input_projection"] = np.zeros((2, d_model), dtype="<f4")
        routers_manifest.append({"block": bi, "dtype": "int8", "tensors": [tkey]})
        for ei in range(n_experts):
            add_tern(f"blocks.{bi}.experts.{ei}.up", d_ff, d_model)
            add_tern(f"blocks.{bi}.experts.{ei}.down", d_model, d_ff)

    _write_safetensors_np(base_dir / "hardened.safetensors", tensors)
    topo: dict = {
        "d_model": d_model,
        "d_ff": d_ff,
        "n_blocks": n_blocks,
        "state_slots": state_slots,
        "n_experts": n_experts,
        "vocab": vocab,
    }
    if router_type is not None:
        topo["router_type"] = router_type
    if router_rank is not None:
        topo["router_rank"] = router_rank
    manifest = {
        "format": "gbllm_student_hardened.v1",
        "topology": topo,
        "embedding": {"name": "embedding", "dtype": "float32", "shape": [vocab, d_model]},
        "decay_raws": [128, 192, 224, 240],
        "act_fake_quant": {"range": 8.0, "qmax": 127, "grid": "Int8 symmetric [-8,8]"},
        "routers": routers_manifest,
    }
    (base_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return base_dir, tensors


def test_ternary_norm_moe_bridge_produces_expected_schema_and_files(tmp_path: Path) -> None:
    hardened, src = _make_ternary_norm_hardened(tmp_path / "hardened", n_experts=4, d_model=16)
    out = bridge_hardened_export(hardened, tmp_path / "rust_ckpt")
    man = json.loads((out / "manifest.json").read_text())

    assert man["schema"] == BRIDGE_SCHEMA_MOE
    assert man["topology"]["moe"] is True
    assert man["topology"]["n_experts_per_block"] == 4
    assert man["topology"]["router_type"] == "ternary_norm"
    assert man["router_semantics"]["kind"] == "ternary_norm"

    by_name = {t["name"]: t for t in man["tensors"]}
    for t in man["tensors"]:
        payload = _read_bin(out, t["file"])
        assert hashlib.sha256(payload).hexdigest() == t["sha256"], t["name"]

    for bi in range(2):
        layer = man["layers"][bi]
        assert "router_rank" not in layer
        rname = f"block{bi}_router.ternary"
        assert layer["router"] == {"w_tern": rname}
        entry = by_name[rname]
        assert entry["file"] == f"tensors/{rname}.i8.bin"
        assert entry["role"] == "top1_ternary_norm_router_weights"
        assert entry["dtype"] == "i8 (values in {-1,0,1})"
        assert entry["layout"] == "row_major"
        assert entry["shape"] == [4, 16]
        raw = _read_bin(out, entry["file"])
        assert len(raw) == 4 * 16
        assert set(raw) <= {0xFF, 0x00, 0x01}
        np.testing.assert_array_equal(
            np.frombuffer(raw, dtype=np.int8).reshape(4, 16),
            src[f"blocks.{bi}.router.w_tern"],
        )


def test_ternary_norm_bridge_validates_dtype_values_and_rejects_bad_configs(tmp_path: Path) -> None:
    # Wrong dtype (F32 with values in {-1, 0, 1}) must fail BEFORE cast.
    bad_dtype, _ = _make_ternary_norm_hardened(tmp_path / "bad_dtype", router_dtype=np.dtype("<f4"))
    with pytest.raises(ValueError, match="expected safetensors I8"):
        bridge_hardened_export(bad_dtype, tmp_path / "out_bad_dtype")

    # Out-of-range trit value (2) must fail.
    bad_val, _ = _make_ternary_norm_hardened(tmp_path / "bad_val", router_bad_value=2)
    with pytest.raises(ValueError, match="ternary weights must be in"):
        bridge_hardened_export(bad_val, tmp_path / "out_bad_val")

    # Mixed router payload (w_tern + input_projection) must fail.
    mixed, _ = _make_ternary_norm_hardened(tmp_path / "mixed", add_legacy_router_key=True)
    with pytest.raises(ValueError, match="mixed router payload"):
        bridge_hardened_export(mixed, tmp_path / "out_mixed")

    # router_rank present on ternary_norm must fail.
    with_rank, _ = _make_ternary_norm_hardened(tmp_path / "with_rank", router_rank=2)
    with pytest.raises(ValueError, match="must omit router_rank"):
        bridge_hardened_export(with_rank, tmp_path / "out_with_rank")

    # Unknown router_type must fail.
    unknown, _ = _make_ternary_norm_hardened(tmp_path / "unknown", router_type="bogus_router")
    with pytest.raises(ValueError, match="unsupported MoE router_type"):
        bridge_hardened_export(unknown, tmp_path / "out_unknown")

    # Explicit rank2_fp32 with non-2 rank must fail.
    bad_rank2, _ = _make_ternary_norm_hardened(tmp_path / "bad_rank2", router_type="rank2_fp32", router_rank=3)
    with pytest.raises(ValueError, match="requires router_rank=2"):
        bridge_hardened_export(bad_rank2, tmp_path / "out_bad_rank2")


# --- optional Binary-Key Hopfield SRAM cache section ---------------------------
_HOP = dict(cache_len=8, key_bits=16, val_dim=8, n_heads=2, lut_units=32)


def _add_hopfield(
    base_dir: Path,
    tensors: dict[str, np.ndarray],
    *,
    d_model: int = 16,
    write_after: int = 0,
    read_after: tuple[int, ...] = (0, 1),
    rb_dtype: np.dtype = np.dtype("i1"),
) -> dict:
    """Add hopfield tensors + manifest section to a synthetic hardened dir."""
    rng = np.random.default_rng(777)
    kb, vd, nh, cl = _HOP["key_bits"], _HOP["val_dim"], _HOP["n_heads"], _HOP["cache_len"]
    tern = np.array([-1, 0, 1], dtype=np.int8)
    tensors = dict(tensors)
    tensors["hopfield.writer.w_k.w_tern"] = rng.choice(tern, size=(kb, d_model))
    tensors["hopfield.writer.w_v.w_tern"] = rng.choice(tern, size=(vd, d_model))
    tensors["hopfield.writer.w_v.scale_raw"] = rng.integers(8, 128, size=(vd,), dtype=np.uint16)
    readers = []
    for r, blk in enumerate(read_after):
        tensors[f"hopfield.readers.{r}.w_q.w_tern"] = rng.choice(tern, size=(kb, d_model))
        tensors[f"hopfield.readers.{r}.w_o.w_tern"] = rng.choice(tern, size=(d_model, vd))
        tensors[f"hopfield.readers.{r}.w_o.scale_raw"] = rng.integers(8, 128, size=(d_model,), dtype=np.uint16)
        rb = np.zeros((nh, cl), dtype=np.int8)
        rb[0] = rng.integers(-128, 128, size=cl)  # full int8 range, not just trits
        rb[0, 0], rb[0, 1] = -128, 127
        tensors[f"hopfield.readers.{r}.recency_bias_i8"] = rb.astype(rb_dtype)
        readers.append({"after_block": blk, "score_mult_u8": [5 + r, 127]})
    _write_safetensors_np(base_dir / "hardened.safetensors", tensors)
    man = json.loads((base_dir / "manifest.json").read_text())
    exp_lut = np.floor(255.0 * np.exp(-np.arange(256) / 32.0) + 0.5).astype(int).tolist()
    man["hopfield"] = {
        **_HOP,
        "write_after_block": write_after,
        "read_after_blocks": list(read_after),
        "exp_lut_u8": exp_lut,
        "writer": {"w_k": "hopfield.writer.w_k", "w_v": "hopfield.writer.w_v"},
        "readers": readers,
    }
    (base_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return tensors


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_hopfield_bridge_round_trip(tmp_path: Path) -> None:
    plain, _ = _make_ternary_norm_hardened(tmp_path / "plain")
    hop_dir, base_tensors = _make_ternary_norm_hardened(tmp_path / "hop")
    src = _add_hopfield(hop_dir, base_tensors)

    out_plain = bridge_hardened_export(plain, tmp_path / "rust_plain")
    out_hop = bridge_hardened_export(hop_dir, tmp_path / "rust_hop")
    man = json.loads((out_hop / "manifest.json").read_text())
    man_plain = json.loads((out_plain / "manifest.json").read_text())

    # Without a hopfield section nothing hopfield-shaped is emitted.
    assert "hopfield" not in man_plain
    assert not any(t["name"].startswith("hopfield") for t in man_plain["tensors"])

    # With it: the non-hopfield part of the artifact is unchanged ...
    hop_entries = [t for t in man["tensors"] if t["name"].startswith("hopfield")]
    assert man["tensors"][: len(man_plain["tensors"])] == man_plain["tensors"]
    stripped = {k: v for k, v in man.items() if k != "hopfield"}
    stripped["tensors"] = man["tensors"][: len(man_plain["tensors"])]
    assert stripped == man_plain
    plain_files, hop_files = _tree_bytes(out_plain), _tree_bytes(out_hop)
    for rel, payload in plain_files.items():
        if rel != "manifest.json":
            assert hop_files[rel] == payload, rel

    # ... and the pinned hopfield object references emitted tensors.
    exp_lut = np.floor(255.0 * np.exp(-np.arange(256) / 32.0) + 0.5).astype(int).tolist()
    assert man["hopfield"] == {
        "cache_len": 8,
        "key_bits": 16,
        "val_dim": 8,
        "n_heads": 2,
        "lut_units": 32,
        "write_after_block": 0,
        "read_after_blocks": [0, 1],
        "exp_lut_u8": exp_lut,
        "writer": {
            "w_k": "hopfield_writer_w_k",
            "w_v": "hopfield_writer_w_v",
            "w_v_scale": "hopfield_writer_w_v_scale",
        },
        "readers": [
            {
                "after_block": blk,
                "w_q": f"hopfield_r{r}_w_q",
                "w_o": f"hopfield_r{r}_w_o",
                "w_o_scale": f"hopfield_r{r}_w_o_scale",
                "score_mult_u8": [5 + r, 127],
                "recency_bias_i8": f"hopfield_r{r}_recency_bias",
            }
            for r, blk in enumerate((0, 1))
        ],
    }
    by_name = {t["name"]: t for t in hop_entries}
    expected = {
        "hopfield_writer_w_k": ("tensors/hopfield_writer_w_k.i8.bin", "hopfield.writer.w_k.w_tern", "<i1"),
        "hopfield_writer_w_v": ("tensors/hopfield_writer_w_v.i8.bin", "hopfield.writer.w_v.w_tern", "<i1"),
        "hopfield_writer_w_v_scale": (
            "tensors/hopfield_writer_w_v_scale.q8_8_u16le.bin", "hopfield.writer.w_v.scale_raw", "<u2"),
    }
    for r in range(2):
        expected.update(
            {
                f"hopfield_r{r}_w_q": (f"tensors/hopfield_r{r}_w_q.i8.bin", f"hopfield.readers.{r}.w_q.w_tern", "<i1"),
                f"hopfield_r{r}_w_o": (f"tensors/hopfield_r{r}_w_o.i8.bin", f"hopfield.readers.{r}.w_o.w_tern", "<i1"),
                f"hopfield_r{r}_w_o_scale": (
                    f"tensors/hopfield_r{r}_w_o_scale.q8_8_u16le.bin", f"hopfield.readers.{r}.w_o.scale_raw", "<u2"),
                f"hopfield_r{r}_recency_bias": (
                    f"tensors/hopfield_r{r}_recency_bias.i8.bin", f"hopfield.readers.{r}.recency_bias_i8", "<i1"),
            }
        )
    assert set(by_name) == set(expected)
    for name, (rel, key, dt) in expected.items():
        entry = by_name[name]
        assert entry["file"] == rel
        assert entry["shape"] == list(src[key].shape)
        payload = _read_bin(out_hop, rel)
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"], name
        np.testing.assert_array_equal(np.frombuffer(payload, dtype=dt).reshape(src[key].shape), src[key])
    # Full int8 range survives (recency bias is not ternary).
    rb = np.frombuffer(_read_bin(out_hop, "tensors/hopfield_r0_recency_bias.i8.bin"), dtype=np.int8)
    assert rb.min() == -128 and rb.max() == 127


def test_hopfield_bridge_rejects_bad_payloads(tmp_path: Path) -> None:
    d, t = _make_ternary_norm_hardened(tmp_path / "rb_dtype")
    _add_hopfield(d, t, rb_dtype=np.dtype("<i2"))
    with pytest.raises(ValueError, match="expected safetensors I8"):
        bridge_hardened_export(d, tmp_path / "o1")

    d, t = _make_ternary_norm_hardened(tmp_path / "placement")
    _add_hopfield(d, t, write_after=1, read_after=(0, 1))
    with pytest.raises(ValueError, match="placements"):
        bridge_hardened_export(d, tmp_path / "o2")

    d, t = _make_ternary_norm_hardened(tmp_path / "missing")
    t = _add_hopfield(d, t)
    del t["hopfield.readers.1.w_o.scale_raw"]
    _write_safetensors_np(d / "hardened.safetensors", t)
    with pytest.raises(ValueError, match="missing hopfield.readers.1.w_o.scale_raw"):
        bridge_hardened_export(d, tmp_path / "o3")

    d, t = _make_ternary_norm_hardened(tmp_path / "mult")
    _add_hopfield(d, t)
    man = json.loads((d / "manifest.json").read_text())
    man["hopfield"]["readers"][0]["score_mult_u8"] = [5, 128]
    (d / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="score_mult_u8"):
        bridge_hardened_export(d, tmp_path / "o4")
