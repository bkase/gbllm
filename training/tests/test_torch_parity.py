"""Parity, unit, and end-to-end tests for the PyTorch CUDA training stack (gbtrain_torch).

Covers:
  1. Exact formula parity of quant/norm/GELU/STE primitives and parallel prefix scan.
  2. Sparse top-1 MoE dispatch parity against dense reference for both
     ``rank2_fp32`` and ``ternary_norm`` routers, plus exact int32 tie-breaking.
  3. Cross-framework MLX <-> PyTorch parity (< 1e-5 logits/state/aux, bit-exact
     ``w_tern`` and ``scale_raw`` hardened export, bidirectional checkpoint load)
     when Apple MLX is available.
  4. ``ternary_norm`` hardened export schema (Track A / Track B contract) and
     ``load_hardened()`` round-trip parity.
  5. ``TransformerTeacher`` causal forward (MHA + GQA), backward, and checkpoint
     round-trip.
  6. Tiny end-to-end smoke: train TransformerTeacher (10 steps) -> distill MoE
     student (20 steps) -> export hardened -> verify ``load_hardened()`` ->
     run ``gbtrain.bridge.bridge_hardened_export`` cleanly!
  7. Checkpoint ``--resume``, EMA, safetensors multi-dtype round-trip, and
     ``scripts/colab_train.py`` packaging + ``--dry-run``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from gbtrain.bridge import (
    BRIDGE_SCHEMA_DENSE,
    BRIDGE_SCHEMA_MOE,
    _read_safetensors,
    bridge_hardened_export,
)
from gbtrain_torch._safetensors import (
    load_safetensors_numpy,
    load_safetensors_torch,
    save_safetensors,
)
from gbtrain_torch.data import Dataset, iter_bptt_batches, iter_causal_batches
from gbtrain_torch.export import (
    MANIFEST_FORMAT,
    _ternary_projections,
    export_hardened,
    load_hardened,
)
from gbtrain_torch.model import (
    ACT_RANGE,
    QMAX,
    GBModel,
    LinearStateBlock,
    ModelConfig,
    MoEBlock,
    act_fake_quant,
    gelu_approx,
    q8_8_ste,
    quantize_act_int8,
    rms_norm_clip,
    ternarize_hard_i32,
    ternarize_ste,
    ternary_norm_int_scores,
)
from gbtrain_torch.qat_schedule import QATScheduleConfig
from gbtrain_torch.teacher import (
    TeacherConfig,
    TransformerTeacher,
    load_teacher_checkpoint,
    save_teacher_checkpoint,
)
from gbtrain_torch.train import (
    TrainConfig,
    distill_loss,
    eval_bits_per_raw_byte,
    load_any_teacher,
    load_checkpoint,
    save_checkpoint,
    train_student,
    train_teacher,
)

HAS_MLX = importlib.util.find_spec("mlx") is not None


def _tiny_cfg(**kw) -> ModelConfig:
    base = dict(d_model=16, d_ff=32, n_blocks=2, state_slots=8, n_experts=1, vocab=32)
    base.update(kw)
    return ModelConfig(**base)


def _repeat_stream(period: int = 8, reps: int = 200) -> np.ndarray:
    pat = np.arange(1, period + 1, dtype=np.uint16)
    return np.tile(pat, reps)


def _copy_mlx_to_torch(mlx_model, torch_model: GBModel) -> None:
    """Load exact weights from an MLX ``gbtrain.model.GBModel`` into PyTorch ``GBModel``."""
    with torch.no_grad():
        torch_model.embedding.copy_(torch.from_numpy(np.array(mlx_model.embedding)))
        for name, tproj in _ternary_projections(torch_model):
            parts = name.split(".")
            obj = mlx_model
            for p in parts:
                obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
            tproj.weight.copy_(torch.from_numpy(np.array(obj.weight)))
            tproj.scale.copy_(torch.from_numpy(np.array(obj.scale)))
            tproj.threshold.copy_(torch.from_numpy(np.array(obj.threshold)))
        if torch_model.cfg.n_experts > 1:
            for mblk, tblk in zip(mlx_model.blocks, torch_model.blocks):
                tblk.input_projection.copy_(torch.from_numpy(np.array(mblk.input_projection)))
                tblk.input_bias.copy_(torch.from_numpy(np.array(mblk.input_bias)))
                tblk.expert_projection.copy_(torch.from_numpy(np.array(mblk.expert_projection)))
                tblk.expert_bias.copy_(torch.from_numpy(np.array(mblk.expert_bias)))


# ---------------------------------------------------------------------------
# 1. Primitives & LinearState parallel prefix scan parity
# ---------------------------------------------------------------------------
def test_primitives_ste_and_quant_grid() -> None:
    x = torch.tensor([-12.0, -3.25, 0.0, 2.5, 9.5], dtype=torch.float32, requires_grad=True)
    y = act_fake_quant(x)
    y.sum().backward()
    # Inside [-8, 8] grad is 1; outside clamp grad is 0.
    assert torch.allclose(x.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))
    # Forward values lie strictly on the Int8 [-8, 8] grid.
    q = torch.round((y.detach() / ACT_RANGE) * QMAX)
    assert torch.allclose(y.detach(), (q / QMAX) * ACT_RANGE, atol=1e-6)

    # ternarize_ste: ties (|w| == thr) map to 0, STE passes gradient 1 everywhere.
    w = torch.tensor([-0.5, -0.2, 0.0, 0.2, 0.5], dtype=torch.float32, requires_grad=True)
    thr = torch.tensor([0.2], dtype=torch.float32)
    t = ternarize_ste(w, thr)
    assert torch.equal(t.detach(), torch.tensor([-1.0, 0.0, 0.0, 0.0, 1.0]))
    t.sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))

    # q8_8_ste: snaps to 1/256 grid clamped to u16 [0, 65535] and preserves STE gradient.
    s = torch.tensor([-1.0, 0.1234, 1.5, 300.0], dtype=torch.float32, requires_grad=True)
    qs = q8_8_ste(s)
    expected_raw = torch.clamp(torch.round(s.detach() * 256.0), 0.0, 65535.0)
    assert torch.allclose(qs.detach() * 256.0, expected_raw)
    assert float(qs[0].item()) == 0.0
    assert float(qs[-1].item()) == pytest.approx(65535.0 / 256.0)
    qs.sum().backward()
    assert torch.allclose(s.grad, torch.ones_like(s))


@pytest.mark.parametrize("seq_len", [1, 7, 16, 64])
@pytest.mark.parametrize("qat", [False, True])
def test_linear_state_parallel_scan_matches_sequential(seq_len: int, qat: bool) -> None:
    torch.manual_seed(42 + seq_len)
    cfg = _tiny_cfg(d_model=16, state_slots=12, qat_weights=qat, qat_acts=qat)
    blk = LinearStateBlock(cfg)
    if qat:
        blk.state_in.calibrate()
        blk.state_out.calibrate()

    x = torch.randn(3, seq_len, cfg.d_model, requires_grad=True)
    h0 = torch.randn(3, cfg.state_slots, requires_grad=True)

    out_par, h_par = blk.forward_sequence(x, h0)
    out_seq, h_seq = blk.forward_sequence_sequential(x.detach(), h0.detach())

    assert torch.allclose(out_par.detach(), out_seq, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_par.detach(), h_seq, atol=1e-5, rtol=1e-5)

    # Gradients through parallel scan must match sequential recurrence.
    loss_par = out_par.pow(2).mean() + h_par.pow(2).mean()
    g_x_par, g_h_par = torch.autograd.grad(loss_par, (x, h0))

    x2 = x.detach().clone().requires_grad_(True)
    h2 = h0.detach().clone().requires_grad_(True)
    out_s2, h_s2 = blk.forward_sequence_sequential(x2, h2)
    loss_seq = out_s2.pow(2).mean() + h_s2.pow(2).mean()
    g_x_seq, g_h_seq = torch.autograd.grad(loss_seq, (x2, h2))

    assert torch.allclose(g_x_par, g_x_seq, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_h_par, g_h_seq, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Sparse MoE dispatch & ternary_norm router contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("router_type", ["rank2_fp32", "ternary_norm"])
@pytest.mark.parametrize("qat", [False, True])
def test_moe_sparse_dispatch_matches_dense_both_routers(router_type: str, qat: bool) -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(n_experts=4, router_type=router_type, qat_weights=qat, qat_acts=qat)
    model = GBModel(cfg)
    if qat:
        model.calibrate_ternary_scales()

    ids = torch.randint(0, cfg.vocab, (2, 12))
    h0 = model.init_state(2)

    logits_fast, h_fast, aux_fast = model(ids, h0)
    logits_ref, h_ref, aux_ref = model._forward_per_token(ids, h0, dense_moe=True)

    assert torch.allclose(logits_fast, logits_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_fast, h_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aux_fast, aux_ref, atol=1e-5, rtol=1e-5)

    # Verify gradients are finite and flow into router + experts.
    (logits_fast.pow(2).mean() + aux_fast).backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    if router_type == "ternary_norm":
        assert model.blocks[0].router.weight.grad is not None
        assert model.blocks[0].router.weight.grad.abs().sum().item() > 0.0


def test_ternary_norm_int32_dispatch_exact_and_ties() -> None:
    """Pin exact (q_i32, W_hard_i32, int_scores, chosen_id) including ties & negatives."""
    cfg = _tiny_cfg(d_model=8, n_experts=4, router_type="ternary_norm", qat_weights=True, qat_acts=True)
    blk = MoEBlock(cfg)
    with torch.no_grad():
        # Expert 0 & 2 identical -> tie must pick lowest index (0).
        # Expert 1 strictly negative. Expert 3 all-zero.
        w = torch.tensor(
            [
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        blk.router.weight.copy_(w)
        blk.router.threshold.zero_()

    # Token 0: positive -> experts 0 & 2 tie with max positive score -> picks 0.
    # Token 1: negative -> expert 1 wins (all -1 dot negative = large positive).
    # Token 2: all-negative scores test via zeroed experts? Let's test all-negative explicitly below!
    x = torch.tensor(
        [
            [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
        ],
        dtype=torch.float32,
    )
    normed_pre = rms_norm_clip(x)
    q_i32 = quantize_act_int8(normed_pre)
    w_i32 = ternarize_hard_i32(blk.router.weight, blk.router.threshold)
    scores = ternary_norm_int_scores(q_i32, w_i32)
    assert scores.dtype == torch.int32
    assert scores[0, 0].item() == scores[0, 2].item() and scores[0, 0].item() > 0

    _, idx, _, _ = blk.router(act_fake_quant(normed_pre), q_i32=q_i32)
    assert idx.tolist() == [0, 1]

    # All-negative scores with tie: experts 1 and 3 tie at -20, experts 0 and 2 are -40 -> picks 1.
    q_neg = torch.tensor([[10, 10, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    w_all_neg = torch.tensor(
        [
            [-1, -1, 0, 0, 0, 0, 0, 0],  # -20
            [-1, 0, 0, 0, 0, 0, 0, 0],  # -10 (tie winner, lowest idx)
            [-1, -1, 0, 0, 0, 0, 0, 0],  # -20
            [-1, 0, 0, 0, 0, 0, 0, 0],  # -10
        ],
        dtype=torch.int32,
    )
    neg_scores = ternary_norm_int_scores(q_neg, w_all_neg)
    assert neg_scores.tolist() == [[-20, -10, -20, -10]]
    assert int(torch.argmax(neg_scores, dim=-1).item()) == 1


def test_router_balance_per_block_and_stop_grad() -> None:
    cfg = _tiny_cfg(n_experts=2, lambda_balance=1.0, lambda_zrouter=0.0)
    model = GBModel(cfg)
    zloss = torch.zeros(cfg.n_blocks)

    uniform = torch.tensor([[2.0, 2.0], [2.0, 2.0]], requires_grad=True)
    probs = torch.tensor([[2.0, 2.0], [2.0, 2.0]], requires_grad=True)
    uniform_aux = model._aux_from_totals(uniform, probs, zloss, tok_count=4)
    assert float(uniform_aux.item()) == pytest.approx(2.0)

    g_oh, g_pr = torch.autograd.grad(uniform_aux, (uniform, probs), allow_unused=True)
    assert g_oh is None or g_oh.abs().sum().item() == 0.0
    assert g_pr is not None and g_pr.abs().sum().item() > 0.0

    collapsed = torch.tensor([[4.0, 0.0], [0.0, 4.0]])
    collapsed_aux = model._aux_from_totals(collapsed, collapsed, zloss, tok_count=4)
    assert float(collapsed_aux.item()) == pytest.approx(4.0)


def test_gbmodel_ignores_ambient_bf16_autocast() -> None:
    torch.manual_seed(0)
    model = GBModel(_tiny_cfg(n_experts=4, qat_weights=True, qat_acts=True))
    model.calibrate_ternary_scales()
    ids = torch.randint(0, 32, (2, 8))
    h0 = model.init_state(2)

    l_fp32, h_fp32, a_fp32 = model(ids, h0)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_ac, h_ac, a_ac = model(ids, h0)

    assert l_ac.dtype == torch.float32 and h_ac.dtype == torch.float32
    assert torch.equal(l_fp32, l_ac)
    assert torch.equal(h_fp32, h_ac)
    assert torch.equal(a_fp32, a_ac)


# ---------------------------------------------------------------------------
# 3. Cross-framework MLX <-> PyTorch parity (runs when MLX is installed)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_MLX, reason="Apple MLX not installed")
@pytest.mark.parametrize("n_experts", [1, 4])
def test_mlx_torch_parity_forward_qat_and_hardened_export(
    tmp_path: Path, n_experts: int
) -> None:
    import mlx.core as mx
    from gbtrain import export as mlx_export
    from gbtrain import model as mlx_model_mod
    from gbtrain import train as mlx_train

    mx.random.seed(13 + n_experts)
    mcfg = mlx_model_mod.ModelConfig(
        d_model=16,
        d_ff=32,
        n_blocks=2,
        state_slots=8,
        n_experts=n_experts,
        vocab=32,
        qat_weights=False,
        qat_acts=False,
    )
    tcfg = ModelConfig(
        d_model=16,
        d_ff=32,
        n_blocks=2,
        state_slots=8,
        n_experts=n_experts,
        vocab=32,
        router_type="rank2_fp32",
        qat_weights=False,
        qat_acts=False,
    )
    m_mlx = mlx_model_mod.GBModel(mcfg)
    mx.eval(m_mlx.parameters())
    m_torch = GBModel(tcfg)
    _copy_mlx_to_torch(m_mlx, m_torch)

    rng = np.random.default_rng(99)
    ids_np = rng.integers(0, 32, size=(2, 16), dtype=np.int32)

    # --- QAT OFF parity ---
    l_mx, h_mx, a_mx = m_mlx(mx.array(ids_np), m_mlx.init_state(2))
    mx.eval(l_mx, h_mx, a_mx)
    with torch.no_grad():
        l_pt, h_pt, a_pt = m_torch(
            torch.from_numpy(ids_np.astype(np.int64)), m_torch.init_state(2)
        )
    np.testing.assert_allclose(l_pt.numpy(), np.array(l_mx), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(h_pt.numpy(), np.array(h_mx), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(float(a_pt.item()), float(a_mx), atol=1e-5, rtol=1e-5)

    # --- TWN calibration + QAT ON parity ---
    m_mlx.calibrate_ternary_scales(0.7)
    m_mlx.set_qat(True, True)
    m_torch.calibrate_ternary_scales(0.7)
    m_torch.set_qat(True, True)

    l_mx_q, h_mx_q, a_mx_q = m_mlx(mx.array(ids_np), m_mlx.init_state(2))
    mx.eval(l_mx_q, h_mx_q, a_mx_q)
    with torch.no_grad():
        l_pt_q, h_pt_q, a_pt_q = m_torch(
            torch.from_numpy(ids_np.astype(np.int64)), m_torch.init_state(2)
        )
    np.testing.assert_allclose(l_pt_q.numpy(), np.array(l_mx_q), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(h_pt_q.numpy(), np.array(h_mx_q), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(float(a_pt_q.item()), float(a_mx_q), atol=1e-5, rtol=1e-5)

    # --- Hardened export bit-exact parity ---
    mlx_hard = tmp_path / f"mlx_hard_{n_experts}"
    pt_hard = tmp_path / f"pt_hard_{n_experts}"
    mlx_export.export_hardened(m_mlx, mlx_hard)
    export_hardened(m_torch, pt_hard)

    st_mx = _read_safetensors(mlx_hard / "hardened.safetensors")
    st_pt = _read_safetensors(pt_hard / "hardened.safetensors")
    assert set(st_mx.keys()) == set(st_pt.keys())
    for k in st_mx:
        assert st_mx[k].dtype == st_pt[k].dtype, f"dtype mismatch for {k}"
        if k.endswith(".w_tern") or k.endswith(".scale_raw"):
            np.testing.assert_array_equal(st_pt[k], st_mx[k], err_msg=f"bit mismatch {k}")
        else:
            np.testing.assert_allclose(st_pt[k], st_mx[k], atol=1e-6)

    # --- Bidirectional checkpoint interop ---
    pt_ckpt = tmp_path / f"pt_ckpt_{n_experts}"
    save_checkpoint(m_torch, pt_ckpt, step=5)
    m_mlx_reloaded = mlx_train.load_checkpoint(pt_ckpt)
    l_mx_r, _, _ = m_mlx_reloaded(mx.array(ids_np), m_mlx_reloaded.init_state(2))
    mx.eval(l_mx_r)
    np.testing.assert_allclose(l_pt_q.numpy(), np.array(l_mx_r), atol=1e-5, rtol=1e-5)

    mlx_ckpt = tmp_path / f"mlx_ckpt_{n_experts}"
    mlx_train.save_checkpoint(m_mlx, mlx_ckpt, step=5)
    m_pt_reloaded = load_checkpoint(mlx_ckpt)
    with torch.no_grad():
        l_pt_r, _, _ = m_pt_reloaded(
            torch.from_numpy(ids_np.astype(np.int64)), m_pt_reloaded.init_state(2)
        )
    np.testing.assert_allclose(l_pt_r.numpy(), np.array(l_mx_q), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. ternary_norm hardened export schema & load_hardened round-trip
# ---------------------------------------------------------------------------
def test_ternary_norm_hardened_export_schema_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(21)
    cfg = _tiny_cfg(n_experts=4, router_type="ternary_norm", qat_weights=True, qat_acts=True)
    model = GBModel(cfg)
    model.calibrate_ternary_scales(0.7)

    toks = _repeat_stream(period=8, reps=60)
    blt = np.ones(cfg.vocab, dtype=np.int32) * 2
    bpb0, ce0 = eval_bits_per_raw_byte(model, toks, blt, seq_len=16, lanes=2, max_batches=4)

    out = export_hardened(model, tmp_path / "hardened_tn")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["format"] == MANIFEST_FORMAT
    assert manifest["topology"]["router_type"] == "ternary_norm"
    assert "router_rank" not in manifest["topology"]
    assert len(manifest["routers"]) == cfg.n_blocks
    for bi, entry in enumerate(manifest["routers"]):
        assert entry == {
            "block": bi,
            "dtype": "int8",
            "tensors": [f"blocks.{bi}.router.w_tern"],
        }

    st = _read_safetensors(out / "hardened.safetensors")
    for bi in range(cfg.n_blocks):
        w_r = st[f"blocks.{bi}.router.w_tern"]
        assert w_r.dtype == np.int8
        assert w_r.shape == (cfg.n_experts, cfg.d_model)
        assert set(np.unique(w_r).tolist()).issubset({-1, 0, 1})

    reloaded = load_hardened(out)
    assert reloaded.cfg.router_type == "ternary_norm"
    assert reloaded.cfg.qat_acts and not reloaded.cfg.qat_weights
    bpb1, ce1 = eval_bits_per_raw_byte(reloaded, toks, blt, seq_len=16, lanes=2, max_batches=4)
    assert abs(ce0 - ce1) < 1e-4
    assert abs(bpb0 - bpb1) < 1e-4


# ---------------------------------------------------------------------------
# 5. TransformerTeacher forward, causality, backward, & checkpoint round-trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_kv_heads", [None, 2])
def test_transformer_teacher_forward_backward_and_checkpoint(
    tmp_path: Path, n_kv_heads: int | None
) -> None:
    torch.manual_seed(5)
    tcfg = TeacherConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        d_ff=64,
        vocab=32,
        max_seq_len=16,
    )
    teacher = TransformerTeacher(tcfg)
    ids = torch.randint(0, tcfg.vocab, (2, 12))
    logits = teacher(ids)
    assert logits.shape == (2, 12, tcfg.vocab)

    # Causality check: modifying token at position 8 must not affect logits at positions < 8.
    ids_mod = ids.clone()
    ids_mod[:, 8] = (ids_mod[:, 8] + 1) % tcfg.vocab
    logits_mod = teacher(ids_mod)
    assert torch.allclose(logits[:, :8], logits_mod[:, :8], atol=1e-5)

    # Dynamic RoPE extension past max_seq_len works cleanly.
    long_ids = torch.randint(0, tcfg.vocab, (1, 20))
    assert teacher(long_ids).shape == (1, 20, tcfg.vocab)

    # Backward passes finite gradients to every parameter.
    logits.pow(2).mean().backward()
    for name, p in teacher.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # Checkpoint save -> load round-trip (both explicit and auto-detected).
    ckpt = tmp_path / f"teacher_kv_{n_kv_heads}"
    save_teacher_checkpoint(teacher, ckpt, step=10)
    reloaded = load_teacher_checkpoint(ckpt)
    auto = load_any_teacher(ckpt)
    assert isinstance(auto, TransformerTeacher)
    with torch.no_grad():
        assert torch.allclose(teacher(ids), reloaded(ids), atol=1e-6)
        assert torch.allclose(teacher(ids), auto(ids), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. End-to-end smoke: Teacher (10 steps) -> MoE Student (20 steps) -> Bridge
# ---------------------------------------------------------------------------
def test_e2e_teacher_to_distilled_moe_student_and_rust_bridge(tmp_path: Path) -> None:
    toks = _repeat_stream(period=8, reps=120)
    ds_dir = tmp_path / "ds"
    Dataset(train=toks, val=toks[:400], vocab_size=32).save(ds_dir)
    ds = Dataset.load(ds_dir, mmap=True)
    assert isinstance(ds.train, np.memmap)
    blt = np.ones(32, dtype=np.int32)

    # Step 1: train tiny TransformerTeacher for 10 steps.
    t_dir = tmp_path / "teacher"
    teacher = TransformerTeacher(
        TeacherConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, vocab=32, max_seq_len=32)
    )
    teacher_tc = TrainConfig(
        seq_len=16,
        lanes=2,
        steps=10,
        lr_peak=3e-3,
        lr_min=3e-4,
        warmup_steps=2,
        eval_every=10,
        eval_batches=2,
        ckpt_every=10,
        log_every=5,
        ckpt_dir=str(t_dir),
        device="cpu",
        use_bf16=False,
    )
    train_teacher(teacher, ds.train, ds.val, blt, teacher_tc)
    loaded_teacher = load_any_teacher(t_dir, device="cpu")
    assert isinstance(loaded_teacher, TransformerTeacher)

    # Step 2: distill tiny rank2_fp32 MoE student for 20 steps with Off->Hard QAT + EMA.
    s_dir = tmp_path / "student_rank2"
    scfg = _tiny_cfg(n_experts=4, router_type="rank2_fp32", qat_weights=False, qat_acts=False)
    student = GBModel(scfg)
    qsched = QATScheduleConfig(
        total_steps=20,
        warmup_frac=0.4,
        lr_peak=3e-3,
        lr_warmup_steps=4,
    )
    student_tc = TrainConfig(
        seq_len=16,
        lanes=2,
        steps=20,
        ema_decay=0.95,
        eval_every=20,
        eval_batches=2,
        ckpt_every=20,
        log_every=10,
        ckpt_dir=str(s_dir),
        device="cpu",
        use_bf16=False,
        distill=True,
        distill_temperature=2.0,
    )
    student = train_student(
        student,
        ds.train,
        ds.val,
        blt,
        student_tc,
        teacher=loaded_teacher,
        qat_schedule=qsched,
    )
    assert student.cfg.qat_weights and student.cfg.qat_acts

    # Step 3: hardened export + round-trip verification.
    bpb0, ce0 = eval_bits_per_raw_byte(student, ds.val, blt, 16, 2, max_batches=2)
    hardened_dir = export_hardened(student, s_dir, meta={"smoke": True})
    reloaded = load_hardened(hardened_dir)
    bpb1, ce1 = eval_bits_per_raw_byte(reloaded, ds.val, blt, 16, 2, max_batches=2)
    assert abs(ce0 - ce1) < 1e-4
    assert abs(bpb0 - bpb1) < 1e-4

    # Step 4: verify unchanged gbtrain.bridge.bridge_hardened_export consumes it cleanly!
    bridge_dir = bridge_hardened_export(hardened_dir, tmp_path / "rust_ckpt")
    man = json.loads((bridge_dir / "manifest.json").read_text())
    assert man["schema"] == BRIDGE_SCHEMA_MOE
    assert man["topology"]["n_experts_per_block"] == 4
    for entry in man["tensors"]:
        payload = (bridge_dir / entry["file"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]

    # Also verify dense hardened export -> S5 bridge cleanly.
    dense = GBModel(_tiny_cfg(n_experts=1, qat_weights=True, qat_acts=True))
    dense.calibrate_ternary_scales()
    dense_hard = export_hardened(dense, tmp_path / "dense_hard")
    dense_bridge = bridge_hardened_export(dense_hard, tmp_path / "rust_dense")
    dense_man = json.loads((dense_bridge / "manifest.json").read_text())
    assert dense_man["schema"] == BRIDGE_SCHEMA_DENSE


def test_e2e_distill_ternary_norm_student_and_resume(tmp_path: Path) -> None:
    toks = _repeat_stream(period=8, reps=120)
    blt = np.ones(32, dtype=np.int32)
    teacher = TransformerTeacher(
        TeacherConfig(d_model=24, n_layers=1, n_heads=4, d_ff=48, vocab=32, max_seq_len=32)
    )

    ckpt_dir = tmp_path / "tn_student"
    scfg = _tiny_cfg(n_experts=4, router_type="ternary_norm")
    qsched = QATScheduleConfig(total_steps=20, warmup_frac=0.5, lr_peak=3e-3, lr_warmup_steps=3)

    # First 8 steps (OFF phase), saves checkpoint + trainer_state.pt.
    s1 = GBModel(scfg)
    tc1 = TrainConfig(
        seq_len=16,
        lanes=2,
        steps=8,
        eval_every=100,
        ckpt_every=8,
        log_every=100,
        ckpt_dir=str(ckpt_dir),
        device="cpu",
        use_bf16=False,
    )
    train_student(s1, toks, toks[:400], blt, tc1, teacher=teacher, qat_schedule=qsched)
    assert (ckpt_dir / "trainer_state.pt").exists()
    assert not s1.cfg.qat_weights

    # Resume to step 20 (crosses hard_start_step=10 and completes Hard QAT).
    s2 = GBModel(_tiny_cfg(n_experts=4, router_type="ternary_norm"))
    tc2 = TrainConfig(
        seq_len=16,
        lanes=2,
        steps=20,
        eval_every=20,
        eval_batches=2,
        ckpt_every=20,
        log_every=100,
        ckpt_dir=str(ckpt_dir),
        device="cpu",
        use_bf16=False,
    )
    s2 = train_student(
        s2,
        toks,
        toks[:400],
        blt,
        tc2,
        teacher=teacher,
        qat_schedule=qsched,
        resume_dir=ckpt_dir,
    )
    assert s2.cfg.qat_weights and s2.cfg.qat_acts

    b0, c0 = eval_bits_per_raw_byte(s2, toks[:400], blt, 16, 2, max_batches=2)
    out = export_hardened(s2, ckpt_dir)
    reloaded = load_hardened(out)
    b1, c1 = eval_bits_per_raw_byte(reloaded, toks[:400], blt, 16, 2, max_batches=2)
    assert abs(c0 - c1) < 1e-4 and abs(b0 - b1) < 1e-4


# ---------------------------------------------------------------------------
# 7. Safetensors multi-dtype & colab_train.py packaging / dry-run
# ---------------------------------------------------------------------------
def test_safetensors_roundtrip_all_dtypes_and_bridge_reader(tmp_path: Path) -> None:
    p = tmp_path / "test.safetensors"
    f32 = np.array([[1.25, -2.5], [0.0, 3.75]], dtype=np.float32)
    i8 = np.array([-1, 0, 1, -1], dtype=np.int8)
    u16 = np.array([0, 128, 256, 65535], dtype=np.uint16)
    save_safetensors(p, {"f32": f32, "i8": i8, "u16": u16})

    # Readable by our reader AND gbtrain.bridge._read_safetensors identically.
    loaded_np = load_safetensors_numpy(p)
    loaded_bridge = _read_safetensors(p)
    for k, expected in (("f32", f32), ("i8", i8), ("u16", u16)):
        np.testing.assert_array_equal(loaded_np[k], expected)
        np.testing.assert_array_equal(loaded_bridge[k], expected)
        assert loaded_bridge[k].dtype == expected.dtype

    # Also test BF16 torch round-trip.
    p_bf = tmp_path / "bf16.safetensors"
    t_bf = torch.tensor([1.0, -2.5, 0.125], dtype=torch.bfloat16)
    save_safetensors(p_bf, {"bf": t_bf})
    loaded_t = load_safetensors_torch(p_bf)
    assert loaded_t["bf"].dtype == torch.bfloat16
    assert torch.equal(loaded_t["bf"], t_bf)


def test_distill_loss_zero_when_equal() -> None:
    logits = torch.randn(2, 4, 16)
    z = distill_loss(logits, logits, temperature=2.0)
    assert abs(float(z.item())) < 1e-5


def test_colab_train_packaging_and_dry_run(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_train.py"
    spec = importlib.util.spec_from_file_location("colab_train", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    training_dir = Path(__file__).resolve().parents[1]
    tar_out = tmp_path / "pkg.tar.gz"
    mod.package_training_dir(training_dir, tar_out)
    with tarfile.open(tar_out, "r:gz") as tf:
        names = tf.getnames()
    assert "training/gbtrain_torch/model.py" in names
    assert not any("__pycache__" in n for n in names)
    assert not any(n.startswith("training/artifacts/") for n in names)

    # Dry-run CLI invocation succeeds cleanly without touching remote colab.
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}")
    rc = mod.main(
        [
            "--mode",
            "student",
            "--session-name",
            "test-sess",
            "--gpu",
            "G4",
            "--dataset",
            str(ds_dir),
            "--vocab-json",
            str(vocab),
            "--local-out",
            str(tmp_path / "out"),
            "--dry-run",
            "--",
            "--steps",
            "100",
            "--router-type",
            "ternary_norm",
        ]
    )
    assert rc == 0


def test_router_st_gate_forward_bit_exact_and_routes_task_gradient() -> None:
    """Straight-through unit gate must keep forward bit-exact (== 1.0) while
    delivering non-zero task CE gradients to TernaryNormRouter weights even
    when aux_weight == 0."""
    torch.manual_seed(123)
    base_cfg = ModelConfig(
        d_model=16,
        d_ff=32,
        n_blocks=2,
        state_slots=16,
        n_experts=4,
        vocab=32,
        router_type="ternary_norm",
        router_temperature=4.0,
        router_st_gate=False,
        qat_weights=True,
        qat_acts=True,
    )
    st_cfg = ModelConfig(**{**base_cfg.to_dict(), "router_st_gate": True})

    m_base = GBModel(base_cfg)
    m_base.calibrate_ternary_scales(0.7)
    m_st = GBModel(st_cfg)
    m_st.load_state_dict(m_base.state_dict(), strict=True)

    x = torch.randint(0, 32, (2, 8))
    y = torch.randint(0, 32, (2, 8))
    h0 = m_base.init_state(2)

    logits_base, h_base, aux_base = m_base(x, h0)
    logits_st, h_st, aux_st = m_st(x, h0)

    assert torch.equal(logits_base, logits_st)
    assert torch.equal(h_base, h_st)
    assert torch.equal(aux_base, aux_st)

    # Pure CE loss (no aux) -> base router gets None/zero grad; ST router gets non-zero finite grad.
    ce_base = torch.nn.functional.cross_entropy(logits_base.reshape(-1, 32), y.reshape(-1))
    ce_base.backward()
    for blk in m_base.blocks:
        g = blk.router.weight.grad
        assert g is None or torch.all(g == 0)

    ce_st = torch.nn.functional.cross_entropy(logits_st.reshape(-1, 32), y.reshape(-1))
    ce_st.backward()
    for blk in m_st.blocks:
        g = blk.router.weight.grad
        assert g is not None
        assert torch.isfinite(g).all()
        assert g.abs().sum().item() > 0.0
