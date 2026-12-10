"""Track A driver: unit tests, GPU throughput bench, and training for ``vsa_state``.

  PYTHONPATH=training:experiments/vsa-memory python experiments/vsa-memory/run_vsa.py --test
  ... run_vsa.py --bench [--presets mt4,a1a,...]
  ... run_vsa.py --train --preset a1c --steps 3000 [--out experiments/vsa-memory/runs/vsa_a1c]

``--test`` runs on CPU (fast, small geometry) and, with ``--test-device cuda``,
repeats the parity/causality/gradient checks on the GPU under
``/tmp/gbllm_gpu.lock``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (str(REPO / "training"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gbtrain_torch.model import GBModel, ModelConfig, TernaryLinear  # noqa: E402

from vsa_state import (  # noqa: E402
    EXT_DECAY_RATES,
    BandRoller,
    MultiStateConfig,
    MultiStateGBModel,
    StateSpec,
    StateTuple,
    VSAStateBlock,
    band_affine_scan,
    band_affine_sequential,
    base_config,
    preset_states,
    sign_ste,
    ternary_act_ste,
)

GPU_LOCK_PATH = "/tmp/gbllm_gpu.lock"
TEST_DEVICE = "cpu"

# Every Track A variant (and the interesting option/layout combinations).
TEST_PRESETS = (
    "mt4",
    "a1a",
    "a1b",
    "a1c",
    "a2",
    "a2p",
    "a1a+tie",
    "a1c+byp+h2",
    "a2+q",
    "mt4_L2",
    "a1c_L2s",
    "a2_L3",
    "a1b_L3",
    "ext_decay",
    "a2_ext",
)
BENCH_PRESETS = ("mt4", "a1a", "a1b", "a1c", "a2", "a1c+byp", "mt4_L2", "a1c_L2s", "a2_L3")


@contextlib.contextmanager
def gpu_lock(enabled: bool = True):
    if not enabled:
        yield
        return
    import fcntl

    fh = open(GPU_LOCK_PATH, "w")
    try:
        t0 = time.time()
        fcntl.flock(fh, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1.0:
            print(f"[gpu-lock] acquired after {waited:.1f}s", flush=True)
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def small_model(preset: str, n_experts: int = 1, seed: int = 0, scale_slots: bool = True):
    """Small CPU-test geometry: d=32, 4 blocks, slots shrunk 4x (192 -> 48)."""
    torch.manual_seed(seed)
    states = preset_states(preset)
    specs = []
    for s in states:
        d = s.to_dict()
        if scale_slots:
            d["slots"] = s.slots // 4
        d["position"] = min(s.position, 4)
        specs.append(StateSpec.from_dict(d))
    base = base_config(vocab=61, d_model=32, d_ff=48, n_blocks=4, n_experts=n_experts)
    return MultiStateGBModel(MultiStateConfig(base=base, states=tuple(specs)))


def to_hard(model, delta=0.7):
    model.calibrate_ternary_scales(delta)
    model.set_qat(True, True)
    return model


def maxdiff(a, b) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max())


# =============================================================================
class TestPrimitives(unittest.TestCase):
    def test_sign_ste_values_and_window(self):
        z = torch.tensor([-3.0, -1.01, -0.99, -0.5, 0.0, 0.5, 0.99, 1.01, 3.0], requires_grad=True)
        k = sign_ste(z)
        self.assertEqual(k.tolist(), [-1, -1, -1, -1, 1, 1, 1, 1, 1])  # sign(0) = +1
        k.sum().backward()
        self.assertEqual(z.grad.tolist(), [0, 0, 1, 1, 1, 1, 1, 0, 0])
        z2 = torch.tensor([0.3, 1.5, 3.0], requires_grad=True)
        sign_ste(z2, window=2.0).sum().backward()
        self.assertEqual(z2.grad.tolist(), [0.5, 0.5, 0.0])

    def test_ternary_act_ste(self):
        thr = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        z = torch.tensor([-2.0, -0.6, -0.5, 0.2, 0.7, 1.2], requires_grad=True)
        k = ternary_act_ste(z, thr, 2.0)
        self.assertEqual(k.tolist(), [-1, -1, 0, 0, 1, 1])  # ties -> 0
        k.sum().backward()
        self.assertEqual(z.grad.tolist(), [0, 1, 1, 1, 1, 0])  # 1/(2*thr) = 1 inside |z|<1

    def test_band_roller_matches_torch_roll(self):
        S = 48
        for shifts in [(1, 1, 1, 1), (1, 2, 3, 0), (5, -1, 11, 12)]:
            r = BandRoller(S, shifts)
            x = torch.randn(3, 5, S)
            for m in [0, 1, 2, 4, 7, 12, 64]:
                ref = torch.cat(
                    [torch.roll(c, shifts=shifts[b] * m, dims=-1) for b, c in enumerate(x.chunk(4, -1))],
                    dim=-1,
                )
                self.assertEqual(maxdiff(r.roll(x, m), ref), 0.0)
                # roll composes: roll(roll(x, m1), m2) == roll(x, m1+m2)
                self.assertEqual(maxdiff(r.roll(r.roll(x, m), 3), r.roll(x, m + 3)), 0.0)

    def test_scan_parity_all_modes(self):
        torch.manual_seed(0)
        S, B = 48, 3
        decay = torch.tensor([0.5] * 12 + [0.75] * 12 + [0.875] * 12 + [0.9375] * 12)
        for T in [1, 2, 3, 5, 8, 17, 64, 256]:
            b = torch.randn(B, T, S)
            h0 = torch.randn(B, S)
            k = torch.randint(-1, 2, (B, T, S)).float()
            a_sel = decay * (1 - 0.5 * k * k)
            for a in [None, a_sel, torch.rand(B, T, S)]:
                for roller in [None, BandRoller(S), BandRoller(S, (1, 2, 3, 5))]:
                    Hp = band_affine_scan(b, h0, decay, a, roller)
                    Hs = band_affine_sequential(b, h0, decay, a, roller)
                    self.assertLess(maxdiff(Hp, Hs), 1e-5, f"T={T} a={a is not None} roll={roller}")

    def test_scan_gradients_match_sequential(self):
        torch.manual_seed(1)
        S, B, T = 16, 2, 37
        decay = torch.tensor([0.5] * 4 + [0.75] * 4 + [0.875] * 4 + [0.9375] * 4)
        b = torch.randn(B, T, S, requires_grad=True)
        h0 = torch.randn(B, S, requires_grad=True)
        a = (torch.rand(B, T, S) * 0.9).requires_grad_(True)
        w = torch.randn(B, T, S)
        grads = []
        for fn in (band_affine_scan, band_affine_sequential):
            for t in (b, h0, a):
                t.grad = None
            (fn(b, h0, decay, a, BandRoller(S)) * w).sum().backward()
            grads.append([t.grad.clone() for t in (b, h0, a)])
        for gp, gs in zip(*grads):
            self.assertLess(maxdiff(gp, gs), 1e-5)


# =============================================================================
class TestBlocks(unittest.TestCase):
    def test_a1_binding_is_bipolar_and_a2_decay_is_two_valued(self):
        torch.manual_seed(0)
        x = torch.randn(2, 9, 32)
        for kind in ("a1a", "a1c"):
            blk = VSAStateBlock(32, StateSpec(kind=kind, slots=48)).eval()
            normed = torch.randn(2, 9, 32)
            k = sign_ste(blk.key(normed))
            self.assertTrue(bool(((k == 1) | (k == -1)).all()))
        blk = VSAStateBlock(32, StateSpec(kind="a2", slots=48)).eval()
        normed = torch.randn(2, 9, 32)
        a, b, aux = blk._write_terms(normed, blk.state_in(normed))
        vals = set()
        for d in blk.decay.unique().tolist():
            vals |= {d, d / 2}
        self.assertTrue(set(a.unique().tolist()) <= vals)
        k = aux["k"]
        self.assertTrue(bool(((k == 0) | (k.abs() == 1)).all()))
        # decay_write = decay_keep / 2 exactly on written slots
        dk = blk.decay.expand_as(a)
        self.assertEqual(maxdiff(a[k != 0], dk[k != 0] / 2), 0.0)
        self.assertEqual(maxdiff(a[k == 0], dk[k == 0]), 0.0)
        # step forward works
        y, h = blk(x[:, 0], blk.init_state(2, "cpu"))
        self.assertEqual(tuple(y.shape), (2, 32))
        self.assertEqual(tuple(h.shape), (2, 48))

    def test_a2_write_fraction_calibrated(self):
        torch.manual_seed(0)
        blk = VSAStateBlock(64, StateSpec(kind="a2", slots=96, write_frac=0.5)).train()
        x = torch.randn(8, 64, 64)
        blk.forward_sequence(x, blk.init_state(8, "cpu"))
        wf = float(blk.last_stats["write_frac"])
        self.assertGreater(wf, 0.45)
        self.assertLess(wf, 0.55)
        blk2 = VSAStateBlock(64, StateSpec(kind="a2", slots=96, write_frac=0.25)).train()
        blk2.forward_sequence(x, blk2.init_state(8, "cpu"))
        self.assertAlmostEqual(float(blk2.last_stats["write_frac"]), 0.25, delta=0.05)
        # QAT flip re-seeds the threshold
        blk.calibrate(0.7)
        blk.set_qat(True, True)
        self.assertEqual(float(blk.thr_ready), 0.0)
        blk.forward_sequence(x, blk.init_state(8, "cpu"))
        self.assertEqual(float(blk.thr_ready), 1.0)
        self.assertAlmostEqual(float(blk.last_stats["write_frac"]), 0.5, delta=0.06)

    def test_hard_key_decision_is_exact_integer(self):
        """Under Hard QAT the key sign is decided by the exact int dot (0 -> +1)."""
        from gbtrain_torch.model import quantize_act_int8, rms_norm_clip, ternarize_hard_i32

        from vsa_state import exact_hard_preact

        torch.manual_seed(0)
        lin = TernaryLinear(64, 8)
        lin.calibrate(0.7)
        lin.set_qat(True)
        # inputs engineered to produce many exact-zero int dots
        x = torch.randint(-2, 3, (4096, 8)).float()
        normed_pre = rms_norm_clip(x)
        q = quantize_act_int8(normed_pre)
        from gbtrain_torch.model import act_fake_quant

        z = exact_hard_preact(lin, act_fake_quant(normed_pre), q.float())
        w = ternarize_hard_i32(lin.weight, lin.threshold)
        zi = (q.long().unsqueeze(1) * w.long().unsqueeze(0)).sum(-1)
        self.assertGreater(int((zi == 0).sum()), 100)
        k = sign_ste(z)
        self.assertTrue(bool((k == torch.where(zi >= 0, 1.0, -1.0)).all()))
        # row-batch invariance: the same rows give identical z in any batch shape
        z1 = torch.cat([exact_hard_preact(lin, act_fake_quant(normed_pre[i : i + 1]), q[i : i + 1].float())
                        for i in range(0, 4096, 97)])
        self.assertEqual(maxdiff(z1, z[::97]), 0.0)

    def test_kq_share_shrinks_projections(self):
        blk = VSAStateBlock(32, StateSpec(kind="a1c", slots=48, kq_share=3, n_read_heads=2, bypass=True))
        self.assertEqual(tuple(blk.key.weight.shape), (16, 32))
        self.assertEqual(tuple(blk.query.weight.shape), (32, 32))
        self.assertEqual(tuple(blk.state_out.weight.shape), (32, 48 * 3))
        x = torch.randn(2, 11, 32)
        h = blk.init_state(2, "cpu")
        yp, hp = blk.forward_sequence(x, h)
        ys, hs = blk.forward_sequence_sequential(x, h)
        self.assertLess(maxdiff(yp, ys), 1e-5)
        self.assertLess(maxdiff(hp, hs), 1e-5)


# =============================================================================
class TestModels(unittest.TestCase):
    """Per-variant model checks in float and Hard QAT (weights + acts)."""

    B, T = 3, 48

    def _ids(self, seed=0, B=None, T=None):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, 61, (B or self.B, T or self.T), generator=g)

    def _variants(self):
        for preset in TEST_PRESETS:
            for n_exp in (1, 4) if preset in ("a1c", "a2", "mt4_L2") else (1,):
                for hard in (False, True):
                    yield preset, n_exp, hard

    def _model(self, preset, n_exp, hard):
        m = small_model(preset, n_experts=n_exp).to(TEST_DEVICE)
        if hard:
            to_hard(m)
        m.eval()
        # seed A2 thresholds deterministically on a warmup batch
        with torch.no_grad():
            m(self._ids(99).to(TEST_DEVICE), m.init_state(self.B))
        return m

    def test_parallel_vs_sequential_parity(self):
        for preset, n_exp, hard in self._variants():
            with self.subTest(preset=preset, n_experts=n_exp, hard=hard):
                m = self._model(preset, n_exp, hard)
                ids = self._ids(1).to(TEST_DEVICE)
                h0 = m.init_state(self.B)
                # non-zero carried state
                with torch.no_grad():
                    _, h0, _ = m(self._ids(2).to(TEST_DEVICE), h0)
                    lp, hp, ap = m(ids, h0)
                    lt, ht, _ = m._forward_per_token(ids, h0)  # T=1 loop
                    m.scan_mode = "sequential"
                    ls, hs, _ = m(ids, h0)
                    m.scan_mode = "parallel"
                self.assertLess(maxdiff(lp, lt), 1e-4)
                self.assertLess(maxdiff(lp, ls), 1e-4)
                for a, b, c in zip(hp, ht, hs):
                    self.assertLess(maxdiff(a, b), 1e-4)
                    self.assertLess(maxdiff(a, c), 1e-4)
                self.assertTrue(torch.isfinite(lp).all())

    def test_causality_no_future_leakage(self):
        for preset, n_exp, hard in self._variants():
            with self.subTest(preset=preset, n_experts=n_exp, hard=hard):
                m = self._model(preset, n_exp, hard)
                ids = self._ids(3).to(TEST_DEVICE)
                h0 = m.init_state(self.B)
                with torch.no_grad():
                    base, _, _ = m(ids, h0)
                    for t in (0, 7, 31, self.T - 1):
                        ids2 = ids.clone()
                        ids2[:, t:] = (ids2[:, t:] + 17 + t) % 61
                        pert, _, _ = m(ids2, h0)
                        self.assertLess(maxdiff(base[:, :t], pert[:, :t]) if t else 0.0, 1e-5)
                        self.assertGreater(maxdiff(base[:, t:], pert[:, t:]), 0.0)

    def test_gradient_leakage_free(self):
        """d logits[:, t] / d embed[:, t'] == 0 for t' > t (autograd causality)."""
        for preset in ("a1a", "a1b", "a1c", "a2", "a2p", "a1c_L2s"):
            for hard in (False, True):
                with self.subTest(preset=preset, hard=hard):
                    m = self._model(preset, 1, hard)
                    m.train()
                    for sb in m.state_blocks:  # freeze threshold for a clean check
                        sb.eval()
                    ids = self._ids(4, B=2, T=20).to(TEST_DEVICE)
                    t = 9
                    emb = F.embedding(ids, m.embedding)
                    emb.retain_grad()
                    # run the model body on a pre-embedded input
                    logits = self._forward_from_embed(m, emb)
                    logits[:, t].sum().backward()
                    g = emb.grad.abs().sum(dim=(0, 2))
                    self.assertEqual(float(g[t + 1 :].sum()), 0.0)
                    self.assertGreater(float(g[: t + 1].sum()), 0.0)

    @staticmethod
    def _forward_from_embed(m, x):
        st = m.init_state(x.shape[0])
        for p in range(m.cfg.base.n_blocks + 1):
            for i in m._at.get(p, ()):
                x, _ = m.state_blocks[i].forward_sequence(x, st[i])
            if p < m.cfg.base.n_blocks:
                x, _ = m.blocks[p](x)
        from gbtrain_torch.model import rms_norm_clip

        return F.linear(rms_norm_clip(x), m.embedding)

    def test_state_carry_windows(self):
        """Two carried windows == one long window."""
        for preset in ("a1a", "a1b", "a1c", "a2", "a2p", "a2_L3"):
            for hard in (False, True):
                with self.subTest(preset=preset, hard=hard):
                    m = self._model(preset, 1, hard)
                    ids = self._ids(5).to(TEST_DEVICE)
                    h0 = m.init_state(self.B)
                    with torch.no_grad():
                        full, hf, _ = m(ids, h0)
                        l1, h1, _ = m(ids[:, :19], h0)
                        l2, h2, _ = m(ids[:, 19:], h1)
                    self.assertLess(maxdiff(full, torch.cat([l1, l2], 1)), 1e-4)
                    for a, b in zip(hf, h2):
                        self.assertLess(maxdiff(a, b), 1e-4)

    def test_gradients_nonzero(self):
        for preset, n_exp, hard in self._variants():
            with self.subTest(preset=preset, n_experts=n_exp, hard=hard):
                m = self._model(preset, n_exp, hard)
                m.train()
                ids = self._ids(6).to(TEST_DEVICE)
                tgt = self._ids(7).to(TEST_DEVICE)
                h0 = m.init_state(self.B)
                with torch.no_grad():
                    _, h0, _ = m(self._ids(8).to(TEST_DEVICE), h0)
                logits, _, aux = m(ids, h0)
                loss = F.cross_entropy(logits.reshape(-1, 61), tgt.reshape(-1)) + aux
                loss.backward()
                named = {"embedding": m.embedding}
                for i, sb in enumerate(m.state_blocks):
                    named[f"s{i}.state_in"] = sb.state_in.weight
                    named[f"s{i}.state_out"] = sb.state_out.weight
                    if sb.key_type is not None:
                        named[f"s{i}.W_k"] = sb.key.weight
                    if hasattr(sb, "query"):
                        named[f"s{i}.W_q"] = sb.query.weight
                    if hard:
                        named[f"s{i}.state_in.scale"] = sb.state_in.scale
                for name, p in named.items():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(bool(torch.isfinite(p.grad).all()), name)
                    self.assertGreater(float(p.grad.abs().sum()), 0.0, name)
                # every trainable parameter that participates gets a finite gradient
                for n, p in m.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(bool(torch.isfinite(p.grad).all()), n)

    def test_mt4_matches_gbmodel_exactly(self):
        for n_exp in (1, 4):
            for hard in (False, True):
                with self.subTest(n_experts=n_exp, hard=hard):
                    torch.manual_seed(0)
                    cfg = ModelConfig(
                        d_model=32, d_ff=48, n_blocks=4, state_slots=48, n_experts=n_exp,
                        vocab=61, router_type="ternary_norm",
                    )
                    ref = GBModel(cfg).to(TEST_DEVICE)
                    m = small_model("mt4", n_experts=n_exp).to(TEST_DEVICE)
                    sd = {}
                    for k, v in ref.state_dict().items():
                        sd[k.replace("state_block.", "state_blocks.0.")] = v
                    missing, unexpected = m.load_state_dict(sd, strict=False)
                    self.assertEqual(unexpected, [])
                    self.assertEqual(missing, [])
                    if hard:
                        to_hard(ref)
                        to_hard(m)
                    ids = self._ids(9).to(TEST_DEVICE)
                    with torch.no_grad():
                        lr_, hr, ar = ref(ids, ref.init_state(self.B))
                        lm, hm, am = m(ids, m.init_state(self.B))
                    self.assertEqual(maxdiff(lr_, lm), 0.0)
                    self.assertEqual(maxdiff(hr, hm[0]), 0.0)
                    self.assertEqual(maxdiff(ar, am), 0.0)

    def test_state_tuple_contract(self):
        m = small_model("a1c_L2s")
        st = m.init_state(2)
        self.assertIsInstance(st, StateTuple)
        self.assertEqual([tuple(h.shape) for h in st], [(2, 32), (2, 32)])
        _, st2, _ = m(self._ids(0, B=2, T=5), st)
        d = st2.detach()
        self.assertIsInstance(d, StateTuple)
        self.assertTrue(all(not h.requires_grad for h in d))
        # bench_eval.detach_state rebuilds via type(state)(generator)
        self.assertIsInstance(type(st2)(h.detach() for h in st2), StateTuple)
        self.assertGreater(m.count_parameters(), 0)
        cfg2 = MultiStateConfig.from_dict(json.loads(json.dumps(m.cfg.to_dict())))
        self.assertEqual(cfg2.to_dict(), m.cfg.to_dict())

    def test_decay_rates_option(self):
        from gbtrain_torch.model import MT4_DECAY_RAWS, build_decay

        # default stays bit-identical to the MT4 builder
        self.assertEqual(StateSpec().decay_raws, tuple(MT4_DECAY_RAWS))
        blk = VSAStateBlock(32, StateSpec(slots=48))
        self.assertEqual(maxdiff(blk.decay, torch.from_numpy(build_decay(48))), 0.0)
        for alias, kind in (("ext_decay", "mt4"), ("a2_ext", "a2")):
            (spec,) = preset_states(alias)
            self.assertEqual(spec.kind, kind)
            self.assertEqual(spec.decay_raws, (128, 224, 248, 252))
            self.assertEqual(spec.decay_rates, EXT_DECAY_RATES)
            blk = VSAStateBlock(32, StateSpec.from_dict(spec.to_dict() | {"slots": 48}))
            self.assertEqual(blk.decay.tolist(), [r for r in EXT_DECAY_RATES for _ in range(12)])
            half = math.log(0.5) / math.log(EXT_DECAY_RATES[-1])
            self.assertAlmostEqual(half, 44.01, places=2)
        with self.assertRaises(ValueError):
            StateSpec(decay_rates=(0.5, 0.75, 0.875, 0.95))  # not exact Q8.8
        with self.assertRaises(ValueError):
            StateSpec(decay_rates=(0.5, 0.75, 0.875))
        # ext config JSON round-trips
        m = small_model("a2_ext")
        cfg2 = MultiStateConfig.from_dict(json.loads(json.dumps(m.cfg.to_dict())))
        self.assertEqual(cfg2.states[0].decay_rates, EXT_DECAY_RATES)

    def test_positions(self):
        m = small_model("a2_L3")
        self.assertEqual(sorted(m._at), [0, 2, 4])
        self.assertEqual(m.cfg.total_state_slots, 72)
        with self.assertRaises(ValueError):
            MultiStateConfig(base=base_config(n_blocks=2), states=(StateSpec(position=3),))


# =============================================================================
def run_tests(device: str, verbosity: int = 2) -> bool:
    global TEST_DEVICE
    TEST_DEVICE = device
    torch.set_default_device(None)
    if device != "cpu":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    if device == "cpu":
        suite.addTests(loader.loadTestsFromTestCase(TestPrimitives))
        suite.addTests(loader.loadTestsFromTestCase(TestBlocks))
    suite.addTests(loader.loadTestsFromTestCase(TestModels))
    if device != "cpu":
        # default device for init_state(B) without explicit device -> embedding.device
        pass
    res = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return res.wasSuccessful()


# =============================================================================
def bench(presets, B=64, T=256, steps=5, warmup=2, n_experts=1, vocab=1024, device="cuda"):
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for preset in presets:
        for hard in (False, True):
            torch.manual_seed(0)
            m = MultiStateGBModel(
                MultiStateConfig(
                    base=base_config(vocab=vocab, n_experts=n_experts),
                    states=preset_states(preset),
                )
            ).to(dev)
            if hard:
                to_hard(m)
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            ids = torch.randint(0, vocab, (B, T), device=dev)
            tgt = torch.randint(0, vocab, (B, T), device=dev)
            h = m.init_state(B, dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            losses = []
            for i in range(warmup + steps):
                if i == warmup:
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t0 = time.time()
                opt.zero_grad(set_to_none=True)
                logits, hn, aux = m(ids, h)
                loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1)) + aux
                loss.backward()
                opt.step()
                h = hn.detach()
                losses.append(float(loss.detach()))
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = (time.time() - t0) / steps
            mem = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
            row = {
                "preset": preset,
                "hard": hard,
                "params": m.count_parameters(),
                "state_slots": m.cfg.total_state_slots,
                "step_ms": dt * 1e3,
                "tok_per_s": B * T / dt,
                "peak_mem_mib": mem,
                "loss_first": losses[0],
                "loss_last": losses[-1],
                "finite": all(math.isfinite(x) for x in losses),
            }
            rows.append(row)
            print(
                f"[bench] {preset:12s} hard={int(hard)}  params={row['params']:>9,}  "
                f"S={row['state_slots']:4d}  {row['step_ms']:7.1f} ms/step  "
                f"{row['tok_per_s']:>10,.0f} tok/s  mem={mem:7.0f}MiB  "
                f"loss {losses[0]:.3f}->{losses[-1]:.3f}",
                flush=True,
            )
            del m, opt
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return rows


# =============================================================================
def build_full(preset: str, n_experts: int = 1, **base_kw) -> MultiStateGBModel:
    """Full-size Track A model: d192 / d_ff 384 / 6 blocks / vocab 1024 by default."""
    return MultiStateGBModel(
        MultiStateConfig(
            base=base_config(vocab=1024, n_experts=n_experts, **base_kw),
            states=preset_states(preset),
        )
    )


def run_name(preset: str, n_experts: int = 1) -> str:
    tag = preset.replace("+", "-")
    return f"vsa_{tag}" + ("" if n_experts == 1 else f"_e{n_experts}") + "_3k"


def train(args) -> None:
    """Distilled Off->Hard QAT 3000-step run through ``harness.run_experiment``
    (writes ``runs/vsa_<preset>_3k.json``; harness holds ``/tmp/gbllm_gpu.lock``)."""
    import harness

    for preset in [p for p in args.preset.split(",") if p]:
        torch.manual_seed(args.seed)
        model = build_full(preset, n_experts=args.n_experts)
        meta = {
            "kind": "MultiStateGBModel",
            "track": "A",
            "preset": preset,
            "state_slots_total": model.cfg.total_state_slots,
            **model.cfg.to_dict(),
        }
        name = run_name(preset, args.n_experts) if not args.name else args.name
        print(f"[vsa] {name}: params={model.count_parameters():,} slots={model.cfg.total_state_slots}",
              flush=True)
        res = harness.run_experiment(
            name, model, meta, steps=args.steps, seed=args.seed, save_ckpt=args.save_ckpt,
            use_lock=not args.no_lock, device=args.device,
        )
        stats = {k: float(v) for k, v in model.last_stats.items()}
        if stats:
            print(f"[vsa] {name} block stats: {stats}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-device", default="cpu", help="cpu | cuda | both")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--presets", default=",".join(BENCH_PRESETS))
    ap.add_argument("--bench-experts", type=int, default=1)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--preset", default="a1c", help="comma-separated presets (run sequentially)")
    ap.add_argument("--name", default=None, help="override run name (single preset)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-experts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args(argv)

    ok = True
    if args.test:
        devs = ["cpu", "cuda"] if args.test_device == "both" else [args.test_device]
        for d in devs:
            print(f"===== unit tests on {d} =====", flush=True)
            with gpu_lock(d == "cuda" and not args.no_lock):
                ok = run_tests(d) and ok
    if args.bench:
        presets = [p for p in args.presets.split(",") if p]
        with gpu_lock(args.device == "cuda" and not args.no_lock):
            rows = bench(presets, n_experts=args.bench_experts, device=args.device)
        outp = HERE / "runs" / "vsa_bench.json"
        outp.write_text(json.dumps(rows, indent=2))
        print(f"[bench] wrote {outp}")
    if args.train:
        train(args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
