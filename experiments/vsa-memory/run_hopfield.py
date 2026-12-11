"""Track B driver: unit tests (``--test``) and 3000-step dense ablations.

Usage (from repo root)::

    PYTHONPATH=training:experiments/vsa-memory \\
        python experiments/vsa-memory/run_hopfield.py --test
    PYTHONPATH=training:experiments/vsa-memory \\
        python experiments/vsa-memory/run_hopfield.py --run [--only NAME ...] [--steps 3000]

Ablation results land in ``experiments/vsa-memory/runs/hopfield_<name>.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from gbtrain_torch.model import ModelConfig, ternarize_hard_i32
from hopfield_mem import (
    POPCOUNT_LUT,
    BinaryHopfieldMemory,
    GBHopfieldRef,
    HopfieldConfig,
    HopfieldGBModel,
    build_exp_lut,
    empty_cache,
    gb_sign_bits,
    hopfield_budget,
    pack_bits,
)

RUNS_DIR = Path(__file__).resolve().parent / "runs"
TINY = dict(d_model=64, d_ff=128, n_blocks=3, state_slots=32, vocab=97)


# =============================================================================
# test helpers
# =============================================================================
class Results:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    @property
    def n_fail(self) -> int:
        return sum(1 for _, ok, _ in self.rows if not ok)


def _harden(mod: torch.nn.Module) -> None:
    """TWN-calibrate every TernaryLinear in ``mod`` and switch to Hard QAT."""
    for sub in mod.modules():
        if hasattr(sub, "calibrate") and hasattr(sub, "scale"):
            sub.calibrate(0.7)
    if hasattr(mod, "calibrate_ternary_scales"):
        mod.calibrate_ternary_scales(0.7)
    mod.set_qat(True, True)


def _layer(hc: HopfieldConfig, mode: str, d_model: int = 64, seed: int = 0) -> BinaryHopfieldMemory:
    torch.manual_seed(seed)
    m = BinaryHopfieldMemory(d_model, hc)
    with torch.no_grad():  # non-trivial recency / beta so they matter
        if m.read.recency_bias is not None:
            m.read.recency_bias.copy_(torch.randn_like(m.read.recency_bias) * 1.5)
        m.read.log_beta.add_(torch.randn_like(m.read.log_beta) * 0.3)
    if mode == "hard":
        _harden(m)
    return m


def _hc(**kw) -> HopfieldConfig:
    base = dict(cache_len=8, key_bits=32, val_dim=16, n_heads=1)
    base.update(kw)
    return HopfieldConfig(**base)


def _run_chunks(layer, x, chunks, cache):
    outs, dbgs = [], []
    t0 = 0
    for c in chunks:
        dbg: dict = {}
        y, cache, _ = layer(x[:, t0 : t0 + c], cache, dbg)
        outs.append(y)
        dbgs.append(dbg)
        t0 += c
    return torch.cat(outs, 1), cache, dbgs


# =============================================================================
# tests
# =============================================================================
def test_popcount_identity(R: Results) -> None:
    g = np.random.default_rng(0)
    ok = True
    for d in (8, 24, 32, 48, 192):
        q = np.where(g.random((200, d)) < 0.5, -1, 1)
        k = np.where(g.random((200, d)) < 0.5, -1, 1)
        dot = (q * k).sum(-1)
        x = np.bitwise_xor(pack_bits(q), pack_bits(k))
        pc = POPCOUNT_LUT[x].astype(np.int32).sum(-1)
        ok &= bool(np.array_equal(dot, d - 2 * pc))
    R.check("popcount XOR identity s = d - 2*popcount(q^k)", ok)


def test_exp_lut(R: Results) -> None:
    for U in (16, 32):
        lut = build_exp_lut(U)
        ok = lut.dtype == np.uint8 and lut.shape == (256,) and lut[0] == 255
        ok &= bool(np.all(np.diff(lut.astype(int)) <= 0))
        ok &= abs(int(lut[U]) - round(255 / np.e)) <= 1
        R.check(f"exp LUT U={U} (256 B, LUT[0]=255, monotone, LUT[U]~255/e)", ok, f"LUT[255]={lut[255]}")


def test_budget(R: Results) -> None:
    b = hopfield_budget(HopfieldConfig())
    R.check("default 64x(24B key+48B val)=4608 B fits 4864 B bank-0 tail",
            b["cache_bytes"] == 4608 and b["fits_bank0_tail"], json.dumps(b))
    same = all(
        hopfield_budget(HopfieldConfig(n_heads=h))["cache_bytes"] == 4608
        and hopfield_budget(HopfieldConfig(n_heads=h))["xor_popcount_byte_ops_per_read"] == 64 * 24
        for h in (1, 4, 6, 8)
    )
    R.check("heads 1/4/6/8 -> same SRAM bytes and 24 XOR+popcount ops/slot", same)
    b128 = hopfield_budget(HopfieldConfig(cache_len=128))
    R.check("cache_len=128 -> 9216 B (needs 2-bank 16 KiB SRAM)",
            b128["cache_bytes"] == 9216 and not b128["fits_bank0_tail"] and b128["fits_banks"] == 2)
    bad = 0
    for kw in (dict(n_heads=5), dict(key_bits=36, n_heads=1), dict(retrieval="nope")):
        try:
            HopfieldConfig(**kw)
        except ValueError:
            bad += 1
    R.check("invalid configs rejected", bad == 3)


LAYER_GRID = [
    # (label, hc kwargs)
    ("h1_sm_self", dict(n_heads=1, retrieval="softmax_lut", include_self=True)),
    ("h4_sm_self", dict(n_heads=4, retrieval="softmax_lut", include_self=True)),
    ("h2_sm_past", dict(n_heads=2, retrieval="softmax_lut", include_self=False)),
    ("h1_topk4_self", dict(n_heads=1, retrieval="topk_int", topk=4, include_self=True)),
    ("h4_topk2_past", dict(n_heads=4, retrieval="topk_int", topk=2, include_self=False)),
    ("h2_sm_norb", dict(n_heads=2, retrieval="softmax_lut", use_recency_bias=False)),
]


def test_layer_seq_vs_step(R: Results) -> None:
    """Exact parity: one [B,T,D] call vs T=1 ring-buffer calls; fresh, partial, mid-stream."""
    B, D = 3, 64
    for (label, kw), mode in itertools.product(LAYER_GRID, ("float", "binary_float", "hard")):
        if mode == "binary_float":
            kw = dict(kw, always_binary_kq=True)
        hc = _hc(**kw)
        layer = _layer(hc, "hard" if mode == "hard" else "float", D)
        g = torch.Generator().manual_seed(1)
        x = torch.randn(B, 40, D, generator=g) * 2.0
        worst = 0.0
        exact_int = True
        for warm in (0, 5, 20):  # fresh, partial (valid<L), mid-stream (valid=L)
            cache = empty_cache(B, hc, "cpu")
            if warm:
                _, cache, _ = layer(x[:, :warm], cache)
            T = 12
            xs = x[:, warm : warm + T]
            y_seq, c_seq, d_seq = _run_chunks(layer, xs, [T], cache)
            y_stp, c_stp, d_stp = _run_chunks(layer, xs, [1] * T, cache)
            worst = max(worst, float((y_seq - y_stp).abs().max()))
            for a, b in zip(c_seq, c_stp):
                worst = max(worst, float((a.float() - b.float()).abs().max()))
            if mode == "hard":
                r_seq = d_seq[0]["r_int"]
                r_stp = torch.cat([d["r_int"] for d in d_stp], 1)
                exact_int &= bool(torch.equal(r_seq, r_stp))
        tol = 1e-5
        R.check(f"layer seq==step [{mode:12s}] {label}", worst <= tol and exact_int,
                f"max|diff|={worst:.2e} int_exact={exact_int}")


def test_hard_value_contract(R: Results) -> None:
    """Hard QAT forward values are exact hardware values (no STE ulp drift)."""
    from gbtrain_torch.model import act_fake_quant

    hc = HopfieldConfig(n_heads=4)
    layer = _layer(hc, "hard", 192, seed=2)
    x = torch.randn(4, 100, 192, generator=torch.Generator().manual_seed(2)) * 2
    dbg: dict = {}
    layer(x, empty_cache(4, hc, "cpu"), dbg)
    k, q, v = dbg["k"], dbg["q"], dbg["v"]
    pm1 = bool(((k == 1) | (k == -1)).all() and ((q == 1) | (q == -1)).all())
    v_int = torch.round(v * (127 / 8))
    on_grid = bool((v_int * (8 / 127) == v).all() and (v_int.abs() <= 127).all())
    with torch.no_grad():
        from hopfield_mem import _norm_inputs

        normed, _ = _norm_inputs(x, True, True)
        v_float = act_fake_quant(layer.W_v(normed))
    lsb = (v - v_float).abs() * (127 / 8)
    R.check("hard keys/queries exactly +-1; values exactly on Int8 grid", pm1 and on_grid)
    R.check("exact int v path == float fake-quant v (<=1 LSB, exact-.5 ties only)",
            float(lsb.max()) <= 1.0 + 1e-4 and float((lsb > 0.5).float().mean()) < 0.01,
            f"max {float(lsb.max()):.3f} LSB, frac differing {float((lsb > 0.5).float().mean()):.5f}")


def test_layer_causality(R: Results) -> None:
    B, D, T = 2, 64, 24
    for (label, kw), mode in itertools.product(LAYER_GRID[:4], ("float", "hard")):
        hc = _hc(**kw)
        layer = _layer(hc, mode, D)
        x = torch.randn(B, T, D, generator=torch.Generator().manual_seed(3)) * 2
        base, _, _ = layer(x, empty_cache(B, hc, "cpu"))
        leak = 0.0
        for t in range(T - 1):
            x2 = x.clone()
            x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :]) * 3
            y2, _, _ = layer(x2, empty_cache(B, hc, "cpu"))
            leak = max(leak, float((y2[:, : t + 1] - base[:, : t + 1]).abs().max()))
        R.check(f"layer strict causality [{mode}] {label}", leak == 0.0, f"max leak={leak:.1e}")
    # window: token t must not see tokens older than L (include_self) / L (strictly past)
    for inc in (True, False):
        hc = _hc(include_self=inc)
        layer = _layer(hc, "hard", D)
        x = torch.randn(B, T, D, generator=torch.Generator().manual_seed(4)) * 2
        base, _, _ = layer(x, empty_cache(B, hc, "cpu"))
        L = hc.cache_len
        t_probe = 20
        oldest_visible = t_probe - L + 1 if inc else t_probe - L
        x2 = x.clone()
        x2[:, : oldest_visible] = torch.randn_like(x2[:, :oldest_visible]) * 3
        y2, _, _ = layer(x2, empty_cache(B, hc, "cpu"))
        d_out = float((y2[:, t_probe] - base[:, t_probe]).abs().max())
        x3 = x.clone()
        x3[:, oldest_visible] = torch.randn_like(x3[:, oldest_visible]) * 3
        y3, _, _ = layer(x3, empty_cache(B, hc, "cpu"))
        d_in = float((y3[:, t_probe] - base[:, t_probe]).abs().max())
        R.check(f"sliding window bound L={L} include_self={inc}", d_out == 0.0 and d_in > 0.0,
                f"beyond-window effect={d_out:.1e} oldest-in-window effect={d_in:.2e}")


def _ref_check(hc: HopfieldConfig, chunks: list[int], B: int = 2, D: int = 64, seed: int = 0,
               with_reader: bool = False, device: str = "cpu") -> tuple[bool, str]:
    """Torch Hard-QAT layer vs explicit bit-packed NumPy GB ring-buffer reference."""
    layer = _layer(hc, "hard", D, seed)
    reader = None
    if with_reader:
        from hopfield_mem import SharedKVReader

        torch.manual_seed(seed + 7)
        reader = SharedKVReader(D, hc)
        with torch.no_grad():
            if reader.read.recency_bias is not None:
                reader.read.recency_bias.copy_(torch.randn_like(reader.read.recency_bias))
        _harden(reader)
        reader.to(device)
    layer.to(device)
    T = sum(chunks)
    x = (torch.randn(B, T, D, generator=torch.Generator().manual_seed(seed + 11)) * 2).to(device)
    x_r = (torch.randn(B, T, D, generator=torch.Generator().manual_seed(seed + 12)) * 2).to(device)
    cache = empty_cache(B, hc, device)
    r_t, r2_t, qi_t, qi2_t, v_t, k_t = [], [], [], [], [], []
    t0 = 0
    with torch.no_grad():
        for c in chunks:
            dbg: dict = {}
            _, cache, ctx = layer(x[:, t0 : t0 + c], cache, dbg)
            r_t.append(dbg["r_int"].reshape(B, c, -1))
            qi_t.append(dbg["q_i32"])
            v_t.append(dbg["v"])
            k_t.append(dbg["k"])
            if reader is not None:
                d2: dict = {}
                reader(x_r[:, t0 : t0 + c], ctx, d2)
                r2_t.append(d2["r_int"].reshape(B, c, -1))
                qi2_t.append(d2["q_i32"])
            t0 += c
    r_t = torch.cat(r_t, 1).cpu().numpy()
    qi = torch.cat(qi_t, 1).cpu().numpy()
    v_int = np.round(torch.cat(v_t, 1).cpu().numpy() * 127 / 8).astype(np.int8)
    k_sign = torch.cat(k_t, 1).cpu().numpy()

    def tern(lin):
        return ternarize_hard_i32(lin.weight.detach(), lin.threshold.detach()).cpu().numpy()

    wk, wq = tern(layer.W_k), tern(layer.read.W_q)
    m1, rb1 = layer.read.int_tables()
    k_bits = gb_sign_bits(qi.reshape(-1, D), wk).reshape(B, T, -1)
    q_bits = gb_sign_bits(qi.reshape(-1, D), wq).reshape(B, T, -1)
    key_ok = np.array_equal(k_bits, pack_bits(k_sign))
    if reader is not None:
        qi2 = torch.cat(qi2_t, 1).cpu().numpy()
        q2_bits = gb_sign_bits(qi2.reshape(-1, D), tern(reader.read.W_q)).reshape(B, T, -1)
        m2, rb2 = reader.read.int_tables()
        r2_t = torch.cat(r2_t, 1).cpu().numpy()
    mism = 0
    mism2 = 0
    for b in range(B):
        ref = GBHopfieldRef(hc)
        for t in range(T):
            ref.begin(k_bits[b, t], v_int[b, t])
            r = ref.read(q_bits[b, t], m1, rb1)
            mism += int(not np.array_equal(r, r_t[b, t]))
            if reader is not None:
                r2 = ref.read(q2_bits[b, t], m2, rb2)
                mism2 += int(not np.array_equal(r2, r2_t[b, t]))
            ref.end()
    ok = key_ok and mism == 0 and mism2 == 0
    nz = float(np.mean(r_t != 0))
    return ok, f"key_bits_exact={key_ok} mismatches={mism}/{B * T} reader_mism={mism2} nonzero_frac={nz:.2f} m={m1.tolist()}"


def test_gb_reference(R: Results) -> None:
    chunks = [5, 1, 13, 7, 1, 1, 20]  # crosses many BPTT/ring boundaries (L=8)
    for label, kw in LAYER_GRID:
        hc = _hc(**kw)
        ok, det = _ref_check(hc, chunks)
        R.check(f"GB int reference parity {label}", ok, det)
    for label, kw in (("shared-KV reader sm self", dict(n_heads=2)),
                      ("shared-KV reader topk past", dict(n_heads=2, retrieval="topk_int", topk=3,
                                                          include_self=False))):
        ok, det = _ref_check(_hc(**kw), chunks, with_reader=True)
        R.check(f"GB int reference parity {label}", ok, det)
    # full Game Boy geometry: L=64, 192-bit keys, 48 Int8 values; 1/4/6/8 heads
    for H, retr in ((1, "softmax_lut"), (4, "softmax_lut"), (6, "topk_int"), (8, "softmax_lut"),
                    (4, "topk_int")):
        hc = HopfieldConfig(n_heads=H, retrieval=retr, topk=8 if retr == "topk_int" else 4)
        ok, det = _ref_check(hc, [70, 1, 33, 30], B=2, D=192, seed=H)
        R.check(f"GB int reference parity L=64/192b/48v H={H} {retr}", ok, det)
    # cache_len=128 two-bank variant
    hc = HopfieldConfig(cache_len=128, n_heads=4)
    ok, det = _ref_check(hc, [100, 60, 1, 50], B=1, D=192, seed=9)
    R.check("GB int reference parity L=128 H=4 (2-bank SRAM)", ok, det)


def test_gradients(R: Results) -> None:
    for mode, (label, kw) in itertools.product(("float", "hard"), [LAYER_GRID[1], LAYER_GRID[3]]):
        cfg = ModelConfig(**TINY)
        hc = _hc(**kw, hopfield_after_blocks=(0,), shared_kv_read_after_blocks=(2,))
        torch.manual_seed(0)
        m = HopfieldGBModel(cfg, hc)
        if mode == "hard":
            _harden(m)
        ids = torch.randint(0, cfg.vocab, (2, 24))
        st = m.init_state(2)
        _, st, _ = m(ids[:, :10], st)  # non-empty carried cache
        logits, _, _ = m(ids[:, 10:], st.detach() if hasattr(st, "detach") else st)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab), ids[:, 10:].reshape(-1))
        loss.backward()
        w, r = m.writers["0"], m.readers["2"]
        named = {
            "W_q": w.read.W_q.weight, "W_k": w.W_k.weight, "W_v": w.W_v.weight, "W_o": w.read.W_o.weight,
            "beta": w.read.log_beta, "recency_bias": w.read.recency_bias,
            "reader.W_q": r.read.W_q.weight, "reader.W_o": r.read.W_o.weight,
            "reader.beta": r.read.log_beta, "reader.recency_bias": r.read.recency_bias,
        }
        bad = [n for n, p in named.items() if p.grad is None or not torch.isfinite(p.grad).all()
               or float(p.grad.abs().sum()) == 0.0]
        R.check(f"non-zero finite grads [{mode}] {label}", not bad,
                "missing: " + ",".join(bad) if bad else "W_q,W_k,W_v,W_o,beta,recency (+reader)")


MODEL_GRID = [
    ("after0+state", dict(hopfield_after_blocks=(0,))),
    ("after-1 no-state", dict(hopfield_after_blocks=(-1,), use_state_block=False)),
    ("after1 dual-read2 no-state", dict(hopfield_after_blocks=(1,), shared_kv_read_after_blocks=(1, 2),
                                         use_state_block=False)),
    ("after1 dual-read2 +state topk", dict(hopfield_after_blocks=(1,), shared_kv_read_after_blocks=(2,),
                                            retrieval="topk_int", n_heads=4)),
]


def test_model_parity_and_causality(R: Results) -> None:
    import harness

    for (label, kw), mode in itertools.product(MODEL_GRID, ("float", "hard")):
        cfg = ModelConfig(**TINY)
        hc = _hc(**{"n_heads": 2, **kw})
        torch.manual_seed(0)
        m = HopfieldGBModel(cfg, hc).eval()
        if mode == "hard":
            _harden(m)
        ids = torch.randint(0, cfg.vocab, (2, 40), generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            worst = 0.0
            for warm in (0, 4, 20):
                st = m.init_state(2)
                if warm:
                    _, st, _ = m(ids[:, :warm], st)
                seq, _, _ = m(ids[:, warm:], st)
                stp, _, _ = m.forward_stepwise(ids[:, warm:], st)
                worst = max(worst, float((seq - stp).abs().max()))
        # The LinearStateBlock's parallel prefix scan is float-reassociated vs the
        # sequential T=1 recurrence (~1e-6); without it parity must be bit-exact.
        tol = 0.0 if not hc.use_state_block else 1e-3
        R.check(f"model seq==step [{mode}] {label}", worst <= tol, f"max|diff|={worst:.2e} tol={tol}")
        v = harness.verify_causality_and_parity(m, vocab=cfg.vocab, device="cpu", hard_qat=(mode == "hard"),
                                                seq_len=24)
        R.check(f"harness.verify causality+parity [{mode}] {label}", v["ok"],
                f"leak={v['max_future_leak']:.1e} parity={v['parity_max_diff']:.1e}")


def run_tests() -> int:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    R = Results()
    t0 = time.time()
    for fn in (test_popcount_identity, test_exp_lut, test_budget, test_layer_seq_vs_step,
               test_hard_value_contract, test_layer_causality, test_gb_reference, test_gradients, test_model_parity_and_causality):
        print(f"== {fn.__name__}", flush=True)
        try:
            with torch.random.fork_rng():
                fn(R)
        except Exception:
            traceback.print_exc()
            R.check(fn.__name__, False, "EXCEPTION")
    print(f"\n{len(R.rows) - R.n_fail}/{len(R.rows)} checks passed in {time.time() - t0:.1f}s", flush=True)
    return R.n_fail


def cuda_check() -> int:
    """CUDA hard-path bit parity vs CPU (CPU is proven == GB reference) + throughput."""
    from bench_eval import gpu_lock

    R = Results()
    with gpu_lock(True):
        dev = "cuda"
        # (1) CUDA hard path vs explicit GB integer reference, fed CUDA's own Int8
        #     activations / values (CPU vs CUDA float GEMMs may legitimately round an
        #     Int8 boundary differently, so CPU==CUDA is NOT the contract).
        for H, retr in ((1, "softmax_lut"), (4, "softmax_lut"), (4, "topk_int"), (8, "softmax_lut")):
            hc = HopfieldConfig(n_heads=H, retrieval=retr, topk=4)
            ok, det = _ref_check(hc, [70, 1, 33, 30], B=2, D=192, seed=H, with_reader=True, device=dev)
            R.check(f"CUDA GB int reference parity (writer+shared-KV reader) H={H} {retr}", ok, det)
        # (2) CUDA seq vs T=1 stepping across a BPTT boundary (same device)
        for H, retr in ((1, "softmax_lut"), (4, "topk_int")):
            hc = HopfieldConfig(n_heads=H, retrieval=retr)
            layer = _layer(hc, "hard", 192, seed=H).to(dev)
            B = 8
            x = (torch.randn(B, 300, 192, generator=torch.Generator().manual_seed(H)) * 2).to(dev)
            with torch.no_grad():
                _, _, d_seq = _run_chunks(layer, x, [256, 44], empty_cache(B, hc, dev))
                _, c_mid, _ = _run_chunks(layer, x[:, :256], [256], empty_cache(B, hc, dev))
                _, _, d_stp = _run_chunks(layer, x[:, 256:], [1] * 44, c_mid)
            stp = torch.cat([d["r_int"] for d in d_stp], 1)
            frac = float((stp != d_seq[1]["r_int"]).any(-1).float().mean())
            kq_same = torch.equal(torch.cat([d["k"] for d in d_stp], 1), d_seq[1]["k"])
            R.check(f"CUDA seq==step across BPTT boundary H={H} {retr}", frac == 0.0 and kq_same,
                    f"r_int token-mismatch frac={frac:.4f} keys_exact={kq_same}")
        # training-size throughput (fwd+bwd), 64 lanes x 256 tokens
        cfg = ModelConfig(**BASE_MODEL)
        for nm in ("h1_sm_a0", "h4_sm_a0", "h4_topk4_a0", "h4_sm_a2_dual4"):
            torch.manual_seed(0)
            m = HopfieldGBModel(cfg, HopfieldConfig(**ABLATIONS[nm])).to(dev)
            ids = torch.randint(0, 1024, (64, 256), device=dev)
            res = {}
            for mode in ("float", "hard"):
                if mode == "hard":
                    _harden(m)
                st = m.init_state(64, dev)
                for i in range(6):
                    if i == 2:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    lg, st, _ = m(ids, st)
                    lg.float().logsumexp(-1).mean().backward()
                    st = st.detach()
                torch.cuda.synchronize()
                res[mode] = (time.time() - t0) / 4
            R.check(f"throughput {nm}", True,
                    f"float {res['float'] * 1e3:.0f} ms/step, hard {res['hard'] * 1e3:.0f} ms/step, "
                    f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            del m
            torch.cuda.empty_cache()
    print(f"\n{len(R.rows) - R.n_fail}/{len(R.rows)} CUDA checks passed", flush=True)
    return R.n_fail


# =============================================================================
# ablations
# =============================================================================
BASE_MODEL = dict(d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=1, vocab=1024)

ABLATIONS: dict[str, dict] = {
    # name -> HopfieldConfig kwargs (default geometry L=64, 192b keys, 48 Int8 values).
    # Ordered by priority: core 4-head vs 1-head, cheap top-K, mid-stack + shared-KV
    # dual read, with/without LinearStateBlock, recency ablation, 8 heads, 2-bank L=128.
    "h4_sm_a0": dict(n_heads=4, hopfield_after_blocks=(0,)),
    "h1_sm_a0": dict(n_heads=1, hopfield_after_blocks=(0,)),
    "h4_topk4_a0": dict(n_heads=4, retrieval="topk_int", topk=4, hopfield_after_blocks=(0,)),
    "h4_sm_a2_dual4": dict(n_heads=4, hopfield_after_blocks=(2,), shared_kv_read_after_blocks=(4,)),
    "h4_sm_a0_nostate": dict(n_heads=4, hopfield_after_blocks=(0,), use_state_block=False),
    "h4_sm_a2": dict(n_heads=4, hopfield_after_blocks=(2,)),
    "h4_sm_a0_norb": dict(n_heads=4, hopfield_after_blocks=(0,), use_recency_bias=False),
    "h8_sm_a0": dict(n_heads=8, hopfield_after_blocks=(0,)),
    "h4_sm_a0_L128": dict(n_heads=4, cache_len=128, hopfield_after_blocks=(0,)),
    # Combos of the round-1 winners (mid-stack shared-KV dual read, 8 heads, no recency).
    "h4_sm_a2_dual4_norb": dict(n_heads=4, hopfield_after_blocks=(2,), shared_kv_read_after_blocks=(4,),
                                use_recency_bias=False),
    "h8_sm_a2_dual4": dict(n_heads=8, hopfield_after_blocks=(2,), shared_kv_read_after_blocks=(4,)),
}


def run_ablations(only: list[str] | None, steps: int, extra: dict) -> None:
    import harness

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    names = only or list(ABLATIONS)
    for nm in names:
        kw = ABLATIONS[nm]
        run_name = f"hopfield_{nm}"
        out = RUNS_DIR / f"{run_name}.json"
        if out.exists() and not extra.get("force"):
            st = json.loads(out.read_text()).get("status")
            if st == "ok":
                print(f"[skip] {run_name} already done", flush=True)
                continue
        cfg = ModelConfig(**BASE_MODEL)
        hc = HopfieldConfig(**kw)
        torch.manual_seed(0)
        model = HopfieldGBModel(cfg, hc)
        meta = {"kind": "HopfieldGBModel", "track": "B", "model": cfg.to_dict(), "hopfield": hc.to_dict(),
                "budget": hopfield_budget(hc)}
        print(f"=== {run_name}: {json.dumps(hc.to_dict())}", flush=True)
        try:
            harness.run_experiment(run_name, model, meta, steps=steps,
                                   **{k: v for k, v in extra.items() if k != "force"})
        except Exception as e:
            traceback.print_exc()
            (RUNS_DIR / f"{run_name}.json").write_text(json.dumps(
                {"name": run_name, "status": "error", "error": repr(e), "cfg_meta": meta}, indent=2))


def summarize() -> str:
    """Markdown table of Track B runs vs the dense / E27 baselines (Hard QAT final)."""
    cols = ("val_ce", "fresh_ce", "pos_ce_0_31", "pos_ce_128_255", "recall_ce_16_63", "recall_ce_64_255",
            "rare_first_ce")
    rows = []
    names = ["baseline_dense_3k", "baseline_moe8_3k", "baseline_flagship_e27"] + [
        f"hopfield_{n}" for n in ABLATIONS]
    ref = None
    for nm in names:
        f = RUNS_DIR / f"{nm}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        fin = d.get("final") or {}
        if not fin:
            rows.append(f"| {nm} | {d.get('status')} |" + " |" * (len(cols) + 3))
            continue
        vals = {"val_ce": fin.get("val_ce"), "fresh_ce": fin.get("fresh_ce"),
                "pos_ce_0_31": fin.get("pos_ce", {}).get("0_31"),
                "pos_ce_128_255": fin.get("pos_ce", {}).get("128_255"),
                "recall_ce_16_63": fin.get("recall_ce_16_63"), "recall_ce_64_255": fin.get("recall_ce_64_255"),
                "rare_first_ce": fin.get("rare_first_ce")}
        if nm == "baseline_dense_3k":
            ref = vals
        gen = d.get("generation") or {}
        pre = (d.get("pre_flip") or {}).get("val_ce")
        dlt = "" if ref is None or nm == "baseline_dense_3k" else f"{vals['val_ce'] - ref['val_ce']:+.4f}"
        cells = " | ".join("" if vals[c] is None else f"{vals[c]:.4f}" for c in cols)
        sps = d.get("steps_per_s")
        rows.append(f"| {nm} | {cells} | {dlt} | {'' if pre is None else f'{pre:.4f}'} | "
                    f"{gen.get('entity_hits', '')}/{gen.get('entity_total', '')} | "
                    f"{'' if sps is None else f'{sps:.2f}'} |")
    head = ("| run | " + " | ".join(cols) + " | d val_ce vs dense | pre-flip float val_ce | gen entity hits "
            "| steps/s |\n|" + "---|" * (len(cols) + 5))
    return head + "\n" + "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--cuda-check", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(1 if run_tests() else 0)
    if a.summarize:
        print(summarize())
        return
    if a.cuda_check:
        sys.exit(1 if cuda_check() else 0)
    if a.run:
        run_ablations(a.only, a.steps, {"force": a.force})
        return
    ap.print_help()


if __name__ == "__main__":
    main()
