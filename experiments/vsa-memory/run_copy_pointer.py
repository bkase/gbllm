"""Copy-Pointer driver: unit tests (``--test``) and 3000-step Hard-QAT ablations (``--run``).

Usage (from repo root)::

    PYTHONPATH=training:experiments/vsa-memory \\
        python experiments/vsa-memory/run_copy_pointer.py --test
    PYTHONPATH=training:experiments/vsa-memory \\
        python experiments/vsa-memory/run_copy_pointer.py --run [--only NAME ...] [--steps 3000]
    PYTHONPATH=training:experiments/vsa-memory \\
        python experiments/vsa-memory/run_copy_pointer.py --summarize

Results land in ``experiments/vsa-memory/runs/copypointer_<name>.json`` (harness
result) and ``runs/copypointer_<name>_extra.json`` (learned ROM constants and a
copy-OFF eval of the same trained weights).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from copy_pointer import (
    POPCOUNT_LUT,
    BinaryCopyPointerCache,
    CopyPointerConfig,
    CopyPointerGBModel,
    GBCopyPointerRef,
    copy_pointer_budget,
)
from gbtrain_torch.model import GBModel, ModelConfig, ternarize_hard_i32
from hopfield_mem import HopfieldConfig, gb_sign_bits, pack_bits

RUNS_DIR = Path(__file__).resolve().parent / "runs"
TINY = dict(d_model=64, d_ff=128, n_blocks=2, state_slots=32, vocab=97)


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
    for sub in mod.modules():
        if hasattr(sub, "calibrate") and hasattr(sub, "scale"):
            sub.calibrate(0.7)
    if hasattr(mod, "calibrate_ternary_scales"):
        mod.calibrate_ternary_scales(0.7)
    mod.set_qat(True, True)


def _cc(**kw) -> CopyPointerConfig:
    base = dict(cache_len=8, key_bits=32, vocab=97, topk=4)
    base.update(kw)
    return CopyPointerConfig(**base)


def _module(cc: CopyPointerConfig, mode: str, d_model: int = 64, seed: int = 0) -> BinaryCopyPointerCache:
    torch.manual_seed(seed)
    m = BinaryCopyPointerCache(d_model, cc)
    with torch.no_grad():  # non-trivial tables so every term matters
        if m.recency_bias is not None:
            m.recency_bias.copy_(torch.randn_like(m.recency_bias) * 1.0)
        m.log_beta.add_(0.3)
        m.s_null.fill_(1.7)
        m.copy_scale.fill_(3.3)
    if mode == "hard":
        _harden(m)
    return m


def _chunks(mod, x, ids, chunks, state):
    outs, dbgs = [], []
    t0 = 0
    for c in chunks:
        dbg: dict = {}
        d, state = mod(x[:, t0 : t0 + c], ids[:, t0 : t0 + c], state, dbg)
        outs.append(d)
        dbgs.append(dbg)
        t0 += c
    return torch.cat(outs, 1), state, dbgs


def _model(cc_kw: dict | None = None, hc_kw: dict | None = None, seed: int = 0) -> CopyPointerGBModel:
    torch.manual_seed(seed)
    cfg = ModelConfig(**TINY)
    hc = HopfieldConfig(**{"hopfield_after_blocks": (), **(hc_kw or {})})
    cc = CopyPointerConfig(**{"cache_len": 8, "key_bits": 32, "vocab": 97, "topk": 4, **(cc_kw or {})})
    m = CopyPointerGBModel(cfg, hc, cc)
    with torch.no_grad():
        m.copy.recency_bias.copy_(torch.randn_like(m.copy.recency_bias))
        m.copy.copy_scale.fill_(3.3)
        m.copy.s_null.fill_(1.7)
    return m


# =============================================================================
# tests
# =============================================================================
def test_popcount_and_budget(R: Results) -> None:
    rng = np.random.default_rng(0)
    a = rng.choice([-1, 1], size=(50, 128))
    b = rng.choice([-1, 1], size=(50, 128))
    dot = (a * b).sum(-1)
    pc = POPCOUNT_LUT[np.bitwise_xor(pack_bits(a), pack_bits(b))].astype(np.int32).sum(-1)
    R.check("popcount identity s = 128 - 2*popcount(q^k)", np.array_equal(dot, 128 - 2 * pc))
    for L, ring in ((64, 1152), (128, 2304)):
        b = copy_pointer_budget(CopyPointerConfig(cache_len=L))
        R.check(f"WRAM budget L={L}", b["ring_bytes"] == ring and b["fits_stock_wram"] and b["slot_bytes"] == 18,
                f"ring {b['ring_bytes']} B + meta {b['meta_bytes']} B = {b['wram_bytes_total']} / 2496 B")
    R.check("L=139 would overflow stock WRAM", not copy_pointer_budget(CopyPointerConfig(cache_len=139))[
        "fits_stock_wram"])


def test_module_seq_vs_step(R: Results) -> None:
    for mode in ("float", "hard"):
        for tied in (False, True):
            for topk in (4, 0):
                cc = _cc(tied_qk=tied, topk=topk)
                mod = _module(cc, mode)
                B, T = 3, 40
                g = torch.Generator().manual_seed(7)
                x = torch.randn(B, T, 64, generator=g) * 2
                ids = torch.randint(0, 97, (B, T), generator=g)
                with torch.no_grad():
                    full, s_full, d_full = _chunks(mod, x, ids, [T], mod.init_state(B, "cpu"))
                    stp, s_stp, _ = _chunks(mod, x, ids, [1] * T, mod.init_state(B, "cpu"))
                    # BPTT: a 23-token window, then carried state -> 1,1,5,1,10 chunks
                    bptt, s_b, _ = _chunks(mod, x, ids, [23, 1, 1, 5, 1, 9], mod.init_state(B, "cpu"))
                diff = float((full - stp).abs().max())
                diff_b = float((full - bptt).abs().max())
                st_d = max(float((s_full.k_buf - s_stp.k_buf).abs().max()),
                           float((s_full.tok_buf - s_stp.tok_buf).abs().max()),
                           float((s_full.valid_len - s_stp.valid_len).abs().max()))
                nz = float(full.abs().sum(-1).gt(0).float().mean())
                R.check(f"module seq==T=1 & BPTT {mode} tied={tied} topk={topk}",
                        diff < 1e-4 and diff_b < 1e-4 and st_d < 1e-6 and nz > 0.9,
                        f"max|seq-step|={diff:.2e} max|seq-bptt|={diff_b:.2e} state={st_d:.1e} "
                        f"nonzero-rows={nz:.2f}")


def test_module_causality(R: Results) -> None:
    for mode in ("float", "hard"):
        mod = _module(_cc(), mode)
        B, T = 2, 24
        g = torch.Generator().manual_seed(3)
        x = torch.randn(B, T, 64, generator=g) * 2
        ids = torch.randint(0, 97, (B, T), generator=g)
        with torch.no_grad():
            base, _ = mod(x, ids, mod.init_state(B, "cpu"))
            leak, effect = 0.0, 0.0
            for t in range(T - 1):
                ids2 = ids.clone()
                ids2[:, t + 1] = (ids2[:, t + 1] + 1 + torch.randint(0, 96, (B,), generator=g)) % 97
                x2 = x.clone()
                x2[:, t + 1] = torch.randn(B, 64, generator=g) * 2
                d2, _ = mod(x2, ids2, mod.init_state(B, "cpu"))
                leak = max(leak, float((d2[:, : t + 1] - base[:, : t + 1]).abs().max()))
                effect = max(effect, float((d2[:, t + 1 :] - base[:, t + 1 :]).abs().max()))
            # fresh stream: step 0 must have no cache (no k_{-1}) -> zero boost
            zero0 = float(base[:, 0].abs().max())
        R.check(f"module zero future leakage {mode}", leak == 0.0 and effect > 0 and zero0 == 0.0,
                f"max_leak={leak:.1e} later_effect={effect:.3f} |delta@t=0|={zero0}")


def test_model_parity_and_causality(R: Results) -> None:
    import harness

    for hc_kw, tag in (({}, "dense"), ({"n_heads": 2, "key_bits": 32, "val_dim": 16, "cache_len": 8,
                                        "hopfield_after_blocks": (0,), "shared_kv_read_after_blocks": (1,)},
                                       "hopfield+copy")):
        for tied in (False, True):
            m = _model({"tied_qk": tied}, hc_kw)
            for hard in (False, True):
                r = harness.verify_causality_and_parity(m, vocab=97, hard_qat=hard, seq_len=32, atol=1e-4)
                R.check(f"model harness causality+T=1 parity {tag} tied={tied} hard={hard}", r["ok"],
                        f"leak={r['max_future_leak']:.1e} parity={r['parity_max_diff']:.2e} "
                        f"effect={r['min_input_effect']:.3f}")
            # BPTT carry at model level: [37] vs [21 | 1 x 16] (float and hard)
            for hard in (False, True):
                mm = copy.deepcopy(m)
                if hard:
                    _harden(mm)
                mm.eval()
                g = torch.Generator().manual_seed(11)
                ids = torch.randint(0, 97, (2, 37), generator=g)
                with torch.no_grad():
                    full, _, _ = mm(ids, mm.init_state(2, "cpu"))
                    lg, st, _ = mm(ids[:, :21], mm.init_state(2, "cpu"))
                    outs = [lg]
                    for t in range(21, 37):
                        lg, st, _ = mm(ids[:, t : t + 1], st)
                        outs.append(lg)
                diff = float((torch.cat(outs, 1) - full).abs().max())
                R.check(f"model BPTT-boundary parity {tag} tied={tied} hard={hard}", diff < 1e-4,
                        f"max_abs_diff={diff:.2e}")


def test_gb_reference(R: Results) -> None:
    """Hard path == explicit bit-packed XOR+popcount / int LUT ring reference, per lane, per token."""
    for tied, topk, L in ((False, 4, 8), (True, 4, 8), (False, 0, 8), (False, 8, 16)):
        cc = _cc(tied_qk=tied, topk=topk, cache_len=L)
        mod = _module(cc, "hard", seed=topk + L)
        B, T = 3, 50
        g = torch.Generator().manual_seed(topk + 5)
        x = torch.randn(B, T, 64, generator=g) * 2
        # few distinct tokens + repeated contexts -> many integer ties / duplicate tokens
        ids = torch.randint(0, 12, (B, T), generator=g)
        x[:, 30:40] = x[:, 5:15]
        with torch.no_grad():
            delta, _, dbgs = _chunks(mod, x, ids, [17, 1, 1, 12, 1, 18], mod.init_state(B, "cpu"))
        q_i32 = torch.cat([d["q_i32"] for d in dbgs], 1).numpy()
        qk = torch.cat([d["q"] for d in dbgs], 1).numpy()
        kk = torch.cat([d["k"] for d in dbgs], 1).numpy()
        tab = mod.int_tables()
        wq = ternarize_hard_i32(mod.W_q.weight, mod.W_q.threshold).numpy()
        wk = wq if tied else ternarize_hard_i32(mod.W_k.weight, mod.W_k.threshold).numpy()
        bad_bits = bad_delta = 0
        for b in range(B):
            ref = GBCopyPointerRef(cc)
            qb = gb_sign_bits(q_i32[b], wq)
            kb = gb_sign_bits(q_i32[b], wk)
            bad_bits += int(not np.array_equal(qb, pack_bits(qk[b]))) + int(not np.array_equal(kb, pack_bits(kk[b])))
            for t in range(T):
                d_ref = ref.step(int(ids[b, t]), qb[t], kb[t], tab)
                d_t = np.round(delta[b, t].numpy() * 256).astype(np.int64)
                bad_delta += int(not np.array_equal(d_ref, d_t))
        R.check(f"GB int reference parity tied={tied} topk={topk} L={L}", bad_bits == 0 and bad_delta == 0,
                f"bit mismatches={bad_bits} delta token mismatches={bad_delta}/{B * T} tables={{m:{tab['m']}, "
                f"zn:{tab['zn']}, a_q:{tab['alpha_q']}}}")


def test_gradients(R: Results) -> None:
    for tied in (False, True):
        m = _model({"tied_qk": tied})
        _harden(m)
        m.train()
        ids = torch.randint(0, 97, (2, 30), generator=torch.Generator().manual_seed(1))
        logits, _, _ = m(ids, m.init_state(2, "cpu"))
        F.cross_entropy(logits[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1)).backward()
        c = m.copy
        names = {"W_q": c.W_q.weight, "s_null": c.s_null, "copy_scale": c.copy_scale, "log_beta": c.log_beta,
                 "recency_bias": c.recency_bias}
        if not tied:
            names["W_k"] = c.W_k.weight
        norms = {k: float(v.grad.abs().sum()) if v.grad is not None else 0.0 for k, v in names.items()}
        # embedding gradient THROUGH the copy path only (base logits detached)
        m.zero_grad(set_to_none=True)
        dbg: dict = {}
        logits, _, _ = m(ids, m.init_state(2, "cpu"), debug=dbg)
        copy_only = logits - dbg["base_logits"]
        (copy_only * torch.randn_like(copy_only)).sum().backward()
        norms["embedding(copy path)"] = float(m.embedding.grad.abs().sum())
        ok = all(v > 0 and np.isfinite(v) for v in norms.values())
        R.check(f"Hard-QAT gradients tied={tied}", ok, " ".join(f"{k}={v:.2e}" for k, v in norms.items()))


def test_repeated_nonce(R: Results) -> None:
    """(a) untrained tied head over a token-identity context: [A,B,C,...,A] -> boosts B.
    (b) trained: tiny copy-pointer model vs identical GBModel on second-half-copies data."""
    torch.manual_seed(0)
    V, D = 97, 64
    cc = _cc(tied_qk=True, cache_len=32, key_bits=128, topk=4, vocab=V)
    mod = BinaryCopyPointerCache(D, cc)
    _harden(mod)
    emb = torch.randn(V, D)
    A, Bt = 5, 77
    seq = torch.tensor([[A, Bt] + list(range(10, 30)) + [A]])
    with torch.no_grad():
        delta, _ = mod(emb[seq], seq, mod.init_state(1, "cpu"))
    d_last = delta[0, -1]
    top = int(d_last.argmax())
    share = float(d_last[Bt] / d_last.sum().clamp(min=1e-9))
    R.check("nonce [A,B,...,A] -> boosts B (untrained tied, Hard QAT)", top == Bt and share > 0.9,
            f"argmax={top} (B={Bt}) boost(B)={float(d_last[Bt]):.3f} share={share:.3f}")

    # (b) induction training: first half random, second half = copy of first half.
    def batch(gen, bsz=32, half=24):
        a = torch.randint(0, V, (bsz, half), generator=gen)
        return torch.cat([a, a], 1)

    def train(model, steps=300, hard_from=200):
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        gen = torch.Generator().manual_seed(0)
        for i in range(steps):
            if i == hard_from:
                _harden(model)
            x = batch(gen)
            lg, _, _ = model(x[:, :-1], model.init_state(x.shape[0], "cpu"))
            loss = F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        x = batch(torch.Generator().manual_seed(123), 128)
        with torch.no_grad():
            lg, _, _ = model(x[:, :-1], model.init_state(128, "cpu"))
        pred = lg.argmax(-1)[:, 24:]
        return float((pred == x[:, 25:]).float().mean())

    t0 = time.time()
    torch.manual_seed(0)
    base = GBModel(ModelConfig(**TINY))
    acc_base = train(base)
    accs = {}
    for tied in (False, True):
        torch.manual_seed(0)
        cm = CopyPointerGBModel(ModelConfig(**TINY), HopfieldConfig(hopfield_after_blocks=()),
                                CopyPointerConfig(cache_len=32, key_bits=128, vocab=V, topk=8, tied_qk=tied))
        accs[tied] = train(cm)
    R.check("trained induction copy (Hard QAT, 2nd-half next-token acc)", max(accs.values()) > acc_base + 0.3,
            f"GBModel {acc_base:.3f} | copy untied {accs[False]:.3f} | copy tied {accs[True]:.3f} "
            f"(chance {1 / V:.3f}, {time.time() - t0:.0f}s)")


def run_tests() -> int:
    R = Results()
    for fn in (test_popcount_and_budget, test_module_seq_vs_step, test_module_causality, test_gb_reference,
               test_gradients, test_model_parity_and_causality, test_repeated_nonce):
        print(f"== {fn.__name__}", flush=True)
        try:
            fn(R)
        except Exception as e:
            traceback.print_exc()
            R.check(fn.__name__, False, repr(e))
    print(f"\n{len(R.rows) - R.n_fail}/{len(R.rows)} checks passed", flush=True)
    return R.n_fail


# =============================================================================
# ablations
# =============================================================================
BASE_MODEL = dict(d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=1, vocab=1024)
HOPFIELD_DUAL4 = dict(n_heads=4, hopfield_after_blocks=(2,), shared_kv_read_after_blocks=(4,))

ABLATIONS: dict[str, tuple[dict, dict]] = {
    # name -> (HopfieldConfig kwargs, CopyPointerConfig kwargs)
    "L64_3k": (dict(hopfield_after_blocks=()), dict(cache_len=64)),
    "L128_3k": (dict(hopfield_after_blocks=()), dict(cache_len=128)),
    "plus_hopfield_3k": (HOPFIELD_DUAL4, dict(cache_len=128)),
    "L128_tied_3k": (dict(hopfield_after_blocks=()), dict(cache_len=128, tied_qk=True)),
}


def _extra_eval(name: str, model: CopyPointerGBModel) -> dict:
    """Learned ROM constants + copy-OFF eval of the same trained (Hard QAT) weights."""
    import bench_eval as be
    from bench_eval import gpu_lock

    c = model.copy
    out = {"tables": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.int_tables().items()},
           "beta": float(c.beta), "s_null": float(c.s_null), "copy_scale": float(c.copy_scale)}
    with gpu_lock(True):
        c.enabled = False
        off = be.eval_lm(model, max_batches=40, device="cuda")
        c.enabled = True
    out["copy_off"] = {k: off[k] for k in ("val_ce", "bpb", "fresh_ce", "pos_ce", "recall_ce_16_63",
                                           "recall_ce_64_255", "rare_first_ce")}
    be.write_json(RUNS_DIR / f"copypointer_{name}_extra.json", out)
    print(f"[copypointer_{name}] tables {out['tables']['m']=} zn={out['tables']['zn']} "
          f"a_q={out['tables']['alpha_q']}  copy-OFF val_ce {off['val_ce']:.4f} "
          f"recall16-63 {off['recall_ce_16_63']:.3f}", flush=True)
    return out


def run_ablations(only: list[str] | None, steps: int, force: bool) -> None:
    import harness

    names = only or ["L64_3k", "L128_3k", "plus_hopfield_3k"]
    for nm in names:
        hc_kw, cc_kw = ABLATIONS[nm]
        run_name = f"copypointer_{nm}"
        out = RUNS_DIR / f"{run_name}.json"
        if out.exists() and not force and json.loads(out.read_text()).get("status") == "ok":
            print(f"[skip] {run_name} already done", flush=True)
            continue
        cfg = ModelConfig(**BASE_MODEL)
        hc = HopfieldConfig(**hc_kw)
        cc = CopyPointerConfig(**cc_kw)
        torch.manual_seed(0)
        model = CopyPointerGBModel(cfg, hc, cc)
        meta = {"kind": "CopyPointerGBModel", "track": "copy-pointer", "model": cfg.to_dict(),
                "hopfield": hc.to_dict(), "copy_pointer": cc.to_dict(), "copy_budget": copy_pointer_budget(cc)}
        print(f"=== {run_name}: hopfield={hc_kw} copy={cc.to_dict()}", flush=True)
        try:
            harness.run_experiment(run_name, model, meta, steps=steps)
            _extra_eval(nm, model)
        except Exception as e:
            traceback.print_exc()
            out.write_text(json.dumps({"name": run_name, "status": "error", "error": repr(e), "cfg_meta": meta},
                                      indent=2))


def summarize() -> str:
    cols = ("val_ce", "bpb", "fresh_ce", "pos_0_31", "pos_32_63", "pos_64_127", "pos_128_255", "recall_16_63",
            "recall_64_255", "rare_first")
    names = ["baseline_dense_3k", "hopfield_h4_sm_a2_dual4", "hopfield_h4_sm_a0_L128", "baseline_flagship_e27",
             "baseline_teacher_tx640"] + [f"copypointer_{n}" for n in ABLATIONS]
    rows = []
    for nm in names:
        f = RUNS_DIR / f"{nm}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        fin = d.get("final") or {}
        if not fin:
            rows.append(f"| {nm} | {d.get('status')} |")
            continue
        pc = fin.get("pos_ce", {})
        v = [fin["val_ce"], fin["bpb"], fin["fresh_ce"], pc.get("0_31"), pc.get("32_63"), pc.get("64_127"),
             pc.get("128_255"), fin["recall_ce_16_63"], fin["recall_ce_64_255"], fin["rare_first_ce"]]
        gen = d.get("generation") or {}
        ex = RUNS_DIR / f"{nm}_extra.json"
        off = ""
        if ex.exists():
            o = json.loads(ex.read_text())["copy_off"]
            off = f"{o['val_ce']:.4f} / {o['recall_ce_16_63']:.3f}"
        sps = d.get("steps_per_s")
        rows.append(f"| {nm} | " + " | ".join("" if x is None else f"{x:.4f}" for x in v)
                    + f" | {gen.get('entity_hits', '')}/{gen.get('entity_total', '')} | {off} | "
                    + ("" if sps is None else f"{sps:.2f}") + " |")
    head = ("| run | " + " | ".join(cols) + " | ent hits | copy-OFF val_ce / recall16-63 | steps/s |\n|"
            + "---|" * (len(cols) + 4))
    return head + "\n" + "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--run", action="store_true")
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
    if a.run:
        run_ablations(a.only, a.steps, a.force)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
