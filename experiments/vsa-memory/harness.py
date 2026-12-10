"""Training / verification harness for the GBLLM VSA & Hopfield Sci-Fi Memory Lab.

Model contract (same as ``bench_eval``)::

    state = model.init_state(batch, device)            # Tensor | dict | tuple | list | None
    logits, new_state, aux = model(ids[B, T], state)    # logits [B, T, V] fp32; aux scalar (or dict w/ 'loss')
    optional: model.calibrate_ternary_scales(delta_frac=0.7); model.set_qat(weights, acts)

Entry points:
  * ``verify_causality_and_parity(model, vocab=1024, device='cpu')``
  * ``run_experiment(name, model, cfg_meta, steps=3000, ...)`` -> result dict,
    also written to ``experiments/vsa-memory/runs/<name>.json``.
  * ``make_gb_model(**cfg)`` convenience constructor for ``GBModel`` baselines.

CLI (baselines):  ``python harness.py baselines [--only NAME ...] [--steps N]``
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bench_eval as be
from bench_eval import aux_to_scalar, detach_state, gpu_lock, model_device
from gbtrain_torch.data import bptt_num_steps, iter_bptt_batches
from gbtrain_torch.qat_schedule import QATScheduleConfig, distill_weight_at, lr_at, qat_flags_at
from gbtrain_torch.train import build_adamw, distill_loss, seed_everything

RUNS_DIR = Path(__file__).resolve().parent / "runs"


# --- causality & parity -------------------------------------------------------
def _hard_qat(model: nn.Module, delta_frac: float = 0.7) -> bool:
    if hasattr(model, "calibrate_ternary_scales"):
        model.calibrate_ternary_scales(delta_frac)
    if hasattr(model, "set_qat"):
        model.set_qat(True, True)
        return True
    return False


@torch.no_grad()
def verify_causality_and_parity(
    model: nn.Module,
    vocab: int = 1024,
    device: str = "cpu",
    batch: int = 2,
    seq_len: int = 32,
    hard_qat: bool = True,
    atol: float = 1e-3,
    leak_atol: float = 1e-6,
    seed: int = 0,
) -> dict:
    """Check (a) zero future leakage and (b) full-sequence == T=1 stepping.

    Runs on a deep copy of ``model`` (the caller's model is never mutated).  With
    ``hard_qat`` the copy is TWN-calibrated and switched to Hard QAT first.
    (a) For every t in [0, T-2], token t+1 of each row is replaced by a
        different random token; logits at positions <= t must not change
        (max abs diff <= ``leak_atol``).  Also checks the mutation does change
        logits at t+1 somewhere (sanity: the model actually reads its input).
    (b) Logits of one ``forward(ids[:, :T], s0)`` vs. T calls of
        ``forward(ids[:, t:t+1], s)`` threading state; max abs diff <= ``atol``.
        Final state equality is reported when the state is a tensor tree.
    """
    m = copy.deepcopy(model).to(device).eval()
    qat_on = _hard_qat(m) if hard_qat else False
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq_len), generator=g).to(device)

    s0 = m.init_state(batch, device)
    base, s_full, _ = m(ids, s0)
    max_leak = 0.0
    min_effect = float("inf")
    for t in range(seq_len - 1):
        mut = ids.clone()
        mut[:, t + 1] = (mut[:, t + 1] + 1 + torch.randint(0, vocab - 1, (batch,), generator=g).to(device)) % vocab
        lg, _, _ = m(mut, m.init_state(batch, device))
        max_leak = max(max_leak, float((lg[:, : t + 1] - base[:, : t + 1]).abs().max()))
        min_effect = min(min_effect, float((lg[:, t + 1] - base[:, t + 1]).abs().max()))

    s = m.init_state(batch, device)
    steps = []
    for t in range(seq_len):
        lg, s, _ = m(ids[:, t : t + 1], s)
        steps.append(lg)
    stepped = torch.cat(steps, dim=1)
    parity = float((stepped - base).abs().max())

    def _flat(x: Any) -> list[torch.Tensor]:
        if isinstance(x, torch.Tensor):
            return [x.float()]
        if isinstance(x, dict):
            return [t for v in x.values() for t in _flat(v)]
        if isinstance(x, (list, tuple)):
            return [t for v in x for t in _flat(v)]
        return []

    fa, fb = _flat(s_full), _flat(s)
    state_diff = (
        max((float((a - b).abs().max()) for a, b in zip(fa, fb) if a.shape == b.shape and a.numel()), default=0.0)
        if len(fa) == len(fb)
        else float("nan")
    )
    res = {
        "hard_qat": bool(qat_on),
        "causal_ok": max_leak <= leak_atol,
        "max_future_leak": max_leak,
        "min_input_effect": min_effect,
        "parity_ok": parity <= atol,
        "parity_max_diff": parity,
        "final_state_max_diff": state_diff,
        "atol": atol,
        "batch": batch,
        "seq_len": seq_len,
    }
    res["ok"] = bool(res["causal_ok"] and res["parity_ok"])
    return res


# --- model constructors -------------------------------------------------------
def make_gb_model(**kw) -> nn.Module:
    from gbtrain_torch.model import GBModel, ModelConfig

    base = dict(d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=1, vocab=1024)
    base.update(kw)
    return GBModel(ModelConfig(**base))


_TEACHER_CACHE: dict[str, nn.Module] = {}


def get_teacher(device="cuda") -> nn.Module:
    key = str(device)
    if key not in _TEACHER_CACHE:
        _TEACHER_CACHE[key] = be.load_teacher(device)
    return _TEACHER_CACHE[key]


# --- training -----------------------------------------------------------------
def run_experiment(
    name: str,
    model: nn.Module,
    cfg_meta: dict,
    steps: int = 3000,
    seq_len: int = 256,
    lanes: int = 64,
    lr_peak: float = 2.5e-3,
    warmup_frac: float = 0.35,
    seed: int = 0,
    distill: bool = True,
    aux_weight: float = 1.0,
    eval_every: int = 500,
    save_ckpt: bool = False,
    *,
    lr_warmup_steps: int = 200,
    hard_lr_floor_mult: float = 0.1,
    distill_temperature: float = 2.0,
    distill_weight_start: float = 0.5,
    distill_weight_end: float = 0.65,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    ternary_calib_delta: float = 0.7,
    eval_batches: int = 40,
    curve_eval_batches: int = 10,
    log_every: int = 50,
    verify: bool = True,
    device: str = "cuda",
    use_lock: bool = True,
    runs_dir: str | Path = RUNS_DIR,
) -> dict:
    """Distilled Off->Hard QAT truncated-BPTT training + full benchmark.

    Schedule (``gbtrain_torch.qat_schedule``): linear LR warmup over
    ``lr_warmup_steps`` then hold ``lr_peak`` while QAT is OFF (float); at step
    ``round(warmup_frac*steps)`` TWN-calibrate (``calibrate_ternary_scales``)
    and ``set_qat(True, True)``, then cosine decay to ``hard_lr_floor_mult*lr_peak``.
    Loss = CE + w_d(step) * T^2 KL(teacher||student) + aux_weight * aux, where
    the teacher is ``teacher_scifi_tx640`` under BF16 autocast (no_grad) on the
    same 256-token window.  Student runs fp32.  AdamW (wd on >=2D), clip 1.0.
    Eval: ``curve_eval_batches`` quick val_ce every ``eval_every``; full
    ``eval_batches`` val_ce right before the QAT flip (``pre_flip``) and the
    full bench suite at the end (Hard QAT).
    """
    runs_dir = Path(runs_dir)
    t_wall0 = time.time()
    result: dict = {"name": name, "cfg_meta": cfg_meta, "status": "running"}
    hparams = dict(steps=steps, seq_len=seq_len, lanes=lanes, lr_peak=lr_peak, warmup_frac=warmup_frac,
                   seed=seed, distill=distill, aux_weight=aux_weight, eval_every=eval_every,
                   lr_warmup_steps=lr_warmup_steps, hard_lr_floor_mult=hard_lr_floor_mult,
                   distill_temperature=distill_temperature, distill_weight_start=distill_weight_start,
                   distill_weight_end=distill_weight_end, weight_decay=weight_decay, grad_clip=grad_clip,
                   ternary_calib_delta=ternary_calib_delta, eval_batches=eval_batches,
                   teacher=str(be.TEACHER_DIR) if distill else None, dataset=str(be.DATASET_DIR))
    result["hparams"] = hparams
    result["param_count"] = be.count_params(model)
    has_qat = hasattr(model, "set_qat")
    result["has_qat"] = has_qat

    if verify:
        try:
            result["verify"] = verify_causality_and_parity(model, device="cpu")
        except Exception as e:  # report, don't block training
            result["verify"] = {"ok": False, "error": repr(e)}
        print(f"[{name}] verify: {result['verify']}", flush=True)

    ds = be.load_dataset()
    train_tokens, val_tokens = ds.train, ds.val
    sched = QATScheduleConfig(total_steps=steps, warmup_frac=warmup_frac, lr_peak=lr_peak,
                              lr_warmup_steps=lr_warmup_steps, hard_lr_floor_mult=hard_lr_floor_mult,
                              distill_weight_start=distill_weight_start, distill_weight_end=distill_weight_end)
    result["schedule"] = sched.to_dict()

    with gpu_lock(use_lock):
        t_lock = time.time()
        result["lock_wait_s"] = t_lock - t_wall0
        seed_everything(seed)
        dev = torch.device(device)
        model = model.to(dev)
        model.train()
        teacher = get_teacher(dev) if distill else None
        bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        opt = build_adamw(model, lr=lr_peak, weight_decay=weight_decay, device=dev)

        qat_state = (False, False)
        if has_qat:
            model.set_qat(False, False)
        state = model.init_state(lanes, dev)
        n_bptt = bptt_num_steps(int(train_tokens.size), seq_len, lanes)
        it = iter_bptt_batches(train_tokens, seq_len, lanes)
        curve, train_log = [], []
        acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "aux": 0.0, "n": 0}
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t_train0 = time.time()
        t_seg, seg_steps = t_train0, 0
        train_time = 0.0  # excludes eval time
        step = 0
        while step < steps:
            try:
                x_np, y_np = next(it)
            except StopIteration:
                it = iter_bptt_batches(train_tokens, seq_len, lanes)
                state = model.init_state(lanes, dev)
                continue
            new_flags = qat_flags_at(step, sched)
            if has_qat and new_flags != qat_state:
                if new_flags[0] and not qat_state[0]:
                    train_time += time.time() - t_seg
                    pre = be.eval_lm(model, seq_len=seq_len, lanes=lanes, max_batches=eval_batches,
                                     device=dev, fresh=False)
                    result["pre_flip"] = {"step": step, "val_ce": pre["val_ce"], "bpb": pre["bpb"]}
                    print(f"[{name}] pre-flip float @ {step}: val_ce {pre['val_ce']:.4f} bpb {pre['bpb']:.4f}",
                          flush=True)
                    if hasattr(model, "calibrate_ternary_scales"):
                        model.calibrate_ternary_scales(ternary_calib_delta)
                    t_seg = time.time()
                model.set_qat(*new_flags)
                qat_state = new_flags
            lr = lr_at(step, sched)
            dw = distill_weight_at(step, sched)
            for pg in opt.param_groups:
                pg["lr"] = lr

            xb = torch.from_numpy(x_np).to(dev, non_blocking=True)
            yb = torch.from_numpy(y_np).to(dev, non_blocking=True)
            t_logits = None
            if teacher is not None and dw > 0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    t_logits = teacher(xb)
            opt.zero_grad(set_to_none=True)
            logits, new_state, aux = model(xb, state)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss = ce
            kl = None
            if t_logits is not None:
                kl = distill_loss(logits, t_logits, distill_temperature)
                loss = loss + dw * kl
            aux_s = aux_to_scalar(aux)
            if aux_weight > 0 and isinstance(aux_s, torch.Tensor):
                loss = loss + aux_weight * aux_s
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            state = detach_state(new_state)
            step += 1
            seg_steps += 1

            # accumulate on-device; host sync only at log points
            acc["loss"] += loss.detach()
            acc["ce"] += ce.detach()
            acc["kl"] += kl.detach() if kl is not None else 0.0
            acc["aux"] += aux_s.detach() if isinstance(aux_s, torch.Tensor) else float(aux_s)
            acc["n"] += 1
            if step % log_every == 0 or step == steps:
                n = acc.pop("n")
                rec = {"step": step, "lr": lr, "qat": bool(qat_state[0]), **{k: float(v) / n for k, v in acc.items()}}
                acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "aux": 0.0, "n": 0}
                if not math.isfinite(rec["loss"]):
                    result["status"] = "diverged"
                    result["diverged_at"] = step
                    print(f"[{name}] non-finite loss by step {step}", flush=True)
                    break
                train_log.append(rec)
                el = train_time + (time.time() - t_seg)
                print(f"[{name}] step {step} loss {rec['loss']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.4f} "
                      f"aux {rec['aux']:.4f} lr {lr:.2e} qat {rec['qat']} {step / max(el, 1e-6):.2f} it/s",
                      flush=True)
            if step % eval_every == 0 and step != steps:
                train_time += time.time() - t_seg
                q = be.eval_lm(model, seq_len=seq_len, lanes=lanes, max_batches=curve_eval_batches,
                               device=dev, fresh=False)
                curve.append({"step": step, "val_ce": q["val_ce"], "bpb": q["bpb"], "qat": bool(qat_state[0])})
                print(f"[{name}] eval@{step} (quick {curve_eval_batches}b) val_ce {q['val_ce']:.4f}", flush=True)
                t_seg = time.time()
        train_time += time.time() - t_seg
        if dev.type == "cuda":
            result["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9

        result["train_seconds"] = train_time
        result["steps_done"] = step
        result["steps_per_s"] = step / max(train_time, 1e-6)
        result["tokens_per_s"] = result["steps_per_s"] * lanes * seq_len
        result["train_log"] = train_log
        result["val_curve"] = curve

        # ensure final eval is Hard QAT (in case warmup_frac == 1.0)
        if has_qat and not qat_state[0]:
            if hasattr(model, "calibrate_ternary_scales"):
                model.calibrate_ternary_scales(ternary_calib_delta)
            model.set_qat(True, True)
        result["final_qat"] = bool(has_qat)
        t_ev = time.time()
        bench = be.full_bench(model, device=dev, max_batches=eval_batches)
        result["eval_seconds"] = time.time() - t_ev
        result["final"] = bench["lm"]
        result["generation"] = bench["generation"]
        if save_ckpt:
            ck = runs_dir / f"{name}_ckpt.pt"
            torch.save({"state_dict": model.state_dict(), "cfg_meta": cfg_meta}, ck)
            result["ckpt"] = str(ck)

    if result["status"] == "running":
        result["status"] = "ok"
    result["wall_seconds"] = time.time() - t_wall0
    print(f"[{name}] FINAL {be.summarize(bench)}  wall {result['wall_seconds']:.0f}s", flush=True)
    be.write_json(runs_dir / f"{name}.json", result)
    return result


def eval_existing(name: str, model: nn.Module, meta: dict, runs_dir: str | Path = RUNS_DIR,
                  device="cuda", use_lock: bool = True) -> dict:
    """Full bench on an already-trained model, saved to ``runs/<name>.json``."""
    t0 = time.time()
    with gpu_lock(use_lock):
        res = be.full_bench(model.to(device), device=device)
    out = {"name": name, "cfg_meta": meta, "status": "ok", "param_count": be.count_params(model),
           "final": res["lm"], "generation": res["generation"], "eval_seconds": time.time() - t0}
    print(f"[{name}] {be.summarize(res)}", flush=True)
    be.write_json(Path(runs_dir) / f"{name}.json", out)
    return out


# --- baselines ----------------------------------------------------------------
def run_baselines(only: list[str] | None = None, steps: int = 3000) -> None:
    def want(n: str) -> bool:
        return not only or n in only

    if want("baseline_teacher_tx640"):
        t = be.TeacherAdapter(be.load_teacher("cuda"), context_tokens=0)
        eval_existing("baseline_teacher_tx640", t, {
            "kind": "TransformerTeacher", "path": str(be.TEACHER_DIR),
            "note": "windowed eval: TeacherAdapter context_tokens=0 (no carried context), BF16 autocast; "
                    "generation uses full causal context up to 511 tokens"})
    for nm, path in (("baseline_flagship_e27", be.STUDENT_E27_DIR), ("baseline_flagship_e16", be.STUDENT_E16_DIR)):
        if want(nm):
            m = be.load_hardened_student(path, "cuda")
            eval_existing(nm, m, {"kind": "GBModel hardened export", "path": str(path),
                                  "config": m.cfg.to_dict()})
    if want("baseline_dense_3k"):
        cfg = dict(n_experts=1, n_blocks=6, state_slots=192)
        m = make_gb_model(**cfg)
        run_experiment("baseline_dense_3k", m, {"kind": "GBModel", **m.cfg.to_dict()}, steps=steps)
    if want("baseline_moe8_3k"):
        cfg = dict(n_experts=8, n_blocks=6, state_slots=192, router_type="ternary_norm",
                   router_temperature=8.0, router_st_gate=True, lambda_balance=0.04)
        m = make_gb_model(**cfg)
        run_experiment("baseline_moe8_3k", m, {"kind": "GBModel", **m.cfg.to_dict()}, steps=steps)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "verify"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    if a.cmd == "baselines":
        run_baselines(a.only, a.steps)
    else:
        print(json.dumps(verify_causality_and_parity(make_gb_model(n_experts=8, router_type="ternary_norm",
                                                                    router_st_gate=True)), indent=2))
