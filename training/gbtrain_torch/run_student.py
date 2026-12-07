"""CLI entrypoint for QAT + distillation training of the Game Boy student (PyTorch).

Supports distilling from either a ``TransformerTeacher`` or a ``GBModel`` teacher,
dense (``--n-experts 1``) or top-1 MoE (``--n-experts 8`` / ``16``) with either
``--router-type rank2_fp32`` (legacy) or ``--router-type ternary_norm`` (fast GB),
hardened export (``gbllm_student_hardened.v1``), round-trip verification, and
optional Rust bridge emission.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import Dataset, byte_len_table_from_vocab_json, load_bpe_model
from .export import export_hardened, load_hardened
from .model import GBModel, ModelConfig
from .qat_schedule import QATScheduleConfig
from .train import (
    TrainConfig,
    eval_bits_per_raw_byte,
    load_any_teacher,
    resolve_device,
    train_student,
)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Game Boy ternary QAT student (PyTorch)")
    ap.add_argument("--dataset", required=True, help="Dataset dir (train.npy, val.npy, meta.json)")
    ap.add_argument("--vocab-json", required=True, help="BPE vocab JSON (gbllm_bpe.v2)")
    ap.add_argument("--teacher-dir", default=None, help="Teacher checkpoint dir (Transformer or GBModel)")
    ap.add_argument("--no-distill", action="store_true", help="Disable teacher distillation")
    ap.add_argument("--out", default="artifacts/student_torch", help="Output dir for ckpt + hardened export")
    ap.add_argument("--resume", default=None, help="Resume checkpoint dir")
    ap.add_argument("--bridge-out", default=None, help="Optional Rust bridge output dir (rank2_fp32/dense)")
    # Student topology (defaults to proven deployable d192 MoE geometry)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--d-ff", type=int, default=384)
    ap.add_argument("--n-blocks", type=int, default=6)
    ap.add_argument("--state-slots", type=int, default=192)
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument(
        "--router-type",
        choices=("rank2_fp32", "ternary_norm"),
        default="ternary_norm",
    )
    ap.add_argument("--router-rank", type=int, default=None)
    ap.add_argument("--router-temperature", type=float, default=1.0)
    ap.add_argument(
        "--router-st-gate",
        action="store_true",
        help="Straight-through unit router gate (forward == 1.0, passes CE/KL gradient to router)",
    )
    ap.add_argument("--lambda-zrouter", type=float, default=1e-3)
    ap.add_argument("--lambda-balance", type=float, default=1e-2)
    # Schedule & optimization
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lanes", type=int, default=64)
    ap.add_argument("--warmup-frac", type=float, default=0.4)
    ap.add_argument("--lr-peak", type=float, default=2e-3)
    ap.add_argument("--lr-warmup-steps", type=int, default=200)
    ap.add_argument("--hard-lr-floor-mult", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--distill-temperature", type=float, default=2.0)
    ap.add_argument("--distill-start", type=float, default=0.5)
    ap.add_argument("--distill-end", type=float, default=0.65)
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--ternary-calib-delta", type=float, default=0.7)
    # Logging / eval / checkpointing
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-teacher-bf16", action="store_true")
    ap.add_argument(
        "--sample-prompt",
        action="append",
        default=[],
        help="Prompt(s) to sample at every eval",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    dev = resolve_device(args.device)
    print(f"[student-torch] device={dev} start={time.ctime()}", flush=True)

    ds = Dataset.load(args.dataset, mmap=True)
    byte_lens = byte_len_table_from_vocab_json(args.vocab_json)
    bpe = load_bpe_model(args.vocab_json) if args.sample_prompt else None

    teacher = None
    if not args.no_distill and args.teacher_dir:
        teacher = load_any_teacher(args.teacher_dir, device=dev)
        tmeta_path = Path(args.teacher_dir) / "config.json"
        tstep = json.loads(tmeta_path.read_text()).get("step", "?") if tmeta_path.exists() else "?"
        print(
            f"[student-torch] loaded teacher ({type(teacher).__name__}) "
            f"from {args.teacher_dir} @ step {tstep}",
            flush=True,
        )

    scfg = ModelConfig(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_blocks=args.n_blocks,
        state_slots=args.state_slots,
        n_experts=args.n_experts,
        vocab=ds.vocab_size,
        router_rank=args.router_rank,
        router_type=args.router_type,
        router_temperature=args.router_temperature,
        router_st_gate=args.router_st_gate,
        qat_weights=False,
        qat_acts=False,
        lambda_zrouter=args.lambda_zrouter,
        lambda_balance=args.lambda_balance,
    )
    student = GBModel(scfg)
    print(
        f"[student-torch] params={student.count_parameters():,}  cfg={scfg.to_dict()}",
        flush=True,
    )

    qsched = QATScheduleConfig(
        total_steps=args.steps,
        warmup_frac=args.warmup_frac,
        lr_peak=args.lr_peak,
        lr_warmup_steps=min(args.lr_warmup_steps, max(1, args.steps // 5)),
        hard_lr_floor_mult=args.hard_lr_floor_mult,
        distill_weight_start=args.distill_start,
        distill_weight_end=args.distill_end,
    )
    print(f"[student-torch] qat_schedule={qsched.to_dict()}", flush=True)

    tcfg = TrainConfig(
        seq_len=args.seq_len,
        lanes=args.lanes,
        steps=args.steps,
        lr_peak=args.lr_peak,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        aux_weight=args.aux_weight,
        ternary_calib_delta=args.ternary_calib_delta,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        ckpt_every=args.ckpt_every,
        log_every=args.log_every,
        ckpt_dir=args.out,
        seed=args.seed,
        device=args.device,
        use_bf16=not args.no_teacher_bf16,
        distill=teacher is not None,
        distill_temperature=args.distill_temperature,
        sample_prompts=tuple(args.sample_prompt),
    )

    t0 = time.time()
    student = train_student(
        student,
        ds.train,
        ds.val,
        byte_lens,
        tcfg,
        teacher=teacher,
        qat_schedule=qsched,
        bpe=bpe,
        resume_dir=args.resume,
    )
    dt = time.time() - t0

    # Ensure Hard QAT is active for final eval + hardened export.
    if not student.cfg.qat_weights:
        student.calibrate_ternary_scales(args.ternary_calib_delta)
    student.set_qat(True, True)

    bpb, ce = eval_bits_per_raw_byte(
        student, ds.val, byte_lens, args.seq_len, args.lanes, args.eval_batches, device=dev
    )
    print(
        f"[student-torch] final (Hard QAT) val_ce {ce:.4f} nats  bits/raw-byte {bpb:.4f}",
        flush=True,
    )

    out = export_hardened(
        student,
        args.out,
        meta={
            "steps": args.steps,
            "final_bits_per_raw_byte": bpb,
            "final_val_ce_nats": ce,
            "distill": teacher is not None,
            "teacher_type": type(teacher).__name__ if teacher is not None else None,
            "qat_schedule": qsched.to_dict(),
            "train_seconds": dt,
        },
    )
    print(f"[student-torch] hardened export -> {out}  (train {dt:.1f}s)", flush=True)

    # Verify hardened export round-trip parity.
    reloaded = load_hardened(out, device=dev)
    bpb2, ce2 = eval_bits_per_raw_byte(
        reloaded, ds.val, byte_lens, args.seq_len, args.lanes, args.eval_batches, device=dev
    )
    diff = abs(ce - ce2)
    if diff >= 1e-4 or abs(bpb - bpb2) >= 1e-4:
        raise RuntimeError(
            f"hardened export round-trip drift: before=({bpb:.6f}, {ce:.6f}) "
            f"after=({bpb2:.6f}, {ce2:.6f})"
        )
    print(
        f"[student-torch] export round-trip OK (|dce|={diff:.2e}): "
        f"val_ce {ce2:.4f} bits/raw-byte {bpb2:.4f}",
        flush=True,
    )

    if args.bridge_out:
        from gbtrain.bridge import bridge_hardened_export

        bridge_hardened_export(out, args.bridge_out)
        print(f"[student-torch] Rust bridge export -> {args.bridge_out}", flush=True)


if __name__ == "__main__":
    main()
