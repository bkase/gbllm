"""CLI entrypoint for training a causal Transformer teacher in PyTorch CUDA/MPS/CPU.

Example:
    python -m gbtrain_torch.run_teacher \\
        --dataset artifacts/ds_gk_1024 \\
        --vocab-json artifacts/gk_bpe_1024.json \\
        --out artifacts/teacher_tx_d768 \\
        --steps 25000 --seq-len 512 --batch-size 64 --compile
"""

from __future__ import annotations

import argparse
import time

from .data import Dataset, byte_len_table_from_vocab_json, load_bpe_model
from .teacher import TeacherConfig, TransformerTeacher
from .train import TrainConfig, resolve_device, train_teacher


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train a causal Transformer teacher (PyTorch)")
    ap.add_argument("--dataset", required=True, help="Dataset dir (train.npy, val.npy, meta.json)")
    ap.add_argument("--vocab-json", required=True, help="BPE vocab JSON (gbllm_bpe.v2)")
    ap.add_argument("--out", default="artifacts/teacher_tx", help="Output checkpoint dir")
    ap.add_argument("--resume", default=None, help="Resume checkpoint dir")
    # Architecture
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.0)
    # Training
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-peak", type=float, default=6e-4)
    ap.add_argument("--lr-min", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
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
    print(f"[teacher-torch] device={dev} start={time.ctime()}", flush=True)

    ds = Dataset.load(args.dataset, mmap=True)
    byte_lens = byte_len_table_from_vocab_json(args.vocab_json)
    bpe = load_bpe_model(args.vocab_json) if args.sample_prompt else None

    mcfg = TeacherConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        vocab=ds.vocab_size,
        max_seq_len=max(args.max_seq_len, args.seq_len),
        dropout=args.dropout,
    )
    model = TransformerTeacher(mcfg)
    print(
        f"[teacher-torch] params={model.count_parameters():,}  "
        f"train={ds.train.size:,} val={ds.val.size:,} tok  cfg={mcfg.to_dict()}",
        flush=True,
    )

    tcfg = TrainConfig(
        seq_len=args.seq_len,
        lanes=args.batch_size,
        steps=args.steps,
        lr_peak=args.lr_peak,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        grad_accum_steps=args.grad_accum,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        ckpt_every=args.ckpt_every,
        log_every=args.log_every,
        ckpt_dir=args.out,
        seed=args.seed,
        device=args.device,
        use_bf16=not args.no_bf16,
        use_compile=args.compile,
        sample_prompts=tuple(args.sample_prompt),
    )

    t0 = time.time()
    train_teacher(
        model,
        ds.train,
        ds.val,
        byte_lens,
        tcfg,
        bpe=bpe,
        resume_dir=args.resume,
    )
    print(f"[teacher-torch] done in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
