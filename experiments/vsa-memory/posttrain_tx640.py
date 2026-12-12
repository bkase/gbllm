"""Adapt the Sci-Fi TX640 teacher to full-length contexts and score both lengths."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import bench_eval as be
import torch
from gbtrain_torch.teacher import load_teacher_checkpoint
from gbtrain_torch.train import TrainConfig, eval_teacher_bits_per_raw_byte, train_teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    source = be.TEACHER_DIR
    start = json.loads((source / "config.json").read_text())["step"]
    state = torch.load(source / "trainer_state.pt", map_location="cpu", weights_only=True)
    if state["step"] != start or not state["optimizer"] or args.steps < 1:
        parser.error("need matching AdamW state and a positive continuation length")
    del state
    # lr_at uses absolute steps. Start cosine decay immediately at the old floor.
    cfg = TrainConfig(
        seq_len=512, lanes=16, steps=start + args.steps, warmup_steps=start,
        lr_peak=1e-4, lr_min=5e-6, ema_decay=0.97, eval_every=200, eval_batches=16,
        ckpt_every=start + args.steps, ckpt_dir=str(args.out), device="cuda", seed=47,
    )
    ds = be.load_dataset()
    lengths = be.load_byte_lens()
    n_select = cfg.eval_batches * cfg.seq_len * cfg.lanes + 1
    n_test = 262144 + 1
    if len(ds.val) < n_select + n_test:
        parser.error("selection and evaluation slices must be disjoint")
    args.out.mkdir(parents=True, exist_ok=False)

    def score(model):
        metrics = {}
        for length in (256, 512):
            bpb, ce = eval_teacher_bits_per_raw_byte(
                model, ds.val[-n_test:], lengths, length, cfg.lanes, use_bf16=True
            )
            metrics[length] = dict(bpb=bpb, ce=ce)
        return metrics

    with be.gpu_lock():
        model = load_teacher_checkpoint(source / "best", device="cuda")
        before = score(model)
        print("before", before, flush=True)
        # train_teacher reloads the raw weights and AdamW state from source.
        train_teacher(model, ds.train, ds.val[:n_select], lengths, cfg, resume_dir=source)
        best = args.out / "best"
        after = score(load_teacher_checkpoint(best, device="cuda"))
        print("after", after, flush=True)
        report = dict(recipe=asdict(cfg), before=before, after=after,
                      selected=json.loads((best / "config.json").read_text()))
        (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
