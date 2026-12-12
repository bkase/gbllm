"""Continue hard-QAT distillation without modifying the original Champion."""

import argparse
import copy
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import cure_and_export_champion as cure
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--lr-peak", type=float, default=0.00012)
    parser.add_argument("--distill-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=31)
    a = parser.parse_args()
    if min(a.steps, a.eval_every, a.eval_batches) < 1 or a.eval_batches > 40:
        parser.error("need positive steps and intervals, with 1..40 selection batches")
    a.lanes, a.seq_len = 64, 256
    a.lr_floor, a.warmup = 0.00001, 60
    a.weight_decay, a.grad_clip = 0.01, 1.0
    a.reset_prob, a.distill_t, a.aux_weight = 0.15, 2.0, 1.0
    a.out.mkdir(parents=True, exist_ok=False)
    dev = torch.device("cuda")
    source = cure.EXPORT_DIR / "cured_train_ckpt.pt"
    with cure.be.gpu_lock():
        cure.seed_everything(a.seed)
        model = cure.load_cured(source, dev)
        best, curve, log = cure.train(model, dev, a, lambda msg: print(msg, flush=True))
        if not best["gated"] or not best["score"] < curve[0]["score"]:
            raise RuntimeError("no gated improvement over the starting checkpoint")
        model.load_state_dict(best.pop("sd"))
        meta = {
            "name": "refined_champion",
            "design": asdict(cure.DESIGN),
            "source": str(source),
            "best_step": best["step"],
            "seed": a.seed,
        }
        torch.save(
            {"state_dict": model.state_dict(), "cfg_meta": meta}, a.out / "student.pt"
        )
        cure.export_champion(copy.deepcopy(model), a.out / "export", meta)
        restored = cure.load_champion_export(a.out / "export", dev)
        drift = cure.max_logit_diff(model, restored, dev)
        if drift != 0:
            raise RuntimeError(f"export logit drift {drift}")
        metrics = cure.summarize_lm(cure.be.eval_lm(restored, device=dev))
        print(metrics, flush=True)
        (a.out / "results.json").write_text(
            json.dumps(
                {
                    "recipe": vars(a),
                    "curve": curve,
                    "log": log,
                    "best": best,
                    "metrics": metrics,
                    "max_logit_diff": drift,
                },
                default=str,
                indent=2,
            )
        )
    cure.bridge_hardened_export(a.out / "export", a.out / "ckpt")
    (a.out / "tokenizer").mkdir()
    shutil.copyfile(cure.be.TOKENIZER_JSON, a.out / "tokenizer/gbllm_bpe.v2.json")


if __name__ == "__main__":
    main()
