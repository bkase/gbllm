"""Fresh-window check after model selection. Check every final activation too."""

import argparse
import json
from pathlib import Path

import associative_probe as ap
import bench_eval as be
import numpy as np
import score_fast as sf
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use a positive worker count")
    data = be.load_dataset().val
    width = len(data) // 64
    if width - 2049 <= 14901:
        raise ValueError("Validation windows overlap the tail")
    ids = data[: width * 64].reshape(64, width)[16:, 12300:14901].copy()

    def feat(model):
        return ap.features(
            model / "ckpt", ids, 1, "kv=" + str(model / "fast.bin"), args.jobs
        )

    a = feat(args.old)
    b = feat(args.new)
    if not np.array_equal(a["q"], b["q"]):
        raise ValueError("Integer features changed")
    y = torch.tensor(ids[:, 1:].astype("i8"))
    dist = be._last_occurrence_distance(torch.tensor(ids.astype("i8")))[:, 1:]
    repeated = (
        (dist >= 64) & (dist <= 255) & torch.from_numpy(be.entity_token_mask())[y]
    )

    def stats(raw, m):
        logits = torch.tensor(raw["logits"].copy())
        return torch.stack(
            (
                m.sum(1),
                (ap.nll(logits, y) * m).double().sum(1),
                ((logits.argmax(-1) == y) & m).sum(1),
            ),
            1,
        ).numpy()

    masks = {"all": torch.ones_like(y, dtype=torch.bool), "distant": repeated}
    ref = {k: stats(a, v) for k, v in masks.items()}
    exp = {k: stats(b, v) for k, v in masks.items()}
    r = {
        "sample_hash": sf.sample_hash({1: list(enumerate(ids))}),
        "positions": y.numel(),
        "equal_activations": True,
        "old": sf.summary(ref),
        "new": sf.summary(exp, ref),
    }
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
