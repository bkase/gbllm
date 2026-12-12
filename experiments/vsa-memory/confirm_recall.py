"""Test frozen experiments on fresh, non-overlapping Sci-Fi validation windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import associative_probe as ap
import bench_eval as be
from learned_recall import adapter, examples, inputs_for


def confirm(root, out, table, jobs=12):
    checkpoint = hashlib.sha256((root / "ckpt/manifest.json").read_bytes()).hexdigest()
    if checkpoint != (out / "checkpoint.sha256").read_text().strip():
        raise ValueError("probe and adapter checkpoint mismatch")
    data = be.load_dataset()
    width = len(data.val) // 64
    ap.streams(data.val)
    if width - 4097 < 12866:
        raise ValueError("insufficient unscored validation text")
    ids = data.val[:64 * width].reshape(64, width)[8:, 12290:12866].copy()
    result = dict(checkpoint=checkpoint, table_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    modes = ("exact", 0, 1, 2, "distilled")
    directory = out / "confirmation"
    directory.mkdir()
    for j, length in enumerate((6, 12)):
        rows = ids[:, j * 288:(j + 1) * 288].reshape(-1, 32)[:, :length + 16]
        np.save(directory / f"ids{length}.npy", rows)
        for mode in modes:
            flag = f"kv={table}" if mode == "distilled" else mode
            batch = ap.features(root / "ckpt", rows, length, flag, jobs)
            np.save(directory / f"prefix{length}-{mode}.npy", batch["logits"])
    result["prefill"] = ap.prefix_report(directory, modes)
    data_rows = ap.features(root / "ckpt", ids, 1, "exact", jobs)
    counts = np.bincount(data.train, minlength=1024)
    with be.gpu_lock(), torch.inference_mode():
        prior = torch.tensor((counts + 1) / (counts.sum() + len(counts)), device="cuda",
                             dtype=torch.float32).log()
        x, _, _, candidates, logits, inputs = examples(data_rows, ids, prior, "cuda")
        content = torch.from_numpy(be.entity_token_mask()).to("cuda")
        result["online"] = {"frozen": ap.stats(logits, inputs, content)}
        for name in ("local", "matched_local", "learned_memory"):
            weights = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
            features = weights["0.weight"].size(1)
            model = adapter(features)
            model.load_state_dict(weights)
            correction = model.to("cuda")(inputs_for(name, x)).reshape_as(candidates)
            adjusted = logits.scatter_add(-1, candidates, correction)
            result["online"][name] = ap.stats(adjusted, inputs, content)
    (directory / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    confirm(args.root, args.out, args.table)
