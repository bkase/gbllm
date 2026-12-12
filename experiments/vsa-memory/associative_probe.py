"""Paired integer experiments for Recall Champion. Run from the repository root."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bench_eval as be

FEATURE = np.dtype([("q", "i1", (192,)), ("logits", "<f4", (1024,))])
PROBE = "target/release/probe-associative-memory"


def streams(data):
    """Avoid the teacher selection prefix, 40-window benchmark and previous tails."""
    width = len(data) // 64
    if data.ndim != 1 or data.dtype != np.uint16 or 8 * width < 131073 or width - 4097 < 12290:
        raise ValueError("need the flat Sci-Fi validation stream with disjoint windows")
    return data[:64 * width].reshape(64, width)[8:, 10241:12290].copy()


def features(ckpt, ids, prompt, tail, jobs):
    """Teacher force independent rows, each starting from zero state."""
    width = ids.shape[1] - 1
    cmd = [PROBE, str(ckpt), str(width), str(prompt), str(tail)]

    def run(chunk):
        raw = subprocess.check_output(cmd, input=chunk[:, :-1].astype("<u2", copy=False).tobytes())
        return np.frombuffer(raw, dtype=FEATURE).reshape(len(chunk), width - prompt + 1)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return np.concatenate(list(pool.map(run, np.array_split(ids, min(jobs, len(ids))))))


def collect(root, out, jobs):
    data = be.load_dataset()
    if (root / "tokenizer/gbllm_bpe.v2.json").read_bytes() != be.TOKENIZER_JSON.read_bytes():
        raise ValueError("wrong tokenizer")
    ids = streams(data.val)
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "ids.npy", ids)
    np.save(out / "full.npy", features(root / "ckpt", ids, 1, "exact", jobs))
    print("collected integer trajectories", flush=True)
    # Disjoint snippets from evaluation lanes, 12 per lane per prompt length.
    for j, length in enumerate((6, 12)):
        rows = ids[8:, j * 384:(j + 1) * 384].reshape(-1, 32)[:, :length + 16]
        np.save(out / f"ids{length}.npy", rows)
        for tail in ("exact", 0, 1, 2):
            result = features(root / "ckpt", rows, length, tail, jobs)
            np.save(out / f"prefix{length}-{tail}.npy", result["logits"])
            print("collected prefix", length, tail, flush=True)
    manifest_hash = hashlib.sha256((root / "ckpt/manifest.json").read_bytes()).hexdigest()
    (out / "checkpoint.sha256").write_text(manifest_hash + "\n")


def nll(scores, targets):
    return F.cross_entropy(scores.transpose(1, 2), targets, reduction="none")


def prefix_report(out, modes_to_score=("exact", 0, 1, 2)):
    results = {}
    for length in (6, 12):
        y = torch.from_numpy(np.load(out / f"ids{length}.npy")[:, length:]).long()
        modes = {}
        for tail in modes_to_score:
            logits = torch.from_numpy(np.load(out / f"prefix{length}-{tail}.npy"))
            if tail == "exact":
                reference = logits
            ce = nll(logits, y)
            modes[str(tail)] = dict(first_ce=float(ce[:, 0].mean()), first_four_ce=float(ce[:, :4].mean()),
                                   ce=float(ce.mean()), top1=float((logits.argmax(-1) == y).float().mean()),
                                   first_agreement=float((logits[:, 0].argmax(-1) ==
                                                          reference[:, 0].argmax(-1)).float().mean()))
        results[length] = dict(prompts=len(y), continuation=y.size(1), modes=modes)
    return results


def correction(q, logits, targets, kind, window, beta):
    """Online memory. Prediction i can only access observed outcomes j < i."""
    b, t, _ = q.shape
    pos = torch.arange(t, device=q.device)
    age = pos[:, None] - pos[None, :]
    visible = (age > 0) & (age <= window)
    if kind == "binary":
        q = torch.where(q >= 0, 1., -1.)
    keys = F.normalize(q, dim=-1)
    sim = keys @ keys.transpose(1, 2)
    # A null slot at similarity 0.6 controls the strength when past
    # contexts are dissimilar. Decay by elapsed tokens within the window.
    weights = ((sim - 0.6) * beta - age / 256).masked_fill(~visible, -torch.inf).exp()
    weights /= 1 + weights.sum(-1, keepdim=True)
    delta = logits.new_zeros(logits.shape)
    delta.scatter_add_(2, targets[:, None, :].expand(b, t, t), weights)
    if kind == "dense":
        # Kernel-weighted negative gradients of historical softmax CE,
        # evaluated at the frozen model's logits.
        delta -= weights @ logits.softmax(-1)
    elif kind == "binary":
        # Compress each gradient to the observed token minus the top prediction.
        best = logits.argmax(-1)
        delta.scatter_add_(2, best[:, None, :].expand(b, t, t), -weights)
    elif kind != "positive":
        raise ValueError(kind)
    return delta


def stats(logits, ids, content):
    targets = ids[:, 1:]
    nats = nll(logits, targets)
    hit = (logits.argmax(-1) == targets).float()
    distance = be._last_occurrence_distance(ids)[:, 1:]
    selected = content[targets]
    bins = {"all": torch.ones_like(selected), "first": selected & (distance == 0),
            "16_63": selected & (distance >= 16) & (distance < 64),
            "64_127": selected & (distance >= 64) & (distance < 128),
            "128_255": selected & (distance >= 128) & (distance < 256),
            "256_512": selected & (distance >= 256) & (distance <= 512)}
    return {name: dict(count=int(mask.sum()), ce=float(nats[mask].mean()),
                       top1=float(hit[mask].mean())) for name, mask in bins.items() if mask.any()}


def select(q, logits, y, kind, window):
    grid = []
    for beta in (6., 12., 24.):
        d = correction(q, logits, y, kind, window, beta)
        for strength in (0.25, 0.5, 1., 2., 4., 8.):
            loss = float(nll(logits + strength * d, y).mean())
            grid.append(dict(beta=beta, strength=strength, ce=loss))
    return min(grid, key=lambda x: x["ce"])


@torch.inference_mode()
def online_report(out, device="cuda"):
    ids = torch.from_numpy(np.load(out / "ids.npy")).to(device, torch.long)
    data = np.load(out / "full.npy", mmap_mode="r")
    q = torch.from_numpy(data["q"].copy()).to(device, torch.float32)
    logits = torch.from_numpy(data["logits"].copy()).to(device)
    content = torch.from_numpy(be.entity_token_mask()).to(device)
    split = 8
    if not torch.isfinite(logits).all() or not torch.isfinite(q).all():
        raise ValueError("nonfinite features")
    baseline = stats(logits[split:], ids[split:], content)
    results = {"frozen": dict(selection_ce=float(nll(logits[:split], ids[:split, 1:]).mean()),
                              evaluation=baseline)}
    print("frozen", baseline, flush=True)
    for kind, window in (("positive", 512), ("dense", 512), ("binary", 128), ("binary", 512)):
        best = select(q[:split], logits[:split], ids[:split, 1:], kind, window)
        adapted = logits[split:].clone()
        for i in range(split, len(ids), 4):
            s = slice(i, i + 4)
            delta = correction(q[s], logits[s], ids[s, 1:], kind, window, best["beta"])
            adapted[i - split:i - split + 4] += best["strength"] * delta
        name = f"{kind}_{window}"
        result = stats(adapted, ids[split:], content)
        change = nll(adapted, ids[split:, 1:]) - nll(logits[split:], ids[split:, 1:])
        results[name] = dict(selection=best, evaluation=result,
                             improved_lanes=int((change.mean(1) < 0).sum()))
        print(name, results[name], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    collect(args.root, args.out, args.jobs)
    with be.gpu_lock():
        report = dict(checkpoint=(args.out / "checkpoint.sha256").read_text().strip(),
                      online=online_report(args.out), prefill=prefix_report(args.out))
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
