"""Learn a small causal correction to the integer model's top-32 proposals.

The host-only experiment leaves all other logits untouched. Every position
gets a vote from prior contexts, the corresponding frozen model error, and
counts of matching suffixes. A local-only ablation sees no history features.
"""
import argparse
import json
import math
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import associative_probe as ap
import bench_eval as be

K = 32
LOCAL = 5


def history(q, logits, ids, candidates):
    """Only inputs up through t can influence the features at position t."""
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device)
    age = pos[:, None] - pos[None, :]
    valid = (age > 0) & (age <= 512)
    keys = F.normalize(q, dim=-1)
    sim = keys @ keys.transpose(1, 2)
    # The final placeholder and every still unobserved successor have zero weight.
    next_id = F.pad(ids[:, 1:], (0, 1))
    index = next_id[:, None, :].expand(b, t, t)
    same = ids[:, :, None] == ids[:, None, :]
    same_pair = same & F.pad(same[:, :-1, :-1], (1, 0, 1, 0))
    previous = valid & same

    def gather(values, maximum=False):
        votes = torch.zeros_like(logits)
        values = values.expand(b, t, t).float()
        if maximum:
            votes.scatter_reduce_(2, index, values, reduce="amax")
        else:
            votes.scatter_add_(2, index, values)
        return votes.gather(2, candidates)

    weights = (6 * (sim - 0.6) - age / 256).masked_fill(~valid, -torch.inf).exp()
    weights /= 1 + weights.sum(-1, keepdim=True)
    actual = gather(weights)
    expected = (weights @ logits.softmax(-1)).gather(2, candidates)
    return [
        gather(sim.masked_fill(~valid, 0), True),
        gather((1 - age.float().clamp_min(1).log() / math.log(1024)) * valid, True),
        gather(valid & (age <= 15)).log1p(),
        gather(valid & (age > 15) & (age <= 127)).log1p(),
        gather(valid & (age >= 128)).log1p(),
        gather(previous).log1p(), gather(valid & same_pair).log1p(),
        (actual * 32).log1p(), (expected * 32).log1p(), (actual - expected) * 8,
    ]


def examples(batch, ids, prior, device):
    q = torch.from_numpy(batch["q"].copy()).to(device, torch.float32)
    logits = torch.from_numpy(batch["logits"].copy()).to(device)
    ids = torch.from_numpy(ids.copy()).to(device, torch.long)
    lp = logits.log_softmax(-1)
    top, candidates = lp.topk(K)
    best = top[:, :, :1].expand_as(top)
    entropy = -(lp.exp() * lp).sum(-1, keepdim=True).expand_as(top)
    x = [top / 8, best / 4, entropy / 4, prior[candidates] / 8,
         (ids[:, :-1, None] == candidates).float()]
    x.extend(history(q, logits, ids[:, :-1], candidates))
    # Collapse the unchanged complement into an extra class. Its gradient
    # w.r.t. all trainable parameters is identical to the full softmax's.
    other = lp.scatter(-1, candidates, -torch.inf).logsumexp(-1, keepdim=True)
    base = torch.cat([top, other], -1)
    match = candidates == ids[:, 1:, None]
    label = torch.where(match.any(-1), match.long().argmax(-1), K)
    return torch.stack(x, -1).flatten(0, 1), base.flatten(0, 1), label.flatten(), candidates, logits, ids


def inputs_for(name, x):
    if name == "learned_memory":
        return x
    local = x[..., :LOCAL]
    if name == "matched_local":
        # Match the memory scorer's parameter count without access to the past.
        return torch.cat([local, local.square(), local.tanh()], -1)
    return local


def adapter(width):
    return nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


def fit(train, validation, name):
    torch.manual_seed(61)
    x, base, y = train
    model = adapter(inputs_for(name, x[:1]).size(-1)).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    curve = []
    best = float("inf")

    def loss(x, base, y):
        shift = model(inputs_for(name, x)).squeeze(-1)
        return F.cross_entropy(base + F.pad(shift, (0, 1)), y)

    for epoch in range(8):
        for idx in torch.randperm(len(x), device=x.device).split(4096):
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss(x[idx], base[idx], y[idx])
            batch_loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = float(loss(*validation))
            curve.append(score)
            if score < best:
                best = score
                saved = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    return model, curve


def run(out, device="cuda"):
    data = be.load_dataset()
    counts = np.bincount(data.train, minlength=1024)
    prior = torch.tensor((counts + 1) / (counts.sum() + len(counts)), device=device,
                         dtype=torch.float32).log()
    train = np.load(out / "train.npy", mmap_mode="r")
    ids = np.load(out / "train_ids.npy")
    if not np.array_equal(ids, data.train[:256 * 2049].reshape(256, -1)):
        raise ValueError("unexpected training trajectories")
    batches = [examples(train[i:i+4], ids[i:i+4], prior, device)[:3]
               for i in range(0, len(ids), 4)]
    dataset = tuple(torch.cat(items) for items in zip(*batches))
    del batches
    full = np.load(out / "full.npy", mmap_mode="r")
    val = np.load(out / "ids.npy")
    if not np.array_equal(val, ap.streams(data.val)):
        raise ValueError("unexpected evaluation trajectories")
    selection = examples(full[:8], val[:8], prior, device)[:3]
    content = torch.from_numpy(be.entity_token_mask()).to(device)
    results = {}
    for name in ("local", "matched_local", "learned_memory"):
        model, curve = fit(dataset, selection, name)
        torch.save(model.state_dict(), out / f"{name}.pt")
        with torch.no_grad():
            all_scores, baseline = [], []
            for i in range(8, len(val), 4):
                x, _, _, candidates, logits, _ = examples(full[i:i+4], val[i:i+4], prior, device)
                delta = model(inputs_for(name, x)).reshape_as(candidates)
                all_scores.append(logits.scatter_add(-1, candidates, delta))
                baseline.append(logits)
            scores = torch.cat(all_scores)
            eval_ids = torch.from_numpy(val[8:]).to(device, torch.long)
            change = ap.nll(scores, eval_ids[:, 1:]) - ap.nll(torch.cat(baseline), eval_ids[:, 1:])
            results[name] = dict(selection_collapsed_ce=curve, epoch=1 + int(np.argmin(curve)),
                                 params=sum(p.numel() for p in model.parameters()),
                                 evaluation=ap.stats(scores, eval_ids, content),
                                 improved_lanes=int((change.mean(1) < 0).sum()))
            print(name, results[name], flush=True)
    results["checkpoint"] = (out / "checkpoint.sha256").read_text().strip()
    (out / "learned.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256((args.root / "ckpt/manifest.json").read_bytes()).hexdigest()
    if digest != (args.out / "checkpoint.sha256").read_text().strip():
        parser.error("training and evaluation must use the same checkpoint")
    ids = be.load_dataset().train[:256 * 2049].reshape(256, -1)
    np.save(args.out / "train_ids.npy", ids)
    train = np.lib.format.open_memmap(args.out / "train.npy", mode="w+", dtype=ap.FEATURE,
                                      shape=(256, 2048))
    for i in range(0, len(ids), 32):
        train[i:i+32] = ap.features(args.root / "ckpt", ids[i:i+32], 1, "exact", 16)
    train.flush()
    with be.gpu_lock():
        run(args.out)


if __name__ == "__main__":
    main()
