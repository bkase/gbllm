"""Calibrate a tied integer head while keeping its deployed input codes exact.

The floating-point embedding has two consumers. The recurrent path sees
round(32*w), whereas the output uses round(127*w/max_abs). Optimize the
latter subject to exact equality of the former, including the shared peak.
This is an offline experiment for the Refined Sci-Fi checkpoint only.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import associative_probe as ap
import bench_eval as be
import cure_and_export_champion as cure
import numpy as np
import torch
from distill_prompt_table import verified_manifest


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def values(w):
    peak = np.max(np.abs(w))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Embedding needs a finite, positive peak")
    unit = float(peak) / 127
    frozen = np.rint(w.astype(np.float64) * 32)
    base = np.rint(w.astype(np.float64) / unit)
    # The interior of each Q5 cell maps to an integer interval of i8 codes.
    lo = np.rint(np.maximum(-float(peak), (frozen - 0.4999) / 32) / unit)
    hi = np.rint(np.minimum(float(peak), (frozen + 0.4999) / 32) / unit)
    lo[abs(w) == peak] = hi[abs(w) == peak] = base[abs(w) == peak]
    assert ((lo <= base) & (base <= hi)).all()
    return base, lo, hi, float(np.float32(unit)) * 8 / 127


def encode(w, code):
    f = np.rint(w.astype("d") * 32)
    unit = float(abs(w).max()) / 127
    a = np.clip(code * unit, (f - 0.4999) / 32, (f + 0.4999) / 32).astype("<f4")
    a[abs(w) == abs(w).max()] = w[abs(w) == abs(w).max()]
    assert abs(a).max() == abs(w).max()
    assert np.array_equal(np.rint(a.astype("d") * 32), f)
    assert np.array_equal(values(a)[0], code)
    return a


def stats(data, base, unit):
    X, Y = data
    true = torch.zeros_like(base)
    true.index_add_(0, Y, X)
    pred = torch.zeros_like(base)
    fisher = torch.zeros_like(base)
    for x in X.split(16384):
        p = ((x @ base.T) * unit).softmax(1)
        pred.addmm_(p.T, x)
        fisher.addmm_((p * (1 - p)).T, x**2)
    return true * unit, pred * unit, fisher * unit**2


@torch.no_grad()
def gram(X, base, unit, k=16):
    """Approximate the per-class curvature on top-k logits using BF16
    tile products with FP32 accumulation. Replace the diagonal in fit().
    """
    classes, width = base.shape
    h = X.new_zeros((classes, width, width))
    for x in X.split(65536):
        p, i = ((x @ base.T) * unit).softmax(1).topk(k, sorted=False)
        ii, j = i.flatten().sort()
        w = (p * (1 - p)).flatten()[j].sqrt()
        # Repack into fixed-height tiles per output, zeroing the last partial block.
        counts = ii.bincount(minlength=classes)
        nb = (counts + 127) // 128
        ids = torch.arange(classes, device=X.device).repeat_interleave(nb)
        strides = (counts.cumsum(0) - counts) - (nb.cumsum(0) - nb) * 128
        idx = strides[ids, None] + torch.arange(
            len(ids) * 128, device=X.device
        ).reshape(-1, 128)
        # Check the original offset before clamping, including the final class.
        keep = idx < counts.cumsum(0)[ids, None]
        idx.clamp_max_(len(ii) - 1)
        for r, s, a in zip(idx.split(1024), keep.split(1024), ids.split(1024)):
            z = (x[j[r] // k] * (w[r] * s).unsqueeze(2)).bfloat16()
            h.index_add_(0, a, torch.bmm(z.mT, z).float())
    return h * unit**2


@torch.no_grad()
def solve(h, g, lo, hi, ridge, seed, sweeps):
    """Optimize each code exactly given the other coordinates, one sweep at a time."""
    z = torch.zeros_like(g)
    residual = g.clone()
    gen = np.random.default_rng(seed)
    for _ in range(sweeps):
        for j in gen.permutation(g.shape[1]).tolist():
            d = (residual[:, j] + z[:, j] * h[:, j, j]) / (ridge + h[:, j, j])
            d = d.round().clamp(lo[:, j], hi[:, j])
            residual -= h[:, j, :] * (d - z[:, j])[:, None]
            z[:, j] = d
    return z


def batches(data):
    # Preserve the original sweep's RNG sequence. Each long row has 1,024
    # predictions, short rows have 24 targets after six prompt tokens.
    rng = np.random.default_rng(25531)
    for _ in range(4):
        for size, steps, length in [(512, 1024, 1), (8192, 29, 6)]:
            starts = rng.integers(0, len(data) - steps - 1, (size, 1))
            yield data[starts + np.arange(steps + 1)], length


def teacher_moment(model, ids, q, length):
    """Accumulate the expected class-feature outer products, avoiding a persistent
    examples x vocabulary logit cache. The teacher resets every 512 tokens.
    """
    tokens = torch.as_tensor(ids[:, :-1], device="cuda", dtype=torch.long)
    result = torch.zeros((1024, 192), device="cuda")
    size = 16 if length == 1 else 384
    for x, y in zip(tokens.split(size), q.split(size), strict=True):
        if length == 1:
            x = x.reshape(-1, 512)
            y = y.reshape(-1, 512, 192)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        p = logits[:, -y.shape[1] :].flatten(0, 1).float().softmax(1)
        result.addmm_(p.T, y.flatten(0, 1))
    return result


@torch.no_grad()
def fit(root, teacher_dir, jobs):
    data = be.load_dataset().train
    mask = gpu(be.content_mask(np.bincount(data, minlength=1024) / len(data))).bool()
    w = np.fromfile(root / "ckpt/tensors/embedding.f32.bin", "<f4").reshape(1024, 192)
    b, lower, upper, unit = values(w)
    base, lo, hi = map(gpu, [b, lower, upper])
    teacher = be.load_teacher("cuda", source=teacher_dir)
    expected = torch.zeros_like(base)
    distant = torch.zeros_like(base)
    recent = torch.zeros_like(base)
    inputs = []
    targets = []
    for i, (ids, length) in enumerate(batches(data)):
        records = ap.features(
            root / "ckpt", ids, length, f"kv={root / 'fast.bin'}", jobs
        )
        q = gpu(records["q"].copy())
        del records
        expected += teacher_moment(teacher, ids, q, length)
        x = q.reshape(-1, 192)
        y = torch.as_tensor(ids[:, length:].astype(np.int64), device="cuda").flatten()
        inputs.append(x)
        targets.append(y)
        dist = (
            be._last_occurrence_distance(torch.as_tensor(ids, dtype=torch.long))[
                :, length:
            ]
            .flatten()
            .cuda()
        )
        for extra, keep in [
            (distant, (dist >= 64) & (dist <= 255)),
            (recent, (dist >= 1) & (dist <= 63)),
        ]:
            sel = keep & mask[y]
            observed, predicted, _ = stats((x[sel], y[sel]), base, unit)
            extra.add_(observed - predicted)
        print("Collected batch", i + 1, flush=True)

    X = torch.cat(inputs)
    Y = torch.cat(targets)
    observed, predicted, diagonal = stats((X, Y), base, unit)
    # For each vocabulary row, maximize g'd - 0.5 d'(H + ridge I)d.
    # Repeats add a first-order preference. Curvature stays at baseline.
    g = (
        0.3 * observed
        + 0.7 * (expected * unit)
        - predicted
        + 1.5 * distant
        + 0.4 * recent
    )
    H = gram(X, base, unit)
    H.diagonal(dim1=1, dim2=2).copy_(diagonal)
    delta = solve(H, g, lo - base, hi - base, ridge=0.07, seed=73, sweeps=5)
    return encode(w, (base + delta).cpu().numpy().astype("d"))


@torch.no_grad()
def export(root, dest, w):
    dest.mkdir(parents=True)
    tag = "echo0.07_1.5_0.4"
    m = cure.load_cured(root / "student.pt", "cpu")
    old = m.embedding.numpy().copy()
    assert (
        old
        == np.fromfile(root / "ckpt/tensors/embedding.f32.bin", "<f4").reshape(w.shape)
    ).all()
    assert (np.rint(old.astype("d") * 32) == np.rint(w.astype("d") * 32)).all()
    assert abs(w).max() == abs(old).max()
    m.embedding.copy_(torch.from_numpy(w))
    meta = dict(json.loads((root / "ckpt/manifest.json").read_text())["source_meta"])
    meta["name"] = "prism_" + tag
    torch.save({"state_dict": m.state_dict(), "cfg_meta": meta}, dest / "student.pt")
    cure.export_champion(m, dest / "export", meta)
    cure.bridge_hardened_export(dest / "export", dest / "ckpt")
    shutil.copytree(root / "tokenizer", dest / "tokenizer")
    manifest = verified_manifest(dest)
    raw = (root / "fast.bin").read_bytes()
    assert raw[:37] == b"GBKV1" + hashlib.sha256(verified_manifest(root)).digest()
    (dest / "fast.bin").write_bytes(
        raw[:5] + hashlib.sha256(manifest).digest() + raw[37:]
    )

    def hashes(p):
        return {
            x["name"]: x["sha256"]
            for x in json.loads((p / "ckpt/manifest.json").read_text())["tensors"]
        }

    prev, new = hashes(root), hashes(dest)
    assert prev.keys() == new.keys() and [k for k in prev if prev[k] != new[k]] == [
        "embedding"
    ]
    assert np.array_equal(
        w, np.fromfile(dest / "ckpt/tensors/embedding.f32.bin", "<f4").reshape(w.shape)
    )
    print(
        tag,
        len(prev),
        int((values(old)[0] != values(w)[0]).sum()),
        hashlib.sha256(manifest).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists() or args.jobs < 1:
        parser.error("Use a new output directory and a positive worker count")
    if not __debug__:
        parser.error("Enable Python assertions for export checks")
    verified_manifest(args.root)
    with be.gpu_lock():
        candidate = fit(args.root, args.teacher, args.jobs)
    export(args.root, args.out, candidate)
