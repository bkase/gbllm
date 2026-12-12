"""Distill a frozen Champion's contextual prompt writes into one 72-byte row per ID."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bench_eval as be
import cure_and_export_champion as cure
from associative_probe import nll
from hybrids import HybridState


def pack_table(keys, values, manifest):
    if keys.shape != (1024, 192) or values.shape != (1024, 48):
        raise ValueError("need Champion keys and values")
    if not (keys.abs() == 1).all() or not torch.isfinite(values).all() or values.abs().max() > 8:
        raise ValueError("invalid sign key or activation")
    # The Rust integer model packs bit 0 first, unlike the Python debug helper.
    bits = np.packbits((keys > 0).cpu().numpy(), axis=1, bitorder="little")
    codes = (values * 127 / 8).round().to(torch.int8).cpu().numpy().view(np.uint8)
    return b"GBKV1" + hashlib.sha256(manifest).digest() + np.concatenate([bits, codes], 1).tobytes()


def quantize(k, v):
    """Hard sign and symmetric int8 forward, straight-through gradients."""
    hk = torch.where(k >= 0, 1., -1.)
    hv = (v * 127 / 8).round().clamp(-127, 127) * 8 / 127
    return hk + (k - k.detach()), hv + (v - v.detach())


def verified_manifest(root):
    if (root / "tokenizer/gbllm_bpe.v2.json").read_bytes() != be.TOKENIZER_JSON.read_bytes():
        raise ValueError("wrong tokenizer")
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "ckpt"
        cure.bridge_hardened_export(root / "export", dest)
        manifest = (dest / "manifest.json").read_bytes()
    if manifest != (root / "ckpt/manifest.json").read_bytes():
        raise ValueError("checkpoint was not bridged from this export")
    return manifest


@torch.no_grad()
def train_table(root):
    manifest = verified_manifest(root)
    model = cure.load_champion_export(root / "export", torch.device("cuda"))
    model.requires_grad_(False)

    def build(ids):
        st = model.init_state(len(ids), ids.device)
        x, h = model.state_block.forward_sequence(F.embedding(ids, model.embedding), st.h)
        for block in model.blocks[:model.design.first_read + 1]:
            flat, _ = block(x.flatten(0, 1))
            x = flat.reshape_as(x)
        _, cache, _ = model.writer(x, st.cache)
        return h, cache

    # Average contextual writes on training rows. Three cold observations
    # supply a prior for rare tokens and preserve unseen tokens.
    _, cold = build(torch.arange(1024, device="cuda")[:, None])
    ks, vs = (z[:, -1].contiguous() * 3 for z in cold[:2])
    count = torch.full((1024, 1), 3., device="cuda")
    corpus = be.load_dataset().train
    samples = torch.tensor(corpus[:491520], device="cuda", dtype=torch.long).reshape(-1, 12)
    for rows in samples.split(1024):
        _, (keys, values, _) = build(rows)
        for dest, src in [(ks, keys), (vs, values)]:
            dest.index_add_(0, rows.flatten(), src[:, -12:].flatten(0, 1))
        count.index_add_(0, rows.flatten(), torch.ones(rows.numel(), 1, device="cuda"))

    torch.manual_seed(61)
    k = torch.nn.Parameter(torch.where(ks >= 0, 1., -1.) * 0.12)
    v = torch.nn.Parameter((vs / count * 127 / 8).round() * 8 / 127)
    opt = torch.optim.Adam([{"params": [k], "lr": 0.008}, {"params": [v], "lr": 0.015}])
    train = torch.tensor(corpus[600000:600000 + 512 * 400 * 16], device="cuda",
                         dtype=torch.long).reshape(400, 512, 16)
    for step, batch in enumerate(train):
        length = (5, 7, 12, 9)[step % 4]
        rows = batch[:, :length + 4]
        teacher = model(rows[:, :-1])[0][:, length - 1:]
        prefix = rows[:, :length - 1]
        h, (kb, vb, valid) = build(prefix)
        with torch.enable_grad():
            opt.zero_grad()
            kt, vt = quantize(k, v)
            cache = (torch.cat((kb[:, :1-length], kt[prefix]), 1),
                     torch.cat((vb[:, :1-length], vt[prefix]), 1), valid)
            logits = model(rows[:, length - 1:-1], HybridState(h, cache, None))[0]
            # Sum KL over vocabulary. Mean KL and CE over rows and four targets.
            kl = F.kl_div(logits.log_softmax(-1), teacher.softmax(-1), reduction="none").sum(-1).mean()
            ce = nll(logits, rows[:, length:]).mean()
            loss = kl + 0.5 * ce
            if not torch.isfinite(loss):
                raise ValueError("nonfinite distillation loss")
            loss.backward()
            opt.step()
        if (step + 1) % 50 == 0:
            print(f"step={step+1} kl={float(kl.detach())} ce={float(ce.detach())} "
                  f"total={float(loss.detach())}", flush=True)
    return pack_table(*quantize(k, v), manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with be.gpu_lock():
        payload = train_table(args.root)
    with args.output.open("xb") as f:
        f.write(payload)
