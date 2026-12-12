"""Train the quantized student on the actual Recall Fast prompt path."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F

import bench_eval as be
import cure_and_export_champion as cure
from associative_probe import nll
from distill_prompt_table import pack_table, quantize, verified_manifest
from hybrids import HybridState


def unpack_table(raw, manifest, device):
    if len(raw) != 37 + 1024 * 72 or raw[:37] != b"GBKV1" + hashlib.sha256(manifest).digest():
        raise ValueError("wrong checkpoint or malformed GBKV1 table")
    rows = np.frombuffer(raw[37:], dtype=np.uint8).reshape(1024, 72)
    bits = np.unpackbits(rows[:, :24], axis=1, bitorder="little")
    codes = rows[:, 24:].view(np.int8)
    if (codes == -128).any():
        raise ValueError("invalid value code")
    keys = torch.tensor(bits, dtype=torch.float32, device=device) * 2 - 1
    values = torch.tensor(codes, dtype=torch.float32, device=device) * (8 / 127)
    return keys, values


def fast_forward(model, inputs, length, table):
    """Initialize from empty state, then predict from the final prompt ID onward."""
    if not 1 <= length <= min(inputs.size(1), model.hcfg.cache_len + 1):
        raise ValueError("invalid prompt length")
    if length == 1:
        return model(inputs)
    prefix = inputs[:, :length - 1]
    state = model.init_state(len(prefix), inputs.device)
    _, h = model.state_block.forward_sequence(F.embedding(prefix, model.embedding), state.h)
    keys, values = table
    cache, _ = model._append(state.cache, keys[prefix], values[prefix])
    return model(inputs[:, length - 1:], HybridState(h, cache, None))


def selection_rows(data, device):
    # Reserve lanes 8..15 for checkpoint selection. Targets in lanes 16..63
    # never participate. Each sequence is an independent, empty-state start.
    width = len(data) // 64
    # Teacher selection consumed the first 131073 tokens.
    if data.ndim != 1 or width < 16384 or 8 * width < 131073:
        raise ValueError("unexpected validation corpus")
    lanes = data[:64 * width].reshape(64, width)[8:16]
    return torch.tensor(lanes[:, :16384].copy(), device=device, dtype=torch.long)


@torch.no_grad()
def evaluate(model, table, lanes, check_stream=True):
    model.eval()
    report = {}
    for name, length, targets, offset, size, batch in [
        ("short", 6, 16, 0, 4096, 256), ("long", 12, 16, 4096, 4096, 256),
        ("control", 1, 127, 8192, 8192, 64),
    ]:
        width = length + targets
        rows = lanes[:, offset:offset + size // width * width].reshape(-1, width)
        loss = []
        for x in rows.split(batch):
            logits = fast_forward(model, x[:, :-1], length, table)[0]
            loss.append(nll(logits, x[:, length:]))
        ce = torch.cat(loss)
        report[name] = dict(first=float(ce[:, 0].mean()), first4=float(ce[:, :4].mean()),
                            all=float(ce.mean()))
    report["score"] = sum(
        0.25 * report[name]["first4"] + 0.25 * report[name]["all"] for name in ("short", "long")
    )
    if check_stream:
        state = None
        losses = []
        for start in range(8192, 10240, 256):
            x = lanes[:, start:start + 257]
            logits, state, _ = model(x[:, :-1], state)
            losses.append(nll(logits, x[:, 1:]))
        report["stream"] = float(torch.cat(losses, 1).mean())
    model.train()
    return report


def eligible(record, baseline):
    if "stream" in baseline:
        return record["stream"] <= baseline["stream"] + 0.005
    return record["control"]["all"] <= baseline["control"]["all"] + 0.005


def schedule(step, openings):
    # Each row is (prompt length, targets to predict, batch size).
    if openings:
        return ((6, 16, 256), (1, 160, 48), (12, 16, 256), (4, 24, 192),
                (1, 128, 64), (8, 24, 192), (1, 192, 48), (5, 16, 256))[step % 8]
    return ((6, 16, 256), (12, 16, 256), (4, 24, 192), (1, 128, 64),
            (9, 16, 256), (16, 16, 256), (3, 24, 192), (1, 192, 48))[step % 8]


def opening_positions(ids, separator, max_width):
    starts = (ids == separator).nonzero(as_tuple=True)[0] + 1
    starts = starts[starts + max_width <= len(ids)]
    if not len(starts):
        raise ValueError("no complete paragraph starts")
    return starts


def prompt_recall(nats, inputs, targets, mask, length):
    """Mean over every target, giving extra weight only to repeated lookup content."""
    lookup = inputs[:, None, :length - 1]
    repeated = (lookup == targets[:, :, None]).any(-1)
    return (nats * mask[targets] * repeated).mean()


def objective(logits, teacher, inputs, targets, mask, length, aux, boost=False, recall_weight=1.):
    """CE and temperature-scaled KL reduce vocabulary, then mean batch and time."""
    nats = nll(logits, targets)
    ce = nats.mean()
    early = nats[:, :4].mean()
    kl = cure.distill_loss(logits, teacher, 2.)
    if length == 1:
        repeat = cure.recall_loss(nats, inputs, targets, mask)
    elif boost:
        repeat = prompt_recall(nats, inputs, targets, mask, length)
    else:
        repeat = ce.new_zeros(())
    weight = recall_weight if length == 1 else (8. if boost else 0.)
    loss = ce + 0.45 * kl + aux + weight * repeat + (0.35 * early if length > 1 else 0.)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    return loss, ce, early, kl, repeat


def freeze_projections(model):
    """Keep the tied embedding/head, scales, read temperatures and recency biases trainable."""
    for name, parameter in model.named_parameters():
        if name.endswith(".weight"):
            parameter.requires_grad_(False)


def train(args):
    dev = torch.device("cuda")
    cure.seed_everything(args.seed)
    model = cure.load_cured(args.base / "student.pt", dev)
    manifest = verified_manifest(args.base)
    restored = cure.load_champion_export(args.base / "export", dev)
    if cure.max_logit_diff(model, restored, dev, lanes=4, seq_len=64) != 0:
        raise ValueError("source student and export disagree")
    del restored
    k0, v0 = unpack_table(args.table.read_bytes(), manifest, dev)
    k = torch.nn.Parameter(k0 * 0.06)
    v = torch.nn.Parameter(v0)
    teacher = be.load_teacher(dev, source=args.teacher)
    dataset = be.load_dataset()
    select = selection_rows(dataset.val, dev)
    train_ids = torch.tensor(dataset.train, dtype=torch.long, device=dev)
    if args.openings:
        separator, = be.load_bpe().encode("\n\n")
        openings = opening_positions(train_ids, separator, 32)
    content = np.bincount(dataset.train, minlength=1024)
    mask = torch.from_numpy(be.content_mask(content / content.sum())).to(dev)
    if args.freeze_projections:
        freeze_projections(model)
    opt = cure.build_adamw(model, lr=args.lr, weight_decay=0.01, device=dev)
    table_opt = torch.optim.Adam([{"params": [k]}, {"params": [v]}])
    generator = torch.Generator(device=dev).manual_seed(args.seed)
    curve = []
    if args.carry:
        stream = cure.iter_bptt_batches(dataset.train, 256, 32)
        state = previous = None
    best = float("inf")
    for step in range(args.steps + 1):
        if step % args.interval == 0 or step == args.steps:
            rec = evaluate(model, quantize(k, v), select, not args.short_control)
            rec["step"] = step
            curve.append(rec)
            print(json.dumps(rec, allow_nan=False), flush=True)
            if eligible(rec, curve[0]) and rec["score"] < best:
                best = rec["score"]
                torch.save(dict(step=step, state_dict=model.state_dict(),
                                table=tuple(x.detach() for x in quantize(k, v))),
                           args.out / "candidate.pt")
            (args.out / "curve.json").write_text(json.dumps(curve, indent=2, allow_nan=False))
        if step == args.steps:
            break
        # Interleave the actual short-prompt path with longer unmodified
        # sequences. The latter exercise both memory writes and distant recall.
        carried = args.carry and step % 8 not in (0, 2, 5)
        if carried:
            length = 1
            try:
                xb, yb = next(stream)
            except StopIteration:
                stream = cure.iter_bptt_batches(dataset.train, 256, 32)
                state = previous = None
                xb, yb = next(stream)
            x, y = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
        else:
            length, targets, batch = schedule(step, args.openings)
            width = length + targets
            starts = torch.randint(len(train_ids) - width + 1, (batch, 1), generator=generator, device=dev)
            if args.openings and length > 1:
                # Half the short rows start after a paragraph break. It need
                # not be a story boundary, so we never infer a reset at runtime.
                idx = torch.randint(len(openings), (batch // 2,), generator=generator, device=dev)
                starts[:batch // 2, 0] = openings[idx]
            rows = train_ids[starts + torch.arange(width, device=dev)]
            x, y = rows[:, :-1], rows[:, length:]
        scale = cure.lr_at(step, args.steps, 1., 0.08, min(50, args.steps // 5))
        for group in opt.param_groups:
            group["lr"] = scale * args.lr
        for group, lr in zip(table_opt.param_groups, (0.002, 0.006), strict=True):
            group["lr"] = scale * lr
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if carried and previous is not None:
                t = teacher(torch.cat((previous, x), 1))[:, -x.size(1):]
            else:
                t = teacher(x)[:, length - 1:]
        opt.zero_grad(set_to_none=True)
        table_opt.zero_grad(set_to_none=True)
        if carried:
            logits, new_state, aux = model(x, state)
            state, previous = be.detach_state(new_state), x
        else:
            logits, _, aux = fast_forward(model, x, length, quantize(k, v))
        loss, ce, early, kl, repeat = objective(
            logits, t, x, y, mask, length, aux, args.prompt_recall, args.recall_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_((k, v), float("inf"), error_if_nonfinite=True)
        opt.step()
        table_opt.step()
        if (step + 1) % 25 == 0:
            print(f"step={step+1} length={length} ce={ce.item():.5f} early={early.item():.5f} "
                  f"kl={kl.item():.5f} aux={aux.item():.5f} repeat={repeat.item():.5f} "
                  f"loss={loss.item():.5f}", flush=True)


@torch.no_grad()
def export_run(base, out, device="cpu"):
    """Export the selected student and bind its matching table to the new manifest."""
    saved = torch.load(out / "candidate.pt", map_location=device, weights_only=True)
    curve = json.loads((out / "curve.json").read_text())
    if saved["step"] == 0:
        raise ValueError("no checkpoint improved on the initial model within the control limit")
    if saved["step"] != min(
        (r for r in curve if eligible(r, curve[0])),
        key=lambda r: r["score"],
    )["step"]:
        raise ValueError("selected checkpoint mismatch")
    metadata = dict(name="fast_champion", design=asdict(cure.DESIGN), best_step=saved["step"])
    model = cure.load_cured(base / "student.pt", device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    torch.save(dict(state_dict=model.state_dict(), cfg_meta=metadata), out / "student.pt")
    cure.export_champion(model, out / "export", metadata)
    model.to(device)
    restored = cure.load_champion_export(out / "export", device)
    cure.bridge_hardened_export(out / "export", out / "ckpt")
    (out / "tokenizer").mkdir()
    shutil.copyfile(be.TOKENIZER_JSON, out / "tokenizer/gbllm_bpe.v2.json")
    manifest = verified_manifest(out)
    table = pack_table(*saved["table"], manifest)
    read_back = unpack_table(table, manifest, device)
    if not all(torch.equal(a, b) for a, b in zip(saved["table"], read_back, strict=True)):
        raise ValueError("prompt table changed on reload")
    drift = cure.max_logit_diff(model, restored, device, lanes=4, seq_len=64)
    rows = selection_rows(be.load_dataset().val, device)[:, :32]
    for length in (1, 6, 12):
        expected = fast_forward(model, rows, length, saved["table"])[0]
        actual = fast_forward(restored, rows, length, read_back)[0]
        if not torch.equal(expected, actual) or not torch.isfinite(actual).all():
            raise ValueError("fast path export mismatch")
    if drift != 0:
        raise ValueError("carried logits changed on reload")
    (out / "fast.bin").write_bytes(table)
    print("verified export", saved["step"], hashlib.sha256(table).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--freeze-projections", action="store_true",
                        help="freeze linear and router weights, keep tied embedding trainable")
    parser.add_argument("--prompt-recall", action="store_true",
                        help="add 8 times masked lookup-repeat CE on short batches")
    parser.add_argument("--recall-weight", type=float, default=1.,
                        help="multiplier for repeat loss on uninterrupted updates")
    parser.add_argument("--short-control", action="store_true",
                        help="reproduce the initial 127-target guard instead of checking 2048 targets")
    parser.add_argument("--carry", action="store_true",
                        help="replace five of eight updates with 256-token carried training windows")
    parser.add_argument("--openings", action="store_true")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.000024)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if args.steps < 5 or args.interval < 1 or not 0 <= args.lr < float("inf"):
        parser.error("invalid step count, interval or rate")
    if not 0 <= args.recall_weight < float("inf"):
        parser.error("invalid recall weight")
    args.out.mkdir(parents=True)
    (args.out / "recipe.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with be.gpu_lock():
        train(args)
        export_run(args.base, args.out)
