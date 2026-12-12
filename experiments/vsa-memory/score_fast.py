"""Paired Recall Fast evaluation outside this run's selection lanes. Prior diagnostics used this corpus."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import associative_probe as ap
import bench_eval as be


KEYS = set(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?-':;()\"/\n")


def prompt_rows(lanes, bpe):
    """One word-aligned, typeable prompt per paragraph, at most 20 bytes.

    Use only the first 8192 IDs of each lane. Require a clean BPE boundary
    at a following space, and re-encode the prompt exactly as typed.
    """
    sep, = bpe.encode("\n\n")
    groups = defaultdict(list)
    for i, lane in enumerate(lanes[:, :8192]):
        for index in np.flatnonzero(lane == sep):
            row = lane[index + 1:index + 1 + 44]
            if len(row) < 44:
                continue
            end, prompt = 0, b""
            for j, token in enumerate(row[:21]):
                piece = bpe.token_bytes(int(token))
                if j >= 2 and piece.startswith(b" ") and bpe.encode(prompt.decode("ascii")) == row[:j].tolist():
                    end = j
                if len(prompt) + len(piece) > 20 or not set(piece) <= KEYS or b"\n" in piece:
                    break
                prompt += piece
            if end:
                groups[end].append((i, row[:end + 24]))
    return groups


def suite(data, bpe):
    width = len(data) // 64
    if data.ndim != 1 or width < 16384:
        raise ValueError("unexpected validation corpus")
    lanes = data[:64 * width].reshape(64, width)[16:]
    yield "typed", prompt_rows(lanes, bpe)
    for j, length in enumerate((6, 12)):
        rows = lanes[:, 8192 + j * 1024:8192 + (j + 1) * 1024].reshape(48, 32, 32)
        yield f"fixed_{length}", {length: [(i, r[:length + 16]) for i, block in enumerate(rows)
                                            for r in block]}
    # Start from empty state at the beginning of each 2,049-token tail.
    yield "continuous", {1: [(i, row[-2049:]) for i, row in enumerate(lanes)]}


def sample_hash(groups):
    """Bind paired totals to the ordered IDs, prefix boundary and lane assignments."""
    digest = hashlib.sha256()
    for length, pairs in sorted(groups.items()):
        for lane, row in pairs:
            digest.update(np.asarray([length, lane, len(row)], dtype="<u4").tobytes())
            digest.update(np.asarray(row, dtype="<u2").tobytes())
    return digest.hexdigest()


def repeat_masks(rows, length, content):
    """The final prompt token has an ordinary write. Only earlier slots use lookup."""
    targets = rows[:, length:]
    matches = targets[:, :, None] == rows[:, None, :length]
    return {"prompt_content": content[targets] & matches.any(-1),
            "lookup_content": content[targets] & matches[:, :, :-1].any(-1)}


def score(root, table, groups, content, jobs, exact=False):
    totals = defaultdict(lambda: np.zeros((48, 3), dtype=np.float64))
    for length, pairs in sorted(groups.items()):
        lane_ids = np.array([i for i, row in pairs])
        rows = np.stack([row for _, row in pairs])
        result = ap.features(root / "ckpt", rows, length, "exact" if exact else f"kv={table}", jobs)
        logits = torch.from_numpy(result["logits"])
        targets = torch.from_numpy(rows[:, length:]).long()
        loss = ap.nll(logits, targets).numpy()
        if not np.isfinite(loss).all():
            raise ValueError("nonfinite integer-probe loss")
        hits = (logits.argmax(-1) == targets).numpy()
        masks = {"all": np.ones_like(hits)}
        if length > 1:
            pos = np.arange(hits.shape[1])
            masks["first"] = pos == 0
            masks["first4"] = pos < 4
            masks["later"] = pos >= 4
            masks.update(repeat_masks(rows, length, content))
        else:
            dist = be._last_occurrence_distance(torch.from_numpy(rows).long()).numpy()[:, 1:]
            masks["distant"] = content[targets.numpy()] & (dist >= 64) & (dist <= 255)
        for key, mask in masks.items():
            mask = np.broadcast_to(mask, hits.shape)
            values = np.stack([mask.sum(1), (loss * mask).sum(1, dtype=np.float64),
                               (hits & mask).sum(1)], axis=1)
            np.add.at(totals[key], lane_ids, values)
    return totals


def summary(totals, baseline=None):
    result = {}
    for key, a in totals.items():
        n, losses, correct = a.sum(0)
        if not n:
            continue
        row = dict(count=int(n), ce=losses/n, top1=correct/n)
        if baseline is not None:
            ref = baseline[key]
            if not np.array_equal(a[:, 0], ref[:, 0]):
                raise ValueError("mismatched paired samples")
            idx = np.random.default_rng(73).integers(0, len(a), (5000, len(a)))
            denom = a[idx, 0].sum(1)
            change = (a[:, 1] - ref[:, 1])[idx].sum(1)
            row["delta_ce_ci95"] = np.percentile(change[denom > 0] / denom[denom > 0],
                                                [2.5, 97.5]).tolist()
            row["lower_ce_lanes"] = int((a[:, 1] < ref[:, 1]).sum())
        result[key] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--jobs", type=int, default=14)
    args = p.parse_args()
    if args.jobs <= 0 or args.out.suffix != ".json":
        p.error("expected positive job count and a .json output")
    if (args.model / "tokenizer/gbllm_bpe.v2.json").read_bytes() != be.TOKENIZER_JSON.read_bytes():
        p.error("wrong tokenizer")
    data = be.load_dataset()
    report = {"manifest": hashlib.sha256((args.model / "ckpt/manifest.json").read_bytes()).hexdigest(),
              "table": None if args.exact else hashlib.sha256(args.table.read_bytes()).hexdigest(),
              "validation": hashlib.sha256(data.val.tobytes()).hexdigest()}
    arrays = {}
    report["samples"] = {}
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if reference["validation"] != report["validation"]:
            p.error("mismatched validation streams")
        ref = np.load(args.reference.with_suffix(".npz"))
    for name, groups in suite(data.val, be.load_bpe()):
        report["samples"][name] = sample_hash(groups)
        if args.reference and reference["samples"][name] != report["samples"][name]:
            p.error(f"mismatched samples for {name}")
        totals = score(args.model, args.table, groups, be.entity_token_mask(), args.jobs, args.exact)
        arrays.update({name + key: value for key, value in totals.items()})
        baseline = {key: ref[name + key] for key in totals} if args.reference else None
        report[name] = summary(totals, baseline)
        print(name, report[name]["all"], flush=True)
    np.savez(args.out.with_suffix(".npz"), **arrays)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
