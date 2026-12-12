"""Score the reserved tail of each validation lane through the Rust integer gate."""

import argparse
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def summarize(results):
    size = sum(n for n, _, _ in results)
    positions = len(results) * 4096
    return {
        "positions": positions,
        "target_bytes": size,
        "bpb": sum(n * b for n, b, _ in results) / size,
        "top1": sum(c for _, _, c in results) / positions,
    }


def recall_scores(lanes, scores, content):
    """Group teacher-forced integer predictions by nearest prior occurrence."""
    buckets = {"first": [], "16_63": [], "64_127": [], "128_255": [], "64_255": []}
    for lane, predictions in zip(lanes, scores, strict=True):
        last = {int(lane[0]): 0}
        for pos, (target, result) in enumerate(zip(lane[1:], predictions, strict=True), 1):
            distance = pos - last[target] if target in last else 0
            last[target] = pos
            if not content[target]:
                continue
            if distance == 0:
                buckets["first"].append(result)
            elif 16 <= distance < 64:
                buckets["16_63"].append(result)
            elif 64 <= distance < 256:
                buckets["64_255"].append(result)
                buckets["64_127" if distance < 128 else "128_255"].append(result)
    return {key: {"count": len(rows), "ce": float(np.mean(rows, axis=0)[0]),
                  "top1": float(np.mean(rows, axis=0)[1])}
            for key, rows in buckets.items() if rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument(
        "--selection-prefix", type=int, default=0,
        help="Also score lanes wholly beyond this many validation tokens used by the teacher.",
    )
    parser.add_argument("--recall", action="store_true",
                        help="Report continuous-lane integer recall on the selected tails.")
    args = parser.parse_args()
    if args.recall and args.selection_prefix <= 0:
        parser.error("--recall requires a positive --selection-prefix to exclude teacher selection")
    # The 40-batch GPU benchmark touches positions 0..10240 inclusive.
    data = np.load(args.validation, mmap_mode="r")
    width = len(data) // 64
    if data.ndim != 1 or width - 4097 <= 40 * 256:
        parser.error(
            "need a flat validation stream with disjoint selection and scoring windows"
        )
    first = (args.selection_prefix + width - 1) // width
    if args.selection_prefix < 0 or first >= 64:
        parser.error("selection prefix must leave at least one complete lane")
    lanes = data[: 64 * width].reshape(64, width)[:, -4097:]
    if args.recall:
        import bench_eval as be

        if (args.bridge / "tokenizer/gbllm_bpe.v2.json").read_bytes() != be.TOKENIZER_JSON.read_bytes():
            parser.error("recall requires the Sci-Fi tokenizer")
        frequencies = np.bincount(data, minlength=be.load_dataset().vocab_size) / data.size
        content = be.content_mask(frequencies)
    with tempfile.TemporaryDirectory() as tmp:

        def score(i):
            path = Path(tmp) / f"{i}.npy"
            np.save(path, lanes[i])
            cmd = ["target/release/moe-quality-gate", args.bridge, path, "4096"]
            if args.recall and i >= first:
                cmd.append("--token-scores")
            output = subprocess.check_output(cmd, text=True)
            predictions = [(float(nats), int(correct)) for _, nats, correct in
                           (line.split() for line in output.splitlines() if line.startswith("int_token "))]

            def field(name):
                return re.search(rf"\b{name}=([0-9.]+)", output)[1]

            size = int(field("target_bytes"))
            bpb = float(field("deployed_int_bits_per_raw_byte"))
            correct = int(field("deployed_int_top1_correct"))
            if args.recall and i >= first:
                # Cross-check the chronological output against the aggregate gate.
                bits = sum(nats for nats, _ in predictions) / np.log(2)
                if (len(predictions) != 4096 or abs(bits / size - bpb) > 0.00000051
                        or sum(hit for _, hit in predictions) != correct):
                    raise ValueError(f"inconsistent integer token scores for lane {i}")
            return predictions, (size, bpb, correct)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            scores, results = zip(*pool.map(score, range(64)))
    report = {**summarize(results), "lanes": results}
    if first:
        report["after_selection"] = {"first_lane": first, **summarize(results[first:])}
    if args.recall:
        report["selection_prefix"] = args.selection_prefix
        report["integer_recall"] = recall_scores(lanes[first:], scores[first:], content)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
