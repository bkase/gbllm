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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument(
        "--selection-prefix", type=int, default=0,
        help="Also score lanes wholly beyond this many validation tokens used by the teacher.",
    )
    args = parser.parse_args()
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
    with tempfile.TemporaryDirectory() as tmp:

        def score(i):
            path = Path(tmp) / f"{i}.npy"
            np.save(path, lanes[i])
            output = subprocess.check_output(
                ["target/release/moe-quality-gate", args.bridge, path, "4096"],
                text=True,
            )

            def field(name):
                return re.search(rf"\b{name}=([0-9.]+)", output)[1]

            return (
                int(field("target_bytes")),
                float(field("deployed_int_bits_per_raw_byte")),
                int(field("deployed_int_top1_correct")),
            )

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(score, range(64)))
    report = {**summarize(results), "lanes": results}
    if first:
        report["after_selection"] = {"first_lane": first, **summarize(results[first:])}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
