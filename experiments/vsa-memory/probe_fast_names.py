"""Small counterfactual test. Change only one prompt token and score the same nine names."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import associative_probe as ap
import bench_eval as be

NAMES = ("Mia", "Leo", "Alex", "Kim", "Samuel", "Rita", "Lily", "Alice", "Maria")
CASES = (
    ("One day, {} went", " to the park. There,"),
    ("One day, {} was", " walking through the forest. Suddenly,"),
    ("My name is {}.", ' I am a robot."\n\n"Hello,'),
    ("This is {}.", ' Everyone smiled and said, "Hello,'),
    ("Hello, {}!", ' Welcome to the team!"\n\n"Thank you," said'),
    ("It was {} who", " found the key. The key was shiny and gold. Then"),
    ("Today, {} saw", " a little dog. The dog wagged its tail and ran to"),
    ("Then {} said", ', "I have an idea!"\n\n"What is it?" they asked'),
    ("Once, {} ran", " into the woods. The trees were tall and dark, but"),
    ("At last, {} was", " home. Everyone was happy to see"),
)


def name_scores(logits, ids):
    """Each row changes the input name. Columns cover the entire vocabulary."""
    scores = logits[:, ids]
    correct = torch.arange(len(ids))
    return dict(best_name=int((scores.argmax(1) == correct).sum()),
                best_token=int((logits.argmax(1) == torch.tensor(ids)).sum()),
                mean_probability=float(logits.softmax(1)[correct, ids].mean()),
                predictions=[NAMES[i] for i in scores.argmax(1)])


def validate_case(prompts, rows, prefix, ids):
    length = prefix.shape[1]
    changed = np.flatnonzero(np.ptp(rows, axis=0))
    if (max(len(p.encode("ascii")) for p in prompts) > 20
            or not np.array_equal(rows[:, :length], prefix)
            or rows.shape[1] - length >= 24 or len(changed) != 1
            or changed[0] >= length - 1 or not np.array_equal(rows[:, changed[0]], ids)):
        raise ValueError("template must change just one lookup token")


def probe(root, table):
    if (root / "tokenizer/gbllm_bpe.v2.json").read_bytes() != be.TOKENIZER_JSON.read_bytes():
        raise ValueError("wrong tokenizer")
    bpe = be.load_bpe()
    ids = [bpe.encode(" " + name) for name in NAMES]
    if any(len(row) != 1 for row in ids):
        raise ValueError("expected single-token names")
    ids = [row[0] for row in ids]
    cases = []
    for template, continuation in CASES:
        prompts = [template.format(name) for name in NAMES]
        prefix = np.array([bpe.encode(p) for p in prompts])
        rows = np.array([bpe.encode(p + continuation) for p in prompts])
        length = prefix.shape[1]
        validate_case(prompts, rows, prefix, ids)
        # features drops the final column as the unobserved target.
        inputs = np.column_stack((rows, ids))
        mode = f"kv={table}" if table else "exact"
        raw = ap.features(root / "ckpt", inputs, length, mode, 1)
        logits = torch.from_numpy(raw["logits"][:, -1])
        cases.append(dict(prompt=template, forced=continuation, **name_scores(logits, ids)))
    return dict(count=len(NAMES) * len(cases), names=NAMES, cases=cases,
                best_name=sum(c["best_name"] for c in cases),
                best_token=sum(c["best_token"] for c in cases),
                mean_probability=float(np.mean([c["mean_probability"] for c in cases])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(args.root, args.table), indent=2, allow_nan=False))
