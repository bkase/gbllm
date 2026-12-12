# Prompt distillation and online memory on Recall Champion

[Measured results, hashes and per-prompt device traces](runs/associative_probe.json)

[Follow-up training, memory and emulator comparisons for Recall Fast](fast_refinement.md)

## A faster experimental cartridge

We tried replacing the three MoE blocks and projections used to write each
intermediate prompt token with a 72-byte lookup. The recurrent update still
runs at every step. The final prompt token and every generated token take the
full forward path and see the modified cache. This changes predictions. The
normal compiler retains the original contextual writes.

| Intermediate writes | Mean prefill (s) | START to output (s) | 18-token stress prefill (s) | 6-token CE | 12-token CE |
|---|---:|---:|---:|---:|---:|
| Exact | 19.194 | 19.727 | 60.079 | 2.1508 | 1.9933 |
| Cold lookup throughout | 8.231 | 8.764 | 8.981 | 2.1737 | 2.0406 |
| Cold lookup except last one | 11.469 | 12.002 | 12.112 | 2.1588 | 2.0271 |
| Cold lookup except last two | 14.054 | 14.587 | 15.309 | 2.1538 | 2.0191 |
| Distilled lookup throughout | 8.244 | 8.777 | 8.997 | 2.1524 | 2.0177 |

Timing uses the five original prompts with 24 sampled tokens per prompt at
1,048,576 M-cycles/s in the DMG emulator. The stress case is ABCDEFGHIJKLMNOPQR.
The one-token prompt Q skips the table and produced identical IDs. Each ROM
matched its own integer host and VRAM mirror on all seven prompts. Generation
remained about 7.65 s/token. The new table reuses the existing first-write
banks, keeping the 511-bank footprint, six generated head tiles and 32 KiB
cartridge RAM. Intermediate lookup UI route indicators are cold-token hints.

CE is mean negative log probability in nats over the 16 teacher-forced targets
after each prompt, lower is better. There are 504 new snippets per length.
The first prediction is more sensitive than this average suggests. For six
tokens its CE rose from 2.481 to 2.538 with distilled writes, and for twelve
from 2.021 to 2.138. Top predictions agreed with exact prefill 77.6% and
79.6% of the time respectively. This can change a whole sampled story.

**Training.** The cold table records each token's write from empty state.
For distillation we initialized keys by majority vote and values by averaging
contextual writes from 491,520 training tokens, with three cold observations
per ID. We froze the student, then trained only the table with Adam for 400
steps of 512 rows. Prompt lengths cycle through 5, 7, 12 and 9. Each row
contributes four continuation targets. The objective sums teacher-to-table KL
over the vocabulary and adds 0.5 times next-token CE, averaging both over rows
and targets. The teacher here is the same model with exact writes. Adam uses
0.008 for straight-through sign keys and 0.015 for straight-through int8
values. We used the final step. Intermediate diagnostics on the exploratory
split motivated the separate confirmation windows.

The bench-only file consists of ASCII GBKV1, the 32-byte checkpoint manifest
SHA-256 digest, then 1,024 rows of 24 key bytes (LSB first) and 48 int8
values in −127…127. The trainer verifies the source by rebuilding its bridge.
The ROM builder and integer probe check the bound manifest and shape.

## Learning which earlier events to trust

We recorded the integer model's final 192-dimensional normalized activations
and logits. For each prediction we looked back at up to 512 earlier predictions
and the successors already observed. We tried boosting those successors,
adding similarity-weighted historical softmax errors, and approximating errors
by the observed ID minus the top prediction with sign-only keys. A null memory
entry limits the strength of weak matches. Selection used eight lanes, tuning
similarity scale and update strength by next-token loss.

| Host experiment | CE, 98,304 targets | Top-1 | CE, 32,200 new targets |
|---|---:|---:|---:|
| Frozen integer model | 1.75518 | 56.192% | 1.77738 |
| Positive votes | 1.75454 | 56.190% | — |
| Dense errors | 1.75242 | 56.140% | — |
| Sign keys and sparse errors, 128 | 1.75436 | 56.156% | — |
| Sign keys and sparse errors, 512 | 1.75330 | 56.149% | — |
| Local calibration, 737 parameters | 1.75062 | 56.190% | 1.77245 |
| Local calibration, 1,057 parameters | 1.75051 | 56.183% | 1.77233 |
| Learned memory, 1,057 parameters | 1.73889 | 56.404% | 1.76087 |

The hand-written updates offered little gain and slightly reduced accuracy.
A shared two-hidden-layer network instead learned a logit correction for each
of the top 32 candidates. It sees local confidence, entropy and frequency plus
recent counts, suffix matches, similarity and observed versus expected votes.
The matched local control substitutes powers and nonlinear transforms of local
features. Other logits are unchanged. During fitting we group their total
probability into one class, which preserves the gradient. Selection uses this
grouped loss, evaluation uses full vocabulary CE.

Learned memory beat the matched control by 0.0116 nats on the primary split
and 0.0115 on confirmation. It beat the frozen model on all 48 primary lanes.
Confirmation top-1 was 55.71% versus 55.42% frozen. This is a single seed on
fiction. The adapter fit on 524,288 predictions from the base model's training
corpus, where confidence and errors may differ from unseen data. CUDA scatter
reductions can also vary slightly across runs.

This scorer runs only on the host. The batch implementation used 417 MiB
additional peak PyTorch allocation and 38.1 ms median on a GB10 to rescore
4 × 2,048 stored predictions, including feature construction and host transfer,
excluding base inference. It uses quadratic similarity matrices. The ROMs
above contain no online scorer. We evaluated the two ideas separately.

## Splits and reproduction

The validation stream uses 64 equal lanes. We drop lanes 0–7 to avoid TX640
selection. Within the remaining lanes the half-open range [10241,12290)
avoids the earlier 40-window benchmark and the previous 4,097-token tails.
The first eight remaining lanes select the host adapter epoch and kernel
settings. We report on the other 48. Confirmation uses [12290,12866) in all
56 lanes, starting fresh. Short prompt comparisons share their respective
online experiment's text, so their counts cannot be added. Content buckets
use the existing validation frequency mask only for reporting.

Use the training CUDA environment, the Sci-Fi assets and new output paths.

```bash
export PYTHONPATH=training:experiments/vsa-memory
base=$HOME/gbllm-spark/training/artifacts/student_scifi_recall_b5_split128_e27
out=target/associative
cargo build --release -p gbf-bench --bin probe-associative-memory --bin verify-interactive-subword
python experiments/vsa-memory/associative_probe.py "$base" "$out"
python experiments/vsa-memory/learned_recall.py "$base" "$out"
python experiments/vsa-memory/distill_prompt_table.py "$base" "$out/table.bin"
python experiments/vsa-memory/confirm_recall.py "$base" "$out" "$out/table.bin"
target/release/verify-interactive-subword "$base/ckpt" "$base/tokenizer/gbllm_bpe.v2.json" 24 \
  --experimental-kv "$out/table.bin" "$out/distilled.gb" \
  "Deep in the forest" "The ancient dragon" "The wizard cast" "The robot opened" "A spaceship landed" Q ABCDEFGHIJKLMNOPQR
python -m pytest -q experiments/vsa-memory/test_associative_probe.py
cargo test --release -p gbf-bench --test hopfield_rom_parity -- --include-ignored --nocapture
```

Use `--experimental-tail 0`, `1` or `2` in place of the table option and
its input path for the cold variants. Omit both the option and the output
filename for exact verification. The verifier only creates a new ROM after
all supplied prompts pass.
