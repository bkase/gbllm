# Refining Recall Fast

[Measurements, recipes, hashes and cartridge samples](runs/fast_refinement.json)

**Use Memory, step 300, for the balanced experimental ROM.** It improves
prediction on paragraph starts, arbitrary token windows, continuous text
and distant repeats. It uses the same runtime and 511 banks as the original
Fast. The full model still processes the final prompt token and each
generated token. Openings gave the best short continuations by average
next-token loss but hurt long passages and name retention.

## Integer prediction

| Run | Opening top 1 | First token | Opening CE | 6-ID CE | 12-ID CE | Continuous CE | Distant CE | Name /90 | Vocab /90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Fast | 50.48% | 23.98% | 2.0383 | 2.1423 | 2.0452 | 1.7558 | 3.1213 | 68 | 6 |
| Original Exact | 50.71% | 26.04% | 2.0270 | 2.1359 | 2.0185 | 1.7558 | 3.1213 | 65 | 13 |
| Joint | 52.80% | 27.34% | 1.9140 | 2.0031 | 1.9450 | 1.8237 | 3.3485 | 54 | 4 |
| Openings | 53.94% | 30.52% | 1.8673 | 2.0161 | 1.9496 | 1.7872 | 3.2574 | 49 | 1 |
| Scales | 52.28% | 26.42% | 1.9561 | 2.0863 | 2.0050 | 1.7454 | 3.1697 | 62 | 4 |
| Boost | 52.18% | 26.86% | 1.9583 | 2.0886 | 2.0037 | 1.7427 | 3.1588 | 67 | 10 |
| Memory | 52.02% | 26.64% | 1.9654 | 2.0889 | 2.0068 | 1.7455 | 3.0951 | 65 | 11 |

CE is mean next-token cross-entropy in nats, lower is better. The paired
change for Memory versus Original Fast was −0.0729 on openings (95% lane
interval −0.0758 to −0.0699), −0.0103 on uninterrupted text (−0.0126 to
−0.0082), and −0.0262 on distant content (−0.0419 to −0.0099). Scales and
Boost both improved continuous loss but worsened distant loss. Memory
improved continuous top-1 accuracy from 56.13% to 56.45% and distant
accuracy from 30.57% to 31.08%.

Name sensitivity is mixed. Memory won 65 of 90 nine-way comparisons versus
68 for Original Fast, while the correct name won across the full vocabulary
11 times versus 6. Mean probability on that name rose from 6.22% to 7.33%.
These are diagnostics on ten templates, with no general memory claim.

## Device measurements

| Run | Original five prefill | All 12 prefill | All 12 steady | 18-ID prefill |
|---|---:|---:|---:|---:|
| Original Fast | 8.244 | 8.269 | 7.653 | 8.997 |
| Joint | 8.217 | 8.247 | 7.654 | 8.964 |
| Openings | 8.261 | 8.252 | 7.649 | 8.981 |
| Scales | 8.251 | 8.248 | 7.651 | 8.997 |
| Boost | 8.274 | 8.268 | 7.650 | 8.997 |
| Memory | 8.264 | 8.259 | 7.648 | 8.997 |

Times are seconds, measured in the DMG emulator at 1,048,576 M-cycles/s.
Steady means seconds per generated token after the first. All 12 prompts
per ROM matched the corresponding host token IDs and rendered pages, with
23 steady intervals each, completion, idle return and prompt reset. These
are fixed-seed sampled outputs. Timing varies with expert routing and the
sampled text. Treat the small changes as comparable speed.

The continuation for **The ancient dragon** shows the effect in one
24-token sample. Original Fast introduces Samuel without context. Memory
keeps the dragon in the scene. Other samples still repeat or end mid-word.

> The ancient dragon appeared, and Samuel felt a warm glow inside. They shared stories of their lives, and Samuel felt a

> The ancient dragon appeared, its eyes glowing with wisdom. "You seek the truth," it said.

## What changed during training

Starting from [the original Recall Fast](associative_probe.md), each short row
runs the actual prompt algorithm. Advance the recurrent state over the prefix,
insert straight-through sign keys and symmetric int8 values for those IDs, then
process the last prompt token and the continuation normally. The ordinary
student, compiler and lookup file format stay compatible. Every student gets
its own table bound to its manifest. The loader rejects a mismatched manifest digest.

* **Joint** updated the whole student and table with random training windows,
  using six short and two uninterrupted batches per eight updates.
* **Openings** used five short and three uninterrupted batches. Half of
  each short batch starts after a double newline. These can be paragraph or
  story starts. No runtime reset is inferred.
* **Carry** kept three short batches per eight updates, with prompt lengths
  6, 12 and 8. Five updates ran on 32 training streams over consecutive
  256-token chunks. The student carries detached state across those chunks.
  The TX640 teacher also sees the preceding 256 tokens when available.
  These variants differ in schedule, context and selection criteria.
* **Scales** used the carried schedule and froze all linear projection and
  router weights. The tied input embedding and output head, scales, read
  temperatures, recency biases and prompt table remained trainable.
* **Boost** used the same setup as Scales and added eight times the mean
  masked CE on content IDs seen in a lookup slot. The denominator includes
  all target positions. The last prompt ID runs normally, so it is excluded
  from this mask. Content classes for optimization use training frequencies.
* **Memory** kept the Boost prompt weight of eight and multiplied the
  uninterrupted repeat loss by 2.5. It ran for 400 steps versus Boost’s 500.

The objective averages next-token CE and adds 0.45 times teacher-to-student
KL at temperature 2 (including the temperature-squared factor), plus the
student's existing auxiliary term. Both losses reduce over vocabulary then
average over rows and targets. Short updates add 0.35 times mean CE on the
first four targets. Uninterrupted updates add the existing within-window
content repeat loss with extra weights 0.25 for gaps 16–63 and 1 for 64–255 before applying the run multiplier.
The table uses Adam with peak rates 0.002 for keys and 0.006 for values.
The student uses AdamW. Rates follow the same warmup and cosine schedule.
The saved recipes give student rates and step counts.

## Reading the measurements

Selection used validation lanes 8–15 out of 64. Every 100 steps, average the
four mean losses for 6- and 12-token starts over the first four and all 16
targets. Take the lowest score within 0.005 nats of the starting control.
Joint and Openings used a 127-target control that missed a long-text
regression. The default control now carries state for 2,048 targets. Carry
failed it at every nonzero checkpoint, so there is no Carry ROM. The original
student starts each run at step zero and remains eligible.

The integer probe runs on lanes 16–63. These are separate from this round's
checkpoint selection but have been used in previous diagnostics. The results
informed subsequent experiments, including Boost and Memory. This is one training seed
on the same fiction corpus. The paired 95% intervals resample 48 evaluation
lanes 5,000 times and exclude training variance.

* The first 8,192 tokens per lane supply 4,129 paragraph starts. Choose the
  longest keyboard-compatible prompt up to 20 ASCII bytes with at least two
  IDs, exact re-encoding and a space at the next token. Predict 24 targets
  with the real preceding tokens supplied. The word-boundary filter affects
  the first prediction. There were only 45 repeated prompt content targets
  here including the final prompt token. Only 31 matched an earlier lookup
  slot. Both counts are too small to establish a recall improvement.
* The following 2,048 tokens per lane supply 1,536 fixed-stride windows
  per length with 16 targets each. These fixed-stride slices can start inside
  words or exceed the keyboard cap. They check whether gains extend beyond
  paragraph openings.
* The final 2,049 tokens per lane test uninterrupted prediction from empty
  state with ordinary writes. Distant content counts 1,763 targets whose
  last occurrence was 64–255 tokens earlier. Content for evaluation uses the
  existing validation-frequency mask.
* The name diagnostic changes one lookup ID across nine single-token names
  in ten hand-written templates, then feeds an identical continuation. It
  reports how often the original name ranks first among those nine, and
  separately how often it wins across all 1,024 IDs. This small, exploratory
  check measures sensitivity to the prompt. A name need not be the only
  natural next word.

## Reproduce

Use a fresh output directory and the training CUDA environment with the Sci-Fi
corpus, tokenizer, adapted TX640 and original Recall Fast assets.

```bash
export PYTHONPATH=training:experiments/vsa-memory OMP_NUM_THREADS=4
art=$HOME/gbllm-spark/training/artifacts
base=$art/student_scifi_recall_b5_split128_e27
table=$art/recall_associative_experiments/rom/learned.bin
teacher=$art/teacher_scifi_tx640_context512/best
out=target/fast-replay
scripts=experiments/vsa-memory
mkdir -p "$out"
cargo build --release -p gbf-bench --bin probe-associative-memory --bin verify-interactive-subword
python "$scripts/score_fast.py" "$base" "$table" "$out/before.json"
python "$scripts/score_fast.py" "$base" "$table" "$out/exact.json" --exact --reference "$out/before.json"
python "$scripts/probe_fast_names.py" "$base" --table "$table"
python "$scripts/probe_fast_names.py" "$base"
for name in before joint openings scales boost memory; do
  case $name in
    before) set -- ;;
    joint) set -- --short-control ;;
    openings) set -- --short-control --openings --lr 0.000018 ;;
    scales|boost|memory)
      set -- --carry --openings --freeze-projections --steps 500 --lr 0.00012
      if [ "$name" != scales ]; then set -- "$@" --prompt-recall; fi
      if [ "$name" = memory ]; then
        set -- --carry --openings --freeze-projections --steps 400 --lr 0.00012 --prompt-recall --recall-weight 2.5
      fi ;;
  esac
  if [ "$name" = before ]; then
    run=$base
    kv=$table
  else
    run="$out/$name"
    kv="$run/fast.bin"
    python "$scripts/refine_fast.py" "$base" "$table" "$run" --teacher "$teacher" "$@"
    python "$scripts/score_fast.py" "$run" "$kv" "$out/$name.json" --reference "$out/before.json"
    python "$scripts/probe_fast_names.py" "$run" --table "$kv"
  fi
  target/release/verify-interactive-subword "$run/ckpt" "$run/tokenizer/gbllm_bpe.v2.json" 24 \
    --experimental-kv "$kv" "$out/$name.gb" "Deep in the forest" "The ancient dragon" \
    "The wizard cast" "The robot opened" "A spaceship landed" Q ABCDEFGHIJKLMNOPQR \
    "Mia held a key" "Leo found a map" "The alien said" "In a magic garden" "A robot named Kim"
done
python -m pytest -q "$scripts/test_refine_fast.py" "$scripts/test_associative_probe.py" "$scripts/test_contextual_targets.py"
```

To reproduce the rejected run, use `--carry --openings --lr 0.000018` with
the default 800 steps. The trainer refuses to export if step zero wins.
GPU reductions can vary across runs. The report includes the original run
hashes, checkpoint curves, paired sample digests, generated text and device
token IDs.

The run records normalize the command-line flags as the trainer evolved.
Scales used the earlier name `--freeze-matrices` for the same filter on
parameters ending in `.weight`. Its tied embedding was trainable. The first
two runs predated the longer guard. The integer comparisons use the final
sample identities. For runs completed before the lookup-only metric was
added, we rescored every row with a content repeat and reproduced the
original per-lane prompt-content totals exactly before adding that subset.
