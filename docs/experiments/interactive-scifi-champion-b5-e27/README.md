# Interactive Sci-Fi & Fantasy 5-Block E=27 Split-Head L128 Hopfield Cartridge

> **Status: verified end-to-end production-style ROM artifact with the "Pocket Oracle" UI, deployed integer quality gate, 5-prompt bit-exact host-vs-ROM parity (token IDs and the whole VRAM story page), JOYP-only `gbf-debug` acceptance, and a real emulator-recorded DMG video.**

This cartridge replaces the 6th FFN block of the previous 27-expert MoE flagship with **Extended Shift-Based Decays** (`[128, 224, 248, 252]` -> half-lives `21.8` & `44.0` tokens) and a **Mid-Stack Split-Head Dual-Read 128-Token Binary-Key Modern Hopfield Cache** (2 recency-biased heads + 2 zero-bias pure-content heads, written after block 2, read at blocks 2 & 4 in 32 KiB MBC5 SRAM banks 1–2).

Compared to the previous 28k-step 6-block E=27 flagship, this 15.5k-step 5-block Champion delivers **both** dramatically higher intelligence (**`-0.140 nats`** carried Hard-QAT CE, **`-0.0625 bpb`** deployed Game Boy integer quality gate, **`-1.444 nats`** mid-range entity recall) **and** faster steady generation (**`9.855 s/token`** mean with the animated UI vs `10.611 s/token` on a stock 4.194 MHz DMG) in **`506 / 512` ROM banks** (all **6/6 generated `POP`-stream head tiles**).

![Game Boy DMG framebuffer at THE END after JOYP prompt entry "Deep in the forest" and 24-token generation](framebuffer.png)

## Faster state updates and better recall

For the opt-in ROM with 8.24-second mean prefill, see the
[prompt distillation and online memory experiments](../../../experiments/vsa-memory/associative_probe.md).
That build processes prompts faster at the cost of higher first-token loss.

The [Recall Champion report](../../../experiments/vsa-memory/runs/champion_recall_report.json)
records the checkpoint and ROM hashes, selection curve, integer scores, timing
and parity evidence. This update keeps the 128-slot cache, 32 KiB cartridge RAM,
511 occupied ROM banks and all six generated head tiles. The screenshot above
and the earlier sections below describe their original checkpoints.

| Stock DMG emulation, five prompts | Context at `34549ac` | Faster runtime, same weights | Recall Champion |
|---|---:|---:|---:|
| First prompt insertion, seconds | 0.663 | 0.546 | 0.546 |
| Entire prefill, seconds | 20.446 | 19.134 | 19.194 |
| START to first visible token, seconds | 20.980 | 19.667 | 19.727 |
| Steady seconds/token | 7.998 | 7.650 | 7.655 |

With the same weights, all 120 generated IDs and all five VRAM pages matched
the prior build. The newly trained ROM matched its integer host on the same
five prompts and passed JOYP-only entry, generation and reset. The separate
synthetic full-cache test at steps 128–131 went from 9.311 to 9.058 s/token.

For compatible T-MAC models we store exact signed-byte embedding residuals
and precompute scaled input deltas in the existing row padding. Deltas
outside twice the state limit always saturate even with opposite carry, so
bounding them there preserves the result and avoids signed overflow. Four
uniform decay bands of the form `1 − 2⁻ˢ` allow shifts with signed tie correction.
Other layouts retain the general multiply path. Both paths clamp symmetrically
at ±8,388,607. The narrow ternary lookup builder keeps four signed inputs
in registers and writes zero high bytes for readers that consume whole words.

### What improved on held-out text

We scored the exported integer models with teacher forcing on 56 independent
lane tails of 4,096 targets each. Each tail starts with empty state and excludes
both the TX640 selection prefix and student selection windows. Bits per byte
fell from **0.82640 to 0.82209**, improving on 44 lanes. Overall top-1 accuracy
rose from **55.92% to 56.22%**, improving on 35 lanes.

| Nearest prior occurrence of a content token | Targets | Context CE | Recall CE | Context top-1 | Recall top-1 |
|---|---:|---:|---:|---:|---:|
| First in tail | 10,264 | 3.489 | 3.453 | 22.89% | 23.39% |
| 16–63 tokens | 2,338 | 2.579 | 2.323 | 38.79% | 44.57% |
| 64–127 tokens | 2,072 | 3.048 | 2.836 | 29.92% | 35.42% |
| 128–255 tokens | 2,097 | 3.518 | 3.438 | 24.32% | 25.23% |
| Combined 64–255 | 4,169 | 3.285 | 3.139 | 27.10% | 30.30% |

CE is mean next-token loss in nats, lower is better. The mask selects rare
word-initial or capitalized BPE tokens after excluding function words. Training
uses training-split frequencies. Evaluation uses full validation frequencies
for grouping. For 64–255 tokens the paired 95% bootstrap interval for the
accuracy gain was +2.23 to +4.15 percentage points (10,000 draws of 56 lanes
with replacement, seed 61, pooling counts per draw). At 128–255 the interval
included zero (−0.19 to +1.99 points), though CE improved by 0.052–0.109 nats.
This measures next-token prediction in one fiction dataset with one training
seed. It cannot establish retrieval of arbitrary facts. Sampling still repeats
phrases, including “wise old tree” twice in the forest example.

### Training and reproduction

We resumed Context Champion for 720 hard-QAT steps (11,796,480 tokens) with
the same contextual TX640 teacher. For each target we compute CE over the
vocabulary. The extra loss averages over all batch and token positions, with
weights 0.25 for nearest repeats 16–63 tokens back, 1 for 64–255 and 0 otherwise
within the current window. The training loop logs this raw term separately.
`--recall-weight` scales it and defaults to zero.

Every 120 steps we ranked checkpoints on 12 validation windows per lane by
mean fresh and carried CE plus 0.06 times distant and 0.03 times midrange
recall CE. Export requires a better score and distant CE than step zero,
carried CE ≤ 1.82 and at most 0.005 nats mean LM degradation. Step 720 won.
On the overlapping 40-window diagnostic, carried/fresh CE fell from
1.7396/1.8177 to 1.7318/1.8099. Reloading the hardened export gave zero
maximum logit difference on the two-batch check.

After training, stable sorting replaced the quadratic nearest-occurrence
matrix. On the GB10, the helper alone dropped from 68.6 to 0.64 MiB peak
additional PyTorch allocation and from 0.798 to 0.058 ms per 64 × 257 call
(median of seven 100-call CUDA event trials). Distances matched at all 328,960
positions across the first 20 batches of that shape from the validation stream.

Use the student and teacher outputs of the Context recipe below, and a new
output directory. The scorer passes `--token-scores` last to the Rust gate
and checks each lane's per-token results against the aggregate scores.

```bash
export PYTHONPATH=training
art=$HOME/gbllm-spark/training/artifacts
base=target/sprint/continued
out=target/memory/student
rom=target/memory/rom
python experiments/vsa-memory/refine_champion.py "$out" \
  --source "$base/student.pt" --teacher target/sprint/tx640/best --teacher-context 128 \
  --start-window 2100 --steps 720 --eval-every 120 --seed 61 \
  --lr-peak 0.000016 --lr-floor 0.000001 --recall-weight 1.0
cargo build --release -p gbf-bench --bin moe-quality-gate --bin verify-interactive-subword
for run in "$base" "$out"; do
  python experiments/vsa-memory/score_champion.py "$run" "$art/ds_scifi_1024/val.npy" \
    --selection-prefix 131073 --recall
  for prompt in "Deep in the forest" "The ancient dragon" "The wizard cast" "The robot opened" "A spaceship landed"; do
    target/release/verify-interactive-subword "$run/ckpt" "$art/scifi_bpe_1024.json" 24 "$prompt"
  done
done
cargo run --release -p gbf-cli -- compile --profile interactive-subword-dmg \
  --checkpoint-export "$out/ckpt" --tokenizer "$art/scifi_bpe_1024.json" \
  --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED --out "$rom"
bash scripts/review/scifi-champion-b5-e27-acceptance/verify.sh \
  "$rom/rom.gb" "$rom/rom.sym" "$rom/joy" --recall
```

## Faster prefill and longer-context distillation

The [run report](../../../experiments/vsa-memory/runs/champion_context_report.json)
includes checkpoint hashes, the student selection curve, paired integer scores,
prompt timings, generated IDs and page hashes. Earlier results below describe
their original builds.

| Stock DMG emulation | Refined at `5c77f11` | Faster runtime, same weights | Post-trained |
|---|---:|---:|---:|
| Prefill, seconds | 25.503 | 20.476 | 20.446 |
| START to first visible token, seconds | 26.036 | 21.010 | 20.980 |
| Steady seconds/token | 8.512 | 7.984 | 7.998 |
| Occupied banks of 512 | 506 | 511 | 511 |

These are means over the five prompts below, with the animated UI at
1,048,576 M-cycles/second. Prefill starts after BPE and ends after the last
prompt forward pass. START to first output includes BPE, sampling and drawing.
Steady timing uses the next 23 intervals per prompt. The original weights
gave identical 120 sampled IDs and five complete VRAM pages across builds.
The post-trained ROM matched its own integer host on all five prompts.
The separate synthetic full-ring test averaged 9.311 s/token at steps 128–131,
down from 9.637.

For a multi-token prompt, the first token always sees an empty cache and
zero recurrent state. At compile time we calculate the exact key, value and
three expert IDs for every possible first token. The DMG still advances the
recurrence and writes the ring. Single-token prompts and final prompt tokens
still compute full logits. The table uses five spare banks with all six head
tiles retained in the same 8 MiB ROM and 32 KiB SRAM. The builder keeps the
regular prefix path when space is tight. Building the release cartridge took
0.85 seconds in one local run, including table generation.

Normalization now keeps cursors in registers. If every four-lane group in a
T-MAC tile has absolute sum at most 127, biased table entries fit in one byte.
The dot product counts carries and removes the bias. Larger groups use the
full-width path. Emulator tests cover both sides of that threshold, split
pages, bank transitions, repeated JOYP submissions and single-token prompts.

### TX640 and the deployed student

We resumed TX640 at step 8,000 with AdamW and ran 1,000 steps of 16 × 512
tokens (8,192,000 total). Selection used EMA weights every 200 steps on the
first 131,072 validation targets. Step 9,000 won. The source best and resume
weights have identical SHA-256 hashes. On the last 262,144 validation targets,
scored at both lengths with BF16, the larger gain came at the full context.

| TX640 window | Original CE (nats) | Adapted CE (nats) | Original bits/byte | Adapted bits/byte |
|---|---:|---:|---:|---:|
| 256 | 1.38607 | 1.37967 | 0.65037 | 0.64736 |
| 512 | 2.03527 | 1.33871 | 0.95498 | 0.62815 |

We continued Refined Champion for 900 hard-QAT steps (14,745,600 tokens).
The teacher sees the preceding 128 tokens for carried lanes and starts
fresh on lane resets (15%), the first batch and corpus wrap. Student training
uses next-token CE, the existing auxiliary penalties and 0.25 times the
distillation loss at temperature 2. An earlier higher-rate attempt was
interrupted with a worse selection score at step 900. We restarted from
Refined with a peak learning rate of 0.00003. Step 900 minimized mean
fresh and carried CE on the first 12 windows per lane with carried CE ≤ 1.82.
The reloaded hardened export had zero maximum logit drift on two carried batches.

For the deployed integer comparison, the Rust quality gate starts each
validation lane tail with empty state and predicts 4,096 tokens. To exclude
all lanes touching the teacher selection prefix, the main comparison uses
lanes 8–63. These tails also exclude the student selection positions.
Bits per byte fell in 43 of the 56 lanes and accuracy rose in 34.

| Integer evaluation | Refined | Post-trained |
|---|---:|---:|
| Bits/byte, 229,376 targets outside both selections | 0.82980 | 0.82640 |
| Top-1 accuracy, same targets | 55.832% | 55.925% |
| Bits/byte, historical 64-lane benchmark | 0.83121 | 0.82732 |
| Top-1 accuracy, historical benchmark | 55.785% | 55.958% |

On the 40-batch GPU diagnostic, which includes the student selection windows,
carried/fresh CE fell from 1.7471/1.8242 to 1.7396/1.8177. Recall CE improved
at distances 16–63 (2.7158 to 2.7021) and worsened at 64–255 (3.1866 to
3.1956). This is one seed on Sci-Fi fiction. Individual outputs can still
repeat or break words, as in “The wizard castles and sweets.”

### Reproduction

Use the CUDA environment and the Sci-Fi artifacts configured in
`experiments/vsa-memory/bench_eval.py`. Both training destinations must be new.
The student checkpoint contains weights and provenance. Restarting from it
initializes a new optimizer and empty recurrent state.

```bash
art=$HOME/gbllm-spark/training/artifacts
base=$art/student_scifi_refined_b5_split128_e27
tx=target/sprint/tx640
out=target/sprint/continued
rom=target/sprint/new-rom
export PYTHONPATH=training
python experiments/vsa-memory/posttrain_tx640.py "$tx"
python experiments/vsa-memory/refine_champion.py "$out" \
  --source "$base/student.pt" --teacher "$tx/best" --teacher-context 128 \
  --start-window 1200 --steps 900 --eval-every 150 \
  --lr-peak 0.00003 --lr-floor 0.000002 --seed 53
cargo build --release -p gbf-bench --bin moe-quality-gate --bin verify-interactive-subword
for run in "$base" "$out"; do
  python experiments/vsa-memory/score_champion.py "$run" "$art/ds_scifi_1024/val.npy" --selection-prefix 131073
  for prompt in "Deep in the forest" "The ancient dragon" "The wizard cast" "The robot opened" "A spaceship landed"; do
    target/release/verify-interactive-subword "$run/ckpt" "$art/scifi_bpe_1024.json" 24 "$prompt"
  done
done
cargo run --release -p gbf-cli -- compile --profile interactive-subword-dmg \
  --checkpoint-export "$out/ckpt" --tokenizer "$art/scifi_bpe_1024.json" \
  --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED --out "$rom"
bash scripts/review/scifi-champion-b5-e27-acceptance/verify.sh \
  "$rom/rom.gb" "$rom/rom.sym" "$rom/joy" --posttrained
```

The JOYP fixture pins the recorded checkpoint. A new training run may give
different IDs. Use `--refined` for the original Refined weights.

## Refined Champion candidate

The [run report](../../../experiments/vsa-memory/runs/champion_refined_report.json)
records the checkpoint hashes, selection curve, evaluation results and per-prompt
timings. The original cartridge and its golden outputs remain available below.

| Measurement | Champion at `01f3e3b` | Refined |
|---|---:|---:|
| Animated DMG shell, steady seconds per token | 8.816 | 8.512 |
| Synthetic full 128-slot ring, seconds per token | 10.074 | 9.637 |
| Integer bits per byte, reserved validation tails | 0.84128 | 0.83121 |
| Integer next-token accuracy, same tails | 55.490% | 55.785% |
| Hard QAT carried / fresh CE, 40 batches | 1.7708 / 1.8521 | 1.7471 / 1.8242 |
| Entity recall CE, 16 / 64 | 2.7199 / 3.2314 | 2.7158 / 3.1866 |

With the original weights, faster normalization squares, Hopfield projections
and division, and one SRAM top-k scan yielded 8.515 seconds/token. All 120 IDs
and five story pages matched the previous runtime. With the new weights all
120 IDs and five pages matched their own host reference. Timing covers 23
steady intervals per prompt in gbf-emu, excluding prompt processing and first
output. Both builds use 506 banks, top-k 4, temperature 0.6 and seed 0x5eed.
The synthetic full-ring test averages tokens 128 through 131.

We continued hard QAT for 1,200 steps (19,660,800 tokens) with the tx640
teacher, distillation weight 0.25, temperature 2 and 15% lane resets.
Selection used mean carried and fresh CE on the first 12 windows per lane
with a carried CE ceiling of 1.82. Step 1,200 won. Reloading the hardened
export gave zero maximum logit difference on the parity probe.

The 40-window diagnostic includes the selection windows. Separately, the Rust
integer reference predicted the last 4,096 targets in each of 64 validation
lanes, starting each slice with empty state. These 262,144 positions are
disjoint from both earlier evaluations. Bits per byte fell in all 64 lanes
and accuracy rose in 45. This is one training seed on the same fiction corpus.
Individual stories can still repeat words or produce fragments such as
“spellned”. An exploratory head-only fit lost accuracy and was discarded.

### Reproduce the candidate

Use the CUDA training environment and the artifact directory configured in
`experiments/vsa-memory/bench_eval.py`. It must contain the cured Champion
training checkpoint, tx640 teacher, tokenizer and Sci-Fi data. Use an empty
destination for training. Run the scoring command on the original bridge too
for a paired comparison.

```bash
art=$HOME/gbllm-spark/training/artifacts
out=target/refine/distill
rom=target/gbllm-refined-e27
PYTHONPATH=training python experiments/vsa-memory/refine_champion.py "$out"
cargo build --release -p gbf-bench --bin moe-quality-gate --bin verify-interactive-subword
python experiments/vsa-memory/score_champion.py "$out" "$art/ds_scifi_1024/val.npy"
for prompt in "Deep in the forest" "The ancient dragon" "The wizard cast" "The robot opened" "A spaceship landed"; do
  target/release/verify-interactive-subword "$out/ckpt" "$art/scifi_bpe_1024.json" 24 "$prompt"
done
cargo run --release -p gbf-cli -- compile --profile interactive-subword-dmg \
  --checkpoint-export "$out/ckpt" --tokenizer "$art/scifi_bpe_1024.json" \
  --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED --out "$rom"
bash scripts/review/scifi-champion-b5-e27-acceptance/verify.sh \
  "$rom/rom.gb" "$rom/rom.sym" "$rom/joy" --refined
```

The refined JOYP fixture pins this run's IDs, page, caret and 8.80 second
steady limit. Independently trained checkpoints may sample different text.

## Faster integer normalization and projections

Rebuilding the same Champion checkpoint with register-based normalization
and projection scaling reduces mean steady generation time from **9.340 to
8.816 seconds/token** on an emulated stock DMG (5.6% less time). The baseline
is `7fb7dd6`. Each run uses the reproduction commands below, with the animated
shell, 24 sampled IDs per prompt and 23 steady intervals after the first
sample. All 120 IDs and all five VRAM story pages matched the integer host
and the baseline. Weights, sampler, context length and UI are unchanged.

| Prompt | Baseline s/token | New s/token |
|---|---:|---:|
| Deep in the forest | 9.349 | 8.822 |
| The ancient dragon | 9.338 | 8.815 |
| The wizard cast | 9.342 | 8.818 |
| The robot opened | 9.314 | 8.794 |
| A spaceship landed | 9.356 | 8.832 |

Normalization keeps the 32-bit threshold and later the scaled magnitude in
registers. The up projection uses a single 16-by-8 multiply whenever either
operand fits in a byte. Otherwise the product always saturates. The wide
down projection takes a shorter path for a byte scale and a 16-bit magnitude,
retaining the full calculation for larger inputs.

The cartridge uses 506 banks, six generated head tiles and an 11,639-byte
bank-0 driver. ROM SHA-256 is
`ab740437202faa1563f522adf2d8cb900abc5fffae781e57cffa3512482263f9`.
The separate synthetic full-ring test averaged 10,562,938 M-cycles
(10.074 seconds/token) over tokens 128–131 with both readers scanning all
128 slots. The test command in the next section covers that run and the
projection rounding, saturation and wide-scale cases.

## Earlier T-MAC build

The original timing, hash, and media below describe commit `09d0860`.
The optimized build uses commit `eba506b`.
Rebuilding the same checkpoint with reverse LUT writes, paired packed-weight
loads, and shorter generated head rows gives **9.340 s/token** across the five
prompts below, down from **9.847 s/token** (23 steady tokens per prompt at
1,048,576 M-cycles/s). All 120 sampled IDs and the displayed story pages
matched the host reference. The model, memory length, and sampler are unchanged.

| Prompt | Optimized steady mean (DMG seconds/token) |
|---|---:|
| Deep in the forest | 9.349 |
| The ancient dragon | 9.338 |
| The wizard cast | 9.342 |
| The robot opened | 9.314 |
| A spaceship landed | 9.356 |

The JOYP-only acceptance script reproduced all 24 original token IDs for
“Deep in the forest” and returned to typing after START.

The optimized ROM uses 506 banks and all six generated head tiles. Its bank-0
driver occupies 11,948 bytes. The ROM SHA-256 is
`be630b5bdf3bd9f32524620835c96bfe126bb5a3d28c70d9ae1141298abf5d34`.

For the separate synthetic Champion test with all 128 memory slots occupied,
the mean over tokens 128–131 fell from 11,591,069 to 11,058,469 M-cycles.
Run `cargo test --release -p gbf-bench --test hopfield_rom_parity --test tmac_moe_regression -- --include-ignored --nocapture`
to check full-ring timing, logit and state parity, and bank crossings.

## Pocket Oracle UI

Design: [`experiments/vsa-memory/ui_ux_fable_design.md`](../../../experiments/vsa-memory/ui_ux_fable_design.md) (layout, tiles, choreography) and [`experiments/vsa-memory/ui_ux_arch_spec.md`](../../../experiments/vsa-memory/ui_ux_arch_spec.md) (ordinary-stack 16 Hz service, bounded PPU commits). Implementation: `gbf-kernel/src/asm_impl_shell_oracle.rs` (UI bank + ROM0 `ui_tick`), poll sites in `asm_impl_state.rs` / `asm_impl_state_hopfield.rs`.

**Video** (real `gbf-emu` frames of this `.gb`, JOYP-only, 640×576 H.264, 30 fps, 32.2 s): [`pocket-oracle-demo.mp4`](pocket-oracle-demo.mp4) · phase/clock log: [`pocket-oracle-demo-recording.txt`](pocket-oracle-demo-recording.txt)

| Typing | Prefill (`READING 03/06`) | Generating (`WRITING 12/24`) | THE END |
|---|---|---|---|
| ![](keyframe_typing.png) | ![](keyframe_prefill.png) | ![](keyframe_generating.png) | ![](keyframe_done.png) |

What ships:

- **One framed story page (BG `$9800`).** You type straight onto the page; on START the prompt stays put and the continuation appends from your last character, so the screen always shows the whole story. Smart wrap (18 columns): when a later token extends an unfinished word past column 18 the word is carried to the next line, so words never split (`Deep in the forest` + `, a girl` -> `forest,` moves down). The LCD is never turned off after boot: every page/HUD write is a bounded VBlank/HBlank commit, so sprites, window and text never blink.
- **Sliding window drawer (`WY`).** Typing: the 4×19 keyboard with an inverted key plus a pulsing OAM bracket, a live `nn/20` counter, a 1 px key dip, and a SCX "nope" shake. On START the keyboard slides out with Tok riding it, hint lines are erased, the neural console is painted while hidden, and it slides in.
- **Neural console.** Tok the Star-Cat (16×16, 4 OAM: idle blink, reading glance, scanning visor with OBP0 pulse, landing cheer + THE END hops); the **27-expert Thought Constellation** (3×9 sockets: after each MoE block's router the forward pass publishes `EXPERT_SEL` and the routed-block count, and spark *k* lands on the exact expert block *k* routed to — 3 stars per intermediate prefill token, 5 per full pass); the **128 px Hopfield Memory Bar + Breathing Crystal + count** driven live by `valid_len` (non-Hopfield models count processed tokens); the **128 px Think Meter** driven by the 16 Hz service with a per-pass self-calibrated 8.8 fixed-point step; the **phase tab** `READING ww/TT` -> `WRITING gg/NN` -> `THE END gg/NN`.
- **THE END** holds the finished story with stars twinkling on the frame chrome, Tok hopping and a blinking `START: NEW STORY`; START slides the console out, wipes the page top-to-bottom, restores hints and the keyboard (cursor back on `A`), and slides it in.
- **Compute-time animation contract.** IE = IME = 0 throughout. The DMG timer free-runs at exactly 16 Hz (`TAC=$04`); ordinary-stack checkpoints (`ldh a,[IF] / bit 2,a / call nz,ui_tick`, 8 M-cycles on a miss) sit between T-MAC 32-row batches (zero added per-row cost: the row counter is re-batched), after every head tile / `chunk_run` chunk, and between norm/router/up/down/Hopfield routine calls. `ui_tick` (ROM0) preserves every register, never touches ROM/RAM bank registers, SP-relative data, model tensors, the Hopfield ring, `EXPERT_SEL` or the RNG, writes palettes every beat and at most one bounded HBlank/VBlank commit (≤ 2 OAM or ≤ 3 VRAM bytes, inline mode-3→mode-0 sync, avoiding the DMG OAM-corruption `inc hl` pattern). Median gap between checkpoints is 15k M-cycles; the worst gaps are ~125k (norm/up-epilogue) and ~174k (`advance_state`).

## Play it

Local compiled cartridge (`gbf-cli compile --profile interactive-subword-dmg`):

```text
artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive.gb   # 20.42M params, 5 blk × 27 experts + L128 Hopfield, 506/512 banks, Pocket Oracle UI, 9.86 s/tok
artifacts/builds/gbllm-scifi-moe-d192x27-interactive.gb                # Previous 6-blk E=27 baseline (rebuilt byte-identical: 9f5a7187...)
```

Cartridge requirements & controls:
- **Cartridge**: 8 MiB `MBC5+RAM` with **32 KiB cartridge SRAM** (`$0149 = $03`, standard MBC5+RAM+BATTERY; SRAM bank 0 runs existing FFN/head scratch, banks 1–2 store the 128-slot power-of-2 strided Hopfield ring).
- **Controls**: D-pad navigates the 4×19 ASCII keyboard, **A** types, **B** deletes, **START** tokenizes and generates 24 tokens (`top-k=4`, `T=0.6`, deterministic seed `0x5EED`); on **THE END**, **START** begins a new story.
- **ROM layout**: `506 / 512` banks, `6 / 6` generated head tiles, bank-0 driver `11,984` bytes (`$0150..$3020`, below the `$3800` quarter-square tables), UI bank `6,359 / 16,384` bytes, tokenizer bank `3,833` bytes.
- **ROM SHA-256**:

```text
c08df958c46c8bea636ddcde31d9df478e584ec3a64a5c698e07c98547dc93d9
```

## Head-to-Head Comparison (Stock 4.194 MHz DMG)

| Metric | Previous Flagship E=27 (6-blk MT4) | **Champion E=27 (5-blk + L128 Split-Head Hopfield)** | Delta |
|---|---:|---:|---:|
| Parameters / Train Steps | 24.28M / 28,000 | **20.42M / 15,500** | -16% params / 55% steps |
| Hard QAT carried `val_ce` / `bpb` | `1.9110` / `0.8943` | **`1.7708` / `0.8287`** | **`-0.1402 nats (-7.3% bpb)`** |
| Hard QAT zero-state `fresh_ce` | `1.9807` | **`1.8521`** | **`-0.1286 nats`** |
| Hard QAT entity recall `16–63` / `64–255` | `4.164` / `4.042` | **`2.720` / `3.231`** | **`-1.444` / `-0.811 nats`** |
| **Deployed Game Boy Integer `bpb` (`moe-quality-gate`, 4,096 val tok)** | `0.9752` (`+0.0093` gap, `91.3%` agree) | **`0.9127` (`+0.0111` gap, `90.4%` agree, `0` wraps/clamps)** | **`-0.0625 bpb (-6.4%)`** |
| ROM banks / Generated head tiles | `512 / 512` (`2 / 6` gen) | **`506 / 512` (`6 / 6` gen!)** | 6 spare banks + 4 extra fast tiles |
| Cartridge SRAM | 8 KiB (`$0149=$02`) | 32 KiB (`$0149=$03`) | Standard MBC5 32 KiB RAM |
| Final prompt prefill (full forward + logits) | `10.608 s` | **`9.728 s`** (with animated UI) | **`-0.880 s`** |
| **Steady generated token (23 tokens, `"Deep in the forest"`)** | `10.611 s/tok` | **`9.855 s/tok`** (with animated UI) | **`-0.756 s/tok`** |

## Pocket Oracle cost (same checkpoint, same JOYP inputs, `1,048,576` M-cycles/s)

| Phase | Before (static shell) | **After (Pocket Oracle)** | Delta |
|---|---:|---:|---:|
| BPE encode (`18` bytes -> `6` tokens) | 515,237 M (0.491 s) | **515,250 M (0.491 s)** | +13 M |
| Intermediate prefill tokens (state + blocks 0–2 + Hopfield write) | 4,487,519 – 4,679,673 M (4.280 – 4.463 s, tokens 0–4) | **4,511,882 – 4,529,450 M (4.303 – 4.320 s, tokens 1–4)** | ≈ +0.5% |
| Prefill token 0 (includes the once-per-story drawer slide-out / console slide-in, ~0.5 s) | 4,679,673 M (4.463 s) | 5,033,026 M (4.800 s) | +0.34 s once |
| Final prefill token 5 (full forward + logits) | 10,143,344 M (9.673 s) | **10,200,044 M (9.728 s)** | +0.56% |
| First sampled token | 14,738 M (0.014 s) | 35,398 M (0.034 s) | +20 ms once |
| **Steady generated tokens (23)** | 10,181,627 – 10,392,573 M (9.710 – 9.911 s, mean **9.804**) | **10,217,590 – 10,445,814 M (9.744 – 9.962 s, mean 9.855)** | **+0.52%** (gate `<= 10.05 s/tok`) |
| Boot to keyboard idle | 89,907 M | **86,311 M** | faster (unrolled uploads) |

## Independent Debugger Acceptance (`gbf-debug`)

Run:

```bash
scripts/review/scifi-champion-b5-e27-acceptance/verify.sh
```

Pure JOYP button presses (`133` presses across `266` typing idle frames, zero memory pokes) entered `"Deep in the forest"` onto the story page (caret sprite at the writing tip, keyboard resident in the window map), tokenized on-device to `[68, 101, 449, 298, 261, 806]`, generated 24 `u16` tokens 100% bit-identical to `IntStateLoweredModel` (first `44`, last `946`, final RNG `565`), held **THE END** (`THE END 24/24`) with the whole story on the page, and after one more START returned to a clean typing page in `42` frames. The script asserts the VRAM page row-by-row against the host mirror and the steady mean against `10.05 s/token`:

```text
Deep in the
forest, a girl
named Mia found a
strange stone. The
stone was said to
hold the power to
grant wishes
```

### Multi-Prompt Bit-Exact Host-vs-ROM Parity (`verify-interactive-subword`)

All five joypad-typed prompts passed 100% bit-exact BPE ID, `u16` token sequence, and **whole story-page** VRAM parity (prompt + continuation, checked at every token boundary, plus the caret OAM), THE END hold, and return-to-typing:

| Prompt | Steady Mean DMG (before -> after) | Decoded 24-Token Real-DMG Output |
|---|---:|---|
| `"Deep in the forest"` | `9.804 -> 9.855 s` | `", a girl named Mia found a strange stone. The stone was said to hold the power to grant wishes"` |
| `"The ancient dragon"` | `9.795 -> 9.845 s` | `" spoke of a great treasure hidden deep within. The dragon listened carefully, feeling the weight"` |
| `"The wizard cast"` | `9.800 -> 9.849 s` | `" a spell of magic. The people of the villagers gathered to celebrate their tri"` |
| `"The robot opened"` | `9.773 -> 9.824 s` | `" its eyes and smiled. \"Thank you! You have found the power of kindness. You"` |
| `"A spaceship landed"` | `9.814 -> 9.864 s` | `". The ship was not just a place of gold but a feeling of joy. They had a plan to take the"` |

## Reproduce Build

```bash
PYTHONPATH=training /home/bkase/gbllm-spark/training/.venv/bin/python -c \
  "from gbtrain.bridge import bridge_hardened_export; \
   bridge_hardened_export('/home/bkase/gbllm-spark/training/artifacts/student_scifi_champion_b5_split128_e27', '/tmp/gbllm-champion-b5-e27/ckpt')"

cargo run --release -p gbf-cli -- compile \
  --profile interactive-subword-dmg \
  --checkpoint-export /tmp/gbllm-champion-b5-e27/ckpt \
  --tokenizer /home/bkase/gbllm-spark/training/artifacts/scifi_bpe_1024.json \
  --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED \
  --out artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive

cargo run --release -p gbf-bench --bin verify-interactive-subword -- \
  /tmp/gbllm-champion-b5-e27/ckpt /home/bkase/gbllm-spark/training/artifacts/scifi_bpe_1024.json 24 \
  "Deep in the forest" "The ancient dragon" "The wizard cast" "The robot opened" "A spaceship landed"

base=artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive/rom
bash scripts/review/scifi-champion-b5-e27-acceptance/verify.sh "$base.gb" "$base.sym"
cargo run --release -p gbf-bench --bin record-dmg-video -- \
  --rom "$base.gb" --sym "$base.sym" --prompt 'Deep in the forest' \
  --out docs/experiments/interactive-scifi-champion-b5-e27/pocket-oracle-demo.mp4 \
  --keyframes docs/experiments/interactive-scifi-champion-b5-e27
```

`record-dmg-video` samples only completed LCD frames at the emulated VBlank edge (never duplicating a frame): typing and THE END at real-time 30 fps, prefill every 190k M-cycles, generation every 800k M-cycles plus a real-time 0.3 s beat at every token landing (defaults; `--prefill-interval` / `--gen-interval` override). Palette `#9bbc0f #8bac0f #306230 #0f380f`, 4× nearest-neighbour, `libx264 yuv420p +faststart`.
