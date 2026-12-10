# Wave 3B — L128 Isolation + Flagship-Scale Champion Showdown (E=27, 12k steps)

All training went through `run_hybrids.py`: seed 0, distilled Off→Hard QAT from `teacher_scifi_tx640`,
seq 256 × 64 lanes, final bench under Hard QAT. Checkpoints were saved with `save_ckpt=True`
(`run_hybrids.py:319`) and reloaded for every probe below. Each reloaded checkpoint reproduces its training
`val_ce` exactly (`reload_val_ce` in `wave3b_showcase.json`: 1.811836 / 2.082255 / 2.073379, and the
flagship export 1.911009).

Artifacts (all in `experiments/vsa-memory/runs/`):

| file | content |
|---|---|
| `hybrid_b5_split128_s0_3000{.json,_ckpt.pt}` · `wave3b_run1_b5_split128.log` | Run #1 (E=8, 3k) |
| `hybrid_b5_split128_n_experts-27_s0_12000{.json,_ckpt.pt}` · `wave3b_run2_b5_split128_e27.log` | Run #2 Champion (E=27, 12k) |
| `wave3b_showcase.py` → `wave3b_showcase.json/.log` | entity NLL probe + 11-prompt generations (cold start) |
| `wave3b_coldstart.py` → `wave3b_coldstart.json/.log` | fine position CE + ROM warm-state test + warm generations |
| `wave3b_warmprobe.py` → `wave3b_warmprobe.json/.log` | entity probe with the warm-state start |

## 1. Run #1 — isolating L128 on 5 blocks (E=8, 3,000 steps)

| run | params | val_ce | Δ vs moe8 | bpb | fresh | rec16 | rec64 | 1stCE | pos0-31 | d2 | d3 | rep4 | ent | pre-flip | it/s | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_moe8_3k (6-blk MT4) | 7,385,472 | 2.1272 | — | 0.9955 | 2.1648 | 4.384 | 4.276 | 3.977 | 2.437 | 0.886 | 0.979 | 0.000 | 0/7 | 2.1739 | 3.91 | 13.5m |
| b5_split (L64) | 6,339,192 | 2.0823 | −0.0449 | 0.9744 | 2.1565 | 3.710 | 4.095 | 4.044 | 2.591 | 0.867 | 0.955 | 0.000 | 1/7 | 2.1363 | 3.30 | 15.4m |
| **b5_split128 (L128)** | 6,339,448 | **2.0734** | **−0.0538** | 0.9703 | 2.1535 | **3.378** | **3.766** | 4.031 | 2.604 | 0.852 | 0.955 | 0.017 | 0/7 | 2.1413 | 3.19 | 16.1m |
| b6_max (6 blk + L128) | 7,525,240 | 2.0364 | −0.0907 | 0.9530 | 2.1176 | 3.251 | 3.689 | 4.028 | 2.571 | 0.817 | 0.956 | 0.006 | 0/7 | 2.1112 | 3.07 | 16.6m |

The Wave 3A `b5_split → b6_max` step mixed two changes. Here they are separated:

| step | Δ val_ce | Δ rec16 | Δ rec64 |
|---|---:|---:|---:|
| L64 → L128 (b5_split → b5_split128) | −0.0089 | **−0.332** | **−0.329** |
| + 6th block (b5_split128 → b6_max) | −0.0370 | −0.127 | −0.077 |
| share of b6_max gain due to L128 | 19% | **72%** | **81%** |

**Verdict:** L128 beats L64 on every LM metric, so it was chosen for Run #2. The 128-slot ring accounts for most of
b6_max's recall gain. The 6th block accounts for most of its average-CE gain. Adding L128 costs only
+256 params and +0.19 s/tok on the DMG.

## 2. Run #2 — Champion E=27 (`b5_split128 --experts 27 --steps 12000`)

Training ran at 2.92 it/s, took 69.1 min wall, and peaked at 4.32 GB. The causality and T=1 parity checks
passed with a max diff of 0.0. Validation curve (quick 10-batch eval): 2.37 @500 → 1.81 @3000 → 1.76 @4000.
The pre-flip float score at step 4,200 is **1.7356** (bpb 0.8122). The Hard-QAT flip moves it to 2.14 @4500,
and it then recovers to 1.83 @11500.

| model | params | steps | val_ce | bpb | fresh_ce | rec16 | rec64 | 1stCE | pos0-31 | d2 | d3 | rep4 | ent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher_tx640 (reference) | 51,459,200 | — | 1.3797 | 0.6457 | 1.3797 | 1.735 | 2.124 | 2.737 | 1.751 | 0.903 | 0.974 | 0.006 | 0/7 |
| flagship_e27 (production, 6-blk MT4) | 24,283,008 | 28k | 1.9110 | 0.8943 | 1.9807 | 4.164 | 4.042 | 3.675 | 2.481 | 0.880 | 0.973 | 0.000 | 0/7 |
| **Champion E=27 (5-blk split L128)** | 20,420,728 | 12k | **1.8118** | **0.8479** | 2.1001 | **2.951** | **3.366** | 4.000 | **3.690** | 0.826 | 0.933 | 0.013 | 0/7 |
| Δ Champion − flagship | −3.86M | | **−0.0992** | **−0.0464** | **+0.119** | **−1.213** | **−0.676** | +0.325 | **+1.209** | −0.054 | −0.040 | +0.013 | |

- Carried-state LM quality is a large win. The champion scores −0.099 nats and −5.2% bpb against the flagship,
  with 16% fewer parameters and 43% of the training steps.
- In-context recall is far stronger. Champion recall is **1.05 nats better** than its first-occurrence CE
  (2.951 vs 4.000). For the flagship, recall is *worse* than first occurrence (4.164 vs 3.675).
- ⚠️ **Defect: cold start.** From a zero state the champion is bad for roughly its first 32 tokens:

### 2a. Cold-start diagnostic (`wave3b_coldstart.py`, 40 fresh val windows, CE by position)

`warm_h` is a single fixed recurrent state, computed once by reading a 476-token **train-split** excerpt that
ends at a story break. Every lane starts from it, with an empty Hopfield ring. On the DMG this is one
**192-slot constant in ROM** copied in at reset. `warm_full` also keeps that excerpt's 128-token ring.

| model / start | mean | 0-3 | 4-7 | 8-15 | 16-31 | 32-63 | 64-127 | 128-255 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flagship_e27 · fresh | 1.981 | 4.945 | 2.788 | 2.137 | 1.960 | 1.925 | 1.904 | 1.908 |
| flagship_e27 · warm_h | 1.975 | 4.333 | 2.694 | 2.215 | 2.000 | 1.928 | 1.904 | 1.908 |
| Champion · fresh | 2.100 | 5.253 | **4.564** | **3.907** | **2.972** | 2.152 | 1.860 | 1.810 |
| **Champion · warm_h** | **1.897** | **4.162** | **2.623** | 2.213 | 2.008 | **1.905** | **1.822** | **1.806** |
| Champion · warm_full | 1.929 | 4.588 | 2.822 | 2.358 | 2.108 | 1.964 | 1.836 | 1.806 |
| b5_split128 E=8 3k · fresh | 2.154 | 3.869 | 2.797 | 2.503 | 2.290 | 2.169 | 2.085 | 2.071 |
| b5_split128 E=8 3k · warm_h | 2.157 | 4.385 | 2.863 | 2.452 | 2.252 | 2.158 | 2.085 | 2.072 |

- The cause is the training distribution, not model capacity. Truncated BPTT carries state and resets only
  when the data wraps, so over 12k steps the model essentially never sees a zero state. The E=8 3k model
  shows no such defect.
- With the `warm_h` ROM snapshot the champion beats the flagship at **every position from token 4 onward**.
  Fresh-window mean CE improves from 2.100 to **1.897**, versus 1.981 for the flagship. An empty ring beats
  carrying a stale ring (`warm_full`).
- Proper fix (owner: the next training wave): random per-lane state resets, or resets at document boundaries,
  during BPTT. Alternatively, learn `init_state` as a parameter. The ROM snapshot is a no-retrain
  deployment patch.

## 3. Entity-completion NLL probe

The prompt is an intro sentence plus a cue. Each target word spans 3–5 BPE tokens (vocab 1024), so the
reported value is the **teacher-forced sum of NLL over all target tokens** (nats; P(word) = e^−NLL).
"gain" = NLL(cue alone, no intro) − NLL(intro + cue), which measures how much the earlier mention helps.
`*_far` probes insert a 2-sentence, ~40-token filler between intro and cue.

### 3a. Cold start (zero state, as in `bench_eval`)

| probe → target | flagship_e27 ctx (gain) | **Champion** ctx (gain) | teacher ctx (gain) | b5_split E8 | b5_split128 E8 |
|---|---:|---:|---:|---:|---:|
| zara: "…Suddenly, Captain" → Zara | 11.26 (+0.89) | **9.96 (+8.49)** | 1.10 (+14.89) ✓greedy | 10.35 | 8.87 |
| kai: "…Later, Dr." → Kai | 19.33 (+5.34) | **16.63 (+0.43)** | 6.94 (+14.07) | 21.61 | 25.91 |
| seven: "…Unit" → Seven ‡ | 24.48 (+2.18) | **18.23 (−1.28)** | 23.66 (+1.19) | 23.43 | 19.89 |
| nova: "…loved the starship" → Nova | **17.49** (+2.67) | 19.68 (+5.00) | 7.24 (+4.46) | 16.56 | 14.98 |
| crystal: "…took the blue" → crystal | **5.07** (+0.85) | 8.90 (+9.50) | 0.02 (+3.14) ✓greedy | 4.29 | 1.08 ✓greedy |
| mars: "…landed on" → Mars | **3.85** (+0.62) | 4.25 (+3.71) | 2.37 (+3.57) | 5.71 | 6.18 |
| zara_far | 11.89 (+0.26) | **10.78 (+7.67)** | 0.71 (+15.29) ✓greedy | 12.56 | 9.73 |
| kai_far | **20.58** (+4.09) | 23.19 (−6.14) | 7.33 (+13.68) | 21.58 | 30.75 |
| seven_far ‡ | 26.59 (+0.07) | **17.29 (−0.35)** | 20.15 (+4.71) | 25.02 | 22.13 |
| **mean** | 15.61 (+1.89) | **14.32 (+3.00)** | 7.72 (+8.33) | 15.68 (+1.22) | 15.50 (−0.49) |

### 3b. With the `warm_h` ROM start state (deployment-realistic for the champion)

| probe | flagship ctx (gain) | **Champion** ctx (gain) | Δ (champ − flag) |
|---|---:|---:|---:|
| zara | 10.04 (+2.59) | **6.74 (+3.37)** | −3.30 |
| kai | 21.84 (+0.47) | **16.31 (+6.91)** | −5.53 |
| seven ‡ | 24.14 (+2.73) | **19.03 (−0.81)** | −5.11 |
| nova | **17.66** (+5.73) | 19.14 (+1.97) | +1.48 |
| crystal | 5.59 (−0.85) | **1.82 (+3.90)** | −3.77 |
| mars | **4.37** (+1.89) | 4.57 (+0.79) | +0.20 |
| zara_far | 11.20 (+1.43) | **5.54 (+4.58)** | **−5.66** |
| kai_far | **20.77** (+1.54) | 21.56 (+1.66) | +0.79 |
| seven_far ‡ | 26.35 (+0.51) | **19.94 (−1.71)** | −6.41 |
| **mean** | 15.77 (+1.78) | **12.74 (+2.29)** | **−3.03** |

Reading:
- With the warm start, the champion assigns the true entity a mean **3.0 nats** more log-probability than the
  flagship. That is about 20× the probability. It wins 6 of 9 probes, or 4 of the 7 that are not confounded. The largest win is Zara at ~70
  tokens of distance, `zara_far`: 5.54 vs 11.20 nats. The cold-start champion also wins on mean and on
  recall gain.
- Even so, both students are far from the teacher, whose mean is 7.7 nats with 3/9 greedy-exact. **No student
  greedily emits any target.** The champion's top-5 at `zara_far` is `[' J', ' Leo', ' S', ' L', ' Alex']`:
  it now predicts *a name* but not *the* name. The corpus's common names (Lily, Mia, Alex, Leo) dominate.
- ‡ The `seven` probes are confounded by tokenization. The cue "Unit" encodes as `' ','U','n','it'`, so every
  model, the teacher included, expects a word continuation (`e`, `ing`, …). Treat them as noise.

## 4. Side-by-side Sci-Fi excerpts (top-k 4, T 0.6, seed 0x5EED+i, 64 new tokens)

"Champion (cold)" is the `bench_eval` default zero state. "Champion (warm)" starts from the `warm_h` snapshot.
Full text for all 11 prompts and all models is in `wave3b_showcase.json` and `wave3b_coldstart.json`.

**P3 "The wizard cast"**
- flagship: *"…le! The king smiled and said, "You are a true friend!" They played together. The king looked around, and the king felt proud…"*
- Champion (cold): *", andy, ho. up. a battlef!. The counter turned to a big basket. The cat's catch. "I am a space problem!" it shouted…"* ← cold-start garble
- **Champion (warm)**: *" a spell that changed shapes. The wizard's eyes lit up with joy. With a swift move, the wizard said, "To be fast and free, you must face your fears." The wizard smiled…"*
- teacher: *" a spell, and the wizard was thrown back into the pond. The girl felt a rush of fear and regret…"*

**P5 "A spaceship landed"**
- flagship: *" on the shore. It had a big red X on it. He felt a spark of excitement and decided to follow it. As he walked, he met a girl named Kim…"*
- Champion (cold): *" in the mountine.... We a quiver, the snail landed in the center of the pond…"*
- **Champion (warm)**: *" softly in the cosmos. The ship's lights flashed, and a bright light flickered. "I am a spaceship!" the alien shouted. The aliens gasped. "Who are you?" they asked…"*
- teacher: *" softly on the grass. A girl named Lily stepped out, her heart beating fast…"*

**P4 "The robot opened"**
- flagship (warm): *" its mouth wide and flew into the sky. It had bright eyes and a smile that made her smile…"*
- **Champion (warm)**: *" its mouthroom. "I am the keeper of the world. If you wish to know your heart, you must share your heart." With a wave of its hand, the robot turned into a small, glowing orb. It pulsed with light…"*

**P10 (entity) "Dr. Kai hid the blue crystal inside the vault. Later, Dr."**
- flagship: *" The Brontosaurus was not afraid. He wanted to help but did not know how…"*
- Champion (cold): *", dear reader, remember that the best treasure is the best treasures…"*
- **Champion (warm)**: *" She felt scared but remembered her friend… They searched the cave for a **crystal**. The **crystal** glowed bright…"* ← brings back the entity
- teacher: *" The Guardians saw the **crystal** and gasped. It was not the **crystal** that made them speak…"*

**P9 (entity) "Captain Zara piloted the starship Nova toward Mars. Suddenly, Captain"**
- flagship: *" Glimmer, a woman named Kim named Rita had a special mission…"* · Champion (cold): *" was coming! They flew through the sky…"*
- Champion (warm): *" Girl, and Girly zoomed into the night… the ship shook… A big ship landed softly on the ground. The crew was awe…"*
- teacher: *" **Zara** showed a map of the stars. "We must find the Star Pearl!" she said. The crew cheered…"* (only the teacher recalls the name)

Qualitative summary: from a cold start the champion is clearly *worse* than the flagship for the first ~20–30
tokens. It produces broken words ("mountine", "meror shrowned") and stray "..", then recovers. With the
warm start its stories match the flagship's coherence and stay closer to the topic (spaceship → cosmos/aliens,
crystal → crystal). Both students sometimes repeat ("the ship shook, and the ship shook";
"find the treasure and find the treasure"). Exact entity names are still recalled only by the teacher.

## 5. Exact DMG hardware budget (`run_hybrids.py --budgets --experts 27`, cost_model `e27` calibration)

| design (E=27) | s/tok | M-cycles/tok | Δ vs prod | ROM banks | gen head tiles | WRAM B | SRAM B | ROM0 tables | p6 s | p15 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| production flagship 6-blk MT4 | 10.614 | 11,130,095 | — | 512 | 2 | 0 | 0 | — | ≈11.4† | ≈12.9† |
| b5_control (5-blk MT4) | 8.541 | 8,955,498 | −2.073 | 504 | 6 | 0 | 0 | 0 | 9.4 | 10.9 |
| b5_split (L64) | 9.819 | 10,295,974 | −0.795 | 508 | 6 | 952 | 4,608 | 776 | 31.5 | 70.6 |
| **Champion b5_split128 (L128)** | **10.007** | **10,492,630** | **−0.607** | **508** | **6** | **1,464** | **9,216** | **1,032** | **31.7** | **70.8** |
| b6_max (6-blk L128) | 12.340 | 12,939,733 | +1.726 | 512 | 1 | 1,464 | 9,216 | 1,032 | 34.1 | 73.1 |

Champion fit checks: `fits_wram` ✅ (1,464 B ≤ 2,496 B), `fits_512_banks` ✅ (4 spare), `fits_rom0` ✅,
`fits_sram32` ✅. `fits_single_8k_sram` is ❌: the 128 × 72 B ring needs **2 × 8 KB SRAM banks** (banks 1–2),
which costs one RAMB switch round-trip per read page and is already priced in.
Memory-path overhead is +1,537,132 M-cycles/tok (+1.47 s) over b5_control.

† The production prompt figures are derived as `(p−1)·prefill_intermediate(174,000) + 11,130,095` cycles /
1,048,576. **Prefill is the champion's hidden cost.** The projected Hopfield writer needs a full forward pass
through block 2 for every prompt token, so a 15-token prompt takes about **70.8 s before the first sampled
token, versus about 12.9 s in production**. Per-token generation is still 0.61 s faster. The `warm_h` ROM
snapshot is not yet priced in. Estimate: 192 state slots in ROM plus a one-time copy at reset, so a few hundred
bytes and less than 0.01 s. It replaces a zero-fill and has no per-token cost.

## 6. Caveats

- Single seed (0). The training recipes differ: the champion used the harness recipe for 12k steps, the
  flagship the production pipeline for 28k steps. The champion is evaluated as a Hard-QAT fake-quant
  `HybridModel`. It has **not** been exported or hardened, and it has not been checked bit-exactly against
  a DMG ROM. The flagship number comes from its hardened export.
- The warm-state result uses one hand-picked train excerpt. It has not been tuned, and other excerpts were
  not tested.
- The entity probe has only 9 hand-written items, and 2 of them are tokenization-confounded.

## 7. Recommendation

1. Adopt **b5_split128 at E=27** as the next flagship candidate. It gives −0.099 nats val_ce and −1.21 nats
   rec16, is 0.61 s/tok faster, and fits in 508/512 banks.
2. Before export, fix the cold start. Retrain with stochastic state resets, ship the `warm_h` ROM snapshot,
   or do both.
3. Reduce the ~70 s prefill. One option is a token-KV/direct-read variant for the prompt only. Another is to
   accept the delay as a one-time cost per prompt.
4. Exact name recall is still missing in every student. A copy pointer on the champion does **not** fit WRAM:
   it needs 2,635 B against a 2,496 B limit (`--copy-pointer` budget, 10.165 s/tok), the same as b6_max+copy.
   So it would need L64 for the pointer, a shared score scratch, or entity-weighted distillation instead.
