# DMG Hardware Budget for VSA / Hopfield Story Memory (hw-analyst)

Status: measured baselines + derived mechanism costs. Model: `cost_model.py` in this directory
(run with `/home/bkase/gbllm-spark/training/.venv/bin/python experiments/vsa-memory/cost_model.py`;
its self-test checks the measured anchors and the bank planner).

## 0. How these numbers were obtained

- **Bit-identical rebuild.** Both production cartridges were recompiled from the hardened checkpoints
  (`student_scifi_moe_d192x27`, `student_scifi_moe_d192x16`) with the README's exact `gbf-cli compile`
  invocation. The ROM SHA-256 matched the published hashes (`9f5a7187…` for E=27 at 512 banks,
  `d1e1d290…` for E=16 at 418 banks).
- **Per-phase profile.** A scratch copy of the workspace dumped the shell's internal labels and bank plan
  (no core files were modified). A scratch profiler then single-stepped generated token #3 in `gbf-emu`
  (prompt `"Deep in the forest"`). Each M-cycle was attributed to a driver label range, or to the banked
  code identified by tracking MBC5 `ROMB0/ROMB1` writes.
  - E=27: profiled token = **11,130,095 M** (10.6145 s); acceptance mean over 23 tokens = 11,126,854 M (10.611 s).
  - E=16: profiled token = **9,971,022 M** (9.509 s); README mean = 9.516 s.
- **4- and 5-block variants.** These were built through the same interactive shell builder, with
  `synthetic_ternary_norm_moe_state_checkpoint`. Only the scratch copy relaxed the `6..=8` block gate.
  The builds give real planner bank counts and confirm the per-block deltas.
  - Data-independent kernels match real weights to the cycle: FFN LUT build, up and down matvecs, router,
    and head tiles.
  - Data-dependent kernels differ by ±5–10%: norm24/isqrt, epilogues, the sampler, and `state_out`, whose
    cost depends on weight sparsity.
  - The synthetic `state_out` code takes 24 banks; the real one takes 29 (E=27) or 28 (E=16). The planner
    formula with the real `state_out` bank count reproduces E16 b6 = 418 banks exactly.
- **RAM liveness check.** At idle, all of SRAM ($A000–$BFFF), every WRAM gap and HRAM were poisoned. The
  emulator then ran prompt → tokenize → prefill → 4 generated tokens, and every changed byte was recorded.
  Both cartridges gave the same result.

## 1. DMG / MBC5 ground truth

| Item | Value |
|---|---|
| CPU clock | 4,194,304 Hz = **1,048,576 M-cycles/s** |
| ROM | MBC5, 512 × 16 KiB = 8 MiB (`$0148=$08`); bank switch: `ROMB0 $2000`, `ROMB1 $3000` (bit 8) |
| Cart type / RAM header | `$0147=$1A` (MBC5+RAM), `$0149=$02` → **one 8 KiB SRAM bank** |
| Larger SRAM option | `$0149=$03` → 32 KiB (4 banks), `$04` → 128 KiB (16 banks); select with `RAMB $4000..$5FFF`; switching costs `ld a,n; ld [$4000],a` = 6 M (12 M for a round trip, since RAMB must be 0 again before any T-MAC SRAM access). `$1B` (MBC5+RAM+BATTERY) would keep the memory across power cycles. |
| WRAM | 8 KiB `$C000..$DFFF` |
| Bank-0 ROM headroom | E=27 driver ends at `$27EE` → **4,113 B** free before the QSQ tables at `$3800..$3FFF` (E=16: 4,537 B) |
| Embedding row padding | stride 1024 B, used 3·192 + 2·192 = 960 B → **64 B spare per token**. Token-only keys/queries cost 0 banks and 0 extra cycles. |

## 2. Memory maps (interactive E=27 / E=16; production layout, `dumps_enabled=false`)

### WRAM (identical for E=27 and E=16)

| Range | Bytes | Owner |
|---|---:|---|
| `$C000..$C17F` | 384 | `act` (u8 zp128, max(d, d_ff)) |
| `$C180..$C23F` | 192 | `yact` (state_out epilogue scratch) |
| `$C240..$C27F` | 64 | **free** |
| `$C280..$C2DF` | 96 | scratch A |
| `$C2E0..$C2EA` | 11 | control bytes (input, rng, expert_sel, …) |
| `$C2EB..$C2FF` | 21 | **free** |
| `$C300..$C3BF` | 192 | scratch B (norm, router, sampler temps) |
| `$C3C0..$C3FF` | 64 | **free** |
| `$C400..$C6FF` | 768 | head LUT pages / T-MAC FFN `P[31]` |
| `$C700..$C7FF` | 256 | logits page |
| `$C800..$C8FF` | 256 | output ring |
| `$C900..$C9FF` | 256 | sampler page |
| `$CA00..$CBFF` | 512 | paged sampler (argmax16, top-k heap) |
| `$CC00..$CCFF` | 256 | shell page (prompt, BPE ids, UI) |
| `$CD00..$CFFF` | 768 | matvec accumulator arena (overlays \|x\| and state-out accumulators) |
| `$D000..$D23F` | 576 | residual `x` (i24 × 192) |
| `$D240..$D53F` | 768 | recurrent state (i32 × 192) |
| **`$D540..$DEFF`** | **2,496** | **free, contiguous, never touched (verified)** |
| `$DF00..$DFFF` | 256 | stack arena (SP=`$DFF0`; `$DF00..$DFBF` (192 B) never reached) |

- **Used: 5,291 B** (planner `bytes_allocated`), plus the 256 B stack arena.
- **Free: 2,645 B** in total: 2,496 B contiguous plus 149 B scattered.
- HRAM: `$FF90..$FFB7` is T-MAC/norm scratch. `$FF80..$FF8F` and `$FFB8..$FFFE` (87 B) were untouched.

### SRAM bank 0 — the "free 4.75 KiB" premise is wrong

| Range | Use (time-multiplexed *within* each token) |
|---|---|
| `$A000..$A0FF` | harness canary, reserved (untouched) |
| `$A100..$A4FF` | norm24 threshold byte-planes (live inside each norm24) |
| `$A100..$BFFF` | **T-MAC FFN LUT pages `P[0..30]`** (each page 0–242 used), live during every FFN block |
| `$A100..$ACFF` | i24 logits, 3 × 1024 = 3,072 B (head phase) |
| `$B000..$BFFF` | head Gray LUTs, 8 groups × 2 pages (head phase) |

- The poison test showed that **every page from `$A100` to `$BF00` is rewritten every token**. This
  includes `$AD00..$AFFF`, which holds FFN LUT pages 12–14.
- **No SRAM-bank-0 byte can hold state across tokens.** On the stock single-8 KiB cartridge, the only
  persistent free RAM is the 2,496 B WRAM block plus the small gaps.
- A 4,608 B Hopfield cache therefore needs MBC5 RAM bank ≥1 (`$0149=$03`, 32 KiB), or must shrink to
  ≤2,496 B in WRAM.

## 3. ROM bank map

| Region | E=27 × 6 (512) | E=16 × 6 (418) |
|---|---:|---:|
| bank 0 driver (+ QSQ tables) | 1 | 1 |
| T-MAC expert up/down streams (E × 2.25 banks per block) | 365 (1–365) | 216 |
| params | 1 | 1 |
| state_out V3 weights-as-code (192 × 192, i32) | **29** | 28 |
| embeddings (1024 × 1024 B, includes precomputed state_in) | 64 | 64 |
| packed head tiles (2 banks/tile) + head LUT builder | 4 × 2 + 1 = 9 | 0 + 1 |
| MoE router (1/block) + scales (2/block) | 6 + 12 | 6 + 12 |
| FFN LUT builder, isqrt48 | 2 | 2 |
| UI, tokenizer, id_bytes | 3 | 3 |
| code-generated head tiles (whole banks + tails) | 20 whole (2 tiles = 2,048 rows × 219 B) | 84 (6 tiles) |
| **free** | **0** | **94** |

Per-FFN-block ROM cost = 2.25·E (experts) + ⌈E/14⌉ (scales) + 1 (router):
**63.75 banks for E=27, 39 banks for E=16.**

A generated head tile costs 13.69 banks, versus 2 for a packed tile. Each upgrade therefore needs
**+11.69 banks** and saves **272,636 M (0.260 s)**.

## 4. Steady-token M-cycle breakdown (measured)

| Phase | E=27 M-cycles | s | E=16 M-cycles | s |
|---|---:|---:|---:|---:|
| prologue (boundary + `emb_copy24` with precomputed state_in) | 12,603 | 0.012 | 12,603 | 0.012 |
| **LinearStateBlock: state_update** (decay + delta, 863 M/slot) | 165,727 | 0.158 | 164,685 | 0.157 |
| **LinearStateBlock: state_out** 192 × 192 V3 i32 code (17.1 M/weight) | 630,210 | 0.601 | 628,537 | 0.599 |
| **LinearStateBlock: state_out_ep + residual** | 122,625 | 0.117 | 122,673 | 0.117 |
| *LinearStateBlock total* | *918,562* | *0.876* | *915,895* | *0.873* |
| **per FFN block (mean of 6)** | **1,083,923** | **1.034** | **1,071,613** | **1.022** |
| ├ norm24 + isqrt48 bank | 127,160 | 0.121 | 125,588 | 0.120 |
| ├ T-MAC LUT build (48 groups, shared with router) | 58,435 | 0.056 | 58,435 | 0.056 |
| ├ ternary_norm router (671·E + 104) | 18,232 | 0.017 | 10,847 | 0.010 |
| ├ FFN up 384 × 192 | 274,452 | 0.262 | 274,442 | 0.262 |
| ├ up_ep16 (requant + GELU LUT) | 129,377 | 0.123 | 125,147 | 0.119 |
| ├ FFN down 192 × 384 (3 LUT rebuilds + matvec) | 379,910 | 0.362 | 379,910 | 0.362 |
| └ down_ep24w + residual | 96,358 | 0.092 | 97,243 | 0.093 |
| × 6 blocks | 6,503,540 | 6.202 | 6,429,676 | 6.132 |
| final norm24 | 123,891 | 0.118 | 123,342 | 0.118 |
| **tied V1024 head** | **3,308,232** | **3.155** | **2,217,560** | **2.115** |
| ├ init C_off + fill 1024 SRAM logits | 26,435 | | 26,435 | |
| ├ generated 32-lane tile (×2 / ×6) | 364,758 each | 0.348 | 364,758 each | 0.348 |
| └ packed Gray T-MAC tile (×4 / ×0) | 637,394 each | 0.608 | — | |
| sampler (13 pages argmax + top-4 heap + draw) | 261,994 | 0.250 | 260,049 | 0.248 |
| UI render tail | 1,273 | | 11,897 | |
| **Total** | **11,130,095** | **10.614** | **9,971,022** | **9.509** |

Prefill: intermediate prompt tokens run only `advance_state`, which is embedding + state update ≈
**174k M (0.166 s)**. Any memory *write* that depends on `x` (deep features) would force a full forward
for every prompt token.

## 5. Speed wins: dropping FFN blocks

| Architecture | M-cycles/tok | s/tok | ROM banks | gen tiles | free banks |
|---|---:|---:|---:|---:|---:|
| E=27 × 6 (prod) | 11,129,965 | 10.614 | 512 | 2 | 0 |
| **E=27 × 5** | 8,955,498 | **8.541** (−2.07 s) | 504 | 6 | 8 |
| **E=27 × 4** | 7,871,575 | **7.507** (−3.11 s) | 440 | 6 | 72 |
| E=16 × 6 (prod) | 9,971,024 | 9.509 | 418 | 6 | 94 |
| E=16 × 5 | 8,899,411 | 8.487 | 379 | 6 | 133 |
| E=16 × 4 | 7,827,798 | 7.465 | 340 | 6 | 172 |

For E=27, dropping one block saves 1.034 s of FFN time. It also frees 63.75 banks, which upgrade the
4 packed head tiles to generated tiles: −1,090,672 M, another 1.04 s.

Synthetic-weight cross-check:
- E27b5: 8.538 s and 499 banks with the synthetic state_out; +5 real state_out banks gives 504.
- E27b4: 7.433 s.
- Note: the interactive shell currently admits only `6..=8` MoE blocks (`is_supported_interactive_subword_topology`), so 4 or 5 blocks needs that gate relaxed.

Bonus speed win found while auditing (not memory):
- `state_out` is the single most expensive state op (630k M, 29 banks).
- Re-lowering it to T-MAC would cost ≈259k M and <1 bank: requant the i32 state to u8, then a 192 × 192
  packed matvec. This changes numerics and needs QAT.
- On E27 × 6 the freed 28 banks also buy 2 more generated head tiles: **10.614 → ≈9.74 s**.

## 6. Mechanism costs (derived; `cost_model.py`)

Columns: Δ M-cycles/token (including any lost generated head tiles) · s/tok on E27×6 → E27×5 → E27×4 →
E16×6 · extra RAM · ROM.

| Candidate | Δ M/tok (E27×6) | s/tok 27×6 / 27×5 / 27×4 / 16×6 | WRAM | SRAM | ROM Δ banks | single 8K SRAM? | fits 512? |
|---|---:|---|---:|---:|---:|---|---|
| **A1** VSA bipolar k,q ∈ {±1}^192 + per-band Π(h) | **+8,280** | 10.622 / 8.549 / 7.515 / 9.517 | +768 (unbind buffer) or 0 (+4.3k M) | 0 | 0 (k,q = 48 B in the 64 B emb padding) | yes | yes |
| **A2** ternary selective state (25% active, gated decay) | **−122,375** | 10.498 / 8.424 / 7.390 / 9.392 | 0 | 0 | 0 (k: 48 B 2-bit; k+q needs base-3 packing to 63 B) | yes | yes |
| A2′ delta-rule on top of decay (25%) | +4,800 | ≈ baseline + 0.005 s | 0 | 0 | 0 | yes | yes |
| **A3** 2 × 192 interleaved, V3 state_out | +1,602,980 | **does not fit** (526 banks) / 10.069 / 8.516 / 10.518 | +768 | 0 | +29.6 | yes | **no** on E27×6 |
| A3 3 × 96 interleaved, V3 state_out | +1,327,636 (all 6 gen tiles lost) | 11.880 / 9.547 / 8.253 / 10.255 | +384 | 0 | +15.1 | yes | yes |
| A3 2 × 192 interleaved, T-MAC state_out | −229,662 | 10.395 / 8.842 / 7.808 / 9.810 | +768 | 0 | −27.2 | yes | yes |
| **B** Hopfield L=64, 1 × 192-bit key × 48 int8, top-4 shift-add, x-projections | +626,671 (1 gen tile lost) | 11.212 / 8.878 / 7.845 / 9.847 | +24 | **4,608 (RAM bank 1)** | +0.9 | **no** (needs `$0149=$03`) | yes |
| B L=64, 4 heads × 48-bit × 12 int8, exp-LUT softmax + ALiBi | +711,191 | 11.293 / 8.959 / 7.925 / 9.927 | +24 | 4,608 | +0.9 | no | yes |
| **B** L=32 in WRAM (2,304 B) | +619,011 | 11.205 / 8.871 / 7.837 / 9.839 | **+2,328 (fits 2,496)** | 0 | +0.9 | **yes** | yes |
| B L=128 (RAM banks 1+2, 9,216 B) | +641,979 | 11.227 / 8.893 / 7.859 / 9.861 | +24 | 9,216 | +0.9 | no | yes |
| B L=64, token-only q/k (from emb padding) | +487,525 | 11.079 / 8.746 / 7.712 / 9.714 | +24 | 4,608 | +0.3 | no | yes |
| **C** ROM LSH-SDM 64 × 32 × (128-bit key + 48 B ternary delta) | +287,174 (E27×6: 1 gen tile lost); **+14,538** otherwise | 10.888 / 8.554 / 7.521 / 9.523 | +64 | 0 | **+8** | yes | yes (E27×5 lands exactly on 512) |
| C with 64 B deltas | same | same | +64 | 0 | +11 | yes | yes |

Notes on the derivations:

**Hopfield (B)**
- The memory operations themselves are cheap: score 14.7k M (XOR + popcount LUT, 9 M/key-byte, from a
  WRAM-resident template with the query patched in as immediates), top-4 3.6k, write 0.4k, RAMB 24 M —
  about **19k M (0.018 s)** in total.
- **The cost is in the projections:**
  - q/k: 192 rows × 715 M on a block's existing T-MAC LUTs = 139k
  - v: 48 rows + requant = 50k
  - out: 48 → 192 + i24 residual epilogue = 146k
- Any B variant therefore costs ≈0.33 s/token unless k, q and v are token-only or state-derived.
- Exp/popcount/ALiBi LUTs (576 B) fit in the bank-0 ROM headroom.

**VSA bipolar (A1)**
- Binding k⊙v with a token-only v folds into the precomputed state_in, at zero cost.
- Π must be a physical rotation (3.96k M), because the V3 `state_out` code bakes in absolute state
  addresses.
- Unbinding q⊙h is 4.3k M into a 768 B buffer, with `state_out` recompiled to read it.

**Ternary selective state (A2)**
- Gating skips the 863 M/slot decay multiply on k=0 slots. At 25% density that saves 122k M.
- Ternary k (48 B) plus bipolar q (24 B) needs 72 B, more than the 64 B padding. Either pack k in base 3
  (39 B + 24 B = 63 B) or double the embedding stride (+64 banks).

**Interleaved state blocks (A3)**
- They read `norm(x)`, so prefill would need a forward pass up to their depth for every prompt token.
- The V3 `state_out` is the killer (630k M and 29 banks per 192 × 192).

**ROM SDM (C)**
- It is read-only static memory, with no per-story writes.
- At E27×6 there are no free banks, so it costs one generated head tile (0.26 s). On E27×5 or ×4 it is
  nearly free (+0.014 s).

## 7. Bottom line for the lab

1. Persistent RAM budget on the stock cart is **2,496 B of WRAM** (`$D540..$DEFF`). SRAM bank 0 holds
   0 persistent bytes. Anything bigger needs a 32 KiB-SRAM MBC5 header (`$0149=$03`), costing 12 M per
   access window.
2. **A1 and A2 are essentially free in hardware**: ≤ +8k M, 0 banks, ≤768 B WRAM, and A2 can even be
   −0.12 s. Story-memory value per cycle is highest here.
3. **B is dominated by its learned projections (~0.33 s), not by the associative read (~0.02 s).** Token-
   or state-derived keys and values are the lever. B with L=32 fits the stock cart.
4. **E27 × 5 + any A or C mechanism ≈ 8.55 s/tok** (−2.06 s versus production), with 8 spare banks.
   **E27 × 4 ≈ 7.5 s/tok** with 72 spare banks. A T-MAC `state_out` would cut a further ≈0.35 s.

## 8. Reproduce

All of this was done from scratch directories; no core repo files were modified:
- Bridge `training/artifacts/student_scifi_moe_d192x{27,16}` with `gbtrain.bridge.bridge_hardened_export`.
- `gbf-cli compile --profile interactive-subword-dmg …`, as in the E=27 README.
- A scratch workspace copy with a `GBF_LABEL_DUMP` label/bank-plan dump in `build_state_subword_shell_rom_impl`.
- A `GBF_SYNTH_BLOCKS` / `GBF_SYNTH_EXPERTS` synthetic-checkpoint hook, with the MoE block gate relaxed to `2..=8`.
- A `gbf-emu` single-step profiler that tracks MBC5 bank writes, plus a poison-diff RAM liveness checker.
