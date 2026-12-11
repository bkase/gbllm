# GBLLM VSA, Binary Hopfield & Story Memory Lab

Systematic Hard-QAT exploration on the `ds_scifi_1024` Sci-Fi & Fantasy corpus (`scifi_bpe_1024.json`, distilled from `teacher_scifi_tx640` at `1.3797 nats / 0.6457 bpb`) to make the Game Boy LLM both **smarter** (lower validation CE, stronger long-range entity/plot recall, more coherent Sci-Fi stories) and **faster** on a stock 4.194 MHz DMG (`8 KiB WRAM`, `8 MiB / 512-bank MBC5 ROM`).

## Headline Champion Result (`b5_split128`, E=27, 12k steps)

Replacing block 6 with a **5-block, 27-expert MoE + Extended Shift-Based Decays (`1/2, 7/8, 31/32, 63/64`) + Mid-Stack Split-Head Dual-Read 128-Token Binary-Key Modern Hopfield** (2 recency-biased heads + 2 pure-content heads, written after block 2, read at blocks 2 & 4) beats the 28k-step 6-block production flagship on every carried-state metric **in 43% of the training steps, with 16% fewer parameters, and `0.61 s/tok` faster modeled steady DMG latency**:

| Model | Params | Steps | `val_ce` | `bpb` | Fresh (`warm_h`) | `rec16` (`16–63`) | `rec64` (`64–255`) | 9-Probe Entity NLL | DMG s/tok | ROM Banks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `teacher_tx640` (ref) | 51.46M | 8k | 1.3797 | 0.6457 | 1.380 | 1.735 | 2.124 | 7.72 | — | — |
| `flagship_e27` (prod, 6-blk MT4) | 24.28M | 28k | 1.9110 | 0.8943 | 1.975 (`1.981` zero) | 4.164 | 4.042 | 15.77 | 10.614 *(meas.)* | 512/512 (2/6 gen) |
| **`Champion b5_split128 E=27`** | **20.42M** | **12k** | **1.8118 (-0.099)** | **0.8479 (-5.2%)** | **1.897** *(warm ROM)* | **2.951 (-1.213)** | **3.366 (-0.676)** | **12.74 (~20× prob)** | **10.007 *(mod.)*** | **508/512 (6/6 gen)** |

*Honest caveats:*
1. **Cold-start defect**: Continuous BPTT without state resets caused the 12k-step model to struggle from zero state on tokens 0–31 (`fresh_ce=2.100`). A single fixed 192-slot `warm_h` ROM constant (`768 B`, `<0.01 s` copy) immediately drops fresh CE to `1.897`, beating the flagship from token 4 onward; next training wave should add stochastic state resets during BPTT.
2. **Prefill latency**: Writing contextual Hopfield KV after block 2 runs blocks 0–2 on every prompt token (`~31.7 s` for 6-tok / `~70.8 s` for 15-tok prompt vs `~11.4 s / 12.9 s` in production). Token-KV (`b5_fast`, `8.75 s/tok`) avoids this (`~9.6 s / 11.1 s` prefill) at a quality tradeoff.
3. **Cartridge RAM**: The `128 × 72 B = 9,216 B` Hopfield ring uses 2 × 8 KiB MBC5 SRAM banks (32 KiB SRAM header `$0149=$03`, standard MBC5 hardware) plus `1,464 B` of the `2,496 B` untouched stock WRAM (`$D540..$DEFF`).
4. **Hardened export / emulator verification**: All models passed strict Hard-QAT causality and `T=1` parity (`0.0` diff), but Rust lowering / ROM assembly for the hybrid architecture is future deployment work.

## Key Scientific Findings Across All 26+ Hard-QAT Runs

1. **The Memory Chasm (Baselines)**: The Transformer teacher predicts repeated rare words/names **1.00 nats better** than their first occurrence (`1.735` vs `2.737`), whereas every existing `gbllm` student is **0.3–0.5 nats worse** on repeats than on first mentions (`flagship_e27`: `4.164` vs `3.675`) and goes flat in position CE after ~32 tokens.
2. **Binary-Key Modern Hopfield (Track B — Big Winner)**:
   - On 1.3M dense 3k runs, 4-head dual-read Hopfield (`a2_dual4`, 4.5 KiB SRAM) beat baseline by **`-0.0751` nats** (`2.3595` vs `2.4346`).
   - `L=128` (`hopfield_h4_sm_a0_L128`, 1.25M dense) dropped `rec16` by **`-0.802` nats** (`3.929`, already beating 24.3M `flagship_e27`!).
   - Removing recency bias improved `rec16` by another `0.27–0.36` nats, motivating **Split-Head (2 recency + 2 pure-content)** attention.
3. **Stock-WRAM Binary Copy-Pointer Cache (Codex Astra Idea #4 — Recall Breakthrough on Dense)**:
   - Fits completely inside free stock WRAM (`L=64`: `1,171 B`; `L=128`: `2,323 B` ≤ `2,496 B`), directly boosting exact BPE token logits.
   - Alone on dense `d192`, `copypointer_L64_3k` achieved `rec16 = 3.877` (`-0.854` nats!) with `0.0` 4-gram repetition.
   - Combined with Hopfield (`copypointer_plus_hopfield_3k`), the two showed **94% additive superposition** (`val_ce = 2.3157`, **`-0.1189` nats** vs dense baseline!).
   - On MoE-8 with split-head Hopfield (`b5_split`), content heads absorb most of the pointer's gain (`-0.007` extra CE), and `L=128` Hopfield + pointer exceeds free stock WRAM (`2,635 B > 2,496 B`).
4. **Extended Shift-Based Decays & Multi-Layer State (Track A)**:
   - Extending MT4 decays to `(1/2, 7/8, 31/32, 63/64)` (half-lives `21.8` & `44.0` tokens vs `10.7`) improves `rec16` by `-0.255` nats at **zero hardware cost**.
   - 2-layer contextual state (`vsa_mt4_L2_3k`) gains `-0.059` nats overall CE (`2.3755`), though Hopfield beats it on both CE and recall.
   - **Negative results (dropped cleanly)**: Elementwise bipolar binding + cyclic permutation (`vsa_a1c_3k`: `+0.304` nats), ternary selective overwrite (`vsa_a2_3k`: `+0.225` nats), and static ROM product-key SDM (`sdm_c2_joint_3k`: `+0.003` nats) all failed to beat baseline under matched Hard-QAT training.
5. **Hardware Audit Surprises (`hw_budget.md`)**:
   - SRAM bank 0 (`$A100..$BFFF`) has **0 B persistent free space** (overwritten every token); persistent stock RAM is **`2,496 B` of untouched WRAM (`$D540..$DEFF`)**.
   - Each embedding row has **64 B of free padding** (`960/1024 B` used).
   - Dropping 1 FFN block on E=27 (`6 → 5`) triggers a **double speedup (`10.614 → 8.541 s/tok`)**: `-1.034 s` from the removed block plus `-1.040 s` because the 63.75 freed banks upgrade all 4 packed head tiles to generated `POP`-stream tiles.

## Directory Map

- [hw_budget.md](hw_budget.md) & [cost_model.py](cost_model.py): Verified DMG emulator cycle profile, WRAM/SRAM/ROM budgets, and per-mechanism cost calculator.
- [bench_eval.py](bench_eval.py) & [harness.py](harness.py): Shared Hard-QAT distillation runner, causality/`T=1` parity verifier, position-bucketed CE, long-range entity recall NLL, and 8-prompt Sci-Fi generation suite.
- [vsa_state.py](vsa_state.py) & [run_vsa.py](run_vsa.py): Track A (extended decays, bipolar binding, cyclic permutation, ternary selective state, multi-layer state).
- [hopfield_mem.py](hopfield_mem.py) & [run_hopfield.py](run_hopfield.py): Track B (multi-head Binary-Key Modern Hopfield with exact integer XOR+popcount and `exp`-LUT / top-k parity).
- [rom_sdm.py](rom_sdm.py), [run_rom_sdm.py](run_rom_sdm.py), [run_sdm_joint.py](run_sdm_joint.py), [codex_astra_notes.md](codex_astra_notes.md): Track C (LSH & 32×32 Product-Key ROM SDM + Codex Astra 6.2 QAT architecture memo).
- [copy_pointer.py](copy_pointer.py) & [run_copy_pointer.py](run_copy_pointer.py): Stock-WRAM Binary Copy-Pointer Cache.
- [hybrids.py](hybrids.py), [run_hybrids.py](run_hybrids.py), [champion_design.md](champion_design.md): Codex Astra 6.2 split-head hybrid architectures & DMG budget planner.
- Detailed reports in `runs/`: [hopfield_summary.md](runs/hopfield_summary.md), [vsa_sdm_3k_summary.md](runs/vsa_sdm_3k_summary.md), [wave3_moe8_summary.md](runs/wave3_moe8_summary.md), [wave3b_flagship_report.md](runs/wave3b_flagship_report.md).
