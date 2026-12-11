# Wave 3 champion design

**Test the head split on MoE-8 before spending a flagship training run.** On the same dense backbone, removing learned age bias from the dual reader improves 16–63-token recall CE by 0.2700 nats and costs 0.0237 nats of overall CE. Doubling the early cache produces the best recall in both repeat-distance buckets. These observations motivate two independent choices about which heads may use age, and which token representations are worth storing.

## What the eleven Track B runs establish

Hard-QAT CE in nats, lower is better. The first two controls and the eleven Hopfield variants ran for 3,000 steps. The E27 control is a 24.3M-parameter, 28k-step checkpoint. The recall columns score predictions of previously seen rare/entity tokens, grouped by distance to their last occurrence. [Results and generation metrics](runs/hopfield_summary.md) · [Metric definition](bench_eval.py)

| Writer and reader | Val CE | Recall 16–63 | Recall 64–255 | Rare first |
|---|---:|---:|---:|---:|
| Dense control | 2.4346 | 4.7309 | 4.6096 | 4.4610 |
| MoE-8 control | 2.1272 | 4.3844 | 4.2757 | 3.9765 |
| E27 flagship | 1.9110 | 4.1645 | 4.0425 | 3.6750 |
| a0, 4 heads | 2.3876 | 4.5476 | 4.6468 | 4.4611 |
| a0, 1 head | 2.4041 | 4.6395 | 4.5952 | 4.4524 |
| a0, 4 heads, top-4 | 2.3927 | 4.6897 | 4.6223 | 4.4270 |
| a2, 4 heads, dual4 | **2.3595** | 4.2617 | 4.6072 | 4.4028 |
| a0, 4 heads, state removed | 2.5005 | 4.9561 | 4.8393 | 4.6307 |
| a2, 4 heads, single read | 2.3794 | 4.3771 | 4.5925 | 4.4539 |
| a0, 4 heads, no age bias | 2.3901 | 4.1885 | 4.6127 | 4.4842 |
| a0, 8 heads | 2.3763 | 4.6236 | 4.6494 | 4.4350 |
| a0, 4 heads, L128 | 2.3689 | **3.9295** | **4.2600** | 4.4383 |
| a2, 4 heads, dual4, no age bias | 2.3832 | 3.9917 | 4.5730 | 4.4664 |
| a2, 8 heads, dual4 | 2.3639 | 4.3901 | 4.6116 | 4.4155 |

All Hopfield rows use L64 and full-window exponential-LUT retrieval unless marked otherwise. At a0, four heads improve overall CE over one by 0.0165. Eight improve it a further 0.0113 while worsening midrange recall. Top-4 trails full-window retrieval on both overall CE and midrange recall. Removing recurrent state gives the worst result in all four columns. Keep state and test a longer decay horizon. The slowest extended band has a 44-token half-life, up from 10.7 in MT4.

At a2, a second read improves overall CE by 0.0199 and midrange recall by 0.1154, with a 0.0147 penalty in the far bucket. Eight heads lose to four at both distances in the dual layout. The four-head dual reader improves carried-state validation CE by 0.0751 over dense, yet improves far recall by just 0.0024. Its best evidence is for the aggregate objective.

At a0, disabling age improves midrange recall by 0.3591. The L128 biased reader gains 0.6181 in midrange and 0.3868 in far recall over its L64 counterpart. Relative to the dual L64 CE winner, L128 gives up just 0.0094 overall and gains 0.3322 and 0.3472 on the two recall buckets. Its 3.9295 beats the flagship's 4.1645 in midrange. The flagship leads on far recall, first mentions and overall CE. L128 covers only part of the 64–255 bucket. Explanations involving syntax, BPE boundaries or entity-specific heads are hypotheses. All eleven dense models scored 0/7 on generated entity hits, and the available runs give no between-seed variance.

## Split-head read and the two cartridges

Use four 48-bit keys and four 12-byte values per position. At each read site two heads learn a separate age table. The other two have a structurally zero age term under float training, Hard QAT and integer table export. Their score can depend on query/key similarity across the whole valid window. The residual can itself encode position. The intended specialization is for the biased heads to learn local syntax and the content heads to retrieve earlier mentions. Compare 4/0, 0/4 and 2/2 with all other settings fixed. Inspecting the learned age tables and attention by distance would test that interpretation.

The split adds zero KV bytes, projections, scans or heads over an existing four-head reader. The two omitted age tables save 2×L ROM bytes **per reader**. Two reads share one KV write, each with its own temperature and age parameters. This second read has a real steady-token cost.

| Candidate (extended decay) | Read sites and window | ROM banks / 512 | Generated head tiles / 6 | Extra WRAM | Persistent SRAM outside bank 0 | Modeled s/token |
|---|---|---:|---:|---:|---:|---:|
| E27×6 production reference | none | 512 | 2 | 0 | 0 | 10.614 |
| E27×5, full contextual projections | 2, 4 / L64 | 508 | 6 | 952 B | 4,608 B | 9.819 |
| **Fast E27×5** | 0, 4 / L64, token KV and direct reads | **506** | 6 | 952 B | 4,608 B | **8.748** |
| Fast E27×5 plus WRAM pointer | same | 507 | 6 | 2,123 B | 4,608 B | 8.907 |
| Fast E16×5 | same, pointer off | 381 | 6 | 952 B | 4,608 B | 8.695 |
| **MaxIQ E16×6** | 2, 4 / L128, contextual | **422** | 6 | 1,464 B | 9,216 B | **10.975** |
| MaxIQ E26×6 | same | 510 | 2 | 1,464 B | 9,216 B | 12.076 |

**Champion-Fast.** Dropping the sixth E27 block buys 1.034 seconds in FFN time and upgrades all four packed vocabulary head tiles, saving another 1.040 seconds. Starting from 8.541 s/token leaves only about 0.46 seconds for memory at the 9.0-second target. Two full projected reads exceed that allowance. The fast experiment learns per-token K and V, packs up to 64 of the 72 bytes into embedding padding, and spills the remaining 8 bytes/token into a separate ROM table. Each query takes 192 residual signs. The later reader rotates lane addressing by 48. The first reader adds the 48 retrieved values to lanes 0–47. The second adds to lanes 48–95. This removes both learned query/output pairs and their norm/LUT builds. Training must establish whether the reduced projections retain recall. The full projected E27×5 is still a faster-than-production alternative if it wins on quality.

The optional head-level copy pointer adds 1,171 B of stock WRAM for 64 transitions, each with a 128-bit context key and a 16-bit successor ID, plus metadata. A tied Q/K projection scores earlier contexts. The eight selected successors compete with a learned no-copy outcome for probability mass. Because the key depends on the last FFN, building this ring runs all five blocks even with token-only Hopfield KV. On Fast E27×5 it raises six-token time to first output from 9.580 to 41.614 seconds and 15-token time from 11.077 to 100.486 seconds. Leave it off for the fast-prefill candidate. With L128 Hopfield, the combined 2,635 B would exceed contiguous WRAM under this scratch layout. [Copy-pointer contract](copy_pointer.py)

**Champion-MaxIQ.** Use six blocks, projected writes and both projected reads, L128 and the winning state. Start at E16. E26 is the capacity candidate if matched training improves quality enough to justify four packed head tiles. At E26 just two planned banks remain. Both candidates fit the bank planner under the stated lowering assumptions. Actual shell support for five blocks, hybrid kernels, ROM packing and emulator acceptance remain deployment work. [Hardware measurements and shell gate](hw_budget.md)

## Prompt prefill and steady generation

Track B uses **zero-based, post-FFN placement**. Its a0 runs block 0, and its a2 runs blocks 0, 1 **and** 2. A write after exactly two FFNs uses index 1. On tokens 0 through P−2, a contextual writer must also materialize state output, normalize the writer input, project K and V, and write one slot. It can skip both reads, the remaining FFNs, vocabulary head and sampler. A token-table writer needs only the recurrent update and a 72-byte KV insertion. The optimized Python prefill path implements this distinction. [Track B placements](run_hopfield.py) · [Hybrid forward and prefill](hybrids.py)

E27×5, extended state, L64, no pointer. Times are seconds. “Prefix” counts P−1 intermediate tokens. “First output” also counts the last prompt token at the modeled full-ring steady cost. Hardware can scan fewer valid entries on a cold start. Tokenization and interactive I/O before model execution are excluded.

| KV source | M-cycles/intermediate token | Prefix P=6 | First output P=6 | Prefix P=15 | First output P=15 |
|---|---:|---:|---:|---:|---:|
| Baseline, no KV | 174,000 | 0.830 | 9.371 | 2.323 | 10.864 |
| Token table, direct reads | 174,442 | 0.832 | 9.580 | 2.329 | 11.077 |
| Context after block 0 | 2,385,332 | 11.374 | 21.193 | 31.848 | 41.667 |
| Context after two FFNs, index 1 | 3,469,255 | 16.543 | 26.362 | 46.320 | 56.139 |
| Context after block 2, dual4 | 4,553,178 | 21.711 | 31.530 | 60.791 | 70.610 |

All contextual rows use the same two projected readers and therefore the same steady 9.819 s/token. For example, the a2 prefix estimate sums 174,000 M for advance-state, 752,835 M for state output and epilogue, 3 × 1,083,923 M for FFNs, 184,835 M for fresh norm and LUT, roughly 189,327 M for K/V projections and 412 M for the SRAM write. Divide by 1,048,576 M/s. The token-only variant adds 442 M per intermediate token and zero prefix FFNs. The Track B comparisons establish a reason to pay for contextual keys. The size of that benefit on MoE is open.

## Budget assumptions and reproduction

The runner applies the bank planner to the combined architecture before assigning generated head tiles. It uses the E27 calibration at E25–27 and the E16 calibration below that. Dense training builds use the MoE planner as a proxy. ROM and RAM counts and timings for hybrids are planning outputs. Only the production baselines have measured emulator timing. [Kernel constants and bank planner](cost_model.py) · [Per-preset composition](run_hybrids.py)

- The 32 KiB MBC5 RAM configuration has four 8 KiB banks. Bank 0 has zero persistent space. Lay out whole 72-byte slots, 113 at most per bank. L64 occupies bank 1. L128 occupies banks 1 and 2. One select-and-restore costs 12 M. Both readers reuse WRAM scratch and the same SRAM ring. The planner counts score scratch, query, value accumulators, code template and ring bookkeeping against the 2,496 contiguous free WRAM bytes.
- For a projected writer, K and Q are distinct weights. A second read adds a distinct Q/O, window scan and value reduction. Each insertion sees a changed residual and pays a fresh norm and input LUT build. The estimate charges a score-buffer revisit for max-relative exponentiation and bank switching. It reserves one switchable ROM bank for kernel code and checks exp/popcount/age tables against fixed-bank space. Machine code size, cycle counts, and fixed-bank glue still need measurement.
- A1c reserves 48 embedding bytes for state keys/queries and 768 WRAM bytes for unbinding. A2 reserves 48 embedding bytes for two-bit keys. Actual A2 decays every slot and halves active-slot decay. Its estimate charges key decode and an extra shift at 25% write density. Token KV spills increase when state occupies padding. Extended decay uses the existing state geometry and update kernel.
- Run `python experiments/vsa-memory/run_hybrids.py --budgets` to list each preset's modeled M-cycles/token, ROM plan, WRAM, SRAM and both prompt estimates. Run `--test` for CPU Hard-QAT causality, T=1 parity, prefill parity across full rings, trainable age rows, parameter counts and budget gates.

## Wave 3 GPU queue

Use the Track B dataset, teacher, seed 0, 64 lanes × 256 tokens, 3,000 steps, the same 35% float warmup, distillation schedule and Hard-QAT evaluator. Use `ternary_norm`, temperature 8, straight-through unit gate and balance weight 0.04 on every MoE. The following names are accepted by `run_hybrids.py --run`.

1. **Depth and state controls.** Run `b5_control`, then `b5_decay`. Compare with the existing six-block MoE-8 control (2.1272 overall, 4.3844 midrange, 4.2757 far). This measures the price of dropping one block and the contribution of the longer bands.
2. **Age and capacity.** Run `b5_recent`, `b5_content`, `b5_split`, then `b5_split128`. Fix the contextual write at 2, second read at 4, and extended state. The first three isolate the age split. The fourth changes only ring length.
3. **Prefill and projection cost.** Run `b5_a0`, `b5_token`, `b5_fast`, then `b5_fast_copy`. Relative to `b5_split`, move insertion earlier, then replace contextual KV with token KV, then replace projected reads with direct reads, then enable the pointer. Compare `b5_a1c` and `b5_a2` to `b5_fast` for state selection.
4. **Full-depth quality.** Run `b6_max` against `b5_split128` and the existing six-block control. All screening jobs above use E8. Repeat the winning candidates and matched controls with a second seed. Record overall CE, both repeat buckets, rare-first CE and generated entity hits.
5. **Flagships.** Promote Fast through `fast_e16` then `fast_e27`, and MaxIQ through `max_e16` then `max_e26`. These names use extended decay and pointer off. Use the runner overrides `--state`, `--experts` and `--copy-pointer` to promote a winning configuration and recalculate its budget. Compare at matched token counts and QAT schedules, including a six-block same-expert control. Claim a Fast win only if overall CE and both recall CEs improve, and a compiled emulator run beats 10.614 s/token. Report the narrower 8.7–9.0 s/token objective separately. The E27 flagship quality targets are 1.9110, 4.1645 and 4.0425 respectively.


## CPU verification

Twelve full-width builds passed the shared Hard-QAT harness at batch 2 and sequence length 8 (seed 0). Maximum future-logit leakage and batched-versus-stepped logit difference were both zero. The largest reported carried-state difference was 9.54e−7. All twelve also matched full-sequence final logits and state when prefilling 15 tokens from a full ring. The projected L64 split models have 1,150,392 / 6,339,192 parameters at five blocks (dense / MoE-8) and 1,298,424 / 7,524,984 at six. All 17 named preset budgets pass. These checks establish implementation parity and modeled fit. Wave 3 training and emulator measurement will determine the quality and timing outcomes.
