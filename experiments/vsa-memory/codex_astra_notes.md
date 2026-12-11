# What the ROM buys us

E=27 fills all 512 banks. Start the hardware experiment on E=16-fast (418 banks), or replace a whole MoE layer on E=27 and repack. Treat the 3–10 ms target as a budget of **3,146–10,486 M-cycles for the entire added operation** at 1,048,576 M-cycles/s. The E=27 figure of 10.611 s/token is measured. Both SDMs have a small host-side layer-replacement measurement below. DMG latency remains unmeasured. [Cartridge measurements and model configurations](../../docs/experiments/interactive-scifi-moe-e27/README.md)

| Per block at default width | C1, 64 buckets × 32 keys | C2, 32 × 32 product keys |
|---|---:|---:|
| Addressable value rows | 2,048 | 1,024 |
| Packed keys + signed 48-byte values | 131,072 B (8 banks) | 49,664 B (3 banks + 512 B) |
| Packed key bytes scanned per token | 512 B | 512 B |
| Other address work | 6 × 192 ternary hash coefficients | Merge top four per half over 16 pairs |
| Value bytes fetched | 192 B | 192 B |

Both paths use the signs of 128 residual channels as their query. Both have another 9,216 ternary output coefficients and 192 row scales. Allow space for those, bank layout, code and the 256-byte popcount table. At the upper time target the scan alone gets at most 20.5 M-cycles/byte. A scalar output projection averaging even one M-cycle per coefficient would consume 8.8 ms alone. Measure query packing, key scan, selection, bank switches, readout and projection separately before promising any latency. Consider a grouped output projection as a second ablation if readout dominates.

C1 groups keys by bucket with stable local ties. A bank can hold eight complete buckets if keys and values use separate contiguous arrays within each bucket. C2 ranks on summed half-distances. Any half-key below fourth has at least four predecessors that would beat it paired with the same other half, including ties broken by address. This gives an exhaustive top-four result from at most 16 final pairs. Place the two small dictionaries and popcount LUT where all scans can access them without a bank switch. Four value fetches may touch different banks. With 48-byte rows, either handle bank crossings or pad each bank after its last whole row.

## Frozen-trunk pilot on Sci-Fi text

I replaced the final E=27 FFN with each hard SDM, froze the remaining student, and fitted the replacement for 128 AdamW steps at 0.002 on 8,192 training tokens. The loss mixes 25% next-token CE and 75% soft-target CE against the intact E=27 logits, plus C1’s routing auxiliary loss. Both arms saw the same minibatches. The validation set contains 32 random 128-token windows with fresh initial state, totaling 4,096 predictions. This pilot uses a different window protocol from the cartridge’s published CE. Reproduce with `PYTHONPATH=training:experiments/vsa-memory python experiments/vsa-memory/run_rom_sdm.py --probe` in the training environment.

| Final block | Held-out CE (nats/token) | Distinct rows read |
|---|---:|---:|
| Intact E=27 | 2.1110 | — |
| Removed | 2.3061 | — |
| C1 LSH | 2.3033 | 1,864 / 2,048 |
| C2 product keys | 2.3014 | 906 / 1,024 |

Both memories accessed a broad set of rows yet recovered little of the removed FFN's 0.1951-nat advantage. This single-seed run provides no basis to claim C2 beats C1, improved stories, or faster DMG generation. Before spending on a full replacement run, test additive stabilization (initialize the residual contribution near zero) or allow the upstream query basis to adapt.

## Three hard-QAT failure modes

1. **Dead or biased sign bits.** Zero must map consistently to +1. The hard query signs come from integer activation codes after RMS normalization. With a binary key, use sign in the forward pass and the derivative of clamp(x, −1, 1) in the backward pass. Initialize key latents inside its active region and track the fraction outside it. Pre-normalize queries and monitor the mass of exact zero codes and correlations between bits. Positive row scales cancel in sign retrieval only while their quantized value stays positive. Calibrate the output projection immediately before the hard switch and check clipping and residual-delta RMS across the switch.
2. **Silent hash collapse.** A hard bucket index cuts the task gradient. Compute a training distribution over all bit patterns using log p(b) = Σᵢ log σ((2bᵢ−1)ℓᵢ), with the hard integer hash scores scaled by 8/(127√192) for this surrogate. Multiply the chosen delta by a forward unit gate with gradient ∇log p(chosen). Add 0.01 B Σ stopgrad(f_b) mean(p_b) and 0.01 meanᵢ KL(Bernoulli(mean σ(ℓᵢ)) ∥ Bernoulli(½)). Joint balance detects correlated bits with balanced marginals. Track held-out per-bucket load, dead rows, and slot overlap across story contexts. Random-input coverage tests establish reachability only. Exact duplicate prototypes or saturated bit gradients can still require reseeding.
3. **Hard top-k, integer rounding and over-sharp softmax.** On bipolar keys, dot = d_k − 2 popcount(xor). A Hamming-temperature τ therefore requires dot logits divided by 2τ. Scale initial surrogate logits by 1/√d_k; if fitting temperature, use τ_min + softplus(t). Integer ranking always breaks ties by ascending ROM address. Hard reads here use rank weights [4,2,1,1]/8 and (sum+4) arithmetic-shifted three bits, including for negative sums. Backpropagate through selected softmax scores and clipped value latents, with exact hard forward values. For an exp-LUT variant, subtract the winner before indexing, bound the integer denominator away from zero, and specify accumulator width and signed rounding. Integer casts and gradients through a saturated exp table alone will strand the keys. Monitor gradients on selected keys separately from the value and projection gradients.

## Where the 0.5324 nats/token could come from

Every state write sees only a normalized token embedding. At time t the sole inter-token channel is h_t = diag(decay)h_{t−1} + W_in norm(E[token_t]). Within a decay band, all 48 slots use the same temporal weighting. Six downstream nonlinear blocks can decode the resulting mixtures, but none writes contextualized features back for the next token. The longest half-life is log(0.5)/log(15/16) = 10.74 tokens. At a lag of 64 tokens its weight is 0.0161. Twenty-seven experts per block add conditional capacity while preserving this same temporal channel. A ROM read can supply a learned story prior; remembering which newly named pilot has the blue key requires the prefix to leave distinguishable state. [Student forward path](../../training/gbtrain_torch/model.py)

The 640-wide, ten-layer attention teacher can retrieve from specific prefix positions after context mixing. Width, depth, topology, quantization, active parameters and optimization all differ. The aggregate CE difference cannot apportion their contributions. E=16 → E=27 improved CE by 0.0308 on the recorded runs. Measure full-prefix versus shuffled-early-prefix CE on held-out stories and exact accuracy on counterbalanced nonce bindings at lags 8, 32, 64 and 128. Add FP/Hard pairs and the same data, seeds, token budget and distillation objective to separate routing and quantization losses.

## Five architecture decisions to test

1. **Start with C2 as a replacement for one FFN.** Retrain with the teacher. Compare C1 at matched slot count (64 × 16 versus 32²), then compare the default 512-byte scan configurations. Include a same-depth FFN removal control. Publish held-out hard CE, binding accuracy by lag, ROM occupancy and debugger M-cycles per generated token.
2. **Write context after an FFN.** Split the 192 recurrent lanes, e.g. 128 on embeddings and 64 after block two. Test against the same split with both writes before block zero. Later writes gain access to contextualized features but force the first two FFNs to run during prompt prefill. Time prefill independently.
3. **Extend the last decay bands.** Try 31/32 and 63/64 (Q8.8 raw 248 and 252). Their linear half-lives are 21.83 and 44.01 tokens. For k=5 or 6 and magnitude m=abs_wide(h), compute m − ((m + 2^(k−1) − 1) >> k), then restore the sign. This matches round-half-away for m(1−2^(−k)) and costs shifts/adds. Raw signed h − (h >> k) has biased rounding. Even the correct rounded recurrence can stick at small magnitudes. Check integer impulse tails, saturation under repeated writes, and learned input gain. [State rounding contract](../../gbf-kernel/src/state_model_ref.rs)
4. **Give the current story writable bindings.** Try 32 SRAM entries with a 16-byte context key, a two-byte BPE ID and a one-byte age (608 B total before metadata). Read before write, reset at story boundaries, and train a copy gate against the ordinary vocab head. Vary the names while keeping sentence templates fixed to expose memorization and hash collisions.
5. **Spend reclaimed banks on the measured bottleneck.** Compare a smaller expert allocation plus SDM against a same-bank baseline that gives the released banks to generated head tiles. Time the whole cartridge, including the tied head. Cutting a few milliseconds from lookup is material only when the architecture also eliminates expensive work or improves quality.
