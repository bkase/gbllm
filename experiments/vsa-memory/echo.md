# Echo on Pocket Oracle

Echo improves the probability assigned to previously seen content without adding recurrent state. Orbit Fused isolates a separate speed improvement with the original weights. Both use the Refined experimental prompt table and Pocket UI from 4040e6e. Orbit remains the reference. [Measurements](runs/echo.json) include the sweep, fingerprints, prompts, token IDs, story text, page hashes and timing per prompt.

## A second use for rounding error

Each embedding value is read twice. Input uses round(32w), output uses round(127w / peak). Hold the peak and every input code fixed. Search only output codes reachable inside the same input cell, then reconstruct the floating point tensor and check both quantizers. This changed 102,498 of 196,608 output codes. All 561 other exported tensors and the prompt table payload stayed identical. The table header binds to the new manifest. For a fixed token history the model computes the same features. Sampling a different token can of course change the next state.

[Optimal Brain Damage](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html) motivated sensitivity estimates. [AdaRound](https://arxiv.org/abs/2004.10568) motivated optimizing rounding on data, and [regularized successive rounding](https://arxiv.org/abs/2602.05902) motivated testing stronger penalties. Our search uses per-output 192 × 192 curvature blocks, a full diagonal and approximate off-diagonals from the top 16 classes per example. It ignores cross-class curvature.

We sampled 2,883,584 training targets with replacement. Each of four batches supplied 512 long streams of 1,024 predictions and 8,192 openings of six tokens followed by 24 predictions. Rust computed integer features with the fast prompt path. TX640 supplied soft targets at temperature 1 with 512-token resets. The winning gradient mixes 70% teacher with 30% labels. It adds the observed minus expected feature gradient on repeated content, weighted 1.5 at distance 64–255 and 0.4 at 1–63. The curvature stays unweighted. Five rounds of bounded coordinate updates use ridge 0.07. Training uses train unigram frequencies. Evaluation keeps the existing validation-frequency content mask for comparability. Here `entity_token_mask()` calls `content_mask(unigram_freq())`, which selects rare word-initial or capitalized tokens and excludes function words.

## What survived selection

We scored 179 named variants plus the original on validation lanes 8–15, including rescaling, diagonal steps, two projected optimization schedules, block rounding and repeat weighting. These are configurations, some giving equivalent codes. Three exports advanced to the existing 48-lane suite. Those results informed selection. Plain block rounding improved overall cross entropy more, but hurt distant recall (3.09512 to 3.14308 nats). The lighter repeat bonus (1.0 and 0.25) also improved average continuous loss more than Echo (1.73944 vs 1.74131). We preferred Echo for its lower distant loss (2.94801 vs 3.00878), with both still ahead of Orbit on average.

| Existing windows | Orbit loss | Echo loss | Orbit top 1 | Echo top 1 |
|---|---:|---:|---:|---:|
| 4,129 typed openings | 1.96541 | 1.95670 | 52.022% | 52.100% |
| Six-token prompts | 2.08894 | 2.07398 | 49.447% | 49.642% |
| Twelve-token prompts | 2.00683 | 1.99462 | 51.090% | 51.176% |
| Continuous, 98,304 targets | 1.74554 | 1.74131 | 56.450% | 56.437% |
| Distant content, 1,763 targets | 3.09512 | 2.94801 | 31.083% | 34.317% |

Continuous top 1 fell by 13 hits. Correct name choices among nine rose from 65 to 71 out of 90, while unconstrained top 1 stayed at 11. With “Mia held a key”, Echo replaces “a key to the key” with “a reminder of the past”. With “A robot named Kim” it produces “bigg nest”. These are selected examples of 24-token continuations, with no human preference study.

## Check after selection

Review found that padding in the last curvature tile repeated its last observation. We masked padding before clamping indices, reran the block and repeat sweeps, and refit the same recipe. This changed 26 codes in vocabulary row 1023. All figures here use the corrected fit. The confirmation slice was scored again after this fix, with no retuning.

The existing suite uses columns [0,10240) and the final 2,049 tokens of each 17,016-token lane. We froze the recipe and scored disjoint columns [12300,14901) of validation lanes 16–63. This is a separate slice of the same corpus used in prior research. The 124,800 teacher-forced final integer feature vectors matched exactly. Overall loss fell from 1.74698 to 1.74277 nats (paired lane bootstrap 95% interval for the change −0.00530 to −0.00312). Top 1 rose from 56.193% to 56.254%.

On the 2,137 content tokens previously seen 64–255 positions back, top 1 rose from 30.56% to 32.57%. Loss fell from 3.14028 to 2.99726 (change interval −0.15598 to −0.13047) and improved in all 48 lanes. This tests predicting repeated tokens. It does not establish longer context capacity or general reasoning.

## Fewer instructions for the same dot product

Alongside [T-MAC](https://arxiv.org/abs/2407.00088), [RegLUT](https://arxiv.org/abs/2612.08817) suggested keeping partial sums local. On SM83 the top two base-4 planes can stay in HL when the sum of the upper nibbles of the 32 offset weights is at most 255. Nonnegative digits bound every partial by 255 × 128. Other rows keep the original 24-bit path. Placement still reserves 210 bytes per row. Orbit qualifies on 5,876 of 6,144 rows, Echo on 5,877.

| ROM | Prefill | Start to first | Steady seconds/token |
|---|---:|---:|---:|
| Orbit | 8.2511 | 8.7878 | 7.6534 |
| Orbit Fused | 8.2009 | 8.7375 | 7.6032 |
| Echo Fused | 8.2065 | 8.7429 | 7.6044 |

Means over 12 prompts of 24 generated tokens on the emulator. All builds used 511 banks and six generated tiles. For each checkpoint separately, fusion preserved all 288 IDs, VRAM story hashes, ending, idle return and prompt reset. The test starts a fresh emulator for each prompt. Exact comparisons are within a checkpoint. No physical hardware timing claim.

## Replay

Run from the repository root with the training Python environment, Sci-Fi data, Refined export (including student.pt and fast.bin), and TX640 context-512 best checkpoint. Calibration needs a BF16-capable CUDA GPU. GPU accumulation order may vary. The standalone fit and the sweep using cached features produced byte-identical embeddings. Use an unused output path.

```sh
export PYTHONPATH=training:experiments/vsa-memory OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
v=experiments/vsa-memory
cargo build --release -p gbf-bench --bin probe-associative-memory --bin verify-interactive-subword
python "$v/test_calibrate_echo.py"
python "$v/calibrate_echo.py" "$REFINED" "$TEACHER" "$OUT"
python "$v/confirm_echo.py" "$REFINED" "$OUT"
python "$v/score_fast.py" "$REFINED" "$REFINED/fast.bin" orbit.json --jobs 12
python "$v/score_fast.py" "$OUT" "$OUT/fast.bin" echo.json --reference orbit.json --jobs 12
python "$v/probe_fast_names.py" "$OUT" --table "$OUT/fast.bin"
target/release/verify-interactive-subword "$OUT/ckpt" "$OUT/tokenizer/gbllm_bpe.v2.json" 24 --experimental-kv "$OUT/fast.bin" echo.gb "Mia held a key" "A robot named Kim"
cargo test -p gbf-bench --release --test hopfield_rom_parity --test tmac_moe_regression -- --include-ignored
```

Use the ordered prompts in the measurements for full timing. Build the verifier at 4040e6e for the unfused control. Use the same model and table on both verifiers.
