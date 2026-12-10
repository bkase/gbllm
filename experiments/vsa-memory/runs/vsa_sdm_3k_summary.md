# Track A (VSA / state) + C2 (joint ROM SDM): 3k Hard-QAT dense ablations

Same `harness.run_experiment` protocol as `baseline_dense_3k`: distilled Off->Hard QAT,
3,000 steps, flip at step 1,050, seed 0, single seed. Final = Hard QAT, 40 val batches.
Logs: `vsa_track_a_3k.log`, `sdm_c2_joint_3k.log`. All five passed
`verify_causality_and_parity` (Hard QAT, leak 0.0, parity diff 0.0).

| run | params | val_ce | Δ vs base | pre-flip (float) | fresh_ce | rec16-63 | rec64-255 | rare_first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_dense_3k | 1,158,912 | 2.4346 | — | 2.3487 | 2.4636 | 4.731 | 4.610 | 4.461 |
| **vsa_mt4_L2_3k** (MT4 @ blk 0 + blk 3) | 1,233,024 | **2.3755** | **−0.0591** | 2.3418 | 2.4116 | 4.579 | 4.581 | 4.406 |
| vsa_ext_decay_3k (raws 128/224/248/252) | 1,158,912 | 2.4249 | −0.0097 | 2.3588 | 2.4748 | 4.476 | 4.564 | 4.517 |
| sdm_c2_joint_3k (1,024-row ROM after blk 2) | 1,221,568 | 2.4377 | +0.0031 | 2.3488 | 2.4663 | 4.731 | 4.642 | 4.435 |
| vsa_a2_3k (ternary selective) | 1,195,968 | 2.6592 | +0.2246 | 2.4900 | 2.6727 | 5.225 | 4.991 | 4.795 |
| vsa_a1c_3k (bipolar bind + roll) | 1,233,024 | 2.7384 | +0.3038 | 2.6478 | 2.7683 | 5.200 | 5.032 | 4.973 |
| *Track B:* hopfield_h4_sm_a2_dual4 | 1,298,680 | 2.3595 | −0.0751 | 2.3028 | 2.4014 | 4.262 | 4.607 | 4.403 |
| *Track B:* hopfield_h4_sm_a0_L128 | 1,252,212 | 2.3689 | −0.0657 | 2.2926 | 2.4238 | 3.929 | 4.260 | 4.438 |

## Readings (single seed, treat |Δ| < ~0.01 as noise)

* **mt4_L2** is the only Track A arm that is close to Track B on aggregate CE (−0.059 vs −0.075/−0.066),
  but it barely moves recall (rec16 4.58 vs Hopfield L128's 3.93). The contextualized mid-stack write helps
  general modelling more than prefix-specific copying.
* **ext_decay** costs zero hardware and gives the largest **rec16-63** improvement of any Track A arm
  (−0.255), plus a small CE gain (−0.010). However, `fresh_ce` is slightly *worse* (+0.011): the longer bands help carried
  context, not cold starts. This makes it a good free add-on to stack with mt4_L2 or with Hopfield.
* **A1c / A2 bound/selective state** are clearly worse, already **before** the flip (float 2.648 / 2.490
  vs 2.349), so the cause is not only quantization. A2's measured write fraction ended at 0.78
  against a 0.5 target, which suggests the threshold EMA drifts under training.
* **C2 joint SDM** after block 2 is neutral (+0.003 CE, rec16 identical, rare_first −0.026).
  The residual grew from 0.013 to 0.048 RMS on a ~2.05-RMS stream, so the network learned to use it only weakly.
  (The final `sdm_rows_used=4` stat comes from the last single-token generation forward, so it does not
  measure occupancy.)
