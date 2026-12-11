//! Host-side evaluators for the LinearState stateful ROM bring-up
//! (bd-x5l2s), generalized to a **parameterized topology** so the same
//! canonical integer semantics serve both the arm-B d64/ff128/4blk/slots64
//! checkpoint and the S8 distilled d192/ff384/6blk/slots192 student
//! (`f_s5_state_checkpoint_export.v1` manifest family; topology is read
//! from the manifest's `topology` block).
//!
//! Two evaluators over the same export:
//!
//! 1. [`f32_state_forward`] — a faithful port of the trainer's hard-ternary
//!    f32 forward pass (`gbf-experiments/src/bin/s5_state_ab.rs`
//!    `forward_seq`), including the exact recurrence
//!    `h_t = decay (.) h_{t-1} + W_in(actq(rms_norm(x_t)))`,
//!    `y_t = actq(W_out(h_t))`, `x'_t = x_t + y_t`, followed by the same
//!    pre-norm residual FFN stack and tied f32 head.
//! 2. [`IntStateLoweredModel::forward`] — the **canonical integer semantics**
//!    for the deployed stateful ROM, extending the pinned v0 integer
//!    conventions (u8 zero-point-128 activations, i16 matvec accumulators
//!    with `-128 * sum(row)` seeds, per-row Q8.8 integer scale multiplies,
//!    GELU LUT, integer RMS norm) to the recurrence. The ROM built by
//!    [`crate::asm_impl_state`] must reproduce this function byte-exactly,
//!    including the state vector carried in WRAM across tokens.
//!
//! # Accumulator widths at large fan-in (RangePlan-style)
//!
//! The v0 i16 matvec accumulator is structurally safe only when every row's
//! worst-case value `[-(128*pos + 127*neg), 127*pos + 128*neg]` fits i16
//! (`pos`/`neg` = count of +1/-1 weights). At fan-in 128 this always holds;
//! at fan-in 384 (the d192 down projection) a dense row reaches ~49k. The
//! `f_s5_state_checkpoint_export.v1` manifest declares no measured
//! activation ranges, so lowering computes the **exact structural per-row
//! bound from the actual ternary weights** and widens the down-projection
//! accumulator to i24 (3 bytes on device, column-segmented weight code)
//! whenever any row of any block requires it ([`AccWidth`]). This is
//! conservative: it never relies on unmeasured activation statistics.
//!
//! # Integer semantics version
//!
//! [`STATE_INT_SEMANTICS_VERSION`] = `state-int-semantics.v2`.
//!
//! - **v1** carried the down-projection residual delta in a u16 with a
//!   canonical clamp at 65535 raw (2047.97 units) on *both* accumulator
//!   paths — a Q11.5-era carrier width that was never re-proven when the
//!   residual widened to i24 Q19.5. On the real d192 student the unclamped
//!   delta reaches 308,033 raw (9,626 units; measured over all 1.2e9 deltas
//!   of the committed val pair set, bd-2vkqt), so ~0.087% of deltas
//!   saturated (~1 per position) and cost +1.90 bpc vs the trainer.
//! - **v2** keeps the u16 delta (with its canonical, counted 65535 clamp)
//!   on the i16-accumulator path — the committed arm-B lowering and ROM are
//!   bit-identical — and carries the delta **exactly in a signed i24** on
//!   the wide i24-accumulator path. Lowering proves the structural per-row
//!   bound `max_row floor((2*scale_raw*acc_bound + 127)/254)` from the
//!   actual ternary weights fits [`DOWN_DELTA_WIDE_BOUND`] (else
//!   [`StateModelError::DownDeltaEscapesI24`]), so the wide path has **no
//!   reachable clamp**: carrier widths are proven from real checkpoints,
//!   not assumed.
//!
//! Integer recurrence representation (measured on the real arm-B checkpoint
//! over the val stream, then pinned; the format is topology-independent):
//! - The state slot `h[s]` is held as a **saturating i24 in an i32 word**,
//!   in units of `(ACT_RANGE / QMAX) / 256` real (the "m unit"), so the
//!   in-projection delta `m = scale_raw * acc` lands **exactly** (no
//!   rounding on accumulate).
//! - The decay multiply is `sign(h) * ((|h| * decay_raw + 128) >> 8)` — a
//!   per-slot Q8.8 integer multiply with round-half-away-from-zero. Any
//!   decay raw `<= 255` fits the u8 device table, which the loader
//!   validates: the MT4 raws {128, 192, 224, 240} and the extended champion
//!   raws {128, 224, 248, 252} alike (there is no cap at 240).
//! - The residual stream is **i24 Q19.5** (resolution 1/32, range
//!   +/-262143.97), three bytes per lane with byte-serial adds on device.
//!
//! Every documented divergence between (2) and (1) is listed in
//! [`STATE_INT_SEMANTIC_DIVERGENCES`] and measured by the fidelity phase in
//! `gbf-bench`.
//!
//! # Optional split-head binary-key Hopfield memory
//!
//! A checkpoint may carry a [`HopfieldCheckpoint`]
//! ([`HOPFIELD_INT_SEMANTICS_VERSION`], `hopfield_mem.py` hard-QAT path):
//! one KV writer after FFN block `write_after_block` plus read heads after
//! each `readers[i].after_block`, sharing one [`HopfieldRingState`]. At each
//! active slot the post-FFN residual is normed ONCE with [`int_norm_quant24`];
//! the write (packed sign keys, Int8 values) happens before the read at the
//! same slot, so the writer's own head sees the current token at age 0.
//! Models without the block are byte-identical to `state-int-semantics.v2`;
//! Hopfield divergences live in [`HOPFIELD_INT_SEMANTIC_DIVERGENCES`].

use std::fmt;

use crate::model_ref::{
    ACT_RANGE, BlockWeights, IntForwardStats, LoweredLayer, ModelRefError, NORM_EPS, QMAX,
    TernaryLayer, f32_act_fake_quant, gelu_approx_f32, int_down_delta, int_matvec,
    int_scale_to_grid, rte_i64,
};

/// charset_v1 vocabulary (ids 0..=79) — the arm-B/D192 lexical space.
pub const STATE_VOCAB: usize = 80;
/// Host-evaluator vocab ceiling. The host integer forward holds all `vocab`
/// i32 logits in RAM (no 256-byte page limit), so it accepts the V=1024
/// subword MoE student ahead of on-device logit paging (deploy step 2). Sized
/// generously above 1024; the head still fits `u16` id loops.
pub const HOST_VOCAB_CAP: usize = 4096;
/// Recurrent state width of the committed arm-B checkpoint.
pub const STATE_SLOTS: usize = 64;
/// Residual fixed point: i24 Q19.5 (fractional bits shared with the dense
/// bring-up's Q11.5; only the integer width is widened).
pub const STATE_RESID_FRAC_BITS: u32 = 5;
/// `2^STATE_RESID_FRAC_BITS`.
pub const STATE_RESID_ONE: i32 = 1 << STATE_RESID_FRAC_BITS;
/// Saturation bound for the state slots (i24 magnitude ceiling).
pub const STATE_CLAMP: i32 = (1 << 23) - 1;
/// i24 residual wrap bound (adds wrap mod 2^24, mirrored by 3-byte adds on
/// device; events are counted, expected 0 on real data).
const RESID_I24_MIN: i32 = -(1 << 23);
const RESID_I24_MAX: i32 = (1 << 23) - 1;

/// Version of the canonical stateful integer semantics (see the module docs
/// for the changelog). Bumped whenever the deployed numeric contract
/// changes; reproduced in the evidence reports.
pub const STATE_INT_SEMANTICS_VERSION: &str = "state-int-semantics.v2";

/// Signed-i24 ceiling of the wide-path down-projection delta carrier.
/// Lowering proves the structural per-row delta bound fits this (it is a
/// carrier width, not a canonical clamp: v2 has no clamp on the wide path).
pub const DOWN_DELTA_WIDE_BOUND: u64 = (1 << 23) - 1;

/// Documented places where the canonical integer semantics diverge from the
/// trainer's f32 semantics. Reproduced verbatim in the evidence report.
pub const STATE_INT_SEMANTIC_DIVERGENCES: [&str; 13] = [
    "Residual stream is i24 Q19.5 (resolution 1/32, range +/-262143.97) with mod-2^24 wrapping adds (trainer: f32). i24 replaces the dense bring-up's i16 Q11.5 because the arm-B checkpoint's residual measurably reaches |x| ~ 2,600 real (8.4e4 raw at 1/32), which no 16-bit split of range/resolution can hold without wrapping. Embedding rows are quantized to Q19.5 at lowering time (round-half-even).",
    "State slots are saturating-i24 integers in units of (ACT_RANGE/QMAX)/256 real, so the in-projection delta m = scale_raw * acc accumulates exactly; the trainer carries f32 state. Saturation at +/-(2^23 - 1) is canonical and counted.",
    "The per-token decay multiply is sign(h) * ((|h| * decay_raw + 128) >> 8) (round-half-away on the Q8.8 product); the trainer multiplies f32 state by decay_raw/256 exactly. Rounding error is at most 0.5 state units (~1.2e-4 real) per slot per token.",
    "The state out-projection epilogue quantizes y = clamp(round_half_away(scale_raw * acc2 / 65536), -127, 127) onto the activation grid via integer multiply (trainer: f32 matvec then Int8 fake-quant with round-ties-even). acc2 is the i32 dot product of ternary out-projection rows with the i24 state.",
    "The state residual add applies y through a 255-entry i16 LUT y_resid[p] = round_ties_even(p * 256 / 127) on the Q19.5 grid (trainer adds the unquantized f32 fake-quant output).",
    "RMS norm: integer sum of squares over the d_model i24 lanes (u64 accumulator, 7 bytes on device), mean = floor(sum / d_model) (a shift when d_model is a power of two, otherwise shift-then-odd-constant division on device), epsilon = +1 raw mean unit, rms = floor(isqrt48(mean+1)); norm output and Int8 activation fake-quant collapse into one rounded division q = clamp(round_half_away(|x|*127 / (8*rms)), 0, 127) * sign(x) (trainer: f32 divide, clamp to +/-8, round-ties-even quantization).",
    "GELU is a 255-entry LUT indexed by the pre-activation value quantized to the same [-8,8]/127 grid (round-half-away on the Q8.8 scale product); the trainer applies tanh-approximate GELU to the unquantized f32 matvec output before fake-quant.",
    "Up/down epilogues apply the Q8.8 row scale as an integer multiply with round-half-away rounding (round-ties-even in the trainer's f32 path).",
    "Down-projection output is quantized to the Q19.5 residual grid as sign(m) * round_half_away(|m| / 127) before the residual add; the trainer adds unquantized f32 deltas. On the i16-accumulator path the delta is carried in a u16 with a canonical, counted clamp at 65535 raw (2047.97 units; the committed arm-B run measured zero clamp events). On the wide i24-accumulator path (state-int-semantics.v2) the delta is carried EXACTLY in a signed i24 with no clamp: lowering proves the structural per-row bound floor((2*scale_raw*acc_bound + 127)/254) <= 2^23 - 1 from the actual weights (DownDeltaEscapesI24 otherwise). v1 clamped the wide path at 65535 too, which saturated ~0.087% of real d192 deltas (measured max 308,033 raw = 9,626 units over the full committed pair set) and cost +1.90 bpc (bd-2vkqt).",
    "Down-projection matvec accumulators widen from i16 to i24 (3 bytes on device) when the structural per-row worst case over the actual ternary weights exceeds i16 (possible from fan-in 257 up; certain worst-case at the d192 student's fan-in 384). The manifest declares no measured activation ranges, so the width decision uses the exact structural bound, never unmeasured statistics. The value is exact either way; only the carrier width changes. The wide path also widens the residual-delta carrier from u16 to i24 (see the down-projection delta entry).",
    "The final norm output is activation-quantized to the [-8,8]/127 grid before the tied head; tied-head weights are the embedding quantized per-tensor to i8 (scale = max|emb|/127, round-ties-even); logits are integer dot products in i32 (i24 on device).",
    "Integer rounding is round-half-away-from-zero throughout the runtime path; the trainer/Burn rounds ties to even. Because the recurrence carries state across tokens, per-token rounding differences accumulate: fidelity (bpc delta, argmax agreement) is therefore measured over long sequential streams, not per-context.",
    "MoE routing (router-fx.v1) is PURELY INTEGER on the deployed path: no f32 enters the forward. The raw pre-norm residual i24 Q19.5 x is viewed as Q16.16 via xr = i64(x_i24) << 11 (exact; 5 frac bits + 11 = 16). Weight tables are built once at lowering time (round-ties-even, f64 only there): win_q = rte(w_input_projection * 2^16) and wout_q = rte(w_expert_projection * 2^16), each asserted to fit i32 (RouterWeightEscapesI32 otherwise). hidden_acc[k] = bin_q[k] + sum_c win_q[k,c] * xr[c] accumulates at Q32.32 in an i64 (structural bound proven <= i62, RouterHiddenEscapesI62 otherwise), then shifts back to Q16.16 with round-half-away-from-zero: hidden_q[k] = sign * ((|hidden_acc| + 2^15) >> 16). raw_acc[e] = bout_q[e] + sum_k wout_q[e,k] * hidden_q[k] accumulates at Q32.32 in an i64 (structural bound proven <= i62, RouterRawLogitEscapesI62 otherwise). expert = argmax_e raw_acc[e] with a strict `>` scan from index 0 (lowest-index tiebreak). bin_q = rte(input_bias * 2^32), bout_q = rte(expert_bias * 2^32) (Option -> 0). The router output is ONLY the selected expert index; it never re-enters the integer stream, so the per-expert FFN math is byte-identical to the dense block. The f32 LowRankRouter::route_f32 stays the reference the fixed-point router is gated against (0 divergences required on the real d192x8 student across all blocks/positions). NOTE: the design named i48 for the hidden carrier, but the real student's structural hidden bound under the mandated Q16.16 xr and the full i24 saturation bound is ~1.92e16, so the proven carrier was widened to i62 (still an exact i64 accumulator); the numeric result is width-independent.",
];

// ---------------------------------------------------------------------------
// logit paging capability (deploy step 2)
// ---------------------------------------------------------------------------

/// Ids that fit one 256-byte i24 logit page (`floor(255 / 3) = 85`).
pub const LOGIT_PAGE_IDS: usize = 85;
/// Paged-logit vocab ceiling: 255 pages of [`LOGIT_PAGE_IDS`] ids. Sized so the
/// per-page id count fits a u8 loop counter AND the page count fits a u8 loop
/// counter, which is what the ROM's paged epilogue needs.
pub const LOGIT_PAGED_VOCAB_MAX: usize = 255 * LOGIT_PAGE_IDS;
/// Maximum running top-k heap size the paged sampler supports (heap tables are
/// held in one WRAM sampler page alongside the candidate id/weight arrays).
pub const HEAP_K_MAX: usize = 40;

/// How the head/argmax/sampler epilogue reads the tied-head logits.
///
/// [`LogitPaging::SinglePage`] is the pinned, byte-identical legacy path: the
/// whole `vocab` i24 logit vector materializes in one 256-byte WRAM page, so
/// `vocab <= 85`. Every existing dense ROM (arm-B, D192, D192-real) is
/// `SinglePage` and its ROM bytes are unchanged.
///
/// [`LogitPaging::Paged`] streams the head in `ceil(vocab / 85)` pages of
/// `<= 85` ids, folding each page into a running top-1 argmax (u16) and a
/// running top-k heap, so V=1024 subword MoE students need only one logit page
/// plus the heap resident at once. Gated behind this flag: `SinglePage` emits
/// the current epilogue verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogitPaging {
    /// One resident 256-byte logit page; `vocab <= 85` (the pinned legacy path).
    #[default]
    SinglePage,
    /// Streamed `<= 85`-id pages with a running top-1 + top-k heap fold.
    Paged,
}

// ---------------------------------------------------------------------------
// topology
// ---------------------------------------------------------------------------

/// Model topology as declared by the export manifest's `topology` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateTopology {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_blocks: usize,
    pub state_slots: usize,
    pub vocab: usize,
    /// Number of MoE experts per FFN block. 1 = dense (back-compat: the whole
    /// existing dense pipeline is exactly `n_experts == 1`). Top-1 routing runs
    /// exactly one expert per block per token, so active MACs are unchanged.
    pub n_experts: usize,
    /// How the head/argmax/sampler epilogue reads the logits. `SinglePage`
    /// (default) is the byte-identical legacy path (`vocab <= 85`); `Paged`
    /// streams `<= 85`-id pages for wide-vocab subword students.
    pub logit_paging: LogitPaging,
}

impl StateTopology {
    /// The committed arm-B checkpoint (S5 state A/B).
    pub const ARM_B: Self = Self {
        d_model: 64,
        d_ff: 128,
        n_blocks: 4,
        state_slots: 64,
        vocab: STATE_VOCAB,
        n_experts: 1,
        logit_paging: LogitPaging::SinglePage,
    };

    /// Tonight's S8 distilled student (bd-3771m).
    pub const D192: Self = Self {
        d_model: 192,
        d_ff: 384,
        n_blocks: 6,
        state_slots: 192,
        vocab: STATE_VOCAB,
        n_experts: 1,
        ..Self::ARM_B
    };

    /// The trained subword MoE student (student_moe_d192x8): 8 experts, subword
    /// vocab 1024, streamed logit paging (deploy step 2).
    pub const D192_MOE: Self = Self {
        vocab: 1024,
        n_experts: 8,
        logit_paging: LogitPaging::Paged,
        ..Self::D192
    };

    /// A `validate()`-clean MoE topology for the host evaluator unit tests:
    /// the d192 shape with charset vocab (single-page logits) and a small
    /// expert bank. Distinct from [`Self::D192_MOE`] (whose 1024 vocab needs
    /// logit paging, deploy step 2).
    pub const D192_MOE_TEST: Self = Self {
        n_experts: 4,
        ..Self::D192
    };

    /// A synthetic DENSE vocab-1024 topology (orthogonal to MoE) that gates the
    /// V=1024 logit paging path: `Paged` epilogue, `n_experts = 1`, so the head/
    /// argmax/sampler paging is exercised without any MoE routing. Smaller
    /// d_model/d_ff than D192 keeps the paged ROM banks and cycle budget modest.
    pub const D1024_DENSE: Self = Self {
        d_model: 64,
        d_ff: 128,
        n_blocks: 2,
        state_slots: 64,
        vocab: 1024,
        n_experts: 1,
        logit_paging: LogitPaging::Paged,
    };

    /// Validate the device structural limits this pipeline supports. These
    /// are ROM-code constraints (8-bit loop counters, single-page tables),
    /// not arbitrary caps; each names the device structure that pins it.
    ///
    /// The vocab cap is keyed off [`Self::logit_paging`]:
    /// - [`LogitPaging::SinglePage`]: one 256-byte i24 logit page, so
    ///   `vocab <= LOGIT_PAGE_IDS` (85). This is the pinned legacy path.
    /// - [`LogitPaging::Paged`]: streamed `<= 85`-id pages folded into a
    ///   running top-1/top-k, so `vocab <= LOGIT_PAGED_VOCAB_MAX` (255 pages).
    pub fn validate(&self) -> Result<(), StateModelError> {
        let vocab_cap = match self.logit_paging {
            LogitPaging::SinglePage => LOGIT_PAGE_IDS,
            LogitPaging::Paged => LOGIT_PAGED_VOCAB_MAX,
        };
        self.validate_with_vocab_cap(vocab_cap)
    }

    /// Host-evaluator validation. Identical to [`Self::validate`] except the
    /// single-page vocab cap is relaxed to the host ceiling: the host integer
    /// forward computes `vocab` i32 logits in RAM with no 256-byte page limit.
    /// This permits host-only evaluation of a wide vocabulary even when a
    /// caller labels its topology `SinglePage`. Production V=1024 ROMs use
    /// [`LogitPaging::Paged`] and pass the ordinary [`Self::validate`] path.
    /// Every other device structural limit remains enforced.
    pub fn validate_host(&self) -> Result<(), StateModelError> {
        // The host holds all logits in RAM, so the single-page cap never binds;
        // a Paged topology still respects the paged ceiling.
        let cap = match self.logit_paging {
            LogitPaging::SinglePage => HOST_VOCAB_CAP,
            LogitPaging::Paged => LOGIT_PAGED_VOCAB_MAX.max(HOST_VOCAB_CAP),
        };
        self.validate_with_vocab_cap(cap)
    }

    fn validate_with_vocab_cap(&self, vocab_cap: usize) -> Result<(), StateModelError> {
        let lim = |what: &'static str, value: usize, max: usize| {
            if value == 0 || value > max {
                Err(StateModelError::Topology { what, value, max })
            } else {
                Ok(())
            }
        };
        // d_model: u8 lane counters, one activation page for the head.
        lim("d_model (u8 lane loops / head act page)", self.d_model, 255)?;
        // d_ff: activation buffer must fit below the fixed scratch page.
        lim("d_ff (activation buffer below scratch)", self.d_ff, 512)?;
        lim("n_blocks", self.n_blocks, 16)?;
        // state_slots: u8 slot loop, i32 slots in WRAM.
        lim("state_slots (u8 slot loops)", self.state_slots, 255)?;
        // vocab: 3-byte logits in one page (ROM), or the host paged ceiling.
        lim("vocab (i24 logits single page)", self.vocab, vocab_cap)?;
        // n_experts: u8 expert index / one bank set per expert in ROM.
        lim("n_experts (u8 expert loop / bank set)", self.n_experts, 255)?;
        Ok(())
    }

    /// True when the FFN blocks route over more than one expert.
    #[must_use]
    pub fn is_moe(&self) -> bool {
        self.n_experts > 1
    }

    /// Multiply-accumulates per token (matvecs plus tied head).
    #[must_use]
    pub fn macs_per_token(&self) -> u64 {
        let d = self.d_model as u64;
        let ff = self.d_ff as u64;
        let s = self.state_slots as u64;
        let v = self.vocab as u64;
        s * d + d * s + (self.n_blocks as u64) * 2 * (ff * d) + v * d
    }
}

// ---------------------------------------------------------------------------
// MoE router + FFN block
// ---------------------------------------------------------------------------

/// The deployed low-rank top-1 router (`gbf-model` `Top1RouterQat`): a
/// two-stage f32 projection `hidden = input_projection @ x + input_bias`,
/// `raw = expert_projection @ hidden + expert_bias`, `expert = argmax(raw)`
/// with a lowest-index tiebreak. It runs on the **raw pre-norm residual**
/// (dequantized from the i24 Q19.5 stream at forward time) and produces ONLY
/// the selected expert index — it never re-enters the integer stream.
///
/// The `route_f32` summation reproduces `gbf-bench/src/moe_parity.rs`'s
/// `Router::route` byte-for-byte (bias-seeded folds, `input_projection`
/// iterated over `d_model` columns for the hidden vector, `expert_projection`
/// iterated over `router_rank` columns for the raw scores, `argmax` with a
/// strict `>` so ties keep the lowest expert index).
#[derive(Debug, Clone)]
pub struct LowRankRouter {
    rank: usize,
    d_model: usize,
    n_experts: usize,
    /// input_projection, shape `[rank, d_model]`, row-major.
    input_projection: Vec<f32>,
    /// input_bias, shape `[rank]`.
    input_bias: Vec<f32>,
    /// expert_projection, shape `[n_experts, rank]`, row-major.
    expert_projection: Vec<f32>,
    /// expert_bias, shape `[n_experts]`.
    expert_bias: Vec<f32>,
}

impl LowRankRouter {
    /// Build a router from its four f32 tensors. Shapes are checked against
    /// `rank`, `d_model` and `n_experts`; non-finite weights are rejected.
    pub fn new(
        rank: usize,
        d_model: usize,
        n_experts: usize,
        input_projection: Vec<f32>,
        input_bias: Vec<f32>,
        expert_projection: Vec<f32>,
        expert_bias: Vec<f32>,
    ) -> Result<Self, StateModelError> {
        let router = Self {
            rank,
            d_model,
            n_experts,
            input_projection,
            input_bias,
            expert_projection,
            expert_bias,
        };
        router.validate(usize::MAX)?;
        Ok(router)
    }

    /// Structural validation. `block` is used only for error reporting (pass
    /// `usize::MAX` when not building inside a checkpoint).
    pub fn validate(&self, block: usize) -> Result<(), StateModelError> {
        let shape = |what: &'static str, actual: usize, expected: usize| {
            if actual == expected {
                Ok(())
            } else {
                Err(StateModelError::Shape {
                    what,
                    expected,
                    actual,
                })
            }
        };
        shape(
            "router input_projection",
            self.input_projection.len(),
            self.rank * self.d_model,
        )?;
        shape("router input_bias", self.input_bias.len(), self.rank)?;
        shape(
            "router expert_projection",
            self.expert_projection.len(),
            self.n_experts * self.rank,
        )?;
        shape("router expert_bias", self.expert_bias.len(), self.n_experts)?;
        let finite = |what: &'static str, v: &[f32]| {
            if v.iter().all(|x| x.is_finite()) {
                Ok(())
            } else {
                Err(StateModelError::NonFiniteRouter { block, what })
            }
        };
        finite("input_projection", &self.input_projection)?;
        finite("input_bias", &self.input_bias)?;
        finite("expert_projection", &self.expert_projection)?;
        finite("expert_bias", &self.expert_bias)?;
        Ok(())
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// Route the raw pre-norm residual `x` (`d_model` f32) to a top-1 expert
    /// index. This reproduces `moe_parity.rs`'s `Router::route` exactly: the
    /// hidden vector folds each `input_projection` row starting from its bias
    /// over `d_model` columns, the raw scores fold each `expert_projection`
    /// row starting from its bias over `router_rank` columns, and the argmax
    /// uses a strict `>` (ties keep the lowest index).
    #[must_use]
    pub fn route_f32(&self, x: &[f32]) -> usize {
        self.route_f32_with_logits(x).0
    }

    /// [`Self::route_f32`] returning the selected expert index and the raw f32
    /// logits, so the fixed-point gate can log the `raw[top1] - raw[top2]`
    /// margin on any divergence.
    #[must_use]
    pub fn route_f32_with_logits(&self, x: &[f32]) -> (usize, Vec<f32>) {
        debug_assert_eq!(x.len(), self.d_model, "router input width");
        let hid: Vec<f32> = self
            .input_projection
            .chunks_exact(self.d_model)
            .zip(self.input_bias.iter())
            .map(|(row, &bias)| {
                row.iter()
                    .zip(x.iter())
                    .map(|(&w, &xi)| w * xi)
                    .fold(bias, |acc, p| acc + p)
            })
            .collect();
        let mut raw = vec![0f32; self.n_experts];
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (e, (row, &bias)) in self
            .expert_projection
            .chunks_exact(self.rank)
            .zip(self.expert_bias.iter())
            .enumerate()
        {
            let acc = row
                .iter()
                .zip(hid.iter())
                .map(|(&w, &hk)| w * hk)
                .fold(bias, |a, p| a + p);
            raw[e] = acc;
            if acc > best_v {
                best_v = acc;
                best_e = e;
            }
        }
        (best_e, raw)
    }
}

// ---------------------------------------------------------------------------
// fixed-point MoE router (router-fx.v1)
// ---------------------------------------------------------------------------

/// `xr[c] = i64(x_i24[c]) << XR_SHIFT` reinterprets the i24 Q19.5 residual as
/// Q16.16 (5 frac bits + 11 = 16). Exact left shift, no rounding.
const ROUTER_XR_SHIFT: u32 = 11;
/// Fixed-point router weight scale: `win_q/wout_q = rte(w * 2^ROUTER_WEIGHT_SHIFT)`.
const ROUTER_WEIGHT_SHIFT: u32 = 16;
/// Shift that returns the Q32.32 hidden accumulator to the Q16.16 hidden grid.
const ROUTER_HIDDEN_SHIFT: u32 = 16;
/// Proven i62 carrier ceiling for both the hidden and raw-logit accumulators
/// (the design targeted i48 for the hidden carrier; the real d192x8 student's
/// structural hidden bound under the mandated Q16.16 `xr` and the full i24
/// saturation bound is ~1.92e16, so the proven width was widened to i62 — still
/// an exact i64 accumulator with >2 bits of headroom). The value is
/// width-independent; only the honesty check widens.
const ROUTER_ACC_I62_BOUND: u64 = (1 << 62) - 1;
/// Maximum magnitude of `xr[c]`: `(2^23 - 1) << ROUTER_XR_SHIFT`, from the i24
/// residual saturation bound. Used for the structural hidden-accumulator proof.
const ROUTER_XR_MAX: u64 = ((1u64 << 23) - 1) << ROUTER_XR_SHIFT;

/// The **purely integer** deployed twin of [`LowRankRouter`] (`router-fx.v1`).
///
/// It reproduces [`LowRankRouter::route_f32`]'s argmax **without any f32 in the
/// forward**, so host and ROM route identically by construction. Weight tables
/// are built once at lowering time (round-ties-even, f64 there only) and mirror
/// bit-for-bit into ROM data (deploy step 4). The forward is all `i32`/`i64`.
///
/// Fixed-point contract (see [`STATE_INT_SEMANTIC_DIVERGENCES`] entry
/// `router-fx.v1`):
/// - Input: the raw pre-norm residual `x_i24` (i24 Q19.5). `xr[c] =
///   i64(x_i24[c]) << 11` is the exact Q16.16 view.
/// - `win_q[k*d_model+c] = rte(input_projection * 2^16)` (i32),
///   `wout_q[e*rank+k] = rte(expert_projection * 2^16)` (i32).
/// - `bin_q[k] = rte(input_bias * 2^32)`, `bout_q[e] = rte(expert_bias * 2^32)`
///   at the Q32.32 accumulator scale (missing bias -> 0).
/// - `hidden_acc[k] = bin_q[k] + sum_c win_q * xr[c]` (i64, Q32.32),
///   `hidden_q[k] = sign * ((|hidden_acc| + 2^15) >> 16)` (round-half-away).
/// - `raw_acc[e] = bout_q[e] + sum_k wout_q * hidden_q[k]` (i64, Q32.32).
/// - `expert = argmax_e raw_acc[e]`, strict `>` scan from 0 (lowest index).
#[derive(Debug, Clone)]
pub struct FixedRouter {
    rank: usize,
    d_model: usize,
    n_experts: usize,
    /// `win_q`, shape `[rank, d_model]`, row-major (i32, scale `2^16`).
    win_q: Vec<i32>,
    /// `bin_q`, shape `[rank]` (i64, scale `2^32`).
    bin_q: Vec<i64>,
    /// `wout_q`, shape `[n_experts, rank]`, row-major (i32, scale `2^16`).
    wout_q: Vec<i32>,
    /// `bout_q`, shape `[n_experts]` (i64, scale `2^32`).
    bout_q: Vec<i64>,
    /// Reported structural hidden-accumulator bound (proven `<= i62`).
    hidden_structural_bound: u64,
    /// Reported structural raw-logit-accumulator bound (proven `<= i62`).
    raw_structural_bound: u64,
}

impl FixedRouter {
    /// Build the fixed-point router from the f32 [`LowRankRouter`] at lowering
    /// time. `block` is used only for error reporting. Proves the i32 weight
    /// fit and the i62 accumulator bounds structurally from the actual
    /// `|weights|` and the i24 saturation bound; fails loud (never clamps).
    pub fn lower(router: &LowRankRouter, block: usize) -> Result<Self, StateModelError> {
        let rank = router.rank;
        let d_model = router.d_model;
        let n_experts = router.n_experts;

        // Weight quantization at scale 2^16, i32 fit check.
        let quant_weight = |what: &'static str, w: &[f32]| -> Result<Vec<i32>, StateModelError> {
            w.iter()
                .enumerate()
                .map(|(index, &v)| {
                    let q = rte_i64(f64::from(v) * f64::from(1u32 << ROUTER_WEIGHT_SHIFT));
                    i32::try_from(q).map_err(|_| StateModelError::RouterWeightEscapesI32 {
                        block,
                        what,
                        index,
                        quantized: q,
                    })
                })
                .collect()
        };
        // Biases quantize at the Q32.32 accumulator scale (2^32).
        let quant_bias = |b: &[f32]| -> Vec<i64> {
            b.iter()
                .map(|&v| rte_i64(f64::from(v) * 4_294_967_296.0_f64))
                .collect()
        };

        let win_q = quant_weight("input_projection", &router.input_projection)?;
        let bin_q = quant_bias(&router.input_bias);
        let wout_q = quant_weight("expert_projection", &router.expert_projection)?;
        let bout_q = quant_bias(&router.expert_bias);

        // Structural hidden bound: |bin_q[k]| + (sum_c |win_q[k,c]|) * XR_MAX.
        let mut hidden_structural_bound: u64 = 0;
        let mut hidden_q_bound = vec![0u64; rank];
        for k in 0..rank {
            let abssum: u64 = win_q[k * d_model..(k + 1) * d_model]
                .iter()
                .map(|&w| u64::from(w.unsigned_abs()))
                .sum();
            let bound = bin_q[k]
                .unsigned_abs()
                .saturating_add(abssum.saturating_mul(ROUTER_XR_MAX));
            if bound > ROUTER_ACC_I62_BOUND {
                return Err(StateModelError::RouterHiddenEscapesI62 {
                    block,
                    row: k,
                    bound,
                });
            }
            hidden_structural_bound = hidden_structural_bound.max(bound);
            // Max |hidden_q[k]| = (bound + 2^15) >> 16 (round-half-away ceiling).
            hidden_q_bound[k] = (bound + (1 << (ROUTER_HIDDEN_SHIFT - 1))) >> ROUTER_HIDDEN_SHIFT;
        }

        // Structural raw-logit bound: |bout_q[e]| + sum_k |wout_q[e,k]|*hq_bound.
        let mut raw_structural_bound: u64 = 0;
        for e in 0..n_experts {
            let mut bound = bout_q[e].unsigned_abs();
            for k in 0..rank {
                bound = bound.saturating_add(
                    u64::from(wout_q[e * rank + k].unsigned_abs())
                        .saturating_mul(hidden_q_bound[k]),
                );
            }
            if bound > ROUTER_ACC_I62_BOUND {
                return Err(StateModelError::RouterRawLogitEscapesI62 {
                    block,
                    expert: e,
                    bound,
                });
            }
            raw_structural_bound = raw_structural_bound.max(bound);
        }

        Ok(Self {
            rank,
            d_model,
            n_experts,
            win_q,
            bin_q,
            wout_q,
            bout_q,
            hidden_structural_bound,
            raw_structural_bound,
        })
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[must_use]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// `win_q`, shape `[rank, d_model]`, row-major (i32, scale `2^16`).
    #[must_use]
    pub fn win_q(&self) -> &[i32] {
        &self.win_q
    }

    /// `bin_q`, shape `[rank]` (i64, scale `2^32`).
    #[must_use]
    pub fn bin_q(&self) -> &[i64] {
        &self.bin_q
    }

    /// `wout_q`, shape `[n_experts, rank]`, row-major (i32, scale `2^16`).
    #[must_use]
    pub fn wout_q(&self) -> &[i32] {
        &self.wout_q
    }

    /// `bout_q`, shape `[n_experts]` (i64, scale `2^32`).
    #[must_use]
    pub fn bout_q(&self) -> &[i64] {
        &self.bout_q
    }

    /// Serialize the fixed-point router tables into the exact byte layout the
    /// ROM router reads from bank 0, little-endian, in this order:
    ///   win_q  : `rank * d_model` i32 (4 B each)
    ///   bin_q  : `rank` i64 (8 B each)
    ///   wout_q : `n_experts * rank` i32 (4 B each)
    ///   bout_q : `n_experts` i64 (8 B each)
    /// The ROM builder writes these bytes verbatim into the params blob and the
    /// on-device router indexes them with the same strides, so host and ROM
    /// route from bit-identical tables by construction (they cannot drift).
    #[must_use]
    pub fn param_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(
            self.win_q.len() * 4
                + self.bin_q.len() * 8
                + self.wout_q.len() * 4
                + self.bout_q.len() * 8,
        );
        for &w in &self.win_q {
            b.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.bin_q {
            b.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.wout_q {
            b.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.bout_q {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    /// Reported structural hidden-accumulator bound (proven `<= i62`).
    #[must_use]
    pub fn hidden_structural_bound(&self) -> u64 {
        self.hidden_structural_bound
    }

    /// Reported structural raw-logit-accumulator bound (proven `<= i62`).
    #[must_use]
    pub fn raw_structural_bound(&self) -> u64 {
        self.raw_structural_bound
    }

    /// Route the raw pre-norm residual `x_i24` (i24 Q19.5, `d_model` lanes) to
    /// a top-1 expert index using PURELY INTEGER arithmetic. Deterministic and
    /// identical on host and ROM. See [`Self::route_with_logits`] for the raw
    /// logits (margin diagnostics).
    #[must_use]
    pub fn route(&self, x_i24: &[i32]) -> usize {
        self.route_with_logits(x_i24).0
    }

    /// [`Self::route`] returning the selected expert index and the raw i64
    /// logits, so callers can log the `raw[top1] - raw[top2]` margin.
    #[must_use]
    pub fn route_with_logits(&self, x_i24: &[i32]) -> (usize, Vec<i64>) {
        debug_assert_eq!(x_i24.len(), self.d_model, "router input width");
        // Q16.16 view of the residual (exact left shift).
        let xr: Vec<i64> = x_i24
            .iter()
            .map(|&v| i64::from(v) << ROUTER_XR_SHIFT)
            .collect();

        // hidden_q[k] = round_half_away(hidden_acc >> 16), hidden_acc at Q32.32.
        let mut hidden_q = vec![0i64; self.rank];
        for (k, hq) in hidden_q.iter_mut().enumerate() {
            let mut acc: i64 = self.bin_q[k];
            let row = &self.win_q[k * self.d_model..(k + 1) * self.d_model];
            for (&w, &xrv) in row.iter().zip(xr.iter()) {
                acc += i64::from(w) * xrv;
            }
            let mag =
                (acc.unsigned_abs() + (1 << (ROUTER_HIDDEN_SHIFT - 1))) >> ROUTER_HIDDEN_SHIFT;
            *hq = if acc < 0 { -(mag as i64) } else { mag as i64 };
        }

        // raw_acc[e] at Q32.32, argmax with strict `>` (lowest index wins ties).
        let mut raw = vec![0i64; self.n_experts];
        let mut best_e = 0usize;
        let mut best_v = i64::MIN;
        for (e, rv) in raw.iter_mut().enumerate() {
            let mut acc: i64 = self.bout_q[e];
            let row = &self.wout_q[e * self.rank..(e + 1) * self.rank];
            for (&w, &hk) in row.iter().zip(hidden_q.iter()) {
                acc += i64::from(w) * hk;
            }
            *rv = acc;
            if acc > best_v {
                best_v = acc;
                best_e = e;
            }
        }
        (best_e, raw)
    }
}

/// Bias-free, unit-scale ternary top-1 MoE router (`ternary_norm`): runs on the
/// block's exact pre-norm Int8 activation `q_i = act_i - 128` (`int_norm_quant24(x)`),
/// computes `score_e = sum_i W[e, i] * q_i` in `i32` (fits signed `i16` on device
/// for `d_model <= 255`: `|score_e| <= 127 * d_model <= 32,385`), and selects the
/// lowest expert index attaining strict `>` max.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TernaryNormRouter {
    d_model: usize,
    n_experts: usize,
    /// Row-major ternary weights `W[e, i] in {-1, 0, +1}`, shape `[n_experts, d_model]`.
    w_tern: Vec<i8>,
}

impl TernaryNormRouter {
    /// Build a `ternary_norm` router from row-major `{-1, 0, +1}` trits of shape
    /// `[n_experts, d_model]`.
    pub fn new(d_model: usize, n_experts: usize, w_tern: Vec<i8>) -> Result<Self, StateModelError> {
        let router = Self {
            d_model,
            n_experts,
            w_tern,
        };
        router.validate(usize::MAX)?;
        Ok(router)
    }

    /// Structural validation. `block` is used only for error reporting (`usize::MAX`
    /// outside a checkpoint).
    pub fn validate(&self, block: usize) -> Result<(), StateModelError> {
        if self.d_model == 0 {
            return Err(StateModelError::Shape {
                what: "ternary_norm router d_model",
                expected: 1,
                actual: 0,
            });
        }
        if self.n_experts == 0 {
            return Err(StateModelError::Shape {
                what: "ternary_norm router n_experts",
                expected: 1,
                actual: 0,
            });
        }
        let expected = self.n_experts * self.d_model;
        if self.w_tern.len() != expected {
            return Err(StateModelError::Shape {
                what: "ternary_norm router w_tern",
                expected,
                actual: self.w_tern.len(),
            });
        }
        for (index, &value) in self.w_tern.iter().enumerate() {
            if !(-1..=1).contains(&value) {
                return Err(StateModelError::InvalidRouterTrit {
                    block,
                    index,
                    value,
                });
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[must_use]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[must_use]
    pub fn w_tern(&self) -> &[i8] {
        &self.w_tern
    }

    #[must_use]
    pub fn row(&self, expert: usize) -> &[i8] {
        assert!(
            expert < self.n_experts,
            "router expert {expert} out of range"
        );
        let start = expert * self.d_model;
        &self.w_tern[start..start + self.d_model]
    }

    /// Route the block's exact pre-norm quantized activation `q_i = act_i - 128`
    /// (`int_norm_quant24(x)`), returning `(chosen_expert, scores_i32)`.
    /// Seeds from expert 0 and replaces only on strict `>` (lowest index wins ties).
    #[must_use]
    pub fn route_q_with_scores(&self, q: &[i16]) -> (usize, Vec<i32>) {
        debug_assert_eq!(q.len(), self.d_model, "ternary_norm router input width");
        let mut scores = Vec::with_capacity(self.n_experts);
        let mut best_e = 0usize;
        let mut best_v = i32::MIN;
        for e in 0..self.n_experts {
            let row = self.row(e);
            let mut acc: i32 = 0;
            for (&w, &qi) in row.iter().zip(q.iter()) {
                acc += i32::from(w) * i32::from(qi);
            }
            scores.push(acc);
            if e == 0 || acc > best_v {
                best_v = acc;
                best_e = e;
            }
        }
        (best_e, scores)
    }

    /// Route `q_i = act_i - 128` to the winning top-1 expert index.
    #[must_use]
    pub fn route_q(&self, q: &[i16]) -> usize {
        self.route_q_with_scores(q).0
    }
}

/// MoE router parameter representation in a [`StateCheckpoint`].
#[derive(Debug, Clone)]
pub enum StateMoeRouter {
    /// Legacy low-rank f32 router (`rank2_fp32` / untagged historical rank).
    Rank2(LowRankRouter),
    /// Fast bias-free ternary router over the block's pre-norm Int8 activation.
    TernaryNorm(TernaryNormRouter),
}

impl StateMoeRouter {
    pub fn validate(&self, block: usize) -> Result<(), StateModelError> {
        match self {
            Self::Rank2(r) => {
                r.validate(block)?;
                if r.rank == 0 {
                    return Err(StateModelError::Shape {
                        what: "router rank",
                        expected: 1,
                        actual: 0,
                    });
                }
                Ok(())
            }
            Self::TernaryNorm(r) => r.validate(block),
        }
    }

    #[must_use]
    pub fn d_model(&self) -> usize {
        match self {
            Self::Rank2(r) => r.d_model,
            Self::TernaryNorm(r) => r.d_model,
        }
    }

    #[must_use]
    pub fn n_experts(&self) -> usize {
        match self {
            Self::Rank2(r) => r.n_experts,
            Self::TernaryNorm(r) => r.n_experts,
        }
    }

    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Rank2(_) => "rank2_fp32",
            Self::TernaryNorm(_) => "ternary_norm",
        }
    }

    #[must_use]
    pub fn as_rank2(&self) -> Option<&LowRankRouter> {
        match self {
            Self::Rank2(r) => Some(r),
            Self::TernaryNorm(_) => None,
        }
    }

    #[must_use]
    pub fn as_ternary_norm(&self) -> Option<&TernaryNormRouter> {
        match self {
            Self::TernaryNorm(r) => Some(r),
            Self::Rank2(_) => None,
        }
    }
}

/// Lowered purely-integer MoE router representation in [`IntStateLoweredModel`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum LoweredMoeRouter {
    /// Legacy low-rank fixed-point router (`router-fx.v1`) plus its f32 reference.
    Rank2 {
        /// The f32 reference router (kept for the parity gate; NOT used by the
        /// deployed integer forward).
        reference: LowRankRouter,
        /// The purely-integer `router-fx.v1` router the integer forward routes on.
        fixed: FixedRouter,
    },
    /// Fast bias-free ternary router operating on `q_i = act_i - 128`.
    TernaryNorm(TernaryNormRouter),
}

impl LoweredMoeRouter {
    #[must_use]
    pub fn d_model(&self) -> usize {
        match self {
            Self::Rank2 { fixed, .. } => fixed.d_model(),
            Self::TernaryNorm(r) => r.d_model(),
        }
    }

    #[must_use]
    pub fn n_experts(&self) -> usize {
        match self {
            Self::Rank2 { fixed, .. } => fixed.n_experts(),
            Self::TernaryNorm(r) => r.n_experts(),
        }
    }

    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Rank2 { .. } => "rank2_fp32",
            Self::TernaryNorm(_) => "ternary_norm",
        }
    }

    #[must_use]
    pub fn as_rank2(&self) -> Option<(&LowRankRouter, &FixedRouter)> {
        match self {
            Self::Rank2 { reference, fixed } => Some((reference, fixed)),
            Self::TernaryNorm(_) => None,
        }
    }

    #[must_use]
    pub fn as_ternary_norm(&self) -> Option<&TernaryNormRouter> {
        match self {
            Self::TernaryNorm(r) => Some(r),
            Self::Rank2 { .. } => None,
        }
    }
}

/// A single pre-norm residual FFN block: either a dense up/down pair
/// (`n_experts == 1`, the byte-exact legacy path) or a top-1 MoE bank of
/// experts fronted by a [`StateMoeRouter`]. Top-1 routing runs exactly one
/// expert per block per token, so the active integer FFN math (and therefore
/// byte-exactness) is identical to the dense block.
#[derive(Debug, Clone)]
pub enum BlockFfn {
    Dense {
        up: TernaryLayer,
        down: TernaryLayer,
    },
    Moe {
        router: StateMoeRouter,
        experts: Vec<(TernaryLayer, TernaryLayer)>,
    },
}

impl BlockFfn {
    #[must_use]
    pub fn is_moe(&self) -> bool {
        matches!(self, Self::Moe { .. })
    }

    /// The dense up/down pair, if this block is dense. Lets the dense export
    /// pipelines (`d192`, `d192_real`) keep reading `up`/`down` unchanged.
    #[must_use]
    pub fn as_dense(&self) -> Option<(&TernaryLayer, &TernaryLayer)> {
        match self {
            Self::Dense { up, down } => Some((up, down)),
            Self::Moe { .. } => None,
        }
    }

    /// Every (up, down) pair this block owns (one for Dense, `n_experts` for
    /// Moe). Used by the lowering's structural down-width/overflow scan.
    fn ffn_pairs(&self) -> Vec<(&TernaryLayer, &TernaryLayer)> {
        match self {
            Self::Dense { up, down } => vec![(up, down)],
            Self::Moe { experts, .. } => experts.iter().map(|(u, d)| (u, d)).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// checkpoint container
// ---------------------------------------------------------------------------

/// The raw exported checkpoint: f32 embedding, state in/out ternary
/// projections, per-slot Q8.8 decay raws, and the ternary FFN blocks.
#[derive(Debug, Clone)]
pub struct StateCheckpoint {
    topology: StateTopology,
    embedding: Vec<f32>,
    pub state_in: TernaryLayer,
    pub state_out: TernaryLayer,
    decay_raw: Vec<u16>,
    blocks: Vec<BlockFfn>,
    /// Optional split-head binary-key modern Hopfield SRAM cache
    /// (`hopfield-int-semantics.v1`). `None` for every pre-Hopfield export,
    /// which keeps the whole pipeline byte-identical.
    hopfield: Option<HopfieldCheckpoint>,
}

/// State-checkpoint validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateModelError {
    Shape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    Topology {
        what: &'static str,
        value: usize,
        max: usize,
    },
    NonFiniteEmbedding,
    DecayRawTooWide {
        slot: usize,
        raw: u16,
    },
    /// The state in-projection must keep i16 accumulators (the device state
    /// update reads i16); structurally guaranteed for d_model <= 255.
    StateInAccTooWide {
        row: usize,
        bound: i64,
    },
    /// A wide down-projection row's scale product overflows the u32 division
    /// numerator the device epilogue uses (`2*scale*|acc| + 127 < 2^32`).
    DownEpilogueOverflow {
        block: usize,
        row: usize,
        scale_raw: u16,
        acc_bound: i64,
    },
    /// A wide down-projection row's structural delta bound escapes the
    /// signed-i24 delta carrier (`floor((2*scale*acc_bound + 127)/254)` must
    /// fit [`DOWN_DELTA_WIDE_BOUND`]); the v2 wide path carries the delta
    /// exactly, so a checkpoint that structurally exceeds i24 needs a new
    /// carrier-width bead, not a silent clamp.
    DownDeltaEscapesI24 {
        block: usize,
        row: usize,
        scale_raw: u16,
        acc_bound: i64,
        delta_bound: u64,
    },
    /// A router tensor (input/expert projection or bias) contains a non-finite
    /// f32 value. The router runs in f32 to pick the expert index; NaN/Inf
    /// weights would make the argmax non-deterministic.
    NonFiniteRouter {
        block: usize,
        what: &'static str,
    },
    /// A fixed-point router weight (`round_ties_even(w * 2^16)`) does not fit a
    /// signed i32 (`|w| >= 2^15`). The `router-fx.v1` contract quantizes both
    /// projections at scale `2^16` into i32; a weight this large would need a
    /// wider carrier, so lowering fails loud rather than clamp.
    RouterWeightEscapesI32 {
        block: usize,
        what: &'static str,
        index: usize,
        quantized: i64,
    },
    /// The `router-fx.v1` hidden accumulator's structural worst case (from the
    /// actual `|win_q|` and the i24 saturation bound `+/-(2^23 - 1)`) escapes
    /// the proven i62 carrier. The design targeted i48, but the real d192x8
    /// student's structural hidden bound is ~1.92e16 under the mandated Q16.16
    /// `xr` view, so the proven width was widened to i62 (still an exact i64
    /// accumulator with >2 bits of headroom); a checkpoint past i62 needs a new
    /// carrier-width bead, not a silent clamp.
    RouterHiddenEscapesI62 {
        block: usize,
        row: usize,
        bound: u64,
    },
    /// The `router-fx.v1` raw-logit accumulator's structural worst case (from
    /// `|wout_q|` and the proven `|hidden_q|` bound) escapes the i62 carrier.
    /// Fails loud rather than clamp.
    RouterRawLogitEscapesI62 {
        block: usize,
        expert: usize,
        bound: u64,
    },
    /// A `ternary_norm` router weight byte is outside `{-1, 0, +1}`.
    InvalidRouterTrit {
        block: usize,
        index: usize,
        value: i8,
    },
    /// MoE blocks within one checkpoint mixed incompatible router variants.
    MixedMoeRouterKinds {
        block: usize,
    },
    /// A MoE block's expert count does not match the declared `n_experts`
    /// (`experts.len() != topology.n_experts`).
    MoeArityMismatch {
        block: usize,
        expected: usize,
        actual: usize,
    },
    /// A block's FFN kind disagrees with the topology: a `Dense` block in an
    /// `n_experts > 1` model, or a `Moe` block in an `n_experts == 1` model.
    MoeDenseMixup {
        block: usize,
        n_experts: usize,
        block_is_moe: bool,
    },
    /// The optional Hopfield memory block failed structural validation
    /// (geometry, placement, shapes, trits, or table ranges).
    Hopfield {
        reason: String,
    },
    Model(ModelRefError),
}

impl fmt::Display for StateModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} elements, got {actual}"),
            Self::Topology { what, value, max } => {
                write!(
                    f,
                    "topology out of device range: {what} = {value} (1..={max})"
                )
            }
            Self::NonFiniteEmbedding => write!(f, "embedding contains non-finite values"),
            Self::DecayRawTooWide { slot, raw } => write!(
                f,
                "decay slot {slot} raw {raw} exceeds the u8 device table (decay raws must be <= 255)"
            ),
            Self::StateInAccTooWide { row, bound } => write!(
                f,
                "state in-projection row {row} structural accumulator bound {bound} escapes i16"
            ),
            Self::DownEpilogueOverflow {
                block,
                row,
                scale_raw,
                acc_bound,
            } => write!(
                f,
                "block {block} down row {row}: 2 * scale {scale_raw} * structural acc bound \
                 {acc_bound} + 127 overflows the u32 epilogue numerator"
            ),
            Self::DownDeltaEscapesI24 {
                block,
                row,
                scale_raw,
                acc_bound,
                delta_bound,
            } => write!(
                f,
                "block {block} down row {row}: structural delta bound {delta_bound} \
                 (scale {scale_raw}, acc bound {acc_bound}) escapes the signed-i24 delta \
                 carrier ({DOWN_DELTA_WIDE_BOUND})"
            ),
            Self::NonFiniteRouter { block, what } => write!(
                f,
                "block {block} router {what} contains a non-finite f32 value"
            ),
            Self::RouterWeightEscapesI32 {
                block,
                what,
                index,
                quantized,
            } => write!(
                f,
                "block {block} router-fx.v1 {what}[{index}] quantized to {quantized} \
                 (round_ties_even(w * 2^16)) escapes signed i32"
            ),
            Self::RouterHiddenEscapesI62 { block, row, bound } => write!(
                f,
                "block {block} router-fx.v1 hidden row {row} structural bound {bound} escapes i62"
            ),
            Self::RouterRawLogitEscapesI62 {
                block,
                expert,
                bound,
            } => write!(
                f,
                "block {block} router-fx.v1 raw logit expert {expert} structural bound {bound} \
                 escapes i62"
            ),
            Self::InvalidRouterTrit {
                block,
                index,
                value,
            } => write!(
                f,
                "block {block} ternary_norm router weight[{index}] = {value} not in {{-1, 0, +1}}"
            ),
            Self::MixedMoeRouterKinds { block } => write!(
                f,
                "block {block} mixes MoE router kinds within one checkpoint"
            ),
            Self::MoeArityMismatch {
                block,
                expected,
                actual,
            } => write!(
                f,
                "block {block} MoE arity mismatch: expected {expected} experts, got {actual}"
            ),
            Self::MoeDenseMixup {
                block,
                n_experts,
                block_is_moe,
            } => write!(
                f,
                "block {block} FFN kind disagrees with topology (n_experts = {n_experts}, \
                 block is {}): dense topologies need Dense blocks and MoE topologies need \
                 Moe blocks",
                if *block_is_moe { "Moe" } else { "Dense" }
            ),
            Self::Hopfield { reason } => write!(f, "hopfield memory: {reason}"),
            Self::Model(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StateModelError {}

impl From<ModelRefError> for StateModelError {
    fn from(e: ModelRefError) -> Self {
        Self::Model(e)
    }
}

impl StateCheckpoint {
    /// Build a **dense** checkpoint (`n_experts == 1`). Back-compat entry
    /// point: every existing caller passes a `Vec<BlockWeights>` and gets the
    /// byte-identical dense pipeline. Each block becomes a [`BlockFfn::Dense`].
    pub fn new(
        topology: StateTopology,
        embedding: Vec<f32>,
        state_in: TernaryLayer,
        state_out: TernaryLayer,
        decay_raw: Vec<u16>,
        blocks: Vec<BlockWeights>,
    ) -> Result<Self, StateModelError> {
        let ffns = blocks
            .into_iter()
            .map(|b| BlockFfn::Dense {
                up: b.up,
                down: b.down,
            })
            .collect();
        Self::new_blocks(topology, embedding, state_in, state_out, decay_raw, ffns)
    }

    /// Build a checkpoint from already-typed [`BlockFfn`] blocks (dense or
    /// MoE). Used by the `f_s8_moe_state_checkpoint_export.v2` loader.
    pub fn new_moe(
        topology: StateTopology,
        embedding: Vec<f32>,
        state_in: TernaryLayer,
        state_out: TernaryLayer,
        decay_raw: Vec<u16>,
        blocks: Vec<BlockFfn>,
    ) -> Result<Self, StateModelError> {
        Self::new_blocks(topology, embedding, state_in, state_out, decay_raw, blocks)
    }

    pub fn new_blocks(
        topology: StateTopology,
        embedding: Vec<f32>,
        state_in: TernaryLayer,
        state_out: TernaryLayer,
        decay_raw: Vec<u16>,
        blocks: Vec<BlockFfn>,
    ) -> Result<Self, StateModelError> {
        // Host evaluator: relax only the single-page vocab cap (subword V=1024
        // students load here; on-device logit paging is deploy step 2). The
        // ROM planner still enforces the strict cap at build time.
        topology.validate_host()?;
        let t = &topology;
        if embedding.len() != t.vocab * t.d_model {
            return Err(StateModelError::Shape {
                what: "embedding",
                expected: t.vocab * t.d_model,
                actual: embedding.len(),
            });
        }
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(StateModelError::NonFiniteEmbedding);
        }
        if state_in.rows() != t.state_slots || state_in.cols() != t.d_model {
            return Err(StateModelError::Shape {
                what: "state in-projection",
                expected: t.state_slots * t.d_model,
                actual: state_in.rows() * state_in.cols(),
            });
        }
        if state_out.rows() != t.d_model || state_out.cols() != t.state_slots {
            return Err(StateModelError::Shape {
                what: "state out-projection",
                expected: t.d_model * t.state_slots,
                actual: state_out.rows() * state_out.cols(),
            });
        }
        if decay_raw.len() != t.state_slots {
            return Err(StateModelError::Shape {
                what: "decay slots",
                expected: t.state_slots,
                actual: decay_raw.len(),
            });
        }
        for (slot, &raw) in decay_raw.iter().enumerate() {
            if raw > 255 {
                return Err(StateModelError::DecayRawTooWide { slot, raw });
            }
        }
        if blocks.len() != t.n_blocks {
            return Err(StateModelError::Shape {
                what: "blocks",
                expected: t.n_blocks,
                actual: blocks.len(),
            });
        }
        let check_up_down =
            |up: &TernaryLayer, down: &TernaryLayer| -> Result<(), StateModelError> {
                if up.rows() != t.d_ff || up.cols() != t.d_model {
                    return Err(StateModelError::Shape {
                        what: "up projection",
                        expected: t.d_ff * t.d_model,
                        actual: up.rows() * up.cols(),
                    });
                }
                if down.rows() != t.d_model || down.cols() != t.d_ff {
                    return Err(StateModelError::Shape {
                        what: "down projection",
                        expected: t.d_model * t.d_ff,
                        actual: down.rows() * down.cols(),
                    });
                }
                Ok(())
            };
        let mut expected_router_kind: Option<&'static str> = None;
        for (bi, block) in blocks.iter().enumerate() {
            // The FFN kind must agree with the topology. A MoE topology
            // (n_experts > 1) requires Moe blocks (a Dense block would drop
            // routing). A dense topology (n_experts == 1) accepts either a
            // Dense block or a single-expert Moe block — top-1 routing over one
            // expert always picks expert 0, so it is byte-equivalent to dense
            // (this is exactly the n_experts == 1 == dense bridge).
            if t.is_moe() && !block.is_moe() {
                return Err(StateModelError::MoeDenseMixup {
                    block: bi,
                    n_experts: t.n_experts,
                    block_is_moe: block.is_moe(),
                });
            }
            match block {
                BlockFfn::Dense { up, down } => check_up_down(up, down)?,
                BlockFfn::Moe { router, experts } => {
                    if experts.len() != t.n_experts {
                        return Err(StateModelError::MoeArityMismatch {
                            block: bi,
                            expected: t.n_experts,
                            actual: experts.len(),
                        });
                    }
                    router.validate(bi)?;
                    if router.d_model() != t.d_model || router.n_experts() != t.n_experts {
                        return Err(StateModelError::Shape {
                            what: "router topology",
                            expected: t.d_model * t.n_experts,
                            actual: router.d_model() * router.n_experts(),
                        });
                    }
                    let kind = router.kind_name();
                    if let Some(prev) = expected_router_kind {
                        if prev != kind {
                            return Err(StateModelError::MixedMoeRouterKinds { block: bi });
                        }
                    } else {
                        expected_router_kind = Some(kind);
                    }
                    for (up, down) in experts {
                        check_up_down(up, down)?;
                    }
                }
            }
        }
        Ok(Self {
            topology,
            embedding,
            state_in,
            state_out,
            decay_raw,
            blocks,
            hopfield: None,
        })
    }

    /// Attach a split-head binary-key Hopfield memory, validated against this
    /// checkpoint's topology. Checkpoints built without this call carry no
    /// Hopfield block and forward byte-identically to before it existed.
    pub fn with_hopfield(mut self, hopfield: HopfieldCheckpoint) -> Result<Self, StateModelError> {
        hopfield.validate(&self.topology)?;
        self.hopfield = Some(hopfield);
        Ok(self)
    }

    /// The optional Hopfield memory block.
    #[must_use]
    pub fn hopfield(&self) -> Option<&HopfieldCheckpoint> {
        self.hopfield.as_ref()
    }

    #[must_use]
    pub fn topology(&self) -> StateTopology {
        self.topology
    }

    #[must_use]
    pub fn embedding_row(&self, id: u8) -> &[f32] {
        self.embedding_row_at(usize::from(id))
    }

    /// Embedding/tied-head row for a full vocabulary id.
    ///
    /// Wide-vocabulary models use ids above `u8::MAX`; keeping this accessor
    /// in `usize` prevents those rows from aliasing `id % 256` during lowering
    /// and reference evaluation.
    #[must_use]
    pub fn embedding_row_at(&self, id: usize) -> &[f32] {
        assert!(id < self.topology.vocab, "embedding id {id} out of range");
        let start = id * self.topology.d_model;
        &self.embedding[start..start + self.topology.d_model]
    }

    #[must_use]
    pub fn blocks(&self) -> &[BlockFfn] {
        &self.blocks
    }

    #[must_use]
    pub fn decay_raw(&self) -> &[u16] {
        &self.decay_raw
    }

    /// Truthful router kind name: `"none"`, `"rank2_fp32"`, or `"ternary_norm"`.
    #[must_use]
    pub fn router_kind_name(&self) -> &'static str {
        if !self.topology.is_moe() {
            return "none";
        }
        match self.blocks.first() {
            Some(BlockFfn::Moe { router, .. }) => router.kind_name(),
            _ => "none",
        }
    }
}

// ---------------------------------------------------------------------------
// split-head binary-key modern Hopfield memory (hopfield-int-semantics.v1)
// ---------------------------------------------------------------------------

/// Version of the split-head binary-key modern Hopfield memory integer
/// contract (`experiments/vsa-memory/hopfield_mem.py`, hard-QAT path). It is
/// versioned independently of [`STATE_INT_SEMANTICS_VERSION`] because a model
/// without a Hopfield block is byte-identical to `state-int-semantics.v2`.
pub const HOPFIELD_INT_SEMANTICS_VERSION: &str = "hopfield-int-semantics.v1";
/// Entries in the ROM exp LUT (`EXP_LUT[d] = floor(255 * exp(-d / U) + 0.5)`).
pub const HOPFIELD_EXP_LUT_LEN: usize = 256;
/// Largest per-head score multiplier `m_h` (`clamp(round(beta*U/d_kh), 0, 127)`).
pub const HOPFIELD_SCORE_MULT_MAX: u8 = 127;
/// Host ceiling on `cache_len` (mirrors the trainer's `HopfieldConfig` bound;
/// the SRAM ring placement is a ROM-planner constraint, not a host one).
pub const HOPFIELD_CACHE_LEN_MAX: usize = 1024;

/// Documented places where the Hopfield integer semantics diverge from the
/// trainer's hard-QAT forward. Kept separate from
/// [`STATE_INT_SEMANTIC_DIVERGENCES`] so pre-Hopfield evidence reports are
/// unchanged.
pub const HOPFIELD_INT_SEMANTIC_DIVERGENCES: [&str; 4] = [
    "Hopfield norm input: q_i8 = int_norm_quant24(x) on the i24 Q19.5 residual (the same integer RMS norm + Int8 quant every FFN block uses); the trainer uses rms_norm_clip then quantize_act_int8 (round-ties-even). Key/query bits are exact integer signs (bit r = sum_c W[r,c]*q_c >= 0) in both, so they differ only where q differs.",
    "W_v value epilogue: v_i8 = clamp(round_half_even(scale_raw * dot / 256), -127, 127) with dot = sum_c W_v[r,c]*q_c, computed in exact integers (hopfield_scale_to_act); identical to the trainer's _exact_int8_proj, so it introduces no divergence of its own.",
    "W_o output epilogue: y_i8 = clamp(round_half_even(scale_raw * sum_j W_o[r,j]*r_i8[j] / 256), -127, 127) in exact integers (the same rule as W_v / _exact_int8_proj), added to the residual through the state y_resid_lut (round_ties_even(p * 256 / 127) on the Q19.5 grid) with mod-2^24 wrapping; the trainer adds act_fake_quant(W_o(r * 8/127)) in f32.",
    "Retrieval (XOR+popcount scores, z = m_h*s + rb[h, age], EXP_LUT weights, floor((2*acc + den) / (2*den))) is exact integer arithmetic in both; it introduces no divergence of its own.",
];

/// Build the ROM exp LUT: `EXP_LUT[d] = floor(255 * exp(-d / lut_units) + 0.5)`
/// (`build_exp_lut` in `hopfield_mem.py`). The manifest's `exp_lut_u8` table is
/// authoritative; this helper exists for synthetic checkpoints and audits.
#[must_use]
pub fn hopfield_exp_lut(lut_units: u32) -> [u8; HOPFIELD_EXP_LUT_LEN] {
    assert!(lut_units >= 1, "lut_units must be >= 1");
    let mut lut = [0u8; HOPFIELD_EXP_LUT_LEN];
    for (d, entry) in lut.iter_mut().enumerate() {
        let w = (255.0 * (-(d as f64) / f64::from(lut_units)).exp() + 0.5).floor();
        *entry = w.clamp(0.0, 255.0) as u8;
    }
    lut
}

/// Cache geometry of one Hopfield KV ring.
///
/// Heads split the SAME key bits / value dims: head `h` owns key bits
/// `[h*d_kh, (h+1)*d_kh)` (= packed bytes `[h*d_kh/8, (h+1)*d_kh/8)`) and value
/// dims `[h*d_vh, (h+1)*d_vh)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HopfieldGeometry {
    pub cache_len: usize,
    pub key_bits: usize,
    pub val_dim: usize,
    pub n_heads: usize,
    /// LUT units per nat (`U`), recorded for provenance; the integer forward
    /// only consumes the exported `exp_lut_u8` table.
    pub lut_units: u32,
}

impl HopfieldGeometry {
    /// The Sci-Fi/Fantasy champion geometry (`cache_len=128`, 192 key bits,
    /// 48 value dims, 4 heads, `U=32`).
    pub const CHAMPION: Self = Self {
        cache_len: 128,
        key_bits: 192,
        val_dim: 48,
        n_heads: 4,
        lut_units: 32,
    };

    /// Key bits per head.
    #[must_use]
    pub fn d_kh(&self) -> usize {
        self.key_bits / self.n_heads
    }

    /// Value dims per head.
    #[must_use]
    pub fn d_vh(&self) -> usize {
        self.val_dim / self.n_heads
    }

    /// Packed key bytes per slot (`key_bits / 8`).
    #[must_use]
    pub fn key_bytes(&self) -> usize {
        self.key_bits / 8
    }

    /// Packed key bytes per head (`d_kh / 8`).
    #[must_use]
    pub fn head_key_bytes(&self) -> usize {
        self.d_kh() / 8
    }

    /// Structural `|z|` bound: `127 * d_kh + 128` (must fit i16 on device).
    #[must_use]
    pub fn z_structural_bound(&self) -> i32 {
        i32::from(HOPFIELD_SCORE_MULT_MAX) * self.d_kh() as i32 + 128
    }

    pub fn validate(&self) -> Result<(), StateModelError> {
        let fail = |reason: String| Err(StateModelError::Hopfield { reason });
        if self.n_heads == 0 {
            return fail("n_heads must be >= 1".into());
        }
        if self.key_bits == 0 || !self.key_bits.is_multiple_of(self.n_heads) {
            return fail(format!(
                "key_bits {} must be a positive multiple of n_heads {}",
                self.key_bits, self.n_heads
            ));
        }
        if !self.d_kh().is_multiple_of(8) {
            return fail(format!(
                "per-head key bits d_kh = {} must be byte aligned",
                self.d_kh()
            ));
        }
        if self.val_dim == 0 || !self.val_dim.is_multiple_of(self.n_heads) || self.val_dim > 255 {
            return fail(format!(
                "val_dim {} must be a positive multiple of n_heads {} and <= 255 \
                 (W_o fan-in / u8 value loops)",
                self.val_dim, self.n_heads
            ));
        }
        if self.cache_len == 0 || self.cache_len > HOPFIELD_CACHE_LEN_MAX {
            return fail(format!(
                "cache_len {} outside 1..={HOPFIELD_CACHE_LEN_MAX}",
                self.cache_len
            ));
        }
        if self.lut_units == 0 {
            return fail("lut_units must be >= 1".into());
        }
        if self.z_structural_bound() > i32::from(i16::MAX) {
            return fail(format!(
                "structural score bound 127 * d_kh + 128 = {} escapes i16",
                self.z_structural_bound()
            ));
        }
        Ok(())
    }
}

/// One Hopfield read head: a binary query projection plus the scaled ternary
/// output projection and per-head retrieval tables. The reader at
/// `after_block == write_after_block` is the writer's own read head.
#[derive(Debug, Clone)]
pub struct HopfieldReaderCheckpoint {
    /// 0-based FFN block after which this head reads (post-FFN residual).
    pub after_block: usize,
    /// Sign-only ternary query projection, row-major `[key_bits, d_model]`.
    pub w_q: Vec<i8>,
    /// Scaled ternary output projection `[d_model, val_dim]` (Q8.8 row scales).
    pub w_o: TernaryLayer,
    /// Per-head score multiplier `m_h in 0..=127` (`[n_heads]`).
    pub score_mult_u8: Vec<u8>,
    /// Per-head recency bias by age, row-major `[n_heads, cache_len]`.
    pub recency_bias_i8: Vec<i8>,
}

/// The exported split-head binary-key modern Hopfield memory: one KV writer
/// after `write_after_block` plus read heads (`readers`, ascending
/// `after_block`) sharing its SRAM ring.
#[derive(Debug, Clone)]
pub struct HopfieldCheckpoint {
    pub geometry: HopfieldGeometry,
    /// 0-based FFN block after which the writer runs (post-FFN residual).
    pub write_after_block: usize,
    /// ROM exp LUT `EXP_LUT[d]` (authoritative as exported).
    pub exp_lut_u8: [u8; HOPFIELD_EXP_LUT_LEN],
    /// Sign-only ternary key projection, row-major `[key_bits, d_model]`.
    pub w_k: Vec<i8>,
    /// Scaled ternary value projection `[val_dim, d_model]` (Q8.8 row scales).
    pub w_v: TernaryLayer,
    pub readers: Vec<HopfieldReaderCheckpoint>,
}

fn hopfield_check_trits(what: &str, w: &[i8], expected: usize) -> Result<(), StateModelError> {
    if w.len() != expected {
        return Err(StateModelError::Hopfield {
            reason: format!("{what}: expected {expected} trits, got {}", w.len()),
        });
    }
    if let Some((index, &value)) = w.iter().enumerate().find(|(_, v)| !(-1..=1).contains(*v)) {
        return Err(StateModelError::Hopfield {
            reason: format!("{what}[{index}] = {value} not in {{-1, 0, +1}}"),
        });
    }
    Ok(())
}

fn hopfield_check_layer(
    what: &str,
    layer: &TernaryLayer,
    rows: usize,
    cols: usize,
) -> Result<(), StateModelError> {
    if layer.rows() != rows || layer.cols() != cols {
        return Err(StateModelError::Hopfield {
            reason: format!(
                "{what}: expected shape [{rows}, {cols}], got [{}, {}]",
                layer.rows(),
                layer.cols()
            ),
        });
    }
    Ok(())
}

impl HopfieldCheckpoint {
    /// Read placements in ascending order (the manifest's `read_after_blocks`).
    #[must_use]
    pub fn read_after_blocks(&self) -> Vec<usize> {
        self.readers.iter().map(|r| r.after_block).collect()
    }

    /// A fresh, empty ring sized for this memory.
    #[must_use]
    pub fn new_state(&self) -> HopfieldRingState {
        HopfieldRingState::new(self.geometry)
    }

    /// Structural validation against the model topology.
    pub fn validate(&self, t: &StateTopology) -> Result<(), StateModelError> {
        let g = self.geometry;
        g.validate()?;
        let fail = |reason: String| Err(StateModelError::Hopfield { reason });
        if self.write_after_block >= t.n_blocks {
            return fail(format!(
                "write_after_block {} outside 0..{}",
                self.write_after_block, t.n_blocks
            ));
        }
        hopfield_check_trits("writer w_k", &self.w_k, g.key_bits * t.d_model)?;
        hopfield_check_layer("writer w_v", &self.w_v, g.val_dim, t.d_model)?;
        let mut prev: Option<usize> = None;
        for (i, r) in self.readers.iter().enumerate() {
            if r.after_block < self.write_after_block || r.after_block >= t.n_blocks {
                return fail(format!(
                    "readers[{i}].after_block {} outside {}..{} (readers sit at/after the writer)",
                    r.after_block, self.write_after_block, t.n_blocks
                ));
            }
            if prev.is_some_and(|p| r.after_block <= p) {
                return fail(format!(
                    "readers[{i}].after_block {} must be strictly ascending",
                    r.after_block
                ));
            }
            prev = Some(r.after_block);
            hopfield_check_trits(&format!("readers[{i}].w_q"), &r.w_q, g.key_bits * t.d_model)?;
            hopfield_check_layer(&format!("readers[{i}].w_o"), &r.w_o, t.d_model, g.val_dim)?;
            if r.score_mult_u8.len() != g.n_heads {
                return fail(format!(
                    "readers[{i}].score_mult_u8: expected {} entries, got {}",
                    g.n_heads,
                    r.score_mult_u8.len()
                ));
            }
            if let Some((h, &m)) = r
                .score_mult_u8
                .iter()
                .enumerate()
                .find(|(_, m)| **m > HOPFIELD_SCORE_MULT_MAX)
            {
                return fail(format!(
                    "readers[{i}].score_mult_u8[{h}] = {m} exceeds {HOPFIELD_SCORE_MULT_MAX}"
                ));
            }
            if r.recency_bias_i8.len() != g.n_heads * g.cache_len {
                return fail(format!(
                    "readers[{i}].recency_bias_i8: expected {} entries, got {}",
                    g.n_heads * g.cache_len,
                    r.recency_bias_i8.len()
                ));
            }
        }
        Ok(())
    }
}

/// Runtime KV ring of one Hopfield memory (mirrors the device SRAM cache).
///
/// Slot `s` holds packed key bytes `keys[s*key_bytes..(s+1)*key_bytes]`
/// (LSB-first: key bit `r` is bit `r & 7` of byte `r >> 3`) and Int8 values
/// `values[s*val_dim..(s+1)*val_dim]`. `head` is the NEXT slot to write;
/// `valid_len` counts initialized slots (saturating at `cache_len`). The slot
/// at age `a` (`a = 0` = most recent) is `(head + cache_len - 1 - a) % cache_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopfieldRingState {
    cache_len: usize,
    key_bytes: usize,
    val_dim: usize,
    pub keys: Vec<u8>,
    pub values: Vec<i8>,
    pub head: usize,
    pub valid_len: usize,
}

impl HopfieldRingState {
    /// An empty ring (all bytes zero, `head = valid_len = 0`).
    #[must_use]
    pub fn new(geometry: HopfieldGeometry) -> Self {
        Self {
            cache_len: geometry.cache_len,
            key_bytes: geometry.key_bytes(),
            val_dim: geometry.val_dim,
            keys: vec![0u8; geometry.cache_len * geometry.key_bytes()],
            values: vec![0i8; geometry.cache_len * geometry.val_dim],
            head: 0,
            valid_len: 0,
        }
    }

    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache_len
    }

    #[must_use]
    pub fn key_bytes(&self) -> usize {
        self.key_bytes
    }

    #[must_use]
    pub fn val_dim(&self) -> usize {
        self.val_dim
    }

    /// Packed key bytes of `slot`.
    #[must_use]
    pub fn slot_key(&self, slot: usize) -> &[u8] {
        &self.keys[slot * self.key_bytes..(slot + 1) * self.key_bytes]
    }

    /// Int8 value vector of `slot`.
    #[must_use]
    pub fn slot_value(&self, slot: usize) -> &[i8] {
        &self.values[slot * self.val_dim..(slot + 1) * self.val_dim]
    }

    /// Ring slot holding the entry of age `age` (`0` = most recent write).
    #[must_use]
    pub fn slot_for_age(&self, age: usize) -> usize {
        assert!(
            age < self.valid_len,
            "age {age} >= valid_len {}",
            self.valid_len
        );
        (self.head + self.cache_len - 1 - age) % self.cache_len
    }

    /// Store `(k_bits, v_i8)` at `head`, advance `head` mod `cache_len`, and
    /// grow `valid_len` (saturating). Returns the slot written.
    pub fn push(&mut self, k_bits: &[u8], v_i8: &[i8]) -> usize {
        assert_eq!(k_bits.len(), self.key_bytes, "packed key width");
        assert_eq!(v_i8.len(), self.val_dim, "value width");
        let slot = self.head;
        self.keys[slot * self.key_bytes..(slot + 1) * self.key_bytes].copy_from_slice(k_bits);
        self.values[slot * self.val_dim..(slot + 1) * self.val_dim].copy_from_slice(v_i8);
        self.head = (self.head + 1) % self.cache_len;
        self.valid_len = (self.valid_len + 1).min(self.cache_len);
        slot
    }

    /// Clear the ring back to the stream-start state.
    pub fn reset(&mut self) {
        self.keys.fill(0);
        self.values.fill(0);
        self.head = 0;
        self.valid_len = 0;
    }

    fn assert_geometry(&self, g: HopfieldGeometry) {
        assert!(
            self.cache_len == g.cache_len
                && self.key_bytes == g.key_bytes()
                && self.val_dim == g.val_dim,
            "HopfieldRingState geometry ({}, {}, {}) does not match the model ({}, {}, {})",
            self.cache_len,
            self.key_bytes,
            self.val_dim,
            g.cache_len,
            g.key_bytes(),
            g.val_dim
        );
    }
}

/// Pinned key/query bit packing: for each row `r` of the row-major ternary
/// matrix `w_tern` (`[rows, q.len()]`, `rows % 8 == 0`), the exact integer dot
/// `acc = sum_c w[r, c] * q[c]` sets bit `r` iff `acc >= 0` (0 -> 1, matching
/// `sign_ste`), packed **LSB-first**: bit `r` is bit `r & 7` of byte `r >> 3`.
#[must_use]
pub fn hopfield_pack_sign_bits(w_tern: &[i8], q: &[i16]) -> Vec<u8> {
    let cols = q.len();
    assert!(
        cols > 0 && w_tern.len().is_multiple_of(cols),
        "sign projection shape"
    );
    let rows = w_tern.len() / cols;
    assert_eq!(rows % 8, 0, "sign projection rows must be byte aligned");
    let mut out = vec![0u8; rows / 8];
    for (r, row) in w_tern.chunks_exact(cols).enumerate() {
        let acc: i32 = row
            .iter()
            .zip(q.iter())
            .map(|(&w, &x)| i32::from(w) * i32::from(x))
            .sum();
        if acc >= 0 {
            out[r >> 3] |= 1 << (r & 7);
        }
    }
    out
}

/// Exact signed ternary dots `dot[r] = sum_c w[r, c] * x[c]` of a scaled layer
/// over signed activation-grid inputs (no zero point; the device's u8 zp128
/// form with `-128 * sum(row)` seeds yields the identical value).
#[must_use]
pub fn hopfield_ternary_dots(layer: &TernaryLayer, x: &[i16]) -> Vec<i32> {
    assert_eq!(x.len(), layer.cols(), "ternary dot fan-in");
    (0..layer.rows())
        .map(|row| {
            layer
                .row(row)
                .iter()
                .zip(x.iter())
                .map(|(&w, &v)| i32::from(w) * i32::from(v))
                .sum()
        })
        .collect()
}

/// Canonical Hopfield projection epilogue (W_v and W_o): exact integer
/// round-half-to-even of `m / 256` with `m = scale_raw * dot`, clamped to the
/// Int8 activation grid (real value `p * 8 / 127`):
///
/// ```text
/// mag = |dot| * scale_raw;  base = mag >> 8;  rem = mag & 255
/// p_abs = min(127, base + (rem > 128 || (rem == 128 && base is odd)))
/// p = dot < 0 ? -p_abs : p_abs
/// ```
///
/// This is exactly `clamp(round_half_even(dot * scale_raw / 256), -127, 127)`
/// (Python `_exact_int8_proj`) and the LR35902 V/O epilogue
/// (`lr35902_hopfield_spec.md` section 3). Ties go to the even magnitude in
/// both signs: at `scale_raw = 128`, `dot = +-1 -> 0`, `+-3 -> +-2`, `+-5 -> +-2`.
#[must_use]
pub fn hopfield_scale_to_act(dot: i32, scale_raw: u16) -> i8 {
    let mag = u64::from(dot.unsigned_abs()) * u64::from(scale_raw);
    let base = mag >> 8;
    let rem = mag & 0xFF;
    let round_up = rem > 128 || (rem == 128 && base & 1 == 1);
    let p_abs = (base + u64::from(round_up)).min(QMAX as u64) as i8;
    if dot < 0 { -p_abs } else { p_abs }
}

/// Result of one Hopfield retrieval over the ring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopfieldRetrieval {
    /// Retrieved Int8 vector `[val_dim]` (head-major, `[-127, 127]`).
    pub r_i8: Vec<i8>,
    /// Per-head `z_max` (`0` when the ring is empty).
    pub z_max: Vec<i16>,
    /// Per-head `den = sum w_i` (`0` when the ring is empty).
    pub den: Vec<u32>,
}

/// Exact integer softmax-LUT retrieval (`include_self`, whole window):
///
/// ```text
/// for h, age in 0..valid_len:  slot = (head + L - 1 - age) % L
///   pop = sum_b popcount(q_h[b] ^ k_h[b]);  s = d_kh - 2*pop
///   z[age] = m_h * s + rb[h, age]
/// z_max = max z;  w = EXP_LUT[clamp(z_max - z, 0, 255)]
/// den = sum w;  acc[j] = sum w * v_h[j]
/// r[h*d_vh + j] = den > 0 ? clamp(floor((2*acc[j] + den) / (2*den)), -127, 127) : 0
/// ```
#[must_use]
pub fn hopfield_retrieve(
    ring: &HopfieldRingState,
    q_bits: &[u8],
    n_heads: usize,
    score_mult_u8: &[u8],
    recency_bias_i8: &[i8],
    exp_lut_u8: &[u8; HOPFIELD_EXP_LUT_LEN],
) -> HopfieldRetrieval {
    let l = ring.cache_len;
    let kb = ring.key_bytes / n_heads;
    let d_kh = (kb * 8) as i32;
    let d_vh = ring.val_dim / n_heads;
    assert_eq!(q_bits.len(), ring.key_bytes, "packed query width");
    assert_eq!(score_mult_u8.len(), n_heads, "score multipliers");
    assert_eq!(recency_bias_i8.len(), n_heads * l, "recency bias table");
    let mut r_i8 = vec![0i8; ring.val_dim];
    let mut z_max_out = vec![0i16; n_heads];
    let mut den_out = vec![0u32; n_heads];
    let mut z = vec![0i32; ring.valid_len];
    let mut acc = vec![0i32; d_vh];
    for h in 0..n_heads {
        if ring.valid_len == 0 {
            continue;
        }
        let q_h = &q_bits[h * kb..(h + 1) * kb];
        for (age, z_age) in z.iter_mut().enumerate() {
            let slot = ring.slot_for_age(age);
            let k_h = &ring.slot_key(slot)[h * kb..(h + 1) * kb];
            let pop: i32 = q_h
                .iter()
                .zip(k_h.iter())
                .map(|(&a, &b)| (a ^ b).count_ones() as i32)
                .sum();
            let s = d_kh - 2 * pop;
            *z_age = i32::from(score_mult_u8[h]) * s + i32::from(recency_bias_i8[h * l + age]);
            debug_assert!(
                i32::from(i16::MIN) <= *z_age && *z_age <= i32::from(i16::MAX),
                "z fits i16"
            );
        }
        let z_max = *z.iter().max().expect("valid_len > 0");
        let mut den: u32 = 0;
        acc.fill(0);
        for (age, &z_age) in z.iter().enumerate() {
            let d = (z_max - z_age).clamp(0, 255) as usize;
            let w = exp_lut_u8[d];
            if w == 0 {
                continue;
            }
            den += u32::from(w);
            let v_h = &ring.slot_value(ring.slot_for_age(age))[h * d_vh..(h + 1) * d_vh];
            for (a, &v) in acc.iter_mut().zip(v_h.iter()) {
                *a += i32::from(w) * i32::from(v);
            }
        }
        z_max_out[h] = z_max as i16;
        den_out[h] = den;
        if den > 0 {
            let den2 = 2 * den as i32;
            for (j, &a) in acc.iter().enumerate() {
                r_i8[h * d_vh + j] = (2 * a + den as i32).div_euclid(den2).clamp(-127, 127) as i8;
            }
        }
    }
    HopfieldRetrieval {
        r_i8,
        z_max: z_max_out,
        den: den_out,
    }
}

/// Lowered Hopfield read head (identical tables to the checkpoint; kept as a
/// distinct type so ROM-facing derived data can grow without touching the
/// export contract).
#[derive(Debug, Clone)]
pub struct LoweredHopfieldReader {
    pub after_block: usize,
    /// Sign-only query projection `[key_bits, d_model]`.
    pub w_q: Vec<i8>,
    /// Output projection `[d_model, val_dim]` with Q8.8 row scales.
    pub w_o: TernaryLayer,
    pub score_mult_u8: Vec<u8>,
    /// `[n_heads, cache_len]` recency bias by age.
    pub recency_bias_i8: Vec<i8>,
}

/// Lowered Hopfield memory plus the structural carrier bounds proven at
/// lowering time.
#[derive(Debug, Clone)]
pub struct LoweredHopfield {
    pub geometry: HopfieldGeometry,
    pub write_after_block: usize,
    pub exp_lut_u8: [u8; HOPFIELD_EXP_LUT_LEN],
    /// Sign-only key projection `[key_bits, d_model]`.
    pub w_k: Vec<i8>,
    /// Value projection `[val_dim, d_model]` with Q8.8 row scales.
    pub w_v: TernaryLayer,
    pub readers: Vec<LoweredHopfieldReader>,
    /// `127 * d_kh + 128` (fits i16).
    pub z_structural_bound: i32,
    /// `max(EXP_LUT) * cache_len`: per-head `den` bound.
    pub den_structural_bound: u32,
    /// `max(EXP_LUT) * 127 * cache_len`: per-lane `|acc|` bound.
    pub acc_structural_bound: u32,
}

/// One token's Hopfield write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopfieldWriteTrace {
    pub after_block: usize,
    /// Int8 normed input `q_i8 = int_norm_quant24(x)` (`[d_model]`).
    pub q: Vec<i16>,
    /// Packed key bits (`[key_bytes]`).
    pub k_bits: Vec<u8>,
    /// Raw W_v dots before the scale epilogue (`[val_dim]`).
    pub v_dot: Vec<i32>,
    /// Stored Int8 value (`[val_dim]`).
    pub v_i8: Vec<i8>,
    /// Ring slot written.
    pub slot: usize,
    /// `valid_len` after the write.
    pub valid_len_after: usize,
}

/// One token's Hopfield read at one placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopfieldReadTrace {
    pub after_block: usize,
    /// Int8 normed input (`[d_model]`).
    pub q: Vec<i16>,
    /// Packed query bits (`[key_bytes]`).
    pub q_bits: Vec<u8>,
    /// Ring entries visible to this read.
    pub valid_len: usize,
    pub retrieval: HopfieldRetrieval,
    /// Raw W_o dots over `r_i8` (`[d_model]`).
    pub o_dot: Vec<i32>,
    /// Output on the Int8 activation grid (`[d_model]`).
    pub y_act: Vec<i8>,
    /// Residual before / after the Hopfield residual add (i24 Q19.5).
    pub x_before: Vec<i32>,
    pub x_after: Vec<i32>,
}

/// Hopfield activity of one integer forward pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HopfieldForwardTrace {
    /// The token's write (always `Some` once the forward reaches
    /// `write_after_block`).
    pub write: Option<HopfieldWriteTrace>,
    /// Reads in ascending `after_block` order.
    pub reads: Vec<HopfieldReadTrace>,
    /// i24 wrap events in the Hopfield residual adds (expected 0).
    pub residual_i24_wrap_events: u64,
}

impl LoweredHopfield {
    pub fn lower(h: &HopfieldCheckpoint, t: &StateTopology) -> Result<Self, StateModelError> {
        h.validate(t)?;
        let g = h.geometry;
        let lut_max = u32::from(*h.exp_lut_u8.iter().max().expect("256 entries"));
        let den_structural_bound = lut_max * g.cache_len as u32;
        let acc_structural_bound = den_structural_bound * QMAX as u32;
        Ok(Self {
            geometry: g,
            write_after_block: h.write_after_block,
            exp_lut_u8: h.exp_lut_u8,
            w_k: h.w_k.clone(),
            w_v: h.w_v.clone(),
            readers: h
                .readers
                .iter()
                .map(|r| LoweredHopfieldReader {
                    after_block: r.after_block,
                    w_q: r.w_q.clone(),
                    w_o: r.w_o.clone(),
                    score_mult_u8: r.score_mult_u8.clone(),
                    recency_bias_i8: r.recency_bias_i8.clone(),
                })
                .collect(),
            z_structural_bound: g.z_structural_bound(),
            den_structural_bound,
            acc_structural_bound,
        })
    }

    /// A fresh, empty ring sized for this memory.
    #[must_use]
    pub fn new_state(&self) -> HopfieldRingState {
        HopfieldRingState::new(self.geometry)
    }

    /// The read head placed after `block`, if any.
    #[must_use]
    pub fn reader_at(&self, block: usize) -> Option<&LoweredHopfieldReader> {
        self.readers.iter().find(|r| r.after_block == block)
    }

    /// True when the slot after `block` writes or reads.
    #[must_use]
    pub fn is_active_after(&self, block: usize) -> bool {
        block == self.write_after_block || self.reader_at(block).is_some()
    }

    /// Exact write of one token from its Int8 normed input `q`.
    pub fn write(&self, ring: &mut HopfieldRingState, q: &[i16]) -> HopfieldWriteTrace {
        ring.assert_geometry(self.geometry);
        let k_bits = hopfield_pack_sign_bits(&self.w_k, q);
        let v_dot = hopfield_ternary_dots(&self.w_v, q);
        let v_i8: Vec<i8> = v_dot
            .iter()
            .enumerate()
            .map(|(row, &dot)| hopfield_scale_to_act(dot, self.w_v.scale_raw(row)))
            .collect();
        let slot = ring.push(&k_bits, &v_i8);
        HopfieldWriteTrace {
            after_block: self.write_after_block,
            q: q.to_vec(),
            k_bits,
            v_dot,
            v_i8,
            slot,
            valid_len_after: ring.valid_len,
        }
    }

    /// Exact read through `reader` from its Int8 normed input `q`. Returns
    /// `(q_bits, retrieval, o_dot, y_act)`; the caller adds `y_act` to the
    /// residual through the y residual LUT.
    #[must_use]
    pub fn read(
        &self,
        reader: &LoweredHopfieldReader,
        ring: &HopfieldRingState,
        q: &[i16],
    ) -> (Vec<u8>, HopfieldRetrieval, Vec<i32>, Vec<i8>) {
        ring.assert_geometry(self.geometry);
        let q_bits = hopfield_pack_sign_bits(&reader.w_q, q);
        let retrieval = hopfield_retrieve(
            ring,
            &q_bits,
            self.geometry.n_heads,
            &reader.score_mult_u8,
            &reader.recency_bias_i8,
            &self.exp_lut_u8,
        );
        let r16: Vec<i16> = retrieval.r_i8.iter().map(|&v| i16::from(v)).collect();
        let o_dot = hopfield_ternary_dots(&reader.w_o, &r16);
        let y_act = o_dot
            .iter()
            .enumerate()
            .map(|(row, &dot)| hopfield_scale_to_act(dot, reader.w_o.scale_raw(row)))
            .collect();
        (q_bits, retrieval, o_dot, y_act)
    }
}

fn f32_quantize_act_i8(v: f32) -> i16 {
    let qmax = QMAX as f32;
    let clamped = v.clamp(-ACT_RANGE, ACT_RANGE);
    ((clamped / ACT_RANGE) * qmax)
        .round_ties_even()
        .clamp(-qmax, qmax) as i16
}

/// The trainer's hard-QAT Hopfield slot after FFN block `block` (f32 residual,
/// exact integer keys/values/retrieval as in `hopfield_mem.py`).
fn f32_hopfield_slot(
    h: &HopfieldCheckpoint,
    block: usize,
    x: &mut [f32],
    ring: &mut HopfieldRingState,
) {
    let reader = h.readers.iter().find(|r| r.after_block == block);
    let writes = block == h.write_after_block;
    if !writes && reader.is_none() {
        return;
    }
    let normed = f32_rms_norm_clip(x);
    let q: Vec<i16> = normed.iter().map(|&v| f32_quantize_act_i8(v)).collect();
    if writes {
        let k_bits = hopfield_pack_sign_bits(&h.w_k, &q);
        let v_i8: Vec<i8> = hopfield_ternary_dots(&h.w_v, &q)
            .iter()
            .enumerate()
            .map(|(row, &dot)| hopfield_scale_to_act(dot, h.w_v.scale_raw(row)))
            .collect();
        ring.push(&k_bits, &v_i8);
    }
    if let Some(r) = reader {
        let q_bits = hopfield_pack_sign_bits(&r.w_q, &q);
        let retrieval = hopfield_retrieve(
            ring,
            &q_bits,
            h.geometry.n_heads,
            &r.score_mult_u8,
            &r.recency_bias_i8,
            &h.exp_lut_u8,
        );
        let step = ACT_RANGE / QMAX as f32;
        let r_real: Vec<f32> = retrieval
            .r_i8
            .iter()
            .map(|&v| f32::from(v) * step)
            .collect();
        let mut y = vec![0.0f32; x.len()];
        f32_ternary_matvec(&r.w_o, &r_real, &mut y);
        for (xv, yv) in x.iter_mut().zip(y.iter()) {
            *xv += f32_act_fake_quant(*yv);
        }
    }
}

// ---------------------------------------------------------------------------
// f32 reference (trainer port)
// ---------------------------------------------------------------------------

fn f32_rms_norm_clip(x: &[f32]) -> Vec<f32> {
    let mut sum_sq = 0.0f32;
    for v in x {
        sum_sq += v * v;
    }
    let mean_sq = sum_sq / (x.len() as f32);
    let rms = (mean_sq + NORM_EPS).sqrt();
    x.iter()
        .map(|v| (v / rms).clamp(-ACT_RANGE, ACT_RANGE))
        .collect()
}

fn f32_ternary_matvec(layer: &TernaryLayer, input: &[f32], out: &mut [f32]) {
    debug_assert_eq!(input.len(), layer.cols());
    debug_assert_eq!(out.len(), layer.rows());
    for (row, out_v) in out.iter_mut().enumerate() {
        let scale = f32::from(layer.scale_raw(row)) / 256.0;
        let mut acc = 0.0f32;
        for (w, v) in layer.row(row).iter().zip(input.iter()) {
            acc += (f32::from(*w) * scale) * v;
        }
        *out_v = acc;
    }
}

/// The trainer's hard-ternary f32 forward pass for one token, with the f32
/// recurrent state carried in `state` (`state_slots` long, zeroed at stream
/// start). Returns the `vocab` tied-head logits.
#[must_use]
pub fn f32_state_forward(ck: &StateCheckpoint, prev: u8, state: &mut [f32]) -> Vec<f32> {
    f32_state_forward_at(ck, usize::from(prev), state)
}

/// [`f32_state_forward`] for a full vocabulary id.
///
/// # Panics
/// Panics when the checkpoint carries a Hopfield memory: its ring state must
/// be threaded through [`f32_state_forward_hopfield_at`].
#[must_use]
pub fn f32_state_forward_at(ck: &StateCheckpoint, prev: usize, state: &mut [f32]) -> Vec<f32> {
    f32_state_forward_hopfield_at(ck, prev, state, None)
}

/// [`f32_state_forward_at`] with the optional Hopfield KV ring carried across
/// tokens (`hopfield` must be `Some` iff the checkpoint has a Hopfield block).
/// The ring holds the exact integer keys/values of the trainer's hard-QAT path,
/// so the same [`HopfieldRingState`] type serves both evaluators.
#[must_use]
pub fn f32_state_forward_hopfield_at(
    ck: &StateCheckpoint,
    prev: usize,
    state: &mut [f32],
    mut hopfield: Option<&mut HopfieldRingState>,
) -> Vec<f32> {
    let t = ck.topology();
    assert_eq!(state.len(), t.state_slots, "state width");
    match (ck.hopfield(), hopfield.as_deref()) {
        (Some(h), Some(ring)) => ring.assert_geometry(h.geometry),
        (Some(_), None) => panic!(
            "checkpoint carries a Hopfield memory: use f32_state_forward_hopfield_at with a \
             HopfieldRingState"
        ),
        (None, Some(_)) => panic!("Hopfield ring passed for a checkpoint without Hopfield memory"),
        (None, None) => {}
    }
    let mut x = ck.embedding_row_at(prev).to_vec();

    // State block: delta from the normed+act-quantized input, decayed state
    // update, act-quantized out-projection, residual add.
    let mut normed = f32_rms_norm_clip(&x);
    for v in &mut normed {
        *v = f32_act_fake_quant(*v);
    }
    let mut delta = vec![0.0f32; t.state_slots];
    f32_ternary_matvec(&ck.state_in, &normed, &mut delta);
    for (slot, (h, d)) in state.iter_mut().zip(delta.iter()).enumerate() {
        let decay = f32::from(ck.decay_raw[slot]) / 256.0;
        *h = *h * decay + *d;
    }
    let mut y = vec![0.0f32; t.d_model];
    f32_ternary_matvec(&ck.state_out, state, &mut y);
    for (xv, yv) in x.iter_mut().zip(y.iter()) {
        *xv += f32_act_fake_quant(*yv);
    }

    // The same pre-norm residual FFN stack as the dense export.
    let mut hidden = vec![0.0f32; t.d_ff];
    let mut ffn_delta = vec![0.0f32; t.d_model];
    for (block_idx, block) in ck.blocks().iter().enumerate() {
        let mut normed = f32_rms_norm_clip(&x);
        for v in &mut normed {
            *v = f32_act_fake_quant(*v);
        }
        // Top-1 MoE: legacy low-rank routes on raw pre-norm residual `x`;
        // `ternary_norm` routes via exact int32 dot over the quantized pre-norm
        // activation `q`. Dense blocks run their single up/down pair.
        let (up, down) = match block {
            BlockFfn::Dense { up, down } => (up, down),
            BlockFfn::Moe { router, experts } => {
                let e = match router {
                    StateMoeRouter::Rank2(r) => r.route_f32(&x),
                    StateMoeRouter::TernaryNorm(r) => {
                        let q: Vec<i16> = normed
                            .iter()
                            .map(|&v| {
                                rte_i64(f64::from(v) / f64::from(ACT_RANGE) * f64::from(QMAX))
                                    .clamp(-i64::from(QMAX), i64::from(QMAX))
                                    as i16
                            })
                            .collect();
                        r.route_q(&q)
                    }
                };
                let (u, d) = &experts[e];
                (u, d)
            }
        };
        f32_ternary_matvec(up, &normed, &mut hidden);
        for v in &mut hidden {
            *v = f32_act_fake_quant(gelu_approx_f32(*v));
        }
        f32_ternary_matvec(down, &hidden, &mut ffn_delta);
        for (xv, dv) in x.iter_mut().zip(ffn_delta.iter()) {
            *xv += dv;
        }
        if let (Some(h), Some(ring)) = (ck.hopfield(), hopfield.as_deref_mut()) {
            f32_hopfield_slot(h, block_idx, &mut x, ring);
        }
    }

    let normed = f32_rms_norm_clip(&x);
    let mut logits = vec![0.0f32; t.vocab];
    for (id, logit) in logits.iter_mut().enumerate() {
        let row = ck.embedding_row_at(id);
        let mut acc = 0.0f32;
        for (n, e) in normed.iter().zip(row.iter()) {
            acc += n * e;
        }
        *logit = acc;
    }
    logits
}

// ---------------------------------------------------------------------------
// canonical integer semantics
// ---------------------------------------------------------------------------

/// Floor integer square root of a value below 2^48 (result fits u24).
#[must_use]
pub fn isqrt_u48(n: u64) -> u32 {
    debug_assert!(n < 1 << 48);
    let mut rem = n;
    let mut root: u64 = 0;
    let mut bit: u64 = 1 << 46;
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    u32::try_from(root).expect("isqrt of u48 fits u32")
}

/// Device accumulator carrier width for one matvec, decided at lowering
/// time from the exact structural per-row bound over the actual ternary
/// weights (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccWidth {
    /// 2-byte accumulators, single-pass V3 weight code (v0 convention).
    I16,
    /// 3-byte accumulators, column-segmented weight code (fan-in > i16).
    I24,
}

/// Structural worst-case accumulator range of one ternary row under u8
/// zero-point-128 activations: `acc = sum(w * (act - 128))`,
/// `act - 128 in [-128, 127]`.
#[must_use]
pub fn row_acc_bounds(row: &[i8]) -> (i64, i64) {
    let pos = row.iter().filter(|w| **w == 1).count() as i64;
    let neg = row.iter().filter(|w| **w == -1).count() as i64;
    (-(128 * pos + 127 * neg), 127 * pos + 128 * neg)
}

fn layer_needs_i24(layer: &TernaryLayer) -> bool {
    (0..layer.rows()).any(|r| {
        let (lo, hi) = row_acc_bounds(layer.row(r));
        lo < -32768 || hi > 32767
    })
}

/// A lowered FFN block: dense (one up/down `LoweredLayer` pair) or top-1 MoE
/// (a [`LoweredMoeRouter`] plus one lowered up/down pair per expert). The
/// integer FFN kernel run for the selected expert is byte-identical to the
/// dense block — only the expert *selection* is new.
#[derive(Debug, Clone)]
pub enum LoweredBlockFfn {
    Dense {
        up: LoweredLayer,
        down: LoweredLayer,
    },
    Moe {
        /// The purely-integer lowered router (`Rank2` fixed-point or `TernaryNorm`).
        router: LoweredMoeRouter,
        experts: Vec<(LoweredLayer, LoweredLayer)>,
    },
}

/// The integer-lowered stateful model: every table the canonical integer
/// function (and therefore the ROM) needs.
#[derive(Debug, Clone)]
pub struct IntStateLoweredModel {
    pub topology: StateTopology,
    /// Embedding rows on the Q19.5 residual grid (`[vocab * d_model]`,
    /// row-major, values in the i24 range).
    pub emb_resid: Vec<i32>,
    /// Tied-head weights as per-tensor symmetric i8.
    pub head_i8: Vec<i8>,
    /// `max|emb| / 127`: real value of one head-weight step.
    pub head_step: f32,
    /// GELU LUT (shared construction with the dense lowering).
    pub gelu_lut: [u8; 255],
    /// State residual-add LUT: index `p + 127` for `p in [-127, 127]`;
    /// `round_ties_even(p * STATE_RESID_ONE * ACT_RANGE / QMAX)`.
    pub y_resid_lut: [i16; 255],
    /// State in-projection with `-128 * sum(row)` accumulator seeds
    /// (always i16 accumulators; validated at lowering).
    pub state_in: LoweredLayer,
    /// State out-projection (operates on the raw state, no zero-point seed).
    pub state_out: TernaryLayer,
    /// Per-slot decay raws, validated to fit the u8 device table.
    pub decay_u8: Vec<u8>,
    /// Lowered **dense** FFN blocks (up, down). For a dense checkpoint this is
    /// the whole model and the ROM builder (`asm_impl_state`) consumes it
    /// directly, byte-identical to before MoE existed. For a MoE checkpoint
    /// this holds each block's **expert 0** (dispatch-agnostic placeholder);
    /// the real per-token dispatch lives in [`Self::block_ffns`]. The MoE ROM
    /// builder (deploy step 4) reads `block_ffns`, not this field.
    pub blocks: Vec<(LoweredLayer, LoweredLayer)>,
    /// Lowered FFN blocks with dispatch (dense or top-1 MoE). The host
    /// [`Self::forward`] routes over these; `n_experts == 1` blocks are
    /// [`LoweredBlockFfn::Dense`] and forward byte-identically to `blocks`.
    pub block_ffns: Vec<LoweredBlockFfn>,
    /// Down-projection accumulator width, uniform across blocks (i24 if any
    /// block's down projection structurally requires it).
    pub down_width: AccWidth,
    /// Largest structural |acc| bound over every down row (reported).
    pub down_acc_structural_bound: i64,
    /// Largest structural delta bound `floor((2*scale*acc_bound + 127)/254)`
    /// over every down row (raw Q19.5; reported). On the wide path the
    /// lowering proves this fits [`DOWN_DELTA_WIDE_BOUND`], which is what
    /// makes the v2 clamp-free i24 delta carrier sound.
    pub down_delta_structural_bound: u64,
    /// Optional split-head binary-key Hopfield memory
    /// ([`HOPFIELD_INT_SEMANTICS_VERSION`]). `None` keeps the forward
    /// byte-identical to `state-int-semantics.v2`.
    pub hopfield: Option<LoweredHopfield>,
}

/// Range/overflow observations for the stateful integer evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateForwardStats {
    /// Dense-convention stats for the FFN blocks + head (matvec accumulators,
    /// scale products, down deltas, logits). `max_abs_residual` is on the
    /// Q19.5 grid.
    pub ffn: IntForwardStats,
    /// Max |in-projection accumulator| (i16 bound on device).
    pub max_abs_in_acc: u32,
    /// Max |m| = |scale_raw * in_acc| (exact state delta).
    pub max_abs_state_delta: u64,
    /// Max |state slot| after update (saturating i24 bound 2^23 - 1).
    pub max_abs_state: u32,
    /// State saturation events (expected 0 on real data).
    pub state_clamp_events: u64,
    /// Max |out-projection accumulator| over the i24 state (i32 on host,
    /// 4-byte accumulator on device).
    pub max_abs_out_acc: u64,
    /// Max |scale_raw * out_acc| (fits u64; the device splits the multiply).
    pub max_abs_out_scale_product: u64,
    /// Positions where the y activation saturated at +/-127.
    pub y_saturation_events: u64,
    /// i24 residual wrap events (expected 0).
    pub residual_i24_wrap_events: u64,
    /// Max |down accumulator| (only distinct from `ffn.max_abs_matvec_acc`
    /// when the down width is i24).
    pub max_abs_down_acc: u32,
}

impl StateForwardStats {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ffn: IntForwardStats::new(),
            max_abs_in_acc: 0,
            max_abs_state_delta: 0,
            max_abs_state: 0,
            state_clamp_events: 0,
            max_abs_out_acc: 0,
            max_abs_out_scale_product: 0,
            y_saturation_events: 0,
            residual_i24_wrap_events: 0,
            max_abs_down_acc: 0,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.ffn.merge(&other.ffn);
        self.max_abs_in_acc = self.max_abs_in_acc.max(other.max_abs_in_acc);
        self.max_abs_state_delta = self.max_abs_state_delta.max(other.max_abs_state_delta);
        self.max_abs_state = self.max_abs_state.max(other.max_abs_state);
        self.state_clamp_events += other.state_clamp_events;
        self.max_abs_out_acc = self.max_abs_out_acc.max(other.max_abs_out_acc);
        self.max_abs_out_scale_product = self
            .max_abs_out_scale_product
            .max(other.max_abs_out_scale_product);
        self.y_saturation_events += other.y_saturation_events;
        self.residual_i24_wrap_events += other.residual_i24_wrap_events;
        self.max_abs_down_acc = self.max_abs_down_acc.max(other.max_abs_down_acc);
    }
}

impl Default for StateForwardStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Full trace of one canonical stateful integer forward pass, including the
/// values the ROM gate compares byte-exactly. All vectors are sized by the
/// model topology.
#[derive(Debug, Clone)]
pub struct IntStateForwardTrace {
    /// State-block norm output on the u8 zp128 grid (`d_model`).
    pub state_norm_act: Vec<u8>,
    /// In-projection raw accumulators (i16, `state_slots`).
    pub state_in_acc: Vec<i16>,
    /// The state vector after this token's update (saturating i24 in i32).
    pub state_after: Vec<i32>,
    /// Out-projection raw accumulators (i32, `d_model`).
    pub state_out_acc: Vec<i32>,
    /// y on the u8 zp128 grid (`d_model`).
    pub y_act: Vec<u8>,
    /// Residual vector after each FFN block (i24 in i32, Q19.5).
    pub block_residuals: Vec<Vec<i32>>,
    /// Top-1 expert index selected by the fixed-point router at each MoE block,
    /// in block order. Empty for a dense (`n_experts == 1`) model. The ROM MoE
    /// gate compares its per-block `EXPERT_SEL` byte against this.
    pub selected_experts: Vec<usize>,
    /// Block-0 debug checkpoints (mirrored by the ROM's debug dumps).
    pub block0_norm_act: Vec<u8>,
    pub block0_up_acc: Vec<i16>,
    pub block0_gelu_act: Vec<u8>,
    /// Block-0 down accumulators (i16 range or i24 range per `down_width`).
    pub block0_down_acc: Vec<i32>,
    /// Final norm output on the activation grid (`[-127, 127]`).
    pub final_q: Vec<i16>,
    /// Tied-head integer logits (i24-range values held in i32). Under
    /// [`LogitPaging::SinglePage`] this is the full `vocab` vector (gate-compat,
    /// exactly as before). Under [`LogitPaging::Paged`] it holds ONLY the last
    /// resident page (`<= LOGIT_PAGE_IDS` ids) — the full `3 * vocab` vector is
    /// never materialized; use [`Self::logit_pages`] for per-page views.
    pub logits: Vec<i32>,
    /// One `Vec<i32>` per streamed logit page (`ceil(vocab / 85)` pages of
    /// `<= 85` ids each), in ascending id order. Under `SinglePage` this is a
    /// single page equal to [`Self::logits`]. The ROM gate peeks the WRAM logit
    /// page against `logit_pages.last()` under `Paged`.
    pub logit_pages: Vec<Vec<i32>>,
    /// Argmax id truncated to u8 (the charset/dense pipeline token id).
    pub argmax: u8,
    /// Full argmax id (lowest index wins ties). Distinct from [`Self::argmax`]
    /// only for wide-vocab (V > 256) subword MoE students. Fits u16 for every
    /// paged vocab (`<= LOGIT_PAGED_VOCAB_MAX < 2^16`).
    pub argmax_full: usize,
    /// Finalized running top-k heap (selection order: logit desc, id asc) over
    /// all pages, sized `min(k, vocab)` where `k = HEAP_K_MAX`. Under `Paged`
    /// the ROM's WRAM heap region must equal this. Under `SinglePage` it is the
    /// top-`HEAP_K_MAX` of the single page (still exact; unused by the legacy
    /// gate but cheap to fill).
    pub topk_heap: Vec<HeapEntry>,
    pub stats: StateForwardStats,
    /// Hopfield write/read activity (`None` for models without Hopfield
    /// memory). `block_residuals[b]` is the residual leaving slot `b`, i.e.
    /// after any Hopfield residual add placed after block `b`.
    pub hopfield: Option<HopfieldForwardTrace>,
}

/// One finalized top-k candidate from the paged head: `(logit, id)` in the
/// sampler's selection total order (logit descending, id ascending on ties).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapEntry {
    pub logit: i32,
    pub id: usize,
}

/// A running top-k selector over streamed logit pages. It folds one `(logit,
/// id)` at a time, retaining the `k` entries with the largest logits under the
/// EXACT total order the deployed sampler selects with (logit descending; on
/// equal logits the lower id ranks higher). [`Self::finalize`] returns them in
/// that selection order, byte-identical to `decode::sample_topk`'s pass-k scan
/// over the full logit vector.
///
/// The ROM mirrors this with an in-WRAM heap of `<= HEAP_K_MAX` entries; the
/// insertion order is irrelevant because the retained SET and its final order
/// are a pure function of the `(logit, id)` multiset and `k`.
#[derive(Debug, Clone)]
pub struct RunningTopK {
    k: usize,
    /// Retained entries, kept sorted ascending in selection order (worst first,
    /// best last) so eviction pops index 0.
    entries: Vec<HeapEntry>,
}

impl RunningTopK {
    /// A running top-k with capacity `k` (`k >= 1`; `k <= HEAP_K_MAX` on the
    /// deployed path, but the host helper accepts any `k`).
    #[must_use]
    pub fn new(k: usize) -> Self {
        assert!(k >= 1, "top-k needs k >= 1");
        Self {
            k,
            entries: Vec::with_capacity(k + 1),
        }
    }

    /// True when candidate `a` ranks strictly ABOVE candidate `b` in the
    /// sampler's selection total order: higher logit wins; on equal logits the
    /// lower id wins (the sampler's strict-`>` scan keeps the lowest index).
    fn ranks_above(a: HeapEntry, b: HeapEntry) -> bool {
        a.logit > b.logit || (a.logit == b.logit && a.id < b.id)
    }

    /// Offer one `(logit, id)` to the running top-k. Retains it iff it ranks
    /// above the current worst retained entry (or the set is not yet full).
    pub fn offer(&mut self, logit: i32, id: usize) {
        let cand = HeapEntry { logit, id };
        if self.entries.len() < self.k {
            self.insert_sorted(cand);
            return;
        }
        // `entries[0]` is the current worst. Replace iff the candidate ranks
        // above it (strictly; an equal candidate cannot beat a lower-id
        // incumbent, matching the sampler's lowest-index tiebreak).
        if Self::ranks_above(cand, self.entries[0]) {
            self.entries.remove(0);
            self.insert_sorted(cand);
        }
    }

    /// Insert keeping `entries` ascending in selection order (worst at 0, best
    /// last), so eviction pops index 0.
    fn insert_sorted(&mut self, cand: HeapEntry) {
        // First index whose incumbent ranks ABOVE `cand`: `cand` slots in just
        // before it, keeping the worst-first ordering.
        let pos = self
            .entries
            .iter()
            .position(|&e| Self::ranks_above(e, cand))
            .unwrap_or(self.entries.len());
        self.entries.insert(pos, cand);
    }

    /// The retained entries in selection order (best first): logit descending,
    /// id ascending on ties — exactly the order `decode::sample_topk` visits.
    #[must_use]
    pub fn finalize(&self) -> Vec<HeapEntry> {
        let mut out = self.entries.clone();
        out.reverse();
        out
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Norm+quant over `d_model` i24 Q19.5 residual lanes. Same canonical steps
/// as the dense `int_norm_quant`, widened: 7-byte sum-of-squares
/// accumulator, `mean = floor(ss / d_model)` (shift + odd-constant division
/// on device), 48-bit floor isqrt, u32 numerators in the rounded division.
pub fn int_norm_quant24(x: &[i32], stats: &mut IntForwardStats) -> Vec<i16> {
    let mut ss: u64 = 0;
    for &v in x {
        let a = u64::from(v.unsigned_abs());
        ss += a * a;
    }
    stats.max_norm_sumsq = stats.max_norm_sumsq.max(ss);
    let mean = ss / (x.len() as u64);
    debug_assert!(mean < 1 << 46, "i24 lanes bound the mean below 2^46");
    let r = u64::from(isqrt_u48(mean + 1));
    stats.min_norm_rms_raw = stats.min_norm_rms_raw.min(r as u32);
    let d = 8 * r;
    let d2 = 16 * r;
    let mut q = vec![0i16; x.len()];
    for (qv, &v) in q.iter_mut().zip(x.iter()) {
        let a = u64::from(v.unsigned_abs());
        let num = a * 254 + d;
        debug_assert!(num < 1 << 32, "division numerator fits u32 for i24 lanes");
        let q_abs = (num / d2).min(i64::from(QMAX) as u64) as i16;
        *qv = if v < 0 { -q_abs } else { q_abs };
    }
    q
}

/// Ternary matvec with u8 zero-point-128 activations and i24 (3-byte)
/// accumulators: the wide twin of `int_matvec` for fan-in past the i16
/// structural bound. The value is exact; the lowering guarantees it fits
/// i24 structurally.
pub(crate) fn int_matvec_i24(
    layer: &TernaryLayer,
    act: &[u8],
    out: &mut [i32],
    stats: &mut StateForwardStats,
) {
    debug_assert_eq!(act.len(), layer.cols());
    debug_assert_eq!(out.len(), layer.rows());
    for (row, out_v) in out.iter_mut().enumerate() {
        let mut acc: i64 = 0;
        for (w, u) in layer.row(row).iter().zip(act.iter()) {
            acc += i64::from(*w) * (i64::from(*u) - 128);
        }
        assert!(
            (-(1 << 23)..(1 << 23)).contains(&acc),
            "wide matvec accumulator {acc} escapes i24 (structurally impossible for fan-in <= 65536)"
        );
        stats.max_abs_down_acc = stats.max_abs_down_acc.max(acc.unsigned_abs() as u32);
        *out_v = acc as i32;
    }
}

/// Measurement instrument for the wide down-projection delta: a fixed-width
/// histogram of the **unclamped** delta magnitude `round_half_away(|m|/127)`
/// on the Q19.5 grid, recorded *before* any carrier clamp so carrier widths
/// are chosen from real data (bd-2vkqt). Purely observational: attaching a
/// probe never changes the canonical integer semantics.
#[derive(Debug, Clone)]
pub struct DownDeltaProbe {
    /// `counts[b]` counts deltas with `|d| in [32b, 32b + 31]` (1 real unit
    /// per bucket on the Q19.5 grid); the last bucket absorbs everything at
    /// or above `32 * (BUCKETS - 1)` (~16.7M raw, the u32/254 ceiling).
    counts: Vec<u64>,
    max: u64,
    total: u64,
}

impl DownDeltaProbe {
    /// Raw Q19.5 units per histogram bucket.
    pub const BUCKET_WIDTH: u64 = 32;
    const BUCKETS: usize = (1 << 19) + 1;

    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: vec![0; Self::BUCKETS],
            max: 0,
            total: 0,
        }
    }

    fn record(&mut self, d_abs: u64) {
        let bucket = usize::try_from(d_abs / Self::BUCKET_WIDTH)
            .unwrap_or(Self::BUCKETS - 1)
            .min(Self::BUCKETS - 1);
        self.counts[bucket] += 1;
        self.max = self.max.max(d_abs);
        self.total += 1;
    }

    pub fn merge(&mut self, other: &Self) {
        for (a, b) in self.counts.iter_mut().zip(other.counts.iter()) {
            *a += b;
        }
        self.max = self.max.max(other.max);
        self.total += other.total;
    }

    /// Exact maximum recorded |delta| (raw Q19.5).
    #[must_use]
    pub fn max_abs(&self) -> u64 {
        self.max
    }

    /// Number of recorded deltas.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Exact count of deltas with `|d| >= raw`. `raw` must be a multiple of
    /// [`Self::BUCKET_WIDTH`] so the count is bucket-exact.
    #[must_use]
    pub fn count_at_or_above(&self, raw: u64) -> u64 {
        assert_eq!(
            raw % Self::BUCKET_WIDTH,
            0,
            "threshold must be bucket-aligned"
        );
        let from = usize::try_from(raw / Self::BUCKET_WIDTH)
            .unwrap_or(Self::BUCKETS)
            .min(Self::BUCKETS);
        self.counts[from..].iter().sum()
    }

    /// Upper edge (raw Q19.5) of the bucket containing quantile `q` of the
    /// recorded magnitudes: at least a fraction `q` of deltas are <= the
    /// returned value (within one 32-raw bucket; the max is exact).
    #[must_use]
    pub fn quantile_upper_bound(&self, q: f64) -> u64 {
        assert!((0.0..=1.0).contains(&q), "quantile in [0, 1]");
        if self.total == 0 {
            return 0;
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
        let need = (q * self.total as f64).ceil() as u64;
        let mut cum = 0u64;
        for (bucket, &c) in self.counts.iter().enumerate() {
            cum += c;
            if cum >= need {
                let edge = (bucket as u64 + 1) * Self::BUCKET_WIDTH - 1;
                return edge.min(self.max);
            }
        }
        self.max
    }
}

impl Default for DownDeltaProbe {
    fn default() -> Self {
        Self::new()
    }
}

/// Wide down epilogue (state-int-semantics.v2): exact Q19.5 delta
/// `sign(m) * ((|m|*2 + 127) div 254)` with `m = scale_raw * acc`, carried
/// in a signed i24 with **no clamp** — the lowering proves the structural
/// per-row bound fits [`DOWN_DELTA_WIDE_BOUND`] (and therefore the u32
/// division numerator), so the assert is unreachable for lowered models.
pub(crate) fn int_down_delta_i24(
    acc: i32,
    scale_raw: u16,
    stats: &mut IntForwardStats,
    probe: Option<&mut DownDeltaProbe>,
) -> i32 {
    let m = i64::from(scale_raw) * i64::from(acc);
    stats.max_abs_scale_product = stats.max_abs_scale_product.max(m.unsigned_abs());
    let num = m.unsigned_abs() * 2 + 127;
    let d_abs = num / 254;
    if let Some(p) = probe {
        p.record(d_abs);
    }
    assert!(
        d_abs <= DOWN_DELTA_WIDE_BOUND,
        "wide down delta {d_abs} escapes the i24 carrier (the lowering's structural \
         per-row bound proves this cannot happen for lowered models)"
    );
    stats.max_abs_down_delta = stats.max_abs_down_delta.max(d_abs);
    if m < 0 { -(d_abs as i32) } else { d_abs as i32 }
}

/// Wrap a residual add result to the i24 range (mod 2^24, sign-extended),
/// mirroring the device's 3-byte adds.
fn wrap_i24(v: i32) -> i32 {
    (v << 8) >> 8
}

impl IntStateLoweredModel {
    pub fn lower(ck: &StateCheckpoint) -> Result<Self, StateModelError> {
        let t = ck.topology();
        // Embedding on the Q19.5 residual grid (round-ties-even in f64).
        let mut emb_resid = Vec::with_capacity(t.vocab * t.d_model);
        let mut max_abs = 0.0f32;
        for id in 0..t.vocab {
            for &v in ck.embedding_row_at(id) {
                max_abs = max_abs.max(v.abs());
                let q = rte_i64(f64::from(v) * f64::from(STATE_RESID_ONE))
                    .clamp(i64::from(RESID_I24_MIN), i64::from(RESID_I24_MAX));
                emb_resid.push(q as i32);
            }
        }

        // Head i8 (per-tensor symmetric).
        let head_step = max_abs / QMAX as f32;
        let mut head_i8 = Vec::with_capacity(t.vocab * t.d_model);
        for id in 0..t.vocab {
            for &v in ck.embedding_row_at(id) {
                let q = rte_i64(f64::from(v) * f64::from(QMAX) / f64::from(max_abs))
                    .clamp(-i64::from(QMAX), i64::from(QMAX));
                head_i8.push(q as i8);
            }
        }

        // y residual LUT on the Q19.5 grid.
        let mut y_resid_lut = [0i16; 255];
        for (idx, entry) in y_resid_lut.iter_mut().enumerate() {
            let p = idx as i64 - i64::from(QMAX);
            let raw = rte_i64(
                p as f64 * f64::from(STATE_RESID_ONE) * f64::from(ACT_RANGE) / f64::from(QMAX),
            );
            *entry = i16::try_from(raw).expect("|p * 256 / 127| <= 256 fits i16");
        }

        let decay_u8 = ck
            .decay_raw
            .iter()
            .enumerate()
            .map(|(slot, &raw)| {
                u8::try_from(raw).map_err(|_| StateModelError::DecayRawTooWide { slot, raw })
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Width plan: the state in-projection must stay i16 (the device
        // state update reads i16 accumulators)...
        for row in 0..ck.state_in.rows() {
            let (lo, hi) = row_acc_bounds(ck.state_in.row(row));
            if lo < -32768 || hi > 32767 {
                return Err(StateModelError::StateInAccTooWide {
                    row,
                    bound: lo.abs().max(hi),
                });
            }
        }
        // ...and the down projection widens to i24 when any row of any
        // EXPERT's down of any block structurally requires it (uniform device
        // buffer format). A dense block contributes exactly one up/down pair.
        let down_needs_i24 = ck
            .blocks()
            .iter()
            .flat_map(BlockFfn::ffn_pairs)
            .any(|(_, down)| layer_needs_i24(down));
        let down_width = if down_needs_i24 {
            AccWidth::I24
        } else {
            AccWidth::I16
        };
        let mut down_acc_structural_bound: i64 = 0;
        let mut down_delta_structural_bound: u64 = 0;
        for (block, b) in ck.blocks().iter().enumerate() {
            for (up, down) in b.ffn_pairs() {
                // Up projections have fan-in d_model <= 255: always i16 (the
                // structural bound 128 * 255 = 32640 fits).
                debug_assert!(!layer_needs_i24(up), "up fan-in <= 255 always fits i16");
                for row in 0..down.rows() {
                    let (lo, hi) = row_acc_bounds(down.row(row));
                    let bound = lo.abs().max(hi);
                    down_acc_structural_bound = down_acc_structural_bound.max(bound);
                    let scale = i64::from(down.scale_raw(row));
                    let delta_bound = ((2 * scale * bound + 127) / 254).unsigned_abs();
                    down_delta_structural_bound = down_delta_structural_bound.max(delta_bound);
                    if down_width == AccWidth::I24 {
                        if 2 * scale * bound + 127 >= 1 << 32 {
                            return Err(StateModelError::DownEpilogueOverflow {
                                block,
                                row,
                                scale_raw: down.scale_raw(row),
                                acc_bound: bound,
                            });
                        }
                        // v2 wide path: the delta is carried exactly in a signed
                        // i24 with no clamp, so the structural bound must fit.
                        if delta_bound > DOWN_DELTA_WIDE_BOUND {
                            return Err(StateModelError::DownDeltaEscapesI24 {
                                block,
                                row,
                                scale_raw: down.scale_raw(row),
                                acc_bound: bound,
                                delta_bound,
                            });
                        }
                    }
                }
            }
        }

        // Lower each block. `blocks` keeps the dense ROM-facing view (dense
        // pair, or expert 0 for a MoE block); `block_ffns` carries the full
        // dispatch the host forward routes over.
        let mut blocks = Vec::with_capacity(t.n_blocks);
        let mut block_ffns = Vec::with_capacity(t.n_blocks);
        for block in ck.blocks() {
            match block {
                BlockFfn::Dense { up, down } => {
                    let up = LoweredLayer::new(up);
                    let down = LoweredLayer::new(down);
                    blocks.push((up.clone(), down.clone()));
                    block_ffns.push(LoweredBlockFfn::Dense { up, down });
                }
                BlockFfn::Moe { router, experts } => {
                    let lowered_experts: Vec<(LoweredLayer, LoweredLayer)> = experts
                        .iter()
                        .map(|(up, down)| (LoweredLayer::new(up), LoweredLayer::new(down)))
                        .collect();
                    let lowered_router = match router {
                        StateMoeRouter::Rank2(r) => {
                            // Build the deployed purely-integer router (router-fx.v1)
                            // once at lowering time; the structural width proofs fail
                            // loud here rather than clamp in the forward.
                            let fixed = FixedRouter::lower(r, block_ffns.len())?;
                            LoweredMoeRouter::Rank2 {
                                reference: r.clone(),
                                fixed,
                            }
                        }
                        StateMoeRouter::TernaryNorm(r) => LoweredMoeRouter::TernaryNorm(r.clone()),
                    };
                    // Dense ROM-facing placeholder: expert 0 (the MoE ROM
                    // builder uses `block_ffns`, deploy step 4).
                    blocks.push(lowered_experts[0].clone());
                    block_ffns.push(LoweredBlockFfn::Moe {
                        router: lowered_router,
                        experts: lowered_experts,
                    });
                }
            }
        }

        Ok(Self {
            topology: t,
            emb_resid,
            head_i8,
            head_step,
            gelu_lut: crate::model_ref::build_gelu_lut(),
            y_resid_lut,
            state_in: LoweredLayer::new(&ck.state_in),
            state_out: ck.state_out.clone(),
            decay_u8,
            blocks,
            block_ffns,
            down_width,
            down_acc_structural_bound,
            down_delta_structural_bound,
            hopfield: ck
                .hopfield()
                .map(|h| LoweredHopfield::lower(h, &t))
                .transpose()?,
        })
    }

    #[must_use]
    pub fn emb_resid_row(&self, id: u8) -> &[i32] {
        self.emb_resid_row_at(usize::from(id))
    }

    /// Embedding-residual row for a full `usize` token id (V=1024 subword
    /// students exceed the u8 charset id space).
    #[must_use]
    pub fn emb_resid_row_at(&self, id: usize) -> &[i32] {
        assert!(id < self.topology.vocab, "embedding id {id} out of range");
        let start = id * self.topology.d_model;
        &self.emb_resid[start..start + self.topology.d_model]
    }

    #[must_use]
    pub fn head_i8_row(&self, id: u8) -> &[i8] {
        self.head_i8_row_at(usize::from(id))
    }

    /// Tied-head row for a full `usize` token id.
    #[must_use]
    pub fn head_i8_row_at(&self, id: usize) -> &[i8] {
        assert!(id < self.topology.vocab, "head id {id} out of range");
        let start = id * self.topology.d_model;
        &self.head_i8[start..start + self.topology.d_model]
    }

    /// Real value represented by one integer logit unit.
    #[must_use]
    pub fn logit_dequant_step(&self) -> f64 {
        f64::from(ACT_RANGE) / f64::from(QMAX) * f64::from(self.head_step)
    }

    /// Truthful router kind name: `"none"`, `"rank2_fp32"`, or `"ternary_norm"`.
    #[must_use]
    pub fn router_kind_name(&self) -> &'static str {
        if !self.topology.is_moe() {
            return "none";
        }
        match self.block_ffns.first() {
            Some(LoweredBlockFfn::Moe { router, .. }) => router.kind_name(),
            _ => "none",
        }
    }

    /// Fresh zero state sized for this model.
    #[must_use]
    pub fn zero_state(&self) -> Vec<i32> {
        vec![0i32; self.topology.state_slots]
    }

    /// The canonical integer forward pass for one token. `state` is the
    /// persistent recurrence vector (`state_slots` long, zeroed at stream
    /// start), updated in place exactly as the ROM updates its WRAM copy.
    #[must_use]
    pub fn forward(&self, prev: u8, state: &mut [i32]) -> IntStateForwardTrace {
        self.forward_probed(prev, state, None)
    }

    /// [`Self::forward`] for a full `usize` token id (V > 256 subword MoE
    /// students). For `prev < 256` this is byte-identical to `forward`.
    #[must_use]
    pub fn forward_at(&self, prev: usize, state: &mut [i32]) -> IntStateForwardTrace {
        self.forward_at_probed(prev, state, None)
    }

    /// [`Self::forward`] with an optional [`DownDeltaProbe`] observing the
    /// unclamped down-projection delta magnitudes. The returned trace and the
    /// state update are byte-identical to `forward`'s regardless of the
    /// probe: probes only record, never steer.
    #[must_use]
    pub fn forward_probed(
        &self,
        prev: u8,
        state: &mut [i32],
        probe: Option<&mut DownDeltaProbe>,
    ) -> IntStateForwardTrace {
        self.forward_at_probed(usize::from(prev), state, probe)
    }

    /// Core forward over a full `usize` token id. See [`Self::forward_probed`].
    #[must_use]
    pub fn forward_at_probed(
        &self,
        prev: usize,
        state: &mut [i32],
        probe: Option<&mut DownDeltaProbe>,
    ) -> IntStateForwardTrace {
        self.forward_at_core(prev, state, None, probe, None)
    }

    /// [`Self::forward_at`] that additionally records, for each MoE block, the
    /// `(block_idx, pre-block raw i24 Q19.5 residual)` the router routes on.
    /// The trace and state update are byte-identical to `forward_at`; the audit
    /// only observes. Used by the fixed-point router parity gate to compare the
    /// deployed `FixedRouter` against the f32 `LowRankRouter` reference on the
    /// exact residual the forward routes on, at every block, every position.
    #[must_use]
    pub fn forward_at_route_audit(
        &self,
        prev: usize,
        state: &mut [i32],
        route_audit: &mut Vec<(usize, Vec<i32>)>,
    ) -> IntStateForwardTrace {
        self.forward_at_core(prev, state, None, None, Some(route_audit))
    }

    /// Fresh empty Hopfield ring for this model (`None` without Hopfield memory).
    #[must_use]
    pub fn new_hopfield_state(&self) -> Option<HopfieldRingState> {
        self.hopfield.as_ref().map(LoweredHopfield::new_state)
    }

    /// One canonical integer token step carrying both the recurrent `state`
    /// and the optional Hopfield ring (`Some` iff the model has Hopfield
    /// memory). For models without Hopfield memory, `step(prev, state, None)`
    /// is byte-identical to [`Self::forward_at`].
    #[must_use]
    pub fn step(
        &self,
        prev: usize,
        state: &mut [i32],
        hopfield: Option<&mut HopfieldRingState>,
    ) -> IntStateForwardTrace {
        self.forward_at_core(prev, state, hopfield, None, None)
    }

    /// [`Self::step`] with the optional down-delta probe and route audit.
    #[must_use]
    pub fn step_instrumented(
        &self,
        prev: usize,
        state: &mut [i32],
        hopfield: Option<&mut HopfieldRingState>,
        probe: Option<&mut DownDeltaProbe>,
        route_audit: Option<&mut Vec<(usize, Vec<i32>)>>,
    ) -> IntStateForwardTrace {
        self.forward_at_core(prev, state, hopfield, probe, route_audit)
    }

    /// Run [`Self::step`] over `tokens` in order, carrying `state` and the
    /// optional Hopfield ring; returns the last token's trace (`None` for an
    /// empty prompt).
    pub fn prefill(
        &self,
        tokens: &[usize],
        state: &mut [i32],
        mut hopfield: Option<&mut HopfieldRingState>,
    ) -> Option<IntStateForwardTrace> {
        let mut last = None;
        for &tok in tokens {
            last = Some(self.step(tok, state, hopfield.as_deref_mut()));
        }
        last
    }

    #[allow(clippy::type_complexity)]
    fn forward_at_core(
        &self,
        prev: usize,
        state: &mut [i32],
        mut hopfield: Option<&mut HopfieldRingState>,
        mut probe: Option<&mut DownDeltaProbe>,
        mut route_audit: Option<&mut Vec<(usize, Vec<i32>)>>,
    ) -> IntStateForwardTrace {
        let t = self.topology;
        assert_eq!(state.len(), t.state_slots, "state width");
        match (&self.hopfield, hopfield.as_deref()) {
            (Some(h), Some(ring)) => ring.assert_geometry(h.geometry),
            (Some(_), None) => panic!(
                "model carries a Hopfield memory: call IntStateLoweredModel::step with a \
                 HopfieldRingState (see new_hopfield_state)"
            ),
            (None, Some(_)) => panic!("Hopfield ring passed to a model without Hopfield memory"),
            (None, None) => {}
        }
        let mut hop_trace = self
            .hopfield
            .as_ref()
            .map(|_| HopfieldForwardTrace::default());
        let mut stats = StateForwardStats::new();

        let mut x = self.emb_resid_row_at(prev).to_vec();

        // --- state block ---
        let q = int_norm_quant24(&x, &mut stats.ffn);
        let mut state_norm_act = vec![0u8; t.d_model];
        for (a, qv) in state_norm_act.iter_mut().zip(q.iter()) {
            *a = (qv + 128) as u8;
        }
        let mut in_acc = vec![0i16; t.state_slots];
        int_matvec(
            &self.state_in.layer,
            &self.state_in.biases,
            &state_norm_act,
            &mut in_acc,
            &mut stats.ffn,
        );
        for &acc in &in_acc {
            stats.max_abs_in_acc = stats.max_abs_in_acc.max(i32::from(acc).unsigned_abs());
        }

        // decayed state update with exact integer delta
        for (slot, h) in state.iter_mut().enumerate() {
            let decayed_abs =
                (u64::from(h.unsigned_abs()) * u64::from(self.decay_u8[slot]) + 128) >> 8;
            let decayed = if *h < 0 {
                -(decayed_abs as i64)
            } else {
                decayed_abs as i64
            };
            let m = i64::from(self.state_in.layer.scale_raw(slot)) * i64::from(in_acc[slot]);
            stats.max_abs_state_delta = stats.max_abs_state_delta.max(m.unsigned_abs());
            let mut next = decayed + m;
            if next.unsigned_abs() > STATE_CLAMP as u64 {
                stats.state_clamp_events += 1;
                next = next.signum() * i64::from(STATE_CLAMP);
            }
            *h = next as i32;
            stats.max_abs_state = stats.max_abs_state.max(h.unsigned_abs());
        }
        let state_after = state.to_vec();

        // out projection over the i24 state, y quantized to the act grid
        let mut out_acc = vec![0i32; t.d_model];
        let mut y_act = vec![0u8; t.d_model];
        for row in 0..t.d_model {
            let mut acc: i64 = 0;
            for (w, h) in self.state_out.row(row).iter().zip(state.iter()) {
                acc += i64::from(*w) * i64::from(*h);
            }
            debug_assert!(
                acc.unsigned_abs() < 1 << 31,
                "out-projection accumulator fits i32 (structural bound slots * 2^23)"
            );
            stats.max_abs_out_acc = stats.max_abs_out_acc.max(acc.unsigned_abs());
            out_acc[row] = acc as i32;
            let m = i64::from(self.state_out.scale_raw(row)) * acc;
            stats.max_abs_out_scale_product = stats.max_abs_out_scale_product.max(m.unsigned_abs());
            let p_abs = ((m.unsigned_abs() + 32768) >> 16).min(i64::from(QMAX) as u64) as i32;
            if p_abs == i32::from(QMAX as u8) && (m.unsigned_abs() + 32768) >> 16 > QMAX as u64 {
                stats.y_saturation_events += 1;
            }
            let p = if m < 0 { -p_abs } else { p_abs };
            y_act[row] = (p + 128) as u8;
            let delta = i32::from(self.y_resid_lut[(p + i32::from(QMAX as u8)) as usize]);
            let wide = x[row] + delta;
            let wrapped = wrap_i24(wide);
            if wrapped != wide {
                stats.residual_i24_wrap_events += 1;
            }
            x[row] = wrapped;
            stats.ffn.max_abs_residual = stats.ffn.max_abs_residual.max(x[row].unsigned_abs());
        }

        // --- FFN blocks (dense conventions on the widened residual) ---
        let mut block_residuals: Vec<Vec<i32>> = Vec::with_capacity(t.n_blocks);
        let mut selected_experts: Vec<usize> = Vec::new();
        let mut block0_norm_act = vec![0u8; t.d_model];
        let mut block0_up_acc = vec![0i16; t.d_ff];
        let mut block0_gelu_act = vec![0u8; t.d_ff];
        let mut block0_down_acc = vec![0i32; t.d_model];
        let mut act = vec![0u8; t.d_ff];
        let mut up_acc = vec![0i16; t.d_ff];
        let mut down_acc16 = vec![0i16; t.d_model];
        let mut down_acc24 = vec![0i32; t.d_model];
        for (block_idx, block) in self.block_ffns.iter().enumerate() {
            // Compute the block's exact pre-norm Int8 activation ONCE:
            // `ternary_norm` routes directly on `q_i = act_i - 128`, and every
            // block feeds `act` into its selected up projection.
            let q = int_norm_quant24(&x, &mut stats.ffn);
            for (a, qv) in act.iter_mut().zip(q.iter()) {
                *a = (qv + 128) as u8;
            }
            if block_idx == 0 {
                block0_norm_act.copy_from_slice(&act[..t.d_model]);
            }
            // Select the block's up/down pair. Dense blocks use their single
            // pair. MoE `Rank2` routes on the raw i24 pre-norm residual `x`;
            // MoE `TernaryNorm` routes on the exact pre-norm `q` above.
            let (up, down) = match block {
                LoweredBlockFfn::Dense { up, down } => (up, down),
                LoweredBlockFfn::Moe { router, experts } => {
                    if let Some(sink) = route_audit.as_deref_mut() {
                        sink.push((block_idx, x.clone()));
                    }
                    let e = match router {
                        LoweredMoeRouter::Rank2 { fixed, .. } => fixed.route(&x),
                        LoweredMoeRouter::TernaryNorm(r) => r.route_q(&q),
                    };
                    selected_experts.push(e);
                    let (u, d) = &experts[e];
                    (u, d)
                }
            };

            int_matvec(
                &up.layer,
                &up.biases,
                &act[..t.d_model],
                &mut up_acc[..t.d_ff],
                &mut stats.ffn,
            );
            if block_idx == 0 {
                block0_up_acc.copy_from_slice(&up_acc[..t.d_ff]);
            }

            for row in 0..t.d_ff {
                let p = int_scale_to_grid(up_acc[row], up.layer.scale_raw(row), &mut stats.ffn);
                act[row] = self.gelu_lut[(p + QMAX) as usize];
            }
            if block_idx == 0 {
                block0_gelu_act.copy_from_slice(&act[..t.d_ff]);
            }

            match self.down_width {
                AccWidth::I16 => {
                    int_matvec(
                        &down.layer,
                        &down.biases,
                        &act[..t.d_ff],
                        &mut down_acc16[..t.d_model],
                        &mut stats.ffn,
                    );
                    for (wide, narrow) in down_acc24.iter_mut().zip(down_acc16.iter()) {
                        *wide = i32::from(*narrow);
                    }
                }
                AccWidth::I24 => {
                    int_matvec_i24(&down.layer, &act[..t.d_ff], &mut down_acc24, &mut stats);
                }
            }
            if block_idx == 0 {
                block0_down_acc.copy_from_slice(&down_acc24);
            }

            for row in 0..t.d_model {
                let d_raw = match self.down_width {
                    AccWidth::I16 => {
                        int_down_delta(down_acc16[row], down.layer.scale_raw(row), &mut stats.ffn)
                    }
                    AccWidth::I24 => int_down_delta_i24(
                        down_acc24[row],
                        down.layer.scale_raw(row),
                        &mut stats.ffn,
                        probe.as_deref_mut(),
                    ),
                };
                let wide = x[row] + d_raw;
                let wrapped = wrap_i24(wide);
                if wrapped != wide {
                    stats.residual_i24_wrap_events += 1;
                }
                x[row] = wrapped;
                stats.ffn.max_abs_residual = stats.ffn.max_abs_residual.max(x[row].unsigned_abs());
            }
            if let (Some(hf), Some(ring), Some(ht)) = (
                self.hopfield.as_ref(),
                hopfield.as_deref_mut(),
                hop_trace.as_mut(),
            ) {
                self.hopfield_slot(hf, block_idx, ring, &mut x, &mut stats, ht);
            }
            block_residuals.push(x.clone());
        }

        // --- final norm + paged head ---
        // Stream the tied head in pages of <= LOGIT_PAGE_IDS ids. Each page
        // accumulates its i32 dots into one reused page buffer, then folds into
        // (a) a running top-1 argmax (strict `>`, lowest id wins ties ACROSS
        // pages, ascending id order) and (b) a RunningTopK heap whose total
        // order matches decode::sample_topk selection exactly. Under
        // SinglePage there is exactly one page and the full logits vector is
        // produced (n_pages == 1, gate-compat). Under Paged the full 3*vocab
        // vector is never materialized.
        let final_q = int_norm_quant24(&x, &mut stats.ffn);
        let n_pages = t.vocab.div_ceil(LOGIT_PAGE_IDS).max(1);
        let mut logit_pages: Vec<Vec<i32>> = Vec::with_capacity(n_pages);
        let mut last_page: Vec<i32> = Vec::new();
        let mut argmax_full = 0usize;
        let mut best: i32 = i32::MIN;
        let mut seen_any = false;
        let mut heap = RunningTopK::new(HEAP_K_MAX.min(t.vocab.max(1)));
        let mut page_buf: Vec<i32> = Vec::with_capacity(LOGIT_PAGE_IDS);
        for page in 0..n_pages {
            let lo = page * LOGIT_PAGE_IDS;
            let hi = ((page + 1) * LOGIT_PAGE_IDS).min(t.vocab);
            page_buf.clear();
            for id in lo..hi {
                let row = self.head_i8_row_at(id);
                let mut acc32: i32 = 0;
                for (qv, ev) in final_q.iter().zip(row.iter()) {
                    acc32 += i32::from(*qv) * i32::from(*ev);
                }
                stats.ffn.max_abs_logit = stats.ffn.max_abs_logit.max(acc32.unsigned_abs());
                page_buf.push(acc32);
                // running top-1 (strict `>`; ascending id order keeps the
                // lowest index on ties, across pages)
                if !seen_any || acc32 > best {
                    best = acc32;
                    argmax_full = id;
                    seen_any = true;
                }
                heap.offer(acc32, id);
            }
            last_page = page_buf.clone();
            logit_pages.push(page_buf.clone());
        }
        let topk_heap = heap.finalize();
        // `logits` stays the full vector under SinglePage (byte-compat with
        // every existing gate); under Paged it is only the last resident page.
        let logits = match t.logit_paging {
            LogitPaging::SinglePage => logit_pages.iter().flatten().copied().collect(),
            LogitPaging::Paged => last_page,
        };
        // `argmax` keeps the u8 charset id for the dense/charset pipeline;
        // `argmax_full` carries the true id for wide-vocab (subword) models.
        let argmax = argmax_full as u8;

        IntStateForwardTrace {
            state_norm_act,
            state_in_acc: in_acc,
            state_after,
            state_out_acc: out_acc,
            y_act,
            block_residuals,
            selected_experts,
            block0_norm_act,
            block0_up_acc,
            block0_gelu_act,
            block0_down_acc,
            final_q,
            logits,
            logit_pages,
            argmax,
            argmax_full,
            topk_heap,
            stats,
            hopfield: hop_trace,
        }
    }

    /// The Hopfield slot after FFN block `block`: one shared Int8 norm of the
    /// post-FFN residual, then the write (if `block == write_after_block`),
    /// then the read (if a reader sits here) on the SAME `q` — so the
    /// writer's own head sees the token just written at age 0 — and finally
    /// the read's residual add through the y residual LUT.
    fn hopfield_slot(
        &self,
        hf: &LoweredHopfield,
        block: usize,
        ring: &mut HopfieldRingState,
        x: &mut [i32],
        stats: &mut StateForwardStats,
        trace: &mut HopfieldForwardTrace,
    ) {
        if !hf.is_active_after(block) {
            return;
        }
        let q = int_norm_quant24(x, &mut stats.ffn);
        if block == hf.write_after_block {
            trace.write = Some(hf.write(ring, &q));
        }
        if let Some(reader) = hf.reader_at(block) {
            let x_before = x.to_vec();
            let (q_bits, retrieval, o_dot, y_act) = hf.read(reader, ring, &q);
            for (xv, &p) in x.iter_mut().zip(y_act.iter()) {
                let delta = i32::from(self.y_resid_lut[(i32::from(p) + QMAX) as usize]);
                let wide = *xv + delta;
                let wrapped = wrap_i24(wide);
                if wrapped != wide {
                    stats.residual_i24_wrap_events += 1;
                    trace.residual_i24_wrap_events += 1;
                }
                *xv = wrapped;
                stats.ffn.max_abs_residual = stats.ffn.max_abs_residual.max(xv.unsigned_abs());
            }
            trace.reads.push(HopfieldReadTrace {
                after_block: block,
                q: q.clone(),
                q_bits,
                valid_len: ring.valid_len,
                retrieval,
                o_dot,
                y_act,
                x_before,
                x_after: x.to_vec(),
            });
        }
    }
}

// ---------------------------------------------------------------------------
// deterministic synthetic checkpoint (tests / smoke)
// ---------------------------------------------------------------------------

/// Deterministic synthetic stateful checkpoint at an arbitrary topology.
/// Mirrors the real export's weight statistics (ternary with ~30% zeros,
/// scale raws 4..84, MT4 decay bands) so device range behavior is
/// representative; used by the d192 readiness gates.
#[must_use]
pub fn synthetic_state_checkpoint_with(topology: StateTopology, seed: u64) -> StateCheckpoint {
    let mut state = seed ^ 0x5bd1_e995_9e37_79b9;
    let mut next = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let embedding: Vec<f32> = (0..topology.vocab * topology.d_model)
        .map(|_| {
            let unit = (next() >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * 3.0
        })
        .collect();

    let mut layer = |rows: usize, cols: usize| {
        let weights: Vec<i8> = (0..rows * cols)
            .map(|_| match next() % 10 {
                0..=2 => 0i8,
                n if n < 7 => 1,
                _ => -1,
            })
            .collect();
        let scales: Vec<u16> = (0..rows).map(|_| (next() % 80 + 4) as u16).collect();
        TernaryLayer::new(rows, cols, weights, scales).expect("synthetic layer is valid")
    };

    let state_in = layer(topology.state_slots, topology.d_model);
    let state_out = layer(topology.d_model, topology.state_slots);
    // MT4 band layout: 4 equal contiguous bands.
    let band = (topology.state_slots / 4).max(1);
    let decay_raw: Vec<u16> = (0..topology.state_slots)
        .map(|slot| [128u16, 192, 224, 240][(slot / band).min(3)])
        .collect();
    let blocks = (0..topology.n_blocks)
        .map(|_| BlockWeights {
            up: layer(topology.d_ff, topology.d_model),
            down: layer(topology.d_model, topology.d_ff),
        })
        .collect();
    StateCheckpoint::new(topology, embedding, state_in, state_out, decay_raw, blocks)
        .expect("synthetic state checkpoint is valid")
}

/// Deterministic synthetic arm-B-topology checkpoint (legacy tests).
#[must_use]
pub fn synthetic_state_checkpoint(seed: u64) -> StateCheckpoint {
    synthetic_state_checkpoint_with(StateTopology::ARM_B, seed)
}

/// Deterministic synthetic **MoE** checkpoint at a MoE topology
/// (`n_experts >= 1`). Reuses the dense synthetic for the shared non-FFN
/// tensors (embedding/state/decay) so the non-FFN path matches the dense
/// checkpoint exactly, then draws a low-rank router and `n_experts` distinct
/// per-(block, expert) up/down pairs. Used by the deploy-step-4 MoE ROM gate.
///
/// # Panics
/// Panics if the constructed checkpoint fails validation (never for a valid
/// MoE topology).
#[must_use]
pub fn synthetic_moe_state_checkpoint(topology: StateTopology, seed: u64) -> StateCheckpoint {
    assert!(topology.n_experts >= 1, "MoE topology needs >= 1 expert");
    let dense_topo = StateTopology {
        n_experts: 1,
        ..topology
    };
    let dense = synthetic_state_checkpoint_with(dense_topo, seed);
    let embedding: Vec<f32> = (0..topology.vocab)
        .flat_map(|id| dense.embedding_row_at(id).to_vec())
        .collect();

    let mut rng = seed ^ 0xa5a5_5a5a_1234_9876;
    let mut next = move || {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut unit = move || (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;

    let rank = 2usize;
    let mut blocks = Vec::with_capacity(topology.n_blocks);
    for bi in 0..topology.n_blocks {
        let router = LowRankRouter::new(
            rank,
            topology.d_model,
            topology.n_experts,
            (0..rank * topology.d_model).map(|_| unit()).collect(),
            (0..rank).map(|_| unit()).collect(),
            (0..topology.n_experts * rank).map(|_| unit()).collect(),
            (0..topology.n_experts).map(|_| unit()).collect(),
        )
        .expect("router valid");
        let experts: Vec<(TernaryLayer, TernaryLayer)> = (0..topology.n_experts)
            .map(|ei| {
                let ck = synthetic_state_checkpoint_with(
                    dense_topo,
                    seed ^ ((bi as u64) << 32) ^ ((ei as u64 + 1) << 8),
                );
                let (u, d) = ck.blocks()[0].as_dense().expect("synthetic block is dense");
                (u.clone(), d.clone())
            })
            .collect();
        blocks.push(BlockFfn::Moe {
            router: StateMoeRouter::Rank2(router),
            experts,
        });
    }
    StateCheckpoint::new_moe(
        topology,
        embedding,
        dense.state_in.clone(),
        dense.state_out.clone(),
        dense.decay_raw().to_vec(),
        blocks,
    )
    .expect("synthetic MoE checkpoint is valid")
}

/// Deterministic synthetic **ternary_norm MoE** checkpoint at a MoE topology
/// (`n_experts >= 1`). Reuses the dense synthetic for embedding/state/decay,
/// draws distinct per-(block, expert) up/down pairs, and assigns a deterministic
/// `{-1, 0, +1}` `[n_experts, d_model]` router matrix per block.
///
/// # Panics
/// Panics if the constructed checkpoint fails validation.
#[must_use]
pub fn synthetic_ternary_norm_moe_state_checkpoint(
    topology: StateTopology,
    seed: u64,
) -> StateCheckpoint {
    assert!(topology.n_experts >= 1, "MoE topology needs >= 1 expert");
    let dense_topo = StateTopology {
        n_experts: 1,
        ..topology
    };
    let dense = synthetic_state_checkpoint_with(dense_topo, seed);
    let embedding: Vec<f32> = (0..topology.vocab)
        .flat_map(|id| dense.embedding_row_at(id).to_vec())
        .collect();

    let mut rng = seed ^ 0x51a7_c0de_f00d_beef;
    let mut next = move || {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let mut blocks = Vec::with_capacity(topology.n_blocks);
    for bi in 0..topology.n_blocks {
        let w_tern: Vec<i8> = (0..topology.n_experts * topology.d_model)
            .map(|_| match next() % 3 {
                0 => -1i8,
                1 => 0i8,
                _ => 1i8,
            })
            .collect();
        let router = TernaryNormRouter::new(topology.d_model, topology.n_experts, w_tern)
            .expect("synthetic ternary_norm router valid");
        let experts: Vec<(TernaryLayer, TernaryLayer)> = (0..topology.n_experts)
            .map(|ei| {
                let ck = synthetic_state_checkpoint_with(
                    dense_topo,
                    seed ^ ((bi as u64) << 32) ^ ((ei as u64 + 1) << 8),
                );
                let (u, d) = ck.blocks()[0].as_dense().expect("synthetic block is dense");
                (u.clone(), d.clone())
            })
            .collect();
        blocks.push(BlockFfn::Moe {
            router: StateMoeRouter::TernaryNorm(router),
            experts,
        });
    }
    StateCheckpoint::new_moe(
        topology,
        embedding,
        dense.state_in.clone(),
        dense.state_out.clone(),
        dense.decay_raw().to_vec(),
        blocks,
    )
    .expect("synthetic ternary_norm MoE checkpoint is valid")
}

/// Deterministic synthetic Hopfield memory for a `d_model`-wide model:
/// ~30%-zero ternary `w_k`/`w_q`, scaled `w_v`/`w_o`, per-head score
/// multipliers in `4..=27`, and a split-head recency bias (head 0 all zero,
/// head 1 ALiBi-like `-(age / 2)` floor-clamped to i8, remaining heads
/// pseudo-random in `-32..=31`). The exp LUT is [`hopfield_exp_lut`].
///
/// # Panics
/// Panics if `geometry` is invalid.
#[must_use]
pub fn synthetic_hopfield_checkpoint(
    d_model: usize,
    geometry: HopfieldGeometry,
    write_after_block: usize,
    read_after_blocks: &[usize],
    seed: u64,
) -> HopfieldCheckpoint {
    geometry
        .validate()
        .expect("synthetic Hopfield geometry is valid");
    let mut rng = seed ^ 0x40bf_1e1d_c0ff_ee11;
    let mut next = move || {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut trits = |n: usize| -> Vec<i8> {
        (0..n)
            .map(|_| match next() % 10 {
                0..=2 => 0i8,
                k if k < 7 => 1,
                _ => -1,
            })
            .collect()
    };
    let w_k = trits(geometry.key_bits * d_model);
    let w_v_w = trits(geometry.val_dim * d_model);
    let mut reader_parts = Vec::with_capacity(read_after_blocks.len());
    for _ in read_after_blocks {
        reader_parts.push((
            trits(geometry.key_bits * d_model),
            trits(d_model * geometry.val_dim),
        ));
    }
    let w_v_scales: Vec<u16> = (0..geometry.val_dim)
        .map(|_| (next() % 64 + 16) as u16)
        .collect();
    let w_v = TernaryLayer::new(geometry.val_dim, d_model, w_v_w, w_v_scales)
        .expect("synthetic w_v valid");
    let readers = read_after_blocks
        .iter()
        .zip(reader_parts)
        .map(|(&after_block, (w_q, w_o_w))| {
            let w_o_scales: Vec<u16> = (0..d_model).map(|_| (next() % 36 + 4) as u16).collect();
            let w_o = TernaryLayer::new(d_model, geometry.val_dim, w_o_w, w_o_scales)
                .expect("synthetic w_o valid");
            let score_mult_u8: Vec<u8> = (0..geometry.n_heads)
                .map(|_| (next() % 24 + 4) as u8)
                .collect();
            let mut recency_bias_i8 = vec![0i8; geometry.n_heads * geometry.cache_len];
            for h in 1..geometry.n_heads {
                for age in 0..geometry.cache_len {
                    recency_bias_i8[h * geometry.cache_len + age] = if h == 1 {
                        (-(age as i64) / 2).max(-128) as i8
                    } else {
                        ((next() % 64) as i64 - 32) as i8
                    };
                }
            }
            HopfieldReaderCheckpoint {
                after_block,
                w_q,
                w_o,
                score_mult_u8,
                recency_bias_i8,
            }
        })
        .collect();
    HopfieldCheckpoint {
        geometry,
        write_after_block,
        exp_lut_u8: hopfield_exp_lut(geometry.lut_units),
        w_k,
        w_v,
        readers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_ref::D_MODEL;

    #[test]
    fn isqrt48_matches_f64_sqrt_floor_over_samples() {
        let samples: [u64; 12] = [
            0,
            1,
            2,
            3,
            15,
            16,
            65535,
            65536,
            (1 << 32) - 1,
            1 << 40,
            (1 << 46) + 12345,
            (1 << 48) - 1,
        ];
        for &n in &samples {
            let expected = (n as f64).sqrt().floor() as u64;
            // f64 sqrt is exact for these magnitudes (< 2^48 << 2^52).
            assert_eq!(u64::from(isqrt_u48(n)), expected, "isqrt48({n})");
        }
        for k in (0u64..1 << 24).step_by(65537) {
            let sq = k * k;
            assert_eq!(u64::from(isqrt_u48(sq)), k);
            if sq > 0 {
                assert_eq!(u64::from(isqrt_u48(sq - 1)), k - 1);
            }
        }
    }

    #[test]
    fn int_norm_quant24_agrees_with_dense_norm_on_i16_range_inputs() {
        // On inputs that fit the dense i16 residual, the widened norm must
        // reduce to the dense canonical norm (same formula, wider registers).
        let ck = crate::model_ref::synthetic_checkpoint(9);
        let lowered = crate::model_ref::IntLoweredModel::lower(&ck).expect("lowers");
        let x16: Vec<i16> = lowered.emb_resid_row(0x41).to_vec();
        let mut x16a = [0i16; D_MODEL];
        x16a.copy_from_slice(&x16);
        let mut x24 = [0i32; D_MODEL];
        for (o, v) in x24.iter_mut().zip(x16.iter()) {
            *o = i32::from(*v);
        }
        let mut s16 = IntForwardStats::new();
        let mut s24 = IntForwardStats::new();
        let q16 = crate::model_ref::int_norm_quant(&x16a, &mut s16);
        let q24 = int_norm_quant24(&x24, &mut s24);
        assert_eq!(q16.to_vec(), q24);
    }

    #[test]
    fn norm24_mean_uses_floor_division_for_non_pow2_lanes() {
        // 192 lanes: mean = floor(ss / 192) must equal the shift-then-odd
        // factorization the device uses (ss >> 6, then / 3).
        let x: Vec<i32> = (0..192).map(|i| (i as i32 - 96) * 1234).collect();
        let ss: u64 = x.iter().map(|&v| u64::from(v.unsigned_abs()).pow(2)).sum();
        assert_eq!(ss / 192, (ss >> 6) / 3);
        let mut stats = IntForwardStats::new();
        let q = int_norm_quant24(&x, &mut stats);
        assert_eq!(q.len(), 192);
        assert!(q.iter().all(|&v| (-127..=127).contains(&v)));
    }

    #[test]
    fn state_delta_accumulates_exactly_and_decays_with_rounding() {
        let ck = synthetic_state_checkpoint(3);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut state = lowered.zero_state();
        let t = lowered.forward(5, &mut state);
        // From zero state, h = m exactly (decay of zero is zero).
        for slot in 0..lowered.topology.state_slots {
            let m =
                i32::from(lowered.state_in.layer.scale_raw(slot)) * i32::from(t.state_in_acc[slot]);
            assert_eq!(t.state_after[slot], m, "slot {slot}");
        }
        // A second token decays the carried state with round-half-away.
        let carried = state.clone();
        let t2 = lowered.forward(6, &mut state);
        for slot in 0..lowered.topology.state_slots {
            let decayed_abs =
                (u64::from(carried[slot].unsigned_abs()) * u64::from(lowered.decay_u8[slot]) + 128)
                    >> 8;
            let decayed = if carried[slot] < 0 {
                -(decayed_abs as i64)
            } else {
                decayed_abs as i64
            };
            let m = i64::from(lowered.state_in.layer.scale_raw(slot))
                * i64::from(t2.state_in_acc[slot]);
            let expected = (decayed + m).clamp(-i64::from(STATE_CLAMP), i64::from(STATE_CLAMP));
            assert_eq!(i64::from(t2.state_after[slot]), expected, "slot {slot}");
        }
    }

    #[test]
    fn int_state_forward_is_deterministic_and_state_dependent() {
        let ck = synthetic_state_checkpoint(7);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut s1 = lowered.zero_state();
        let mut s2 = lowered.zero_state();
        let a = lowered.forward(10, &mut s1);
        let b = lowered.forward(10, &mut s2);
        assert_eq!(a.logits, b.logits);
        assert_eq!(s1, s2);
        // Same input with different carried state must (generically) differ.
        let c = lowered.forward(10, &mut s1);
        assert_ne!(
            a.state_after, c.state_after,
            "carried state must influence the update"
        );
        for &l in &a.logits {
            assert!(
                (-(1 << 23)..(1 << 23)).contains(&l),
                "logit {l} escapes i24"
            );
        }
    }

    #[test]
    fn d192_topology_lowers_with_wide_down_accumulators() {
        let ck = synthetic_state_checkpoint_with(StateTopology::D192, 5);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        // ~70% nonzero synthetic rows at fan-in 384 structurally exceed i16.
        assert_eq!(lowered.down_width, AccWidth::I24);
        assert!(lowered.down_acc_structural_bound > 32767);
        let mut state = lowered.zero_state();
        let a = lowered.forward(19, &mut state);
        let b_state = state.clone();
        let b = lowered.forward(a.argmax, &mut state);
        assert_eq!(a.logits.len(), 80);
        assert_eq!(a.state_after.len(), 192);
        assert_eq!(b.state_after.len(), 192);
        assert_ne!(b_state, state, "state evolves");
        // Deterministic replay.
        let mut s2 = lowered.zero_state();
        let a2 = lowered.forward(19, &mut s2);
        assert_eq!(a.logits, a2.logits);
    }

    #[test]
    fn arm_b_topology_keeps_i16_down_accumulators() {
        let ck = synthetic_state_checkpoint(11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert_eq!(lowered.down_width, AccWidth::I16);
    }

    #[test]
    fn int_and_f32_state_forward_mostly_agree_on_synthetic_model() {
        // Not a strict gate (fidelity is measured on the real checkpoint);
        // this catches gross semantic porting errors.
        let ck = synthetic_state_checkpoint(11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut fs = vec![0.0f32; STATE_SLOTS];
        let mut is = lowered.zero_state();
        let mut agree = 0usize;
        let mut input = 1u8;
        let n = 64usize;
        for _ in 0..n {
            let fl = f32_state_forward(&ck, input, &mut fs);
            let it = lowered.forward(input, &mut is);
            let f_arg = fl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))
                .map(|(i, _)| i as u8)
                .expect("nonempty");
            if f_arg == it.argmax {
                agree += 1;
            }
            input = it.argmax;
        }
        assert!(
            agree * 2 >= n,
            "int/f32 argmax agreement suspiciously low on synthetic stateful model: {agree}/{n}"
        );
    }

    #[test]
    fn y_resid_lut_endpoints() {
        let ck = synthetic_state_checkpoint(1);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert_eq!(lowered.y_resid_lut[127], 0); // p = 0
        assert_eq!(lowered.y_resid_lut[254], 256); // p = 127 -> exactly 8.0 * 32
        assert_eq!(lowered.y_resid_lut[0], -256);
    }

    #[test]
    fn wide_down_delta_is_exact_above_the_old_u16_cap() {
        // v1 clamped here (bd-2vkqt); v2 must carry the exact Q19.5 value.
        let mut stats = IntForwardStats::new();
        // m = 500 * 40000 = 20,000,000; delta = (2m + 127) / 254 = 157,480
        // (round_half_away(m / 127)) — 2.4x the old 65,535 cap.
        let d = int_down_delta_i24(40000, 500, &mut stats, None);
        assert_eq!(d, 157_480);
        assert_eq!(
            stats.down_delta_clamp_events, 0,
            "v2 wide path has no clamp"
        );
        assert_eq!(stats.max_abs_down_delta, 157_480);
        let dn = int_down_delta_i24(-40000, 500, &mut stats, None);
        assert_eq!(dn, -157_480);
    }

    #[test]
    fn down_delta_probe_records_unclamped_magnitudes() {
        let mut stats = IntForwardStats::new();
        let mut probe = DownDeltaProbe::new();
        let _ = int_down_delta_i24(40000, 500, &mut stats, Some(&mut probe));
        let _ = int_down_delta_i24(1, 1, &mut stats, Some(&mut probe));
        assert_eq!(probe.total(), 2);
        assert_eq!(probe.max_abs(), 157_480);
        assert_eq!(probe.count_at_or_above(65536), 1);
        assert_eq!(probe.count_at_or_above(1 << 23), 0);
        // p50 falls in the first bucket; the max quantile is exact.
        assert!(probe.quantile_upper_bound(0.5) < DownDeltaProbe::BUCKET_WIDTH);
        assert_eq!(probe.quantile_upper_bound(1.0), 157_480);
        let mut merged = DownDeltaProbe::new();
        merged.merge(&probe);
        assert_eq!(merged.total(), 2);
        assert_eq!(merged.max_abs(), 157_480);
    }

    #[test]
    fn lowering_rejects_structural_delta_bounds_past_the_i24_carrier() {
        // A dense +/-1 fan-in-384 down row at scale 30000: acc bound
        // 128 * 384 = 49,152; delta bound = (2*30000*49152 + 127)/254 =
        // 11,611,654 > 2^23 - 1, while the u32 numerator check still passes
        // (2.95e9 < 2^32). v2 must refuse to lower rather than clamp.
        let t = StateTopology::D192;
        let ck = synthetic_state_checkpoint_with(t, 5);
        let hostile_down = TernaryLayer::new(
            t.d_model,
            t.d_ff,
            vec![1i8; t.d_model * t.d_ff],
            vec![30000u16; t.d_model],
        )
        .expect("valid layer");
        let blocks: Vec<BlockWeights> = ck
            .blocks()
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (up, down) = b.as_dense().expect("synthetic checkpoint is dense");
                BlockWeights {
                    up: up.clone(),
                    down: if i == 0 {
                        hostile_down.clone()
                    } else {
                        down.clone()
                    },
                }
            })
            .collect();
        let bad = StateCheckpoint::new(
            t,
            ck.embedding.clone(),
            ck.state_in.clone(),
            ck.state_out.clone(),
            ck.decay_raw.clone(),
            blocks,
        )
        .expect("shapes are valid");
        match IntStateLoweredModel::lower(&bad) {
            Err(StateModelError::DownDeltaEscapesI24 {
                block: 0,
                delta_bound,
                ..
            }) => {
                assert!(delta_bound > DOWN_DELTA_WIDE_BOUND);
            }
            other => panic!("expected DownDeltaEscapesI24, got {other:?}"),
        }
    }

    #[test]
    fn lowering_reports_the_structural_delta_bound() {
        let ck = synthetic_state_checkpoint_with(StateTopology::D192, 5);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        // Recompute independently from the raw weights.
        let mut expected = 0u64;
        for b in ck.blocks() {
            let (_, down) = b.as_dense().expect("synthetic checkpoint is dense");
            for row in 0..down.rows() {
                let (lo, hi) = row_acc_bounds(down.row(row));
                let bound = lo.unsigned_abs().max(hi.unsigned_abs());
                expected = expected.max((2 * u64::from(down.scale_raw(row)) * bound + 127) / 254);
            }
        }
        assert_eq!(lowered.down_delta_structural_bound, expected);
        assert!(lowered.down_delta_structural_bound <= DOWN_DELTA_WIDE_BOUND);
    }

    #[test]
    fn running_topk_matches_k_pass_selection_over_random_logits() {
        use crate::decode::{SamplerConfig, XorShift16, sample_topk_trace};
        // The RunningTopK finalize() order must equal decode::sample_topk's
        // pass-k candidate selection over the full vocab-1024 logit vector, for
        // k in {1, 4, 8, 40}, on 200 random vectors.
        let mut lcg: u64 = 0xDEAD_BEEF_CAFE_1234;
        let mut rand = move || {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            (lcg >> 33) as i32
        };
        for _ in 0..200 {
            let vocab = 1024usize;
            let logits: Vec<i32> = (0..vocab).map(|_| (rand() % 400_000) - 200_000).collect();
            for k in [1usize, 4, 8, 40] {
                let mut heap = RunningTopK::new(k);
                for (id, &l) in logits.iter().enumerate() {
                    heap.offer(l, id);
                }
                let got: Vec<(i32, usize)> =
                    heap.finalize().iter().map(|e| (e.logit, e.id)).collect();
                // Reference: decode's pass-k selection (k <= MAX_TOP_K only for
                // the config; use a large scale so weights don't matter — we
                // compare the candidate ORDER, not the draw). For k > 8 we build
                // the reference selection directly with the same rule.
                let cfg = SamplerConfig::new(k.min(8) as u8, 1000).expect("cfg");
                let mut rng = XorShift16::new(1);
                let full = sample_topk_trace(&logits, &cfg, &mut rng);
                let want_prefix: Vec<(i32, usize)> =
                    full.candidates.iter().map(|c| (c.logit, c.id)).collect();
                assert_eq!(
                    &got[..k.min(8)],
                    &want_prefix[..],
                    "top-{} prefix mismatch (k={k})",
                    k.min(8)
                );
                // Full-order cross-check via an independent sort with the exact
                // sampler total order (logit desc, id asc).
                let mut sorted: Vec<(i32, usize)> =
                    logits.iter().enumerate().map(|(i, &l)| (l, i)).collect();
                sorted.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                assert_eq!(got, sorted[..k].to_vec(), "full top-{k} order");
            }
        }
    }

    #[test]
    fn paged_head_equals_single_page_on_small_vocab() {
        // On a <= 85-vocab model the Paged epilogue (one page, n_pages == 1)
        // must produce the identical logits/argmax/heap as SinglePage.
        let single = StateTopology {
            logit_paging: LogitPaging::SinglePage,
            ..StateTopology::ARM_B
        };
        let paged = StateTopology {
            logit_paging: LogitPaging::Paged,
            ..StateTopology::ARM_B
        };
        let ck_s = synthetic_state_checkpoint_with(single, 77);
        let ck_p = synthetic_state_checkpoint_with(paged, 77);
        let ls = IntStateLoweredModel::lower(&ck_s).expect("lowers");
        let lp = IntStateLoweredModel::lower(&ck_p).expect("lowers");
        let mut ss = ls.zero_state();
        let mut sp = lp.zero_state();
        let mut input = 3u8;
        for _ in 0..24 {
            let ts = ls.forward(input, &mut ss);
            let tp = lp.forward(input, &mut sp);
            assert_eq!(ts.logits, tp.logits, "logits identical");
            assert_eq!(ts.logit_pages, tp.logit_pages, "one page each");
            assert_eq!(tp.logit_pages.len(), 1, "small vocab is one page");
            assert_eq!(ts.argmax_full, tp.argmax_full);
            assert_eq!(ts.topk_heap, tp.topk_heap, "heap identical");
            input = tp.argmax;
        }
    }

    #[test]
    fn vocab_1024_paged_topology_validates() {
        // D192_MOE (Paged, vocab 1024) must validate; a SinglePage vocab=86
        // must be rejected (single page holds only 85 ids).
        StateTopology::D192_MOE
            .validate()
            .expect("Paged vocab 1024 validates");
        StateTopology::D1024_DENSE
            .validate()
            .expect("Paged dense vocab 1024 validates");
        let over_single = StateTopology {
            vocab: LOGIT_PAGE_IDS + 1,
            logit_paging: LogitPaging::SinglePage,
            ..StateTopology::ARM_B
        };
        assert!(
            matches!(
                over_single.validate(),
                Err(StateModelError::Topology { .. })
            ),
            "SinglePage vocab 86 must be rejected"
        );
        // Paged still enforces the paged ceiling.
        let over_paged = StateTopology {
            vocab: LOGIT_PAGED_VOCAB_MAX + 1,
            logit_paging: LogitPaging::Paged,
            ..StateTopology::ARM_B
        };
        assert!(matches!(
            over_paged.validate(),
            Err(StateModelError::Topology { .. })
        ));
    }

    #[test]
    fn wide_vocab_lowering_preserves_rows_past_u8() {
        let topology = StateTopology {
            d_model: 8,
            d_ff: 16,
            n_blocks: 1,
            state_slots: 8,
            vocab: 300,
            n_experts: 1,
            logit_paging: LogitPaging::Paged,
        };
        topology.validate().expect("wide test topology validates");
        let checkpoint = synthetic_state_checkpoint_with(topology, 0x1024);

        // This pair aliases under an accidental `id as u8` traversal.
        assert_ne!(
            checkpoint.embedding_row_at(0),
            checkpoint.embedding_row_at(256),
            "source fixture needs distinct rows across the u8 boundary"
        );

        let lowered = IntStateLoweredModel::lower(&checkpoint).expect("wide checkpoint lowers");
        let max_abs = checkpoint
            .embedding
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        for id in [0usize, 255, 256, 299] {
            let expected_resid: Vec<i32> = checkpoint
                .embedding_row_at(id)
                .iter()
                .map(|&v| {
                    rte_i64(f64::from(v) * f64::from(STATE_RESID_ONE))
                        .clamp(i64::from(RESID_I24_MIN), i64::from(RESID_I24_MAX))
                        as i32
                })
                .collect();
            let expected_head: Vec<i8> = checkpoint
                .embedding_row_at(id)
                .iter()
                .map(|&v| {
                    rte_i64(f64::from(v) * f64::from(QMAX) / f64::from(max_abs))
                        .clamp(-i64::from(QMAX), i64::from(QMAX)) as i8
                })
                .collect();
            assert_eq!(
                lowered.emb_resid_row_at(id),
                expected_resid,
                "residual embedding row {id}"
            );
            assert_eq!(
                lowered.head_i8_row_at(id),
                expected_head,
                "tied-head row {id}"
            );
        }
        assert_ne!(
            lowered.emb_resid_row_at(0),
            lowered.emb_resid_row_at(256),
            "lowered residual rows must not alias modulo 256"
        );
        assert_ne!(
            lowered.head_i8_row_at(0),
            lowered.head_i8_row_at(256),
            "lowered tied-head rows must not alias modulo 256"
        );

        let mut state = vec![0.0f32; topology.state_slots];
        let logits = f32_state_forward_at(&checkpoint, 256, &mut state);
        assert_eq!(logits.len(), topology.vocab);
        assert_ne!(logits[0], logits[256], "f32 tied head must use wide ids");
    }

    #[test]
    fn state_saturates_at_the_i24_bound() {
        let ck = synthetic_state_checkpoint(2);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut state = vec![STATE_CLAMP; STATE_SLOTS];
        let t = lowered.forward(0, &mut state);
        for (slot, &h) in state.iter().enumerate() {
            assert!(
                h.unsigned_abs() <= STATE_CLAMP as u32,
                "slot {slot} escaped the saturation bound: {h}"
            );
        }
        assert!(t.stats.max_abs_state <= STATE_CLAMP as u32);
    }

    #[test]
    fn decay_wider_than_u8_is_rejected() {
        let ck = synthetic_state_checkpoint(4);
        let bad = StateCheckpoint::new_moe(
            StateTopology::ARM_B,
            ck.embedding.clone(),
            ck.state_in.clone(),
            ck.state_out.clone(),
            std::iter::once(256u16)
                .chain(ck.decay_raw.iter().copied().skip(1))
                .collect(),
            ck.blocks.clone(),
        );
        assert!(matches!(
            bad,
            Err(StateModelError::DecayRawTooWide { slot: 0, raw: 256 })
        ));
    }

    #[test]
    fn topology_out_of_device_range_is_rejected() {
        let too_wide = StateTopology {
            d_model: 256,
            ..StateTopology::ARM_B
        };
        assert!(matches!(
            too_wide.validate(),
            Err(StateModelError::Topology { .. })
        ));
        let too_many_ids = StateTopology {
            vocab: 86,
            ..StateTopology::ARM_B
        };
        assert!(too_many_ids.validate().is_err());
        assert!(StateTopology::D192.validate().is_ok());
    }

    #[test]
    fn row_acc_bounds_are_exact() {
        // pos=2 neg=1: hi = 127*2 + 128 = 382, lo = -(128*2 + 127) = -383.
        assert_eq!(row_acc_bounds(&[1, 1, -1, 0]), (-383, 382));
        assert_eq!(row_acc_bounds(&[0, 0]), (0, 0));
    }

    // -----------------------------------------------------------------------
    // MoE integer evaluator (deploy step 1)
    // -----------------------------------------------------------------------

    /// Build a deterministic MoE checkpoint at `topology` with `n_experts`
    /// experts per block. Experts are drawn from independent seeds so distinct
    /// experts hold distinct weights; the router tensors are seeded so the
    /// top-1 argmax exercises every expert across a token window.
    fn synthetic_moe_checkpoint(topology: StateTopology, seed: u64) -> StateCheckpoint {
        assert!(topology.n_experts >= 1);
        // Dense sibling topology (n_experts = 1) for the shared non-FFN tensors
        // and for drawing per-expert up/down weights.
        let dense_topo = StateTopology {
            n_experts: 1,
            ..topology
        };
        // Reuse the dense synthetic for the embedding + state + decay so the
        // non-FFN path matches the dense checkpoint exactly.
        let dense = synthetic_state_checkpoint_with(dense_topo, seed);
        let embedding: Vec<f32> = (0..topology.vocab)
            .flat_map(|id| dense.embedding_row_at(id).to_vec())
            .collect();

        let mut rng = seed ^ 0xa5a5_5a5a_1234_9876;
        let mut next = move || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut unit = move || (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;

        let rank = 2usize;
        let mut blocks = Vec::with_capacity(topology.n_blocks);
        for bi in 0..topology.n_blocks {
            let router = LowRankRouter::new(
                rank,
                topology.d_model,
                topology.n_experts,
                (0..rank * topology.d_model).map(|_| unit()).collect(),
                (0..rank).map(|_| unit()).collect(),
                (0..topology.n_experts * rank).map(|_| unit()).collect(),
                (0..topology.n_experts).map(|_| unit()).collect(),
            )
            .expect("router valid");
            let experts: Vec<(TernaryLayer, TernaryLayer)> = (0..topology.n_experts)
                .map(|ei| {
                    // Distinct per-(block,expert) seed => distinct experts.
                    let ck = synthetic_state_checkpoint_with(
                        dense_topo,
                        seed ^ ((bi as u64) << 32) ^ ((ei as u64 + 1) << 8),
                    );
                    let (u, d) = ck.blocks()[0].as_dense().expect("synthetic block is dense");
                    (u.clone(), d.clone())
                })
                .collect();
            blocks.push(BlockFfn::Moe {
                router: StateMoeRouter::Rank2(router),
                experts,
            });
        }
        StateCheckpoint::new_moe(
            topology,
            embedding,
            dense.state_in.clone(),
            dense.state_out.clone(),
            dense.decay_raw().to_vec(),
            blocks,
        )
        .expect("synthetic MoE checkpoint is valid")
    }

    #[test]
    fn moe_n_experts_1_is_byte_identical_to_dense() {
        // A single-expert MoE checkpoint whose one expert IS the dense block
        // must lower and forward byte-for-byte identically to the dense
        // checkpoint: top-1 routing over one expert always picks expert 0 and
        // the integer FFN math is verbatim the dense kernel.
        let topo1 = StateTopology {
            n_experts: 1,
            ..StateTopology::D192
        };
        let dense = synthetic_state_checkpoint_with(topo1, 5);

        // Build the equivalent single-expert MoE: same up/down as the dense
        // block, wrapped in a Moe with one expert.
        let embedding: Vec<f32> = (0..topo1.vocab)
            .flat_map(|id| dense.embedding_row_at(id).to_vec())
            .collect();
        let blocks: Vec<BlockFfn> = dense
            .blocks()
            .iter()
            .map(|b| {
                let (up, down) = b.as_dense().expect("dense");
                let router = LowRankRouter::new(
                    2,
                    topo1.d_model,
                    1,
                    vec![0.0f32; 2 * topo1.d_model],
                    vec![0.0f32; 2],
                    vec![0.0f32; 2],
                    vec![0.0f32; 1],
                )
                .expect("router valid");
                BlockFfn::Moe {
                    router: StateMoeRouter::Rank2(router),
                    experts: vec![(up.clone(), down.clone())],
                }
            })
            .collect();
        let moe = StateCheckpoint::new_moe(
            topo1,
            embedding,
            dense.state_in.clone(),
            dense.state_out.clone(),
            dense.decay_raw().to_vec(),
            blocks,
        )
        .expect("single-expert MoE is valid");

        let lo_dense = IntStateLoweredModel::lower(&dense).expect("dense lowers");
        let lo_moe = IntStateLoweredModel::lower(&moe).expect("moe lowers");
        assert_eq!(lo_dense.down_width, lo_moe.down_width);
        assert_eq!(
            lo_dense.down_delta_structural_bound,
            lo_moe.down_delta_structural_bound
        );

        // Drive a multi-token sequence through both and require byte-identical
        // traces and identical carried state at every step.
        let mut sd = lo_dense.zero_state();
        let mut sm = lo_moe.zero_state();
        let mut input = 7u8;
        for _ in 0..48 {
            let td = lo_dense.forward(input, &mut sd);
            let tm = lo_moe.forward(input, &mut sm);
            assert_eq!(td.logits, tm.logits, "logits diverge");
            assert_eq!(td.argmax, tm.argmax, "argmax diverges");
            assert_eq!(td.block_residuals, tm.block_residuals, "residuals diverge");
            assert_eq!(td.final_q, tm.final_q, "final norm diverges");
            assert_eq!(sd, sm, "carried state diverges");
            input = td.argmax;
        }
    }

    #[test]
    fn moe_multi_expert_forwards_deterministically_and_routes() {
        let topo = StateTopology::D192_MOE_TEST;
        let ck = synthetic_moe_checkpoint(topo, 11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("moe lowers");

        // block_ffns must actually be MoE with n_experts experts.
        assert_eq!(lowered.block_ffns.len(), topo.n_blocks);
        for b in &lowered.block_ffns {
            match b {
                LoweredBlockFfn::Moe { experts, router } => {
                    assert_eq!(experts.len(), topo.n_experts);
                    let (ref_router, fixed_router) =
                        router.as_rank2().expect("legacy synthetic MoE uses Rank2");
                    assert_eq!(ref_router.n_experts(), topo.n_experts);
                    assert_eq!(fixed_router.n_experts(), topo.n_experts);
                }
                LoweredBlockFfn::Dense { .. } => panic!("expected MoE block"),
            }
        }

        // Deterministic: same input + same zero state => identical trace.
        let mut s1 = lowered.zero_state();
        let mut s2 = lowered.zero_state();
        let a = lowered.forward(9, &mut s1);
        let b = lowered.forward(9, &mut s2);
        assert_eq!(a.logits, b.logits);
        assert_eq!(s1, s2);

        // The router (running on the dequantized residual) selects an expert;
        // over a token window at least two distinct experts fire in block 0
        // (else the router is degenerate and the test would not exercise
        // dispatch).
        let LoweredBlockFfn::Moe {
            router: LoweredMoeRouter::Rank2 {
                reference: router, ..
            },
            ..
        } = &lowered.block_ffns[0]
        else {
            panic!("block 0 is Rank2 MoE");
        };
        let mut state = lowered.zero_state();
        let mut input = 3u8;
        let mut selected = std::collections::BTreeSet::new();
        for _ in 0..64 {
            // Recompute the exact residual the forward routes on: emb row on
            // the Q19.5 grid dequantized to f32.
            let x: Vec<f32> = lowered
                .emb_resid_row(input)
                .iter()
                .map(|&v| v as f32 / STATE_RESID_ONE as f32)
                .collect();
            selected.insert(router.route_f32(&x));
            let t = lowered.forward(input, &mut state);
            input = t.argmax;
        }
        assert!(
            selected.len() >= 2,
            "router degenerate: only experts {selected:?} ever selected"
        );

        // Different router weights select a different expert on the same input.
        // Flip the expert_bias to strongly prefer a different expert and check
        // the top-1 index changes for at least one probe input.
        let base_input: Vec<f32> = lowered
            .emb_resid_row(3)
            .iter()
            .map(|&v| v as f32 / STATE_RESID_ONE as f32)
            .collect();
        let base_e = router.route_f32(&base_input);
        let other_e = (base_e + 1) % topo.n_experts;
        let mut biased_expert_bias = vec![0.0f32; topo.n_experts];
        biased_expert_bias[other_e] = 1e6;
        let biased = LowRankRouter::new(
            router.rank(),
            topo.d_model,
            topo.n_experts,
            vec![0.0f32; router.rank() * topo.d_model],
            vec![0.0f32; router.rank()],
            vec![0.0f32; topo.n_experts * router.rank()],
            biased_expert_bias,
        )
        .expect("biased router valid");
        assert_eq!(biased.route_f32(&base_input), other_e);
        assert_ne!(
            biased.route_f32(&base_input),
            base_e,
            "biasing the router must change the selected expert"
        );
    }

    #[test]
    fn moe_arity_and_mixup_are_rejected() {
        // A MoE topology with a Dense block is rejected.
        let topo = StateTopology::D192_MOE_TEST;
        let dense = synthetic_state_checkpoint_with(
            StateTopology {
                n_experts: 1,
                ..topo
            },
            2,
        );
        let (up, down) = dense.blocks()[0].as_dense().unwrap();
        let embedding: Vec<f32> = (0..topo.vocab)
            .flat_map(|id| dense.embedding_row_at(id).to_vec())
            .collect();
        let dense_blocks: Vec<BlockFfn> = (0..topo.n_blocks)
            .map(|_| BlockFfn::Dense {
                up: up.clone(),
                down: down.clone(),
            })
            .collect();
        let mixup = StateCheckpoint::new_moe(
            topo,
            embedding.clone(),
            dense.state_in.clone(),
            dense.state_out.clone(),
            dense.decay_raw().to_vec(),
            dense_blocks,
        );
        assert!(matches!(mixup, Err(StateModelError::MoeDenseMixup { .. })));

        // Wrong expert count is rejected.
        let good = synthetic_moe_checkpoint(topo, 3);
        let mut short_blocks = Vec::new();
        for b in good.blocks() {
            if let BlockFfn::Moe { router, experts } = b {
                let mut experts = experts.clone();
                experts.pop(); // one short
                short_blocks.push(BlockFfn::Moe {
                    router: router.clone(),
                    experts,
                });
            }
        }
        let short = StateCheckpoint::new_moe(
            topo,
            embedding,
            dense.state_in.clone(),
            dense.state_out.clone(),
            dense.decay_raw().to_vec(),
            short_blocks,
        );
        assert!(matches!(
            short,
            Err(StateModelError::MoeArityMismatch { .. })
        ));
    }

    #[test]
    fn router_matches_moe_parity_summation_order() {
        // Cross-check the route_f32 fold against a hand-rolled reference that
        // matches gbf-bench/src/moe_parity.rs's Router::route byte-for-byte.
        let rank = 3;
        let d_model = 5;
        let n_experts = 4;
        let ip: Vec<f32> = (0..rank * d_model)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let ib: Vec<f32> = (0..rank).map(|i| (i as f32 * 1.1).cos()).collect();
        let ep: Vec<f32> = (0..n_experts * rank)
            .map(|i| (i as f32 * 0.19).sin() * 0.5)
            .collect();
        let eb: Vec<f32> = (0..n_experts).map(|i| (i as f32 * 0.7).cos()).collect();
        let router = LowRankRouter::new(
            rank,
            d_model,
            n_experts,
            ip.clone(),
            ib.clone(),
            ep.clone(),
            eb.clone(),
        )
        .expect("router valid");
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 - 2.0) * 0.3).collect();

        // Reference (identical fold order to moe_parity Router::route).
        let hid: Vec<f32> = ip
            .chunks_exact(d_model)
            .zip(ib.iter())
            .map(|(row, &bias)| {
                row.iter()
                    .zip(x.iter())
                    .map(|(&w, &xi)| w * xi)
                    .fold(bias, |acc, p| acc + p)
            })
            .collect();
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (e, (row, &bias)) in ep.chunks_exact(rank).zip(eb.iter()).enumerate() {
            let acc = row
                .iter()
                .zip(hid.iter())
                .map(|(&w, &hk)| w * hk)
                .fold(bias, |a, p| a + p);
            if acc > best_v {
                best_v = acc;
                best_e = e;
            }
        }
        assert_eq!(router.route_f32(&x), best_e);

        // Ties keep the lowest index: all-equal raws => expert 0.
        let flat = LowRankRouter::new(
            1,
            d_model,
            n_experts,
            vec![0.0f32; d_model],
            vec![0.0f32; 1],
            vec![0.0f32; n_experts],
            vec![2.5f32; n_experts],
        )
        .expect("flat router valid");
        assert_eq!(flat.route_f32(&x), 0);
    }

    // -----------------------------------------------------------------------
    // fixed-point MoE router (router-fx.v1)
    // -----------------------------------------------------------------------

    /// Deterministic synthetic rank-2, 8-expert router with small (real-scale)
    /// weights, plus a matching i24 Q19.5 residual generator.
    fn synthetic_fixed_router_case(
        seed: u64,
        d_model: usize,
    ) -> (LowRankRouter, FixedRouter, Vec<i32>) {
        let rank = 2usize;
        let n_experts = 8usize;
        let mut rng = seed ^ 0x1234_5678_9abc_def0;
        let mut next = move || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        // Router weights in ~[-0.5, 0.5], biases in ~[-1, 1] (real student scale).
        let mut unit = move || (next() >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0;
        let ip: Vec<f32> = (0..rank * d_model).map(|_| (unit() * 0.5) as f32).collect();
        let ib: Vec<f32> = (0..rank).map(|_| unit() as f32).collect();
        let ep: Vec<f32> = (0..n_experts * rank)
            .map(|_| (unit() * 1.5) as f32)
            .collect();
        let eb: Vec<f32> = (0..n_experts).map(|_| unit() as f32).collect();
        let router = LowRankRouter::new(rank, d_model, n_experts, ip, ib, ep, eb)
            .expect("synthetic router valid");
        let fixed = FixedRouter::lower(&router, 0).expect("fixed router lowers");
        // Residual on the Q19.5 grid: |x| up to ~2000 real (64000 raw), the
        // representative range the real student reaches.
        let x_i24: Vec<i32> = (0..d_model)
            .map(|i| ((i as i64 * 6151 % 128001) - 64000) as i32)
            .collect();
        (router, fixed, x_i24)
    }

    #[test]
    fn fixed_router_matches_f32_router_on_synthetic_rank2_8experts() {
        // On clear-margin cases the integer router-fx.v1 argmax must equal the
        // f32 reference argmax for every seed (100% agreement).
        let d_model = 192usize;
        let mut checked = 0usize;
        for seed in 0..64u64 {
            let (router, fixed, x_i24) = synthetic_fixed_router_case(seed, d_model);
            let x_f32: Vec<f32> = x_i24
                .iter()
                .map(|&v| v as f32 / STATE_RESID_ONE as f32)
                .collect();
            let f_e = router.route_f32(&x_f32);
            let (fx_e, raw) = fixed.route_with_logits(&x_i24);
            // Only assert on clear-margin cases (integer vs f32 quantization can
            // legitimately flip a genuine near-tie; the real gate proves 0 such
            // ties on the deployed student).
            let mut sorted = raw.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            let margin = sorted[0] - sorted[1];
            // Q32.32 units: 2^32 ~ one raw-logit real unit. Require a clear gap.
            if margin > (1i64 << 34) {
                assert_eq!(fx_e, f_e, "seed {seed}: clear-margin disagreement");
                checked += 1;
            }
        }
        assert!(
            checked >= 48,
            "too few clear-margin cases exercised: {checked}"
        );
    }

    #[test]
    fn fixed_router_is_host_deterministic_and_shift_is_round_half_away() {
        // Determinism: identical inputs => identical route and raw logits.
        let (_, fixed, x_i24) = synthetic_fixed_router_case(7, 192);
        let a = fixed.route_with_logits(&x_i24);
        let b = fixed.route_with_logits(&x_i24);
        assert_eq!(a, b, "fixed router is not host-deterministic");

        // Pin the hidden shift as ROUND-HALF-AWAY-FROM-ZERO (not truncate, not
        // round-to-even). Build a router whose single hidden accumulator lands
        // exactly on a .5 boundary in the Q16.16 shift, for both signs.
        //
        // hidden_acc = win_q * xr with rank 1, d_model 1. Choose win_q and xr so
        // that |hidden_acc| = 3 * 2^15 (i.e. 1.5 in Q16.16 -> rounds AWAY to 2).
        // win_q = rte(w * 2^16). Pick w = 1.5 -> win_q = 98304 = 3*2^15.
        // xr = x_i24 << 11. Pick x_i24 = 1 -> xr = 2048.
        // hidden_acc = 98304 * 2048 = 201,326,592 = 3 * 2^26.
        // >>16 with round-half-away: (|acc| + 2^15) >> 16 = (3*2^26 + 2^15)>>16.
        // 3*2^26 = 201326592; /2^16 = 3072.0 exactly (not a tie here); construct
        // a real .5 tie instead: |acc| = k*2^16 + 2^15.
        let d_model = 1usize;
        // Want hidden_acc magnitude = 2^16 + 2^15 = 98304 (=> 1.5 in Q16.16).
        // win_q * xr = 98304. xr = 1<<11 = 2048 (x_i24 = 1) => win_q = 48 = w*2^16
        // => w = 48/65536.
        let w = 48.0f32 / 65536.0;
        let pos = LowRankRouter::new(
            1,
            d_model,
            2,
            vec![w],
            vec![0.0],
            vec![1.0, 0.0], // expert 0 reads +hidden, expert 1 reads 0
            vec![0.0, 0.0],
        )
        .expect("router valid");
        let fpos = FixedRouter::lower(&pos, 0).expect("lowers");
        // x_i24 = 1: hidden_acc = 48 * 2048 = 98304; (98304 + 32768)>>16 = 2.
        let (_, raw_pos) = fpos.route_with_logits(&[1]);
        // raw[0] = wout_q(1.0)=65536 * hidden_q(2) = 131072; raw[1] = 0.
        assert_eq!(raw_pos[0], 131_072, "round-half-away up (+1.5 -> +2)");
        // Negative: x_i24 = -1 => hidden_acc = -98304; magnitude rounds AWAY to
        // 2 => hidden_q = -2 => raw[0] = -131072.
        let (_, raw_neg) = fpos.route_with_logits(&[-1]);
        assert_eq!(raw_neg[0], -131_072, "round-half-away down (-1.5 -> -2)");
    }

    #[test]
    fn fixed_router_lower_rejects_overwidth_weight_i32() {
        // A router weight of 2^15 quantizes to 2^31 which does not fit i32.
        let router = LowRankRouter::new(
            1,
            1,
            2,
            vec![32768.0f32], // 2^15 -> win_q = 2^31, escapes i32
            vec![0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        )
        .expect("router valid (finite weights)");
        match FixedRouter::lower(&router, 3) {
            Err(StateModelError::RouterWeightEscapesI32 {
                block: 3,
                what: "input_projection",
                index: 0,
                quantized,
            }) => assert_eq!(quantized, 1i64 << 31),
            other => panic!("expected RouterWeightEscapesI32, got {other:?}"),
        }
    }

    #[test]
    fn fixed_router_lower_rejects_overwidth_hidden_i62() {
        // A wide-fan-in input projection at near-max i32 weights drives the
        // hidden accumulator's structural bound past i62. d_model such that
        // sum_c |win_q| * XR_MAX exceeds 2^62. |win_q| ~ 2^30 (w ~ 2^14), XR_MAX
        // ~ 2^34, so ~2^64 * d_model / ... a handful of columns overflow i62.
        let d_model = 64usize;
        let w = 16384.0f32; // win_q = rte(2^14 * 2^16) = 2^30, fits i32
        let router = LowRankRouter::new(
            1,
            d_model,
            2,
            vec![w; d_model],
            vec![0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        )
        .expect("router valid");
        match FixedRouter::lower(&router, 5) {
            Err(StateModelError::RouterHiddenEscapesI62 {
                block: 5,
                row: 0,
                bound,
            }) => {
                assert!(
                    bound > ROUTER_ACC_I62_BOUND,
                    "bound {bound} must exceed i62"
                );
            }
            other => panic!("expected RouterHiddenEscapesI62, got {other:?}"),
        }
    }

    #[test]
    fn fixed_router_lower_rejects_overwidth_raw_logit_i62() {
        // Keep the hidden accumulator inside i62 but drive a single expert's raw
        // logit past i62 via a large expert_projection weight against a large
        // (but in-bounds) hidden_q. hidden_q_bound ~ (bound>>16); pick modest
        // input weights so hidden fits, and a near-max wout_q so raw overflows.
        let d_model = 192usize;
        // input: w ~ 2^7 over d_model=192 => win_q = rte(2^7 * 2^16) = 2^23.
        // sum_c |win_q| = 192 * 2^23 ~ 2^30.6; * XR_MAX(~2^34) ~ 2^64.6 -> hidden
        // would overflow. Reduce d_model contribution: use a single nonzero col.
        let mut ip = vec![0.0f32; d_model];
        ip[0] = 8192.0; // win_q = 2^13 * 2^16 = 2^29 (one column)
        // hidden bound ~ 2^29 * XR_MAX(~2^34) ~ 2^63 -> still too big; shrink.
        ip[0] = 64.0; // win_q = 2^6 * 2^16 = 2^22; bound ~ 2^22 * 2^34 = 2^56 (< i62)
        // hidden_q_bound ~ 2^56 >> 16 = 2^40. Then a wout_q ~ rte(30000*2^16)
        // ~ 2^31 (fits i32) times 2^40 rank-1 ~ 2^71 -> raw overflows i62.
        let ep = vec![30000.0f32, 0.0]; // expert 0 big, expert 1 zero
        let router = LowRankRouter::new(1, d_model, 2, ip, vec![0.0], ep, vec![0.0, 0.0])
            .expect("router valid");
        match FixedRouter::lower(&router, 2) {
            Err(StateModelError::RouterRawLogitEscapesI62 {
                block: 2,
                expert: 0,
                bound,
            }) => {
                assert!(
                    bound > ROUTER_ACC_I62_BOUND,
                    "bound {bound} must exceed i62"
                );
            }
            // If the hidden bound trips first, the construction is wrong for this
            // test; surface it explicitly.
            other => panic!("expected RouterRawLogitEscapesI62, got {other:?}"),
        }
    }

    #[test]
    fn fixed_router_argmax_tiebreak_is_lowest_index() {
        // All-zero weights and biases => every raw logit is 0 => the strict `>`
        // scan from 0 keeps expert 0.
        let router = LowRankRouter::new(
            2,
            192,
            8,
            vec![0.0f32; 2 * 192],
            vec![0.0f32; 2],
            vec![0.0f32; 8 * 2],
            vec![0.0f32; 8],
        )
        .expect("router valid");
        let fixed = FixedRouter::lower(&router, 0).expect("lowers");
        let x_i24: Vec<i32> = (0..192i32).map(|i| i * 37 - 3000).collect();
        let (e, raw) = fixed.route_with_logits(&x_i24);
        assert!(raw.iter().all(|&v| v == 0), "all raw logits zero");
        assert_eq!(e, 0, "lowest-index tiebreak selects expert 0");

        // Equal nonzero biases also tie to the lowest index.
        let tied = LowRankRouter::new(
            1,
            192,
            8,
            vec![0.0f32; 192],
            vec![0.0f32; 1],
            vec![0.0f32; 8],
            vec![0.75f32; 8],
        )
        .expect("router valid");
        let ftied = FixedRouter::lower(&tied, 0).expect("lowers");
        assert_eq!(ftied.route(&x_i24), 0);
    }

    #[test]
    fn ternary_norm_router_handles_all_negative_scores_and_exact_ties() {
        // All-negative scores: expert 2 has -10 (least negative -> wins).
        // Expert 3 ties expert 2 at -10 -> expert 2 wins (lowest index).
        let q = [10i16, 10, 10, 10];
        let w = vec![
            -1, -1, -1, -1, // e0: -40
            -1, -1, 0, 0, // e1: -20
            -1, 0, 0, 0, // e2: -10  <-- winner
            0, -1, 0, 0, // e3: -10  (tie with e2)
        ];
        let router = TernaryNormRouter::new(4, 4, w).expect("valid ternary_norm router");
        let (chosen, scores) = router.route_q_with_scores(&q);
        assert_eq!(scores, vec![-40, -20, -10, -10]);
        assert_eq!(
            chosen, 2,
            "strict > picks least-negative, lowest index on tie"
        );

        // All-tied zero scores -> expert 0 wins.
        let zeros = TernaryNormRouter::new(4, 4, vec![0i8; 16]).expect("valid zeros router");
        assert_eq!(zeros.route_q(&q), 0);

        // Invalid trit rejected.
        let bad = TernaryNormRouter::new(4, 2, vec![1, 0, -1, 2, 0, 0, 0, 0]);
        assert!(matches!(
            bad,
            Err(StateModelError::InvalidRouterTrit {
                index: 3,
                value: 2,
                ..
            })
        ));
    }

    #[test]
    fn ternary_norm_moe_checkpoint_lowers_and_routes_on_exact_norm24_q() {
        let topo = StateTopology::D192_MOE_TEST;
        let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0x73a9);
        assert_eq!(ck.router_kind_name(), "ternary_norm");
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert_eq!(lowered.router_kind_name(), "ternary_norm");

        let mut state = lowered.zero_state();
        let trace = lowered.forward(5, &mut state);
        assert_eq!(trace.selected_experts.len(), topo.n_blocks);
        // Block 0's router must have used the exact `block0_norm_act - 128`.
        let q0: Vec<i16> = trace
            .block0_norm_act
            .iter()
            .map(|&a| i16::from(a) - 128)
            .collect();
        let LoweredBlockFfn::Moe {
            router: LoweredMoeRouter::TernaryNorm(r0),
            ..
        } = &lowered.block_ffns[0]
        else {
            panic!("block 0 must be TernaryNorm");
        };
        assert_eq!(trace.selected_experts[0], r0.route_q(&q0));
    }

    // -----------------------------------------------------------------------
    // extended decay raws + split-head binary-key Hopfield memory
    // -----------------------------------------------------------------------

    #[test]
    fn extended_decay_raws_up_to_255_are_accepted_and_lowered_exactly() {
        let base = synthetic_state_checkpoint(21);
        let band = STATE_SLOTS / 4;
        let decay: Vec<u16> = (0..STATE_SLOTS)
            .map(|slot| [128u16, 224, 248, 252][slot / band])
            .collect();
        let mut decay_255 = decay.clone();
        decay_255[STATE_SLOTS - 1] = 255;
        for raws in [decay, decay_255] {
            let ck = StateCheckpoint::new_blocks(
                StateTopology::ARM_B,
                base.embedding.clone(),
                base.state_in.clone(),
                base.state_out.clone(),
                raws.clone(),
                base.blocks.clone(),
            )
            .expect("decay raws <= 255 are accepted (no cap at 240)");
            let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
            let expected: Vec<u8> = raws.iter().map(|&r| r as u8).collect();
            assert_eq!(lowered.decay_u8, expected);
            // Second token exercises the decay multiply on every band.
            let mut st = lowered.zero_state();
            let _ = lowered.forward(3, &mut st);
            let h0 = st.clone();
            let t = lowered.forward(9, &mut st);
            for slot in 0..STATE_SLOTS {
                let raw = i64::from(raws[slot]);
                let h = i64::from(h0[slot]);
                let decayed = h.signum() * ((h.abs() * raw + 128) >> 8);
                let m = i64::from(lowered.state_in.layer.scale_raw(slot))
                    * i64::from(t.state_in_acc[slot]);
                assert_eq!(i64::from(st[slot]), decayed + m, "slot {slot} raw {raw}");
            }
        }
    }

    #[test]
    fn hopfield_exp_lut_matches_the_python_formula() {
        let lut = hopfield_exp_lut(32);
        assert_eq!(lut[0], 255);
        // floor(255 * e^-1 + 0.5) = floor(94.31) = 94
        assert_eq!(lut[32], 94);
        assert_eq!(lut[255], 0);
        assert!(lut.windows(2).all(|w| w[0] >= w[1]), "non-increasing");
        for (d, &w) in lut.iter().enumerate() {
            let want = (255.0 * (-(d as f64) / 32.0).exp() + 0.5).floor() as u8;
            assert_eq!(w, want, "d={d}");
        }
    }

    #[test]
    fn hopfield_scale_to_act_rounds_exact_ties_to_even_in_both_signs() {
        // Pinned tie vectors (lr35902_hopfield_spec.md section 3): scale 128 is
        // one half per dot unit, so odd dots land exactly on .5 ties.
        for (dot, want) in [
            (1, 0),
            (-1, 0),
            (3, 2),
            (-3, -2),
            (5, 2),
            (-5, -2),
            (7, 4),
            (-7, -4),
            (2, 1),
            (-2, -1),
            (0, 0),
        ] {
            assert_eq!(hopfield_scale_to_act(dot, 128), want, "dot={dot} scale=128");
        }
        // Non-tie rounding (rem != 128) is ordinary nearest in both signs.
        assert_eq!(hopfield_scale_to_act(1, 129), 1); // 0.504 -> 1
        assert_eq!(hopfield_scale_to_act(-1, 129), -1);
        assert_eq!(hopfield_scale_to_act(1, 127), 0); // 0.496 -> 0
        assert_eq!(hopfield_scale_to_act(-1, 127), 0);
        // Saturation: 127.5 is a tie whose even neighbour 128 still clamps.
        assert_eq!(hopfield_scale_to_act(255, 128), 127);
        assert_eq!(hopfield_scale_to_act(-255, 128), -127);
        assert_eq!(hopfield_scale_to_act(253, 128), 126); // 126.5 -> 126
        assert_eq!(hopfield_scale_to_act(-253, 128), -126);
        assert_eq!(hopfield_scale_to_act(24_384, u16::MAX), 127);
        assert_eq!(hopfield_scale_to_act(-24_384, u16::MAX), -127);
        assert_eq!(hopfield_scale_to_act(-24_384, 0), 0);
        // Exhaustive agreement with the trainer's f64 round-half-even rule.
        for dot in -600..=600 {
            for scale in [0u16, 1, 7, 64, 127, 128, 129, 200, 255, 256, 384, 1000] {
                let want = (f64::from(dot) * f64::from(scale) / 256.0)
                    .round_ties_even()
                    .clamp(-127.0, 127.0);
                assert_eq!(
                    f64::from(hopfield_scale_to_act(dot, scale)),
                    want,
                    "dot={dot} scale={scale}"
                );
            }
        }
    }

    #[test]
    fn hopfield_sign_bits_pack_lsb_first_and_zero_dot_sets_the_bit() {
        // 16 rows x 2 cols, q = [3, -3].
        // row r: w = [1, 0] -> +3 (1); [0, 1] -> -3 (0); [1, 1] -> 0 (1: >= 0).
        let pattern: [[i8; 2]; 3] = [[1, 0], [0, 1], [1, 1]];
        let mut w = Vec::new();
        let mut expect_bits = Vec::new();
        for r in 0..16 {
            let row = pattern[r % 3];
            w.extend_from_slice(&row);
            let acc = i32::from(row[0]) * 3 + i32::from(row[1]) * -3;
            expect_bits.push(acc >= 0);
        }
        let packed = hopfield_pack_sign_bits(&w, &[3, -3]);
        assert_eq!(packed.len(), 2);
        for (r, &bit) in expect_bits.iter().enumerate() {
            assert_eq!((packed[r >> 3] >> (r & 7)) & 1 == 1, bit, "row {r}");
        }
        // rows 0,2,3,5,6,8,9,11,12,14,15 set; LSB-first byte 0 = 0b0110_1101.
        assert_eq!(packed[0], 0b0110_1101);
        assert_eq!(packed[1], 0b1101_1011);
    }

    fn one_head_ring(values: &[i8]) -> HopfieldRingState {
        let g = HopfieldGeometry {
            cache_len: 4,
            key_bits: 8,
            val_dim: 1,
            n_heads: 1,
            lut_units: 32,
        };
        let mut ring = HopfieldRingState::new(g);
        for &v in values {
            ring.push(&[0xA5], &[v]);
        }
        ring
    }

    #[test]
    fn hopfield_retrieval_rounds_half_up_with_floor_division_on_negatives() {
        let lut = hopfield_exp_lut(32);
        let read = |values: &[i8]| {
            let ring = one_head_ring(values);
            // m = 0, rb = 0: every visible slot gets w = EXP_LUT[0] = 255.
            hopfield_retrieve(&ring, &[0xA5], 1, &[0], &[0; 4], &lut)
        };
        // mean -2/3: floor((-1020 + 765) / 1530) = floor(-0.1667) = -1
        // (truncation toward zero would give 0).
        let r = read(&[-1, -1, 0]);
        assert_eq!(r.r_i8, vec![-1]);
        assert_eq!(r.den, vec![765]);
        // mean -1/2 rounds half UP to 0; mean +1/2 rounds to +1.
        assert_eq!(read(&[-1, 0]).r_i8, vec![0]);
        assert_eq!(read(&[1, 0]).r_i8, vec![1]);
        // mean -3/2 -> -1; mean -5/2 -> -2.
        assert_eq!(read(&[-1, -2]).r_i8, vec![-1]);
        assert_eq!(read(&[-2, -3]).r_i8, vec![-2]);
        // empty ring -> zeros, den 0.
        let empty = read(&[]);
        assert_eq!(empty.r_i8, vec![0]);
        assert_eq!(empty.den, vec![0]);
        // a fifth push wraps: the window is the last 4 values only.
        assert_eq!(read(&[-127, 5, 5, 5, 5]).r_i8, vec![5]);
    }

    /// Independent unpacked reference: +-1 keys/queries as i8 vectors, the
    /// full write history as a Vec, `s = sum q*k` per head, f64 floor.
    struct NaiveHopfield {
        geometry: HopfieldGeometry,
        keys: Vec<Vec<i8>>,
        values: Vec<Vec<i8>>,
    }

    impl NaiveHopfield {
        fn unpack(bits: &[u8], n: usize) -> Vec<i8> {
            (0..n)
                .map(|r| {
                    if (bits[r / 8] >> (r % 8)) & 1 == 1 {
                        1
                    } else {
                        -1
                    }
                })
                .collect()
        }

        fn read(&self, q_bits: &[u8], m: &[u8], rb: &[i8], lut: &[u8; 256]) -> Vec<i8> {
            let g = self.geometry;
            let q = Self::unpack(q_bits, g.key_bits);
            let (dk, dv, l) = (g.d_kh(), g.d_vh(), g.cache_len);
            let window = self.keys.len().min(l);
            let mut out = vec![0i8; g.val_dim];
            for h in 0..g.n_heads {
                let mut zs = Vec::new();
                for age in 0..window {
                    let idx = self.keys.len() - 1 - age;
                    let s: i64 = (0..dk)
                        .map(|d| i64::from(q[h * dk + d]) * i64::from(self.keys[idx][h * dk + d]))
                        .sum();
                    zs.push((i64::from(m[h]) * s + i64::from(rb[h * l + age]), idx));
                }
                let Some(z_max) = zs.iter().map(|z| z.0).max() else {
                    continue;
                };
                let mut den = 0i64;
                let mut acc = vec![0i64; dv];
                for &(z, idx) in &zs {
                    let w = i64::from(lut[(z_max - z).min(255) as usize]);
                    den += w;
                    let v_h = &self.values[idx][h * dv..(h + 1) * dv];
                    for (a, &v) in acc.iter_mut().zip(v_h) {
                        *a += w * i64::from(v);
                    }
                }
                if den > 0 {
                    for j in 0..dv {
                        let r = ((2 * acc[j] + den) as f64 / (2 * den) as f64).floor();
                        out[h * dv + j] = r.clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            out
        }
    }

    #[test]
    fn hopfield_packed_retrieval_matches_naive_unpacked_reference_across_wraparound() {
        let g = HopfieldGeometry {
            cache_len: 8,
            key_bits: 64,
            val_dim: 16,
            n_heads: 4,
            lut_units: 32,
        };
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for (lut, m_hi) in [(hopfield_exp_lut(32), 6u64), (hopfield_exp_lut(4), 40u64)] {
            let mut ring = HopfieldRingState::new(g);
            let mut naive = NaiveHopfield {
                geometry: g,
                keys: Vec::new(),
                values: Vec::new(),
            };
            // split-head: head 0 zero bias, others random.
            let mut rb = vec![0i8; g.n_heads * g.cache_len];
            for v in rb.iter_mut().skip(g.cache_len) {
                *v = (next() % 256) as u8 as i8;
            }
            let m: Vec<u8> = (0..g.n_heads).map(|_| (next() % m_hi) as u8).collect();
            for t in 0..30usize {
                let k: Vec<u8> = (0..g.key_bytes()).map(|_| next() as u8).collect();
                let v: Vec<i8> = (0..g.val_dim)
                    .map(|_| ((next() % 255) as i32 - 127) as i8)
                    .collect();
                let slot = ring.push(&k, &v);
                assert_eq!(slot, t % g.cache_len);
                assert_eq!(ring.head, (t + 1) % g.cache_len);
                assert_eq!(ring.valid_len, (t + 1).min(g.cache_len));
                naive.keys.push(NaiveHopfield::unpack(&k, g.key_bits));
                naive.values.push(v);
                for _ in 0..3 {
                    let q: Vec<u8> = (0..g.key_bytes()).map(|_| next() as u8).collect();
                    let got = hopfield_retrieve(&ring, &q, g.n_heads, &m, &rb, &lut);
                    assert_eq!(got.r_i8, naive.read(&q, &m, &rb, &lut), "t={t}");
                }
                // Reading with the just-written key as query: head scores peak.
                let got = hopfield_retrieve(&ring, &k, g.n_heads, &m, &rb, &lut);
                assert_eq!(got.r_i8, naive.read(&k, &m, &rb, &lut), "self-read t={t}");
            }
        }
    }

    fn hopfield_test_topology() -> StateTopology {
        StateTopology {
            d_model: 48,
            d_ff: 96,
            n_blocks: 5,
            state_slots: 48,
            vocab: 64,
            n_experts: 4,
            logit_paging: LogitPaging::SinglePage,
        }
    }

    const HOPFIELD_TEST_GEOMETRY: HopfieldGeometry = HopfieldGeometry {
        cache_len: 8,
        key_bits: 64,
        val_dim: 16,
        n_heads: 4,
        lut_units: 32,
    };

    fn hopfield_test_checkpoint(seed: u64) -> StateCheckpoint {
        let topo = hopfield_test_topology();
        let base = synthetic_ternary_norm_moe_state_checkpoint(topo, seed);
        let band = topo.state_slots / 4;
        let decay: Vec<u16> = (0..topo.state_slots)
            .map(|s| [128u16, 224, 248, 252][(s / band).min(3)])
            .collect();
        let base = StateCheckpoint::new_moe(
            topo,
            base.embedding.clone(),
            base.state_in.clone(),
            base.state_out.clone(),
            decay,
            base.blocks.clone(),
        )
        .expect("extended-decay 5-block MoE checkpoint");
        let h =
            synthetic_hopfield_checkpoint(topo.d_model, HOPFIELD_TEST_GEOMETRY, 2, &[2, 4], seed);
        base.with_hopfield(h).expect("hopfield attaches")
    }

    #[test]
    fn hopfield_first_token_reads_back_its_own_value_at_age_zero_on_both_reads() {
        let ck = hopfield_test_checkpoint(5);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut st = lowered.zero_state();
        let mut ring = lowered.new_hopfield_state().expect("hopfield model");
        let t = lowered.step(7, &mut st, Some(&mut ring));
        let ht = t.hopfield.as_ref().expect("hopfield trace");
        let w = ht.write.as_ref().expect("write");
        assert_eq!(w.after_block, 2);
        assert_eq!((w.slot, w.valid_len_after), (0, 1));
        assert_eq!(ht.reads.len(), 2);
        let (r2, r4) = (&ht.reads[0], &ht.reads[1]);
        assert_eq!((r2.after_block, r4.after_block), (2, 4));
        // block-2 read uses the SAME q as the write (include_self).
        assert_eq!(r2.q, w.q);
        // single visible entry: den = EXP_LUT[0] per head, r == v exactly.
        for r in [r2, r4] {
            assert_eq!(r.valid_len, 1);
            assert_eq!(r.retrieval.den, vec![255u32; 4]);
            assert_eq!(r.retrieval.r_i8, w.v_i8);
        }
        // block 4's read reads a FRESH norm of the post-block-4 residual.
        let mut s = IntForwardStats::new();
        assert_eq!(r4.q, int_norm_quant24(&r4.x_before, &mut s));
        // residual bookkeeping: x_after = wrap(x_before + y_resid_lut[y+127]).
        for r in [r2, r4] {
            for ((&xb, &xa), &p) in r.x_before.iter().zip(&r.x_after).zip(&r.y_act) {
                let d = i32::from(lowered.y_resid_lut[(i32::from(p) + QMAX) as usize]);
                assert_eq!(xa, wrap_i24(xb + d));
            }
            assert_eq!(r.x_after, t.block_residuals[r.after_block]);
        }
        // the write's value is the pinned W_v epilogue on the exact dot.
        let hf = lowered.hopfield.as_ref().expect("lowered hopfield");
        for (row, (&dot, &v)) in w.v_dot.iter().zip(&w.v_i8).enumerate() {
            let m = f64::from(hf.w_v.scale_raw(row)) * f64::from(dot);
            let p = (m / 256.0).round_ties_even().clamp(-127.0, 127.0);
            assert_eq!(f64::from(v), p);
        }
        assert!(ht.reads.iter().any(|r| r.y_act.iter().any(|&y| y != 0)));
    }

    #[test]
    fn hopfield_int_forward_wraps_the_ring_and_matches_independent_replay() {
        let ck = hopfield_test_checkpoint(9);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let hf = lowered.hopfield.as_ref().expect("hopfield").clone();
        let mut st = lowered.zero_state();
        let mut ring = lowered.new_hopfield_state().expect("ring");
        let mut naive = NaiveHopfield {
            geometry: HOPFIELD_TEST_GEOMETRY,
            keys: Vec::new(),
            values: Vec::new(),
        };
        let mut tok = 1usize;
        let n = 21usize;
        let mut tokens = Vec::new();
        for i in 0..n {
            tokens.push(tok);
            let t = lowered.step(tok, &mut st, Some(&mut ring));
            let ht = t.hopfield.as_ref().expect("trace");
            let w = ht.write.as_ref().expect("write");
            assert_eq!(w.slot, i % 8);
            assert_eq!(w.valid_len_after, (i + 1).min(8));
            assert_eq!(w.k_bits, hopfield_pack_sign_bits(&hf.w_k, &w.q));
            naive.keys.push(NaiveHopfield::unpack(&w.k_bits, 64));
            naive.values.push(w.v_i8.clone());
            for (r, reader) in ht.reads.iter().zip(&hf.readers) {
                assert_eq!(r.q_bits, hopfield_pack_sign_bits(&reader.w_q, &r.q));
                assert_eq!(
                    r.retrieval.r_i8,
                    naive.read(
                        &r.q_bits,
                        &reader.score_mult_u8,
                        &reader.recency_bias_i8,
                        &hf.exp_lut_u8
                    ),
                    "token {i} read after block {}",
                    r.after_block
                );
            }
            tok = t.argmax_full;
        }
        assert_eq!(ring.head, n % 8);
        assert_eq!(ring.valid_len, 8);

        // prefill == stepping, and is deterministic.
        let mut st2 = lowered.zero_state();
        let mut ring2 = lowered.new_hopfield_state().expect("ring");
        let last = lowered
            .prefill(&tokens, &mut st2, Some(&mut ring2))
            .expect("non-empty");
        assert_eq!(st2, st);
        assert_eq!(ring2, ring);
        assert_eq!(last.argmax_full, tok);

        // the memory measurably changes the model: same weights minus Hopfield.
        let plain = IntStateLoweredModel {
            hopfield: None,
            ..lowered.clone()
        };
        let mut st3 = plain.zero_state();
        let mut differs = false;
        let mut st4 = lowered.zero_state();
        let mut ring4 = lowered.new_hopfield_state().expect("ring");
        for &tk in &tokens {
            let a = plain.forward_at(tk, &mut st3);
            let b = lowered.step(tk, &mut st4, Some(&mut ring4));
            differs |= a.logits != b.logits;
        }
        assert!(differs, "Hopfield reads must change the logits");
    }

    #[test]
    fn hopfield_f32_and_int_forwards_mostly_agree_on_a_multi_token_sequence() {
        // Not a strict gate (the int path rounds the residual/norm); catches
        // gross porting errors in placement, packing, and scaling.
        let ck = hopfield_test_checkpoint(13);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let topo = ck.topology();
        let mut fs = vec![0.0f32; topo.state_slots];
        let mut is = lowered.zero_state();
        let mut f_ring = ck.hopfield().expect("hopfield").new_state();
        let mut i_ring = lowered.new_hopfield_state().expect("ring");
        let n = 48usize;
        let mut agree = 0usize;
        let mut tok = 3usize;
        for _ in 0..n {
            let fl = f32_state_forward_hopfield_at(&ck, tok, &mut fs, Some(&mut f_ring));
            let it = lowered.step(tok, &mut is, Some(&mut i_ring));
            let f_arg = fl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))
                .map(|(i, _)| i)
                .expect("nonempty");
            agree += usize::from(f_arg == it.argmax_full);
            tok = it.argmax_full;
        }
        assert_eq!(
            (f_ring.head, f_ring.valid_len),
            (i_ring.head, i_ring.valid_len)
        );
        let total_bits = f_ring.keys.len() * 8;
        let same_bits: u32 = f_ring
            .keys
            .iter()
            .zip(&i_ring.keys)
            .map(|(a, b)| 8 - (a ^ b).count_ones())
            .sum();
        assert!(
            same_bits as usize * 4 >= total_bits * 3,
            "f32/int key-bit agreement too low: {same_bits}/{total_bits}"
        );
        let close_vals = f_ring
            .values
            .iter()
            .zip(&i_ring.values)
            .filter(|(a, b)| (i16::from(**a) - i16::from(**b)).abs() <= 8)
            .count();
        assert!(
            close_vals * 4 >= f_ring.values.len() * 3,
            "f32/int value agreement too low: {close_vals}/{}",
            f_ring.values.len()
        );
        eprintln!(
            "hopfield f32/int: argmax {agree}/{n}, key bits {same_bits}/{total_bits}, \
             values within 8: {close_vals}/{}",
            f_ring.values.len()
        );
        assert!(
            agree * 2 >= n,
            "int/f32 argmax agreement suspiciously low with Hopfield memory: {agree}/{n}"
        );
    }

    #[test]
    fn step_api_is_byte_identical_to_forward_at_without_hopfield() {
        let ck = synthetic_ternary_norm_moe_state_checkpoint(hopfield_test_topology(), 4);
        assert!(ck.hopfield().is_none());
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert!(lowered.hopfield.is_none());
        assert!(lowered.new_hopfield_state().is_none());
        let mut a = lowered.zero_state();
        let mut b = lowered.zero_state();
        let mut fs_a = vec![0.0f32; 48];
        let mut fs_b = vec![0.0f32; 48];
        for tok in [1usize, 5, 9, 33, 2] {
            let ta = lowered.forward_at(tok, &mut a);
            let tb = lowered.step(tok, &mut b, None);
            assert_eq!(ta.logits, tb.logits);
            assert_eq!(ta.block_residuals, tb.block_residuals);
            assert!(tb.hopfield.is_none());
            assert_eq!(
                f32_state_forward_at(&ck, tok, &mut fs_a),
                f32_state_forward_hopfield_at(&ck, tok, &mut fs_b, None)
            );
        }
        assert_eq!(a, b);
    }

    #[test]
    #[should_panic(expected = "Hopfield memory")]
    fn forward_without_a_ring_on_a_hopfield_model_fails_loud() {
        let ck = hopfield_test_checkpoint(2);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let mut st = lowered.zero_state();
        let _ = lowered.forward_at(1, &mut st);
    }

    #[test]
    fn hopfield_validation_rejects_bad_geometry_placement_and_tables() {
        let topo = hopfield_test_topology();
        let base = synthetic_ternary_norm_moe_state_checkpoint(topo, 6);
        let good = synthetic_hopfield_checkpoint(48, HOPFIELD_TEST_GEOMETRY, 2, &[2, 4], 6);
        assert!(base.clone().with_hopfield(good.clone()).is_ok());
        let reject = |h: HopfieldCheckpoint, why: &str| {
            assert!(
                matches!(
                    base.clone().with_hopfield(h),
                    Err(StateModelError::Hopfield { .. })
                ),
                "{why} must be rejected"
            );
        };
        let mut h = good.clone();
        h.write_after_block = 5;
        reject(h, "write after a missing block");
        let mut h = good.clone();
        h.readers[0].after_block = 1;
        reject(h, "reader before the writer");
        let mut h = good.clone();
        h.readers[1].after_block = 2;
        reject(h, "duplicate reader placement");
        let mut h = good.clone();
        h.readers[1].after_block = 5;
        reject(h, "reader after a missing block");
        let mut h = good.clone();
        h.readers[0].score_mult_u8[3] = 128;
        reject(h, "score multiplier > 127");
        let mut h = good.clone();
        h.w_k[7] = 2;
        reject(h, "non-ternary w_k");
        let mut h = good.clone();
        h.readers[1].w_q[0] = -2;
        reject(h, "non-ternary w_q");
        let mut h = good.clone();
        h.readers[0].recency_bias_i8.pop();
        reject(h, "short recency bias");
        let mut h = good.clone();
        h.readers[0].score_mult_u8.pop();
        reject(h, "short score multipliers");
        let mut h = good.clone();
        h.geometry.n_heads = 8;
        h.geometry.key_bits = 96; // 96 bits / 8 heads = 12: not byte aligned
        reject(h, "unaligned per-head key bits");
        let mut h = good;
        h.w_v = TernaryLayer::new(16, 47, vec![0; 16 * 47], vec![1; 16]).expect("layer");
        reject(h, "w_v fan-in mismatch");
    }
}
