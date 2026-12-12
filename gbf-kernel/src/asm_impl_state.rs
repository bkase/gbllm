//! One-token and multi-token forward-pass ROM builders for the LinearState
//! stateful bring-up, generalized to a **parameterized topology** (d_model,
//! d_ff, n_blocks, state_slots, vocab) so the same builder serves the arm-B
//! d64/ff128/4blk/slots64 checkpoint and the S8 distilled
//! d192/ff384/6blk/slots192 student the moment its export lands.
//!
//! Builds a banked MBC5 ROM that computes the canonical integer semantics of
//! [`crate::state_model_ref::IntStateLoweredModel::forward`] — including the
//! exact integer recurrence — for one charset id poked into WRAM by the
//! host, and leaves every semantic checkpoint the topology's WRAM budget
//! allows (state-block norm/acc/state/y dumps, block-0 dumps, final norm,
//! i24 logits, argmax, and the persistent state vector itself) in WRAM for
//! byte-exact comparison against the host evaluator.
//!
//! # Parameterization (vs the fixed d64 bring-up)
//!
//! - **WRAM map**: [`StateWramLayout::plan`] computes every buffer address
//!   from the topology and **asserts the 8 KiB budget**, failing loudly
//!   ([`ModelRomError::WramOverflow`]) instead of silently colliding.
//!   When the full debug surface does not fit it degrades in documented
//!   steps: first the per-block residual dumps are dropped (the final
//!   residual is still gated directly from the live `x` buffer), then the
//!   norm `|x|` scratch and the state out-projection accumulators overlay
//!   the matvec accumulator arena (disjoint lifetimes; the out-acc dump
//!   segment is skipped because the FFN accumulators overwrite it).
//! - **Accumulator widths**: matvecs whose structural per-row bound escapes
//!   i16 (the d192 down projection at fan-in 384) get column-segmented
//!   weight code with 3-byte accumulators and a widened epilogue
//!   (`down_ep24w`); everything else keeps the proven i16 V3 chunks. The
//!   decision comes from [`IntStateLoweredModel::lower`].
//! - **Banked tables**: the embedding, tied-head, and state out-projection
//!   tables split across banks with power-of-two row strides; per-row scale
//!   and decay tables move from bank 0 into a dedicated **params bank** so
//!   the driver bank cannot overflow at large topologies.
//! - **Bank count**: up to 512 MBC5 banks; bank switches past 255 write
//!   the ROMB1 high-bit register.
//! - **Norm**: `mean = floor(ss / d_model)` runs as shift-only when
//!   `d_model` is a power of two (the pinned d64 behavior, bit-identical)
//!   and as shift + odd-constant byte-serial division otherwise (d192:
//!   `>> 6` then `/ 3`).
//!
//! The **state vector lives in WRAM at `layout.state`** (`state_slots` x
//! i32 LE, two's complement) and persists across tokens: the one-token ROM
//! never initializes it (the host pokes it), while the multi-token ROM
//! zeroes it once before the generation loop and then lets it evolve
//! on-device for the whole run.
//!
//! Decode: argmax is the default (planv0 v0 decode pin). The sampling
//! variant additionally emits the integer top-k/temperature sampler pinned
//! in [`crate::decode`] and feeds the sampled id back; argmax is still
//! computed and dumped.

use std::collections::BTreeMap;

use gbf_asm::encoder::{EncodedSection, encode_instr};
use gbf_asm::isa::{
    AluSrc8, BitIndex, CbTarget, Cond, HighDirectOffset, IncDec8Target, Instr, Reg8, Reg16Addr,
    Reg16Data, Reg16Stack,
};
use gbf_asm::layout::{AddressSpace, BankIndex, LayoutPlan, PlacedSection};
use gbf_asm::rom::{CartridgeHeader, ENTRY_POINT, MbcType, RamSize, RomSize, assemble_rom};
use gbf_asm::section::SectionId;

use crate::asm_impl_model::{
    BANK_BYTES, CHUNK_ENTRY, DIV_NUM, IPTR, LANE, MBC5_ROMB0, MBC5_ROMB1, MODEL_STACK_TOP,
    ModelAsm, ModelRomError, ROWCNT, SIGN, SPSAVE, SPTR, V2_MATRIX_END_WIDE, V2_ROW_END_WIDE,
    V2_SEG_MID, V2_TABLE_LEN, XPTR, a_from, a_to, abs_de_store_sign, build_matvec_chunks_at,
    build_matvec_chunks_wide, build_matvec_stream_i16, build_matvec_stream_wide, emit_copy_bytes,
    emit_mul16, emit_mul16x8, emit_udiv254, ld_r_imm, ld_rr, ld16, load_de_via_ptr, mem_add,
    mem_copy, mem_shl1, mem_shr1, mem_sub_into, smallest_rom_size, zero_mem,
};
use crate::state_model_ref::{AccWidth, HopfieldGeometry, IntStateLoweredModel, StateTopology};

#[path = "asm_impl_state_hopfield.rs"]
mod hopfield;
pub(crate) use hopfield::{FirstWrite, emit_ring_reset};
pub use hopfield::{HOPFIELD_HRAM_Q, HopfieldWram};

/// Bank-0 driver window capacity in bytes: the driver is assembled at
/// [`ENTRY_POINT`] and must end before the switchable-bank chunk entry at
/// [`CHUNK_ENTRY`] (the build fails loudly with
/// [`ModelRomError::DriverOverflowsBank0`] past this bound). Exposed so
/// evidence runners can report the real headroom.
pub const STATE_DRIVER_BANK_CAPACITY: usize = CHUNK_ENTRY as usize - ENTRY_POINT as usize;

/// First SRAM byte owned by the full-logit head. The first 256 bytes of the
/// 8 KiB MBC5 SRAM window stay reserved for the emulator/device harness.
pub const SRAM_FULL_LOGITS_BASE: u16 = 0xA100;
/// Bytes available after the harness reservation in one 8 KiB SRAM bank.
pub const SRAM_FULL_LOGITS_CAPACITY: usize = 0x1F00;

/// Storage strategy for a wide-vocabulary paged head.
///
/// This is a post-model-lowering, pre-ROM-layout machine-code emission choice:
/// both variants consume the same page-major head-weight ROM banks and produce
/// the same i24 logits, argmax, and top-k heap. `WramStreamed` is the legacy
/// path. `SramFull` trades an 8 KiB MBC5 SRAM requirement for a lossless loop
/// interchange: each lane's 768-byte product LUT is built once, then applied
/// to every output page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PagedHeadStorage {
    /// Reuse one 256-byte WRAM logit page and rebuild every lane LUT per page.
    #[default]
    WramStreamed,
    /// Materialize all i24 logits in MBC5 SRAM, then fold them page-by-page.
    SramFull,
}

// ---------------------------------------------------------------------------
// fixed WRAM anchors (topology-independent)
// ---------------------------------------------------------------------------

/// Activation buffer base (u8 zero point 128). Fixed and page-aligned: the
/// head routine indexes it single-page and the weight chunks embed it as
/// their pop-stream seed. Must hold max(d_model, d_ff) bytes below the
/// shared scratch page at [`SCRATCH_A_BASE`].
pub const S_ACT_BASE: u16 = 0xC000;
/// Shared dense scratch page A (asm_impl_model consts: SPSAVE, MUL_R, ...).
const SCRATCH_A_BASE: u16 = 0xC280;
const SCRATCH_A_END: u16 = 0xC2E0;

// control bytes (fixed block right after scratch A)
/// Input context id; the host pokes this before running.
pub const S_INPUT_ADDR: u16 = 0xC2E0;
/// Argmax id.
pub const S_ARGMAX_ADDR: u16 = 0xC2E1;
/// Done flag (1 when the run is complete).
pub const S_DONE_ADDR: u16 = 0xC2E2;
/// Multi-token loop counter.
pub const S_TOKEN_IDX_ADDR: u16 = 0xC2E3;
/// Sampled id for the current token (sampling variant only).
pub const S_SAMPLED_ADDR: u16 = 0xC2E4;
/// XorShift16 RNG state (2 bytes LE; host pokes the seed; 0 -> 1 on entry).
pub const S_RNG_ADDR: u16 = 0xC2E6;
/// Selected MoE expert index for the current block (u8). Written by the ROM
/// fixed-point router at each MoE block; read by the runtime expert dispatch.
/// Reused per block. Zero/unused on dense (non-MoE) models.
pub const S_EXPERT_SEL_ADDR: u16 = 0xC2E8;
/// High byte of the current input token id (wide-vocab subword models). The
/// low byte lives at [`S_INPUT_ADDR`]; together they form the u16 embedding
/// index. Written by the wide-id feedback loop under [`LogitPaging::Paged`].
/// Always 0 on the charset [`LogitPaging::SinglePage`] path (ids < 256), so the
/// SinglePage embedding lookup / feedback stays byte-identical.
pub const S_INPUT_HI_ADDR: u16 = 0xC2E9;
/// High byte of the PICKED id (sampler `S_SAMPLED_ADDR` low byte, or the
/// paged-argmax `S_ARGMAX_ADDR` low byte — only one epilogue runs per ROM) for
/// the current token (wide-vocab). Together with the low byte it is the u16
/// token id the subword render table indexes and the wide-id feedback loop
/// re-embeds. Zero on the charset SinglePage path.
pub const S_SAMPLED_HI_ADDR: u16 = 0xC2EA;
const CTRL_END: u16 = 0xC2EB;

// scratch page B (state-ROM-owned; fixed block 0xC300..0xC3C0)
const NORM_SS7: u16 = 0xC300; // 7 bytes sum of squares
const ISQ_IN6: u16 = 0xC308; // 6 bytes
const ISQ_REM6: u16 = 0xC310; // 6 bytes
const ISQ_T16: u16 = 0xC318; // 6 bytes
const ISQ_ROOT6: u16 = 0xC320; // 6 bytes
const NORM_R3: u16 = 0xC328; // 3 bytes (rms raw)
const NORM_D5: u16 = 0xC330; // 5 bytes (8r)
const NORM_D25: u16 = 0xC338; // 5 bytes (16r)
const DIV5_NUM: u16 = 0xC340; // 5 bytes
const DIV5_T1: u16 = 0xC348; // 5 bytes
const DIV5_T2: u16 = 0xC350; // 5 bytes
const SQ_T: u16 = 0xC358; // 4 bytes squaring temp
const ST_H: u16 = 0xC360; // 4 bytes state temp
const ST_P: u16 = 0xC368; // 5 bytes decay product
const ST_M: u16 = 0xC370; // 4 bytes delta m
const SIGN2: u16 = 0xC378; // 1 byte (state sign)
const HI8: u16 = 0xC379; // 1 byte (norm squaring high byte)
const DPTR: u16 = 0xC37A; // 2 bytes decay table pointer
const HPTR: u16 = 0xC37C; // 2 bytes state pointer
// T-MAC 4x2-bit plane SRAM head HRAM scratch (0xFF90..=0xFFAC, 3-cycle LDH).
// Disjoint from WRAM/stack; live only during the SramFull head epilogue.
const HRAM_TMAC_Q: u8 = 0x90; // 16 bytes: 4 x (q_i: i16 LE, -q_i: i16 LE)
const HRAM_TMAC_OUT_LO: u8 = 0xA0; // 2 bytes: SRAM logit output cursor
const HRAM_TMAC_OUT_HI: u8 = 0xA1;
const HRAM_TMAC_ROW_LO: u8 = 0xA2; // 2 bytes: DJNZ row counter (or group counter in LUT build)
const HRAM_TMAC_ROW_HI: u8 = 0xA3;
const HRAM_TMAC_H0: u8 = 0xA4; // 3 bytes: Horner i24 accumulator / C_off fill bytes
const HRAM_TMAC_H1: u8 = 0xA5;
const HRAM_TMAC_H2: u8 = 0xA6;
const HRAM_TMAC_LANE: u8 = 0xAB; // 1 byte: group lane cursor during tile LUT build
const HRAM_TMAC_PAGE: u8 = 0xAC; // 1 byte: destination SRAM page cursor during tile LUT build
// T-MAC FFN + shared-table `ternary_norm` router HRAM scratch (0xFF90..=0xFFAF).
// Disjoint lifetime from the SramFull head epilogue (which runs after all FFN blocks).
const HRAM_TMAC_ACT_LO: u8 = 0xA0; // 2 bytes: WRAM activation pointer into l.act
const HRAM_TMAC_ACT_HI: u8 = 0xA1;
const HRAM_TMAC_CNT: u8 = 0xA2; // 1 byte: group loop counter during FFN LUT build
const HRAM_TMAC_FFN_OUT_LO: u8 = 0xA4; // 2 bytes: WRAM accumulator cursor into l.acc
const HRAM_TMAC_FFN_OUT_HI: u8 = 0xA5;
const HRAM_TMAC_FFN_PAGE: u8 = 0xA6; // 1 byte: logical group index j during FFN LUT build
const HRAM_TMAC_BANK_LO: u8 = 0xA7; // 2 bytes: current 9-bit weight stream ROM bank
const HRAM_TMAC_BANK_HI: u8 = 0xA8;
const HRAM_TMAC_REM_LO: u8 = 0xA9; // 2 bytes: DJNZ row counter for T-MAC FFN tile
const HRAM_TMAC_REM_HI: u8 = 0xAA;
const HRAM_TMAC_BEST_LO: u8 = 0xAB; // 2 bytes: best signed i16 score in ternary_norm router
const HRAM_TMAC_BEST_HI: u8 = 0xAC;
const HRAM_TMAC_BEST_E: u8 = 0xAD; // 1 byte: best expert index in ternary_norm router
const HRAM_TMAC_CUR_E: u8 = 0xAE; // 1 byte: current expert index in ternary_norm router
// Sticky across one T-MAC tile build, including any shared router and
// Hopfield projections. Nonzero means at least one group needs both bytes.
const HRAM_TMAC_WIDE: u8 = 0xAF;
// norm24 doubling carry and quarter-square mul16x8 scratch, disjoint from T-MAC.
const HRAM_N24_T3: u8 = 0xB3;
const HRAM_QSQ_X: u8 = 0xB4; // 1 byte: multiplier x in quarter-square mul16x8
const HRAM_QSQ_LO: u8 = 0xB5; // 1 byte: low product byte P0_lo
const HRAM_QSQ_MID: u8 = 0xB6; // 1 byte: P0_hi carry byte
const HRAM_QSQ_HI: u8 = 0xB7; // 1 byte: Q_hi temp for P1
/// Fixed ROM0 base for the 2 KiB quarter-square multiply tables (`Q_lo`, `Q_hi`,
/// `R_lo`, `R_hi`, 512 bytes each at `$3800..$3FFF`). Enabled when `uses_qsq_rom0()`.
const QSQ_ROM0_BASE: u16 = 0x3800;
/// Fixed ROMX address inside `isqrt_bank` (`$6000..$7FFF`, 8 KiB) for the direct
/// 3-byte square table covering `|x| < 2048` (`8 * 1024 B`, 3 byte-planes/block).
const SQ2048_BANK_ADDR: u16 = 0x6000;
const OEP_A: u16 = 0xC388; // 5 bytes out-epilogue product
const YPTR: u16 = 0xC394; // 2 bytes y dump pointer
const SC2: u16 = 0xC396; // 2 bytes out-epilogue scale

const CHUNK_CNT: u16 = 0xC39A; // 1 byte chunk-run loop counter
const CHUNK_BANK: u16 = 0xC39C; // 2 bytes chunk-run bank number (lo, hi)
// V2 dispatch scratch (only live during a `matvec_v2` walk; the handlers never
// touch anything else here). CHUNK_BANK doubles as the V2 stream bank; SPSAVE
// holds the caller's return-address stack while SP walks the activations.
const WV2_ACC: u16 = 0xC384; // 3 bytes wide (i24) row accumulator (free gap)
const WV2_OUT: u16 = 0xC39E; // 2 bytes output pointer (free gap after CHUNK_BANK)

// MoE fixed-point router scratch (same fixed page; live only during the router
// routine, which runs at each MoE block BEFORE norm24/up-matvec touch `l.acc`
// and long before the sampling decode uses this page — disjoint lifetimes, so
// these overlay the sampling-decode scratch below). The wide i64 accumulators
// (running acc, product magnitude, argmax best) and the per-rank hidden_q live
// in the matvec accumulator arena `l.acc`; only these small pointers/counters
// live in the fixed page.
const RT_XPTR: u16 = 0xC3A0; // 2 bytes residual (x_i24) pointer
const RT_WPTR: u16 = 0xC3A2; // 2 bytes weight (win_q/wout_q) pointer
const RT_CCNT: u16 = 0xC3A4; // 1 byte inner column counter (d_model or rank)
const RT_SIGN: u16 = 0xC3A5; // 1 byte running term sign (0 = +, 1 = -)
const RT_K: u16 = 0xC3A6; // 1 byte rank / expert loop counter
const RT_BESTE: u16 = 0xC3A7; // 1 byte argmax best expert index
const RT_ROFF: u16 = 0xC3A8; // 2 bytes router-table base (CHUNK_ENTRY + off)
const RT_SIGN2: u16 = 0xC3AA; // 1 byte second operand sign (x / hidden_q)
const RT_E: u16 = 0xC3AB; // 1 byte expert loop counter (phase 2)
const RT_HAVE: u16 = 0xC3AC; // 1 byte "argmax seeded" flag
// Cached dispatch entry for the selected expert (12 bytes: up_bank, up_bc,
// up_scale, down_bank, down_bc, down_scale — all 16-bit LE). Read from the
// bank-0 `moe_disp_b{block}` table after the router picks EXPERT_SEL; survives
// the up/down matvec + epilogue calls (they touch only lower scratch).
const RT_DISP: u16 = 0xC3AD; // MOE_DISP_ENTRY bytes (cached selected-expert entry)
/// Bytes per MoE dispatch-table entry (see the `disp_data` build): up_bank,
/// up_bc, up_scale, down_bank, down_bc, down_scale, scale_bank — each u16 LE.
const MOE_DISP_ENTRY: usize = 14;

// sampling-decode scratch (same fixed page)
const SMP_M: u16 = 0xC3A0; // 3 bytes max logit (hi byte sign-flipped)
const SMP_BEST: u16 = 0xC3A4; // 3 bytes pass best (hi byte sign-flipped)
const SMP_BESTID: u16 = 0xC3A7; // 1 byte
const SMP_D: u16 = 0xC3A8; // 3 bytes d = max - best (u24)
const SMP_P: u16 = 0xC3B0; // 5 bytes d * scale product
const SMP_TOT: u16 = 0xC3B6; // 2 bytes weight total
const SMP_THR: u16 = 0xC3B8; // 2 bytes draw threshold
const SMP_CUM: u16 = 0xC3BA; // 2 bytes cumulative weight
const SMP_PASS: u16 = 0xC3BC; // 1 byte pass counter
const SMP_RT: u16 = 0xC3BE; // 2 bytes rng shift temp
const SCRATCH_B_END: u16 = 0xC3C0;

/// Stack arena: SP starts at [`MODEL_STACK_TOP`] (0xDFF0) and the driver's
/// call depth stays shallow; everything above this line is stack-owned.
const STACK_ARENA_BASE: u16 = 0xDF00;
/// End of the WRAM arena (echo RAM above).
const WRAM_END: u16 = 0xE000;
/// Stack top (grows down; well above every buffer).
pub const S_STACK_TOP: u16 = MODEL_STACK_TOP;

// ---------------------------------------------------------------------------
// WRAM layout (topology-driven)
// ---------------------------------------------------------------------------

/// Shell-owned WRAM block (allocated only for the interactive shell ROM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShellWram {
    /// Prompt buffer page base (`lo(addr) == index`).
    pub prompt: u16,
    pub plen: u16,
    pub submit: u16,
    pub kbcur: u16,
    pub joy_cur: u16,
    pub joy_prev: u16,
    pub widx: u16,
    pub gcount: u16,
    pub tcur: u16,
    pub tfull: u16,
    pub ui_row: u16,
    /// End of the zero-initialized shell block `[prompt, end)`.
    pub end: u16,
}

/// T-MAC row batch between Pocket Oracle checkpoints (power of two, <= 128).
const TMAC_UI_BATCH_ROWS: usize = 32;

/// Maximum MoE blocks whose routed expert the Pocket Oracle shell displays.
pub const UI_TEL_MAX_BLOCKS: usize = 8;

impl ShellWram {
    /// Pocket Oracle telemetry: number of MoE blocks routed in the current
    /// pass (`0..=n_blocks`, reset by the shell at every token boundary).
    #[must_use]
    pub const fn ui_tel_routed(&self) -> u16 {
        self.prompt + 0x68
    }

    /// Pocket Oracle telemetry: `EXPERT_SEL` captured right after block
    /// `b`'s router (`UI_TEL_MAX_BLOCKS` bytes, indexed by block).
    #[must_use]
    pub const fn ui_tel_experts(&self) -> u16 {
        self.prompt + 0x69
    }
}

/// Paged-epilogue WRAM block (allocated ONLY when
/// `topology.logit_paging == Paged`). One extra page holds the running top-1
/// argmax id, the top-k heap, and the finalized candidate id/weight arrays; the
/// single 256-byte logit page at [`StateWramLayout::logits`] is reused per
/// output-page. SinglePage layouts leave this `None`, so their WRAM map and ROM
/// bytes are byte-identical to before paging existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedSampler {
    /// Page base (page-aligned; 0x200 bytes reserved).
    pub page: u16,
    /// Running top-1 argmax id (u16 LE, global id up to `LOGIT_PAGED_VOCAB_MAX`).
    pub argmax16: u16,
    /// Running top-1 best logit (i24 LE, 3 bytes; sign-flipped top byte in the
    /// compare, mirrored to plain i24 for the gate).
    pub best_logit: u16,
    /// Heap logits (`HEAP_K_MAX` * 3 bytes LE i24).
    pub heap_logit: u16,
    /// Heap ids (`HEAP_K_MAX` * 2 bytes LE u16).
    pub heap_id: u16,
    /// Live heap entry count (u8).
    pub heap_count: u16,
    /// Finalized candidate ids in selection order (`HEAP_K_MAX` * 2 bytes u16).
    pub samp_ids: u16,
    /// Finalized candidate weights (`HEAP_K_MAX` bytes u8).
    pub samp_wts: u16,
    /// Per-output-page loop scratch (all inside the paged page):
    /// page index (u8), page length (u8), page base id (u16 LE).
    pub pg_idx: u16,
    pub pg_len: u16,
    pub pg_base: u16,
    /// Scratch for heap offer: candidate id (u16), candidate logit (i24
    /// sign-flipped top byte), the worst-slot index (u8), worst logit (i24).
    pub cand_id: u16,
    pub cand_logit: u16,
    pub worst_idx: u16,
    pub worst_logit: u16,
    /// 2-byte scratch for the heap comparator's "other" id (kept distinct from
    /// `best_logit`, which holds the persistent running top-1 logit).
    pub heap_scratch_id: u16,
}

/// The complete topology-driven WRAM map for one stateful ROM, plus the
/// budget facts the evidence report cites. Every buffer the runner pokes or
/// peeks comes from here — nothing about buffer placement is hard-coded
/// beyond the fixed scratch/control anchors documented above.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateWramLayout {
    pub topology: StateTopology,
    pub down_width: AccWidth,
    /// Matvec input activations (u8 zp128), fixed at [`S_ACT_BASE`].
    pub act: u16,
    /// Matvec raw accumulator arena (i16 LE, or 3-byte LE rows for the wide
    /// down projection).
    pub acc: u16,
    /// |x| buffer for the widened norm (u24 LE x d_model). May equal `acc`
    /// (overlay; disjoint lifetimes).
    pub absx: u16,
    /// State out-projection raw accumulators (i32 LE x d_model). May equal
    /// `acc` (overlay); see `sacc_separate`.
    pub sacc: u16,
    /// True when `sacc` survives to the end of the token (peekable gate
    /// segment); false when it overlays the matvec arena.
    pub sacc_separate: bool,
    /// Residual vector x (i24 LE x d_model).
    pub x: u16,
    /// Persistent recurrent state (i32 LE two's complement x state_slots).
    pub state: u16,
    /// Head per-lane product LUT pages (lo / hi / sign-extension).
    pub lut_lo_page: u16,
    /// i24 LE logits x vocab (page-aligned; single page).
    pub logits: u16,
    /// Multi-token output ring (page-aligned, 256 tokens).
    pub out: u16,
    /// Top-k sampler tables (one page): used flags, candidate ids, weights.
    pub samp_used: u16,
    pub samp_ids: u16,
    pub samp_wts: u16,
    /// State-block norm output dump (u8 zp128 x d_model).
    pub dump_snorm: u16,
    /// State in-projection accumulator dump (i16 LE x state_slots).
    pub dump_inacc: u16,
    /// State-block y activation dump (u8 zp128 x d_model).
    pub dump_yact: u16,
    /// Block-0 norm output dump.
    pub dump_norm0: u16,
    /// Block-0 up accumulator dump (i16 LE x d_ff).
    pub dump_upacc0: u16,
    /// Block-0 GELU activation dump (d_ff bytes).
    pub dump_gelu0: u16,
    /// Block-0 down accumulator dump (2- or 3-byte rows per `down_width`).
    pub dump_downacc0: u16,
    /// Final norm output dump (u8 zp128 x d_model).
    pub dump_qdump: u16,
    /// Per-block residual dumps (stride 3 * d_model), when the budget holds
    /// them; the final residual is always gated from the live `x` buffer.
    pub xdump: Option<u16>,
    /// Shell block (interactive shell variant only).
    pub shell: Option<ShellWram>,
    /// Paged-epilogue block (`Some` only when `logit_paging == Paged`).
    pub paged: Option<PagedSampler>,
    /// Hopfield ring/retrieval scratch (`Some` only for a model carrying a
    /// Hopfield memory). Allocated after every other buffer, so layouts of
    /// models without Hopfield memory are byte-identical to before it existed.
    pub hopfield: Option<HopfieldWram>,
    /// True when the token loop emits the gate-peek dump copies. False only for
    /// the production (`DumpLevel::None`) layout, where every `dump_*` peek
    /// address aliases the live `dump_yact` scratch and the copies are skipped.
    pub dumps_enabled: bool,
    /// Total bytes allocated (excluding gaps), for the budget report.
    pub bytes_allocated: usize,
    /// Named allocations, for the untouched-WRAM gate.
    allocations: Vec<(u16, u16)>,
}

/// Bump allocator over the non-reserved WRAM regions.
struct WramBump {
    /// (cursor, end) free regions in address order.
    regions: Vec<(u16, u16)>,
    allocations: Vec<(u16, u16)>,
    bytes: usize,
}

impl WramBump {
    fn new(regions: Vec<(u16, u16)>) -> Self {
        Self {
            regions,
            allocations: Vec::new(),
            bytes: 0,
        }
    }

    /// Allocate `len` bytes at `align` (power of two), first-fit.
    fn alloc(&mut self, len: usize, align: u16) -> Option<u16> {
        for (cursor, end) in &mut self.regions {
            let aligned = cursor.checked_add(align - 1)? & !(align - 1);
            let need = u16::try_from(len).ok()?;
            if aligned.checked_add(need).is_some_and(|e| e <= *end) {
                *cursor = aligned + need;
                self.allocations.push((aligned, aligned + need));
                self.bytes += len;
                return Some(aligned);
            }
        }
        None
    }
}

/// Debug-dump surface levels, from strongest to weakest. The planner takes
/// the strongest level that fits the 8 KiB arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DumpLevel {
    /// Separate |x|/out-acc buffers plus per-block residual dumps.
    FullSeparate,
    /// Separate buffers, no per-block residual dumps.
    NoXdumpSeparate,
    /// |x| and out-acc overlay the matvec arena, no per-block dumps.
    NoXdumpOverlay,
    /// Production / no-gate layout: overlays like [`Self::NoXdumpOverlay`] and,
    /// in addition, allocates *no* gate-peek dump regions. Only the live `yact`
    /// scratch (written by the state-out epilogue as part of compute) is kept;
    /// every pure host-peek copy (`snorm`, `inacc`, `norm0`, `upacc0`, `gelu0`,
    /// `downacc0`, `qdump`, per-block `xdump`) is dropped, and the token loop
    /// skips emitting those copies (see `dumps_enabled`). Tried LAST, so any ROM
    /// that fits a dumped level is byte-identical to before this level existed.
    None,
}

impl StateWramLayout {
    /// Plan the WRAM map for a topology, asserting the 8 KiB budget. Tries
    /// the strongest debug surface first and degrades in documented steps;
    /// errors loudly when even the minimal working set cannot fit.
    pub fn plan(
        topology: StateTopology,
        down_width: AccWidth,
        with_shell: bool,
    ) -> Result<Self, ModelRomError> {
        Self::plan_with_hopfield(topology, down_width, with_shell, None)
    }

    /// The layout a ROM builder uses for `model`: [`Self::plan`] plus the
    /// Hopfield scratch region when the model carries a Hopfield memory.
    pub fn plan_for_model(
        model: &IntStateLoweredModel,
        with_shell: bool,
    ) -> Result<Self, ModelRomError> {
        Self::plan_with_hopfield(
            model.topology,
            model.down_width,
            with_shell,
            model.hopfield.as_ref().map(|h| h.geometry),
        )
    }

    /// [`Self::plan`] with an optional Hopfield scratch reservation, which is
    /// reserved at every dump level tried (lr35902_hopfield_spec.md section 1).
    pub fn plan_with_hopfield(
        topology: StateTopology,
        down_width: AccWidth,
        with_shell: bool,
        hopfield: Option<HopfieldGeometry>,
    ) -> Result<Self, ModelRomError> {
        topology
            .validate()
            .map_err(|e| ModelRomError::WramOverflow {
                needed: 0,
                budget: usize::from(WRAM_END - 0xC000),
                detail: e.to_string(),
            })?;
        let act_len = topology.d_model.max(topology.d_ff);
        if S_ACT_BASE + act_len as u16 > SCRATCH_A_BASE {
            return Err(ModelRomError::WramOverflow {
                needed: act_len,
                budget: usize::from(SCRATCH_A_BASE - S_ACT_BASE),
                detail: format!(
                    "activation buffer ({act_len} B) overruns the fixed scratch page at {SCRATCH_A_BASE:#06x}"
                ),
            });
        }
        let mut last_err = String::new();
        for level in [
            DumpLevel::FullSeparate,
            DumpLevel::NoXdumpSeparate,
            DumpLevel::NoXdumpOverlay,
            DumpLevel::None,
        ] {
            match Self::plan_at(topology, down_width, with_shell, level, hopfield) {
                Ok(layout) => return Ok(layout),
                Err(detail) => last_err = detail,
            }
        }
        Err(ModelRomError::WramOverflow {
            needed: 0,
            budget: usize::from(WRAM_END - 0xC000),
            detail: format!("no dump level fits: {last_err}"),
        })
    }

    fn plan_at(
        t: StateTopology,
        down_width: AccWidth,
        with_shell: bool,
        level: DumpLevel,
        hopfield_geometry: Option<HopfieldGeometry>,
    ) -> Result<Self, String> {
        let d = t.d_model;
        let act_len = d.max(t.d_ff);
        let act_end = S_ACT_BASE + act_len as u16;
        // Free regions: after ACT up to scratch A, and after scratch B up
        // to the stack arena. (Control bytes and both scratch pages are
        // fixed reservations.)
        let mut bump = WramBump::new(vec![
            (act_end, SCRATCH_A_BASE),
            (SCRATCH_B_END, STACK_ARENA_BASE),
        ]);
        let fail = |what: &str| format!("{what} does not fit ({level:?})");

        // Page-aligned buffers first (minimize alignment waste).
        let lut_lo_page = bump
            .alloc(0x300, 0x100)
            .ok_or_else(|| fail("head LUT pages"))?;
        let logits = bump
            .alloc(0x100, 0x100)
            .ok_or_else(|| fail("logits page"))?;
        let out = bump
            .alloc(0x100, 0x100)
            .ok_or_else(|| fail("output ring"))?;
        let samp_used = bump
            .alloc(0x100, 0x100)
            .ok_or_else(|| fail("sampler page"))?;
        let samp_ids = samp_used + t.vocab as u16;
        let samp_wts = samp_ids + 8;
        // Paged epilogue: one extra page holds the running argmax16, the top-k
        // heap, and the finalized candidate arrays (the single logit page is
        // reused per output-page). Allocated only under Paged, so SinglePage
        // layouts are byte-identical.
        let paged = if t.logit_paging == crate::state_model_ref::LogitPaging::Paged {
            let page = bump.alloc(0x200, 0x100).ok_or_else(|| fail("paged page"))?;
            let hk = crate::state_model_ref::HEAP_K_MAX as u16;
            // Layout within the 0x200 block:
            //   argmax16(2) best_logit(3) heap_count(1) | heap_logit(3*40=120)
            //   heap_id(2*40=80) samp_ids(2*40=80) samp_wts(1*40=40)  => 326 B
            let argmax16 = page;
            let best_logit = argmax16 + 2;
            let heap_count = best_logit + 3;
            let heap_logit = heap_count + 1;
            let heap_id = heap_logit + 3 * hk;
            let samp_ids = heap_id + 2 * hk;
            let samp_wts = samp_ids + 2 * hk;
            let pg_idx = samp_wts + hk;
            let pg_len = pg_idx + 1;
            let pg_base = pg_len + 1;
            let cand_id = pg_base + 2;
            let cand_logit = cand_id + 2;
            let worst_idx = cand_logit + 3;
            let worst_logit = worst_idx + 1;
            let heap_scratch_id = worst_logit + 3;
            debug_assert!(
                heap_scratch_id + 2 <= page + 0x200,
                "paged sampler page overflow"
            );
            Some(PagedSampler {
                page,
                argmax16,
                best_logit,
                heap_logit,
                heap_id,
                heap_count,
                samp_ids,
                samp_wts,
                pg_idx,
                pg_len,
                pg_base,
                cand_id,
                cand_logit,
                worst_idx,
                worst_logit,
                heap_scratch_id,
            })
        } else {
            None
        };
        let shell = if with_shell {
            let prompt = bump.alloc(0x100, 0x100).ok_or_else(|| fail("shell page"))?;
            Some(ShellWram {
                prompt,
                plen: prompt + 0x20,
                submit: prompt + 0x21,
                kbcur: prompt + 0x22,
                joy_cur: prompt + 0x23,
                joy_prev: prompt + 0x24,
                widx: prompt + 0x25,
                gcount: prompt + 0x26,
                tcur: prompt + 0x27,
                tfull: prompt + 0x28,
                ui_row: prompt + 0x29,
                end: prompt + 0x30,
            })
        } else {
            None
        };

        // Matvec accumulator arena. When overlaying, it must also hold the
        // |x| buffer (3d) and the out-projection accumulators (4d).
        let overlay = matches!(level, DumpLevel::NoXdumpOverlay | DumpLevel::None);
        // Production layout keeps only the live `yact` scratch; every pure
        // host-peek dump region is dropped and the token loop skips its copies.
        let dumps_enabled = level != DumpLevel::None;
        let down_acc_bytes = match down_width {
            AccWidth::I16 => 2 * d,
            AccWidth::I24 => 3 * d,
        };
        let mut acc_len = (2 * t.d_ff).max(down_acc_bytes).max(2 * t.state_slots);
        if overlay {
            acc_len = acc_len.max(3 * d).max(4 * d);
        }
        let acc = bump
            .alloc(acc_len, 1)
            .ok_or_else(|| fail("matvec accumulators"))?;
        let x = bump.alloc(3 * d, 1).ok_or_else(|| fail("residual x"))?;
        let state = bump
            .alloc(4 * t.state_slots, 1)
            .ok_or_else(|| fail("recurrent state"))?;
        let (absx, sacc, sacc_separate) = if overlay {
            (acc, acc, false)
        } else {
            let absx = bump.alloc(3 * d, 1).ok_or_else(|| fail("|x| buffer"))?;
            let sacc = bump.alloc(4 * d, 1).ok_or_else(|| fail("state out accs"))?;
            (absx, sacc, true)
        };

        // Dump regions. Under the production (`None`) layout only the live
        // `yact` scratch is allocated (the state-out epilogue writes `p+128`
        // per row while folding the residual); every pure host-peek dump is
        // dropped, its address aliases `yact`, and the token loop skips the
        // corresponding copies (`dumps_enabled=false`). Under a dumped level the
        // allocation order below is byte-for-byte identical to before this
        // production path existed, so existing ROMs keep their exact addresses.
        let (
            dump_snorm,
            dump_inacc,
            dump_yact,
            dump_norm0,
            dump_qdump,
            dump_gelu0,
            dump_downacc0,
            dump_upacc0,
            xdump,
        ) = if dumps_enabled {
            let dump_snorm = bump.alloc(d, 1).ok_or_else(|| fail("snorm dump"))?;
            let dump_inacc = bump
                .alloc(2 * t.state_slots, 1)
                .ok_or_else(|| fail("in-acc dump"))?;
            let dump_yact = bump.alloc(d, 1).ok_or_else(|| fail("yact dump"))?;
            let dump_norm0 = bump.alloc(d, 1).ok_or_else(|| fail("norm0 dump"))?;
            let dump_qdump = bump.alloc(d, 1).ok_or_else(|| fail("final norm dump"))?;
            let dump_gelu0 = bump.alloc(t.d_ff, 1).ok_or_else(|| fail("gelu0 dump"))?;
            let dump_downacc0 = bump
                .alloc(down_acc_bytes, 1)
                .ok_or_else(|| fail("downacc0 dump"))?;
            let dump_upacc0 = bump
                .alloc(2 * t.d_ff, 1)
                .ok_or_else(|| fail("upacc0 dump"))?;
            let xdump = match level {
                DumpLevel::FullSeparate => Some(
                    bump.alloc(t.n_blocks * 3 * d, 1)
                        .ok_or_else(|| fail("per-block residual dumps"))?,
                ),
                _ => None,
            };
            (
                dump_snorm,
                dump_inacc,
                dump_yact,
                dump_norm0,
                dump_qdump,
                dump_gelu0,
                dump_downacc0,
                dump_upacc0,
                xdump,
            )
        } else {
            // Production layout: only the live `yact` scratch is real.
            let dump_yact = bump.alloc(d, 1).ok_or_else(|| fail("yact dump"))?;
            (
                dump_yact, dump_yact, dump_yact, dump_yact, dump_yact, dump_yact, dump_yact,
                dump_yact, None,
            )
        };

        // Hopfield scratch LAST: every other address is unchanged by it.
        let hopfield = match hopfield_geometry {
            Some(g) => {
                let zbuf = bump
                    .alloc(0x100, 0x100)
                    .ok_or_else(|| fail("hopfield score page"))?;
                let len = HopfieldWram::scratch_len(g);
                let base = bump.alloc(len, 1).ok_or_else(|| fail("hopfield scratch"))?;
                Some(HopfieldWram::at(zbuf, base, g))
            }
            None => None,
        };

        let mut allocations = bump.allocations.clone();
        // Fixed reservations count as allocated for the untouched gate.
        allocations.push((S_ACT_BASE, act_end));
        allocations.push((SCRATCH_A_BASE, SCRATCH_A_END));
        allocations.push((S_INPUT_ADDR, CTRL_END));
        allocations.push((NORM_SS7, SCRATCH_B_END));
        allocations.push((STACK_ARENA_BASE, WRAM_END));
        allocations.sort_unstable();

        Ok(Self {
            topology: t,
            down_width,
            act: S_ACT_BASE,
            acc,
            absx,
            sacc,
            sacc_separate,
            x,
            state,
            lut_lo_page,
            logits,
            out,
            samp_used,
            samp_ids,
            samp_wts,
            dump_snorm,
            dump_inacc,
            dump_yact,
            dump_norm0,
            dump_upacc0,
            dump_gelu0,
            dump_downacc0,
            dump_qdump,
            xdump,
            shell,
            paged,
            hopfield,
            dumps_enabled,
            bytes_allocated: bump.bytes
                + usize::from(act_end - S_ACT_BASE)
                + usize::from(SCRATCH_A_END - SCRATCH_A_BASE)
                + usize::from(CTRL_END - S_INPUT_ADDR)
                + usize::from(SCRATCH_B_END - NORM_SS7),
            allocations,
        })
    }

    /// Bytes of the wide-down accumulator rows (2 or 3 per row).
    #[must_use]
    pub fn down_acc_row_bytes(&self) -> usize {
        match self.down_width {
            AccWidth::I16 => 2,
            AccWidth::I24 => 3,
        }
    }

    /// WRAM regions `[start, end)` no token-loop write may touch: the
    /// complement of every allocation over the 8 KiB arena (the stack arena
    /// and fixed scratch are treated as owned, not untouched).
    #[must_use]
    pub fn untouched_regions(&self) -> Vec<(u16, u16)> {
        let mut gaps = Vec::new();
        let mut cursor = 0xC000u16;
        for &(start, end) in &self.allocations {
            if start > cursor {
                gaps.push((cursor, start));
            }
            cursor = cursor.max(end);
        }
        if cursor < WRAM_END {
            gaps.push((cursor, WRAM_END));
        }
        gaps
    }
}

// ---------------------------------------------------------------------------
// public result types
// ---------------------------------------------------------------------------

/// A fully assembled stateful one-token ROM plus the facts the runner needs.
#[derive(Debug, Clone)]
pub struct StateOneTokenRom {
    pub rom: Vec<u8>,
    pub layout: StateWramLayout,
    pub token_start_pc: u16,
    pub token_end_pc: u16,
    pub rom_size: RomSize,
    pub bank_count: u16,
    pub driver_bytes: usize,
    pub weight_code_bytes: usize,
    pub weight_chunk_count: usize,
    pub table_bytes: usize,
}

/// A fully assembled stateful multi-token generation ROM.
#[derive(Debug, Clone)]
pub struct StateMultiTokenRom {
    pub rom: Vec<u8>,
    pub layout: StateWramLayout,
    pub token_start_pc: u16,
    pub token_boundary_pc: u16,
    pub token_end_pc: u16,
    pub n_tokens: u16,
    pub rom_size: RomSize,
    pub bank_count: u16,
    pub driver_bytes: usize,
    pub weight_code_bytes: usize,
    pub weight_chunk_count: usize,
    pub table_bytes: usize,
}

// ---------------------------------------------------------------------------
// small emit helpers on top of the shared ModelAsm
// ---------------------------------------------------------------------------

/// Map ROM bank `bank` (writes ROMB0 and, for the 9-bit space, ROMB1).
pub(crate) fn set_bank(asm: &mut ModelAsm, bank: u16) {
    ld_r_imm(asm, Reg8::A, (bank & 0xFF) as u8);
    a_to(asm, MBC5_ROMB0);
    ld_r_imm(asm, Reg8::A, (bank >> 8) as u8);
    a_to(asm, MBC5_ROMB1);
}

/// Enable MBC5 8 KiB SRAM (RAM bank 0) when the ROM uses cartridge SRAM
/// (either `PagedHeadStorage::SramFull` or `WeightLowering::TmacPacked`).
/// Emits no bytes when `enable` is false.
pub(crate) fn emit_sram_init(asm: &mut ModelAsm, enable: bool) {
    if enable {
        // MBC5 RAMG ($0000..=$1fff): $0a enables SRAM.
        ld_r_imm(asm, Reg8::A, 0x0A);
        a_to(asm, 0x0000);
        // MBC5 RAMB ($4000..=$5fff): bank 0 (the only 8 KiB bank).
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        a_to(asm, 0x4000);
    }
}

/// `ptr` variable += `k` (16-bit).
/// Initialize a pointer variable with an immediate address.
fn ptr_init(asm: &mut ModelAsm, ptr: u16, value: u16) {
    ld_r_imm(asm, Reg8::A, (value & 0xFF) as u8);
    a_to(asm, ptr);
    ld_r_imm(asm, Reg8::A, (value >> 8) as u8);
    a_to(asm, ptr + 1);
}

/// HL := (ptr); copy `n` bytes (hl+) -> fixed `dst`; (ptr) := HL.
fn load_via_ptr_to(asm: &mut ModelAsm, ptr: u16, dst: u16, n: u16) {
    a_from(asm, ptr);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, ptr + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    for k in 0..n {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, dst + k);
    }
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, ptr);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, ptr + 1);
}

/// HL := (ptr); copy `n` bytes fixed `src` -> (hl+); (ptr) := HL.
fn store_via_ptr_from(asm: &mut ModelAsm, ptr: u16, src: u16, n: u16) {
    a_from(asm, ptr);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, ptr + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    for k in 0..n {
        a_from(asm, src + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, ptr);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, ptr + 1);
}

/// Two's-complement negate of `n` bytes at `addr` (little-endian).
fn neg_mem(asm: &mut ModelAsm, addr: u16, n: u16) {
    for k in 0..n {
        a_from(asm, addr + k);
        ld_rr(asm, Reg8::B, Reg8::A);
        ld_r_imm(asm, Reg8::A, 0);
        if k == 0 {
            asm.i(Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            });
        } else {
            asm.i(Instr::SbcA {
                src: AluSrc8::Reg(Reg8::B),
            });
        }
        a_to(asm, addr + k);
    }
}

/// Byte-wise `dst ^= src` over `n` bytes (both fixed addresses).
fn xor_mem(asm: &mut ModelAsm, dst: u16, src: u16, n: u16) {
    for k in 0..n {
        a_from(asm, src + k);
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, dst + k);
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::B),
        });
        a_to(asm, dst + k);
    }
}

/// Ripple `adc 0` through `n` bytes at `addr` (carry must be live).
fn carry_ripple(asm: &mut ModelAsm, addr: u16, n: u16) {
    for k in 0..n {
        a_from(asm, addr + k);
        asm.i(Instr::AdcA {
            src: AluSrc8::Imm(0),
        });
        a_to(asm, addr + k);
    }
}

/// Emit `call copy_bytes` runs covering `len` bytes (splits past 256; a
/// 256-byte run passes B = 0).
fn emit_copy16(asm: &mut ModelAsm, mut src: u16, mut dst: u16, mut len: usize) {
    while len > 0 {
        let run = len.min(256);
        ld16(asm, Reg16Data::HL, src);
        ld16(asm, Reg16Data::DE, dst);
        ld_r_imm(asm, Reg8::B, (run & 0xFF) as u8);
        asm.call("copy_bytes");
        src += run as u16;
        dst += run as u16;
        len -= run;
    }
}

/// Zero `len` bytes at `base` with a BC-counted loop (16-bit lengths).
pub(crate) fn emit_zero16(asm: &mut ModelAsm, base: u16, len: u16) {
    ld16(asm, Reg16Data::HL, base);
    ld16(asm, Reg16Data::BC, len);
    let head = asm.fresh("z16");
    asm.label(&head);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Dec16 { dst: Reg16Data::BC });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::C),
    });
    asm.jr(Some(Cond::NZ), &head);
}

// ---------------------------------------------------------------------------
// routines
// ---------------------------------------------------------------------------

/// `isqrt48`: ISQ_IN6 (u48) -> NORM_R3 (u24) floor square root. Unrolled 24
/// iterations of the classic shifting algorithm on 6-byte buffers.
fn emit_isqrt48(asm: &mut ModelAsm) {
    asm.label("isqrt48");
    mem_copy(asm, ISQ_REM6, ISQ_IN6, 6);
    zero_mem(asm, ISQ_ROOT6, 6);
    for iter in 0..24u16 {
        let p = 46 - 2 * iter;
        let kb = p / 8;
        let mask = 1u8 << (p % 8);
        let no = format!("isq48_no_{iter}");
        let done = format!("isq48_dn_{iter}");
        mem_copy(asm, ISQ_T16, ISQ_ROOT6, 6);
        a_from(asm, ISQ_T16 + kb);
        asm.i(Instr::OrA {
            src: AluSrc8::Imm(mask),
        });
        a_to(asm, ISQ_T16 + kb);
        mem_sub_into(asm, ISQ_T16, ISQ_REM6, ISQ_T16, 6);
        asm.jr(Some(Cond::C), &no);
        mem_copy(asm, ISQ_REM6, ISQ_T16, 6);
        mem_shr1(asm, ISQ_ROOT6, 6);
        a_from(asm, ISQ_ROOT6 + kb);
        asm.i(Instr::OrA {
            src: AluSrc8::Imm(mask),
        });
        a_to(asm, ISQ_ROOT6 + kb);
        asm.jr(None, &done);
        asm.label(&no);
        mem_shr1(asm, ISQ_ROOT6, 6);
        asm.label(&done);
    }
    mem_copy(asm, NORM_R3, ISQ_ROOT6, 3);
    asm.i(Instr::Ret { cond: None });
}

/// `udiv_norm5`: DIV5_NUM (u40) / NORM_D25 (u40, nonzero) -> A = min(q, 255).
fn emit_udiv_norm5(asm: &mut ModelAsm) {
    asm.label("udiv_norm5");
    // DIV5_T1 = NORM_D25 << 8 (byte shift; D25 < 2^32 so nothing is lost)
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, DIV5_T1);
    for k in 0..4u16 {
        a_from(asm, NORM_D25 + k);
        a_to(asm, DIV5_T1 + 1 + k);
    }
    // clamp check: NUM >= T1 -> 255
    mem_sub_into(asm, DIV5_T2, DIV5_NUM, DIV5_T1, 5);
    asm.jr(Some(Cond::C), "udn5_go");
    ld_r_imm(asm, Reg8::A, 255);
    asm.i(Instr::Ret { cond: None });
    asm.label("udn5_go");
    ld_r_imm(asm, Reg8::C, 0);
    for iter in 0..8u16 {
        let no = format!("udn5_no_{iter}");
        let rot = format!("udn5_rot_{iter}");
        mem_shr1(asm, DIV5_T1, 5);
        mem_sub_into(asm, DIV5_T2, DIV5_NUM, DIV5_T1, 5);
        asm.jr(Some(Cond::C), &no);
        mem_copy(asm, DIV5_NUM, DIV5_T2, 5);
        asm.i(Instr::Scf);
        asm.jr(None, &rot);
        asm.label(&no);
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::A),
        }); // carry := 0
        asm.label(&rot);
        asm.i(Instr::Rl {
            target: CbTarget::Reg(Reg8::C),
        });
    }
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::Ret { cond: None });
}

/// `udiv16_odd`: HL (< 256 * odd) / `odd` -> A = quotient (u8), L = remainder,
/// H = 0. Unrolled 8-step restoring division against compile-time shifted
/// divisor immediates. Emitted only for non-power-of-two `d_model`.
fn emit_udiv16_odd(asm: &mut ModelAsm, odd: u16) {
    debug_assert!(odd > 1 && odd <= 255 && odd % 2 == 1);
    asm.label("udiv16_odd");
    ld_r_imm(asm, Reg8::B, 0);
    for bit in (0..8u16).rev() {
        let t = odd << bit;
        let skip = format!("u16o_skip_{bit}");
        ld_rr(asm, Reg8::A, Reg8::L);
        asm.i(Instr::SubA {
            src: AluSrc8::Imm((t & 0xFF) as u8),
        });
        ld_rr(asm, Reg8::E, Reg8::A);
        ld_rr(asm, Reg8::A, Reg8::H);
        asm.i(Instr::SbcA {
            src: AluSrc8::Imm((t >> 8) as u8),
        });
        asm.jr(Some(Cond::C), &skip);
        ld_rr(asm, Reg8::H, Reg8::A);
        ld_rr(asm, Reg8::L, Reg8::E);
        ld_rr(asm, Reg8::A, Reg8::B);
        asm.i(Instr::OrA {
            src: AluSrc8::Imm(1u8 << bit),
        });
        ld_rr(asm, Reg8::B, Reg8::A);
        asm.label(&skip);
    }
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::Ret { cond: None });
}

/// Accumulate (256*D + E)^2 using the first two pages of the direct
/// square table for E² and D². Only the cross term needs a multiply.
/// The full 17 bits of 2*D*E contribute at byte offset one.
fn emit_square_word(asm: &mut ModelAsm) {
    let page = (SQ2048_BANK_ADDR >> 8) as u8;
    asm.i(Instr::Push {
        src: Reg16Stack::DE,
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    ld_r_imm(asm, Reg8::D, 0);
    asm.call("mul16x8");
    asm.i(Instr::AddHl { src: Reg16Data::HL });
    asm.i(Instr::Rl {
        target: CbTarget::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::B, Reg8::H);
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::Pop {
        dst: Reg16Stack::DE,
    });
    // Add the cross term C:B:A to the upper three bytes of D²:E².
    // All intervening LD instructions preserve the carry chain.
    ld_rr(asm, Reg8::L, Reg8::E);
    ld_r_imm(asm, Reg8::H, page + 1);
    asm.i(Instr::AddA {
        src: AluSrc8::HlIndirect,
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_r_imm(asm, Reg8::H, page);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    ld_rr(asm, Reg8::L, Reg8::D);
    ld_rr(asm, Reg8::D, Reg8::A);
    for (reg, high) in [(Reg8::B, page), (Reg8::C, page + 1)] {
        ld_r_imm(asm, Reg8::H, high);
        ld_rr(asm, Reg8::A, reg);
        asm.i(Instr::AdcA {
            src: AluSrc8::HlIndirect,
        });
        ld_rr(asm, reg, Reg8::A);
    }
    ld16(asm, Reg16Data::HL, NORM_SS7);
    for (i, reg) in [Reg8::D, Reg8::E, Reg8::B, Reg8::C].into_iter().enumerate() {
        asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
        let src = AluSrc8::Reg(reg);
        asm.i(if i == 0 {
            Instr::AddA { src }
        } else {
            Instr::AdcA { src }
        });
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    carry_ripple(asm, NORM_SS7 + 4, 3);
}

/// `norm24`: X (i24 x d_model at `l.x`) -> ACT (u8 zp128 x d_model), the
/// canonical integer norm+activation-quant on the widened residual.
/// `mean = floor(ss / d_model)` runs as `>> k` for the power-of-two factor
/// and byte-serial division for the odd factor (bit-identical to the pinned
/// d64 shift when d_model is a power of two).
fn emit_norm_quant24(
    asm: &mut ModelAsm,
    l: &StateWramLayout,
    isqrt_bank: Option<usize>,
    uses_sram: bool,
) {
    let d = l.topology.d_model;
    let k = d.trailing_zeros();
    let odd = (d >> k) as u16;
    asm.label("norm24");
    // Map `isqrt_bank` once on entry so both the `< 2048` direct square table
    // at `$6000..$7FFF` and `isqrt48` at `$4000` are resident without extra
    // bank switches.
    if let Some(bank) = isqrt_bank {
        set_bank(asm, bank as u16);
    }
    zero_mem(asm, NORM_SS7, 7);
    // pass 1: abs (u24) + square accumulate into the 7-byte sum
    // Keep both cursors in registers between lanes. The square helpers
    // may clobber them, so park the advanced cursors on the call stack.
    ld16(asm, Reg16Data::HL, l.x);
    ld16(asm, Reg16Data::BC, l.absx);
    asm.label("n24_p1");
    for reg in [Reg8::E, Reg8::D] {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, reg, Reg8::A);
    }
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    ld_rr(asm, Reg8::H, Reg8::B);
    ld_rr(asm, Reg8::L, Reg8::C);
    ld_rr(asm, Reg8::C, Reg8::A);
    // abs24: if bit7(C): {E,D,C} = 0 - {E,D,C}
    {
        let pos = asm.fresh("n24_abs");
        asm.i(Instr::Bit {
            bit: BitIndex::new(7).expect("bit 7"),
            target: CbTarget::Reg(Reg8::C),
        });
        asm.jr(Some(Cond::Z), &pos);
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::SubA {
            src: AluSrc8::Reg(Reg8::E),
        });
        ld_rr(asm, Reg8::E, Reg8::A);
        ld_r_imm(asm, Reg8::A, 0);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::D),
        });
        ld_rr(asm, Reg8::D, Reg8::A);
        ld_r_imm(asm, Reg8::A, 0);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::C),
        });
        ld_rr(asm, Reg8::C, Reg8::A);
        asm.label(&pos);
    }
    for reg in [Reg8::E, Reg8::D, Reg8::C] {
        ld_rr(asm, Reg8::A, reg);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    // A still holds the high byte. Only the general square needs it saved.
    // Fast direct 3-byte square table for |x| < 2048 (`HI8 == 0 && D < 8`),
    // resident at `$6000..$7FFF` in the already-mapped `isqrt_bank`.
    if isqrt_bank.is_some() {
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.jp(Some(Cond::NZ), "n24_sq_slow");
        ld_rr(asm, Reg8::A, Reg8::D);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(8),
        });
        asm.jr(Some(Cond::NC), "n24_sq_word");
        // H = 0x60 + 4 * D, L = E; read sq[0..3] via `inc h`.
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Imm((SQ2048_BANK_ADDR >> 8) as u8),
        });
        ld_rr(asm, Reg8::H, Reg8::A);
        ld_rr(asm, Reg8::L, Reg8::E);
        a_from(asm, NORM_SS7);
        asm.i(Instr::AddA {
            src: AluSrc8::HlIndirect,
        });
        a_to(asm, NORM_SS7);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::H),
        });
        a_from(asm, NORM_SS7 + 1);
        asm.i(Instr::AdcA {
            src: AluSrc8::HlIndirect,
        });
        a_to(asm, NORM_SS7 + 1);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::H),
        });
        a_from(asm, NORM_SS7 + 2);
        asm.i(Instr::AdcA {
            src: AluSrc8::HlIndirect,
        });
        a_to(asm, NORM_SS7 + 2);
        carry_ripple(asm, NORM_SS7 + 3, 4);
        asm.jp(None, "n24_sq_done");
        asm.label("n24_sq_word");
        emit_square_word(asm);
        asm.jp(None, "n24_sq_done");
        asm.label("n24_sq_slow");
    }
    // square: SS += lo16^2 + (hi8*lo16) << 17 + hi8^2 << 32
    a_to(asm, HI8);
    ld_rr(asm, Reg8::B, Reg8::D);
    ld_rr(asm, Reg8::C, Reg8::E);
    asm.call("mul16"); // MUL_R = lo16^2, DE preserved
    mem_add(asm, NORM_SS7, crate::asm_impl_model::MUL_R, 4);
    carry_ripple(asm, NORM_SS7 + 4, 3);
    a_from(asm, HI8);
    asm.call("mul16x8"); // C:HL = hi8 * lo16
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, SQ_T);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, SQ_T + 1);
    ld_rr(asm, Reg8::A, Reg8::C);
    a_to(asm, SQ_T + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, SQ_T + 3);
    mem_shl1(asm, SQ_T, 4); // t << 1 (then applied at byte offset 2 = << 16)
    mem_add(asm, NORM_SS7 + 2, SQ_T, 4);
    carry_ripple(asm, NORM_SS7 + 6, 1);
    a_from(asm, HI8);
    ld_r_imm(asm, Reg8::D, 0);
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.call("mul16x8"); // C:HL = hi8^2 (C = 0)
    a_from(asm, NORM_SS7 + 4);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, NORM_SS7 + 4);
    a_from(asm, NORM_SS7 + 5);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::H),
    });
    a_to(asm, NORM_SS7 + 5);
    carry_ripple(asm, NORM_SS7 + 6, 1);
    if isqrt_bank.is_some() {
        asm.label("n24_sq_done");
    }
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });
    // The low byte of a stride-three cursor repeats only after 256 lanes.
    assert!((1..=255).contains(&d), "validated d_model must fit a byte");
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm((l.x as usize + 3 * d) as u8),
    });
    asm.jp(Some(Cond::NZ), "n24_p1");

    // mean = SS / d_model = (SS >> k) / odd; ISQ_IN6 = mean + 1
    for _ in 0..k {
        mem_shr1(asm, NORM_SS7, 7);
    }
    if odd > 1 {
        // byte-serial long division MSB -> LSB, remainder carried in C
        ld_r_imm(asm, Reg8::C, 0);
        for i in (0..7u16).rev() {
            ld_rr(asm, Reg8::H, Reg8::C);
            a_from(asm, NORM_SS7 + i);
            ld_rr(asm, Reg8::L, Reg8::A);
            asm.call("udiv16_odd"); // A = q, L = rem
            a_to(asm, NORM_SS7 + i);
            ld_rr(asm, Reg8::C, Reg8::L);
        }
    }
    a_from(asm, NORM_SS7);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(1),
    });
    a_to(asm, ISQ_IN6);
    for j in 1..6u16 {
        a_from(asm, NORM_SS7 + j);
        asm.i(Instr::AdcA {
            src: AluSrc8::Imm(0),
        });
        a_to(asm, ISQ_IN6 + j);
    }
    match isqrt_bank {
        None => asm.call("isqrt48"),
        Some(_bank) => {
            // `isqrt_bank` is already mapped from `norm24` entry.
            asm.i(Instr::Call {
                cond: None,
                addr: CHUNK_ENTRY,
            });
        }
    }
    // NORM_D5 = r << 3 (8r); NORM_D25 = r << 4 (16r)
    mem_copy(asm, NORM_D5, NORM_R3, 3);
    zero_mem(asm, NORM_D5 + 3, 2);
    for _ in 0..3 {
        mem_shl1(asm, NORM_D5, 5);
    }
    mem_copy(asm, NORM_D25, NORM_D5, 5);
    mem_shl1(asm, NORM_D25, 5);

    if uses_sram {
        // Build 127 exact unsigned 32-bit thresholds T[j] = (16*j - 8)*r for
        // j = 1..=127 in SRAM byte-planes $A100+j..$A400+j (preserving $A000..$A0FF
        // canary; dead before FFN LUT build or SramFull head init). Since
        // 254*|x| <= 254*8,388,608 = 0x7F000000 < 0x80000000 for every signed i24,
        // clamping any threshold >= 0x80000000 to 0x80000000 is bit-exact.
        // Keep the running threshold in E:D:C:B for all 127 entries.
        let limbs = [Reg8::B, Reg8::C, Reg8::D, Reg8::E];
        for (i, reg) in limbs.into_iter().enumerate() {
            a_from(asm, NORM_D5 + i as u16);
            ld_rr(asm, reg, Reg8::A);
        }
        ld_r_imm(asm, Reg8::L, 1);
        asm.label("n24_tbuild");
        ld_r_imm(asm, Reg8::H, 0xA1);
        for (i, reg) in limbs.into_iter().enumerate() {
            if i != 0 {
                asm.i(Instr::Inc8 {
                    dst: IncDec8Target::Reg(Reg8::H),
                });
            }
            asm.i(Instr::Ld8HlFromReg { src: reg });
            a_from(asm, NORM_D25 + i as u16);
            let src = AluSrc8::Reg(reg);
            asm.i(if i == 0 {
                Instr::AddA { src }
            } else {
                Instr::AdcA { src }
            });
            ld_rr(asm, reg, Reg8::A);
        }
        // cur <= 2^31 and step = 16*r <= 2^27, so u32 cannot wrap.
        asm.i(Instr::Bit {
            bit: BitIndex::B7,
            target: CbTarget::Reg(Reg8::A),
        });
        asm.jr(Some(Cond::Z), "n24_tnext");
        ld16(asm, Reg16Data::BC, 0);
        ld16(asm, Reg16Data::DE, 0x0080); // E is the most significant byte of E:D:C:B.
        asm.label("n24_tnext");
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::L),
        });
        ld_rr(asm, Reg8::A, Reg8::L);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(128),
        });
        asm.jp(Some(Cond::NZ), "n24_tbuild");
    }

    // Pass 2: carry the magnitude, sign-byte and output cursors in HL,
    // DE and BC. Save the sign in the Z flag across the division.
    ld16(asm, Reg16Data::HL, l.absx);
    ld16(asm, Reg16Data::DE, l.x + 2);
    ld16(asm, Reg16Data::BC, l.act);
    asm.label("n24_p2");
    asm.i(Instr::Push {
        src: Reg16Stack::BC,
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
    for _ in 0..3 {
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
    }
    asm.i(Instr::Push {
        src: Reg16Stack::DE,
    });
    asm.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(Reg8::A),
    });
    asm.i(Instr::Push {
        src: Reg16Stack::AF,
    });
    for (i, reg) in [Reg8::C, Reg8::D, Reg8::E].into_iter().enumerate() {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        if uses_sram {
            ld_rr(asm, reg, Reg8::A);
        } else {
            a_to(asm, ST_H + i as u16);
        }
    }
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    if uses_sram {
        // V = 254 * |x| = (|x| << 8) - (|x| << 1), unsigned u32.
        // Double E:D:C into t3:L:H:B, retaining the original bytes.
        // (a << 8) has bytes [0, a0, a1, a2]. (a << 1) has bytes [t0, t1, t2, t3].
        // t0 = a0 << 1; V0 = 0 - t0 (borrow in carry).
        ld_rr(asm, Reg8::A, Reg8::C);
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::A),
        });
        ld_rr(asm, Reg8::B, Reg8::A); // B = t0, Carry = bit7(a0)
        ld_rr(asm, Reg8::A, Reg8::D);
        asm.i(Instr::Rla);
        ld_rr(asm, Reg8::H, Reg8::A); // H = t1, Carry = bit7(a1)
        ld_rr(asm, Reg8::A, Reg8::E);
        asm.i(Instr::Rla);
        ld_rr(asm, Reg8::L, Reg8::A); // L = t2, Carry = bit7(a2)
        ld_r_imm(asm, Reg8::A, 0);
        asm.i(Instr::Rla);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_N24_T3), // temp hold t3
        });
        // V0 = 0 - B (t0)
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::SubA {
            src: AluSrc8::Reg(Reg8::B),
        });
        ld_rr(asm, Reg8::B, Reg8::A);
        // V1 = a0 (C) - t1 (H) - borrow
        ld_rr(asm, Reg8::A, Reg8::C);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::H),
        });
        ld_rr(asm, Reg8::C, Reg8::A);
        // V2 = a1 (D) - t2 (L) - borrow
        ld_rr(asm, Reg8::A, Reg8::D);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::L),
        });
        ld_rr(asm, Reg8::D, Reg8::A);
        // LDH and LD preserve the borrow. H is free after V1.
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_N24_T3),
        });
        ld_rr(asm, Reg8::H, Reg8::A);
        ld_rr(asm, Reg8::A, Reg8::E);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::H),
        });
        ld_rr(asm, Reg8::E, Reg8::A);

        // L is both the trial quotient and the threshold index. Subtract
        // low to high, preserving borrow across INC H and LD. Equality
        // accepts the trial bit, including exact half-way rounding ties.
        ld_r_imm(asm, Reg8::L, 0);
        for bit_idx in (0..7u8).rev() {
            let bit = BitIndex::new(bit_idx).expect("quotient bit");
            let target = CbTarget::Reg(Reg8::L);
            let accept = format!("n24_acc_{bit_idx}");
            asm.i(Instr::Set { bit, target });
            ld_r_imm(asm, Reg8::H, 0xA1);
            ld_rr(asm, Reg8::A, Reg8::B);
            asm.i(Instr::SubA {
                src: AluSrc8::HlIndirect,
            });
            for reg in [Reg8::C, Reg8::D, Reg8::E] {
                asm.i(Instr::Inc8 {
                    dst: IncDec8Target::Reg(Reg8::H),
                });
                ld_rr(asm, Reg8::A, reg);
                asm.i(Instr::SbcA {
                    src: AluSrc8::HlIndirect,
                });
            }
            asm.jr(Some(Cond::NC), &accept);
            asm.i(Instr::Res { bit, target });
            asm.label(&accept);
        }
        ld_rr(asm, Reg8::B, Reg8::L);
    } else {
        // Legacy non-SRAM path: per-lane 40-bit division via `udiv_norm5`.
        // DIV5_NUM = |x| * 254 + 8r  =  (|x| << 8) - (|x| << 1) + NORM_D5
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        a_to(asm, DIV5_NUM);
        a_to(asm, DIV5_NUM + 4);
        a_to(asm, DIV5_T2 + 3);
        a_to(asm, DIV5_T2 + 4);
        mem_copy(asm, DIV5_NUM + 1, ST_H, 3);
        mem_copy(asm, DIV5_T2, ST_H, 3);
        mem_shl1(asm, DIV5_T2, 5);
        mem_sub_into(asm, DIV5_NUM, DIV5_NUM, DIV5_T2, 5);
        mem_add(asm, DIV5_NUM, NORM_D5, 5);
        asm.call("udiv_norm5");
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(128),
        });
        asm.jr(Some(Cond::C), "n24_qok");
        ld_r_imm(asm, Reg8::A, 127);
        asm.label("n24_qok");
        ld_rr(asm, Reg8::B, Reg8::A);
    }
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::AF,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::DE,
    });
    asm.jr(Some(Cond::Z), "n24_pos");
    ld_r_imm(asm, Reg8::A, 128);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(None, "n24_store");
    asm.label("n24_pos");
    ld_r_imm(asm, Reg8::A, 128);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.label("n24_store");
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::BC });
    asm.i(Instr::Inc16 { dst: Reg16Data::BC });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm((l.act as usize + d) as u8),
    });
    asm.jp(Some(Cond::NZ), "n24_p2");
    asm.i(Instr::Ret { cond: None });
}

/// A compact embedding row can hold the i32 input delta alongside
/// sign-extended i8 residuals. Use it for four contiguous decay bands with
/// decay = 1 - 2^-s. Otherwise retain the general scale/decay implementation.
fn shift_bands(model: &IntStateLoweredModel, stride: usize) -> Option<[u8; 4]> {
    let t = model.topology;
    if t.state_slots == 0
        || t.d_model + 4 * t.state_slots > stride
        || !t.state_slots.is_multiple_of(4)
        || !model.emb_resid.iter().all(|&v| i8::try_from(v).is_ok())
    {
        return None;
    }
    let mut markers = [0; 4];
    for (marker, band) in markers
        .iter_mut()
        .zip(model.decay_u8.chunks_exact(t.state_slots / 4))
    {
        let complement = 256 - u16::from(band[0]);
        if !complement.is_power_of_two() || complement == 256 || band.iter().any(|&d| d != band[0])
        {
            return None;
        }
        // Marker = 2^(s-1) doubles as a shift counter and rounding bias.
        *marker = (128 / complement) as u8;
    }
    Some(markers)
}

/// HL starts at the first ROM delta. Preserve the mapped bank and return
/// with the ordinary stack restored. State and deltas are signed i32 LE.
fn emit_shift_update(asm: &mut ModelAsm, l: &StateWramLayout, bands: [u8; 4]) {
    use Reg8::{A, B, C, D, E};
    let regs = [C, B, D, E];
    let read = |asm: &mut ModelAsm| {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        })
    };
    let push_hl = |asm: &mut ModelAsm| {
        asm.i(Instr::Push {
            src: Reg16Stack::HL,
        })
    };
    let pop_hl = |asm: &mut ModelAsm| {
        asm.i(Instr::Pop {
            dst: Reg16Stack::HL,
        })
    };
    asm.label("state_update");
    ptr_init(asm, HPTR, l.state);
    for marker in bands {
        ld_r_imm(asm, A, marker);
        a_to(asm, HI8);
        ld_r_imm(asm, A, (l.topology.state_slots / 4) as u8);
        a_to(asm, ROWCNT);
        asm.call("shift_band");
    }
    asm.i(Instr::Ret { cond: None });

    asm.label("shift_band");
    push_hl(asm);
    emit_load_hl_from(asm, HPTR);
    push_hl(asm);
    for reg in regs {
        read(asm);
        ld_rr(asm, reg, A);
    }
    // For signed h the amount to subtract is
    // floor((h + 2^(s-1) - 1 + [h < 0]) / 2^s).
    // This rounds the *retained* state away from zero on exact ties.
    // The extra sign byte keeps the rounded numerator exact at both rails.
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(D),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(B),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(C),
    });
    asm.jr(Some(Cond::Z), "shift_zero");
    ld_rr(asm, A, E);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(A),
    });
    a_from(asm, HI8);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(A),
    }); // preserves sign carry
    for reg in regs {
        if reg != C {
            ld_r_imm(asm, A, 0);
        }
        asm.i(Instr::AdcA {
            src: AluSrc8::Reg(reg),
        });
        ld_rr(asm, reg, A);
    }
    a_from(asm, HI8);
    asm.label("shift_more");
    asm.i(Instr::Sra {
        target: CbTarget::Reg(E),
    });
    for reg in [D, B, C] {
        asm.i(Instr::Rr {
            target: CbTarget::Reg(reg),
        });
    }
    asm.i(Instr::Srl {
        target: CbTarget::Reg(A),
    });
    asm.jr(Some(Cond::NZ), "shift_more");
    pop_hl(asm);
    for reg in regs {
        read(asm);
        let src = AluSrc8::Reg(reg);
        asm.i(if reg == C {
            Instr::SubA { src }
        } else {
            Instr::SbcA { src }
        });
        ld_rr(asm, reg, A);
    }
    asm.jr(None, "shift_delta");
    asm.label("shift_zero");
    pop_hl(asm);
    asm.label("shift_delta");
    pop_hl(asm);
    for reg in regs {
        read(asm);
        let src = AluSrc8::Reg(reg);
        asm.i(if reg == C {
            Instr::AddA { src }
        } else {
            Instr::AdcA { src }
        });
        ld_rr(asm, reg, A);
    }
    push_hl(asm);
    // Clamp symmetrically to +/-(2^23-1), including exactly -2^23.
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(A),
    });
    asm.jr(Some(Cond::Z), "shift_positive");
    asm.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(E),
    });
    asm.jr(Some(Cond::Z), "shift_max");
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0xff),
    });
    asm.jr(Some(Cond::NZ), "shift_min");
    ld_rr(asm, A, D);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::C), "shift_min");
    asm.jr(Some(Cond::NZ), "shift_store");
    ld_rr(asm, A, C);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(B),
    });
    asm.jr(Some(Cond::NZ), "shift_store");
    asm.label("shift_min");
    ld16(asm, Reg16Data::BC, 1);
    ld16(asm, Reg16Data::DE, 0x80ff);
    asm.jr(None, "shift_store");
    asm.label("shift_positive");
    asm.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(D),
    });
    asm.jr(Some(Cond::Z), "shift_store");
    asm.label("shift_max");
    ld16(asm, Reg16Data::BC, 0xffff);
    ld16(asm, Reg16Data::DE, 0x7f00);
    asm.label("shift_store");
    emit_load_hl_from(asm, HPTR);
    for reg in regs {
        ld_rr(asm, A, reg);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    emit_store_hl_to(asm, HPTR);
    pop_hl(asm);
    a_from(asm, ROWCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(A),
    });
    a_to(asm, ROWCNT);
    asm.jp(Some(Cond::NZ), "shift_band");
    asm.i(Instr::Ret { cond: None });
}

/// `state_update`: for each slot, `h = clamp_i24(sign(h) * ((|h| * decay +
/// 128) >> 8) + scale * acc)` with the exact integer delta. Reads ACC (i16),
/// the params-bank decay/scale tables (caller maps the params bank), and
/// updates STATE in place.
fn emit_state_update(asm: &mut ModelAsm, l: &StateWramLayout, scales_addr: u16, decay_addr: u16) {
    asm.label("state_update");
    ld_r_imm(asm, Reg8::A, l.topology.state_slots as u8);
    a_to(asm, ROWCNT);
    ptr_init(asm, HPTR, l.state);
    ptr_init(asm, IPTR, l.acc);
    ptr_init(asm, SPTR, scales_addr);
    ptr_init(asm, DPTR, decay_addr);
    asm.label("su_loop");
    // --- load h (4 bytes, do not advance HPTR yet) ---
    a_from(asm, HPTR);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, HPTR + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    for k in 0..4u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, ST_H + k);
    }
    // sign2 = bit7 of byte3; |h|
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, SIGN2);
    a_from(asm, ST_H + 3);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "su_habs");
    ld_r_imm(asm, Reg8::A, 1);
    a_to(asm, SIGN2);
    neg_mem(asm, ST_H, 4);
    asm.label("su_habs");
    // --- decay product: ST_P = decay * |h| (|h| < 2^24 by invariant) ---
    a_from(asm, ST_H);
    ld_rr(asm, Reg8::E, Reg8::A);
    a_from(asm, ST_H + 1);
    ld_rr(asm, Reg8::D, Reg8::A);
    // decay byte via DPTR
    a_from(asm, DPTR);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, DPTR + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, HI8); // reuse HI8 slot for the decay byte
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, DPTR);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, DPTR + 1);
    a_from(asm, HI8);
    asm.call("mul16x8"); // C:HL = decay * lo16(|h|)
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, ST_P);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, ST_P + 1);
    ld_rr(asm, Reg8::A, Reg8::C);
    a_to(asm, ST_P + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, ST_P + 3);
    a_to(asm, ST_P + 4);
    a_from(asm, ST_H + 2);
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_r_imm(asm, Reg8::D, 0);
    a_from(asm, HI8);
    asm.call("mul16x8"); // C:HL = decay * hi8(|h|) (C = 0)
    a_from(asm, ST_P + 2);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, ST_P + 2);
    a_from(asm, ST_P + 3);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::H),
    });
    a_to(asm, ST_P + 3);
    carry_ripple(asm, ST_P + 4, 1);
    // round-half-away >> 8: |hd| = ST_P[1..4] + carry(ST_P[0] + 128)
    a_from(asm, ST_P);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(128),
    });
    a_from(asm, ST_P + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, ST_H);
    a_from(asm, ST_P + 2);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, ST_H + 1);
    a_from(asm, ST_P + 3);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, ST_H + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, ST_H + 3);
    // re-apply sign
    a_from(asm, SIGN2);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "su_m");
    neg_mem(asm, ST_H, 4);
    asm.label("su_m");
    // --- delta m = scale * acc (exact, sign from acc) ---
    load_de_via_ptr(asm, IPTR); // DE = acc (i16)
    abs_de_store_sign(asm); // SIGN = acc < 0; DE = |acc|
    ld_rr(asm, Reg8::B, Reg8::D);
    ld_rr(asm, Reg8::C, Reg8::E);
    load_de_via_ptr(asm, SPTR); // DE = scale raw
    asm.call("mul16"); // MUL_R = scale * |acc| (u32)
    // |m| >= 2^24 always saturates, even with opposite-sign carry.
    // Handle it before signed addition so extreme products cannot wrap.
    a_from(asm, crate::asm_impl_model::MUL_R + 3);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "su_small_delta");
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jp(Some(Cond::Z), "su_clamp_pos");
    asm.jp(None, "su_clamp_neg");
    asm.label("su_small_delta");
    mem_copy(asm, ST_M, crate::asm_impl_model::MUL_R, 4);
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "su_add");
    neg_mem(asm, ST_M, 4);
    asm.label("su_add");
    // --- h' = decayed + m; saturate to +/-(2^23 - 1) ---
    mem_add(asm, ST_H, ST_M, 4);
    a_from(asm, ST_H + 3);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "su_negrange");
    // positive: in range iff byte3 == 0 and bit7(byte2) == 0
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "su_clamp_pos");
    a_from(asm, ST_H + 2);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "su_store");
    asm.label("su_clamp_pos");
    ld_r_imm(asm, Reg8::A, 0xFF);
    a_to(asm, ST_H);
    a_to(asm, ST_H + 1);
    ld_r_imm(asm, Reg8::A, 0x7F);
    a_to(asm, ST_H + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, ST_H + 3);
    asm.jr(None, "su_store");
    asm.label("su_negrange");
    // The negative rail is 0xFF800001. Exactly -2^23 also clamps.
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0xFF),
    });
    asm.jr(Some(Cond::NZ), "su_clamp_neg");
    a_from(asm, ST_H + 2);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::C), "su_clamp_neg");
    asm.jr(Some(Cond::NZ), "su_store");
    a_from(asm, ST_H + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, ST_H);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "su_store");
    asm.label("su_clamp_neg");
    ld_r_imm(asm, Reg8::A, 0x01);
    a_to(asm, ST_H);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, ST_H + 1);
    ld_r_imm(asm, Reg8::A, 0x80);
    a_to(asm, ST_H + 2);
    ld_r_imm(asm, Reg8::A, 0xFF);
    a_to(asm, ST_H + 3);
    asm.label("su_store");
    store_via_ptr_from(asm, HPTR, ST_H, 4);
    a_from(asm, ROWCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, ROWCNT);
    asm.jp(Some(Cond::NZ), "su_loop");
    asm.i(Instr::Ret { cond: None });
}

/// Encode one generated row of the ternary `state_out` projection over the
/// WRAM i32 state vector (`l.state + 4*j` for `j in 0..state_slots`), keeping
/// the 4-byte little-endian accumulator in `C, B, E, D` (LSB to MSB) and
/// writing the i32 result directly to `sacc_base + 4*row`.
///
/// Each `+1` weight costs 4 M-cycles/byte (16M/slot), each `-1` weight costs
/// 6 M-cycles/byte (24M/slot, with the trailing `inc hl` elided when the next
/// nonzero column reloads `HL` or ends the row), and zero runs jump straight
/// to the next nonzero slot via `ld hl, imm16` (3M). `SP` is never touched.
fn encode_state_out_row(
    layer: &crate::model_ref::TernaryLayer,
    row: usize,
    state_base: u16,
    sacc_base: u16,
) -> Result<Vec<u8>, ModelRomError> {
    const ACC_REGS: [Reg8; 4] = [Reg8::C, Reg8::B, Reg8::E, Reg8::D];
    let mut bytes = Vec::new();
    let mut push = |instr: Instr| -> Result<(), ModelRomError> {
        bytes.extend_from_slice(&encode_instr(&instr)?);
        Ok(())
    };

    let weights = layer.row(row);
    let nonzeros: Vec<(usize, i8)> = weights
        .iter()
        .enumerate()
        .filter_map(|(j, &w)| (w != 0).then_some((j, w)))
        .collect();
    let dst = sacc_base + 4 * row as u16;

    if nonzeros.is_empty() {
        push(Instr::Ld16Imm {
            dst: Reg16Data::HL,
            imm: dst,
        })?;
        push(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        })?;
        for k in 0..4usize {
            if k < 3 {
                push(Instr::LdReg16AddrFromA {
                    dst: Reg16Addr::Hli,
                })?;
            } else {
                push(Instr::Ld8HlFromReg { src: Reg8::A })?;
            }
        }
        return Ok(bytes);
    }

    let first_is_pos = nonzeros[0].1 == 1;
    if !first_is_pos {
        push(Instr::Ld16Imm {
            dst: Reg16Data::BC,
            imm: 0,
        })?;
        push(Instr::Ld16Imm {
            dst: Reg16Data::DE,
            imm: 0,
        })?;
    }

    let mut prev_j: Option<usize> = None;
    for (idx, &(j, w)) in nonzeros.iter().enumerate() {
        let next_adjacent = nonzeros.get(idx + 1).is_some_and(|&(nj, _)| nj == j + 1);
        if prev_j != Some(j.wrapping_sub(1)) {
            push(Instr::Ld16Imm {
                dst: Reg16Data::HL,
                imm: state_base + 4 * j as u16,
            })?;
        }
        if idx == 0 && first_is_pos {
            // Seed C,B,E,D directly from the first +1 state slot (saves zeroing + 4 ALU ops).
            for (k, &r) in ACC_REGS.iter().enumerate() {
                if k < 3 || next_adjacent {
                    push(Instr::LdAFromReg16Addr {
                        src: Reg16Addr::Hli,
                    })?;
                } else {
                    push(Instr::Ld8RegFromHl { dst: Reg8::A })?;
                }
                push(Instr::Ld8Reg {
                    dst: r,
                    src: Reg8::A,
                })?;
            }
        } else if w == 1 {
            for (k, &r) in ACC_REGS.iter().enumerate() {
                if k < 3 || next_adjacent {
                    push(Instr::LdAFromReg16Addr {
                        src: Reg16Addr::Hli,
                    })?;
                } else {
                    push(Instr::Ld8RegFromHl { dst: Reg8::A })?;
                }
                push(if k == 0 {
                    Instr::AddA {
                        src: AluSrc8::Reg(r),
                    }
                } else {
                    Instr::AdcA {
                        src: AluSrc8::Reg(r),
                    }
                })?;
                push(Instr::Ld8Reg {
                    dst: r,
                    src: Reg8::A,
                })?;
            }
        } else {
            for (k, &r) in ACC_REGS.iter().enumerate() {
                push(Instr::Ld8Reg {
                    dst: Reg8::A,
                    src: r,
                })?;
                push(if k == 0 {
                    Instr::SubA {
                        src: AluSrc8::HlIndirect,
                    }
                } else {
                    Instr::SbcA {
                        src: AluSrc8::HlIndirect,
                    }
                })?;
                push(Instr::Ld8Reg {
                    dst: r,
                    src: Reg8::A,
                })?;
                if k < 3 || next_adjacent {
                    // 16-bit INC HL preserves the carry flag across bytes.
                    push(Instr::Inc16 { dst: Reg16Data::HL })?;
                }
            }
        }
        prev_j = Some(j);
    }

    // Store C,B,E,D (LE i32) into l.sacc + 4*row.
    push(Instr::Ld16Imm {
        dst: Reg16Data::HL,
        imm: dst,
    })?;
    for (k, &r) in ACC_REGS.iter().enumerate() {
        push(Instr::Ld8Reg {
            dst: Reg8::A,
            src: r,
        })?;
        if k < 3 {
            push(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            })?;
        } else {
            push(Instr::Ld8HlFromReg { src: Reg8::A })?;
        }
    }
    Ok(bytes)
}

/// Greedily pack generated `state_out` rows into callable switchable-bank code
/// chunks (`<= BANK_BYTES` each, entered at [`CHUNK_ENTRY`] and terminated by
/// `RET`). Never touches `SP`.
fn build_state_out_chunks(
    layer: &crate::model_ref::TernaryLayer,
    state_base: u16,
    sacc_base: u16,
) -> Result<Vec<Vec<u8>>, ModelRomError> {
    let ret = encode_instr(&Instr::Ret { cond: None })?;
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    for row in 0..layer.rows() {
        let row_bytes = encode_state_out_row(layer, row, state_base, sacc_base)?;
        if row_bytes.len() + ret.len() > BANK_BYTES {
            return Err(ModelRomError::RowTooLargeForBank {
                row_bytes: row_bytes.len(),
            });
        }
        if !current.is_empty() && current.len() + row_bytes.len() + ret.len() > BANK_BYTES {
            current.extend_from_slice(&ret);
            chunks.push(std::mem::take(&mut current));
        }
        current.extend_from_slice(&row_bytes);
    }
    current.extend_from_slice(&ret);
    chunks.push(current);
    Ok(chunks)
}

/// `state_out_ep`: per output row, `p = sign(acc2) * min(127,
/// (scale * |acc2| + 32768) >> 16)`; writes `p + 128` to the YACT dump and
/// adds `y_lut[p]` (i16) into the i24 residual. Caller maps the params bank.
fn emit_state_out_epilogue(asm: &mut ModelAsm, l: &StateWramLayout, scales_addr: u16) {
    asm.label("state_out_ep");
    ld_r_imm(asm, Reg8::A, l.topology.d_model as u8);
    a_to(asm, ROWCNT);
    ptr_init(asm, IPTR, l.sacc);
    ptr_init(asm, XPTR, l.x);
    ptr_init(asm, YPTR, l.dump_yact);
    ptr_init(asm, SPTR, scales_addr);
    asm.label("sep_loop");
    load_via_ptr_to(asm, IPTR, ST_H, 4); // acc2 (i32)
    load_de_via_ptr(asm, SPTR); // DE = scale raw
    ld_rr(asm, Reg8::A, Reg8::E);
    a_to(asm, SC2);
    ld_rr(asm, Reg8::A, Reg8::D);
    a_to(asm, SC2 + 1);
    // sign + abs of acc2
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, SIGN);
    a_from(asm, ST_H + 3);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "sep_abs");
    ld_r_imm(asm, Reg8::A, 1);
    a_to(asm, SIGN);
    neg_mem(asm, ST_H, 4);
    asm.label("sep_abs");
    // saturation shortcut: |acc2| >= 2^23 -> q = 127 (or 0 when scale == 0)
    a_from(asm, ST_H + 3);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "sep_sat");
    a_from(asm, ST_H + 2);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "sep_mul");
    asm.label("sep_sat");
    a_from(asm, SC2);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SC2 + 1);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "sep_sat127");
    ld_r_imm(asm, Reg8::E, 0);
    asm.jp(None, "sep_apply");
    asm.label("sep_sat127");
    ld_r_imm(asm, Reg8::E, 127);
    asm.jp(None, "sep_apply");
    // full path: OEP_A = scale * |acc2| (40-bit), then round >> 16
    asm.label("sep_mul");
    a_from(asm, ST_H);
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, ST_H + 1);
    ld_rr(asm, Reg8::B, Reg8::A); // BC = lo16(|acc2|)
    a_from(asm, SC2);
    ld_rr(asm, Reg8::E, Reg8::A);
    a_from(asm, SC2 + 1);
    ld_rr(asm, Reg8::D, Reg8::A); // DE = scale
    asm.call("mul16"); // MUL_R = scale * lo16 (u32), DE preserved
    mem_copy(asm, OEP_A, crate::asm_impl_model::MUL_R, 4);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, OEP_A + 4);
    a_from(asm, ST_H + 2); // hi7(|acc2|), bit7 clear on this path
    asm.call("mul16x8"); // C:HL = hi7 * scale
    a_from(asm, OEP_A + 2);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, OEP_A + 2);
    a_from(asm, OEP_A + 3);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::H),
    });
    a_to(asm, OEP_A + 3);
    a_from(asm, OEP_A + 4);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, OEP_A + 4);
    // += 0x8000
    a_from(asm, OEP_A + 1);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, OEP_A + 1);
    carry_ripple(asm, OEP_A + 2, 3);
    // q = min(127, OEP_A >> 16)
    a_from(asm, OEP_A + 3);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, OEP_A + 4);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "sep_q127");
    a_from(asm, OEP_A + 2);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(128),
    });
    asm.jr(Some(Cond::C), "sep_qok");
    asm.label("sep_q127");
    ld_r_imm(asm, Reg8::A, 127);
    asm.label("sep_qok");
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.label("sep_apply");
    // y dump byte = 128 +/- q; y LUT entry at y_lut + 254 +/- 2q
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "sep_neg");
    ld_r_imm(asm, Reg8::A, 128);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.ld16_label(Reg16Data::HL, "y_lut", 254);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    }); // A = 2q (q <= 127, no carry)
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.jr(None, "sep_fetch");
    asm.label("sep_neg");
    ld_r_imm(asm, Reg8::A, 128);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.ld16_label(Reg16Data::HL, "y_lut", 254);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::SbcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.label("sep_fetch");
    // DE = i16 LUT entry
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    // y dump write (C holds the dump byte)
    a_from(asm, YPTR);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, YPTR + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, YPTR);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, YPTR + 1);
    // sign-extend DE to 3 bytes (B) and add into X[row] (i24)
    ld_r_imm(asm, Reg8::B, 0);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::D),
    });
    asm.jr(Some(Cond::Z), "sep_add");
    ld_r_imm(asm, Reg8::B, 0xFF);
    asm.label("sep_add");
    asm.call("resid_add24");
    a_from(asm, ROWCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, ROWCNT);
    asm.jp(Some(Cond::NZ), "sep_loop");
    asm.i(Instr::Ret { cond: None });
}

/// `resid_add24`: X[row] += B:DE (24-bit wrapping) via XPTR, advancing XPTR
/// by one 3-byte lane. Shared by the state and down epilogues.
fn emit_resid_add24(asm: &mut ModelAsm) {
    asm.label("resid_add24");
    a_from(asm, XPTR);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, XPTR + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, XPTR);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, XPTR + 1);
    asm.i(Instr::Ret { cond: None });
}

/// `udiv254w`: DIV_NUM (u32) / 254 -> B:DE (u24 quotient), the wide twin of
/// `udiv254` for the v2 clamp-free i24 down-delta carrier. The caller must
/// guarantee DIV_NUM < 254 * 2^23 (in fact exact for all DIV_NUM < 254 * 2^24,
/// i.e. high byte < 254) — the lowering's structural per-row delta bound
/// (`DownDeltaEscapesI24`) proves this for every reachable numerator.
///
/// Exact byte-serial base-256 reduction using `256*r + b = 254*r + (b + r + r)`:
/// with `r <= 253` and `b <= 255`, each `A += r` carry shifts 256 -> `q += 1`
/// and `A += 2` (since `(A + r) - 256 <= 252`, adding 2 never carries), and a
/// final `cp 254` reduces `{254, 255}` to `{0, 1}` with `q += 1`. Runs in
/// ~66 M-cycles and ~80 bytes of ROM0 with zero tables and preserves `SP`,
/// mapped ROM bank, and `SIGN`.
fn emit_udiv254w(asm: &mut ModelAsm) {
    asm.label("udiv254w");
    ld16(asm, Reg16Data::HL, DIV_NUM + 3);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hld,
    });
    ld_rr(asm, Reg8::C, Reg8::A); // C = initial remainder r = b3 (< 254)

    for (step, dst) in [(2u8, Reg8::B), (1, Reg8::D), (0, Reg8::E)] {
        let s1 = format!("ud254w_s{step}_1");
        let s2 = format!("ud254w_s{step}_2");
        let s3 = format!("ud254w_s{step}_3");
        if step > 0 {
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hld,
            });
        } else {
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
        }
        ld_rr(asm, dst, Reg8::C);
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::C),
        });
        asm.jr(Some(Cond::NC), &s1);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(dst),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Imm(2),
        });
        asm.label(&s1);
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::C),
        });
        asm.jr(Some(Cond::NC), &s2);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(dst),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Imm(2),
        });
        asm.label(&s2);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(254),
        });
        asm.jr(Some(Cond::C), &s3);
        asm.i(Instr::SubA {
            src: AluSrc8::Imm(254),
        });
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(dst),
        });
        asm.label(&s3);
        if step > 0 {
            ld_rr(asm, Reg8::C, Reg8::A);
        }
    }
    asm.i(Instr::Ret { cond: None });
}

/// Shared epilogue tail: |delta| in DE (u16, `wide = false`; B is zeroed
/// here) or B:DE (u24, `wide = true`; B live from `udiv254w`), SIGN live.
/// Sign-extend/negate into B:DE and add into X[row] (i24 wrapping),
/// advancing XPTR. The narrow emission is byte-identical to the pre-v2 form.
fn emit_delta_apply24(asm: &mut ModelAsm, neg_label: &str, add_label: &str, wide: bool) {
    if !wide {
        ld_r_imm(asm, Reg8::B, 0);
    }
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), add_label);
    asm.label(neg_label);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.label(add_label);
    asm.call("resid_add24");
}

// ---------------------------------------------------------------------------
// MoE fixed-point router (deploy step 4)
// ---------------------------------------------------------------------------

/// `dst[0..n] := 0` (byte fill). Clobbers A.
fn emit_mem_zero_n(asm: &mut ModelAsm, dst: u16, n: usize) {
    ld_r_imm(asm, Reg8::A, 0);
    for i in 0..n {
        a_to(asm, dst + i as u16);
    }
}

/// `dst[0..n] := src[0..n]` (byte copy). Clobbers A.
fn emit_mem_copy_n(asm: &mut ModelAsm, dst: u16, src: u16, n: usize) {
    for i in 0..n {
        let i = i as u16;
        a_from(asm, src + i);
        a_to(asm, dst + i);
    }
}

/// Call one of the shared 8-byte mem-op routines (`rt_add8`, `rt_sub8`,
/// `rt_neg8`, `rt_copy8`) with `HL = dst`, `DE = src`. Clobbers A, B, DE, HL.
fn emit_m8(asm: &mut ModelAsm, routine: &str, dst: u16, src: u16) {
    ld16(asm, Reg16Data::HL, dst);
    ld16(asm, Reg16Data::DE, src);
    asm.call(routine);
}

/// Call `rt_zero8` with `HL = dst`. Clobbers A, HL.
fn emit_zero8(asm: &mut ModelAsm, dst: u16) {
    ld16(asm, Reg16Data::HL, dst);
    asm.call("rt_zero8");
}

/// `mag[0..n] := |src[0..n]|` and store the sign (0 = non-negative, 1 =
/// negative) of the signed `n`-byte little-endian `src` into `sign_addr`.
/// Two's-complement negate when the top byte's bit 7 is set. Clobbers A, B.
fn emit_abs_to_mag(asm: &mut ModelAsm, mag: u16, src: u16, n: usize, sign_addr: u16) {
    let neg = asm.fresh("rt_neg");
    let done = asm.fresh("rt_absdone");
    // sign := (src[n-1] & 0x80) ? 1 : 0
    a_from(asm, src + (n - 1) as u16);
    asm.i(Instr::AndA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::NZ), &neg);
    // non-negative: mag := src, sign := 0
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, sign_addr);
    if n == 8 {
        emit_m8(asm, "rt_copy8", mag, src);
    } else {
        emit_mem_copy_n(asm, mag, src, n);
    }
    asm.jr(None, &done);
    // negative: mag := -src, sign := 1
    asm.label(&neg);
    ld_r_imm(asm, Reg8::A, 1);
    a_to(asm, sign_addr);
    if n == 8 {
        emit_m8(asm, "rt_neg8", mag, src);
    } else {
        emit_negate_n(asm, mag, src, n);
    }
    asm.label(&done);
}

/// `dst[0..n] := -src[0..n]` (two's complement negate into a separate buffer).
/// Clobbers A, B. Correct multi-byte: `dst = 0 - src` with a borrow chain,
/// loading each `src` byte into `B` first so `A` can be zeroed as the minuend
/// (LD does not touch flags, so the borrow survives).
fn emit_negate_n(asm: &mut ModelAsm, dst: u16, src: u16, n: usize) {
    for i in 0..n {
        let i = i as u16;
        a_from(asm, src + i);
        ld_rr(asm, Reg8::B, Reg8::A);
        ld_r_imm(asm, Reg8::A, 0);
        asm.i(if i == 0 {
            Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            }
        } else {
            Instr::SbcA {
                src: AluSrc8::Reg(Reg8::B),
            }
        });
        a_to(asm, dst + i);
    }
}

/// Load the little-endian 16-bit limb at `addr` into `BC` (`C` = low byte).
fn emit_load_bc(asm: &mut ModelAsm, addr: u16) {
    a_from(asm, addr);
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, addr + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
}

/// Load the little-endian 16-bit limb at `addr` into `DE` (`E` = low byte).
fn emit_load_de(asm: &mut ModelAsm, addr: u16) {
    a_from(asm, addr);
    ld_rr(asm, Reg8::E, Reg8::A);
    a_from(asm, addr + 1);
    ld_rr(asm, Reg8::D, Reg8::A);
}

/// Emit the shared `rt_magmul` routine: `prod[0..8] := mag_a[0..4] *
/// mag_b[0..8]` keeping only the low 64 bits (mod 2^64, matching the host's
/// wrapping `i64` product). Unsigned schoolbook over 16-bit limbs using the
/// shared `mul16` routine (BC*DE -> MUL_R u32). `mag_a` is 2 limbs, `mag_b` is
/// 4 limbs; partials at limb offset `>= 4` are dropped (they only affect the
/// bits at or above 64). Emitted ONCE (fixed `l.acc`-relative operands) and
/// `call`ed from both router phases. Clobbers A, BC, HL; uses `MUL_R`.
fn emit_mag_mul(asm: &mut ModelAsm, prod: u16, mag_a: u16, mag_b: u16) {
    use crate::asm_impl_model::MUL_R;
    asm.label("rt_magmul");
    emit_mem_zero_n(asm, prod, 8);
    for i in 0..2usize {
        for j in 0..4usize {
            if i + j >= 4 {
                continue;
            }
            // MUL_R (u32) = mag_a_limb[i] * mag_b_limb[j]
            emit_load_bc(asm, mag_a + (2 * i) as u16);
            emit_load_de(asm, mag_b + (2 * j) as u16);
            asm.call("mul16");
            // prod[2*(i+j)..] += MUL_R (4 bytes), carry to the end (8 bytes).
            let off = (2 * (i + j)) as u16;
            let n = 8 - off as usize; // add MUL_R[0..min(4,n)], then ripple carry
            let add_bytes = n.min(4);
            for b in 0..add_bytes {
                a_from(asm, MUL_R + b as u16);
                ld_rr(asm, Reg8::B, Reg8::A);
                a_from(asm, prod + off + b as u16);
                asm.i(if b == 0 {
                    Instr::AddA {
                        src: AluSrc8::Reg(Reg8::B),
                    }
                } else {
                    Instr::AdcA {
                        src: AluSrc8::Reg(Reg8::B),
                    }
                });
                a_to(asm, prod + off + b as u16);
            }
            // ripple the final carry through the remaining high bytes
            for b in add_bytes..n {
                a_from(asm, prod + off + b as u16);
                asm.i(Instr::AdcA {
                    src: AluSrc8::Imm(0),
                });
                a_to(asm, prod + off + b as u16);
            }
        }
    }
    asm.i(Instr::Ret { cond: None });
}

/// Copy `n` bytes from `(HL)` to fixed `dst`, advancing `HL` by `n` (HLI).
/// Clobbers A; leaves `HL = HL_in + n` so the caller can store it back as an
/// advanced pointer. Clobbers A.
fn emit_copy_hl_to(asm: &mut ModelAsm, dst: u16, n: usize) {
    for i in 0..n {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, dst + i as u16);
    }
}

/// `HL += imm` (16-bit immediate) via `DE`. Clobbers A, DE.
fn emit_add_hl_imm(asm: &mut ModelAsm, imm: u16) {
    if imm == 0 {
        return;
    }
    ld16(asm, Reg16Data::DE, imm);
    asm.i(Instr::AddHl { src: Reg16Data::DE });
}

/// `HL += stride * (byte at k_addr)` via the shared `rt_addk` routine (`HL +=
/// DE * B`). Clobbers A, B, DE. Keeps the router body small (7 call sites).
fn emit_add_hl_k_times(asm: &mut ModelAsm, stride: u16, k_addr: u16) {
    ld16(asm, Reg16Data::DE, stride);
    a_from(asm, k_addr);
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.call("rt_addk");
}

/// Emit the shared `rt_addk` routine: `HL += DE * B` (B a small count). Runs
/// `B` add-DE iterations. Clobbers A, B.
fn emit_rt_addk(asm: &mut ModelAsm) {
    asm.label("rt_addk");
    let loop_l = "rt_addk_loop";
    let done = "rt_addk_done";
    asm.label(loop_l);
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), done);
    asm.i(Instr::AddHl { src: Reg16Data::DE });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(None, loop_l);
    asm.label(done);
    asm.i(Instr::Ret { cond: None });
}

/// `dst[0..n] <<= sh` (logical multi-byte left shift by `sh` bits) via a
/// runtime `sh`-iteration loop over a single-bit multi-byte shift (`sla` byte 0,
/// `rl` the higher bytes). Runtime-looped (not unrolled) to keep the bank-0
/// driver small: `sh = 11` unrolled is ~260 bytes. Clobbers A, B.
fn emit_shl_n(asm: &mut ModelAsm, dst: u16, n: usize, sh: u32) {
    let loop_l = asm.fresh("rt_shl");
    let done = asm.fresh("rt_shl_done");
    ld_r_imm(asm, Reg8::B, sh as u8);
    asm.label(&loop_l);
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), &done);
    for i in 0..n {
        a_from(asm, dst + i as u16);
        if i == 0 {
            asm.i(Instr::Sla {
                target: CbTarget::Reg(Reg8::A),
            });
        } else {
            asm.i(Instr::Rl {
                target: CbTarget::Reg(Reg8::A),
            });
        }
        a_to(asm, dst + i as u16);
    }
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(None, &loop_l);
    asm.label(&done);
}

/// `acc[0..8] := round_half_away(acc >> 16)` (Q16.16 -> integer, matching
/// `FixedRouter`'s `hidden_q`). Computes `mag = (|acc| + 2^15) >> 16`, then
/// re-applies the sign. `tmp` is an 8-byte scratch buffer (caller-owned).
/// Clobbers A, B.
fn emit_round_half_away_shift16(asm: &mut ModelAsm, acc: u16, tmp: u16) {
    let pos = asm.fresh("rt_rpos");
    let store = asm.fresh("rt_rstore");
    // was_neg := acc sign; tmp := |acc|
    a_from(asm, acc + 7);
    asm.i(Instr::AndA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::Z), &pos);
    emit_m8(asm, "rt_neg8", tmp, acc);
    asm.jr(None, &store);
    asm.label(&pos);
    emit_m8(asm, "rt_copy8", tmp, acc);
    asm.label(&store);
    // tmp += 2^15 (add 0x8000 at byte 1, ripple carry)
    a_from(asm, tmp + 1);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, tmp + 1);
    for b in 2..8u16 {
        a_from(asm, tmp + b);
        asm.i(Instr::AdcA {
            src: AluSrc8::Imm(0),
        });
        a_to(asm, tmp + b);
    }
    // tmp >>= 16 (drop low 2 bytes): tmp[i] := tmp[i+2], top 2 bytes := 0
    for i in 0..6u16 {
        a_from(asm, tmp + i + 2);
        a_to(asm, tmp + i);
    }
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, tmp + 6);
    a_to(asm, tmp + 7);
    // acc := was_neg ? -tmp : tmp
    let apply_pos = asm.fresh("rt_apos");
    let apply_done = asm.fresh("rt_adone");
    a_from(asm, acc + 7);
    asm.i(Instr::AndA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::Z), &apply_pos);
    emit_m8(asm, "rt_neg8", acc, tmp);
    asm.jr(None, &apply_done);
    asm.label(&apply_pos);
    emit_m8(asm, "rt_copy8", acc, tmp);
    asm.label(&apply_done);
}

/// Store the signed 8-byte `src` into `HQ[k]` (`hq + k*8`), where `k` is the
/// byte at `k_addr` (small). Clobbers A, B, DE, HL.
fn emit_store_hq_k(asm: &mut ModelAsm, src: u16, hq: u16, k_addr: u16) {
    ld16(asm, Reg16Data::HL, hq);
    emit_add_hl_k_times(asm, 8, k_addr);
    // (HL) := src[0..8]
    for i in 0..8u16 {
        a_from(asm, src + i);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
}

/// Load `HQ[k]` (`hq + k*8`, 8 bytes signed) into `dst`. Clobbers A, B, DE, HL.
fn emit_load_hq_k(asm: &mut ModelAsm, dst: u16, hq: u16, k_addr: u16) {
    ld16(asm, Reg16Data::HL, hq);
    emit_add_hl_k_times(asm, 8, k_addr);
    emit_copy_hl_to(asm, dst, 8);
}

/// `acc[0..8] += prod` if the two operand signs agree (RT_SIGN == RT_SIGN2),
/// else `acc[0..8] -= prod`. Reproduces the host's `acc += (+/-)|w|*|x|` where
/// the term sign is `sign(w) xor sign(x)`. Clobbers A, B.
fn emit_apply_signed(asm: &mut ModelAsm, acc: u16, prod: u16) {
    let sub = asm.fresh("rt_sub");
    let done = asm.fresh("rt_asdone");
    a_from(asm, RT_SIGN);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, RT_SIGN2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::B),
    });
    // A != 0 -> signs differ -> subtract
    asm.jr(Some(Cond::NZ), &sub);
    emit_m8(asm, "rt_add8", acc, prod);
    asm.jr(None, &done);
    asm.label(&sub);
    emit_m8(asm, "rt_sub8", acc, prod);
    asm.label(&done);
}

/// Jump to `le_label` when signed 8-byte `a <= b` (i.e. NOT `a > b`). Used by
/// the argmax's strict-`>` keep test (keep current best on `<=`, take on `>`).
///
/// Signed compare via top-byte sign-flip + unsigned compare: `a > b` (signed)
/// iff `a' > b'` (unsigned) where `a' = a ^ (0x80 << 56)`. `a' > b'` iff the
/// borrow chain `a' - b'` has no final borrow AND `a' != b'`. So jump to
/// `le_label` on `borrow OR equal`.
///
/// Pass 1 accumulates `differs = OR_i (a[i] ^ b[i])` into `E` (sign-flip is
/// XOR-invariant, so raw bytes suffice for equality). Pass 2 runs the `sbc`
/// borrow chain (top byte flipped) and reads the final carry. Clobbers A, B, C,
/// D, E.
fn emit_signed_le(asm: &mut ModelAsm, a: u16, b: u16, le_label: &str) {
    // Pass 1: E := OR_i (a[i] ^ b[i])  (equality flag; E == 0 iff a == b).
    ld_r_imm(asm, Reg8::E, 0);
    for i in 0..8u16 {
        a_from(asm, b + i);
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, a + i);
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::E),
        });
        ld_rr(asm, Reg8::E, Reg8::A);
    }
    // Precompute the sign-flipped top bytes into scratch so the borrow chain
    // does not run a carry-clobbering `xor` mid-chain (LD keeps flags; XOR does
    // not). RT_SIGN := a[7]^0x80, RT_SIGN2 := b[7]^0x80.
    a_from(asm, a + 7);
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, RT_SIGN);
    a_from(asm, b + 7);
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, RT_SIGN2);
    // Pass 2: borrow chain a' - b'. Carry after the last sbc is the final borrow
    // (a' < b' unsigned). Only LD/a_from/a_to between the sbc ops (flag-safe).
    for i in 0..8u16 {
        let b_addr = if i == 7 { RT_SIGN2 } else { b + i };
        let a_addr = if i == 7 { RT_SIGN } else { a + i };
        a_from(asm, b_addr);
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, a_addr);
        asm.i(if i == 0 {
            Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            }
        } else {
            Instr::SbcA {
                src: AluSrc8::Reg(Reg8::B),
            }
        });
        // discard the difference byte (we only need the final carry)
    }
    // borrow (carry set) -> a < b -> a <= b -> jump le
    asm.jr(Some(Cond::C), le_label);
    // no borrow: a >= b. If equal (E == 0) -> a <= b -> jump le.
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), le_label);
    // else a > b: fall through (caller's "take").
}

/// `moe_router`: the on-device twin of
/// [`crate::state_model_ref::FixedRouter::route`]. Reproduces the host argmax
/// with PURELY INTEGER arithmetic from the SAME quantized tables (win_q/bin_q/
/// wout_q/bout_q, byte-for-byte the bytes `FixedRouter::param_bytes` produced
/// into the params bank), so host and ROM route identically by construction.
///
/// Caller contract: the **params bank is mapped**, `RT_ROFF` holds
/// `CHUNK_ENTRY + router_off[block]` (the router table's params-bank address),
/// and the residual `l.x` holds the raw pre-norm residual (i24 Q19.5, 3-byte LE
/// per lane). On return `S_EXPERT_SEL_ADDR` holds the selected expert index.
/// The routine reads memory only through `HL`/direct loads (never `SP`), so the
/// stack is untouched and no SP save/restore is needed.
///
/// Wide accumulators live in the matvec accumulator arena `l.acc` (disjoint
/// lifetime: this runs before norm24/up-matvec touch `l.acc`):
///   HQ    = l.acc              hidden_q[k], rank * 8 bytes (i64 LE)
///   ACC   = HQ + rank*8        running i64 accumulator (8)
///   SUM   = ACC + 8            phase-1 inner sum S = sum_c win*x (8)
///   BEST  = SUM + 8            argmax best raw[e] (8, i64)
///   MA    = BEST + 8           magnitude of win_q/wout_q (4)
///   MB    = MA + 4             magnitude of x_i24 / hidden_q (8)
///   PROD  = MB + 8             magnitude product low 64 bits (8)
fn emit_moe_router(asm: &mut ModelAsm, l: &StateWramLayout, moe: &MoePlan, rank: usize) {
    let d_model = moe.d_model;
    let n_experts = moe.n_experts;
    let hq = l.acc;
    let acc = hq + (rank * 8) as u16;
    let sum = acc + 8;
    let best = sum + 8;
    let ma = best + 8;
    let mb = ma + 4;
    let prod = mb + 8;

    // Offsets (bytes) of the four tables inside the router blob (relative to
    // RT_ROFF). win_q: rank*d_model i32; bin_q: rank i64; wout_q: n_experts*rank
    // i32; bout_q: n_experts i64.
    let win_bytes = (rank * d_model * 4) as u16;
    let bin_bytes = (rank * 8) as u16;
    let wout_bytes = (n_experts * rank * 4) as u16;

    // `moe_setup` is the blob ENTRY: it must be emitted first so it sits at
    // CHUNK_ENTRY (0x4000) in the mapped router bank, which is where the driver
    // `call`s. It runs the router (picks EXPERT_SEL), then caches the selected
    // expert's 12-byte dispatch entry (from the `moe_disp` table appended after
    // the code) into RT_DISP. `moe_tables`/`moe_disp` are data labels resolved
    // at the tail of this same blob.
    asm.label("moe_setup");
    asm.ld16_label(Reg16Data::HL, "moe_tables", 0);
    emit_store_hl_to(asm, RT_ROFF);
    asm.call("moe_router");
    asm.ld16_label(Reg16Data::HL, "moe_disp", 0);
    emit_add_hl_k_times(asm, MOE_DISP_ENTRY as u16, S_EXPERT_SEL_ADDR);
    emit_copy_hl_to(asm, RT_DISP, MOE_DISP_ENTRY);
    asm.i(Instr::Ret { cond: None });

    // Shared 8-byte memory-op subroutines (HL = dst, DE = src). Emitted once;
    // the router calls them instead of inlining every 8-byte op, keeping the
    // bank-0 driver within budget. Each preserves nothing but the target
    // buffers; callers reload pointers. `rt_zero8` ignores DE.
    asm.label("rt_zero8");
    ld_r_imm(asm, Reg8::A, 0);
    for _ in 0..8 {
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    asm.i(Instr::Ret { cond: None });
    // rt_copy8: (HL) := (DE)  [dst := src]
    asm.label("rt_copy8");
    for _ in 0..8 {
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    asm.i(Instr::Ret { cond: None });
    // rt_add8: (HL) += (DE)  (carry chain; LD keeps flags)
    asm.label("rt_add8");
    for i in 0..8 {
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        ld_rr(asm, Reg8::B, Reg8::A);
        asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
        asm.i(if i == 0 {
            Instr::AddA {
                src: AluSrc8::Reg(Reg8::B),
            }
        } else {
            Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            }
        });
        asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
        asm.i(Instr::Inc16 { dst: Reg16Data::HL });
    }
    asm.i(Instr::Ret { cond: None });
    // rt_sub8: (HL) -= (DE)
    asm.label("rt_sub8");
    for i in 0..8 {
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        ld_rr(asm, Reg8::B, Reg8::A);
        asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
        asm.i(if i == 0 {
            Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            }
        } else {
            Instr::SbcA {
                src: AluSrc8::Reg(Reg8::B),
            }
        });
        asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
        asm.i(Instr::Inc16 { dst: Reg16Data::HL });
    }
    asm.i(Instr::Ret { cond: None });
    // rt_neg8: (HL) := -(DE)  (0 - src, borrow chain)
    asm.label("rt_neg8");
    for i in 0..8 {
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        ld_rr(asm, Reg8::B, Reg8::A);
        ld_r_imm(asm, Reg8::A, 0);
        asm.i(if i == 0 {
            Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            }
        } else {
            Instr::SbcA {
                src: AluSrc8::Reg(Reg8::B),
            }
        });
        asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
        asm.i(Instr::Inc16 { dst: Reg16Data::HL });
    }
    asm.i(Instr::Ret { cond: None });

    // Emit the shared magnitude-multiply and HL-stride routines once.
    emit_mag_mul(asm, prod, ma, mb);
    emit_rt_addk(asm);
    // `rt_term`: PROD := |MA|*|MB| (low 64); then ACC += PROD if the two operand
    // signs (RT_SIGN, RT_SIGN2) agree, else ACC -= PROD. The shared accumulate
    // step for both router phases (both use ACC as the running i64 accumulator).
    asm.label("rt_term");
    asm.call("rt_magmul");
    emit_apply_signed(asm, acc, prod);
    asm.i(Instr::Ret { cond: None });
    // `rt_abs_ma`: load the 4-byte weight at `(RT_WPTR)` into MA, advance
    // RT_WPTR by 4, then MA := |MA| with sign -> RT_SIGN. Both router phases
    // stream weights this way.
    asm.label("rt_abs_ma");
    emit_load_hl_from(asm, RT_WPTR);
    emit_copy_hl_to(asm, ma, 4);
    emit_store_hl_to(asm, RT_WPTR);
    emit_abs_to_mag(asm, ma, ma, 4, RT_SIGN);
    asm.i(Instr::Ret { cond: None });

    asm.label("moe_router");

    // ---- Phase 1: hidden_q[k] = round_half_away( (bin_q[k] + S<<11) >> 16 ) ----
    // where S = sum_c win_q[k,c] * x_i24[c] (exact factoring of the host's
    // sum_c win_q * (x<<11): shift distributes over the sum with no i64 overflow
    // — S < 2^51, bin_q + S<<11 < 2^62).
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, RT_K); // k = 0
    asm.label("rt_k_loop");
    // ACC := 0 ; WPTR := RT_ROFF + k*d_model*4 ; XPTR := l.x ; CCNT := d_model.
    // ACC is the running i64 sum S = sum_c win_q[k,c]*x_i24[c].
    emit_zero8(asm, acc);
    emit_load_hl_from(asm, RT_ROFF);
    emit_add_hl_k_times(asm, (d_model * 4) as u16, RT_K);
    emit_store_hl_to(asm, RT_WPTR);
    ld16(asm, Reg16Data::HL, l.x);
    emit_store_hl_to(asm, RT_XPTR);
    ld_r_imm(asm, Reg8::A, d_model as u8);
    a_to(asm, RT_CCNT);
    asm.label("rt_c_loop");
    // MA := |win_q(*WPTR)| (4 bytes), advancing WPTR; sign -> RT_SIGN.
    asm.call("rt_abs_ma");
    // MB := |x_i24(*XPTR)| (3 bytes, zero-extended to 8), sign -> RT_SIGN2
    emit_zero8(asm, mb);
    emit_load_hl_from(asm, RT_XPTR);
    emit_copy_hl_to(asm, mb, 3);
    emit_store_hl_to(asm, RT_XPTR); // advance XPTR by 3
    emit_abs_to_mag(asm, mb, mb, 3, RT_SIGN2);
    // ACC += (+/-)|MA|*|MB|
    asm.call("rt_term");
    // CCNT-- ; loop
    a_from(asm, RT_CCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, RT_CCNT);
    asm.jp(Some(Cond::NZ), "rt_c_loop");
    // ACC <<= 11 (S << 11), then ACC += bin_q[k] (hidden_acc at Q32.32).
    emit_shl_n(asm, acc, 8, 11);
    // bin_q[k] at RT_ROFF + win_bytes + k*8 -> SUM (temp), then ACC += SUM
    emit_load_hl_from(asm, RT_ROFF);
    emit_add_hl_imm(asm, win_bytes);
    emit_add_hl_k_times(asm, 8, RT_K);
    emit_copy_hl_to(asm, sum, 8);
    emit_m8(asm, "rt_add8", acc, sum);
    // hidden_q[k] := round_half_away(ACC >> 16) into HQ + k*8
    emit_round_half_away_shift16(asm, acc, best); // uses `best` as |acc| scratch
    // store ACC (now the rounded signed hidden_q) to HQ + k*8
    emit_store_hq_k(asm, acc, hq, RT_K);
    // k++ ; if k < rank loop
    a_from(asm, RT_K);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, RT_K);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(rank as u8),
    });
    asm.jp(Some(Cond::C), "rt_k_loop");

    // ---- Phase 2: raw[e] = bout_q[e] + sum_k wout_q[e,k]*hidden_q[k]; argmax ----
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, RT_E);
    a_to(asm, RT_HAVE); // no best yet
    asm.label("rt_e_loop");
    // ACC := bout_q[e] (at RT_ROFF + win_bytes + bin_bytes + wout_bytes + e*8)
    emit_load_hl_from(asm, RT_ROFF);
    emit_add_hl_imm(asm, win_bytes + bin_bytes + wout_bytes);
    emit_add_hl_k_times(asm, 8, RT_E);
    emit_copy_hl_to(asm, acc, 8);
    // WPTR := RT_ROFF + win_bytes + bin_bytes + e*rank*4 (wout_q row e)
    emit_load_hl_from(asm, RT_ROFF);
    emit_add_hl_imm(asm, win_bytes + bin_bytes);
    emit_add_hl_k_times(asm, (rank * 4) as u16, RT_E);
    emit_store_hl_to(asm, RT_WPTR);
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, RT_K);
    asm.label("rt_e_k_loop");
    // MA := |wout_q(*WPTR)| (4), advancing WPTR; sign -> RT_SIGN.
    asm.call("rt_abs_ma");
    // MB := |hidden_q[k]| (8), sign -> RT_SIGN2
    emit_load_hq_k(asm, mb, hq, RT_K);
    emit_abs_to_mag(asm, mb, mb, 8, RT_SIGN2);
    // ACC += (+/-)|MA|*|MB|
    asm.call("rt_term");
    // k++ ; if k < rank loop
    a_from(asm, RT_K);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, RT_K);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(rank as u8),
    });
    asm.jp(Some(Cond::C), "rt_e_k_loop");
    // argmax: if !HAVE || ACC > BEST (signed strict) -> take (BEST := ACC,
    // BESTE := e, HAVE := 1). Lowest index wins ties (strict `>`).
    let take = asm.fresh("rt_take");
    let keep = asm.fresh("rt_keep");
    a_from(asm, RT_HAVE);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jp(Some(Cond::Z), &take); // HAVE == 0 -> take unconditionally
    // HAVE != 0: if ACC <= BEST -> keep, else fall through to take.
    emit_signed_le(asm, acc, best, &keep);
    asm.label(&take);
    emit_m8(asm, "rt_copy8", best, acc);
    a_from(asm, RT_E);
    a_to(asm, RT_BESTE);
    ld_r_imm(asm, Reg8::A, 1);
    a_to(asm, RT_HAVE);
    asm.label(&keep);
    // e++ ; if e < n_experts loop
    a_from(asm, RT_E);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, RT_E);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(n_experts as u8),
    });
    asm.jp(Some(Cond::C), "rt_e_loop");
    // EXPERT_SEL := BESTE
    a_from(asm, RT_BESTE);
    a_to(asm, S_EXPERT_SEL_ADDR);
    asm.i(Instr::Ret { cond: None });

    // Blob-local copies of the unsigned multiply (the router runs from a
    // switchable bank; duplicating `mul16`/`mul16x8` here makes the blob fully
    // self-contained — no bank-0 dependency during the router). ~150 bytes of
    // ROM per router bank; ROM is cheap, bank-0 space is not.
    crate::asm_impl_model::emit_mul16x8(asm);
    crate::asm_impl_model::emit_mul16(asm);
}

/// Assemble one block's self-contained router bank for the legacy low-rank
/// fixed-point router (`Rank2`): router code (entry `moe_setup` at CHUNK_ENTRY)
/// followed by the `moe_disp` dispatch table (14 B/expert) and `moe_tables`.
fn build_moe_router_bank(
    l: &StateWramLayout,
    moe: &MoePlan,
    rank: usize,
    disp_data: &[u8],
    router_tables: &[u8],
) -> Result<Vec<u8>, ModelRomError> {
    let mut asm = ModelAsm::new(CHUNK_ENTRY);
    emit_moe_router(&mut asm, l, moe, rank);
    asm.label("moe_disp");
    asm.bytes(disp_data.to_vec());
    asm.label("moe_tables");
    asm.bytes(router_tables.to_vec());
    let (bytes, _labels) = asm.finish()?;
    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }
    Ok(bytes)
}

/// Every ternary entry is stored as the exact i16 dot plus 128.
/// Undo the bias once per row, before merging tile sums.
fn emit_tmac_unbias(asm: &mut ModelAsm, g: usize) {
    let odd = !g.is_multiple_of(2);
    if odd {
        ld_rr(asm, Reg8::A, Reg8::C);
        asm.i(Instr::SubA {
            src: AluSrc8::Imm(128),
        });
        ld_rr(asm, Reg8::C, Reg8::A);
    }
    ld_rr(asm, Reg8::A, Reg8::B);
    let src = AluSrc8::Imm((g / 2) as u8);
    asm.i(if odd {
        Instr::SbcA { src }
    } else {
        Instr::SubA { src }
    });
    ld_rr(asm, Reg8::B, Reg8::A);
}

/// Emit the unrolled primary-page (`P[0..g]`, `2 * rank3`) T-MAC dot product
/// over `g` 4-trit groups from `[hli]` into signed i16 `BC`.
///
/// `P[j] = $A100 + 256*j` for `j = 0..=30`, `P[31] = l.lut_lo_page`.
/// Preserves `$A000..$A0FF`. Clobbers `A, BC, DE`; advances `HL` by `g`.
fn emit_tmac_primary_dot_body(asm: &mut ModelAsm, g: usize, p31_hi: u8) {
    debug_assert!((1..=32).contains(&g));
    // Group 0: seed BC directly from P[0] ($A100).
    ld_r_imm(asm, Reg8::D, 0xA1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::E),
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
    ld_rr(asm, Reg8::B, Reg8::A);
    for idx in 1..g {
        if idx == 31 {
            ld_r_imm(asm, Reg8::D, p31_hi);
        } else {
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::D),
            });
        }
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, Reg8::E, Reg8::A);
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::C),
        });
        ld_rr(asm, Reg8::C, Reg8::A);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::E),
        });
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        asm.i(Instr::AdcA {
            src: AluSrc8::Reg(Reg8::B),
        });
        ld_rr(asm, Reg8::B, Reg8::A);
    }
    emit_tmac_unbias(asm, g);
}

/// Emit the unrolled suffix-page (`P[2*j] + 162 + rank3` lo, `P[2*j+1] + 162 + rank3` hi,
/// with final pair `$BF00 / l.lut_lo_page`) T-MAC dot product over `suff` groups
/// from `[hli]`, either seeding `BC` (`seed_bc = true`) or accumulating into `BC`.
fn emit_tmac_suffix_dot_body(asm: &mut ModelAsm, suff: usize, p31_hi: u8, seed_bc: bool) {
    debug_assert!((1..=16).contains(&suff));
    ld_r_imm(asm, Reg8::D, 0xA1);
    for j in 0..suff {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, Reg8::E, Reg8::A);
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        if j == 0 && seed_bc {
            ld_rr(asm, Reg8::C, Reg8::A);
        } else {
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            ld_rr(asm, Reg8::C, Reg8::A);
        }
        if j == 15 {
            // LD r, imm8 preserves Carry from ADD A, C.
            ld_r_imm(asm, Reg8::D, p31_hi);
        } else {
            // INC r8 preserves Carry from ADD A, C.
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::D),
            });
        }
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        if j == 0 && seed_bc {
            ld_rr(asm, Reg8::B, Reg8::A);
        } else {
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
        }
        if j + 1 < suff {
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::D),
            });
        }
    }
    emit_tmac_unbias(asm, suff);
}

/// Assemble one block's self-contained router bank for the shared-table
/// `ternary_norm` router.
///
/// Caller contract: `norm24` and `tmac_build_up48` have ALREADY run for this
/// block, so all `d_model / 4` group tables are resident in `P[0..31]` (primary
/// bytes `0..=161` and suffix bytes `162..=242`). This routine scores all `E`
/// experts via 48-byte (or `d_model/4`-byte) streams without modifying any LUT
/// byte, selects the lowest `e` attaining strict `>` signed i16 max, writes
/// `chosen` to [`S_EXPERT_SEL_ADDR`], and caches its 14-byte dispatch entry
/// into [`RT_DISP`].
fn build_moe_ternary_norm_router_bank(
    l: &StateWramLayout,
    moe: &MoePlan,
    disp_data: &[u8],
    router_stream: &[u8],
) -> Result<Vec<u8>, ModelRomError> {
    let n_groups = moe.d_model / 4;
    let prim = n_groups.min(32);
    let suff = n_groups.saturating_sub(32);
    let p31_hi = (l.lut_lo_page >> 8) as u8;
    let mut asm = ModelAsm::new(CHUNK_ENTRY);

    asm.label("moe_setup");
    asm.ld16_label(Reg16Data::HL, "moe_router_stream", 0);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_CUR_E),
    });

    asm.label("rt_tn_loop");
    emit_tmac_primary_dot_body(&mut asm, prim, p31_hi);
    if suff > 0 {
        emit_tmac_suffix_dot_body(&mut asm, suff, p31_hi, false);
    }
    // BC holds exact signed i16 score_e. Seed BEST from expert 0; replace only
    // on strict signed `>` (compare hi^0x80, then lo unsigned).
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_CUR_E),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "rt_tn_take");
    ld_rr(&mut asm, Reg8::A, Reg8::B);
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    ld_rr(&mut asm, Reg8::D, Reg8::A); // D = B ^ 0x80
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_HI),
    });
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::D),
    });
    asm.jr(Some(Cond::C), "rt_tn_take"); // BEST_HI < B -> BC > BEST
    asm.jr(Some(Cond::NZ), "rt_tn_keep"); // BEST_HI > B -> BC < BEST
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_LO),
    });
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::C),
    });
    asm.jr(Some(Cond::C), "rt_tn_take"); // BEST_LO < C -> BC > BEST strictly
    asm.jr(None, "rt_tn_keep"); // tie or less -> keep lower index

    asm.label("rt_tn_take");
    ld_rr(&mut asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_LO),
    });
    ld_rr(&mut asm, Reg8::A, Reg8::B);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_HI),
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_CUR_E),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_E),
    });

    asm.label("rt_tn_keep");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_CUR_E),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_CUR_E),
    });
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(moe.n_experts as u8),
    });
    asm.jp(Some(Cond::C), "rt_tn_loop");

    // Publish EXPERT_SEL and copy RT_DISP[chosen] (14 bytes).
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BEST_E),
    });
    a_to(&mut asm, S_EXPERT_SEL_ADDR);
    ld_rr(&mut asm, Reg8::B, Reg8::A);
    asm.ld16_label(Reg16Data::HL, "moe_disp", 0);
    ld16(&mut asm, Reg16Data::DE, MOE_DISP_ENTRY as u16);
    asm.label("rt_tn_disp_mul");
    ld_rr(&mut asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "rt_tn_disp_copy");
    asm.i(Instr::AddHl { src: Reg16Data::DE });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(None, "rt_tn_disp_mul");
    asm.label("rt_tn_disp_copy");
    emit_copy_hl_to(&mut asm, RT_DISP, MOE_DISP_ENTRY);
    asm.i(Instr::Ret { cond: None });

    asm.label("moe_disp");
    asm.bytes(disp_data.to_vec());
    asm.label("moe_router_stream");
    asm.bytes(router_stream.to_vec());

    let (bytes, _labels) = asm.finish()?;
    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }
    Ok(bytes)
}

/// Self-contained switchable-bank blob holding the relocated `isqrt48` routine
/// at [`CHUNK_ENTRY`]. The demo's `norm24` maps this bank and `call`s
/// CHUNK_ENTRY; the routine ends in `ret`, so control returns to `norm24`. The
/// emitted bytes are byte-identical to the bank-0 `isqrt48` (same
/// [`emit_isqrt48`]), just placed at a switchable-bank origin.
fn build_isqrt_bank() -> Result<Vec<u8>, ModelRomError> {
    let mut asm = ModelAsm::new(CHUNK_ENTRY);
    emit_isqrt48(&mut asm);
    let (bytes, _labels) = asm.finish()?;
    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }
    Ok(bytes)
}

/// 8 KiB direct 3-byte square table for `a in 0..2048`, placed at
/// `SQ2048_BANK_ADDR` (`$6000..$7FFF`) inside `isqrt_bank`.
/// Layout: for `hi = a >> 8` (`0..8`) and `lo = a & 255`:
///   `offset = 1024 * hi + 256 * k + lo` holds byte `k in 0..3` of `a * a`.
fn build_sq2048_table() -> Vec<u8> {
    let mut table = vec![0u8; 8 * 1024];
    for hi in 0..8usize {
        for lo in 0..256usize {
            let a = (hi << 8) | lo;
            let sq = (a as u32) * (a as u32);
            let base = hi * 1024 + lo;
            table[base] = (sq & 0xFF) as u8;
            table[base + 256] = ((sq >> 8) & 0xFF) as u8;
            table[base + 512] = ((sq >> 16) & 0xFF) as u8;
        }
    }
    table
}

/// 2 KiB quarter-square multiply tables placed at `QSQ_ROM0_BASE` (`$3800..$3FFF`)
/// in ROM0 (always mapped even while ROMX holds a scale bank):
/// - `$3800..$39FF`: `Q_lo[n] = floor(n^2 / 4) & 0xFF` for `n in 0..=510`
/// - `$3A00..$3BFF`: `Q_hi[n] = floor(n^2 / 4) >> 8`
/// - `$3C00..$3DFF`: `R_lo[n] = floor((n - 255)^2 / 4) & 0xFF`
/// - `$3E00..$3FFF`: `R_hi[n] = floor((n - 255)^2 / 4) >> 8`
///
/// For any `x, y in 0..=255`: `x * y = Q[x + y] - R[x + (~y)]` (exact).
fn build_qsq_rom0_tables() -> Vec<u8> {
    let mut out = vec![0u8; 2048];
    for n in 0..=510usize {
        let q = (n * n) / 4;
        out[n] = (q & 0xFF) as u8;
        out[512 + n] = ((q >> 8) & 0xFF) as u8;
        let diff = n as i32 - 255;
        let r = ((diff * diff) / 4) as usize;
        out[1024 + n] = (r & 0xFF) as u8;
        out[1536 + n] = ((r >> 8) & 0xFF) as u8;
    }
    out
}

/// Fast quarter-square `mul16x8`: `A` (multiplier) x `DE` (multiplicand) ->
/// `C:HL` (24-bit unsigned). Preserves `B` and `DE`; clobbers `A, C, HL` and
/// `HRAM_QSQ_*`. Requires `build_qsq_rom0_tables()` at `QSQ_ROM0_BASE`.
fn emit_mul16x8_qsq(asm: &mut ModelAsm) {
    let q_lo_hi = (QSQ_ROM0_BASE >> 8) as u8;
    let r_lo_hi = q_lo_hi + 4;
    asm.label("mul16x8");
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "qsq_nz");
    ld16(asm, Reg16Data::HL, 0);
    ld_r_imm(asm, Reg8::C, 0);
    asm.i(Instr::Ret { cond: None });

    asm.label("qsq_nz");
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_QSQ_X),
    });
    // P0 = x * E via Q[x + E] - R[x + (~E)]
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, q_lo_hi);
    asm.jr(Some(Cond::NC), "qsq_s0_nc");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.label("qsq_s0_nc");
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::C }); // Q_lo
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A }); // Q_hi
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_QSQ_MID),
    });

    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Cpl);
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_X),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, r_lo_hi);
    asm.jr(Some(Cond::NC), "qsq_d0_nc");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.label("qsq_d0_nc");
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::SubA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_QSQ_LO),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_MID),
    });
    asm.i(Instr::SbcA {
        src: AluSrc8::HlIndirect,
    });
    // Fast return when D == 0: product is 0 : A : HRAM_QSQ_LO
    ld_rr(asm, Reg8::C, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "qsq_hi");
    ld_rr(asm, Reg8::H, Reg8::C);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_LO),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::C, 0);
    asm.i(Instr::Ret { cond: None });

    // P1 = x * D via Q[x + D] - R[x + (~D)], then C:HL = (P1 << 8) + P0
    asm.label("qsq_hi");
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_QSQ_MID),
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_X),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::D),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, q_lo_hi);
    asm.jr(Some(Cond::NC), "qsq_s1_nc");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.label("qsq_s1_nc");
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::C }); // Q_lo
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A }); // Q_hi
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_QSQ_HI),
    });

    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::Cpl);
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_X),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, r_lo_hi);
    asm.jr(Some(Cond::NC), "qsq_d1_nc");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.label("qsq_d1_nc");
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::SubA {
        src: AluSrc8::HlIndirect,
    });
    ld_rr(asm, Reg8::C, Reg8::A); // C = P1_lo
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_HI),
    });
    asm.i(Instr::SbcA {
        src: AluSrc8::HlIndirect,
    }); // A = P1_hi
    ld_rr(asm, Reg8::H, Reg8::A); // H = P1_hi
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_MID),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::C, Reg8::H); // C = P1_hi (preserves Carry)
    ld_rr(asm, Reg8::H, Reg8::A); // H = P0_hi + P1_lo (preserves Carry)
    asm.jr(Some(Cond::NC), "qsq_no_c");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    asm.label("qsq_no_c");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_QSQ_LO),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::Ret { cond: None });
}

/// Bank-0 MoE dispatch routines. `moe_up`/`moe_down` run the selected expert's
/// up/down matvec AND set up the following epilogue, all from the cached
/// dispatch entry (14 bytes: up_bank, up_addr, up_scale, down_bank, down_addr,
/// down_scale, scale_bank). Each expert carries its own `scale_bank` so
/// multi-bank scale packing (`E = 15..=16` at d192/ff384) maps the right bank.
fn emit_moe_bank0_routines(asm: &mut ModelAsm, lowering: WeightLowering) {
    match lowering {
        WeightLowering::V2Dispatch => {
            asm.label("moe_up");
            ld16(asm, Reg16Data::HL, RT_DISP);
            asm.call("moe_mv_prog"); // program + BC from up half (RT_DISP+0..4)
            asm.call("matvec_v2");
            // map scale bank (RT_DISP+12), DE := up_scale (RT_DISP+4)
            a_from(asm, RT_DISP + 12);
            a_to(asm, MBC5_ROMB0);
            a_from(asm, RT_DISP + 13);
            a_to(asm, MBC5_ROMB1);
            emit_load_de(asm, RT_DISP + 4);
            asm.i(Instr::Ret { cond: None });

            asm.label("moe_down");
            ld16(asm, Reg16Data::HL, RT_DISP + 6);
            asm.call("moe_mv_prog"); // program + BC from down half (RT_DISP+6..10)
            asm.call("matvec_v2w");
            a_from(asm, RT_DISP + 12);
            a_to(asm, MBC5_ROMB0);
            a_from(asm, RT_DISP + 13);
            a_to(asm, MBC5_ROMB1);
            emit_load_de(asm, RT_DISP + 10);
            asm.i(Instr::Ret { cond: None });

            // moe_mv_prog: program MBC5 ROMB0/ROMB1 + CHUNK_BANK (bank at (HL),(HL+1))
            // and BC (stream pointer at (HL+2),(HL+3)) from the 4-byte half at (HL).
            asm.label("moe_mv_prog");
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            a_to(asm, MBC5_ROMB0);
            a_to(asm, CHUNK_BANK);
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            a_to(asm, MBC5_ROMB1);
            a_to(asm, CHUNK_BANK + 1);
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            ld_rr(asm, Reg8::C, Reg8::A);
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::Ret { cond: None });
        }
        WeightLowering::TmacPacked => {
            asm.label("moe_up");
            ld16(asm, Reg16Data::HL, RT_DISP);
            asm.call("moe_tmac_prog");
            asm.call("tmac_up");
            a_from(asm, RT_DISP + 12);
            a_to(asm, MBC5_ROMB0);
            a_from(asm, RT_DISP + 13);
            a_to(asm, MBC5_ROMB1);
            emit_load_de(asm, RT_DISP + 4);
            asm.i(Instr::Ret { cond: None });

            asm.label("moe_down");
            ld16(asm, Reg16Data::HL, RT_DISP + 6);
            asm.call("moe_tmac_prog");
            asm.call("tmac_down");
            a_from(asm, RT_DISP + 12);
            a_to(asm, MBC5_ROMB0);
            a_from(asm, RT_DISP + 13);
            a_to(asm, MBC5_ROMB1);
            emit_load_de(asm, RT_DISP + 10);
            asm.i(Instr::Ret { cond: None });

            // moe_tmac_prog: program MBC5 ROMB0/ROMB1 + HRAM_TMAC_BANK from (HL..+2)
            // and load HL := u16 LE at (HL+2..+4).
            asm.label("moe_tmac_prog");
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_BANK_LO),
            });
            a_to(asm, MBC5_ROMB0);
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_BANK_HI),
            });
            a_to(asm, MBC5_ROMB1);
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::H });
            ld_rr(asm, Reg8::L, Reg8::A);
            asm.i(Instr::Ret { cond: None });
        }
        WeightLowering::V3 => unreachable!("MoE does not use V3 lowering"),
    }
}

/// `up_ep16`: DE = scale-table pointer in the mapped params bank.
/// ACT[row] = GELU_LUT[127 + clamp(round_half_away(scale*acc / 256), -127, 127)].
fn emit_up_epilogue16(asm: &mut ModelAsm, l: &StateWramLayout) {
    asm.label("up_ep16");
    ld16(asm, Reg16Data::HL, l.acc);
    ld16(asm, Reg16Data::BC, l.act);
    asm.label("upe16_loop");
    // Park the three advancing cursors on the ordinary stack during math.
    asm.i(Instr::Push {
        src: Reg16Stack::BC,
    });
    for reg in [Reg8::C, Reg8::B] {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, reg, Reg8::A);
    }
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    ld_rr(asm, Reg8::H, Reg8::D);
    ld_rr(asm, Reg8::L, Reg8::E);
    ld_rr(asm, Reg8::D, Reg8::B);
    ld_rr(asm, Reg8::E, Reg8::C);
    for reg in [Reg8::C, Reg8::B] {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, reg, Reg8::A);
    }
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    asm.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(Reg8::D),
    });
    asm.i(Instr::Push {
        src: Reg16Stack::AF,
    });
    asm.jr(Some(Cond::Z), "upe16_abs");
    crate::asm_impl_model::negate_de(asm);
    asm.label("upe16_abs");

    // BC = scale, DE = |acc|. If both operands exceed 255 the result
    // necessarily saturates. Otherwise a single u16 x u8 product suffices.
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.jr(Some(Cond::Z), "upe16_mul");
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "upe16_clamp");
    ld_rr(asm, Reg8::A, Reg8::E);
    ld_rr(asm, Reg8::D, Reg8::B);
    ld_rr(asm, Reg8::E, Reg8::C);
    asm.label("upe16_mul");
    asm.call("mul16x8");
    // C:HL >= 0x7f00 rounds to at least 127. Check before rounding
    // so even 0xffff cannot wrap the middle byte back to zero.
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "upe16_clamp");
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(127),
    });
    asm.jr(Some(Cond::NC), "upe16_clamp");
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.jr(None, "upe16_index");
    asm.label("upe16_clamp");
    ld_r_imm(asm, Reg8::E, 127);
    asm.label("upe16_index");
    asm.i(Instr::Pop {
        dst: Reg16Stack::AF,
    });
    ld_r_imm(asm, Reg8::A, 127);
    asm.jr(Some(Cond::Z), "upe16_plus");
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::E),
    });
    asm.jr(None, "upe16_fetch");
    asm.label("upe16_plus");
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    asm.label("upe16_fetch");
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_r_imm(asm, Reg8::D, 0);
    asm.ld16_label(Reg16Data::HL, "gelu_lut", 0);
    asm.i(Instr::AddHl { src: Reg16Data::DE });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::Pop {
        dst: Reg16Stack::DE,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::BC });
    asm.i(Instr::Inc16 { dst: Reg16Data::BC });
    // Compare both bytes so widths above 255 run to completion.
    let end = l.act + l.topology.d_ff as u16;
    for (reg, byte) in [(Reg8::C, end as u8), (Reg8::B, (end >> 8) as u8)] {
        ld_rr(asm, Reg8::A, reg);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(byte),
        });
        asm.jp(Some(Cond::NZ), "upe16_loop");
    }
    asm.i(Instr::Ret { cond: None });
}

/// `down_ep24`: DE = scale-table pointer; d_model rows of **i16** accs.
/// X[row] (i24) += (mod 2^24) sign(m) * min(65535, (|m|*2 + 127) / 254)
/// with m = scale * acc — the dense Q-grid formula on the widened residual.
fn emit_down_epilogue24(asm: &mut ModelAsm, l: &StateWramLayout) {
    use crate::asm_impl_model::MUL_R;
    asm.label("down_ep24");
    ld_rr(asm, Reg8::A, Reg8::E);
    a_to(asm, SPTR);
    ld_rr(asm, Reg8::A, Reg8::D);
    a_to(asm, SPTR + 1);
    ld_r_imm(asm, Reg8::A, l.topology.d_model as u8);
    a_to(asm, ROWCNT);
    ptr_init(asm, IPTR, l.acc);
    ptr_init(asm, XPTR, l.x);
    asm.label("d24_loop");
    load_de_via_ptr(asm, IPTR);
    abs_de_store_sign(asm);
    ld_rr(asm, Reg8::B, Reg8::D);
    ld_rr(asm, Reg8::C, Reg8::E);
    load_de_via_ptr(asm, SPTR);
    asm.call("mul16");
    // DIV_NUM = (MUL_R << 1) + 127
    mem_copy(asm, DIV_NUM, MUL_R, 4);
    mem_shl1(asm, DIV_NUM, 4);
    a_from(asm, DIV_NUM);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(127),
    });
    a_to(asm, DIV_NUM);
    carry_ripple(asm, DIV_NUM + 1, 3);
    asm.call("udiv254"); // DE = min(q, 65535)
    emit_delta_apply24(asm, "d24_neg", "d24_add", false);
    a_from(asm, ROWCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, ROWCNT);
    asm.jp(Some(Cond::NZ), "d24_loop");
    asm.i(Instr::Ret { cond: None });
}

/// `down_ep24w`: the wide twin of `down_ep24` over **3-byte i24** accs.
/// m = scale * |acc| via mul16 + mul16x8 (the lowering's structural delta
/// bound guarantees the numerator 2m + 127 < 254 * 2^23 < 2^31), then the
/// exact Q19.5 delta X[row] (i24) += (mod 2^24) sign(m) * ((|m|*2 + 127) /
/// 254) carried in a **clamp-free i24** (state-int-semantics.v2; the v1 u16
/// carrier saturated on the real d192 student, bd-2vkqt).
fn emit_down_epilogue24_wide(asm: &mut ModelAsm, l: &StateWramLayout) {
    use crate::asm_impl_model::MUL_R;
    asm.label("down_ep24w");
    ld_rr(asm, Reg8::A, Reg8::E);
    a_to(asm, SPTR);
    ld_rr(asm, Reg8::A, Reg8::D);
    a_to(asm, SPTR + 1);
    ld_r_imm(asm, Reg8::A, l.topology.d_model as u8);
    a_to(asm, ROWCNT);
    ptr_init(asm, IPTR, l.acc);
    ptr_init(asm, XPTR, l.x);
    asm.label("d24w_loop");
    // Read the signed i24 directly. Keep the low word in DE while
    // taking the magnitude, propagating its borrow into the high byte.
    emit_load_hl_from(asm, IPTR);
    for reg in [Reg8::E, Reg8::D, Reg8::C] {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, reg, Reg8::A);
    }
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, IPTR);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, IPTR + 1);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AndA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, SIGN);
    asm.jr(Some(Cond::Z), "d24w_abs");
    crate::asm_impl_model::negate_de(asm);
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.label("d24w_abs");
    ld_rr(asm, Reg8::A, Reg8::C);
    a_to(asm, ST_H + 2);
    ld_rr(asm, Reg8::C, Reg8::E);
    ld_rr(asm, Reg8::B, Reg8::D);
    load_de_via_ptr(asm, SPTR);

    // A one-byte scale and a two-byte magnitude give an exact u24
    // product. Form 2*m + 127 in registers, including the 25th bit.
    a_from(asm, ST_H + 2);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::D),
    });
    asm.jr(Some(Cond::NZ), "d24w_full");
    ld_rr(asm, Reg8::A, Reg8::E);
    ld_rr(asm, Reg8::D, Reg8::B);
    ld_rr(asm, Reg8::E, Reg8::C);
    asm.call("mul16x8");
    asm.i(Instr::AddHl { src: Reg16Data::HL });
    asm.i(Instr::Rl {
        target: CbTarget::Reg(Reg8::C),
    });
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::Rla);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld16(asm, Reg16Data::DE, 127);
    asm.i(Instr::AddHl { src: Reg16Data::DE });
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, DIV_NUM);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, DIV_NUM + 1);
    for (reg, offset) in [(Reg8::C, 2), (Reg8::B, 3)] {
        ld_rr(asm, Reg8::A, reg);
        asm.i(Instr::AdcA {
            src: AluSrc8::Imm(0),
        });
        a_to(asm, DIV_NUM + offset);
    }
    asm.jp(None, "d24w_div");

    asm.label("d24w_full");
    asm.call("mul16"); // MUL_R = scale * lo16, DE preserved
    mem_copy(asm, DIV_NUM, MUL_R, 4);
    a_from(asm, ST_H + 2); // hi8(|acc|)
    asm.call("mul16x8"); // C:HL = hi8 * scale (C = 0 by the lowering bound)
    a_from(asm, DIV_NUM + 2);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, DIV_NUM + 2);
    a_from(asm, DIV_NUM + 3);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::H),
    });
    a_to(asm, DIV_NUM + 3);
    // DIV_NUM = (m << 1) + 127 (< 254 * 2^23 by the lowering delta bound)
    mem_shl1(asm, DIV_NUM, 4);
    a_from(asm, DIV_NUM);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(127),
    });
    a_to(asm, DIV_NUM);
    carry_ripple(asm, DIV_NUM + 1, 3);
    asm.label("d24w_div");
    asm.call("udiv254w"); // B:DE = q (u24, exact; no clamp)
    emit_delta_apply24(asm, "d24w_neg", "d24w_add", true);
    a_from(asm, ROWCNT);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, ROWCNT);
    asm.jp(Some(Cond::NZ), "d24w_loop");
    asm.i(Instr::Ret { cond: None });
}

/// `emb_copy24`: A = input id LOW byte. Maps the embedding bank holding the
/// id's row (power-of-two `stride` bytes per row, `rows_per_bank` rows per
/// bank) and copies the `3 * d_model`-byte i24 row into X.
///
/// When `wide` (a paged wide-vocab subword model), the id is the u16
/// `S_INPUT_HI_ADDR:S_INPUT_ADDR`; the caller still passes the low byte in `A`,
/// and the routine reads the high byte from `S_INPUT_HI_ADDR`. The bank index
/// `id >> log_rpb` is computed as a full 16-bit shift so ids >= 256 map to the
/// correct embedding bank. The SinglePage (`!wide`) path is byte-identical to
/// the pre-wide emission (id < 256, high byte always 0).
fn emit_emb_copy24(
    asm: &mut ModelAsm,
    l: &StateWramLayout,
    emb_bank0: u16,
    stride: usize,
    wide: bool,
    precompute_state_in: bool,
    compact: bool,
) {
    let rows_per_bank = BANK_BYTES / stride;
    debug_assert!(rows_per_bank.is_power_of_two());
    let log_rpb = rows_per_bank.trailing_zeros();
    let page_shift = stride.trailing_zeros() - 8;
    let mask = (rows_per_bank - 1) as u8;
    asm.label("emb_copy24");
    ld_rr(asm, Reg8::B, Reg8::A);
    if wide {
        // 16-bit id = D:A (D = S_INPUT_HI, A = low byte). bank index =
        // (D:A) >> log_rpb, propagating each bit across the byte boundary via
        // the carry (SRL D; RR A). The result fits the low byte because the ROM
        // planner rejects embedding tables with more than 256 banks; it lands
        // in A for the emb_bank0 add below.
        a_from(asm, S_INPUT_HI_ADDR);
        ld_rr(asm, Reg8::D, Reg8::A);
        ld_rr(asm, Reg8::A, Reg8::B); // A = low byte
        for _ in 0..log_rpb {
            asm.i(Instr::Srl {
                target: CbTarget::Reg(Reg8::D),
            });
            asm.i(Instr::Rr {
                target: CbTarget::Reg(Reg8::A),
            });
        }
    } else {
        // bank = emb_bank0 + (id >> log_rpb), id < 256 (charset SinglePage).
        for _ in 0..log_rpb {
            asm.i(Instr::Srl {
                target: CbTarget::Reg(Reg8::A),
            });
        }
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((emb_bank0 & 0xFF) as u8),
    });
    a_to(asm, MBC5_ROMB0); // LD (nn),A preserves flags; carry survives
    ld_r_imm(asm, Reg8::A, (emb_bank0 >> 8) as u8); // LD r,n preserves flags
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, MBC5_ROMB1);
    // HL = 0x4000 + (id & mask) * stride
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::AndA {
        src: AluSrc8::Imm(mask),
    });
    for _ in 0..page_shift {
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::A),
        });
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((CHUNK_ENTRY >> 8) as u8),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    ld_r_imm(asm, Reg8::L, 0);
    if compact {
        // Expand each signed byte to the original i24 residual. Leave HL
        // pointing at the adjacent i32 deltas for state_update.
        ld16(asm, Reg16Data::DE, l.x);
        ld_r_imm(asm, Reg8::B, l.topology.d_model as u8);
        asm.label("ec_compact");
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        for i in 0..3 {
            if i == 1 {
                asm.i(Instr::AddA {
                    src: AluSrc8::Reg(Reg8::A),
                });
                asm.i(Instr::SbcA {
                    src: AluSrc8::Reg(Reg8::A),
                });
            }
            asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
            asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        }
        asm.i(Instr::Dec8 {
            dst: IncDec8Target::Reg(Reg8::B),
        });
        asm.jr(Some(Cond::NZ), "ec_compact");
        asm.i(Instr::Ret { cond: None });
        return;
    }
    // copy 3 * d_model bytes HL -> X (16-bit count)
    ld16(asm, Reg16Data::DE, l.x);
    ld16(asm, Reg16Data::BC, (3 * l.topology.d_model) as u16);
    asm.label("ec24_copy");
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
    asm.i(Instr::Inc16 { dst: Reg16Data::DE });
    asm.i(Instr::Dec16 { dst: Reg16Data::BC });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::C),
    });
    asm.jr(Some(Cond::NZ), "ec24_copy");
    if precompute_state_in {
        // HL already points to record + 3*d_model, where the precomputed i16
        // state_in accumulators (2 * state_slots bytes) are packed inside the
        // existing power-of-two embedding stride. Copy them straight to l.acc.
        ld16(asm, Reg16Data::DE, l.acc);
        ld16(asm, Reg16Data::BC, (2 * l.topology.state_slots) as u16);
        asm.label("ec24_copy_acc");
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
        asm.i(Instr::Inc16 { dst: Reg16Data::DE });
        asm.i(Instr::Dec16 { dst: Reg16Data::BC });
        ld_rr(asm, Reg8::A, Reg8::B);
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::C),
        });
        asm.jr(Some(Cond::NZ), "ec24_copy_acc");
    }
    asm.i(Instr::Ret { cond: None });
}

/// One head lane group: with head bank `g` mapped, accumulate lanes
/// `lane_lo..lane_hi` into the `vocab` i24 logits via per-lane product LUT
/// pages (dense construction). Emitted once per head bank because the
/// bank-relative page base is a compile-time immediate.
fn emit_head_group(
    asm: &mut ModelAsm,
    l: &StateWramLayout,
    g: usize,
    lane_lo: usize,
    lane_hi: usize,
) {
    let t = &l.topology;
    let lut_hi = (l.lut_lo_page >> 8) as u8;
    let act_hi = (l.act >> 8) as u8;
    debug_assert_eq!(l.act & 0xFF, 0, "activation page-aligned");
    let lbl = |s: &str| format!("{s}_{g}");
    asm.label(&lbl("head_grp"));
    ld_r_imm(asm, Reg8::A, lane_lo as u8);
    a_to(asm, LANE);
    asm.label(&lbl("hg_lane"));
    // q = ACT[lane] - 128
    a_from(asm, LANE);
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, act_hi);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(128),
    });
    a_to(asm, SIGN); // q byte
    ld_rr(asm, Reg8::C, Reg8::A);
    ld_r_imm(asm, Reg8::B, 0);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), &lbl("hg_qpos"));
    ld_r_imm(asm, Reg8::B, 0xFF);
    asm.label(&lbl("hg_qpos"));
    // ascending half: entries 0..=127
    ld16(asm, Reg16Data::DE, 0);
    ld16(asm, Reg16Data::HL, l.lut_lo_page);
    asm.label(&lbl("hg_asc"));
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_asc"));
    // descending half: entries 255 down to 128
    ld16(asm, Reg16Data::DE, 0);
    ld_r_imm(asm, Reg8::L, 0xFF);
    asm.label(&lbl("hg_desc"));
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::Z), &lbl("hg_desc_done"));
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::L),
    });
    asm.jr(None, &lbl("hg_desc"));
    asm.label(&lbl("hg_desc_done"));
    // sign-extension page
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.jr(Some(Cond::Z), &lbl("hg_sx"));
    asm.i(Instr::Cpl);
    asm.label(&lbl("hg_sx"));
    ld_rr(asm, Reg8::C, Reg8::A);
    ld16(asm, Reg16Data::HL, l.lut_lo_page + 0x200);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.label(&lbl("hg_fillp"));
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_fillp"));
    asm.label(&lbl("hg_filln"));
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_filln"));
    // accumulate: D = head page (0x40 + lane - lane_lo), E over 0..vocab
    a_from(asm, LANE);
    if lane_lo > 0 {
        asm.i(Instr::SubA {
            src: AluSrc8::Imm(lane_lo as u8),
        });
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((CHUNK_ENTRY >> 8) as u8),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_r_imm(asm, Reg8::E, 0);
    ld16(asm, Reg16Data::HL, l.logits);
    asm.label(&lbl("hg_acc"));
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
    ld_rr(asm, Reg8::C, Reg8::A);
    ld_r_imm(asm, Reg8::B, lut_hi);
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AddA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AdcA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AdcA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(t.vocab as u8),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_acc"));
    a_from(asm, LANE);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, LANE);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(lane_hi as u8),
    });
    asm.jp(Some(Cond::NZ), &lbl("hg_lane"));
    asm.i(Instr::Ret { cond: None });
}

/// `argmax_v`: scan the `vocab` i24 logits, strict-greater update (lowest
/// index wins ties), signed compare via a sign-flipped top byte.
fn emit_argmax(asm: &mut ModelAsm, l: &StateWramLayout) {
    use crate::asm_impl_model::{ARG_BEST, ARG_CAND};
    asm.label("argmax_v");
    ld16(asm, Reg16Data::HL, l.logits);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_BEST);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_BEST + 1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, ARG_BEST + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, S_ARGMAX_ADDR);
    ld_r_imm(asm, Reg8::C, 1);
    asm.label("amx_loop");
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND + 1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, ARG_CAND + 2);
    for k in [2u16, 1, 0] {
        a_from(asm, ARG_CAND + k);
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, ARG_BEST + k);
        asm.i(Instr::CpA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.jr(Some(Cond::C), "amx_upd");
        if k > 0 {
            asm.jr(Some(Cond::NZ), "amx_next");
        } else {
            asm.jr(None, "amx_next");
        }
    }
    asm.label("amx_upd");
    mem_copy(asm, ARG_BEST, ARG_CAND, 3);
    ld_rr(asm, Reg8::A, Reg8::C);
    a_to(asm, S_ARGMAX_ADDR);
    asm.label("amx_next");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(l.topology.vocab as u8),
    });
    asm.jp(Some(Cond::NZ), "amx_loop");
    asm.i(Instr::Ret { cond: None });
}

/// Heap capacity for the paged running top-k. Sampling ROMs retain exactly the
/// configured `k`; argmax/parity ROMs without a sampler retain the full host
/// audit heap (`min(HEAP_K_MAX, vocab)`).
fn paged_heap_k(t: &StateTopology, sampler: Option<&crate::decode::SamplerConfig>) -> u8 {
    sampler
        .map_or(crate::state_model_ref::HEAP_K_MAX, |cfg| {
            usize::from(cfg.k())
        })
        .min(t.vocab)
        .max(1) as u8
}

/// Paged twin of [`emit_head_group`]: identical per-lane product-LUT build and
/// i24 accumulate, but the accumulate loop runs over the `<= LOGIT_PAGE_IDS`
/// page-local ids of the CURRENT output-page (count read from `pg.pg_len`)
/// rather than the full `vocab`. The head weight bank mapped by the caller is
/// this `(page, group)` combo, so `[DE]` (head page, local id) still lands on
/// `head_i8_row_at(page_base + local_id)[lane]`, and the WRAM logit page is
/// indexed by page-local id (reset per output-page). Emitted only under
/// [`LogitPaging::Paged`]; the SinglePage `head_grp_g` bytes are unchanged.
fn emit_head_group_paged(
    asm: &mut ModelAsm,
    l: &StateWramLayout,
    g: usize,
    lane_lo: usize,
    lane_hi: usize,
) {
    let pg = l.paged.expect("paged layout");
    let lut_hi = (l.lut_lo_page >> 8) as u8;
    let act_hi = (l.act >> 8) as u8;
    debug_assert_eq!(l.act & 0xFF, 0, "activation page-aligned");
    let lbl = |s: &str| format!("{s}_pg_{g}");
    asm.label(&lbl("head_grp"));
    ld_r_imm(asm, Reg8::A, lane_lo as u8);
    a_to(asm, LANE);
    asm.label(&lbl("hg_lane"));
    // q = ACT[lane] - 128
    a_from(asm, LANE);
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, act_hi);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(128),
    });
    a_to(asm, SIGN); // q byte
    ld_rr(asm, Reg8::C, Reg8::A);
    ld_r_imm(asm, Reg8::B, 0);
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), &lbl("hg_qpos"));
    ld_r_imm(asm, Reg8::B, 0xFF);
    asm.label(&lbl("hg_qpos"));
    // ascending half: entries 0..=127
    ld16(asm, Reg16Data::DE, 0);
    ld16(asm, Reg16Data::HL, l.lut_lo_page);
    asm.label(&lbl("hg_asc"));
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_asc"));
    // descending half: entries 255 down to 128
    ld16(asm, Reg16Data::DE, 0);
    ld_r_imm(asm, Reg8::L, 0xFF);
    asm.label(&lbl("hg_desc"));
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::H),
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::Z), &lbl("hg_desc_done"));
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::L),
    });
    asm.jr(None, &lbl("hg_desc"));
    asm.label(&lbl("hg_desc_done"));
    // sign-extension page
    a_from(asm, SIGN);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.jr(Some(Cond::Z), &lbl("hg_sx"));
    asm.i(Instr::Cpl);
    asm.label(&lbl("hg_sx"));
    ld_rr(asm, Reg8::C, Reg8::A);
    ld16(asm, Reg16Data::HL, l.lut_lo_page + 0x200);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.label(&lbl("hg_fillp"));
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_fillp"));
    asm.label(&lbl("hg_filln"));
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_filln"));
    // accumulate: D = head page (0x40 + lane - lane_lo), E over 0..pg_len,
    // HL walks the WRAM logit page (3 bytes per page-local id).
    a_from(asm, LANE);
    if lane_lo > 0 {
        asm.i(Instr::SubA {
            src: AluSrc8::Imm(lane_lo as u8),
        });
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((CHUNK_ENTRY >> 8) as u8),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    ld_r_imm(asm, Reg8::E, 0);
    ld16(asm, Reg16Data::HL, l.logits);
    asm.label(&lbl("hg_acc"));
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
    ld_rr(asm, Reg8::C, Reg8::A);
    ld_r_imm(asm, Reg8::B, lut_hi);
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AddA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AdcA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::AdcA {
        src: AluSrc8::HlIndirect,
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::E),
    });
    // loop while E != pg_len (dynamic per-page bound). Save E in B, load
    // pg_len into A, CP A,B; B is reloaded to lut_hi at the loop top.
    ld_rr(asm, Reg8::B, Reg8::E);
    a_from(asm, pg.pg_len);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), &lbl("hg_acc"));
    a_from(asm, LANE);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, LANE);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(lane_hi as u8),
    });
    asm.jp(Some(Cond::NZ), &lbl("hg_lane"));
    asm.i(Instr::Ret { cond: None });
}

/// Canonical reflected Gray order `G_b(n)` shared by the ROM weight packer and
/// the SRAM LUT generator.
///
/// `G_b(0) = [()]`. To form `G_b(n)`, visit `v = 0..b`, traverse `G_b(n-1)` in
/// forward order for even `v` or reverse order for odd `v`, and append `v` as
/// the last coordinate. Coordinate 0 corresponds to the first physical
/// activation in the group; every consecutive pair differs in exactly one
/// coordinate by `+/-1`, and entry 0 is all zeros.
pub(crate) fn gray_order(base: u8, n: usize) -> Vec<Vec<u8>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let prev = gray_order(base, n - 1);
    let mut out = Vec::with_capacity(prev.len() * usize::from(base));
    for v in 0..base {
        if v % 2 == 0 {
            for t in &prev {
                let mut next = t.clone();
                next.push(v);
                out.push(next);
            }
        } else {
            for t in prev.iter().rev() {
                let mut next = t.clone();
                next.push(v);
                out.push(next);
            }
        }
    }
    out
}

/// Build the 256-entry `rank_4([d0, d1, d2, d3])` lookup table indexed by
/// `d0 | (d1 << 2) | (d2 << 4) | (d3 << 6)` from [`gray_order`].
fn gray_rank_base4_lut() -> [u8; 256] {
    let gray = gray_order(4, 4);
    debug_assert_eq!(gray.len(), 256);
    let mut rank4 = [0u8; 256];
    for (rank, tuple) in gray.iter().enumerate() {
        let key = usize::from(tuple[0])
            | (usize::from(tuple[1]) << 2)
            | (usize::from(tuple[2]) << 4)
            | (usize::from(tuple[3]) << 6);
        rank4[key] = rank as u8;
    }
    rank4
}

/// T-MAC 4x2-bit Gray-order plane head plan (present only when
/// [`PagedHeadStorage::SramFull`] is selected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TmacHeadPlan {
    /// Four-lane groups processed per tile (`8` for `V <= 1280`, `2` for
    /// `1280 < V <= 2304`).
    pub(crate) groups_per_tile: usize,
    /// Lanes covered per tile (`4 * groups_per_tile`).
    pub(crate) lanes_per_tile: usize,
    /// Number of tiles covering `d_model` (`ceil(d_model / lanes_per_tile)`).
    pub(crate) n_tiles: usize,
    /// Number of leading tiles (`0..gen_tiles`) lowered as straight-line
    /// code-generated `POP`-stream chunks instead of packed plane weight banks.
    pub(crate) gen_tiles: usize,
    /// Packed output rows stored per ROM bank (`BANK_BYTES / (4 * groups_per_tile)`).
    pub(crate) ids_per_bank: usize,
    /// ROM weight banks per packed tile (`ceil(vocab / ids_per_bank)`).
    pub(crate) banks_per_tile: usize,
    /// High byte of the first SRAM LUT page (`0xB0` for 8 groups, `0xBC` for 2).
    pub(crate) lut_page0: u8,
    /// Switchable ROM bank holding the unrolled Gray-order LUT builder.
    pub(crate) lut_bank: usize,
}

impl TmacHeadPlan {
    fn weight_bank_count(self) -> usize {
        (self.n_tiles - self.gen_tiles) * self.banks_per_tile
    }
}

/// One placed callable chunk for a code-generated 32-lane tied-head tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TmacGenHeadChunk {
    pub(crate) bank: u16,
    pub(crate) cpu_start: u16,
    pub(crate) id_lo: u16,
    pub(crate) rows: u16,
}

/// Prologue (`ld [SPSAVE], sp` = 3 B) + epilogue (`ld hl, SPSAVE; ld a, [hl+];
/// ld h, [hl]; ld l, a; ld sp, hl; ret` = 8 B) for a code-generated tied-head
/// chunk.
const GEN_HEAD_CHUNK_OVERHEAD: usize = 11;
/// Maximum byte size of one code-generated 32-lane (8-group × 4-plane) tied-head
/// output row.
const GEN_HEAD_ROW_BYTES: usize = 210;
/// Maximum generated tied-head rows fitting in one whole 16 KiB ROMX bank (`77`).
const GEN_HEAD_MAX_ROWS_PER_BANK: usize =
    (BANK_BYTES - GEN_HEAD_CHUNK_OVERHEAD) / GEN_HEAD_ROW_BYTES;

/// Fill an interleaved i16 LUT starting at H:00. Walk the Gray path backwards
/// so PUSH HL stores each sum little-endian at its original rank. As in the
/// generated head, interrupts are disabled and no calls or UI polls may run
/// until the ordinary stack has been restored. SPSAVE is idle between matvecs.
fn emit_tmac_interleaved_group(
    asm: &mut ModelAsm,
    steps: &[(u8, i8)],
    last: &[u8],
    zero: u8,
    bias: u16,
) {
    asm.i(Instr::LdDirectFromSp { addr: SPSAVE });
    let bytes = 2 * (steps.len() + 1);
    for _ in 0..(bytes >> 8) {
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::H),
        });
    }
    ld_r_imm(asm, Reg8::L, bytes as u8);
    asm.i(Instr::LdSpFromHl);

    // Coordinate zero changes most often. Cache both signs, including the
    // exact i16 negation of -128, so either direction costs one ADD HL,rr.
    for (i, reg) in [Reg8::C, Reg8::B, Reg8::E, Reg8::D].into_iter().enumerate() {
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_Q + i as u8),
        });
        ld_rr(asm, reg, Reg8::A);
    }
    let add_delta = |asm: &mut ModelAsm, coord: u8, diff: i8| {
        if coord == 0 {
            asm.i(Instr::AddHl {
                src: if diff > 0 {
                    Reg16Data::BC
                } else {
                    Reg16Data::DE
                },
            });
        } else {
            let off = HRAM_TMAC_Q + 4 * coord + if diff < 0 { 2 } else { 0 };
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(off),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::L),
            });
            ld_rr(asm, Reg8::L, Reg8::A);
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(off + 1),
            });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::H),
            });
            ld_rr(asm, Reg8::H, Reg8::A);
        }
    };

    // Last tuple is (+1,+1,+1,+1) for trits, (0,0,0,3) for head planes.
    ld16(asm, Reg16Data::HL, bias);
    for (coord, &digit) in last.iter().enumerate() {
        let delta = digit as i8 - zero as i8;
        for _ in 0..delta.unsigned_abs() {
            add_delta(asm, coord as u8, delta.signum());
        }
    }
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    for &(coord, diff) in steps.iter().rev() {
        add_delta(asm, coord, -diff);
        asm.i(Instr::Push {
            src: Reg16Stack::HL,
        });
    }
    emit_v2_restore_sp_ret(asm);
}

/// Build the self-contained switchable ROM bank holding the unrolled
/// Gray-order SRAM LUT builders for [`PagedHeadStorage::SramFull`].
///
/// Jump table at [`CHUNK_ENTRY`]:
/// - `CHUNK_ENTRY + 0`: `tmac_build_tile_split` — split low/high byte planes
///   at `(lut_page0 + 2*j) << 8 | rank` and `(lut_page0 + 2*j + 1) << 8 | rank`
///   (used by packed head tiles).
/// - `CHUNK_ENTRY + 3`: `tmac_build_tile_interleaved` — interleaved 16-bit LE
///   words at `((lut_page0 + 2*j) << 8) + 2*rank` (used by code-generated
///   `POP`-stream head tiles).
///
/// Both take `A = tile_lane_base`, use WRAM `l_act` and `SPSAVE` plus HRAM
/// `$FF90..$FFAC`, and return via `ret`.
fn build_tmac_lut_bank(
    d_model: usize,
    l_act: u16,
    groups_per_tile: usize,
    lut_page0: u8,
) -> Result<Vec<u8>, ModelRomError> {
    debug_assert_eq!(l_act & 0xFF, 0, "activation buffer page-aligned");
    let act_hi = (l_act >> 8) as u8;
    let needs_bounds_check = !d_model.is_multiple_of(4 * groups_per_tile);
    let mut asm = ModelAsm::new(CHUNK_ENTRY);

    // 2-entry dispatch table: CHUNK_ENTRY + 0 (split), CHUNK_ENTRY + 3 (interleaved).
    asm.jp(None, "tmac_build_tile");
    asm.jp(None, "tmac_build_tile_interleaved");

    let emit_tile_driver = |asm: &mut ModelAsm, entry_lbl: &str, loop_lbl: &str, group_fn: &str| {
        asm.label(entry_lbl);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_LANE),
        });
        ld_r_imm(asm, Reg8::A, lut_page0);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_PAGE),
        });
        ld_r_imm(asm, Reg8::A, groups_per_tile as u8);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
        });

        asm.label(loop_lbl);
        // Load 4 signed activations q_i = act[lane + i] - 128 (or 0 past d_model)
        // into HRAM $FF90..$FF9F as (q_i: i16 LE, -q_i: i16 LE).
        for i in 0..4u8 {
            let off_pos = HRAM_TMAC_Q + 4 * i;
            let off_neg = off_pos + 2;
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(HRAM_TMAC_LANE),
            });
            if i > 0 {
                asm.i(Instr::AddA {
                    src: AluSrc8::Imm(i),
                });
            }
            let load_zero = asm.fresh("tlut_z");
            let have_q = asm.fresh("tlut_q");
            if needs_bounds_check {
                asm.i(Instr::CpA {
                    src: AluSrc8::Imm(d_model as u8),
                });
                asm.jr(Some(Cond::NC), &load_zero);
            }
            ld_rr(asm, Reg8::L, Reg8::A);
            ld_r_imm(asm, Reg8::H, act_hi);
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::SubA {
                src: AluSrc8::Imm(128),
            });
            if needs_bounds_check {
                asm.jr(None, &have_q);
                asm.label(&load_zero);
                asm.i(Instr::XorA {
                    src: AluSrc8::Reg(Reg8::A),
                });
                asm.label(&have_q);
            }
            // Store +q_i (sign-extended i16 LE).
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(off_pos),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::SbcA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(off_pos + 1),
            });
            // Store -q_i (exact 16-bit two's-complement negation of sx16(q_i)).
            ld_rr(asm, Reg8::C, Reg8::A);
            asm.i(Instr::XorA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::SubA {
                src: AluSrc8::Reg(Reg8::B),
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(off_neg),
            });
            ld_r_imm(asm, Reg8::A, 0);
            asm.i(Instr::SbcA {
                src: AluSrc8::Reg(Reg8::C),
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(off_neg + 1),
            });
        }

        // Advance group lane cursor by 4.
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_LANE),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Imm(4),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_LANE),
        });

        // H = current SRAM low page; advance page cursor by 2.
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_PAGE),
        });
        ld_rr(asm, Reg8::H, Reg8::A);
        asm.i(Instr::AddA {
            src: AluSrc8::Imm(2),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_PAGE),
        });

        asm.call(group_fn);

        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
        });
        asm.i(Instr::Dec8 {
            dst: IncDec8Target::Reg(Reg8::A),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
        });
        asm.jp(Some(Cond::NZ), loop_lbl);
        asm.i(Instr::Ret { cond: None });
    };

    emit_tile_driver(
        &mut asm,
        "tmac_build_tile",
        "tmac_bt_loop",
        "tmac_build_group",
    );
    emit_tile_driver(
        &mut asm,
        "tmac_build_tile_interleaved",
        "tmac_bti_loop",
        "tmac_build_group_interleaved",
    );

    let gray = gray_order(4, 4);
    let mut steps: Vec<(u8, i8)> = Vec::with_capacity(255);
    for k in 1..256usize {
        let mut changed = None;
        for (coord, (&cur, &prev)) in gray[k].iter().zip(gray[k - 1].iter()).enumerate() {
            let diff = cur as i8 - prev as i8;
            if diff != 0 {
                debug_assert!(
                    changed.is_none(),
                    "Gray step changes exactly one coordinate"
                );
                debug_assert!(diff == 1 || diff == -1, "Gray step changes by +/-1");
                changed = Some((coord as u8, diff));
            }
        }
        steps.push(changed.expect("Gray step changes one coordinate"));
    }

    // Unrolled 256-entry Gray-order split-plane table builder: H = low page,
    // D = H + 1 = high page, BC = running i16 sum.
    asm.label("tmac_build_group");
    ld16(&mut asm, Reg16Data::BC, 0);
    ld_r_imm(&mut asm, Reg8::L, 0);
    ld_rr(&mut asm, Reg8::D, Reg8::H);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::D),
    });
    ld_r_imm(&mut asm, Reg8::E, 0);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::E),
    });
    for (idx, &(coord, diff)) in steps.iter().enumerate() {
        let k = idx + 1;
        let off_lo = HRAM_TMAC_Q + 4 * coord + if diff < 0 { 2 } else { 0 };
        let off_hi = off_lo + 1;
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(off_lo),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::C),
        });
        ld_rr(&mut asm, Reg8::C, Reg8::A);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(off_hi),
        });
        asm.i(Instr::AdcA {
            src: AluSrc8::Reg(Reg8::B),
        });
        ld_rr(&mut asm, Reg8::B, Reg8::A);
        asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
        if k < 255 {
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::E),
            });
        }
    }
    asm.i(Instr::Ret { cond: None });

    asm.label("tmac_build_group_interleaved");
    emit_tmac_interleaved_group(&mut asm, &steps, &gray[255], 0, 0);

    let (bytes, _labels) = asm.finish()?;
    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }
    Ok(bytes)
}

/// Build the 81-entry `rank_3([d0, d1, d2, d3])` lookup table indexed by
/// `d0 + 3*d1 + 9*d2 + 27*d3` from [`gray_order(3, 4)`].
pub(crate) fn gray_rank_base3_lut() -> [u8; 81] {
    let gray = gray_order(3, 4);
    debug_assert_eq!(gray.len(), 81);
    let mut rank3 = [0u8; 81];
    for (rank, tuple) in gray.iter().enumerate() {
        let key = usize::from(tuple[0])
            + 3 * usize::from(tuple[1])
            + 9 * usize::from(tuple[2])
            + 27 * usize::from(tuple[3]);
        rank3[key] = rank as u8;
    }
    rank3
}

/// Encode four ternary weights in `{-1, 0, 1}` as their `gray_order(3, 4)` rank
/// in `0..=80`.
fn encode_tmac_trit4(trits: &[i8], rank3: &[u8; 81]) -> u8 {
    debug_assert_eq!(trits.len(), 4);
    let d0 = (trits[0] + 1) as usize;
    let d1 = (trits[1] + 1) as usize;
    let d2 = (trits[2] + 1) as usize;
    let d3 = (trits[3] + 1) as usize;
    debug_assert!(d0 < 3 && d1 < 3 && d2 < 3 && d3 < 3);
    rank3[d0 + 3 * d1 + 9 * d2 + 27 * d3]
}

/// Partition `n_groups` 4-trit groups into primary-page tiles of at most 32
/// groups (e.g. `96 -> [32, 32, 32]`).
fn split_tmac_down_tiles(n_groups: usize) -> Vec<usize> {
    let mut tiles = Vec::new();
    let mut rem = n_groups;
    while rem > 0 {
        let take = rem.min(32);
        tiles.push(take);
        rem -= take;
    }
    tiles
}

/// Contiguous whole-row ROM bank packer for [`WeightLowering::TmacPacked`].
///
/// Every packed tile row (`1..=32` bytes) lies strictly within one 16 KiB ROM
/// bank (`$4000..$7FFF`), so the 13-M-cycle inner dot loop never crosses a bank
/// boundary mid-row.
struct TmacBankPacker {
    banks: Vec<Vec<u8>>,
}

impl TmacBankPacker {
    fn new() -> Self {
        Self {
            banks: vec![Vec::with_capacity(BANK_BYTES)],
        }
    }

    fn begin_layer(&mut self, first_row_bytes: usize, wide: bool) -> V2MatvecPlacement {
        debug_assert!((1..=32).contains(&first_row_bytes));
        if self.banks.last().unwrap().len() + first_row_bytes > BANK_BYTES {
            self.banks.push(Vec::with_capacity(BANK_BYTES));
        }
        let start_bank = self.banks.len() as u16; // weight banks start at bank 1
        let start_offset = self.banks.last().unwrap().len() as u16;
        V2MatvecPlacement {
            start_bank,
            start_offset,
            wide,
        }
    }

    fn push_row(&mut self, row: &[u8]) {
        debug_assert!((1..=32).contains(&row.len()));
        if self.banks.last().unwrap().len() + row.len() > BANK_BYTES {
            self.banks.push(Vec::with_capacity(BANK_BYTES));
        }
        self.banks.last_mut().unwrap().extend_from_slice(row);
    }

    fn finish(mut self) -> Vec<Vec<u8>> {
        if self.banks.last().is_some_and(Vec::is_empty) {
            self.banks.pop();
        }
        self.banks
    }
}

/// Pack an `in_dim -> out_dim` ternary layer with `in_dim <= 192` (at most 48
/// groups: up to 32 primary groups + up to 16 suffix groups) into `packer`.
fn pack_tmac_up_layer(
    packer: &mut TmacBankPacker,
    layer: &crate::model_ref::TernaryLayer,
    rank3: &[u8; 81],
) -> V2MatvecPlacement {
    let n_groups = layer.cols() / 4;
    let prim = n_groups.min(32);
    let suff = n_groups.saturating_sub(32);
    debug_assert!(prim >= 1 && suff <= 16);
    let placement = packer.begin_layer(prim, false);
    let mut row_buf = vec![0u8; prim];
    for r in 0..layer.rows() {
        let row = layer.row(r);
        for (g, dst) in row_buf.iter_mut().enumerate() {
            *dst = 2 * encode_tmac_trit4(&row[4 * g..4 * g + 4], rank3);
        }
        packer.push_row(&row_buf);
    }
    if suff > 0 {
        let mut suff_buf = vec![0u8; suff];
        for r in 0..layer.rows() {
            let row = layer.row(r);
            for (j, dst) in suff_buf.iter_mut().enumerate() {
                let g = 32 + j;
                *dst = 162 + encode_tmac_trit4(&row[4 * g..4 * g + 4], rank3);
            }
            packer.push_row(&suff_buf);
        }
    }
    placement
}

/// Pack a `down` ternary layer (`d_ff -> d_model`) as primary-page tiles of at
/// most 32 groups into `packer`.
fn pack_tmac_down_layer(
    packer: &mut TmacBankPacker,
    layer: &crate::model_ref::TernaryLayer,
    wide: bool,
    rank3: &[u8; 81],
) -> V2MatvecPlacement {
    let tiles = split_tmac_down_tiles(layer.cols() / 4);
    let placement = packer.begin_layer(tiles[0], wide);
    let mut group_base = 0usize;
    for g_cnt in tiles {
        let mut row_buf = vec![0u8; g_cnt];
        for r in 0..layer.rows() {
            let row = layer.row(r);
            for (j, dst) in row_buf.iter_mut().enumerate() {
                let g = group_base + j;
                *dst = 2 * encode_tmac_trit4(&row[4 * g..4 * g + 4], rank3);
            }
            packer.push_row(&row_buf);
        }
        group_base += g_cnt;
    }
    placement
}

/// Pack a `ternary_norm` router weight matrix (`[n_experts, d_model]`) into
/// `n_experts * (d_model / 4)` bytes: for each expert, `min(n_groups, 32)`
/// primary indices (`2 * rank3`) followed by `n_groups.saturating_sub(32)`
/// suffix indices (`162 + rank3`).
fn pack_tmac_ternary_norm_router(
    w_tern: &[i8],
    n_experts: usize,
    d_model: usize,
    rank3: &[u8; 81],
) -> Vec<u8> {
    let n_groups = d_model / 4;
    let prim = n_groups.min(32);
    let suff = n_groups.saturating_sub(32);
    let mut out = Vec::with_capacity(n_experts * n_groups);
    for e in 0..n_experts {
        let row = &w_tern[e * d_model..(e + 1) * d_model];
        for g in 0..prim {
            out.push(2 * encode_tmac_trit4(&row[4 * g..4 * g + 4], rank3));
        }
        for j in 0..suff {
            let g = 32 + j;
            out.push(162 + encode_tmac_trit4(&row[4 * g..4 * g + 4], rank3));
        }
    }
    out
}

/// Fast path for a biased ternary Gray table whose entire range is in
/// 1..=255. Four signed low bytes fit in registers. Write the high zeros
/// too: routers and a later wide group can still require full-word loads.
fn emit_byte_gray_group(asm: &mut ModelAsm, steps: &[(u8, i8)], split: bool) {
    use Reg8::{A, B, C, D, E, H, L};
    let wide = asm.fresh("gray_wide");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_WIDE),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(A),
    });
    asm.jp(Some(Cond::NZ), &wide);
    asm.i(Instr::LdDirectFromSp { addr: SPSAVE });
    if split {
        // D is the high page, which may be in WRAM. Clear offsets
        // 162..242 with one store and forty descending word pushes.
        ld_rr(asm, B, H);
        ld_rr(asm, H, D);
        ld_r_imm(asm, L, 242);
        asm.i(Instr::Ld8HlFromReg { src: A });
        asm.i(Instr::LdSpFromHl);
        ld16(asm, Reg16Data::DE, 0);
        for _ in 0..40 {
            asm.i(Instr::Push {
                src: Reg16Stack::DE,
            });
        }
        ld_rr(asm, H, B);
        ld_r_imm(asm, L, 162);
    } else {
        ld_r_imm(asm, L, 162);
        asm.i(Instr::LdSpFromHl);
        ld_r_imm(asm, H, 0);
    }
    let regs = [B, C, D, E];
    for (i, reg) in regs.into_iter().enumerate() {
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_Q + 4 * i as u8),
        });
        ld_rr(asm, reg, A);
    }
    let apply = |asm: &mut ModelAsm, reg, positive| {
        let src = AluSrc8::Reg(reg);
        asm.i(if positive {
            Instr::AddA { src }
        } else {
            Instr::SubA { src }
        });
    };
    let store = |asm: &mut ModelAsm| {
        if split {
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
        } else {
            ld_rr(asm, L, A);
            asm.i(Instr::Push {
                src: Reg16Stack::HL,
            });
        }
    };
    // The endpoints are all -1 and all +1. Interleaved pushes traverse
    // the path backwards, split-plane stores walk forward.
    ld_r_imm(asm, A, 128);
    for reg in regs {
        apply(asm, reg, !split);
    }
    store(asm);
    for i in 0..steps.len() {
        let (coord, diff) = steps[if split { i } else { steps.len() - 1 - i }];
        apply(asm, regs[coord as usize], (diff > 0) == split);
        store(asm);
    }
    emit_v2_restore_sp_ret(asm);
    asm.label(&wide);
}

/// Build the switchable ROM bank holding the unrolled `gray_order(3, 4)` SRAM
/// LUT builders for [`WeightLowering::TmacPacked`].
///
/// Entry points:
/// - `CHUNK_ENTRY + 0`: `jp tmac_build_primary` (`HL` = activation ptr, `A` =
///   group count in `1..=32`). Builds 162-byte interleaved i16 LE primary LUTs
///   at `P[0..count]` (`$A100..$BF00`, with `P[31] = l_lut_lo_page`), preserving
///   the `$A000..$A0FF` harness reservation.
/// - `CHUNK_ENTRY + 3`: `jp tmac_build_up48` (no args). Builds all `d_model / 4`
///   group LUTs from `l_act`: first `min(n_groups, 32)` primary LUTs, then
///   `n_groups.saturating_sub(32)` suffix LUTs stored split across
///   `(P[2*j] + 162, P[2*j+1] + 162)` (final pair `$BF00 / l_lut_lo_page`).
fn build_tmac_ffn_lut_bank(
    d_model: usize,
    l_act: u16,
    l_lut_lo_page: u16,
) -> Result<Vec<u8>, ModelRomError> {
    debug_assert_eq!(l_lut_lo_page & 0xFF, 0, "lut_lo_page page-aligned");
    let p31_hi = (l_lut_lo_page >> 8) as u8;
    let n_groups = d_model / 4;
    let prim = n_groups.min(32);
    let suff = n_groups.saturating_sub(32);
    let mut asm = ModelAsm::new(CHUNK_ENTRY);

    // Fixed jump table: +0 = tmac_build_primary, +3 = tmac_build_up48.
    asm.jp(None, "tmac_build_primary");
    asm.jp(None, "tmac_build_up48");

    // --- tmac_build_primary (HL = act ptr, A = count in 1..=32) ---
    asm.label("tmac_build_primary");
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_CNT),
    });
    ld_rr(&mut asm, Reg8::A, Reg8::L);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_LO),
    });
    ld_rr(&mut asm, Reg8::A, Reg8::H);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_HI),
    });
    ld_r_imm(&mut asm, Reg8::A, 0xA1);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
    });

    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_WIDE),
    });
    asm.label("tmac_bp_loop");
    asm.call("tmac_load_4q");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
    });
    ld_rr(&mut asm, Reg8::H, Reg8::A);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0xC0),
    });
    asm.jr(Some(Cond::NZ), "tmac_bp_nop31");
    ld_r_imm(&mut asm, Reg8::A, p31_hi);
    asm.label("tmac_bp_nop31");
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
    });
    asm.call("tmac_build_t3_primary_group");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_CNT),
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_CNT),
    });
    asm.jp(Some(Cond::NZ), "tmac_bp_loop");
    asm.i(Instr::Ret { cond: None });

    // --- tmac_build_up48 (builds all d_model / 4 groups from l_act) ---
    asm.label("tmac_build_up48");
    ld16(&mut asm, Reg16Data::HL, l_act);
    ld_r_imm(&mut asm, Reg8::A, prim as u8);
    asm.call("tmac_build_primary");
    if suff > 0 {
        // HRAM_TMAC_ACT now points to l_act + 128.
        ld_r_imm(&mut asm, Reg8::A, 0xA1);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
        });
        ld_r_imm(&mut asm, Reg8::A, suff as u8);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_CNT),
        });
        asm.label("tmac_bs_loop");
        asm.call("tmac_load_4q");
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
        });
        ld_rr(&mut asm, Reg8::H, Reg8::A);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::A),
        });
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(0xC0),
        });
        asm.jr(Some(Cond::NZ), "tmac_bs_nop31");
        ld_r_imm(&mut asm, Reg8::A, p31_hi);
        asm.label("tmac_bs_nop31");
        ld_rr(&mut asm, Reg8::D, Reg8::A);
        ld_rr(&mut asm, Reg8::A, Reg8::H);
        asm.i(Instr::AddA {
            src: AluSrc8::Imm(2),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_FFN_PAGE),
        });
        asm.call("tmac_build_t3_suffix_group");
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_CNT),
        });
        asm.i(Instr::Dec8 {
            dst: IncDec8Target::Reg(Reg8::A),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_CNT),
        });
        asm.jp(Some(Cond::NZ), "tmac_bs_loop");
    }
    asm.i(Instr::Ret { cond: None });

    // --- tmac_load_4q: read 4 u8 acts from [HRAM_TMAC_ACT], advance by 4,
    // store (+q_i, -q_i) as exact sign-extended i16 LE into HRAM_TMAC_Q..+15.
    asm.label("tmac_load_4q");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_LO),
    });
    ld_rr(&mut asm, Reg8::L, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_HI),
    });
    ld_rr(&mut asm, Reg8::H, Reg8::A);
    // A ternary group's largest possible magnitude is sum(abs(q)).
    // With bias 128 the entire group table fits in its low bytes iff
    // that bound is <=127. The first partial sum crossing 127 cannot wrap
    // (127 + |-128| = 255). Once set, the flag stays set until the next
    // primary tile. The same bound protects the split suffix tables.
    ld_r_imm(&mut asm, Reg8::D, 0);
    for i in 0..4u8 {
        let off_pos = HRAM_TMAC_Q + 4 * i;
        let off_neg = off_pos + 2;
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        asm.i(Instr::SubA {
            src: AluSrc8::Imm(128),
        });
        // +q_i (sign-extended i16 LE)
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(off_pos),
        });
        ld_rr(&mut asm, Reg8::B, Reg8::A);
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(off_pos + 1),
        });
        // -q_i = 0 - sx16(q_i) (exact even for act=0 -> q=-128 -> -q=+128)
        ld_rr(&mut asm, Reg8::C, Reg8::A);
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        asm.i(Instr::SubA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(off_neg),
        });
        ld_r_imm(&mut asm, Reg8::A, 0);
        asm.i(Instr::SbcA {
            src: AluSrc8::Reg(Reg8::C),
        });
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(off_neg + 1),
        });
        // B = q low byte, C = sign extension. Pick the unsigned magnitude.
        let positive = asm.fresh("q_pos");
        let fits = asm.fresh("q_fits");
        ld_rr(&mut asm, Reg8::A, Reg8::C);
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::A),
        });
        ld_rr(&mut asm, Reg8::A, Reg8::B);
        asm.jr(Some(Cond::Z), &positive);
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(off_neg),
        });
        asm.label(&positive);
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::D),
        });
        ld_rr(&mut asm, Reg8::D, Reg8::A);
        asm.i(Instr::Bit {
            bit: BitIndex::B7,
            target: CbTarget::Reg(Reg8::A),
        });
        asm.jr(Some(Cond::Z), &fits);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_WIDE),
        });
        asm.label(&fits);
    }
    ld_rr(&mut asm, Reg8::A, Reg8::L);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_LO),
    });
    ld_rr(&mut asm, Reg8::A, Reg8::H);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ACT_HI),
    });
    asm.i(Instr::Ret { cond: None });

    let gray = gray_order(3, 4);
    let mut steps = Vec::with_capacity(80);
    for k in 1..81usize {
        let mut changed = None;
        for (coord, (&cur, &prev)) in gray[k].iter().zip(gray[k - 1].iter()).enumerate() {
            let diff = cur as i8 - prev as i8;
            if diff != 0 {
                debug_assert!(changed.is_none());
                debug_assert!(diff == 1 || diff == -1);
                changed = Some((coord as u8, diff));
            }
        }
        steps.push(changed.expect("Gray step changes one coordinate"));
    }

    // Helper: seed BC = 128 + (-q0) + (-q1) + (-q2) + (-q3) for Gray entry 0 = [-1,-1,-1,-1].
    let emit_seed_neg_sum = |asm: &mut ModelAsm| {
        ld16(asm, Reg16Data::BC, 128);
        for i in 0..4u8 {
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(HRAM_TMAC_Q + 4 * i + 2),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            ld_rr(asm, Reg8::C, Reg8::A);
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(HRAM_TMAC_Q + 4 * i + 3),
            });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
        }
    };

    // --- tmac_build_t3_primary_group (H = page_hi, writes 162 interleaved LE bytes) ---
    asm.label("tmac_build_t3_primary_group");
    emit_byte_gray_group(&mut asm, &steps, false);
    emit_tmac_interleaved_group(&mut asm, &steps, &gray[80], 1, 128);

    // --- tmac_build_t3_suffix_group (H = lo_page, D = hi_page, offsets 162..=242) ---
    if suff > 0 {
        asm.label("tmac_build_t3_suffix_group");
        emit_byte_gray_group(&mut asm, &steps, true);
        emit_seed_neg_sum(&mut asm);
        ld_r_imm(&mut asm, Reg8::L, 162);
        ld_r_imm(&mut asm, Reg8::E, 162);
        ld_rr(&mut asm, Reg8::A, Reg8::C);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
        ld_rr(&mut asm, Reg8::A, Reg8::B);
        asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::E),
        });
        for (idx, &(coord, diff)) in steps.iter().enumerate() {
            let off_lo = HRAM_TMAC_Q + 4 * coord + if diff < 0 { 2 } else { 0 };
            let off_hi = off_lo + 1;
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(off_lo),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            ld_rr(&mut asm, Reg8::C, Reg8::A);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
            asm.i(Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(off_hi),
            });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            ld_rr(&mut asm, Reg8::B, Reg8::A);
            asm.i(Instr::LdReg16AddrFromA { dst: Reg16Addr::DE });
            if idx + 1 < steps.len() {
                asm.i(Instr::Inc8 {
                    dst: IncDec8Target::Reg(Reg8::E),
                });
            }
        }
        asm.i(Instr::Ret { cond: None });
    }

    let (bytes, _labels) = asm.finish()?;
    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }
    Ok(bytes)
}

/// `tmac_init_logits`: compute the common base-4 offset `C_off = -128 * sum(q)`
/// (exact signed i24, where `q_j = ACT[j] - 128`) and initialize all `vocab`
/// 3-byte LE logits in SRAM at [`SRAM_FULL_LOGITS_BASE`] to `C_off`.
///
/// Overwrites every full-logit SRAM byte explicitly (satisfying the poisoned-
/// SRAM contract) while eliminating a separate offset-subtraction pass.
fn emit_tmac_init_logits(asm: &mut ModelAsm, l: &StateWramLayout) {
    let t = &l.topology;
    asm.label("tmac_init_logits");
    // 1. S = sum_{j=0}^{d_model-1} (ACT[j] - 128) in signed i16 DE.
    ld16(asm, Reg16Data::HL, l.act);
    ld16(asm, Reg16Data::DE, 0);
    ld_r_imm(asm, Reg8::B, t.d_model as u8);
    asm.label("tmac_sum_q");
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(128),
    });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::C),
    });
    asm.jr(Some(Cond::Z), "tmac_sum_q_pos");
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.label("tmac_sum_q_pos");
    ld_rr(asm, Reg8::D, Reg8::A);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "tmac_sum_q");

    // 2. DE = -S (fits signed i16: |S| <= 255*127 = 32,385 < 32,767).
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    ld_rr(asm, Reg8::D, Reg8::A);

    // 3. C_off = sx24(-S) << 7 = (sx24(-S) << 8) >> 1.
    //    Store LE bytes (H0, H1, H2) in HRAM.
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.i(Instr::Sra {
        target: CbTarget::Reg(Reg8::B),
    });
    asm.i(Instr::Rr {
        target: CbTarget::Reg(Reg8::D),
    });
    asm.i(Instr::Rr {
        target: CbTarget::Reg(Reg8::E),
    });
    // `ld a, 0` preserves carry from `rr e`; `rra` places bit 0 of old E into bit 7.
    ld_r_imm(asm, Reg8::A, 0);
    asm.i(Instr::Rra);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H0),
    });
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H1),
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H2),
    });

    // 4. Fill all `vocab` 3-byte LE logits in SRAM with (H0, H1, H2).
    ld16(asm, Reg16Data::HL, SRAM_FULL_LOGITS_BASE);
    ld16(asm, Reg16Data::BC, t.vocab as u16);
    asm.label("tmac_fill_logits");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H0),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H1),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H2),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Dec16 { dst: Reg16Data::BC });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::C),
    });
    asm.jr(Some(Cond::NZ), "tmac_fill_logits");
    asm.i(Instr::Ret { cond: None });
}

/// `tmac_head_bank`: with a packed T-MAC head weight bank mapped at
/// [`CHUNK_ENTRY`], the current tile's SRAM LUTs resident at `tmac.lut_page0`,
/// `HRAM_TMAC_OUT_{LO,HI}` pointing to the first SRAM logit for this bank, and
/// `HRAM_TMAC_ROW_{LO,HI}` holding the DJNZ-encoded row count `(rows, (rows-1)>>8)`,
/// accumulate all 4 bit-planes (`p = 3, 2, 1, 0`) via Horner recombination into
/// the 3-byte LE SRAM logits. Advances `HRAM_TMAC_OUT` by `3 * rows`.
fn emit_tmac_head_bank(asm: &mut ModelAsm, tmac: TmacHeadPlan) {
    let emit_plane_dot = |asm: &mut ModelAsm| {
        // Group 0: seed signed i16 BC directly from SRAM pages (lut_page0, lut_page0+1).
        ld_r_imm(asm, Reg8::D, tmac.lut_page0);
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        ld_rr(asm, Reg8::E, Reg8::A);
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        ld_rr(asm, Reg8::C, Reg8::A);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::D),
        });
        asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
        ld_rr(asm, Reg8::B, Reg8::A);
        // Groups 1..groups_per_tile: accumulate into BC (13 M-cycles per 4 lanes).
        for _ in 1..tmac.groups_per_tile {
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::D),
            });
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
            ld_rr(asm, Reg8::E, Reg8::A);
            asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            ld_rr(asm, Reg8::C, Reg8::A);
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::D),
            });
            asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::DE });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
        }
    };

    asm.label("tmac_head_bank");
    ld16(asm, Reg16Data::HL, CHUNK_ENTRY);
    asm.label("tmac_hb_row");

    // --- Plane 3 (MSB): H2:H1:H0 := sx24(s_3) << 2 ---
    emit_plane_dot(asm);
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::A),
    });
    for _ in 0..2 {
        asm.i(Instr::Sla {
            target: CbTarget::Reg(Reg8::C),
        });
        asm.i(Instr::Rl {
            target: CbTarget::Reg(Reg8::B),
        });
        asm.i(Instr::Rla);
    }
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H2),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H0),
    });
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_H1),
    });

    // --- Planes 2 and 1: H2:H1:H0 := (H2:H1:H0 + sx24(s_p)) << 2 ---
    for p in [2u8, 1u8] {
        emit_plane_dot(asm);
        let pos_lbl = format!("tmac_p{p}_pos");
        ld_rr(asm, Reg8::D, Reg8::B); // preserve original sign bit
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_H0),
        });
        asm.i(Instr::AddA {
            src: AluSrc8::Reg(Reg8::C),
        });
        ld_rr(asm, Reg8::C, Reg8::A);
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_H1),
        });
        asm.i(Instr::AdcA {
            src: AluSrc8::Reg(Reg8::B),
        });
        ld_rr(asm, Reg8::B, Reg8::A);
        asm.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HRAM_TMAC_H2),
        });
        asm.i(Instr::AdcA {
            src: AluSrc8::Imm(0),
        });
        asm.i(Instr::Bit {
            bit: BitIndex::new(7).expect("bit 7"),
            target: CbTarget::Reg(Reg8::D),
        });
        asm.jr(Some(Cond::Z), &pos_lbl);
        asm.i(Instr::Dec8 {
            dst: IncDec8Target::Reg(Reg8::A),
        });
        asm.label(&pos_lbl);
        for _ in 0..2 {
            asm.i(Instr::Sla {
                target: CbTarget::Reg(Reg8::C),
            });
            asm.i(Instr::Rl {
                target: CbTarget::Reg(Reg8::B),
            });
            asm.i(Instr::Rla);
        }
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_H2),
        });
        ld_rr(asm, Reg8::A, Reg8::C);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_H0),
        });
        ld_rr(asm, Reg8::A, Reg8::B);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_H1),
        });
    }

    // --- Plane 0 (LSB): D:B:C := H2:H1:H0 + sx24(s_0), then SRAM[OUT] += D:B:C ---
    emit_plane_dot(asm);
    ld_rr(asm, Reg8::D, Reg8::B);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H0),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H1),
    });
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_H2),
    });
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    asm.i(Instr::Bit {
        bit: BitIndex::new(7).expect("bit 7"),
        target: CbTarget::Reg(Reg8::D),
    });
    asm.jr(Some(Cond::Z), "tmac_p0_pos");
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.label("tmac_p0_pos");
    ld_rr(asm, Reg8::D, Reg8::A);

    // Add 24-bit D:B:C into SRAM logit at (OUT), advancing OUT by 3.
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_OUT_LO),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_OUT_HI),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_OUT_LO),
    });
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_OUT_HI),
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });

    // 16-bit DJNZ row counter decrement.
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
    });
    asm.jp(Some(Cond::NZ), "tmac_hb_row");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_ROW_HI),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::Ret {
        cond: Some(Cond::Z),
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_ROW_HI),
    });
    asm.jp(None, "tmac_hb_row");
}

/// `tmac_gen_tile_run`: table-driven dispatcher in ROM0 for one code-generated
/// tied-head tile.
///
/// Entry: `HL` points to a ROM0 descriptor table of `B` 4-byte entries
/// `(bank_lo, bank_hi, addr_lo, addr_hi)` (`1 <= B <= 255`). For each entry,
/// maps `(bank_lo, bank_hi)` via MBC5 and calls `addr` through the `jp hl`
/// trampoline `tmac_gen_call_hl`.
fn emit_tmac_gen_tile_run(asm: &mut ModelAsm) {
    asm.label("tmac_gen_tile_run");
    asm.label("tmac_gtr_loop");
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, MBC5_ROMB0);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, MBC5_ROMB1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::D, Reg8::A);
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    asm.i(Instr::Push {
        src: Reg16Stack::BC,
    });
    ld_rr(asm, Reg8::H, Reg8::D);
    ld_rr(asm, Reg8::L, Reg8::E);
    asm.call("tmac_gen_call_hl");
    // The generated head chunk restored SP before RET: ordinary stack, A dead.
    emit_ui_poll(asm, false);
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "tmac_gtr_loop");
    asm.i(Instr::Ret { cond: None });
    asm.label("tmac_gen_call_hl");
    asm.i(Instr::JpHl);
}

/// Pre-encoded variable-size template and patch offsets for one code-generated
/// 32-lane (8-group × 4-plane) tied-head output row.
struct TmacGenHeadRowTemplate {
    bytes: Vec<u8>,
    lut_offs: [[usize; 8]; 4],
    out_off: usize,
}

/// Build the straight-line SM83 template for one code-generated
/// 32-lane (8-group × 4-plane) tied-head output row, returning the template
/// bytes together with `lut_offs[plane_idx][g]` (byte offset of each 16-bit LE
/// SRAM LUT address immediate for `plane_idx` 0..4 corresponding to planes 3,
/// 2, 1, 0) and `out_off` (byte offset of the 16-bit LE SRAM logit address).
fn build_tmac_gen_head_row_template(fuse: bool) -> Result<TmacGenHeadRowTemplate, ModelRomError> {
    let mut tpl = Vec::with_capacity(GEN_HEAD_ROW_BYTES);
    let mut lut_offs = [[0usize; 8]; 4];
    fn push(tpl: &mut Vec<u8>, instr: Instr) -> Result<(), ModelRomError> {
        tpl.extend_from_slice(&encode_instr(&instr)?);
        Ok(())
    }

    for (p_idx, lut_row) in lut_offs.iter_mut().enumerate() {
        // While fusing plane 2, HL already contains the plane 3 sum x 4.
        let accumulate = fuse && p_idx == 1;
        lut_row[0] = tpl.len() + 1;
        push(
            &mut tpl,
            Instr::Ld16Imm {
                dst: Reg16Data::SP,
                imm: 0,
            },
        )?;
        push(
            &mut tpl,
            Instr::Pop {
                dst: if accumulate {
                    Reg16Stack::BC
                } else {
                    Reg16Stack::HL
                },
            },
        )?;
        if accumulate {
            push(&mut tpl, Instr::AddHl { src: Reg16Data::BC })?;
        }
        // Groups 1..8: LD SP, addr / POP BC / ADD HL, BC
        for off_slot in lut_row.iter_mut().skip(1) {
            *off_slot = tpl.len() + 1;
            push(
                &mut tpl,
                Instr::Ld16Imm {
                    dst: Reg16Data::SP,
                    imm: 0,
                },
            )?;
            push(
                &mut tpl,
                Instr::Pop {
                    dst: Reg16Stack::BC,
                },
            )?;
            push(&mut tpl, Instr::AddHl { src: Reg16Data::BC })?;
        }
        if fuse && p_idx == 0 {
            push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
            push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
            continue;
        }
        if p_idx == 0 || accumulate {
            // First complete sum: A:DE := sx24(HL) << 2
            push(
                &mut tpl,
                Instr::Ld8Reg {
                    dst: Reg8::A,
                    src: Reg8::H,
                },
            )?;
            push(
                &mut tpl,
                Instr::AddA {
                    src: AluSrc8::Reg(Reg8::A),
                },
            )?;
            push(
                &mut tpl,
                Instr::SbcA {
                    src: AluSrc8::Reg(Reg8::A),
                },
            )?;
            push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
            push(&mut tpl, Instr::Rla)?;
            push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
            push(&mut tpl, Instr::Rla)?;
            push(
                &mut tpl,
                Instr::Ld8Reg {
                    dst: Reg8::D,
                    src: Reg8::H,
                },
            )?;
            push(
                &mut tpl,
                Instr::Ld8Reg {
                    dst: Reg8::E,
                    src: Reg8::L,
                },
            )?;
        } else {
            // Planes 2, 1, 0: A:HL := A:DE + sx24(HL)
            // BC is dead after the last lookup. Save the old high byte,
            // turn bit 15 into a sign byte, then fold in the carry from
            // the low word. Six bytes / seven M-cycles for either sign.
            push(
                &mut tpl,
                Instr::Ld8Reg {
                    dst: Reg8::B,
                    src: Reg8::A,
                },
            )?;
            push(
                &mut tpl,
                Instr::Ld8Reg {
                    dst: Reg8::A,
                    src: Reg8::H,
                },
            )?;
            push(
                &mut tpl,
                Instr::AddA {
                    src: AluSrc8::Reg(Reg8::A),
                },
            )?;
            push(
                &mut tpl,
                Instr::SbcA {
                    src: AluSrc8::Reg(Reg8::A),
                },
            )?;
            push(&mut tpl, Instr::AddHl { src: Reg16Data::DE })?;
            push(
                &mut tpl,
                Instr::AdcA {
                    src: AluSrc8::Reg(Reg8::B),
                },
            )?;
            if p_idx < 3 {
                // Planes 2, 1: A:DE := A:HL << 2
                push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
                push(&mut tpl, Instr::Rla)?;
                push(&mut tpl, Instr::AddHl { src: Reg16Data::HL })?;
                push(&mut tpl, Instr::Rla)?;
                push(
                    &mut tpl,
                    Instr::Ld8Reg {
                        dst: Reg8::D,
                        src: Reg8::H,
                    },
                )?;
                push(
                    &mut tpl,
                    Instr::Ld8Reg {
                        dst: Reg8::E,
                        src: Reg8::L,
                    },
                )?;
            } else {
                // Plane 0: B:D:E := A:HL
                push(
                    &mut tpl,
                    Instr::Ld8Reg {
                        dst: Reg8::B,
                        src: Reg8::A,
                    },
                )?;
                push(
                    &mut tpl,
                    Instr::Ld8Reg {
                        dst: Reg8::D,
                        src: Reg8::H,
                    },
                )?;
                push(
                    &mut tpl,
                    Instr::Ld8Reg {
                        dst: Reg8::E,
                        src: Reg8::L,
                    },
                )?;
            }
        }
    }

    // Add 24-bit B:D:E directly into SRAM[SRAM_FULL_LOGITS_BASE + 3 * id].
    let out_off = tpl.len() + 1;
    push(
        &mut tpl,
        Instr::Ld16Imm {
            dst: Reg16Data::HL,
            imm: 0,
        },
    )?;
    push(&mut tpl, Instr::Ld8RegFromHl { dst: Reg8::A })?;
    push(
        &mut tpl,
        Instr::AddA {
            src: AluSrc8::Reg(Reg8::E),
        },
    )?;
    push(
        &mut tpl,
        Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        },
    )?;
    push(&mut tpl, Instr::Ld8RegFromHl { dst: Reg8::A })?;
    push(
        &mut tpl,
        Instr::AdcA {
            src: AluSrc8::Reg(Reg8::D),
        },
    )?;
    push(
        &mut tpl,
        Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        },
    )?;
    push(&mut tpl, Instr::Ld8RegFromHl { dst: Reg8::A })?;
    push(
        &mut tpl,
        Instr::AdcA {
            src: AluSrc8::Reg(Reg8::B),
        },
    )?;
    push(&mut tpl, Instr::Ld8HlFromReg { src: Reg8::A })?;

    if tpl.len() > GEN_HEAD_ROW_BYTES {
        return Err(ModelRomError::UnsupportedTopology {
            detail: format!("Generated head template exceeds {GEN_HEAD_ROW_BYTES} bytes"),
        });
    }
    Ok(TmacGenHeadRowTemplate {
        bytes: tpl,
        lut_offs,
        out_off,
    })
}

/// The top two base-4 digits form a nonnegative upper nibble. For any
/// signed byte activation, a coefficient sum <= 255 bounds every partial
/// by 255 * 128 = 32640. Padded lanes contribute zero digits.
fn can_fuse_head_planes(tile_and_rest: &[i8]) -> bool {
    tile_and_rest
        .iter()
        .take(32)
        .map(|&w| ((i16::from(w) + 128) >> 4) as u16)
        .sum::<u16>()
        <= 255
}

/// Emit one callable code-generated tied-head chunk covering output IDs
/// `id_lo .. id_lo + rows` for 32-lane tile `tile` (`groups_per_tile == 8`).
/// The placement planner reserves the unfused length as an upper bound.
fn build_tmac_gen_head_chunk(
    model: &IntStateLoweredModel,
    tmac: TmacHeadPlan,
    tile: usize,
    id_lo: usize,
    rows: usize,
    rank4: &[u8; 256],
    templates: &[TmacGenHeadRowTemplate; 2],
) -> Result<Vec<u8>, ModelRomError> {
    debug_assert_eq!(tmac.groups_per_tile, 8);
    let t = model.topology;
    let tile_lane0 = tile * tmac.lanes_per_tile;
    let expected_len = GEN_HEAD_CHUNK_OVERHEAD + rows * GEN_HEAD_ROW_BYTES;
    let mut out = Vec::with_capacity(expected_len);

    // 3-byte prologue: save SP at SPSAVE.
    out.extend_from_slice(&encode_instr(&Instr::LdDirectFromSp {
        addr: crate::asm_impl_model::SPSAVE,
    })?);

    // Rows execute by fallthrough. Only the chunk has a published address.
    for id in id_lo..(id_lo + rows) {
        let row_start = out.len();
        let weights = model.head_i8_row_at(id);
        let tpl = &templates[usize::from(can_fuse_head_planes(&weights[tile_lane0..]))];
        out.extend_from_slice(&tpl.bytes);
        for (p_idx, plane) in (0..4usize).rev().enumerate() {
            let shift = 2 * plane;
            for (g, &lut_off) in tpl.lut_offs[p_idx].iter().enumerate() {
                let lane0 = tile_lane0 + 4 * g;
                let mut key = 0usize;
                for i in 0..4usize {
                    let lane = lane0 + i;
                    let digit = if lane < t.d_model {
                        let u = (i16::from(weights[lane]) + 128) as u8;
                        usize::from((u >> shift) & 3)
                    } else {
                        0
                    };
                    key |= digit << (2 * i);
                }
                let rank = u16::from(rank4[key]);
                let lut_addr = ((u16::from(tmac.lut_page0) + 2 * (g as u16)) << 8) + 2 * rank;
                let patch = row_start + lut_off;
                out[patch..patch + 2].copy_from_slice(&lut_addr.to_le_bytes());
            }
        }
        let logit_addr = SRAM_FULL_LOGITS_BASE + 3 * (id as u16);
        let patch_out = row_start + tpl.out_off;
        out[patch_out..patch_out + 2].copy_from_slice(&logit_addr.to_le_bytes());
    }

    // 8-byte epilogue: restore SP from SPSAVE and ret.
    for instr in [
        Instr::Ld16Imm {
            dst: Reg16Data::HL,
            imm: crate::asm_impl_model::SPSAVE,
        },
        Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        },
        Instr::Ld8RegFromHl { dst: Reg8::H },
        Instr::Ld8Reg {
            dst: Reg8::L,
            src: Reg8::A,
        },
        Instr::LdSpFromHl,
        Instr::Ret { cond: None },
    ] {
        out.extend_from_slice(&encode_instr(&instr)?);
    }

    if out.len() > expected_len {
        return Err(ModelRomError::UnsupportedTopology {
            detail: format!("Generated head chunk exceeds its {expected_len}-byte reservation"),
        });
    }
    Ok(out)
}

/// `rng_step`: advance the XorShift16 state at [`S_RNG_ADDR`] by one step
/// of the pinned (7, 9, 8) triple: `x ^= x << 7; x ^= x >> 9; x ^= x << 8`
/// (byte-serial shifts on the 2-byte LE state).
fn emit_rng_step(asm: &mut ModelAsm) {
    asm.label("rng_step");
    mem_copy(asm, SMP_RT, S_RNG_ADDR, 2);
    for _ in 0..7 {
        mem_shl1(asm, SMP_RT, 2);
    }
    xor_mem(asm, S_RNG_ADDR, SMP_RT, 2);
    mem_copy(asm, SMP_RT, S_RNG_ADDR, 2);
    for _ in 0..9 {
        mem_shr1(asm, SMP_RT, 2);
    }
    xor_mem(asm, S_RNG_ADDR, SMP_RT, 2);
    // x ^= x << 8  is  hi ^= lo.
    a_from(asm, S_RNG_ADDR);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, S_RNG_ADDR + 1);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_to(asm, S_RNG_ADDR + 1);
    asm.i(Instr::Ret { cond: None });
}

/// `smp_weight`: SMP_D (u24 logit deficit) -> A = exp-LUT weight.
/// Mirrors `gbf_kernel::decode` exactly.
fn emit_smp_weight(asm: &mut ModelAsm, scale_q16: u16) {
    asm.label("smp_weight");
    // SMP_P = lo16(d) * scale (u32) with a fifth zero byte.
    a_from(asm, SMP_D);
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, SMP_D + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld16(asm, Reg16Data::DE, scale_q16);
    asm.call("mul16"); // MUL_R = BC * DE, DE preserved
    mem_copy(asm, SMP_P, crate::asm_impl_model::MUL_R, 4);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, SMP_P + 4);
    // += (hi8(d) * scale) << 16
    a_from(asm, SMP_D + 2);
    asm.call("mul16x8"); // C:HL = hi8 * scale
    a_from(asm, SMP_P + 2);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, SMP_P + 2);
    a_from(asm, SMP_P + 3);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::H),
    });
    a_to(asm, SMP_P + 3);
    a_from(asm, SMP_P + 4);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, SMP_P + 4);
    // round-half-up: += 0x8000
    a_from(asm, SMP_P + 1);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, SMP_P + 1);
    carry_ripple(asm, SMP_P + 2, 3);
    // u = min(255, P >> 16)
    a_from(asm, SMP_P + 3);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_P + 4);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "smw_sat");
    a_from(asm, SMP_P + 2);
    asm.jr(None, "smw_lut");
    asm.label("smw_sat");
    ld_r_imm(asm, Reg8::A, 255);
    asm.label("smw_lut");
    // A = exp_lut[u]
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.ld16_label(Reg16Data::HL, "exp_lut", 0);
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::Ret { cond: None });
}

/// `sample_v`: the integer top-k/temperature sampling epilogue over the
/// `vocab` i24 logits. Must run right after `argmax_v` (candidate 0 = the
/// argmax with LUT weight `exp_lut[0]`). Byte-exact mirror of
/// `gbf_kernel::decode::sample_topk`.
fn emit_sample_topk(asm: &mut ModelAsm, l: &StateWramLayout, k: u8) {
    let vocab = l.topology.vocab;
    let used_lo = (l.samp_used & 0xFF) as u8;
    let used_hi = (l.samp_used >> 8) as u8;
    let ids_lo = (l.samp_ids & 0xFF) as u8;
    let wts_lo = (l.samp_wts & 0xFF) as u8;
    let logits_hi = (l.logits >> 8) as u8;
    debug_assert_eq!(l.logits & 0xFF, 0, "logits page-aligned");
    use crate::asm_impl_model::ARG_CAND;

    asm.label("sample_v");
    // clear the vocab used flags
    ld16(asm, Reg16Data::HL, l.samp_used);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_r_imm(asm, Reg8::B, vocab as u8);
    asm.label("smp_clr");
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::NZ), "smp_clr");

    // candidate 0 = argmax (d = 0 -> u = 0 -> w = exp_lut[0])
    mem_copy(asm, SMP_M, crate::asm_impl_model::ARG_BEST, 3);
    a_from(asm, S_ARGMAX_ADDR);
    a_to(asm, l.samp_ids);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(used_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    ld_r_imm(asm, Reg8::A, 1);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    asm.ld16_label(Reg16Data::HL, "exp_lut", 0);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    a_to(asm, l.samp_wts);
    a_to(asm, SMP_TOT);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, SMP_TOT + 1);
    ld_r_imm(asm, Reg8::A, 1);
    a_to(asm, SMP_PASS);

    // passes 1..k
    asm.label("smp_pass");
    a_from(asm, SMP_PASS);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(k),
    });
    asm.jp(Some(Cond::Z), "smp_draw");
    ld_r_imm(asm, Reg8::A, 0xFF);
    a_to(asm, SMP_BESTID);
    ld_r_imm(asm, Reg8::C, 0);
    asm.label("smp_scan");
    // skip used ids
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(used_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jp(Some(Cond::NZ), "smp_next");
    // load logit id C (3 bytes at logits + 3*C), sign-flip hi
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, logits_hi);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND + 1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    a_to(asm, ARG_CAND + 2);
    // first unused candidate is taken unconditionally
    a_from(asm, SMP_BESTID);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0xFF),
    });
    asm.jr(Some(Cond::Z), "smp_take");
    // 3-byte unsigned compare: take iff CAND > BEST
    for kb in [2u16, 1, 0] {
        a_from(asm, ARG_CAND + kb);
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, SMP_BEST + kb);
        asm.i(Instr::CpA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.jr(Some(Cond::C), "smp_take");
        if kb > 0 {
            asm.jp(Some(Cond::NZ), "smp_next");
        } else {
            asm.jp(None, "smp_next");
        }
    }
    asm.label("smp_take");
    mem_copy(asm, SMP_BEST, ARG_CAND, 3);
    ld_rr(asm, Reg8::A, Reg8::C);
    a_to(asm, SMP_BESTID);
    asm.label("smp_next");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(vocab as u8),
    });
    asm.jp(Some(Cond::NZ), "smp_scan");
    // commit the pass winner: mark used, record id
    a_from(asm, SMP_BESTID);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(used_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    ld_r_imm(asm, Reg8::A, 1);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    a_from(asm, SMP_PASS);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(ids_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    a_from(asm, SMP_BESTID);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    // d = M - best (u24; candidates are visited in descending order)
    mem_sub_into(asm, SMP_D, SMP_M, SMP_BEST, 3);
    asm.call("smp_weight"); // A = w
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, SMP_PASS);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(wts_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    // total += w
    a_from(asm, SMP_TOT);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, SMP_TOT);
    a_from(asm, SMP_TOT + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, SMP_TOT + 1);
    a_from(asm, SMP_PASS);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, SMP_PASS);
    asm.jp(None, "smp_pass");

    // draw: r = rng_step(); threshold = (r * total) >> 16
    asm.label("smp_draw");
    asm.call("rng_step");
    a_from(asm, S_RNG_ADDR);
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, S_RNG_ADDR + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_TOT);
    ld_rr(asm, Reg8::E, Reg8::A);
    a_from(asm, SMP_TOT + 1);
    ld_rr(asm, Reg8::D, Reg8::A);
    asm.call("mul16"); // MUL_R = r * total (u32)
    mem_copy(asm, SMP_THR, crate::asm_impl_model::MUL_R + 2, 2);
    zero_mem(asm, SMP_CUM, 2);
    ld_r_imm(asm, Reg8::C, 0);
    asm.label("smp_walk");
    // cum += wts[j]
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(wts_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_CUM);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_to(asm, SMP_CUM);
    a_from(asm, SMP_CUM + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, SMP_CUM + 1);
    // borrow on threshold - cum  <=>  cum > threshold  ->  pick
    a_from(asm, SMP_CUM);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_THR);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_from(asm, SMP_CUM + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_THR + 1);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::C), "smp_pick");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(k),
    });
    asm.jp(Some(Cond::NZ), "smp_walk");
    // structurally unreachable (threshold < total); defensively pick last
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    asm.label("smp_pick");
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(ids_lo),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, used_hi);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    a_to(asm, S_SAMPLED_ADDR);
    asm.i(Instr::Ret { cond: None });
}

/// `argmax_fold_pg`: fold the current output-page's `pg_len` logits (at
/// [`StateWramLayout::logits`], page-local ids) into the running top-1 at
/// `paged.argmax16` / `paged.best_logit`. Ascending page-local ids, strict `>`
/// (lowest global id wins ties across pages, because pages and page-local ids
/// both ascend). `best_logit` is seeded to the i24 minimum by the driver, so
/// the very first candidate always wins — exactly the host's `!seen_any` rule.
/// The raw i24 best logit is stored at `paged.best_logit`; the sign flip is
/// transient (in the compare registers only).
fn emit_argmax_fold_pg(asm: &mut ModelAsm, l: &StateWramLayout) {
    use crate::asm_impl_model::ARG_CAND;
    let pg = l.paged.expect("paged layout");
    let logits_hi = (l.logits >> 8) as u8;
    debug_assert_eq!(l.logits & 0xFF, 0, "logits page-aligned");
    asm.label("argmax_fold_pg");
    // C = page-local id (0..pg_len)
    ld_r_imm(asm, Reg8::C, 0);
    asm.label("axf_loop");
    // load candidate raw i24 from logits + 3*C
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, logits_hi);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND + 1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, ARG_CAND + 2);
    // ARG_BEST = best_logit (raw); compare sign-flipped copies in registers.
    // 3-byte signed compare: take iff CAND > BEST.
    for k in [2u16, 1, 0] {
        a_from(asm, ARG_CAND + k);
        if k == 2 {
            asm.i(Instr::XorA {
                src: AluSrc8::Imm(0x80),
            });
        }
        ld_rr(asm, Reg8::B, Reg8::A);
        a_from(asm, pg.best_logit + k);
        if k == 2 {
            asm.i(Instr::XorA {
                src: AluSrc8::Imm(0x80),
            });
        }
        asm.i(Instr::CpA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.jr(Some(Cond::C), "axf_upd");
        if k > 0 {
            asm.jr(Some(Cond::NZ), "axf_next");
        } else {
            asm.jr(None, "axf_next");
        }
    }
    asm.label("axf_upd");
    // best_logit := candidate (raw i24)
    mem_copy(asm, pg.best_logit, ARG_CAND, 3);
    // argmax16 := pg_base + C
    a_from(asm, pg.pg_base);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, pg.argmax16);
    a_from(asm, pg.pg_base + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, pg.argmax16 + 1);
    asm.label("axf_next");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    a_from(asm, pg.pg_len);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jp(Some(Cond::NZ), "axf_loop");
    asm.i(Instr::Ret { cond: None });
}

/// Scan the complete SRAM head once in ascending ID order. The sorted
/// heap already contains the argmax in its last occupied slot. After k
/// offers the heap is full, so a candidate with a strictly smaller signed
/// high byte than slot zero cannot enter it. Delegate equal high bytes to
/// the normal comparator for the remaining bytes and ID tie break.
fn emit_sram_topk(asm: &mut ModelAsm, l: &StateWramLayout, k: u8) {
    let pg = l.paged.expect("paged layout");
    let vocab = l.topology.vocab as u16;
    debug_assert!((1..=vocab).contains(&u16::from(k)));
    asm.label("sram_topk");
    ld16(asm, Reg16Data::HL, SRAM_FULL_LOGITS_BASE + 2);
    ld16(asm, Reg16Data::DE, 0);
    // B caches the sign-flipped worst high byte. It is refreshed after
    // every offer and only used once at least k candidates have passed.
    asm.label("sram_candidate");
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::NZ), "sram_full");
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(k),
    });
    asm.jr(Some(Cond::C), "sram_offer");
    asm.label("sram_full");
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::C), "sram_next");
    asm.label("sram_offer");
    asm.i(Instr::Push {
        src: Reg16Stack::HL,
    });
    asm.i(Instr::Push {
        src: Reg16Stack::DE,
    });
    for offset in (0..3).rev() {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hld,
        });
        a_to(asm, pg.cand_logit + offset);
    }
    ld_rr(asm, Reg8::A, Reg8::E);
    a_to(asm, pg.cand_id);
    ld_rr(asm, Reg8::A, Reg8::D);
    a_to(asm, pg.cand_id + 1);
    asm.call("heap_offer_one");
    asm.i(Instr::Pop {
        dst: Reg16Stack::DE,
    });
    asm.i(Instr::Pop {
        dst: Reg16Stack::HL,
    });
    a_from(asm, pg.heap_logit + 2);
    asm.i(Instr::XorA {
        src: AluSrc8::Imm(0x80),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.label("sram_next");
    for _ in 0..3 {
        asm.i(Instr::Inc16 { dst: Reg16Data::HL });
    }
    asm.i(Instr::Inc16 { dst: Reg16Data::DE });
    for (reg, byte) in [(Reg8::E, vocab as u8), (Reg8::D, (vocab >> 8) as u8)] {
        ld_rr(asm, Reg8::A, reg);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(byte),
        });
        asm.jr(Some(Cond::NZ), "sram_candidate");
    }
    let best = u16::from(k - 1);
    mem_copy(asm, pg.argmax16, pg.heap_id + 2 * best, 2);
    mem_copy(asm, pg.best_logit, pg.heap_logit + 3 * best, 3);
    asm.i(Instr::Ret { cond: None });
    emit_heap_offer_one(asm, l, k);
}

/// `heap_offer_pg`: offer each of the current output-page's `pg_len` logits to
/// the running top-k heap (`paged.heap_logit` / `paged.heap_id`, count at
/// `paged.heap_count`), retaining the `k` entries best under the sampler total
/// order (logit desc, id asc). The heap is kept INSERTION-SORTED ascending in
/// selection order (worst at index 0), mirroring `RunningTopK::insert_sorted`,
/// so eviction pops index 0 and finalize is a pure reversal. `k` is the
/// compile-time heap size (`min(HEAP_K_MAX, vocab)`).
fn emit_heap_offer_pg(asm: &mut ModelAsm, l: &StateWramLayout, k: u8) {
    let pg = l.paged.expect("paged layout");
    let logits_hi = (l.logits >> 8) as u8;
    asm.label("heap_offer_pg");
    // C = page-local id (0..pg_len)
    ld_r_imm(asm, Reg8::C, 0);
    asm.label("ho_loop");
    // cand_logit (raw i24) := logits + 3*C
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::H, logits_hi);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.cand_logit);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.cand_logit + 1);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.cand_logit + 2);
    // cand_id := pg_base + C (u16)
    a_from(asm, pg.pg_base);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, pg.cand_id);
    a_from(asm, pg.pg_base + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, pg.cand_id + 1);
    // save C (page-local id) across the offer call
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::Push {
        src: Reg16Stack::BC,
    });
    asm.call("heap_offer_one");
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    ld_rr(asm, Reg8::A, Reg8::C);
    a_from(asm, pg.pg_len);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jp(Some(Cond::NZ), "ho_loop");
    asm.i(Instr::Ret { cond: None });

    // heap_offer_one: offer (cand_logit, cand_id) to the sorted heap.
    emit_heap_offer_one(asm, l, k);
}

/// `heap_offer_one`: the [`RunningTopK::offer`] step. If the heap is not full,
/// insert the candidate keeping ascending selection order (worst at 0). If
/// full, replace slot 0 (the worst) with the candidate iff the candidate ranks
/// above it, then re-sort by sifting up. Uses `worst_idx`/`worst_logit` as
/// scratch. `k` is the heap capacity.
fn emit_heap_offer_one(asm: &mut ModelAsm, l: &StateWramLayout, k: u8) {
    let pg = l.paged.expect("paged layout");
    asm.label("heap_offer_one");
    // if count < k -> append then sift up.  else compare with slot 0 (worst).
    a_from(asm, pg.heap_count);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(k),
    });
    asm.jr(Some(Cond::NZ), "ho1_append");
    // full: cand vs slot 0 (worst). take iff ranks_above(cand, heap[0]).
    // ranks_above(a,b): a.logit > b.logit || (a.logit==b.logit && a.id<b.id)
    // heap[0] worst is at heap_logit+0 / heap_id+0.
    asm.call("heap_cmp_cand_slot0"); // carry set iff cand ranks ABOVE slot 0
    asm.jr(Some(Cond::C), "ho1_replace0");
    asm.i(Instr::Ret { cond: None });
    asm.label("ho1_replace0");
    // overwrite slot 0 (the worst) with cand, then sift FORWARD (toward higher
    // indices) while cand ranks above its successor — restoring ascending order
    // (worst at 0). worst_idx is the forward-sift cursor, starting at 0.
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, pg.worst_idx);
    asm.call("heap_write_slot_cand"); // heap[0] := cand
    asm.label("ho1_fwd");
    // stop if worst_idx == count-1 (no successor).
    a_from(asm, pg.heap_count);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, pg.worst_idx);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::Z), "ho1_done");
    // swap iff heap[worst_idx] ranks ABOVE heap[worst_idx+1] (out of order).
    asm.call("heap_cmp_fwd");
    asm.jr(Some(Cond::C), "ho1_fwd_swap");
    asm.i(Instr::Ret { cond: None });
    asm.label("ho1_fwd_swap");
    asm.call("heap_swap_fwd");
    a_from(asm, pg.worst_idx);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, pg.worst_idx);
    asm.jr(None, "ho1_fwd");

    asm.label("ho1_append");
    // heap[count] := cand; worst_idx := count; count += 1; sift up toward 0.
    a_from(asm, pg.heap_count);
    a_to(asm, pg.worst_idx);
    asm.call("heap_write_slot_cand");
    a_from(asm, pg.heap_count);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, pg.heap_count);
    asm.label("ho1_sift");
    // sift up: while worst_idx>0 and heap[worst_idx-1] ranks_above heap[worst_idx], swap.
    a_from(asm, pg.worst_idx);
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), "ho1_done");
    asm.call("heap_cmp_up"); // carry set iff heap[i-1] ranks ABOVE heap[i]
    asm.jr(Some(Cond::C), "ho1_swap");
    asm.i(Instr::Ret { cond: None });
    asm.label("ho1_swap");
    asm.call("heap_swap_up"); // swap heap[i] and heap[i-1]
    a_from(asm, pg.worst_idx);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, pg.worst_idx);
    asm.jr(None, "ho1_sift");
    asm.label("ho1_done");
    asm.i(Instr::Ret { cond: None });

    // --- heap helper routines ---
    emit_heap_helpers(asm, l);
}

/// The low-level heap helpers shared by [`emit_heap_offer_one`]:
/// `heap_write_slot_cand` (heap[worst_idx] := cand), `heap_cmp_cand_slot0`
/// (carry iff cand ranks above heap[0]), `heap_cmp_up` (carry iff heap[i] ranks
/// above heap[i-1]), `heap_swap_up` (swap heap[i], heap[i-1]). All indices are
/// u8 slot numbers; logits are i24 (3 B), ids u16 (2 B). "ranks above" is
/// logit-desc / id-asc, computed as a signed 3-byte logit compare with a u16
/// id tiebreak.
fn emit_heap_helpers(asm: &mut ModelAsm, l: &StateWramLayout) {
    let pg = l.paged.expect("paged layout");
    // heap_write_slot_cand: heap[worst_idx] := (cand_logit, cand_id).
    asm.label("heap_write_slot_cand");
    // HL = heap_logit + 3*worst_idx
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        a_from(asm, pg.cand_logit + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    // HL = heap_id + 2*worst_idx
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        a_from(asm, pg.cand_id + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    asm.i(Instr::Ret { cond: None });

    // heap_cmp_cand_slot0: carry := ranks_above(cand, heap[0]).
    asm.label("heap_cmp_cand_slot0");
    // load heap[0] logit -> worst_logit, id -> (worst scratch via regs).
    // Compare cand_logit vs heap[0].logit (3-byte signed). Then tiebreak id.
    heap_load_slot_logit(asm, pg, 0u8);
    // compare cand vs worst_logit as ranks_above
    heap_ranks_above_cand(asm, pg, /*slot=*/ 0);
    asm.i(Instr::Ret { cond: None });

    // heap_cmp_up: carry := ranks_above(heap[worst_idx], heap[worst_idx-1]).
    asm.label("heap_cmp_up");
    heap_ranks_above_slots(asm, pg);
    asm.i(Instr::Ret { cond: None });

    // heap_swap_up: swap heap[worst_idx] and heap[worst_idx-1] (logit+id).
    asm.label("heap_swap_up");
    heap_swap_up_body(asm, pg);
    asm.i(Instr::Ret { cond: None });

    // heap_cmp_fwd: carry := ranks_above(heap[worst_idx], heap[worst_idx+1]).
    asm.label("heap_cmp_fwd");
    heap_ranks_above_fwd(asm, pg);
    asm.i(Instr::Ret { cond: None });

    // heap_swap_fwd: swap heap[worst_idx] and heap[worst_idx+1] (logit+id).
    asm.label("heap_swap_fwd");
    heap_swap_fwd_body(asm, pg);
    asm.i(Instr::Ret { cond: None });
}

/// carry := ranks_above(heap[worst_idx], heap[worst_idx+1]): stage cur into
/// cand, next into worst/best scratch, compute ranks_above(cur, next).
fn heap_ranks_above_fwd(asm: &mut ModelAsm, pg: PagedSampler) {
    // cur = heap[worst_idx] -> cand_logit/cand_id
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_logit + k);
    }
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_id + k);
    }
    // next = heap[worst_idx+1] -> worst_logit (logit) / heap_scratch_id (id)
    next_slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.worst_logit + k);
    }
    next_slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.heap_scratch_id);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.heap_scratch_id + 1);
    ranks_above_3b_then_id(
        asm,
        pg.cand_logit,
        pg.worst_logit,
        pg.cand_id,
        pg.heap_scratch_id,
    );
}

/// swap heap[worst_idx] and heap[worst_idx+1] (logit 3 B, id 2 B).
fn heap_swap_fwd_body(asm: &mut ModelAsm, pg: PagedSampler) {
    // stage cur logit -> cand_logit, next logit -> worst_logit, write swapped.
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_logit + k);
    }
    next_slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.worst_logit + k);
    }
    next_slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        a_from(asm, pg.cand_logit + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        a_from(asm, pg.worst_logit + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    // id swap
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_id + k);
    }
    next_slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.heap_scratch_id + k);
    }
    next_slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        a_from(asm, pg.cand_id + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        a_from(asm, pg.heap_scratch_id + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
}

/// HL := base + stride * (`idx` + 1).
fn next_slot_ptr(asm: &mut ModelAsm, base: u16, idx_addr: u16, stride: u8) {
    a_from(asm, idx_addr);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm(1),
    });
    match stride {
        2 => {
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
        }
        3 => {
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::B),
            });
        }
        _ => unreachable!("heap strides are 2 or 3"),
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((base & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (base >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
}

/// HL := base + stride * (`idx`), where `idx` is a u8 at WRAM `idx_addr`.
fn slot_ptr(asm: &mut ModelAsm, base: u16, idx_addr: u16, stride: u8) {
    a_from(asm, idx_addr);
    // A := idx * stride (stride in {2,3}); use adds.
    match stride {
        2 => {
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
        }
        3 => {
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::B),
            });
        }
        _ => unreachable!("heap strides are 2 or 3"),
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((base & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (base >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
}

/// Stage heap[`slot`].logit (3 B, raw i24) into `worst_logit`. The slot's id
/// is read on demand by the comparator (`heap_id + 2*slot`), so this function
/// only stages the LOGIT. `slot` is a small immediate.
fn heap_load_slot_logit(asm: &mut ModelAsm, pg: PagedSampler, slot: u8) {
    // HL = heap_logit + 3*slot (slot is a small immediate here)
    let addr = pg.heap_logit + 3 * u16::from(slot);
    ld16(asm, Reg16Data::HL, addr);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.worst_logit + k);
    }
}

/// carry := ranks_above(cand, heap[`slot`]) where the slot logit is already in
/// `worst_logit`. logit-desc then id-asc. `slot` is a small immediate id
/// address `heap_id + 2*slot`.
fn heap_ranks_above_cand(asm: &mut ModelAsm, pg: PagedSampler, slot: u16) {
    // 3-byte signed compare cand_logit vs worst_logit.
    // carry-out contract: set carry iff cand ranks strictly above.
    let id_addr = pg.heap_id + 2 * slot;
    ranks_above_3b_then_id(asm, pg.cand_logit, pg.worst_logit, pg.cand_id, id_addr);
}

/// carry := ranks_above(heap[worst_idx], heap[worst_idx-1]).
fn heap_ranks_above_slots(asm: &mut ModelAsm, pg: PagedSampler) {
    // Stage heap[worst_idx] logit into cand_logit, id into cand_id; stage
    // heap[worst_idx-1] logit into worst_logit; id compared via pointer.
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_logit + k);
    }
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_id + k);
    }
    // worst_idx-1 into a temp: we need heap[worst_idx-1]. Compute (worst_idx-1)
    // pointer by loading worst_idx, dec, into a scratch byte reuse of pg.heap_count?
    // Use pg.worst_logit region for the previous logit; previous id via pointer.
    // Build previous-slot logit pointer.
    a_from(asm, pg.worst_idx);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    // A = prev idx; HL = heap_logit + 3*prev
    ld_rr(asm, Reg8::B, Reg8::A);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.heap_logit & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.heap_logit >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.worst_logit + k);
    }
    // previous id pointer: heap_id + 2*(worst_idx-1) -> store into best_logit
    // scratch (2 bytes) to compare against cand_id.
    a_from(asm, pg.worst_idx);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.heap_id & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.heap_id >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.heap_scratch_id); // prev id lo
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.heap_scratch_id + 1); // prev id hi
    // Ascending heap (worst at 0): swap on sift-up iff the PREDECESSOR
    // heap[i-1] ranks ABOVE the current heap[i], i.e. heap[i] is out of place
    // below a better entry. So compute ranks_above(prev, cur):
    //   a = prev = (worst_logit, heap_scratch_id),  b = cur = (cand_logit, cand_id).
    ranks_above_3b_then_id(
        asm,
        pg.worst_logit,
        pg.cand_logit,
        pg.heap_scratch_id,
        pg.cand_id,
    );
}

/// carry := ranks_above((`a_logit`,`a_id`), (`b_logit`,`b_id_addr`)):
/// a.logit > b.logit  OR  (a.logit == b.logit  AND  a.id < b.id).
/// All logits are raw i24 (3 B LE); ids u16 (2 B LE). Leaves carry set iff a
/// ranks strictly above b; clears carry otherwise.
fn ranks_above_3b_then_id(asm: &mut ModelAsm, a_logit: u16, b_logit: u16, a_id: u16, b_id: u16) {
    // Signed 3-byte compare of a_logit vs b_logit. Determine >, <, or ==.
    // We compute a - b (as signed via sign-flip on top byte) from the top byte
    // down. Result flags: if a > b -> set carry (rank above), ret. if a < b ->
    // clear carry, ret. if equal -> fall to id tiebreak.
    let lbl = asm.fresh("rka");
    let above = format!("{lbl}_above");
    let below = format!("{lbl}_below");
    let idtb = format!("{lbl}_id");
    let done = format!("{lbl}_done");
    for k in [2u16, 1, 0] {
        // B := b byte (top byte sign-flipped)
        a_from(asm, b_logit + k);
        if k == 2 {
            asm.i(Instr::XorA {
                src: AluSrc8::Imm(0x80),
            });
        }
        ld_rr(asm, Reg8::B, Reg8::A);
        // A := a byte (top byte sign-flipped)
        a_from(asm, a_logit + k);
        if k == 2 {
            asm.i(Instr::XorA {
                src: AluSrc8::Imm(0x80),
            });
        }
        asm.i(Instr::CpA {
            src: AluSrc8::Reg(Reg8::B),
        });
        // A < B (carry) => a_byte < b_byte => a below at this byte => a<b.
        asm.jr(Some(Cond::C), &below);
        // A != B and not carry => a_byte > b_byte => a>b.
        asm.jr(Some(Cond::NZ), &above);
        // equal: continue to next byte
    }
    // all three equal -> tiebreak on id (a.id < b.id -> above)
    asm.jr(None, &idtb);
    asm.label(&above);
    asm.i(Instr::Scf); // set carry = rank above
    asm.jr(None, &done);
    asm.label(&below);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    // clear carry: A xor A sets Z, clears carry.
    asm.jr(None, &done);
    asm.label(&idtb);
    // u16 compare a.id < b.id : compute a.id - b.id, carry iff a<b.
    a_from(asm, b_id);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, a_id);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_from(asm, b_id + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, a_id + 1);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    // carry set iff a.id < b.id -> rank above. Leave carry as-is.
    asm.label(&done);
}

/// swap heap[worst_idx] and heap[worst_idx-1] (both logit 3 B and id 2 B),
/// byte-wise through the A register.
fn heap_swap_up_body(asm: &mut ModelAsm, pg: PagedSampler) {
    // logit swap
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    // stage cur logit into cand_logit
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_logit + k);
    }
    // prev logit pointer
    prev_slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.worst_logit + k);
    }
    // write cur->prev
    prev_slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        a_from(asm, pg.cand_logit + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    // write prev->cur
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        a_from(asm, pg.worst_logit + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    // id swap (2 B), stage into cand_id / heap_scratch_id scratch
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_id + k);
    }
    prev_slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.heap_scratch_id + k);
    }
    prev_slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        a_from(asm, pg.cand_id + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    for k in 0..2u16 {
        a_from(asm, pg.heap_scratch_id + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
}

/// HL := base + stride * (`idx` - 1).
fn prev_slot_ptr(asm: &mut ModelAsm, base: u16, idx_addr: u16, stride: u8) {
    a_from(asm, idx_addr);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    match stride {
        2 => {
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
        }
        3 => {
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::B),
            });
        }
        _ => unreachable!("heap strides are 2 or 3"),
    }
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((base & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (base >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
}

/// `sample_paged`: finalize the running top-k heap and draw one token
/// (`S_SAMPLED_ADDR`). Byte-identical to
/// `decode::sample_topk_from_candidates` on the host's finalized heap.
///
/// The heap is insertion-sorted ascending (worst at 0), so selection order
/// (best first) is the reversed heap: candidate `j` = heap slot `count-1-j`.
/// For each candidate `j`, `d = logit_max - logit_j` (u24) with
/// `logit_max = heap_logit[count-1]`, weight = `smp_weight(d)`, and
/// `samp_ids[j]` (u16) / `samp_wts[j]` (u8) are filled. Then draw: `r =
/// rng_step()`, `threshold = (r * total) >> 16`, cumulative walk picks the
/// first candidate with `cum > threshold`. Uses SMP_* scratch (shared with the
/// single-page sampler; only one is emitted per ROM).
fn emit_sample_paged(asm: &mut ModelAsm, l: &StateWramLayout) {
    let pg = l.paged.expect("paged layout");
    asm.label("sample_paged");
    // logit_max := heap_logit[count-1]  -> SMP_M (raw i24, used for deficit)
    a_from(asm, pg.heap_count);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    a_to(asm, pg.worst_idx); // reuse worst_idx as the top-slot index
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, SMP_M + k);
    }
    // total := 0
    zero_mem(asm, SMP_TOT, 2);
    // j := 0 ; heap cursor slot := count-1 (descending)
    ld_r_imm(asm, Reg8::C, 0); // C = candidate index j
    asm.label("spg_fill");
    ld_rr(asm, Reg8::A, Reg8::C);
    a_from(asm, pg.heap_count);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jp(Some(Cond::Z), "spg_draw");
    // slot := count-1-j  -> worst_idx
    a_from(asm, pg.heap_count);
    asm.i(Instr::SubA {
        src: AluSrc8::Imm(1),
    });
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::C),
    });
    a_to(asm, pg.worst_idx);
    // samp_ids[j] := heap_id[slot]  (u16)
    slot_ptr(asm, pg.heap_id, pg.worst_idx, 2);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.cand_id);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, pg.cand_id + 1);
    // write samp_ids[j] = samp_ids + 2*j
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.samp_ids & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.samp_ids >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    a_from(asm, pg.cand_id);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    a_from(asm, pg.cand_id + 1);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    // d := SMP_M - heap_logit[slot]  (u24)  -> SMP_D
    slot_ptr(asm, pg.heap_logit, pg.worst_idx, 3);
    for k in 0..3u16 {
        asm.i(Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        });
        a_to(asm, pg.cand_logit + k);
    }
    mem_sub_into(asm, SMP_D, SMP_M, pg.cand_logit, 3);
    // save C across the smp_weight call
    asm.i(Instr::Push {
        src: Reg16Stack::BC,
    });
    asm.call("smp_weight"); // A = w
    asm.i(Instr::Pop {
        dst: Reg16Stack::BC,
    });
    ld_rr(asm, Reg8::E, Reg8::A); // E = w (survives; B/C used below carefully)
    // samp_wts[j] := w  (samp_wts + j)
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.samp_wts & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.samp_wts >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
    // total += w
    a_from(asm, SMP_TOT);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    a_to(asm, SMP_TOT);
    a_from(asm, SMP_TOT + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, SMP_TOT + 1);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    asm.jp(None, "spg_fill");

    // draw: r = rng_step(); threshold = (r * total) >> 16
    asm.label("spg_draw");
    asm.call("rng_step");
    a_from(asm, S_RNG_ADDR);
    ld_rr(asm, Reg8::C, Reg8::A);
    a_from(asm, S_RNG_ADDR + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_TOT);
    ld_rr(asm, Reg8::E, Reg8::A);
    a_from(asm, SMP_TOT + 1);
    ld_rr(asm, Reg8::D, Reg8::A);
    asm.call("mul16"); // MUL_R = r * total (u32)
    mem_copy(asm, SMP_THR, crate::asm_impl_model::MUL_R + 2, 2);
    zero_mem(asm, SMP_CUM, 2);
    ld_r_imm(asm, Reg8::C, 0); // C = candidate index
    asm.label("spg_walk");
    // cum += samp_wts[C]
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.samp_wts & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.samp_wts >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_CUM);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_to(asm, SMP_CUM);
    a_from(asm, SMP_CUM + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    a_to(asm, SMP_CUM + 1);
    // pick iff cum > threshold  (borrow on threshold - cum)
    a_from(asm, SMP_CUM);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_THR);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::B),
    });
    a_from(asm, SMP_CUM + 1);
    ld_rr(asm, Reg8::B, Reg8::A);
    a_from(asm, SMP_THR + 1);
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jr(Some(Cond::C), "spg_pick");
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    // stop when C == heap_count (defensive; threshold < total guarantees a hit)
    ld_rr(asm, Reg8::A, Reg8::C);
    a_from(asm, pg.heap_count);
    ld_rr(asm, Reg8::B, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::CpA {
        src: AluSrc8::Reg(Reg8::B),
    });
    asm.jp(Some(Cond::NZ), "spg_walk");
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::C),
    });
    asm.label("spg_pick");
    // S_SAMPLED(:S_SAMPLED_HI) := samp_ids[C] (u16). The wide-vocab subword
    // feedback needs the FULL id; the render/id_bytes table indexes it. The low
    // byte alone drives the SinglePage-compatible charset ring accessor.
    ld_rr(asm, Reg8::A, Reg8::C);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::AddA {
        src: AluSrc8::Imm((pg.samp_ids & 0xFF) as u8),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_r_imm(asm, Reg8::A, (pg.samp_ids >> 8) as u8);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    a_to(asm, S_SAMPLED_ADDR);
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
    a_to(asm, S_SAMPLED_HI_ADDR);
    asm.i(Instr::Ret { cond: None });
}

// ---------------------------------------------------------------------------
// bank plan + params blob
// ---------------------------------------------------------------------------

/// Per-row scale/decay tables, packed into one dedicated ROM bank (mapped
/// at [`CHUNK_ENTRY`] whenever an epilogue or the state update needs them).
pub(crate) struct ParamsBlob {
    pub(crate) bytes: Vec<u8>,
    pub(crate) state_in_scales: u16,
    pub(crate) state_out_scales: u16,
    pub(crate) decay: u16,
    /// (up scales, down scales) offsets per block.
    pub(crate) blocks: Vec<(u16, u16)>,
}

/// How a stateful ROM emits its matvec weights.
///
/// `V3` (default) emits each weight as straight-line `add`/`sub` machine code
/// (~6.6 B/weight), one matvec per bank chunk. `V2Dispatch` packs each weight
/// as a base-81 dispatch index (~0.25 B/weight, ~26x denser) walked by a
/// shared bank-0 handler, laying the packed streams contiguously across banks.
/// `TmacPacked` packs 4-trit tuples into `gray_order(3, 4)` table-lookup bytes
/// (~0.25 B/weight) evaluated against SRAM/WRAM LUTs (`P[0..=30] = $A100..$BF00`,
/// `P[31] = l.lut_lo_page`), preserving `$A000..$A0FF` and delivering ~3x faster
/// MoE FFN execution than `V2Dispatch` while staying bit-exact against the
/// canonical integer evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightLowering {
    /// Weights-as-code, straight-line add/sub (the deployable default).
    #[default]
    V3,
    /// Weights-as-data, threaded base-81 dispatch (dense; opt-in).
    V2Dispatch,
    /// Weights-as-data, Gray-order 4-trit T-MAC table lookup (fast MoE/dense).
    TmacPacked,
}

/// One V2/T-MAC matvec's placement in the packed weight banks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct V2MatvecPlacement {
    /// 9-bit start bank of this matvec's stream.
    pub(crate) start_bank: u16,
    /// Byte offset of the stream start within `start_bank` (0..BANK_BYTES).
    pub(crate) start_offset: u16,
    /// True when this matvec uses the wide (i24) accumulator path.
    pub(crate) wide: bool,
}

/// Per-block MoE router payloads carried by [`MoePlan`].
pub(crate) enum MoeRouterData {
    /// Legacy rank-2 MLP fixed-point router (`FixedRouter::param_bytes` per block).
    Rank2 { rank: usize, params: Vec<Vec<u8>> },
    /// Shared-table `ternary_norm` router (`E * (d_model / 4)` packed T-MAC
    /// stream bytes per block).
    TernaryNorm { streams: Vec<Vec<u8>> },
}

/// Per-block MoE dispatch plan (deploy step 4). Present only when the topology
/// is MoE (`n_experts > 1`). For a MoE model the packed stream enumeration is
/// `state_in`, then per block `for e in 0..n_experts { up_e, down_e }`, so the
/// linear `v2_placements` order is deterministic but the forward body dispatches
/// to `expert_placements[block][EXPERT_SEL]` at runtime instead of consuming the
/// linear stream. The dense (`Dense`/`n_experts == 1`) path never builds a
/// `MoePlan`, so it is byte-identical to the pre-MoE ROM.
pub(crate) struct MoePlan {
    /// ROM bank holding each block's self-contained router code + dispatch
    /// table + router weights/tables (entered at `CHUNK_ENTRY`).
    pub(crate) router_bank: Vec<usize>,
    /// ROM banks holding concatenated expert up/down scale tables (one or more
    /// banks per block; each expert's 14-byte dispatch entry stores its exact
    /// `scale_bank`).
    pub(crate) scale_bank: Vec<usize>,
    /// Per-block dispatch-table bytes (`n_experts * 14`), appended after the
    /// router code in each router bank at label `moe_disp`.
    pub(crate) disp_data: Vec<Vec<u8>>,
    /// Per-block router payload (rank-2 fixed tables or packed `ternary_norm`
    /// stream).
    pub(crate) router_data: MoeRouterData,
    /// Raw scale-table bank payloads (bank order matches `scale_bank`).
    pub(crate) scale_bank_data: Vec<Vec<u8>>,
    /// Assembled per-block router bank payloads (code + dispatch table + router
    /// weights/tables), built during planning so exact tail space is known.
    pub(crate) router_bank_bytes: Vec<Vec<u8>>,
    /// Router shape (uniform across blocks): n_experts, d_model.
    pub(crate) n_experts: usize,
    pub(crate) d_model: usize,
}

impl MoePlan {
    pub(crate) fn is_ternary_norm(&self) -> bool {
        matches!(self.router_data, MoeRouterData::TernaryNorm { .. })
    }
}

/// Weight-chunk plan and bank numbering shared by every stateful ROM
/// variant (one-token, multi-token, sampling, interactive shell).
pub(crate) struct StateRomPlan {
    pub(crate) lowering: WeightLowering,
    /// Wide-vocabulary head storage. Single-page and all legacy builders use
    /// `WramStreamed`; production subword builds opt into `SramFull`.
    pub(crate) paged_head_storage: PagedHeadStorage,
    pub(crate) layout: StateWramLayout,
    /// V3 weight code: one `Vec<u8>` chunk per bank, grouped per matvec. Empty
    /// under `V2Dispatch` and `TmacPacked`.
    pub(crate) per_matvec_chunks: Vec<Vec<Vec<u8>>>,
    /// V2 or T-MAC packed weight banks (each up to `BANK_BYTES`), laid
    /// contiguously. Empty under `V3`.
    pub(crate) v2_weight_banks: Vec<Vec<u8>>,
    /// V2 or T-MAC per-matvec placement, in forward-pass call order. Empty
    /// under `V3`.
    pub(crate) v2_placements: Vec<V2MatvecPlacement>,
    pub(crate) weight_chunk_count: usize,
    pub(crate) weight_code_bytes: usize,
    pub(crate) params: ParamsBlob,
    pub(crate) params_bank: usize,
    pub(crate) state_bank0: usize,
    /// Generated callable code chunks for `state_out` (one per ROM bank,
    /// entered at [`CHUNK_ENTRY`]).
    pub(crate) state_out_chunks: Vec<Vec<u8>>,
    /// True when the embedding records carry precomputed `norm0 + state_in` i16
    /// accumulators inside their power-of-two stride padding (`!dumps_enabled`
    /// and `3*d_model + 2*state_slots <= emb_stride`). When true, the `state_in`
    /// weight stream is omitted from the ROM and `emb_copy24` populates `l.acc`
    /// directly.
    pub(crate) precompute_state_in: bool,
    /// Compact variant of precompute_state_in with signed byte embeddings,
    /// scaled i32 deltas and one rounding marker per decay band.
    shift_bands: Option<[u8; 4]>,
    pub(crate) emb_bank0: usize,
    pub(crate) emb_stride: usize,
    pub(crate) emb_bank_count: usize,
    pub(crate) head_bank0: usize,
    /// (lane_lo, lane_hi) per head bank (used by SinglePage and WramStreamed).
    pub(crate) head_groups: Vec<(usize, usize)>,
    /// Number of streamed logit output-pages (`ceil(vocab / 85)` under Paged,
    /// else 1). Head banks are laid out as `n_logit_pages` sets, one per group,
    /// except under `SramFull` which uses [`Self::tmac_head`].
    pub(crate) n_logit_pages: usize,
    /// 4x2-bit Gray-order plane T-MAC head plan (`Some` iff `SramFull`).
    pub(crate) tmac_head: Option<TmacHeadPlan>,
    /// Prebuilt T-MAC head LUT-builder bank payload (`Some` iff `SramFull`).
    pub(crate) tmac_head_lut_bytes: Option<Vec<u8>>,
    /// Placed code-generated tied-head chunks for tiles `0..tmac.gen_tiles`.
    pub(crate) gen_head_chunks: Vec<Vec<TmacGenHeadChunk>>,
    /// MoE dispatch plan (`Some` only for a MoE topology, `n_experts > 1`).
    pub(crate) moe: Option<MoePlan>,
    /// Dedicated switchable ROM bank holding the unrolled `gray_order(3, 4)`
    /// FFN LUT builders (`Some` iff `lowering == WeightLowering::TmacPacked`).
    pub(crate) tmac_ffn_lut_bank: Option<usize>,
    /// Prebuilt T-MAC FFN LUT-builder bank payload (`Some` iff `TmacPacked`).
    pub(crate) tmac_ffn_lut_bytes: Option<Vec<u8>>,
    /// When `Some(bank)`, the fully-unrolled `isqrt48` numeric routine is
    /// relocated out of the bank-0 driver into this dedicated switchable bank
    /// (entered at [`CHUNK_ENTRY`]), and `norm24` reaches it via a
    /// bank-switch + `call CHUNK_ENTRY` instead of a bank-0 `call isqrt48`.
    /// Set by the bank-0-tight subword demo and by V2/T-MAC model ROMs. All
    /// other ROMs keep `None`, so their driver bytes and bank numbering remain
    /// unchanged.
    pub(crate) isqrt_bank: Option<usize>,
    /// Total banks including `extra_banks` appended after the head banks.
    pub(crate) bank_count: usize,
    /// When true, `chunk_run` calls a caller-emitted `anim_tick` routine once
    /// per weight chunk (SP is home between chunk calls). Only the interactive
    /// shell sets this and emits `anim_tick`; every other ROM leaves it false
    /// so `chunk_run` is byte-identical to the pre-animation emission.
    pub(crate) animate: bool,
    /// Split-head binary-key Hopfield memory backend (`Some` iff the model
    /// carries one): T-MAC stream placements plus the dedicated ROMX bank.
    pub(crate) hopfield: Option<hopfield::HopfieldRomPlan>,
}

impl StateRomPlan {
    /// True when the ROM uses cartridge SRAM (`$A100..$BFFF`) for either
    /// [`PagedHeadStorage::SramFull`] or [`WeightLowering::TmacPacked`].
    pub(crate) fn uses_sram(&self) -> bool {
        self.paged_head_storage == PagedHeadStorage::SramFull
            || self.lowering == WeightLowering::TmacPacked
    }

    /// The dedicated Hopfield ROMX bank, when the model carries a Hopfield
    /// memory.
    pub(crate) fn hopfield_bank(&self) -> Option<u16> {
        self.hopfield.as_ref().map(|h| h.bank as u16)
    }

    /// True when ROM0 places the 2 KiB quarter-square multiply tables at
    /// `QSQ_ROM0_BASE` (`$3800..$3FFF`) and uses `emit_mul16x8_qsq`.
    pub(crate) fn uses_qsq_rom0(&self) -> bool {
        self.uses_sram() && self.isqrt_bank.is_some()
    }

    /// Total ROM banks occupied by the head tables (and T-MAC LUT builder bank,
    /// when `SramFull`).
    pub(crate) fn head_bank_count(&self) -> usize {
        if let Some(tmac) = self.tmac_head {
            tmac.weight_bank_count() + 1
        } else {
            self.head_groups.len() * self.n_logit_pages
        }
    }

    /// Bank number of the first caller-owned `extra_banks` bank (the ones passed
    /// as `extra_bank_payloads` to [`assemble_state_rom`]), i.e. immediately
    /// after the weight/params/state/emb/head banks and any MoE router/scale,
    /// T-MAC FFN LUT, or relocated `isqrt48` banks. Mirrors the `extras_bank0`
    /// computation in `assemble_state_rom`.
    pub(crate) fn extras_bank0(&self) -> usize {
        let mut b = self.head_bank0 + self.head_bank_count();
        if let Some(moe) = &self.moe {
            b += moe.router_bank.len() + moe.scale_bank.len();
        }
        if self.tmac_ffn_lut_bank.is_some() {
            b += 1;
        }
        if self.isqrt_bank.is_some() {
            b += 1;
        }
        if self.hopfield.is_some() {
            b += 1;
        }
        b
    }
}

fn push_scales(bytes: &mut Vec<u8>, layer: &crate::model_ref::TernaryLayer) -> u16 {
    let off = bytes.len() as u16;
    for row in 0..layer.rows() {
        bytes.extend_from_slice(&layer.scale_raw(row).to_le_bytes());
    }
    off
}

/// Build the weight chunks/streams, params blob, and bank numbering: weight
/// banks 1..=W, the params bank, the state weight-table banks, the embedding
/// banks, the head banks, and finally `extra_banks` variant-owned banks. V3
/// keeps the exact pre-existing plan; V2 packs the base-81 dispatch streams
/// contiguously and numbers `ceil(total_stream_bytes / BANK_BYTES)` weight
/// banks.
pub(crate) fn plan_state_rom_with(
    model: &IntStateLoweredModel,
    layout: StateWramLayout,
    extra_banks: usize,
    lowering: WeightLowering,
    relocate_isqrt: bool,
) -> Result<StateRomPlan, ModelRomError> {
    plan_state_rom_with_paged_head_storage(
        model,
        layout,
        extra_banks,
        lowering,
        relocate_isqrt,
        PagedHeadStorage::WramStreamed,
    )
}

/// Plan a state ROM with an explicit wide-head storage contract. Keeping this
/// separate from [`WeightLowering`] matters: dense/MoE weight representation
/// and head-logit liveness are orthogonal choices.
pub(crate) fn plan_state_rom_with_paged_head_storage(
    model: &IntStateLoweredModel,
    layout: StateWramLayout,
    extra_banks: usize,
    lowering: WeightLowering,
    relocate_isqrt: bool,
    paged_head_storage: PagedHeadStorage,
) -> Result<StateRomPlan, ModelRomError> {
    let extra_lengths = vec![BANK_BYTES; extra_banks];
    plan_state_rom_with_extra_lengths(
        model,
        layout,
        &extra_lengths,
        lowering,
        relocate_isqrt,
        paged_head_storage,
    )
}

/// Like [`plan_state_rom_with_paged_head_storage`], but accepts the exact byte
/// length of each caller-owned `extra_banks` payload so the code-generated
/// tied-head packer can also utilize unused tails of caller banks (e.g., UI and
/// tokenizer banks) when filling the 512-bank cartridge budget.
pub(crate) fn plan_state_rom_with_extra_lengths(
    model: &IntStateLoweredModel,
    layout: StateWramLayout,
    extra_bank_lengths: &[usize],
    lowering: WeightLowering,
    relocate_isqrt: bool,
    paged_head_storage: PagedHeadStorage,
) -> Result<StateRomPlan, ModelRomError> {
    let extra_banks = extra_bank_lengths.len();
    let t = model.topology;
    let l = &layout;
    let has_hop = model.hopfield.is_some();
    if has_hop {
        hopfield::validate_device_support(model, l, lowering)?;
    }
    let mut hop_placements: Option<hopfield::HopfieldPlacements> = None;

    let tmac_geom = if paged_head_storage == PagedHeadStorage::SramFull {
        if t.logit_paging != crate::state_model_ref::LogitPaging::Paged {
            return Err(ModelRomError::UnsupportedTopology {
                detail: "SramFull head storage requires LogitPaging::Paged".to_string(),
            });
        }
        let logit_bytes =
            3usize
                .checked_mul(t.vocab)
                .ok_or_else(|| ModelRomError::UnsupportedTopology {
                    detail: "SramFull logit byte count overflow".to_string(),
                })?;
        if logit_bytes > SRAM_FULL_LOGITS_CAPACITY {
            return Err(ModelRomError::UnsupportedTopology {
                detail: format!(
                    "SramFull needs {logit_bytes} logit bytes after the 256-byte harness reservation; capacity is {SRAM_FULL_LOGITS_CAPACITY}"
                ),
            });
        }
        // Choose T-MAC tile width from remaining 8 KiB SRAM headroom above the
        // full-logit region:
        //   V <= 1280 (<= 0x0F00 B): 8 groups/tile at $B000..$BFFF (4 KiB LUTs)
        //   V <= 2304 (<= 0x1B00 B): 2 groups/tile at $BC00..$BFFF (1 KiB LUTs)
        let (groups_per_tile, lut_page0) = if logit_bytes <= 0x0F00 {
            (8usize, 0xB0u8)
        } else if logit_bytes <= 0x1B00 {
            (2usize, 0xBCu8)
        } else {
            return Err(ModelRomError::UnsupportedTopology {
                detail: format!(
                    "SramFull T-MAC LUTs need at least 1 KiB above {logit_bytes} logit bytes"
                ),
            });
        };
        let lanes_per_tile = 4 * groups_per_tile;
        let n_tiles = t.d_model.div_ceil(lanes_per_tile);
        let ids_per_bank = BANK_BYTES / (4 * groups_per_tile);
        let banks_per_tile = t.vocab.div_ceil(ids_per_bank);
        Some((
            groups_per_tile,
            lanes_per_tile,
            n_tiles,
            ids_per_bank,
            banks_per_tile,
            lut_page0,
        ))
    } else {
        None
    };

    // Embedding table: power-of-two stride >= 256 (single-page rows so the
    // in-bank address is just a page number). Decide precomputed `state_in`
    // here so we can omit the unused `state_in` weight stream/chunks.
    let emb_stride = (3 * t.d_model).next_power_of_two().max(256);
    if emb_stride > BANK_BYTES {
        return Err(ModelRomError::TableRowTooWide { stride: emb_stride });
    }
    let emb_rpb = BANK_BYTES / emb_stride;
    let emb_bank_count = t.vocab.div_ceil(emb_rpb);
    if emb_bank_count > 256 {
        return Err(ModelRomError::UnsupportedTopology {
            detail: format!(
                "embedding table needs {emb_bank_count} banks, but emb_copy24 supports at most 256"
            ),
        });
    }
    let precompute_state_in = !l.dumps_enabled && (3 * t.d_model + 2 * t.state_slots <= emb_stride);

    // All lowerings enumerate matvecs in the same forward-pass order:
    // optional state_in (when not precomputed in the embedding padding), then
    // (up, down) per block (or per expert under MoE).
    let mut per_matvec_chunks: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut v2_streams: Vec<(Vec<u8>, bool)> = Vec::new();
    let mut v2_weight_banks: Vec<Vec<u8>> = Vec::new();
    let mut v2_placements: Vec<V2MatvecPlacement> = Vec::new();
    match lowering {
        WeightLowering::V3 => {
            if t.is_moe() {
                return Err(ModelRomError::UnsupportedTopology {
                    detail: "MoE topology requires V2Dispatch or TmacPacked weight lowering"
                        .to_string(),
                });
            }
            if !precompute_state_in {
                per_matvec_chunks.push(build_matvec_chunks_at(&model.state_in, l.act, l.acc)?);
            }
            for (up, down) in &model.blocks {
                per_matvec_chunks.push(build_matvec_chunks_at(up, l.act, l.acc)?);
                match model.down_width {
                    AccWidth::I16 => {
                        per_matvec_chunks.push(build_matvec_chunks_at(down, l.act, l.acc)?);
                    }
                    AccWidth::I24 => {
                        per_matvec_chunks.push(build_matvec_chunks_wide(
                            &down.layer,
                            l.act,
                            l.acc,
                        )?);
                    }
                }
            }
        }
        WeightLowering::V2Dispatch => {
            if !precompute_state_in {
                v2_streams.push((build_matvec_stream_i16(&model.state_in)?, false));
            }
            if t.is_moe() {
                // MoE V2 enumeration: optional state_in, then per block `for e in
                // 0..n_experts { up_e, down_e }`. The existing packing loop
                // below feeds all experts' streams contiguously; only WHICH
                // streams feed it changes. `moe_stream_index[block][e] =
                // (up_stream_idx, down_stream_idx)` maps back to placements.
                for block in &model.block_ffns {
                    let experts = match block {
                        crate::state_model_ref::LoweredBlockFfn::Moe { experts, .. } => experts,
                        crate::state_model_ref::LoweredBlockFfn::Dense { .. } => {
                            // A MoE topology must lower to all-MoE blocks
                            // (validated at lowering); defensive only.
                            return Err(ModelRomError::UnsupportedTopology {
                                detail: "MoE topology has a Dense lowered block".to_string(),
                            });
                        }
                    };
                    for (up, down) in experts {
                        v2_streams.push((build_matvec_stream_i16(up)?, false));
                        match model.down_width {
                            AccWidth::I16 => {
                                v2_streams.push((build_matvec_stream_i16(down)?, false));
                            }
                            AccWidth::I24 => {
                                v2_streams.push((build_matvec_stream_wide(&down.layer)?, true));
                            }
                        }
                    }
                }
            } else {
                for (up, down) in &model.blocks {
                    v2_streams.push((build_matvec_stream_i16(up)?, false));
                    match model.down_width {
                        AccWidth::I16 => {
                            v2_streams.push((build_matvec_stream_i16(down)?, false));
                        }
                        AccWidth::I24 => {
                            v2_streams.push((build_matvec_stream_wide(&down.layer)?, true));
                        }
                    }
                }
            }
            // Pack V2 streams contiguously into weight banks and record each
            // matvec's (start_bank, start_offset). Weight banks start at bank 1.
            v2_weight_banks.push(Vec::with_capacity(BANK_BYTES));
            for (stream, wide) in &v2_streams {
                let start_bank = 1 + v2_weight_banks.len() as u16 - 1;
                let start_offset = v2_weight_banks.last().unwrap().len() as u16;
                v2_placements.push(V2MatvecPlacement {
                    start_bank,
                    start_offset,
                    wide: *wide,
                });
                for &byte in stream {
                    if v2_weight_banks.last().unwrap().len() == BANK_BYTES {
                        v2_weight_banks.push(Vec::with_capacity(BANK_BYTES));
                    }
                    v2_weight_banks.last_mut().unwrap().push(byte);
                }
            }
            if v2_weight_banks.last().is_some_and(Vec::is_empty) {
                v2_weight_banks.pop();
            }
        }
        WeightLowering::TmacPacked => {
            if t.d_model == 0
                || !t.d_model.is_multiple_of(4)
                || t.d_model > 192
                || t.d_ff == 0
                || !t.d_ff.is_multiple_of(4)
            {
                return Err(ModelRomError::UnsupportedTopology {
                    detail: format!(
                        "TmacPacked requires 0 < d_model <= 192 (mult of 4) and d_ff > 0 (mult of 4), got d_model={} d_ff={}",
                        t.d_model, t.d_ff
                    ),
                });
            }
            let rank3 = gray_rank_base3_lut();
            let mut packer = TmacBankPacker::new();
            let wide_down = model.down_width == AccWidth::I24;
            if !precompute_state_in {
                v2_placements.push(pack_tmac_up_layer(
                    &mut packer,
                    &model.state_in.layer,
                    &rank3,
                ));
            }
            if t.is_moe() {
                for block in &model.block_ffns {
                    let experts = match block {
                        crate::state_model_ref::LoweredBlockFfn::Moe { experts, .. } => experts,
                        crate::state_model_ref::LoweredBlockFfn::Dense { .. } => {
                            return Err(ModelRomError::UnsupportedTopology {
                                detail: "MoE topology has a Dense lowered block".to_string(),
                            });
                        }
                    };
                    for (up, down) in experts {
                        v2_placements.push(pack_tmac_up_layer(&mut packer, &up.layer, &rank3));
                        v2_placements.push(pack_tmac_down_layer(
                            &mut packer,
                            &down.layer,
                            wide_down,
                            &rank3,
                        ));
                    }
                }
            } else {
                for (up, down) in &model.blocks {
                    v2_placements.push(pack_tmac_up_layer(&mut packer, &up.layer, &rank3));
                    v2_placements.push(pack_tmac_down_layer(
                        &mut packer,
                        &down.layer,
                        wide_down,
                        &rank3,
                    ));
                }
            }
            if let Some(h) = &model.hopfield {
                hop_placements = Some(hopfield::pack_hopfield_streams(
                    &mut packer,
                    h,
                    t.d_model,
                    &rank3,
                )?);
            }
            v2_weight_banks = packer.finish();
        }
    }

    // Generated code chunks for the ternary state out-projection (`state_out`).
    let state_out_chunks = build_state_out_chunks(&model.state_out, l.state, l.sacc)?;

    let weight_chunk_count: usize = match lowering {
        WeightLowering::V3 => per_matvec_chunks.iter().map(Vec::len).sum(),
        WeightLowering::V2Dispatch | WeightLowering::TmacPacked => v2_weight_banks.len(),
    };
    let weight_code_bytes: usize = match lowering {
        WeightLowering::V3 => per_matvec_chunks
            .iter()
            .flat_map(|chunks| chunks.iter().map(Vec::len))
            .sum::<usize>(),
        WeightLowering::V2Dispatch | WeightLowering::TmacPacked => {
            v2_weight_banks.iter().map(Vec::len).sum::<usize>()
        }
    };

    // Params blob (one bank).
    let mut bytes = Vec::new();
    let state_in_scales = push_scales(&mut bytes, &model.state_in.layer);
    let state_out_scales = push_scales(&mut bytes, &model.state_out);
    let decay = bytes.len() as u16;
    bytes.extend_from_slice(&model.decay_u8);
    // Dense `blocks` scale offsets: for a MoE model these hold expert 0's
    // scales (`model.blocks` is the dispatch-agnostic placeholder), never read
    // by the MoE forward body (which reads `moe.expert_scales` instead), but
    // kept populated so the params layout is uniform.
    let mut blocks = Vec::new();
    for (up, down) in &model.blocks {
        let up_off = push_scales(&mut bytes, &up.layer);
        let down_off = push_scales(&mut bytes, &down.layer);
        blocks.push((up_off, down_off));
    }

    if bytes.len() > BANK_BYTES {
        return Err(ModelRomError::ParamsBankOverflow { bytes: bytes.len() });
    }

    // MoE data banks: per block one ROUTER bank (router code + dispatch table +
    // router tables/stream) and one or more SCALE banks (concatenated expert
    // up/down scale tables, spilling to a second bank when >14 pairs at
    // d192/ff384). Each expert's 14-byte dispatch entry carries its own
    // `scale_bank`. The dense (`n_experts == 1`) path builds no MoE banks and
    // is byte-identical.
    struct MoeData {
        router_data: MoeRouterData,
        block_scale_banks: Vec<Vec<Vec<u8>>>,
        expert_scale_loc: Vec<Vec<(usize, u16, u16)>>,
    }
    let moe_data = if t.is_moe() {
        let rank3 = gray_rank_base3_lut();
        let mut rank2_params: Vec<Vec<u8>> = Vec::new();
        let mut rank2_rank = 0usize;
        let mut ternary_streams: Vec<Vec<u8>> = Vec::new();
        let mut saw_rank2 = false;
        let mut saw_ternary = false;
        let mut block_scale_banks: Vec<Vec<Vec<u8>>> = Vec::with_capacity(t.n_blocks);
        let mut expert_scale_loc: Vec<Vec<(usize, u16, u16)>> = Vec::with_capacity(t.n_blocks);

        for block in &model.block_ffns {
            let crate::state_model_ref::LoweredBlockFfn::Moe {
                experts, router, ..
            } = block
            else {
                return Err(ModelRomError::UnsupportedTopology {
                    detail: "MoE topology has a Dense lowered block".to_string(),
                });
            };
            match router {
                crate::state_model_ref::LoweredMoeRouter::Rank2 { fixed, .. } => {
                    saw_rank2 = true;
                    rank2_rank = fixed.rank();
                    let router_bytes = fixed.param_bytes();
                    if router_bytes.len() + t.n_experts * MOE_DISP_ENTRY > BANK_BYTES {
                        return Err(ModelRomError::ParamsBankOverflow {
                            bytes: router_bytes.len() + t.n_experts * MOE_DISP_ENTRY,
                        });
                    }
                    rank2_params.push(router_bytes);
                }
                crate::state_model_ref::LoweredMoeRouter::TernaryNorm(router) => {
                    if lowering != WeightLowering::TmacPacked {
                        return Err(ModelRomError::UnsupportedTopology {
                            detail: "ternary_norm MoE router requires TmacPacked weight lowering"
                                .to_string(),
                        });
                    }
                    saw_ternary = true;
                    let stream = pack_tmac_ternary_norm_router(
                        router.w_tern(),
                        router.n_experts(),
                        router.d_model(),
                        &rank3,
                    );
                    if stream.len() + t.n_experts * MOE_DISP_ENTRY > BANK_BYTES {
                        return Err(ModelRomError::ParamsBankOverflow {
                            bytes: stream.len() + t.n_experts * MOE_DISP_ENTRY,
                        });
                    }
                    ternary_streams.push(stream);
                }
            }
            let mut banks_for_block: Vec<Vec<u8>> = vec![Vec::new()];
            let mut per_expert = Vec::with_capacity(experts.len());
            for (up, down) in experts {
                let pair_bytes = 2 * (up.layer.rows() + down.layer.rows());
                if pair_bytes > BANK_BYTES {
                    return Err(ModelRomError::ParamsBankOverflow { bytes: pair_bytes });
                }
                if banks_for_block.last().unwrap().len() + pair_bytes > BANK_BYTES {
                    banks_for_block.push(Vec::new());
                }
                let local_bank = banks_for_block.len() - 1;
                let buf = banks_for_block.last_mut().unwrap();
                let up_off = push_scales(buf, &up.layer);
                let down_off = push_scales(buf, &down.layer);
                per_expert.push((local_bank, up_off, down_off));
            }
            block_scale_banks.push(banks_for_block);
            expert_scale_loc.push(per_expert);
        }
        if saw_rank2 && saw_ternary {
            return Err(ModelRomError::UnsupportedTopology {
                detail: "MoE blocks must use a uniform router kind across all blocks".to_string(),
            });
        }
        let router_data = if saw_ternary {
            MoeRouterData::TernaryNorm {
                streams: ternary_streams,
            }
        } else {
            MoeRouterData::Rank2 {
                rank: rank2_rank,
                params: rank2_params,
            }
        };
        Some(MoeData {
            router_data,
            block_scale_banks,
            expert_scale_loc,
        })
    } else {
        None
    };
    let params = ParamsBlob {
        bytes,
        state_in_scales,
        state_out_scales,
        decay,
        blocks,
    };

    // Head: 64 lane pages of 256 bytes per bank (SinglePage / WramStreamed).
    let head_groups: Vec<(usize, usize)> = (0..t.d_model)
        .step_by(64)
        .map(|lo| (lo, (lo + 64).min(t.d_model)))
        .collect();

    // Under Paged, each of the `n_logit_pages` output-pages gets its own set
    // of head banks (one per lane group) under WramStreamed, or folded from
    // full SRAM under SramFull. SinglePage keeps one head bank set (1).
    let n_logit_pages = match t.logit_paging {
        crate::state_model_ref::LogitPaging::SinglePage => 1,
        crate::state_model_ref::LogitPaging::Paged => t
            .vocab
            .div_ceil(crate::state_model_ref::LOGIT_PAGE_IDS)
            .max(1),
    };

    let params_bank = 1 + weight_chunk_count;
    let state_bank0 = params_bank + 1;
    let emb_bank0 = state_bank0 + state_out_chunks.len();
    let head_bank0 = emb_bank0 + emb_bank_count;

    // Prebuild the switchable LUT-builder bank payloads once so their exact
    // byte lengths are known for tail-space planning.
    let tmac_head_lut_bytes = if let Some((groups_per_tile, _, _, _, _, lut_page0)) = tmac_geom {
        Some(build_tmac_lut_bank(
            t.d_model,
            layout.act,
            groups_per_tile,
            lut_page0,
        )?)
    } else {
        None
    };
    let tmac_ffn_lut_bytes = if lowering == WeightLowering::TmacPacked {
        Some(build_tmac_ffn_lut_bank(
            t.d_model,
            layout.act,
            layout.lut_lo_page,
        )?)
    } else {
        None
    };
    // The Hopfield ROMX bank (ring/retrieval code + tables) depends only on the
    // model and the WRAM layout, never on bank numbering.
    let hop_bank_bytes = if has_hop {
        Some(hopfield::build_hopfield_bank(model, &layout)?)
    } else {
        None
    };

    // Measure MoE router bank lengths once (invariant to assigned bank numbers
    // since every dispatch entry has fixed width `MOE_DISP_ENTRY`).
    let moe_bank_count = moe_data.as_ref().map_or(0, |d| {
        t.n_blocks + d.block_scale_banks.iter().map(Vec::len).sum::<usize>()
    });
    let moe_router_lens: Vec<usize> = if let Some(d) = moe_data.as_ref() {
        let dummy_disp = vec![0u8; t.n_experts * MOE_DISP_ENTRY];
        let dummy_moe = MoePlan {
            router_bank: Vec::new(),
            scale_bank: Vec::new(),
            disp_data: Vec::new(),
            router_data: MoeRouterData::TernaryNorm {
                streams: Vec::new(),
            },
            scale_bank_data: Vec::new(),
            router_bank_bytes: Vec::new(),
            n_experts: t.n_experts,
            d_model: t.d_model,
        };
        let mut lens = Vec::with_capacity(t.n_blocks);
        for block in 0..t.n_blocks {
            let bytes = match &d.router_data {
                MoeRouterData::Rank2 { rank, params } => {
                    build_moe_router_bank(&layout, &dummy_moe, *rank, &dummy_disp, &params[block])?
                }
                MoeRouterData::TernaryNorm { streams } => build_moe_ternary_norm_router_bank(
                    &layout,
                    &dummy_moe,
                    &dummy_disp,
                    &streams[block],
                )?,
            };
            lens.push(bytes.len());
        }
        lens
    } else {
        Vec::new()
    };

    // Greedily upgrade as many leading 32-lane tied-head tiles (`0..gen_tiles`)
    // as fit into the 512-bank budget under `TmacPacked + SramFull`. Uses whole
    // free banks first and spills overflow rows into unused tails of already
    // allocated banks so tight topologies (such as 6×384/E27) fit multiple
    // generated head tiles cleanly within 512 banks.
    let (gen_tiles, gen_whole_banks, gen_head_chunks) = if lowering == WeightLowering::TmacPacked
        && let Some((groups_per_tile, _, n_tiles, _, banks_per_tile, _)) = tmac_geom
        && groups_per_tile == 8
    {
        let base_packed_head_banks = n_tiles * banks_per_tile + 1;
        let base_packed_total = head_bank0
            + base_packed_head_banks
            + moe_bank_count
            + usize::from(tmac_ffn_lut_bytes.is_some())
            + usize::from(relocate_isqrt)
            + usize::from(has_hop)
            + extra_banks;
        let head_lut_len = tmac_head_lut_bytes.as_ref().map_or(BANK_BYTES, Vec::len);
        let ffn_lut_len = tmac_ffn_lut_bytes.as_ref().map_or(BANK_BYTES, Vec::len);
        let last_v2_len = v2_weight_banks.last().map_or(BANK_BYTES, Vec::len);
        let last_v2_bank = v2_weight_banks.len(); // 1-based bank index
        let scale_lens: Vec<(usize, usize)> = if let Some(d) = moe_data.as_ref() {
            let mut out = Vec::new();
            let mut off = 0usize;
            for banks_for_block in &d.block_scale_banks {
                off += 1; // skip router bank
                for sdata in banks_for_block {
                    out.push((off, sdata.len()));
                    off += 1;
                }
            }
            out
        } else {
            Vec::new()
        };
        let router_offs: Vec<(usize, usize)> = if let Some(d) = moe_data.as_ref() {
            let mut out = Vec::with_capacity(t.n_blocks);
            let mut off = 0usize;
            for (block, banks_for_block) in d.block_scale_banks.iter().enumerate() {
                out.push((off, moe_router_lens[block]));
                off += 1 + banks_for_block.len();
            }
            out
        } else {
            Vec::new()
        };

        pack_tmac_gen_head_tiles(n_tiles, t.vocab, banks_per_tile, base_packed_total, |k| {
            let packed_head_banks_k = (n_tiles - k) * banks_per_tile;
            let lut_bank_k = head_bank0 + packed_head_banks_k;
            let moe_bank0_k = lut_bank_k + 1;
            let ffn_lut_bank_k = moe_bank0_k + moe_bank_count;
            let isqrt_bank_k = ffn_lut_bank_k + usize::from(tmac_ffn_lut_bytes.is_some());
            let extras_bank0_k = isqrt_bank_k + usize::from(relocate_isqrt) + usize::from(has_hop);

            let mut tails: Vec<(u16, u16, usize)> = Vec::new();
            let mut push_tail = |bank: usize, used: usize| {
                let free = BANK_BYTES.saturating_sub(used);
                if free >= GEN_HEAD_CHUNK_OVERHEAD + GEN_HEAD_ROW_BYTES {
                    tails.push((bank as u16, CHUNK_ENTRY + used as u16, free));
                }
            };
            if tmac_ffn_lut_bytes.is_some() {
                push_tail(ffn_lut_bank_k, ffn_lut_len);
            }
            for &(off, used) in &router_offs {
                push_tail(moe_bank0_k + off, used);
            }
            for (idx, &used) in extra_bank_lengths.iter().enumerate() {
                push_tail(extras_bank0_k + idx, used);
            }
            push_tail(lut_bank_k, head_lut_len);
            push_tail(params_bank, params.bytes.len());
            for &(off, used) in &scale_lens {
                push_tail(moe_bank0_k + off, used);
            }
            if !v2_weight_banks.is_empty() {
                push_tail(last_v2_bank, last_v2_len);
            }
            tails
        })
    } else {
        (0usize, 0usize, Vec::new())
    };

    let tmac_head = tmac_geom.map(
        |(groups_per_tile, lanes_per_tile, n_tiles, ids_per_bank, banks_per_tile, lut_page0)| {
            TmacHeadPlan {
                groups_per_tile,
                lanes_per_tile,
                n_tiles,
                gen_tiles,
                ids_per_bank,
                banks_per_tile,
                lut_page0,
                lut_bank: head_bank0 + (n_tiles - gen_tiles) * banks_per_tile,
            }
        },
    );
    let head_bank_count = if let Some(tmac) = tmac_head {
        tmac.weight_bank_count() + 1
    } else {
        head_groups.len() * n_logit_pages
    };
    // MoE data banks come after the head banks: per block a router bank then
    // that block's 1+ scale banks.
    let moe_bank0 = head_bank0 + head_bank_count;

    // Finalize the MoE plan: derive `expert_placements[block][e]` from the
    // linear `v2_placements` (optional stream 0 = state_in, then per block per
    // expert (up, down)), assign router/scale bank numbers, and assemble each
    // block's router bank payload once.
    let moe = if let Some(d) = moe_data {
        let n_experts = t.n_experts;
        let base_idx = usize::from(!precompute_state_in);
        let mut expert_placements =
            Vec::<Vec<(V2MatvecPlacement, V2MatvecPlacement)>>::with_capacity(t.n_blocks);
        for block in 0..t.n_blocks {
            let mut per_expert = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let up_idx = base_idx + (block * n_experts + e) * 2;
                let down_idx = up_idx + 1;
                per_expert.push((v2_placements[up_idx], v2_placements[down_idx]));
            }
            expert_placements.push(per_expert);
        }
        let mut router_bank = Vec::with_capacity(t.n_blocks);
        let mut scale_bank = Vec::new();
        let mut scale_bank_data = Vec::new();
        let mut block_scale_bank0 = Vec::with_capacity(t.n_blocks);
        let mut next_moe_bank = moe_bank0;
        for banks_for_block in d.block_scale_banks {
            router_bank.push(next_moe_bank);
            next_moe_bank += 1;
            block_scale_bank0.push(next_moe_bank);
            for sdata in banks_for_block {
                scale_bank.push(next_moe_bank);
                scale_bank_data.push(sdata);
                next_moe_bank += 1;
            }
        }
        // Per-block dispatch-table bytes (`MOE_DISP_ENTRY` = 14 bytes/expert):
        //   up_bank(2), up_addr(2), up_scale(2), down_bank(2), down_addr(2),
        //   down_scale(2), scale_bank(2)
        // Each expert carries its own `scale_bank` so multi-bank scale packing
        // (`E = 15..=28` at d192/ff384) maps the exact bank holding that
        // expert's scales without any per-block driver code.
        let mut disp_data = Vec::with_capacity(t.n_blocks);
        for ((placements, scale_loc), &sbank0) in expert_placements
            .iter()
            .zip(d.expert_scale_loc.iter())
            .zip(block_scale_bank0.iter())
        {
            let mut bytes = Vec::with_capacity(n_experts * MOE_DISP_ENTRY);
            for (&(up, down), &(local_bank, up_sc, down_sc)) in
                placements.iter().zip(scale_loc.iter())
            {
                let up_bc = CHUNK_ENTRY + up.start_offset;
                let down_bc = CHUNK_ENTRY + down.start_offset;
                let up_scale = CHUNK_ENTRY + up_sc;
                let down_scale = CHUNK_ENTRY + down_sc;
                let sbank = sbank0 + local_bank;
                bytes.extend_from_slice(&up.start_bank.to_le_bytes());
                bytes.extend_from_slice(&up_bc.to_le_bytes());
                bytes.extend_from_slice(&up_scale.to_le_bytes());
                bytes.extend_from_slice(&down.start_bank.to_le_bytes());
                bytes.extend_from_slice(&down_bc.to_le_bytes());
                bytes.extend_from_slice(&down_scale.to_le_bytes());
                bytes.extend_from_slice(&(sbank as u16).to_le_bytes());
            }
            disp_data.push(bytes);
        }
        let mut plan_moe = MoePlan {
            router_bank,
            scale_bank,
            disp_data,
            router_data: d.router_data,
            scale_bank_data,
            router_bank_bytes: Vec::with_capacity(t.n_blocks),
            n_experts,
            d_model: t.d_model,
        };
        let mut router_bank_bytes = Vec::with_capacity(t.n_blocks);
        for block in 0..t.n_blocks {
            let bytes = match &plan_moe.router_data {
                MoeRouterData::Rank2 { rank, params } => build_moe_router_bank(
                    &layout,
                    &plan_moe,
                    *rank,
                    &plan_moe.disp_data[block],
                    &params[block],
                )?,
                MoeRouterData::TernaryNorm { streams } => build_moe_ternary_norm_router_bank(
                    &layout,
                    &plan_moe,
                    &plan_moe.disp_data[block],
                    &streams[block],
                )?,
            };
            debug_assert_eq!(bytes.len(), moe_router_lens[block]);
            router_bank_bytes.push(bytes);
        }
        plan_moe.router_bank_bytes = router_bank_bytes;
        Some(plan_moe)
    } else {
        None
    };

    // Dedicated switchable bank for T-MAC FFN Gray LUT builders, right after
    // MoE data banks (and before relocated `isqrt48` and caller extras).
    let tmac_ffn_lut_bank = tmac_ffn_lut_bytes
        .as_ref()
        .map(|_| moe_bank0 + moe_bank_count);
    let post_tmac_bank0 = moe_bank0 + moe_bank_count + usize::from(tmac_ffn_lut_bank.is_some());
    // The relocated `isqrt48` blob gets one dedicated switchable bank right
    // after the MoE / T-MAC FFN LUT banks (and before caller `extra_banks`).
    let isqrt_bank = relocate_isqrt.then_some(post_tmac_bank0);
    // The Hopfield ROMX bank follows the relocated isqrt bank (and precedes
    // caller extras such as the shell UI/tokenizer/id-bytes banks).
    let hop_bank = post_tmac_bank0 + usize::from(relocate_isqrt);
    let post_moe_bank0 = post_tmac_bank0 + usize::from(relocate_isqrt) + usize::from(has_hop);
    let bank_count = post_moe_bank0 + extra_banks + gen_whole_banks;
    if bank_count > 512 {
        return Err(ModelRomError::TooManyBanks { banks: bank_count });
    }
    Ok(StateRomPlan {
        lowering,
        paged_head_storage,
        layout,
        per_matvec_chunks,
        v2_weight_banks,
        v2_placements,
        weight_chunk_count,
        weight_code_bytes,
        params,
        params_bank,
        state_bank0,
        state_out_chunks,
        precompute_state_in,
        shift_bands: if precompute_state_in && lowering == WeightLowering::TmacPacked {
            shift_bands(model, emb_stride)
        } else {
            None
        },
        emb_bank0,
        emb_stride,
        emb_bank_count,
        head_bank0,
        head_groups,
        n_logit_pages,
        tmac_head,
        tmac_head_lut_bytes,
        gen_head_chunks,
        moe,
        tmac_ffn_lut_bank,
        tmac_ffn_lut_bytes,
        isqrt_bank,
        bank_count,
        animate: false,
        hopfield: match (hop_placements, hop_bank_bytes, model.hopfield.as_ref()) {
            (Some(placements), Some(bank_bytes), Some(h)) => Some(hopfield::HopfieldRomPlan::new(
                h, hop_bank, bank_bytes, placements,
            )),
            (None, None, None) => None,
            _ => {
                return Err(ModelRomError::UnsupportedTopology {
                    detail: "Hopfield memory requires TmacPacked weight lowering".to_string(),
                });
            }
        },
    })
}

/// Greedily choose the maximum number of code-generated 32-lane tied-head tiles
/// `k in 0..=n_tiles` that fit within the 512-bank cartridge limit using whole
/// free banks first and unused bank tails as overflow.
fn pack_tmac_gen_head_tiles<F>(
    n_tiles: usize,
    vocab: usize,
    banks_per_tile: usize,
    base_packed_total: usize,
    tail_slots_for_k: F,
) -> (usize, usize, Vec<Vec<TmacGenHeadChunk>>)
where
    F: Fn(usize) -> Vec<(u16, u16, usize)>,
{
    #[derive(Clone, Copy)]
    struct TailSlot {
        bank: u16,
        cpu_start: u16,
        free_bytes: usize,
        cap_rows: usize,
    }
    let make_slot = |bank: u16, cpu_start: u16, free_bytes: usize| TailSlot {
        bank,
        cpu_start,
        free_bytes,
        cap_rows: free_bytes.saturating_sub(GEN_HEAD_CHUNK_OVERHEAD) / GEN_HEAD_ROW_BYTES,
    };

    let whole_per_tile = vocab.div_ceil(GEN_HEAD_MAX_ROWS_PER_BANK);
    for k in (1..=n_tiles).rev() {
        let base_banks_k = base_packed_total - k * banks_per_tile;
        if base_banks_k > 512 {
            continue;
        }
        let max_whole = 512 - base_banks_k;
        let gen_bank0 = base_banks_k;

        // Clean whole-bank fast path when every generated tile fits in
        // dedicated banks without sharing any existing bank tail.
        if whole_per_tile * k <= max_whole && whole_per_tile <= 255 {
            let mut whole_used = 0usize;
            let mut per_tile = Vec::with_capacity(k);
            for _ in 0..k {
                let mut chunks = Vec::with_capacity(whole_per_tile);
                let mut id_lo = 0usize;
                while id_lo < vocab {
                    let rows = (vocab - id_lo).min(GEN_HEAD_MAX_ROWS_PER_BANK);
                    chunks.push(TmacGenHeadChunk {
                        bank: (gen_bank0 + whole_used) as u16,
                        cpu_start: CHUNK_ENTRY,
                        id_lo: id_lo as u16,
                        rows: rows as u16,
                    });
                    whole_used += 1;
                    id_lo += rows;
                }
                per_tile.push(chunks);
            }
            return (k, whole_used, per_tile);
        }

        // Whole-banks-first + best-fit/largest-fit bank-tail overflow packer.
        let mut tails: Vec<TailSlot> = tail_slots_for_k(k)
            .into_iter()
            .map(|(b, addr, free)| make_slot(b, addr, free))
            .filter(|s| s.cap_rows > 0)
            .collect();
        let mut whole_used = 0usize;
        let mut per_tile = Vec::with_capacity(k);
        let mut fits = true;

        for _ in 0..k {
            let mut chunks = Vec::new();
            let mut id_lo = 0usize;
            let mut remaining = vocab;

            while remaining >= GEN_HEAD_MAX_ROWS_PER_BANK && whole_used < max_whole {
                chunks.push(TmacGenHeadChunk {
                    bank: (gen_bank0 + whole_used) as u16,
                    cpu_start: CHUNK_ENTRY,
                    id_lo: id_lo as u16,
                    rows: GEN_HEAD_MAX_ROWS_PER_BANK as u16,
                });
                whole_used += 1;
                id_lo += GEN_HEAD_MAX_ROWS_PER_BANK;
                remaining -= GEN_HEAD_MAX_ROWS_PER_BANK;
            }

            while remaining > 0 {
                let best_tail = if remaining < GEN_HEAD_MAX_ROWS_PER_BANK {
                    tails
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.cap_rows >= remaining)
                        .min_by_key(|(_, s)| s.cap_rows)
                        .map(|(i, _)| i)
                } else {
                    None
                }
                .or_else(|| {
                    tails
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.cap_rows > 0)
                        .max_by_key(|(_, s)| s.cap_rows)
                        .map(|(i, _)| i)
                });

                if let Some(idx) = best_tail {
                    let slot = &mut tails[idx];
                    let take = remaining.min(slot.cap_rows);
                    let used = GEN_HEAD_CHUNK_OVERHEAD + take * GEN_HEAD_ROW_BYTES;
                    chunks.push(TmacGenHeadChunk {
                        bank: slot.bank,
                        cpu_start: slot.cpu_start,
                        id_lo: id_lo as u16,
                        rows: take as u16,
                    });
                    slot.cpu_start += used as u16;
                    slot.free_bytes -= used;
                    slot.cap_rows = slot.free_bytes.saturating_sub(GEN_HEAD_CHUNK_OVERHEAD)
                        / GEN_HEAD_ROW_BYTES;
                    id_lo += take;
                    remaining -= take;
                } else if whole_used < max_whole {
                    let take = remaining.min(GEN_HEAD_MAX_ROWS_PER_BANK);
                    let bank = (gen_bank0 + whole_used) as u16;
                    let used = GEN_HEAD_CHUNK_OVERHEAD + take * GEN_HEAD_ROW_BYTES;
                    chunks.push(TmacGenHeadChunk {
                        bank,
                        cpu_start: CHUNK_ENTRY,
                        id_lo: id_lo as u16,
                        rows: take as u16,
                    });
                    let leftover = make_slot(bank, CHUNK_ENTRY + used as u16, BANK_BYTES - used);
                    if leftover.cap_rows > 0 {
                        tails.push(leftover);
                    }
                    whole_used += 1;
                    id_lo += take;
                    remaining -= take;
                } else {
                    fits = false;
                    break;
                }
            }

            if !fits || chunks.is_empty() || chunks.len() > 255 {
                fits = false;
                break;
            }
            per_tile.push(chunks);
        }

        if fits {
            return (k, whole_used, per_tile);
        }
    }

    (0, 0, Vec::new())
}

// ---------------------------------------------------------------------------
// top-level build
// ---------------------------------------------------------------------------

/// Emit the chunk-call run for one matvec: `n_chunks` consecutive banks
/// starting at `*next_bank`, dispatched through the shared `chunk_run`
/// loop routine ([`emit_chunk_run`]). The runs used to be unrolled at ~8
/// driver bytes per chunk; a real d192-scale checkpoint has hundreds of
/// chunks, which pushed the shell driver past the bank-0 window
/// ([`ModelRomError::DriverOverflowsBank0`]), so the loop form is the
/// scaling-correct emission (bd-pp43d).
/// Pocket Oracle compute checkpoint (emitted only when [`ModelAsm::ui_poll`]
/// is set by the interactive subword shell). The DMG timer runs free at
/// 16 Hz with IE = IME = 0, so the sticky `IF.2` request is polled here on the
/// ordinary call stack: `ldh a,[IF]; bit 2,a; call nz,ui_tick` (8 M-cycles on
/// a miss). `ui_tick` (ROM0) preserves BC/DE/HL, never touches ROM/RAM bank
/// registers, SP-relative data or model memory. With `save_af` the poll also
/// preserves A and flags (15 M-cycles on a miss).
pub(crate) fn emit_ui_poll(asm: &mut ModelAsm, save_af: bool) {
    if !asm.ui_poll {
        return;
    }
    let label = asm.fresh("ui_poll");
    asm.label(&label);
    if save_af {
        asm.i(Instr::Push {
            src: Reg16Stack::AF,
        });
    }
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(0x0F),
    });
    asm.i(Instr::Bit {
        bit: BitIndex::B2,
        target: CbTarget::Reg(Reg8::A),
    });
    asm.call_cond(Some(Cond::NZ), "ui_tick");
    if save_af {
        asm.i(Instr::Pop {
            dst: Reg16Stack::AF,
        });
    }
}

/// Pocket Oracle router telemetry: after block `block`'s router has
/// committed `EXPERT_SEL`, copy it into the shell's per-block expert array
/// and publish how many blocks have routed this pass. Reads model state only;
/// emits nothing unless [`ModelAsm::ui_poll`] is set on a shell layout.
fn emit_ui_router_telemetry(asm: &mut ModelAsm, plan: &StateRomPlan, block: usize) {
    if !asm.ui_poll || plan.moe.is_none() {
        return;
    }
    let Some(sh) = plan.layout.shell else {
        return;
    };
    if block >= UI_TEL_MAX_BLOCKS {
        return;
    }
    a_from(asm, S_EXPERT_SEL_ADDR);
    a_to(asm, sh.ui_tel_experts() + block as u16);
    ld_r_imm(asm, Reg8::A, (block + 1) as u8);
    a_to(asm, sh.ui_tel_routed());
}

fn emit_call_chunks(asm: &mut ModelAsm, n_chunks: usize, next_bank: &mut u16) {
    if n_chunks == 0 {
        return;
    }
    assert!(
        n_chunks <= 255,
        "one matvec's chunk run must fit the u8 loop counter (got {n_chunks})"
    );
    let bank = *next_bank;
    ld_r_imm(asm, Reg8::A, n_chunks as u8);
    a_to(asm, CHUNK_CNT);
    ld_r_imm(asm, Reg8::A, (bank & 0xFF) as u8);
    a_to(asm, CHUNK_BANK);
    ld_r_imm(asm, Reg8::A, (bank >> 8) as u8);
    a_to(asm, CHUNK_BANK + 1);
    asm.call("chunk_run");
    *next_bank += n_chunks as u16;
}

/// `chunk_run`: call [`CHUNK_ENTRY`] in [`CHUNK_CNT`] consecutive banks
/// starting at the 9-bit bank number in [`CHUNK_BANK`]. Both MBC5 bank
/// registers are rewritten every iteration; weight chunks clobber all
/// registers and repurpose SP, so the loop state lives in the fixed
/// scratch page the chunks never touch.
fn emit_chunk_run(asm: &mut ModelAsm, animate: bool) {
    let inc_a = |asm: &mut ModelAsm| {
        asm.i(Instr::Inc8 {
            dst: gbf_asm::isa::IncDec8Target::Reg(Reg8::A),
        });
    };
    asm.label("chunk_run");
    a_from(asm, CHUNK_BANK + 1);
    a_to(asm, MBC5_ROMB1);
    a_from(asm, CHUNK_BANK);
    a_to(asm, MBC5_ROMB0);
    asm.i(Instr::Call {
        cond: None,
        addr: CHUNK_ENTRY,
    });
    // The chunk restored SP before returning (call/ret), so between chunks SP is
    // home and every register is free (chunk_run reloads its loop state from
    // scratch WRAM). The shell uses this window to advance a per-chunk animation
    // tick; `anim_tick` writes only PPU registers (SCX/SCY/BGP), never VRAM, and
    // is emitted by the shell builder. No other ROM sets `animate`.
    if animate {
        asm.call("anim_tick");
    }
    emit_ui_poll(asm, false);
    // Advance the 9-bit bank number (lo wrap carries into the ROMB1 bit).
    a_from(asm, CHUNK_BANK);
    inc_a(asm);
    a_to(asm, CHUNK_BANK);
    asm.jr(Some(Cond::NZ), "chunk_run_nohi");
    a_from(asm, CHUNK_BANK + 1);
    inc_a(asm);
    a_to(asm, CHUNK_BANK + 1);
    asm.label("chunk_run_nohi");
    a_from(asm, CHUNK_CNT);
    asm.i(Instr::Dec8 {
        dst: gbf_asm::isa::IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, CHUNK_CNT);
    asm.jr(Some(Cond::NZ), "chunk_run");
    asm.i(Instr::Ret { cond: None });
}

// ---------------------------------------------------------------------------
// V2 dispatch: shared threaded-handler matvec routine
// ---------------------------------------------------------------------------
//
// A matvec's weights are a base-81 dispatch stream packed contiguously in the
// switchable-bank window (0x4000..0x8000). `matvec_v2`/`matvec_v2w` thread it,
// reproducing V3's per-row/segment accumulator `acc = bias + sum(+/- act)` mod
// 2^16 bit-for-bit and writing the SAME bytes to WRAM `l.acc` (design:
// docs/design/v2-dispatch-stateful.md). Register file during the walk:
//   DE = i16 accumulator     BC = stream pointer (0x4000..0x8000)
//   SP = activation pointer   HL/A = scratch (pop + dispatch + fetch)
//   CHUNK_BANK = 9-bit stream bank   SPSAVE = caller's return-address stack
//   WV2_OUT = output pointer   WV2_ACC = i24 wide-row accumulator
// Interrupts stay off for the whole ROM (the driver `di`s), as the V3 chunks
// already require, so SP-as-data is safe.

/// Emit one dense matvec's accumulation: V3 chunk-call run, V2 dispatch call,
/// or T-MAC packed call.
fn emit_state_matvec(
    asm: &mut ModelAsm,
    plan: &StateRomPlan,
    mv: &mut usize,
    chunk_iter: &mut std::slice::Iter<'_, Vec<Vec<u8>>>,
    next_bank: &mut u16,
    is_down: bool,
) {
    match plan.lowering {
        WeightLowering::V3 => {
            let chunks = chunk_iter.next().expect("matvec chunks exist");
            emit_call_chunks(asm, chunks.len(), next_bank);
        }
        WeightLowering::V2Dispatch => {
            emit_v2_matvec_call(asm, plan.v2_placements[*mv]);
        }
        WeightLowering::TmacPacked => {
            emit_tmac_load_placement(asm, plan.v2_placements[*mv]);
            asm.call(if is_down { "tmac_down" } else { "tmac_up" });
        }
    }
    *mv += 1;
}

/// Program the MBC5 bank + `CHUNK_BANK` + stream pointer for one V2 matvec and
/// call the shared handler routine.
fn emit_v2_matvec_call(asm: &mut ModelAsm, p: V2MatvecPlacement) {
    set_bank(asm, p.start_bank);
    ld_r_imm(asm, Reg8::A, (p.start_bank & 0xFF) as u8);
    a_to(asm, CHUNK_BANK);
    ld_r_imm(asm, Reg8::A, (p.start_bank >> 8) as u8);
    a_to(asm, CHUNK_BANK + 1);
    ld16(asm, Reg16Data::BC, CHUNK_ENTRY + p.start_offset);
    asm.call(if p.wide { "matvec_v2w" } else { "matvec_v2" });
}

/// Program `HRAM_TMAC_BANK` + MBC5 bank registers and load `HL` with the start
/// address of one T-MAC packed matvec.
fn emit_tmac_load_placement(asm: &mut ModelAsm, p: V2MatvecPlacement) {
    ld_r_imm(asm, Reg8::A, (p.start_bank & 0xFF) as u8);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_LO),
    });
    a_to(asm, MBC5_ROMB0);
    ld_r_imm(asm, Reg8::A, (p.start_bank >> 8) as u8);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_HI),
    });
    a_to(asm, MBC5_ROMB1);
    ld16(asm, Reg16Data::HL, CHUNK_ENTRY + p.start_offset);
}

/// Map `tmac_ffn_lut_bank` and call `tmac_build_up48` (`CHUNK_ENTRY + 3`),
/// building all `d_model / 4` Gray-order LUTs from `l.act` in SRAM + `l.lut_lo_page`.
fn emit_tmac_call_build_up48(asm: &mut ModelAsm, lut_bank: usize) {
    set_bank(asm, lut_bank as u16);
    asm.i(Instr::Call {
        cond: None,
        addr: CHUNK_ENTRY + 3,
    });
}

#[derive(Clone, Copy)]
enum TmacAccMode {
    Store16,
    Add16,
    Store24,
    Add24,
}

/// Emit one T-MAC tile row loop (`n_rows` rows, each `row_bytes` packed bytes).
///
/// Enters with `HL` pointing to the next packed byte in the current ROMX bank
/// (`HRAM_TMAC_BANK` already mapped). Before every row, checks if `HL` has room
/// for `row_bytes` in `$4000..$7FFF` (6 M-cycles on the 63/64 fast path) and
/// calls `tmac_next_bank` if not. Advances `HL` across all `n_rows` rows.
#[derive(Clone, Copy)]
enum TmacDotKind {
    Primary { g: usize, p31_hi: u8 },
    Suffix { suff: usize, p31_hi: u8 },
}

/// Row count of one T-MAC tile loop.
#[derive(Clone, Copy)]
enum TmacTileRows {
    /// Compile-time row count (every pre-Hopfield caller).
    Const(usize),
    /// Runtime row count in `1..=255`, read from this WRAM byte.
    Mem(u16),
}

fn emit_tmac_tile_loop(
    asm: &mut ModelAsm,
    out_base: u16,
    n_rows: usize,
    row_bytes: usize,
    dot: TmacDotKind,
    mode: TmacAccMode,
) {
    emit_tmac_tile_loop_rows(
        asm,
        out_base,
        TmacTileRows::Const(n_rows),
        row_bytes,
        dot,
        mode,
    );
}

/// Consume a whole even row through SP. For byte-sized tables A holds
/// the low sum and B counts carries starting at -g/2 (the bias in units
/// of 256). JR NC skips exactly one INC B, costing three cycles either
/// way. Wide tables retain the full two-byte accumulation.
fn emit_tmac_pop_dot(asm: &mut ModelAsm, dot: TmacDotKind) {
    let (g, p31_hi, split) = match dot {
        TmacDotKind::Primary { g, p31_hi } => (g, p31_hi, false),
        TmacDotKind::Suffix { suff, p31_hi } => (suff, p31_hi, true),
    };
    debug_assert!(g.is_multiple_of(2));
    asm.i(Instr::LdSpFromHl);
    let wide = asm.fresh("tmac_wide");
    let done = asm.fresh("tmac_dot_done");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_WIDE),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jp(Some(Cond::NZ), &wide);
    // A is already zero.
    ld_r_imm(asm, Reg8::B, 0u8.wrapping_sub((g / 2) as u8));
    emit_tmac_pop_groups(asm, g, p31_hi, split, true);
    ld_rr(asm, Reg8::C, Reg8::A);
    asm.jp(None, &done);
    asm.label(&wide);
    emit_tmac_pop_groups(asm, g, p31_hi, split, false);
    emit_tmac_unbias(asm, g);
    asm.label(&done);
}

fn emit_tmac_pop_groups(asm: &mut ModelAsm, g: usize, p31_hi: u8, split: bool, narrow: bool) {
    for idx in 0..g {
        // Split tables occupy two consecutive pages per group. On the
        // wide path H has already advanced to the high byte's page.
        if idx == 0 || (split && narrow) {
            ld_r_imm(asm, Reg8::H, 0xA1 + (2 * idx) as u8);
        } else if idx == 31 {
            ld_r_imm(asm, Reg8::H, p31_hi);
        } else {
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::H),
            });
        }
        if idx % 2 == 0 {
            asm.i(Instr::Pop {
                dst: Reg16Stack::DE,
            });
            ld_rr(asm, Reg8::L, Reg8::E);
        } else {
            ld_rr(asm, Reg8::L, Reg8::D);
        }
        if narrow {
            let skip = asm.fresh("tmac_no_carry");
            asm.i(Instr::AddA {
                src: AluSrc8::HlIndirect,
            });
            asm.jr(Some(Cond::NC), &skip);
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::B),
            });
            asm.label(&skip);
            continue;
        }
        if split {
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            if idx == 15 {
                ld_r_imm(asm, Reg8::H, p31_hi);
            } else {
                asm.i(Instr::Inc8 {
                    dst: IncDec8Target::Reg(Reg8::H),
                });
            }
        } else {
            // Even offsets 0..=160, so HLI never crosses a page.
            asm.i(Instr::LdAFromReg16Addr {
                src: Reg16Addr::Hli,
            });
        }
        if idx != 0 {
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
        }
        ld_rr(asm, Reg8::C, Reg8::A);
        if idx == 0 {
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::B });
        } else {
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
        }
    }
}

/// Leave the weight stream before a call, preserving its next address in HL.
fn emit_tmac_restore_stack(asm: &mut ModelAsm) {
    ld_rr(asm, Reg8::D, Reg8::H);
    ld_rr(asm, Reg8::E, Reg8::L);
    emit_load_hl_from(asm, SPSAVE);
    asm.i(Instr::LdSpFromHl);
    ld_rr(asm, Reg8::H, Reg8::D);
    ld_rr(asm, Reg8::L, Reg8::E);
}

fn emit_tmac_tile_loop_rows(
    asm: &mut ModelAsm,
    out_base: u16,
    rows: TmacTileRows,
    row_bytes: usize,
    dot: TmacDotKind,
    mode: TmacAccMode,
) {
    debug_assert!((1..=32).contains(&row_bytes));
    ld_r_imm(asm, Reg8::A, (out_base & 0xFF) as u8);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_LO),
    });
    ld_r_imm(asm, Reg8::A, (out_base >> 8) as u8);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_HI),
    });
    // Row counter = REM_HI full batches after a first batch of REM_LO rows.
    // The batch is 256 rows (the original 16-bit DJNZ) or, for the Pocket
    // Oracle shell, `TMAC_UI_BATCH_ROWS` rows so an ordinary-stack UI
    // checkpoint runs between batches with zero added per-row cost.
    let batch = if asm.ui_poll { TMAC_UI_BATCH_ROWS } else { 256 };
    match rows {
        TmacTileRows::Const(n_rows) => {
            debug_assert!(n_rows >= 1);
            ld_r_imm(asm, Reg8::A, (((n_rows - 1) % batch + 1) & 0xFF) as u8);
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
            });
            ld_r_imm(asm, Reg8::A, ((n_rows - 1) / batch) as u8);
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_HI),
            });
        }
        TmacTileRows::Mem(addr) if asm.ui_poll => {
            // rows in 1..=255: REM_LO = (rows-1) % 32 + 1, REM_HI = (rows-1) / 32.
            a_from(asm, addr);
            asm.i(Instr::Dec8 {
                dst: IncDec8Target::Reg(Reg8::A),
            });
            ld_rr(asm, Reg8::B, Reg8::A);
            asm.i(Instr::AndA {
                src: AluSrc8::Imm((TMAC_UI_BATCH_ROWS - 1) as u8),
            });
            asm.i(Instr::Inc8 {
                dst: IncDec8Target::Reg(Reg8::A),
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
            });
            ld_rr(asm, Reg8::A, Reg8::B);
            for _ in 0..TMAC_UI_BATCH_ROWS.trailing_zeros() {
                asm.i(Instr::Srl {
                    target: CbTarget::Reg(Reg8::A),
                });
            }
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_HI),
            });
        }
        TmacTileRows::Mem(addr) => {
            a_from(asm, addr);
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
            });
            asm.i(Instr::XorA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(HRAM_TMAC_REM_HI),
            });
        }
    }

    let row_loop = asm.fresh("tmac_row");
    let bank_ok = asm.fresh("tmac_bok");
    let bank_next = asm.fresh("tmac_bnxt");
    let tile_done = asm.fresh("tmac_tdone");

    // Amortize the stack switch over long rows. Short or odd rows use
    // byte loads so we never overread padding or the next bank. Interrupts
    // stay disabled. Restore SP before every call, UI poll and tile exit.
    let stream = row_bytes >= 16 && row_bytes.is_multiple_of(2);
    if stream {
        asm.i(Instr::LdDirectFromSp { addr: SPSAVE });
    }
    asm.label(&row_loop);
    // Whole-row bank-span guard: matches `TmacBankPacker::push_row`.
    if row_bytes == 1 {
        ld_rr(asm, Reg8::A, Reg8::H);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(0x80),
        });
        asm.jr(Some(Cond::NZ), &bank_ok);
        asm.call("tmac_next_bank");
        asm.label(&bank_ok);
    } else {
        let limit_lo = (257 - row_bytes) as u8;
        ld_rr(asm, Reg8::A, Reg8::H);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(0x7F),
        });
        asm.jr(Some(Cond::C), &bank_ok);
        asm.jr(Some(Cond::NZ), &bank_next);
        ld_rr(asm, Reg8::A, Reg8::L);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm(limit_lo),
        });
        asm.jr(Some(Cond::C), &bank_ok);
        asm.label(&bank_next);
        if stream {
            emit_load_hl_from(asm, SPSAVE);
            asm.i(Instr::LdSpFromHl);
        }
        asm.call("tmac_next_bank");
        asm.label(&bank_ok);
    }

    // Inlined dot body: eliminates 10 M-cycles (`call` + `ret`) per row.
    match dot {
        _ if stream => emit_tmac_pop_dot(asm, dot),
        TmacDotKind::Primary { g, p31_hi } => emit_tmac_primary_dot_body(asm, g, p31_hi),
        TmacDotKind::Suffix { suff, p31_hi } => emit_tmac_suffix_dot_body(asm, suff, p31_hi, true),
    }

    // Use HLI for the output. SP already holds the next stream address
    // on the paired path. Otherwise park the byte cursor in DE.
    if !stream {
        ld_rr(asm, Reg8::D, Reg8::H);
        ld_rr(asm, Reg8::E, Reg8::L);
    }
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_LO),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_HI),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    match mode {
        TmacAccMode::Store16 => {
            ld_rr(asm, Reg8::A, Reg8::C);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
            ld_rr(asm, Reg8::A, Reg8::B);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
        }
        TmacAccMode::Add16 => {
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            }); // HLI preserves Carry
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
        }
        TmacAccMode::Store24 => {
            ld_rr(asm, Reg8::A, Reg8::C);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
            ld_rr(asm, Reg8::A, Reg8::B);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
            // A still holds B; sign-extend B into byte 2 (0xFF if B < 0 else 0x00).
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::SbcA {
                src: AluSrc8::Reg(Reg8::A),
            });
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
        }
        TmacAccMode::Add24 => {
            let pos_sign = asm.fresh("tmac_pos");
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AddA {
                src: AluSrc8::Reg(Reg8::C),
            });
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            }); // preserves Carry
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AdcA {
                src: AluSrc8::Reg(Reg8::B),
            });
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            }); // preserves Carry
            // Byte 2: [hl] + (B < 0 ? 0xFF : 0x00) + Carry.
            asm.i(Instr::Ld8RegFromHl { dst: Reg8::A });
            asm.i(Instr::AdcA {
                src: AluSrc8::Imm(0),
            });
            asm.i(Instr::Bit {
                bit: BitIndex::B7,
                target: CbTarget::Reg(Reg8::B),
            });
            asm.jr(Some(Cond::Z), &pos_sign);
            asm.i(Instr::Dec8 {
                dst: IncDec8Target::Reg(Reg8::A),
            });
            asm.label(&pos_sign);
            asm.i(Instr::LdReg16AddrFromA {
                dst: Reg16Addr::Hli,
            });
        }
    }
    ld_rr(asm, Reg8::A, Reg8::L);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_LO),
    });
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_FFN_OUT_HI),
    });

    if stream {
        asm.i(Instr::LdHlFromSpPlus { off: 0 });
    } else {
        ld_rr(asm, Reg8::H, Reg8::D);
        ld_rr(asm, Reg8::L, Reg8::E);
    }

    // 16-bit remaining-row decrement.
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
    });
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
    });
    asm.jp(Some(Cond::NZ), &row_loop);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_REM_HI),
    });
    asm.i(Instr::OrA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.jr(Some(Cond::Z), &tile_done);
    asm.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_REM_HI),
    });
    if asm.ui_poll {
        // Pocket Oracle batch boundary: reload the next 32-row batch, then
        // one ordinary-stack checkpoint. Only `HL` (packed-weight cursor) is
        // live; `ui_tick` preserves it.
        ld_r_imm(asm, Reg8::A, TMAC_UI_BATCH_ROWS as u8);
        asm.i(Instr::LdHighDirectFromA {
            offset: HighDirectOffset::new(HRAM_TMAC_REM_LO),
        });
        if stream {
            emit_tmac_restore_stack(asm);
        }
        emit_ui_poll(asm, false);
    }
    asm.jp(None, &row_loop);
    asm.label(&tile_done);
    if stream {
        emit_tmac_restore_stack(asm);
    }
    emit_ui_poll(asm, true);
}

/// Emit the bank-0 [`WeightLowering::TmacPacked`] runtime routines:
/// `tmac_next_bank`, `tmac_remap_bank`, unrolled `tmac_dot_prim_{g}` /
/// `tmac_dot_suff_{suff}` inner loops, `tmac_up`, optional `tmac_state_in`,
/// and `tmac_down`.
fn emit_tmac_packed_routines(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let l = &plan.layout;
    let t = &l.topology;
    let lut_bank = plan
        .tmac_ffn_lut_bank
        .expect("TmacPacked plan carries tmac_ffn_lut_bank");
    let p31_hi = (l.lut_lo_page >> 8) as u8;
    let up_groups = t.d_model / 4;
    let up_prim = up_groups.min(32);
    let up_suff = up_groups.saturating_sub(32);
    let down_tiles = split_tmac_down_tiles(t.d_ff / 4);

    // --- tmac_next_bank: advance 9-bit HRAM_TMAC_BANK, remap MBC5, HL := 0x4000 ---
    asm.label("tmac_next_bank");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_LO),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_LO),
    });
    a_to(asm, MBC5_ROMB0);
    asm.jr(Some(Cond::NZ), "tmac_nb_nohi");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_HI),
    });
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    asm.i(Instr::LdHighDirectFromA {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_HI),
    });
    a_to(asm, MBC5_ROMB1);
    asm.label("tmac_nb_nohi");
    ld16(asm, Reg16Data::HL, CHUNK_ENTRY);
    asm.i(Instr::Ret { cond: None });

    // --- tmac_remap_bank: rewrite both MBC5_ROMB0 and MBC5_ROMB1 from HRAM ---
    asm.label("tmac_remap_bank");
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_LO),
    });
    a_to(asm, MBC5_ROMB0);
    asm.i(Instr::LdAFromHighDirect {
        offset: HighDirectOffset::new(HRAM_TMAC_BANK_HI),
    });
    a_to(asm, MBC5_ROMB1);
    asm.i(Instr::Ret { cond: None });

    // --- tmac_up: caller already built up48 LUTs, mapped weight bank, set HL ---
    asm.label("tmac_up");
    emit_tmac_tile_loop(
        asm,
        l.acc,
        t.d_ff,
        up_prim,
        TmacDotKind::Primary { g: up_prim, p31_hi },
        TmacAccMode::Store16,
    );
    if up_suff > 0 {
        emit_tmac_tile_loop(
            asm,
            l.acc,
            t.d_ff,
            up_suff,
            TmacDotKind::Suffix {
                suff: up_suff,
                p31_hi,
            },
            TmacAccMode::Add16,
        );
    }
    asm.i(Instr::Ret { cond: None });

    // --- tmac_state_in (only when state_in is not precomputed in emb padding) ---
    if !plan.precompute_state_in {
        asm.label("tmac_state_in");
        emit_tmac_tile_loop(
            asm,
            l.acc,
            t.state_slots,
            up_prim,
            TmacDotKind::Primary { g: up_prim, p31_hi },
            TmacAccMode::Store16,
        );
        if up_suff > 0 {
            emit_tmac_tile_loop(
                asm,
                l.acc,
                t.state_slots,
                up_suff,
                TmacDotKind::Suffix {
                    suff: up_suff,
                    p31_hi,
                },
                TmacAccMode::Add16,
            );
        }
        asm.i(Instr::Ret { cond: None });
    }

    // --- deduplicated inlined tile-loop helpers for `tmac_down` ---
    // Tile 0 uses Store{16,24}; tiles 1..N share one Add{16,24} helper per distinct
    // group width so ROM0 stays compact while eliminating inner call/ret overhead.
    let mut down_add_widths = std::collections::BTreeSet::new();
    for &g in down_tiles.iter().skip(1) {
        down_add_widths.insert(g);
    }
    let down_add_mode = match l.down_width {
        AccWidth::I16 => TmacAccMode::Add16,
        AccWidth::I24 => TmacAccMode::Add24,
    };
    for g in down_add_widths {
        asm.label(&format!("tmac_down_add_{g}"));
        emit_tmac_tile_loop(
            asm,
            l.acc,
            t.d_model,
            g,
            TmacDotKind::Primary { g, p31_hi },
            down_add_mode,
        );
        asm.i(Instr::Ret { cond: None });
    }

    // --- tmac_down: for each tile, build primary LUTs, remap weight bank, run rows ---
    asm.label("tmac_down");
    for (tile_idx, &g) in down_tiles.iter().enumerate() {
        asm.i(Instr::Push {
            src: Reg16Stack::HL,
        });
        set_bank(asm, lut_bank as u16);
        ld16(asm, Reg16Data::HL, l.act + (tile_idx * 128) as u16);
        ld_r_imm(asm, Reg8::A, g as u8);
        asm.i(Instr::Call {
            cond: None,
            addr: CHUNK_ENTRY,
        });
        asm.call("tmac_remap_bank");
        asm.i(Instr::Pop {
            dst: Reg16Stack::HL,
        });
        if tile_idx == 0 {
            let mode = match l.down_width {
                AccWidth::I16 => TmacAccMode::Store16,
                AccWidth::I24 => TmacAccMode::Store24,
            };
            emit_tmac_tile_loop(
                asm,
                l.acc,
                t.d_model,
                g,
                TmacDotKind::Primary { g, p31_hi },
                mode,
            );
        } else {
            asm.call(&format!("tmac_down_add_{g}"));
        }
    }
    asm.i(Instr::Ret { cond: None });
}

/// Inline "fetch next stream byte": `A = *BC`, advance `BC`, and cross to the
/// next 9-bit bank (reprogramming MBC5, resetting `BC = 0x4000`) when the
/// pointer reaches 0x8000. Clobbers `A`, `HL`; preserves `DE`; leaves the byte
/// in `A`. Inlined (never `call`ed) because `SP` is the activation buffer
/// during the walk.
fn emit_v2_fetch(asm: &mut ModelAsm) {
    asm.i(Instr::LdAFromReg16Addr { src: Reg16Addr::BC });
    asm.i(Instr::Inc16 { dst: Reg16Data::BC });
    ld_rr(asm, Reg8::L, Reg8::A); // stash byte
    ld_rr(asm, Reg8::A, Reg8::B);
    asm.i(Instr::CpA {
        src: AluSrc8::Imm(0x80),
    });
    let done = asm.fresh("v2fetch_done");
    asm.jr(Some(Cond::NZ), &done);
    // Cross bank: advance the 9-bit CHUNK_BANK (lo wrap carries into hi) and
    // reprogram MBC5 as we go. ROMB1 (hi bit) persists across bank switches, so
    // it only needs rewriting when the low byte wraps.
    a_from(asm, CHUNK_BANK);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, CHUNK_BANK);
    a_to(asm, MBC5_ROMB0); // A still holds the new low byte
    let nohi = asm.fresh("v2fetch_nohi");
    asm.jr(Some(Cond::NZ), &nohi);
    a_from(asm, CHUNK_BANK + 1);
    asm.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(Reg8::A),
    });
    a_to(asm, CHUNK_BANK + 1);
    a_to(asm, MBC5_ROMB1);
    asm.label(&nohi);
    ld16(asm, Reg16Data::BC, CHUNK_ENTRY); // reset pointer to 0x4000
    asm.label(&done);
    ld_rr(asm, Reg8::A, Reg8::L); // restore byte
}

/// `DE := next 2 stream bytes (LE)`.
fn emit_v2_bias_load(asm: &mut ModelAsm) {
    emit_v2_fetch(asm);
    ld_rr(asm, Reg8::E, Reg8::A);
    emit_v2_fetch(asm);
    ld_rr(asm, Reg8::D, Reg8::A);
}

/// `DE += reg` (unsigned byte, carry into D) — the branchless bake-off idiom.
fn emit_v2_add_de(asm: &mut ModelAsm, reg: Reg8) {
    ld_rr(asm, Reg8::A, reg);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(Reg8::E),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
}

/// `DE -= reg` (unsigned byte, borrow out of D). Computed from E directly so
/// no leading `ld a,reg` is needed: `a=e-reg`, then `d-=borrow`.
fn emit_v2_sub_de(asm: &mut ModelAsm, reg: Reg8) {
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::SubA {
        src: AluSrc8::Reg(reg),
    });
    ld_rr(asm, Reg8::E, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::SbcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::D, Reg8::A);
}

/// `HL := (ptr)` (2-byte LE WRAM pointer).
fn emit_load_hl_from(asm: &mut ModelAsm, ptr: u16) {
    a_from(asm, ptr);
    ld_rr(asm, Reg8::L, Reg8::A);
    a_from(asm, ptr + 1);
    ld_rr(asm, Reg8::H, Reg8::A);
}

/// `(ptr) := HL`.
fn emit_store_hl_to(asm: &mut ModelAsm, ptr: u16) {
    ld_rr(asm, Reg8::A, Reg8::L);
    a_to(asm, ptr);
    ld_rr(asm, Reg8::A, Reg8::H);
    a_to(asm, ptr + 1);
}

/// `SP := (SPSAVE); ret` — restore the caller's stack and return.
fn emit_v2_restore_sp_ret(asm: &mut ModelAsm) {
    emit_load_hl_from(asm, SPSAVE);
    asm.i(Instr::LdSpFromHl);
    asm.i(Instr::Ret { cond: None });
}

/// `WV2_ACC (i24) += sx24(DE)` — sign-extend the i16 segment partial and add
/// it byte-serially, exactly as `encode_row_wide` combines segments.
fn emit_v2_wide_combine(asm: &mut ModelAsm) {
    // L := 0x00/0xFF sign extension of D.
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.i(Instr::SbcA {
        src: AluSrc8::Reg(Reg8::A),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    // Byte-serial add with carry (LD does not disturb the carry flag).
    a_from(asm, WV2_ACC);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::E),
    });
    a_to(asm, WV2_ACC);
    a_from(asm, WV2_ACC + 1);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::D),
    });
    a_to(asm, WV2_ACC + 1);
    a_from(asm, WV2_ACC + 2);
    asm.i(Instr::AdcA {
        src: AluSrc8::Reg(Reg8::L),
    });
    a_to(asm, WV2_ACC + 2);
}

/// Emit the shared V2 dispatch matvec routine, its 81 direct pattern handlers,
/// five sentinel handlers, and the 86-entry handler table. Emitted once, in
/// bank 0, only when the plan's lowering is `V2Dispatch`.
///
/// The stream and table labels are symbolic pre-layout IR here; `ModelAsm`
/// resolves the table's label-address words during final ROM layout.
fn emit_matvec_v2(asm: &mut ModelAsm, l: &StateWramLayout) {
    let act = l.act;
    let acc = l.acc;

    // --- entry points -------------------------------------------------------
    // i16 entry: save caller SP, seed out pointer + first bias, SP := act.
    asm.label("matvec_v2");
    asm.i(Instr::LdDirectFromSp { addr: SPSAVE });
    ptr_init(asm, WV2_OUT, acc);
    emit_v2_bias_load(asm);
    ld16(asm, Reg16Data::SP, act);
    asm.jp(None, "v2_dispatch");

    // wide entry: same, plus zero the i24 row accumulator.
    asm.label("matvec_v2w");
    asm.i(Instr::LdDirectFromSp { addr: SPSAVE });
    ptr_init(asm, WV2_OUT, acc);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, WV2_ACC);
    a_to(asm, WV2_ACC + 1);
    a_to(asm, WV2_ACC + 2);
    emit_v2_bias_load(asm);
    ld16(asm, Reg16Data::SP, act);
    asm.jp(None, "v2_dispatch");

    // --- threaded dispatch -------------------------------------------------
    // Fetch one base-81/sentinel byte and jump through the 86-entry table.
    // Direct pattern handlers spend ROM bytes to remove the runtime LUT load,
    // four trit extracts, and their branches. Production DumpLevel::None plus
    // the relocated isqrt48 table leave enough bank-0 headroom for this faster
    // form; the old computed decoder was selected for a 120 s/token budget.
    asm.label("v2_dispatch");
    emit_v2_fetch(asm);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::A),
    });
    asm.ld16_label(Reg16Data::HL, "v2_table", 0);
    asm.i(Instr::AddA {
        src: AluSrc8::Reg(Reg8::L),
    });
    ld_rr(asm, Reg8::L, Reg8::A);
    ld_rr(asm, Reg8::A, Reg8::H);
    asm.i(Instr::AdcA {
        src: AluSrc8::Imm(0),
    });
    ld_rr(asm, Reg8::H, Reg8::A);
    asm.i(Instr::LdAFromReg16Addr {
        src: Reg16Addr::Hli,
    });
    asm.i(Instr::Ld8RegFromHl { dst: Reg8::H });
    ld_rr(asm, Reg8::L, Reg8::A);
    asm.i(Instr::JpHl);

    // --- base-81 pattern handlers (indices 0..80) --------------------------
    // Every handler consumes exactly four activations (two POPs), applies only
    // its nonzero trits to DE, then re-enters the threaded dispatcher.
    for index in 0..=80_u8 {
        asm.label(&format!("v2_h{index}"));
        let pattern = crate::spec::base81_pattern(index);
        for pair in 0..2 {
            asm.i(Instr::Pop {
                dst: Reg16Stack::HL,
            });
            for (offset, reg) in [(0, Reg8::L), (1, Reg8::H)] {
                match pattern[pair * 2 + offset] {
                    1 => emit_v2_add_de(asm, reg),
                    -1 => emit_v2_sub_de(asm, reg),
                    _ => {}
                }
            }
        }
        asm.jp(None, "v2_dispatch");
    }

    // --- i16 sentinels ------------------------------------------------------
    // ROW_END: store DE, advance out ptr by 2, re-seed bias + SP, keep going.
    asm.label("v2_row_end");
    emit_load_hl_from(asm, WV2_OUT);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    emit_store_hl_to(asm, WV2_OUT);
    ld16(asm, Reg16Data::SP, act);
    emit_v2_bias_load(asm);
    asm.jp(None, "v2_dispatch");

    // MATRIX_END: store the final DE, restore SP, return.
    asm.label("v2_matrix_end");
    emit_load_hl_from(asm, WV2_OUT);
    ld_rr(asm, Reg8::A, Reg8::E);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    ld_rr(asm, Reg8::A, Reg8::D);
    asm.i(Instr::LdReg16AddrFromA {
        dst: Reg16Addr::Hli,
    });
    emit_v2_restore_sp_ret(asm);

    // --- wide sentinels -----------------------------------------------------
    // SEG_MID: combine this segment, load the next segment bias, keep the SP
    // walking into the next column block (do NOT re-seed SP).
    asm.label("v2_seg_mid");
    emit_v2_wide_combine(asm);
    emit_v2_bias_load(asm);
    asm.jp(None, "v2_dispatch");

    // ROW_END_WIDE: combine, store the i24 accumulator, advance out ptr by 3,
    // zero the accumulator, re-seed SP + next-row bias.
    asm.label("v2_row_end_wide");
    emit_v2_wide_combine(asm);
    emit_v2_store_wacc(asm, true);
    asm.i(Instr::XorA {
        src: AluSrc8::Reg(Reg8::A),
    });
    a_to(asm, WV2_ACC);
    a_to(asm, WV2_ACC + 1);
    a_to(asm, WV2_ACC + 2);
    ld16(asm, Reg16Data::SP, act);
    emit_v2_bias_load(asm);
    asm.jp(None, "v2_dispatch");

    // MATRIX_END_WIDE: combine, store the final i24 accumulator, return.
    asm.label("v2_matrix_end_wide");
    emit_v2_wide_combine(asm);
    emit_v2_store_wacc(asm, false);
    emit_v2_restore_sp_ret(asm);

    // --- handler table (81 patterns + 5 sentinels, LE addresses) -----------
    asm.label("v2_table");
    for index in 0..=80_u8 {
        asm.word_label(&format!("v2_h{index}"));
    }
    asm.word_label("v2_row_end"); // 81 (BASE81_ROW_END)
    asm.word_label("v2_matrix_end"); // 82 (BASE81_MATRIX_END)
    asm.word_label("v2_seg_mid"); // 83 (V2_SEG_MID)
    asm.word_label("v2_row_end_wide"); // 84 (V2_ROW_END_WIDE)
    asm.word_label("v2_matrix_end_wide"); // 85 (V2_MATRIX_END_WIDE)
    // Table length pinned: 81 pattern indices + 5 sentinels.
    debug_assert_eq!(V2_TABLE_LEN, 86);
    let _ = (V2_SEG_MID, V2_ROW_END_WIDE, V2_MATRIX_END_WIDE);
}

/// Store `WV2_ACC` (3 bytes) through `WV2_OUT`; when `advance`, bump the out
/// pointer by 3 (row continues); otherwise leave it (final store).
fn emit_v2_store_wacc(asm: &mut ModelAsm, advance: bool) {
    emit_load_hl_from(asm, WV2_OUT);
    for k in 0..3u16 {
        a_from(asm, WV2_ACC + k);
        asm.i(Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        });
    }
    if advance {
        emit_store_hl_to(asm, WV2_OUT);
    }
}

/// Emit the callable `advance_state` subroutine: loads the embedding row for
/// `(S_INPUT_HI_ADDR:S_INPUT_ADDR)` into `l.x`, populates `l.acc` (either from
/// the precomputed embedding record tail or by running `norm24` + `state_in`),
/// and updates the recurrent state via `state_update`.
///
/// The full per-token forward calls `advance_state` first; multi-token prompt
/// warm loops on single-recurrence shells can call `advance_state` alone for
/// intermediate prompt tokens (`widx + 1 < token_len`) because nothing after
/// `state_update` modifies the carried state.
fn emit_advance_state(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let l = &plan.layout;
    let t = &l.topology;
    let params_bank = plan.params_bank as u16;
    asm.label("advance_state");
    a_from(asm, S_INPUT_ADDR);
    asm.call("emb_copy24");
    if !plan.precompute_state_in {
        asm.call("norm24");
        if l.dumps_enabled {
            emit_copy16(asm, l.act, l.dump_snorm, t.d_model);
        }
        match plan.lowering {
            WeightLowering::V3 => {
                let mut next_bank = 1u16;
                emit_call_chunks(asm, plan.per_matvec_chunks[0].len(), &mut next_bank);
            }
            WeightLowering::V2Dispatch => {
                emit_v2_matvec_call(asm, plan.v2_placements[0]);
            }
            WeightLowering::TmacPacked => {
                emit_tmac_call_build_up48(
                    asm,
                    plan.tmac_ffn_lut_bank
                        .expect("TmacPacked plan carries tmac_ffn_lut_bank"),
                );
                emit_tmac_load_placement(asm, plan.v2_placements[0]);
                asm.call("tmac_state_in");
            }
        }
        if l.dumps_enabled {
            emit_copy16(asm, l.acc, l.dump_inacc, 2 * t.state_slots);
        }
    }
    if plan.shift_bands.is_none() {
        set_bank(asm, params_bank);
    }
    asm.call("state_update");
    asm.i(Instr::Ret { cond: None });
}

/// Emit the per-token forward pass (embedding copy through `argmax_v`),
/// leaving the argmax at [`S_ARGMAX_ADDR`] and the i24 logits at
/// `layout.logits`. The caller owns the surrounding labels and any decode
/// epilogue (`sample_v`) or loop control.
/// Matvec/weight-chunk cursor threaded through the forward-pass emitters
/// (V3 chunk banks, V2/T-MAC linear placement index).
pub(crate) struct ForwardCursor<'a> {
    chunk_iter: std::slice::Iter<'a, Vec<Vec<u8>>>,
    next_bank: u16,
    mv: usize,
}

impl<'a> ForwardCursor<'a> {
    pub(crate) fn new(plan: &'a StateRomPlan) -> Self {
        Self {
            chunk_iter: plan.per_matvec_chunks.iter(),
            next_bank: 1,
            mv: 0,
        }
    }

    /// Cursor positioned at FFN block `block` of a `TmacPacked` plan (the only
    /// lowering whose placement index is a pure function of the block).
    pub(crate) fn at_tmac_block(plan: &'a StateRomPlan, block: usize) -> Self {
        debug_assert_eq!(plan.lowering, WeightLowering::TmacPacked);
        let base = usize::from(!plan.precompute_state_in);
        let per_block = if plan.moe.is_some() { 0 } else { 2 };
        Self {
            chunk_iter: plan.per_matvec_chunks.iter(),
            next_bank: 1,
            mv: base + per_block * block,
        }
    }
}

/// Emit the per-token forward pass (embedding copy through `argmax_v`),
/// leaving the argmax at [`S_ARGMAX_ADDR`] and the i24 logits at
/// `layout.logits`. The caller owns the surrounding labels and any decode
/// epilogue (`sample_v`) or loop control.
pub(crate) fn emit_state_forward_body(asm: &mut ModelAsm, plan: &StateRomPlan) {
    if plan.hopfield.is_some() {
        hopfield::emit_hopfield_forward_body(asm, plan);
        return;
    }
    let t = &plan.layout.topology;
    let mut cur = ForwardCursor::new(plan);
    emit_forward_state_stage(asm, plan, &mut cur);
    for block in 0..t.n_blocks {
        emit_forward_ffn_block(asm, plan, block, &mut cur);
        emit_forward_block_xdump(asm, plan, block);
    }
    emit_forward_final_head(asm, plan);
}

/// State stage: `advance_state`, generated `state_out` chunks, `state_out_ep`.
pub(crate) fn emit_forward_state_stage(
    asm: &mut ModelAsm,
    plan: &StateRomPlan,
    cur: &mut ForwardCursor<'_>,
) {
    let params_bank = plan.params_bank as u16;
    let chunk_iter = &mut cur.chunk_iter;
    let next_bank = &mut cur.next_bank;
    let mv = &mut cur.mv;
    // --- state stage ---
    asm.call("advance_state");
    emit_ui_poll(asm, true);
    if !plan.precompute_state_in {
        // `advance_state` consumed matvec 0 (`state_in`). Advance our cursor so
        // FFN block 0 dispatches the first FFN matrix.
        if plan.lowering == WeightLowering::V3 {
            let state_in_chunks = chunk_iter.next().expect("state_in chunks exist");
            *next_bank += state_in_chunks.len() as u16;
        }
        *mv += 1;
    }
    // Generated state out-projection chunks -> l.sacc, then epilogue.
    let mut state_out_bank = plan.state_bank0 as u16;
    emit_call_chunks(asm, plan.state_out_chunks.len(), &mut state_out_bank);
    set_bank(asm, params_bank);
    asm.call("state_out_ep");
    emit_ui_poll(asm, true);
}

/// One FFN block (norm, router, up, GELU epilogue, down, down epilogue),
/// ending with the updated residual in `l.x`. The per-block residual dump is
/// emitted separately by [`emit_forward_block_xdump`].
pub(crate) fn emit_forward_ffn_block(
    asm: &mut ModelAsm,
    plan: &StateRomPlan,
    block: usize,
    cur: &mut ForwardCursor<'_>,
) {
    let l = &plan.layout;
    let t = &l.topology;
    let params_bank = plan.params_bank as u16;
    let scales_at = |off: u16| CHUNK_ENTRY + off;
    let chunk_iter = &mut cur.chunk_iter;
    let next_bank = &mut cur.next_bank;
    let mv = &mut cur.mv;
    if let Some(moe) = &plan.moe
        && moe.is_ternary_norm()
    {
        // Shared-table `ternary_norm` MoE: run `norm24` ONCE, build all 48
        // Gray-order LUTs ONCE in SRAM + P[31], run the router on those
        // exact tables (picking EXPERT_SEL and caching RT_DISP without
        // mutating any LUT byte), then immediately run `moe_up` on the
        // exact same tables.
        asm.call("norm24");
        emit_ui_poll(asm, true);
        if block == 0 && l.dumps_enabled {
            emit_copy16(asm, l.act, l.dump_norm0, t.d_model);
        }
        emit_tmac_call_build_up48(
            asm,
            plan.tmac_ffn_lut_bank
                .expect("ternary_norm requires TmacPacked LUT bank"),
        );
        emit_ui_poll(asm, true);
        set_bank(asm, moe.router_bank[block] as u16);
        asm.i(Instr::Call {
            cond: None,
            addr: CHUNK_ENTRY,
        });
        emit_ui_router_telemetry(asm, plan, block);
        asm.call("moe_up");
    } else {
        // Rank-2 MoE runs the fixed-point router on the RAW pre-norm
        // residual FIRST (reads l.x, writes EXPERT_SEL, caches RT_DISP),
        // then `norm24` and FFN up. Dense skips the router.
        if let Some(moe) = &plan.moe {
            set_bank(asm, moe.router_bank[block] as u16);
            asm.i(Instr::Call {
                cond: None,
                addr: CHUNK_ENTRY,
            });
        }
        emit_ui_router_telemetry(asm, plan, block);

        asm.call("norm24");
        emit_ui_poll(asm, true);
        if block == 0 && l.dumps_enabled {
            emit_copy16(asm, l.act, l.dump_norm0, t.d_model);
        }
        if let Some(lut_bank) = plan.tmac_ffn_lut_bank {
            emit_tmac_call_build_up48(asm, lut_bank);
        }
        if plan.moe.is_some() {
            asm.call("moe_up");
        } else {
            emit_state_matvec(asm, plan, mv, chunk_iter, next_bank, false);
        }
    }
    if block == 0 && l.dumps_enabled {
        emit_copy16(asm, l.acc, l.dump_upacc0, 2 * t.d_ff);
    }
    // The up epilogue reads scales via `DE` with its scale bank mapped and
    // the GELU LUT in bank 0. MoE: `moe_up` already mapped this expert's
    // scale bank and set `DE = up_scale`. Dense: map the params bank and
    // load `DE` here. NOTE: the block-0 `dump_upacc0` copy above clobbers
    // `DE`, so for MoE block 0 reload `DE = up_scale` after the dump.
    if plan.moe.is_none() {
        set_bank(asm, params_bank);
    }
    if plan.moe.is_none() {
        ld16(asm, Reg16Data::DE, scales_at(plan.params.blocks[block].0));
    } else if block == 0 && l.dumps_enabled {
        // Only the block-0 `dump_upacc0` copy clobbers `DE`; skip the reload
        // when that dump is skipped (production layout) since `moe_up` left
        // `DE = up_scale` intact.
        emit_load_de(asm, RT_DISP + 4);
    }
    emit_ui_poll(asm, true);
    asm.call("up_ep16");
    emit_ui_poll(asm, true);
    if block == 0 && l.dumps_enabled {
        emit_copy16(asm, l.act, l.dump_gelu0, t.d_ff);
    }
    if plan.moe.is_some() {
        // down matvec dispatched to the selected expert; `moe_down` also
        // maps this expert's scale bank + sets DE = down_scale.
        asm.call("moe_down");
    } else {
        emit_state_matvec(asm, plan, mv, chunk_iter, next_bank, true);
    }
    if block == 0 && l.dumps_enabled {
        emit_copy16(
            asm,
            l.acc,
            l.dump_downacc0,
            l.down_acc_row_bytes() * t.d_model,
        );
    }
    // MoE: `moe_down` mapped the scale bank + set `DE = down_scale`; only
    // block 0's `dump_downacc0` clobbers `DE`, so reload it there. When that
    // dump is skipped (production layout) `DE` survives from `moe_down`.
    if plan.moe.is_none() {
        set_bank(asm, params_bank);
        ld16(asm, Reg16Data::DE, scales_at(plan.params.blocks[block].1));
    } else if block == 0 && l.dumps_enabled {
        emit_load_de(asm, RT_DISP + 10);
    }
    emit_ui_poll(asm, true);
    match l.down_width {
        AccWidth::I16 => asm.call("down_ep24"),
        AccWidth::I24 => asm.call("down_ep24w"),
    }
    emit_ui_poll(asm, true);
}

/// Copy the post-block residual to its per-block dump slot (when allocated).
pub(crate) fn emit_forward_block_xdump(asm: &mut ModelAsm, plan: &StateRomPlan, block: usize) {
    let l = &plan.layout;
    let t = &l.topology;
    if let Some(xdump) = l.xdump {
        emit_copy16(
            asm,
            l.x,
            xdump + (3 * t.d_model * block) as u16,
            3 * t.d_model,
        );
    }
}

/// Final norm, tied head, and argmax / paged epilogue.
pub(crate) fn emit_forward_final_head(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let l = &plan.layout;
    let t = &l.topology;
    asm.call("norm24");
    emit_ui_poll(asm, true);
    if l.dumps_enabled {
        emit_copy16(asm, l.act, l.dump_qdump, t.d_model);
    }

    match t.logit_paging {
        crate::state_model_ref::LogitPaging::SinglePage => {
            // zero the i24 logits, then accumulate the head lane groups
            emit_zero16(asm, l.logits, (3 * t.vocab) as u16);
            for (g, _) in plan.head_groups.iter().enumerate() {
                set_bank(asm, (plan.head_bank0 + g) as u16);
                asm.call(&format!("head_grp_{g}"));
            }
            asm.call("argmax_v");
        }
        crate::state_model_ref::LogitPaging::Paged => {
            emit_state_paged_epilogue(asm, plan);
        }
    }
}

/// Emit the paged head/argmax epilogue. `WramStreamed` keeps the legacy
/// page-at-a-time construction. `SramFull` first materializes the lossless full
/// i24 vector with lane-outer loop order, then scans SRAM directly.
/// Both leave the final page resident at
/// [`StateWramLayout::logits`], the argmax at `paged.argmax16`, and the same
/// sorted heap ready for `sample_paged`.
fn emit_state_paged_epilogue(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let l = &plan.layout;
    let t = &l.topology;
    let pg = l.paged.expect("paged layout");
    let n_groups = plan.head_groups.len();
    // Seed the running top-1: best_logit := i24 minimum (raw -2^23 =
    // 0x00_00_80 LE), argmax16 := 0, heap_count := 0.
    ld_r_imm(asm, Reg8::A, 0x00);
    a_to(asm, pg.best_logit);
    a_to(asm, pg.best_logit + 1);
    ld_r_imm(asm, Reg8::A, 0x80);
    a_to(asm, pg.best_logit + 2);
    ld_r_imm(asm, Reg8::A, 0);
    a_to(asm, pg.argmax16);
    a_to(asm, pg.argmax16 + 1);
    a_to(asm, pg.heap_count);

    match plan.paged_head_storage {
        PagedHeadStorage::WramStreamed => {
            for page in 0..plan.n_logit_pages {
                let base_id = (page * crate::state_model_ref::LOGIT_PAGE_IDS) as u16;
                let page_len = ((page + 1) * crate::state_model_ref::LOGIT_PAGE_IDS)
                    .min(t.vocab)
                    .saturating_sub(page * crate::state_model_ref::LOGIT_PAGE_IDS);
                emit_paged_fold_metadata(asm, pg, page, page_len, base_id);
                // Zero this output-page, then accumulate its mapped head banks.
                emit_zero16(asm, l.logits, (3 * page_len) as u16);
                for (g, _) in plan.head_groups.iter().enumerate() {
                    let bank = plan.head_bank0 + page * n_groups + g;
                    set_bank(asm, bank as u16);
                    asm.call(&format!("head_grp_pg_{g}"));
                }
                asm.call("argmax_fold_pg");
                asm.call("heap_offer_pg");
            }
        }
        PagedHeadStorage::SramFull => {
            let tmac = plan
                .tmac_head
                .expect("SramFull plan carries a T-MAC head plan");
            // Initialize every 3-byte SRAM logit to C_off = -128 * sum(q).
            asm.call("tmac_init_logits");
            // For each tile, build its Gray-order SRAM LUTs once via the
            // switchable LUT-builder bank, then accumulate all output IDs:
            // - Leading tiles `0..tmac.gen_tiles` build interleaved 16-bit LE
            //   LUTs (`CHUNK_ENTRY + 3`) and execute straight-line code-generated
            //   chunks via `tmac_gen_tile_run`.
            // - Remaining tiles `tmac.gen_tiles..tmac.n_tiles` build split-plane
            //   LUTs (`CHUNK_ENTRY`) and scan packed 4x2-bit plane weight banks
            //   via `tmac_head_bank`.
            for tile in 0..tmac.n_tiles {
                set_bank(asm, tmac.lut_bank as u16);
                ld_r_imm(asm, Reg8::A, (tile * tmac.lanes_per_tile) as u8);
                if tile < tmac.gen_tiles {
                    asm.i(Instr::Call {
                        cond: None,
                        addr: CHUNK_ENTRY + 3,
                    });
                    let n_chunks = plan.gen_head_chunks[tile].len();
                    debug_assert!((1..=255).contains(&n_chunks));
                    asm.ld16_label(Reg16Data::HL, &format!("tmac_gen_tile_{tile}"), 0);
                    ld_r_imm(asm, Reg8::B, n_chunks as u8);
                    asm.call("tmac_gen_tile_run");
                } else {
                    asm.i(Instr::Call {
                        cond: None,
                        addr: CHUNK_ENTRY,
                    });
                    ld_r_imm(asm, Reg8::A, (SRAM_FULL_LOGITS_BASE & 0xFF) as u8);
                    asm.i(Instr::LdHighDirectFromA {
                        offset: HighDirectOffset::new(HRAM_TMAC_OUT_LO),
                    });
                    ld_r_imm(asm, Reg8::A, (SRAM_FULL_LOGITS_BASE >> 8) as u8);
                    asm.i(Instr::LdHighDirectFromA {
                        offset: HighDirectOffset::new(HRAM_TMAC_OUT_HI),
                    });
                    let packed_tile = tile - tmac.gen_tiles;
                    for b_idx in 0..tmac.banks_per_tile {
                        let id_lo = b_idx * tmac.ids_per_bank;
                        let rows = (t.vocab - id_lo).min(tmac.ids_per_bank);
                        let bank = plan.head_bank0 + packed_tile * tmac.banks_per_tile + b_idx;
                        set_bank(asm, bank as u16);
                        ld_r_imm(asm, Reg8::A, (rows & 0xFF) as u8);
                        asm.i(Instr::LdHighDirectFromA {
                            offset: HighDirectOffset::new(HRAM_TMAC_ROW_LO),
                        });
                        ld_r_imm(asm, Reg8::A, ((rows - 1) >> 8) as u8);
                        asm.i(Instr::LdHighDirectFromA {
                            offset: HighDirectOffset::new(HRAM_TMAC_ROW_HI),
                        });
                        asm.call("tmac_head_bank");
                    }
                }
            }
            asm.call("sram_topk");
            // Preserve the audit page and metadata at the token boundary.
            let page = plan.n_logit_pages - 1;
            let base_id = page * crate::state_model_ref::LOGIT_PAGE_IDS;
            let page_len = t.vocab - base_id;
            emit_paged_fold_metadata(asm, pg, page, page_len, base_id as u16);
            emit_copy16(
                asm,
                SRAM_FULL_LOGITS_BASE + 3 * base_id as u16,
                l.logits,
                3 * page_len,
            );
        }
    }
    // finalize + argmax id -> S_ARGMAX_ADDR low byte (charset feedback) and the
    // high byte -> S_SAMPLED_HI_ADDR (the wide-id feedback high byte, shared by
    // the argmax and sampler paths; only one epilogue runs per ROM).
    a_from(asm, pg.argmax16);
    a_to(asm, S_ARGMAX_ADDR);
    a_from(asm, pg.argmax16 + 1);
    a_to(asm, S_SAMPLED_HI_ADDR);
}

/// Set the page-local metadata consumed by the shared argmax/top-k fold.
fn emit_paged_fold_metadata(
    asm: &mut ModelAsm,
    pg: PagedSampler,
    page: usize,
    page_len: usize,
    base_id: u16,
) {
    ld_r_imm(asm, Reg8::A, page as u8);
    a_to(asm, pg.pg_idx);
    ld_r_imm(asm, Reg8::A, page_len as u8);
    a_to(asm, pg.pg_len);
    ld_r_imm(asm, Reg8::A, (base_id & 0xFF) as u8);
    a_to(asm, pg.pg_base);
    ld_r_imm(asm, Reg8::A, (base_id >> 8) as u8);
    a_to(asm, pg.pg_base + 1);
}

/// Emit every shared routine body plus the bank-0 data tables (GELU/y LUTs
/// and — when a sampler config is present — the exp2 LUT and the sampler
/// routines). Per-row scale/decay tables live in the params bank, not here.
pub(crate) fn emit_state_routines_and_tables(
    asm: &mut ModelAsm,
    model: &IntStateLoweredModel,
    plan: &StateRomPlan,
    sampler: Option<&crate::decode::SamplerConfig>,
) {
    let l = &plan.layout;
    let t = &l.topology;
    // `chunk_run` dispatches generated `state_out` chunks on every ROM and V3
    // matvec chunks under `WeightLowering::V3`.
    emit_chunk_run(asm, plan.animate);
    match plan.lowering {
        WeightLowering::V3 => {}
        WeightLowering::V2Dispatch => emit_matvec_v2(asm, l),
        WeightLowering::TmacPacked => emit_tmac_packed_routines(asm, plan),
    }
    emit_copy_bytes(asm);
    let emb_wide = t.logit_paging == crate::state_model_ref::LogitPaging::Paged;
    emit_emb_copy24(
        asm,
        l,
        plan.emb_bank0 as u16,
        plan.emb_stride,
        emb_wide,
        plan.precompute_state_in,
        plan.shift_bands.is_some(),
    );
    emit_advance_state(asm, plan);
    if plan.uses_qsq_rom0() {
        emit_mul16x8_qsq(asm);
    } else {
        emit_mul16x8(asm);
    }
    emit_mul16(asm);
    // `isqrt48` (~4.8 KiB fully unrolled) stays in bank 0 for every ROM except
    // bank-0-tight subword demos and Paged direct-V2 ROMs, which relocate it
    // into a dedicated switchable bank (`plan.isqrt_bank`). When
    // relocated it is emitted as a self-contained bank blob in
    // `assemble_state_rom`, NOT here, so the bank-0 driver never contains it.
    if plan.isqrt_bank.is_none() {
        emit_isqrt48(asm);
    }
    if !plan.uses_sram() {
        emit_udiv_norm5(asm);
    }
    // The 254-division twin matches the down-epilogue delta carrier: u16
    // quotient (canonical 65535 clamp) on the i16 path, exact u24 quotient
    // on the wide path (state-int-semantics.v2). Selecting one keeps the
    // arm-B (i16) driver byte-identical to the pre-v2 emission.
    match l.down_width {
        AccWidth::I16 => emit_udiv254(asm),
        AccWidth::I24 => emit_udiv254w(asm),
    }
    let odd = (t.d_model >> t.d_model.trailing_zeros()) as u16;
    if odd > 1 {
        emit_udiv16_odd(asm, odd);
    }
    emit_norm_quant24(asm, l, plan.isqrt_bank, plan.uses_sram());
    if let Some(bands) = plan.shift_bands {
        emit_shift_update(asm, l, bands);
    } else {
        emit_state_update(
            asm,
            l,
            CHUNK_ENTRY + plan.params.state_in_scales,
            CHUNK_ENTRY + plan.params.decay,
        );
    }
    emit_state_out_epilogue(asm, l, CHUNK_ENTRY + plan.params.state_out_scales);
    emit_resid_add24(asm);
    if plan.hopfield.is_some() {
        hopfield::emit_hopfield_rom0_routines(asm, plan);
    }
    if plan.moe.is_some() {
        // Bank-0 MoE dispatch routines only. The router routine + tables live
        // in the switchable router banks.
        emit_moe_bank0_routines(asm, plan.lowering);
    }
    emit_up_epilogue16(asm, l);
    match l.down_width {
        AccWidth::I16 => emit_down_epilogue24(asm, l),
        AccWidth::I24 => emit_down_epilogue24_wide(asm, l),
    }
    match t.logit_paging {
        crate::state_model_ref::LogitPaging::SinglePage => {
            for (g, &(lo, hi)) in plan.head_groups.iter().enumerate() {
                emit_head_group(asm, l, g, lo, hi);
            }
            emit_argmax(asm, l);
            if let Some(cfg) = sampler {
                emit_rng_step(asm);
                emit_smp_weight(asm, cfg.scale_q16());
                emit_sample_topk(asm, l, cfg.k());
            }
        }
        crate::state_model_ref::LogitPaging::Paged => {
            match plan.paged_head_storage {
                PagedHeadStorage::WramStreamed => {
                    for (g, &(lo, hi)) in plan.head_groups.iter().enumerate() {
                        emit_head_group_paged(asm, l, g, lo, hi);
                    }
                }
                PagedHeadStorage::SramFull => {
                    let tmac = plan
                        .tmac_head
                        .expect("SramFull plan carries a T-MAC head plan");
                    emit_tmac_init_logits(asm, l);
                    if tmac.gen_tiles < tmac.n_tiles {
                        emit_tmac_head_bank(asm, tmac);
                    }
                    if tmac.gen_tiles > 0 {
                        emit_tmac_gen_tile_run(asm);
                        for (tile, chunks) in plan.gen_head_chunks.iter().enumerate() {
                            asm.label(&format!("tmac_gen_tile_{tile}"));
                            let mut desc = Vec::with_capacity(chunks.len() * 4);
                            for ch in chunks {
                                desc.extend_from_slice(&ch.bank.to_le_bytes());
                                desc.extend_from_slice(&ch.cpu_start.to_le_bytes());
                            }
                            asm.bytes(desc);
                        }
                    }
                }
            }
            let heap_k = paged_heap_k(t, sampler);
            match plan.paged_head_storage {
                PagedHeadStorage::WramStreamed => {
                    emit_argmax_fold_pg(asm, l);
                    emit_heap_offer_pg(asm, l, heap_k);
                }
                PagedHeadStorage::SramFull => emit_sram_topk(asm, l, heap_k),
            }
            if let Some(cfg) = sampler {
                emit_rng_step(asm);
                emit_smp_weight(asm, cfg.scale_q16());
                emit_sample_paged(asm, l);
            }
        }
    }

    // bank-0 data: GELU LUT, y LUT, exp2 LUT
    asm.label("gelu_lut");
    asm.bytes(model.gelu_lut.to_vec());
    asm.label("y_lut");
    let mut y_bytes = Vec::with_capacity(model.y_resid_lut.len() * 2);
    for v in &model.y_resid_lut {
        y_bytes.extend_from_slice(&v.to_le_bytes());
    }
    asm.bytes(y_bytes);
    if sampler.is_some() {
        asm.label("exp_lut");
        asm.bytes(crate::decode::build_exp2_lut().to_vec());
    }

    // The MoE per-block expert dispatch tables are NOT bank-0 data: they are
    // prepended to each block's router bank (`MoePlan::router_bank_data`), read
    // by `moe_setup` while that router bank is mapped. This keeps the bank-0
    // driver small (the d192-scale driver is already near the 16 KiB budget).
}

pub(crate) struct BuiltStateRom {
    pub(crate) rom: Vec<u8>,
    pub(crate) rom_size: RomSize,
    pub(crate) bank_count: u16,
    pub(crate) driver_bytes: usize,
    pub(crate) weight_code_bytes: usize,
    pub(crate) weight_chunk_count: usize,
    pub(crate) table_bytes: usize,
    pub(crate) labels: BTreeMap<String, u16>,
}

/// Assemble the banked ROM image: bank-0 driver, weight chunk banks, the
/// params bank, the state/embedding/head table banks, and any
/// `extra_bank_payloads` (each placed at [`CHUNK_ENTRY`] in the banks after
/// the head banks). Returns the ROM bytes, size, and table byte count.
pub(crate) fn assemble_state_rom(
    title: &str,
    driver: Vec<u8>,
    plan: &StateRomPlan,
    model: &IntStateLoweredModel,
    extra_bank_payloads: &[Vec<u8>],
) -> Result<(Vec<u8>, RomSize, usize), ModelRomError> {
    let t = model.topology;
    // Embedding banks: i24 LE rows (plus precomputed i16 state_in accumulators
    // when `plan.precompute_state_in` fits inside the stride padding) padded
    // to the power-of-two stride.
    let emb_rpb = BANK_BYTES / plan.emb_stride;
    let mut emb_tables: Vec<Vec<u8>> = Vec::new();
    for bank_idx in 0..plan.emb_bank_count {
        let lo = bank_idx * emb_rpb;
        let hi = ((bank_idx + 1) * emb_rpb).min(t.vocab);
        let mut bank = Vec::with_capacity((hi - lo) * plan.emb_stride);
        for id in lo..hi {
            let before = bank.len();
            // The full `usize` id lookup (`emb_resid_row_at`) is REQUIRED: `id
            // as u8` would alias ids >= 256 (wide-vocab subword models) to rows
            // 0..255. SinglePage/charset (vocab <= 85) is unaffected (id < 256).
            let emb_row = model.emb_resid_row_at(id);
            let width = if plan.shift_bands.is_some() { 1 } else { 3 };
            for &v in emb_row {
                bank.extend_from_slice(&v.to_le_bytes()[..width]);
            }
            if plan.precompute_state_in {
                let mut dummy_stats = crate::model_ref::IntForwardStats::new();
                let q = crate::state_model_ref::int_norm_quant24(emb_row, &mut dummy_stats);
                let mut state_norm_act = vec![0u8; t.d_model];
                for (a, qv) in state_norm_act.iter_mut().zip(q.iter()) {
                    *a = (qv + 128) as u8;
                }
                let mut in_acc = vec![0i16; t.state_slots];
                crate::model_ref::int_matvec(
                    &model.state_in.layer,
                    &model.state_in.biases,
                    &state_norm_act,
                    &mut in_acc,
                    &mut dummy_stats,
                );
                for (slot, &acc) in in_acc.iter().enumerate() {
                    if plan.shift_bands.is_some() {
                        let delta =
                            i32::from(acc) * i32::from(model.state_in.layer.scale_raw(slot));
                        // Decayed carry is within ±STATE_CLAMP. Beyond twice
                        // that range the result always saturates to the same
                        // rail. Bound the delta so the signed add cannot wrap.
                        let limit = 2 * crate::state_model_ref::STATE_CLAMP;
                        bank.extend_from_slice(&delta.clamp(-limit, limit).to_le_bytes());
                    } else {
                        bank.extend_from_slice(&acc.to_le_bytes());
                    }
                }
            }
            bank.resize(before + plan.emb_stride, 0);
        }
        emb_tables.push(bank);
    }
    // Head banks:
    // - `SramFull` (`plan.tmac_head = Some(tmac)`): 4x2-bit Gray-order plane
    //   weights packed as tile -> bank (id slice) -> id -> plane 3..0 -> group,
    //   followed by one switchable bank holding the unrolled Gray LUT builder.
    // - `SinglePage` / `WramStreamed`: 64 lane pages of 256 bytes per bank in
    //   page-major order (page, group).
    const PAGE_IDS: usize = crate::state_model_ref::LOGIT_PAGE_IDS;
    let mut head_tables: Vec<Vec<u8>> = Vec::new();
    let mut gen_head_sections: Vec<(usize, u16, Vec<u8>)> = Vec::new();
    if let Some(tmac) = plan.tmac_head {
        let rank4 = gray_rank_base4_lut();
        if tmac.gen_tiles > 0 {
            let tpl = [
                build_tmac_gen_head_row_template(false)?,
                build_tmac_gen_head_row_template(true)?,
            ];
            for (tile, chunks) in plan.gen_head_chunks.iter().enumerate() {
                for ch in chunks {
                    let bytes = build_tmac_gen_head_chunk(
                        model,
                        tmac,
                        tile,
                        usize::from(ch.id_lo),
                        usize::from(ch.rows),
                        &rank4,
                        &tpl,
                    )?;
                    debug_assert!(
                        usize::from(ch.cpu_start) + bytes.len()
                            <= usize::from(CHUNK_ENTRY) + BANK_BYTES,
                        "generated head chunk bank={} start={:#06x} len={} overflows bank",
                        ch.bank,
                        ch.cpu_start,
                        bytes.len()
                    );
                    gen_head_sections.push((usize::from(ch.bank), ch.cpu_start, bytes));
                }
            }
        }
        for tile in tmac.gen_tiles..tmac.n_tiles {
            let tile_lane0 = tile * tmac.lanes_per_tile;
            for b_idx in 0..tmac.banks_per_tile {
                let id_lo = b_idx * tmac.ids_per_bank;
                let id_hi = ((b_idx + 1) * tmac.ids_per_bank).min(t.vocab);
                let mut bank = Vec::with_capacity((id_hi - id_lo) * 4 * tmac.groups_per_tile);
                for id in id_lo..id_hi {
                    let row = model.head_i8_row_at(id);
                    for plane in (0..4usize).rev() {
                        let shift = 2 * plane;
                        for g in 0..tmac.groups_per_tile {
                            let lane0 = tile_lane0 + 4 * g;
                            let mut key = 0usize;
                            for i in 0..4usize {
                                let lane = lane0 + i;
                                let digit = if lane < t.d_model {
                                    let u = (i16::from(row[lane]) + 128) as u8;
                                    usize::from((u >> shift) & 3)
                                } else {
                                    0
                                };
                                key |= digit << (2 * i);
                            }
                            bank.push(rank4[key]);
                        }
                    }
                }
                head_tables.push(bank);
            }
        }
        head_tables.push(
            plan.tmac_head_lut_bytes
                .clone()
                .expect("SramFull plan carries prebuilt head LUT bank"),
        );
        debug_assert_eq!(head_tables.len(), plan.head_bank_count());
    } else {
        for page in 0..plan.n_logit_pages {
            let id_lo = page * PAGE_IDS;
            let id_hi = ((page + 1) * PAGE_IDS).min(t.vocab);
            for &(lo, hi) in &plan.head_groups {
                let mut bank = vec![0u8; (hi - lo) * 256];
                for (p, lane) in (lo..hi).enumerate() {
                    for (local, global) in (id_lo..id_hi).enumerate() {
                        bank[p * 256 + local] = model.head_i8_row_at(global)[lane] as u8;
                    }
                }
                head_tables.push(bank);
            }
        }
    }
    let gen_head_bytes: usize = gen_head_sections.iter().map(|(_, _, b)| b.len()).sum();
    let table_bytes = plan.params.bytes.len()
        + plan.state_out_chunks.iter().map(Vec::len).sum::<usize>()
        + emb_tables.iter().map(Vec::len).sum::<usize>()
        + head_tables.iter().map(Vec::len).sum::<usize>()
        + gen_head_bytes;

    let rom_size = smallest_rom_size(plan.bank_count)?;
    let mut pairs: Vec<(EncodedSection, PlacedSection)> = Vec::new();
    let mut section_seq: u32 = 0;
    let mut push_section = |pairs: &mut Vec<(EncodedSection, PlacedSection)>,
                            bank: usize,
                            cpu_start: u16,
                            bytes: Vec<u8>| {
        let id = SectionId::new(0xB5A7_0000 + section_seq);
        section_seq += 1;
        let size = u16::try_from(bytes.len()).expect("sections fit one bank");
        let placed = PlacedSection {
            id,
            space: if bank == 0 {
                AddressSpace::Rom0
            } else {
                AddressSpace::RomX
            },
            bank: BankIndex::Rom(bank as u16),
            cpu_start,
            final_size: size,
            estimated_size: size,
            alignment_padding: BTreeMap::new(),
        };
        pairs.push((
            EncodedSection {
                id,
                bytes,
                item_spans: Vec::new(),
            },
            placed,
        ));
    };

    if plan.uses_qsq_rom0() {
        let driver_end = usize::from(ENTRY_POINT) + driver.len();
        if driver_end > usize::from(QSQ_ROM0_BASE) {
            return Err(ModelRomError::DriverOverflowsBank0 {
                bytes: driver.len(),
            });
        }
        push_section(&mut pairs, 0, ENTRY_POINT, driver);
        push_section(&mut pairs, 0, QSQ_ROM0_BASE, build_qsq_rom0_tables());
    } else {
        push_section(&mut pairs, 0, ENTRY_POINT, driver);
    }
    let mut bank = 1usize;
    match plan.lowering {
        WeightLowering::V3 => {
            for chunks in &plan.per_matvec_chunks {
                for chunk in chunks {
                    push_section(&mut pairs, bank, CHUNK_ENTRY, chunk.clone());
                    bank += 1;
                }
            }
        }
        WeightLowering::V2Dispatch | WeightLowering::TmacPacked => {
            for packed in &plan.v2_weight_banks {
                push_section(&mut pairs, bank, CHUNK_ENTRY, packed.clone());
                bank += 1;
            }
        }
    }
    debug_assert_eq!(bank, plan.params_bank);
    push_section(
        &mut pairs,
        plan.params_bank,
        CHUNK_ENTRY,
        plan.params.bytes.clone(),
    );
    for (i, chunk) in plan.state_out_chunks.iter().enumerate() {
        push_section(&mut pairs, plan.state_bank0 + i, CHUNK_ENTRY, chunk.clone());
    }
    for (i, table) in emb_tables.into_iter().enumerate() {
        push_section(&mut pairs, plan.emb_bank0 + i, CHUNK_ENTRY, table);
    }
    for (i, table) in head_tables.into_iter().enumerate() {
        push_section(&mut pairs, plan.head_bank0 + i, CHUNK_ENTRY, table);
    }
    let mut extras_bank0 = plan.head_bank0 + plan.head_bank_count();
    // MoE data banks: per block one router bank (self-contained router code +
    // dispatch table + router tables/stream) and 1+ scale banks.
    if let Some(moe) = &plan.moe {
        for block in 0..t.n_blocks {
            push_section(
                &mut pairs,
                moe.router_bank[block],
                CHUNK_ENTRY,
                moe.router_bank_bytes[block].clone(),
            );
        }
        for (&sbank, sdata) in moe.scale_bank.iter().zip(moe.scale_bank_data.iter()) {
            push_section(&mut pairs, sbank, CHUNK_ENTRY, sdata.clone());
        }
        extras_bank0 += moe.router_bank.len() + moe.scale_bank.len();
    }
    // Dedicated T-MAC FFN Gray LUT builder bank (only under TmacPacked).
    if let Some(lut_bank) = plan.tmac_ffn_lut_bank {
        debug_assert_eq!(
            lut_bank, extras_bank0,
            "T-MAC FFN LUT bank follows MoE banks"
        );
        push_section(
            &mut pairs,
            lut_bank,
            CHUNK_ENTRY,
            plan.tmac_ffn_lut_bytes
                .clone()
                .expect("TmacPacked plan carries prebuilt FFN LUT bank"),
        );
        extras_bank0 += 1;
    }
    // Relocated `isqrt48` blob: one dedicated bank after MoE + T-MAC FFN LUT
    // banks and before any caller-owned extra banks.
    if let Some(isqrt_bank) = plan.isqrt_bank {
        debug_assert_eq!(
            isqrt_bank, extras_bank0,
            "isqrt bank follows MoE/T-MAC banks"
        );
        let isqrt_bytes = build_isqrt_bank()?;
        debug_assert!(
            usize::from(CHUNK_ENTRY) + isqrt_bytes.len() <= usize::from(SQ2048_BANK_ADDR),
            "isqrt48 ({} B) must fit below SQ2048_BANK_ADDR",
            isqrt_bytes.len()
        );
        push_section(&mut pairs, isqrt_bank, CHUNK_ENTRY, isqrt_bytes);
        push_section(
            &mut pairs,
            isqrt_bank,
            SQ2048_BANK_ADDR,
            build_sq2048_table(),
        );
        extras_bank0 += 1;
    }
    if let Some(hop) = &plan.hopfield {
        debug_assert_eq!(hop.bank, extras_bank0, "Hopfield bank follows isqrt bank");
        push_section(&mut pairs, hop.bank, CHUNK_ENTRY, hop.bank_bytes.clone());
        extras_bank0 += 1;
    }
    for (k, payload) in extra_bank_payloads.iter().enumerate() {
        push_section(&mut pairs, extras_bank0 + k, CHUNK_ENTRY, payload.clone());
    }
    for (bank, cpu_start, bytes) in gen_head_sections {
        push_section(&mut pairs, bank, cpu_start, bytes);
    }

    let layout = LayoutPlan {
        sections: pairs.iter().map(|(_, placed)| placed.clone()).collect(),
        bank_count: rom_size.bank_count(),
        free_bytes_per_bank: BTreeMap::new(),
        reserved_ranges: Vec::new(),
    };
    let mut header = CartridgeHeader::new(title)?;
    header.rom_size = rom_size;
    if plan.uses_sram() {
        header.mbc_type = MbcType::Mbc5Ram;
        header.ram_size = RamSize::Kib8;
    }
    if plan.hopfield.is_some() {
        // The KV ring lives in SRAM banks 1 and 2 (`$0147..$0149 = 1A 08 03`).
        header.mbc_type = MbcType::Mbc5Ram;
        header.ram_size = RamSize::Kib32;
    }
    let rom = assemble_rom(&pairs, &layout, &header)?;
    Ok((rom, rom_size, table_bytes))
}

fn build_state_model_rom(
    model: &IntStateLoweredModel,
    loop_tokens: Option<u16>,
    sampler: Option<&crate::decode::SamplerConfig>,
    lowering: WeightLowering,
) -> Result<BuiltStateRom, ModelRomError> {
    build_state_model_rom_with_paged_head_storage(
        model,
        loop_tokens,
        sampler,
        lowering,
        PagedHeadStorage::WramStreamed,
    )
}

fn build_state_model_rom_with_paged_head_storage(
    model: &IntStateLoweredModel,
    loop_tokens: Option<u16>,
    sampler: Option<&crate::decode::SamplerConfig>,
    lowering: WeightLowering,
    paged_head_storage: PagedHeadStorage,
) -> Result<BuiltStateRom, ModelRomError> {
    let layout = StateWramLayout::plan_for_model(model, false)?;
    // Direct V2's 81 threaded handlers and TmacPacked's unrolled dot routines
    // relocate `isqrt48` (~4.8 KiB) to a switchable bank so bank 0 retains
    // generous headroom even on Paged/sampling/shell drivers; V3 retains its
    // original bank-0 placement.
    let relocate_isqrt = matches!(
        lowering,
        WeightLowering::V2Dispatch | WeightLowering::TmacPacked
    );
    let plan = plan_state_rom_with_paged_head_storage(
        model,
        layout,
        0,
        lowering,
        relocate_isqrt,
        paged_head_storage,
    )?;
    let l = &plan.layout;

    // Bank-0 driver.
    let mut asm = ModelAsm::new(ENTRY_POINT);
    asm.i(Instr::Di);
    ld16(&mut asm, Reg16Data::SP, S_STACK_TOP);
    emit_sram_init(&mut asm, plan.uses_sram());
    if loop_tokens.is_some() {
        asm.i(Instr::XorA {
            src: AluSrc8::Reg(Reg8::A),
        });
        a_to(&mut asm, S_TOKEN_IDX_ADDR);
        a_to(&mut asm, S_DONE_ADDR);
        // The seed id is poked as a u8 at S_INPUT_ADDR; zero its high byte so
        // the first (wide) embedding lookup indexes the seed row exactly.
        a_to(&mut asm, S_INPUT_HI_ADDR);
        // Zero the persistent state once (trained initial-state contract).
        emit_zero16(&mut asm, l.state, (4 * l.topology.state_slots) as u16);
        // ...and empty the Hopfield ring (O(1): only metadata is reset).
        hopfield::emit_ring_reset(&mut asm, l);
    }
    if sampler.is_some() {
        // Canonicalize the host-poked RNG seed: 0 -> 1 (decode contract).
        a_from(&mut asm, S_RNG_ADDR);
        ld_rr(&mut asm, Reg8::B, Reg8::A);
        a_from(&mut asm, S_RNG_ADDR + 1);
        asm.i(Instr::OrA {
            src: AluSrc8::Reg(Reg8::B),
        });
        asm.jr(Some(Cond::NZ), "rng_seed_ok");
        ld_r_imm(&mut asm, Reg8::A, 1);
        a_to(&mut asm, S_RNG_ADDR);
        asm.label("rng_seed_ok");
    }
    asm.label("token_start");
    emit_state_forward_body(&mut asm, &plan);
    let picked_addr = if sampler.is_some() {
        match model.topology.logit_paging {
            crate::state_model_ref::LogitPaging::SinglePage => asm.call("sample_v"),
            crate::state_model_ref::LogitPaging::Paged => asm.call("sample_paged"),
        }
        S_SAMPLED_ADDR
    } else {
        S_ARGMAX_ADDR
    };
    let wide_feedback = model.topology.logit_paging == crate::state_model_ref::LogitPaging::Paged;
    if let Some(n_tokens) = loop_tokens {
        a_from(&mut asm, S_TOKEN_IDX_ADDR);
        ld_rr(&mut asm, Reg8::L, Reg8::A);
        ld_r_imm(&mut asm, Reg8::H, (l.out >> 8) as u8);
        a_from(&mut asm, picked_addr);
        asm.i(Instr::Ld8HlFromReg { src: Reg8::A });
        a_to(&mut asm, S_INPUT_ADDR);
        if wide_feedback {
            // Wide-vocab subword feedback: carry the picked id's HIGH byte back
            // into S_INPUT_HI so the next embedding lookup indexes the full u16
            // id. The output ring stores the low byte (u8 accessor, host mirror
            // compares the full id via the wide host generator).
            a_from(&mut asm, S_SAMPLED_HI_ADDR);
            a_to(&mut asm, S_INPUT_HI_ADDR);
        }
        a_from(&mut asm, S_TOKEN_IDX_ADDR);
        asm.i(Instr::Inc8 {
            dst: IncDec8Target::Reg(Reg8::A),
        });
        a_to(&mut asm, S_TOKEN_IDX_ADDR);
        asm.i(Instr::CpA {
            src: AluSrc8::Imm((n_tokens & 0xFF) as u8),
        });
        asm.label("token_boundary");
        asm.jp(Some(Cond::NZ), "token_start");
    }
    ld_r_imm(&mut asm, Reg8::A, 1);
    a_to(&mut asm, S_DONE_ADDR);
    asm.label("token_end");
    asm.jr(None, "token_end");

    // routines + bank-0 tables
    emit_state_routines_and_tables(&mut asm, model, &plan, sampler);

    let (driver, labels) = asm.finish()?;
    let driver_bytes = driver.len();
    if usize::from(ENTRY_POINT) + driver_bytes > usize::from(CHUNK_ENTRY) {
        return Err(ModelRomError::DriverOverflowsBank0 {
            bytes: driver_bytes,
        });
    }

    let (rom, rom_size, table_bytes) = assemble_state_rom("GBFSTATE", driver, &plan, model, &[])?;

    Ok(BuiltStateRom {
        rom,
        rom_size,
        bank_count: plan.bank_count as u16,
        driver_bytes,
        weight_code_bytes: plan.weight_code_bytes,
        weight_chunk_count: plan.weight_chunk_count,
        table_bytes,
        labels,
    })
}

/// Assemble the complete stateful one-token ROM. The state vector is NOT
/// initialized by the ROM: the host pokes `layout.state` (and
/// [`S_INPUT_ADDR`]) before running, which lets the gate exercise nonzero
/// carried states.
pub fn build_state_one_token_rom(
    model: &IntStateLoweredModel,
) -> Result<StateOneTokenRom, ModelRomError> {
    build_state_one_token_rom_lowered(model, WeightLowering::V3)
}

/// [`build_state_one_token_rom`] with an explicit weight lowering. V3 is the
/// deployable default; `V2Dispatch` packs the base-81 dispatch streams and is
/// byte-exact against the same host evaluator.
pub fn build_state_one_token_rom_lowered(
    model: &IntStateLoweredModel,
    lowering: WeightLowering,
) -> Result<StateOneTokenRom, ModelRomError> {
    build_state_one_token_rom_debug(model, lowering).map(|(rom, _labels)| rom)
}

/// Build a one-token parity ROM with an explicit paged-head storage strategy.
/// Normal production APIs retain [`PagedHeadStorage::WramStreamed`]; this
/// surface exists for byte-parity/cycle gates and deliberate deployments.
pub fn build_state_one_token_rom_with_paged_head_storage(
    model: &IntStateLoweredModel,
    lowering: WeightLowering,
    paged_head_storage: PagedHeadStorage,
) -> Result<StateOneTokenRom, ModelRomError> {
    build_state_one_token_rom_debug_with_paged_head_storage(model, lowering, paged_head_storage)
        .map(|(rom, _labels)| rom)
}

/// Same as [`build_state_one_token_rom_lowered`] but also returns the resolved
/// label -> address map. Intended for cycle-profiling and disassembly tooling
/// that needs to attribute an executing PC to a named driver routine; the ROM
/// bytes are identical to the non-debug builder.
pub fn build_state_one_token_rom_debug(
    model: &IntStateLoweredModel,
    lowering: WeightLowering,
) -> Result<(StateOneTokenRom, BTreeMap<String, u16>), ModelRomError> {
    build_state_one_token_rom_debug_with_paged_head_storage(
        model,
        lowering,
        PagedHeadStorage::WramStreamed,
    )
}

/// Debug-label twin of [`build_state_one_token_rom_with_paged_head_storage`].
pub fn build_state_one_token_rom_debug_with_paged_head_storage(
    model: &IntStateLoweredModel,
    lowering: WeightLowering,
    paged_head_storage: PagedHeadStorage,
) -> Result<(StateOneTokenRom, BTreeMap<String, u16>), ModelRomError> {
    let layout = StateWramLayout::plan_for_model(model, false)?;
    let built = build_state_model_rom_with_paged_head_storage(
        model,
        None,
        None,
        lowering,
        paged_head_storage,
    )?;
    let labels = built.labels.clone();
    let rom = StateOneTokenRom {
        layout,
        token_start_pc: built.labels["token_start"],
        token_end_pc: built.labels["token_end"],
        rom: built.rom,
        rom_size: built.rom_size,
        bank_count: built.bank_count,
        driver_bytes: built.driver_bytes,
        weight_code_bytes: built.weight_code_bytes,
        weight_chunk_count: built.weight_chunk_count,
        table_bytes: built.table_bytes,
    };
    Ok((rom, labels))
}

/// Assemble the stateful multi-token generation ROM: zeroes the WRAM state
/// once (trained initial-state contract), then generates `n_tokens` steps
/// on-device, feeding each argmax id back and letting the state evolve in
/// WRAM across the whole run.
pub fn build_state_multi_token_rom(
    model: &IntStateLoweredModel,
    n_tokens: u16,
) -> Result<StateMultiTokenRom, ModelRomError> {
    build_state_multi_token_rom_lowered(model, n_tokens, WeightLowering::V3)
}

/// [`build_state_multi_token_rom`] with an explicit weight lowering.
pub fn build_state_multi_token_rom_lowered(
    model: &IntStateLoweredModel,
    n_tokens: u16,
    lowering: WeightLowering,
) -> Result<StateMultiTokenRom, ModelRomError> {
    if n_tokens == 0 || n_tokens > 256 {
        return Err(ModelRomError::BadTokenCount { n_tokens });
    }
    let layout = StateWramLayout::plan_for_model(model, false)?;
    let built = build_state_model_rom(model, Some(n_tokens), None, lowering)?;
    Ok(StateMultiTokenRom {
        layout,
        token_start_pc: built.labels["token_start"],
        token_boundary_pc: built.labels["token_boundary"],
        token_end_pc: built.labels["token_end"],
        n_tokens,
        rom: built.rom,
        rom_size: built.rom_size,
        bank_count: built.bank_count,
        driver_bytes: built.driver_bytes,
        weight_code_bytes: built.weight_code_bytes,
        weight_chunk_count: built.weight_chunk_count,
        table_bytes: built.table_bytes,
    })
}

/// Assemble the stateful multi-token **sampling** generation ROM: identical
/// forward pass and WRAM layout to [`build_state_multi_token_rom`] (argmax
/// is still computed and dumped), but each token is decoded by the integer
/// top-k/temperature sampler pinned in [`crate::decode`] and the sampled id
/// is fed back. The host must poke a nonzero XorShift16 seed at
/// [`S_RNG_ADDR`] (2 bytes LE) before running; seed 0 is canonicalized to 1
/// on entry. The output ring receives the sampled ids, which must be
/// byte-identical to `decode::sample_topk` driven by the host integer
/// evaluator with the same seed.
pub fn build_state_multi_token_sampling_rom(
    model: &IntStateLoweredModel,
    n_tokens: u16,
    sampler: &crate::decode::SamplerConfig,
) -> Result<StateMultiTokenRom, ModelRomError> {
    build_state_multi_token_sampling_rom_lowered(model, n_tokens, sampler, WeightLowering::V3)
}

/// [`build_state_multi_token_sampling_rom`] with an explicit weight lowering.
/// The sampler routines add bank-0 code on top of the multi-token driver, so
/// this is where V2's shared-handler footprint is stressed hardest.
pub fn build_state_multi_token_sampling_rom_lowered(
    model: &IntStateLoweredModel,
    n_tokens: u16,
    sampler: &crate::decode::SamplerConfig,
    lowering: WeightLowering,
) -> Result<StateMultiTokenRom, ModelRomError> {
    build_state_multi_token_sampling_rom_with_paged_head_storage(
        model,
        n_tokens,
        sampler,
        lowering,
        PagedHeadStorage::WramStreamed,
    )
}

/// Sampling-ROM twin with an explicit wide-head storage strategy. This is the
/// multi-token parity surface for validating that SRAM materialization keeps
/// the same configured-k sampler sequence and full u16 feedback.
pub fn build_state_multi_token_sampling_rom_with_paged_head_storage(
    model: &IntStateLoweredModel,
    n_tokens: u16,
    sampler: &crate::decode::SamplerConfig,
    lowering: WeightLowering,
    paged_head_storage: PagedHeadStorage,
) -> Result<StateMultiTokenRom, ModelRomError> {
    if n_tokens == 0 || n_tokens > 256 {
        return Err(ModelRomError::BadTokenCount { n_tokens });
    }
    let layout = StateWramLayout::plan_for_model(model, false)?;
    let built = build_state_model_rom_with_paged_head_storage(
        model,
        Some(n_tokens),
        Some(sampler),
        lowering,
        paged_head_storage,
    )?;
    Ok(StateMultiTokenRom {
        layout,
        token_start_pc: built.labels["token_start"],
        token_boundary_pc: built.labels["token_boundary"],
        token_end_pc: built.labels["token_end"],
        n_tokens,
        rom: built.rom,
        rom_size: built.rom_size,
        bank_count: built.bank_count,
        driver_bytes: built.driver_bytes,
        weight_code_bytes: built.weight_code_bytes,
        weight_chunk_count: built.weight_chunk_count,
        table_bytes: built.table_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state_model_ref::{
        StateTopology, synthetic_state_checkpoint, synthetic_state_checkpoint_with,
    };

    #[test]
    fn arm_b_layout_keeps_the_full_dump_surface() {
        let l = StateWramLayout::plan(StateTopology::ARM_B, AccWidth::I16, false).expect("plans");
        assert!(l.xdump.is_some(), "arm-B keeps per-block residual dumps");
        assert!(l.sacc_separate);
        assert_ne!(l.absx, l.acc);
        // No allocation overlaps another (fixed anchors included).
        let mut sorted = l.allocations.clone();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "overlap: {pair:?}");
        }
    }

    #[test]
    fn d192_layout_fits_with_documented_degradation() {
        let l = StateWramLayout::plan(StateTopology::D192, AccWidth::I24, false).expect("plans");
        assert!(l.xdump.is_none(), "d192 drops per-block residual dumps");
        assert!(!l.sacc_separate, "d192 overlays the out-acc arena");
        assert_eq!(l.absx, l.acc);
        assert!(l.bytes_allocated <= 8192, "budget: {}", l.bytes_allocated);
        // Shell variant must also fit.
        let ls = StateWramLayout::plan(StateTopology::D192, AccWidth::I24, true).expect("plans");
        assert!(ls.shell.is_some());
    }

    #[test]
    fn dumped_layouts_keep_the_gate_peek_surface() {
        // Every currently-fitting layout stays on a dumped level: the peek
        // regions are real, disjoint allocations and the token loop keeps
        // emitting their copies. This pins that `DumpLevel::None` is a strict
        // last resort that no existing ROM reaches.
        for (t, w, shell) in [
            (StateTopology::ARM_B, AccWidth::I16, false),
            (StateTopology::D192, AccWidth::I24, false),
            (StateTopology::D192, AccWidth::I24, true),
        ] {
            let l = StateWramLayout::plan(t, w, shell).expect("plans");
            assert!(l.dumps_enabled, "dumped layout keeps gate copies");
            assert_ne!(l.dump_snorm, l.dump_yact, "peek dumps are distinct");
        }
    }

    #[test]
    fn moe_shell_layout_falls_back_to_the_no_dump_production_level() {
        // The subword MoE demo (shell + paged sampler + subword render) cannot
        // afford the gate-peek dumps. It must fall through to `DumpLevel::None`:
        // fits the 8 KiB budget, drops every peek region, keeps only the live
        // `yact` scratch, and skips the peek copies in the token loop.
        let l = StateWramLayout::plan(StateTopology::D192_MOE, AccWidth::I24, true)
            .expect("MoE shell plans under the no-dump production level");
        assert!(!l.dumps_enabled, "production layout skips gate copies");
        assert!(l.xdump.is_none(), "no per-block residual dumps");
        assert!(l.shell.is_some(), "shell block allocated");
        assert!(l.paged.is_some(), "paged sampler allocated");
        assert!(
            !l.sacc_separate,
            "production layout overlays the out-acc arena"
        );
        assert_eq!(l.absx, l.acc, "|x| overlays the matvec arena");
        // Every dropped peek address aliases the live `yact` scratch.
        for peek in [
            l.dump_snorm,
            l.dump_inacc,
            l.dump_norm0,
            l.dump_upacc0,
            l.dump_gelu0,
            l.dump_downacc0,
            l.dump_qdump,
        ] {
            assert_eq!(peek, l.dump_yact, "dropped peek aliases yact");
        }
        assert!(l.bytes_allocated <= 8192, "budget: {}", l.bytes_allocated);
        // No allocation overlaps another.
        let mut sorted = l.allocations.clone();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "overlap: {pair:?}");
        }
    }

    #[test]
    fn untouched_regions_cover_the_gaps() {
        let l = StateWramLayout::plan(StateTopology::ARM_B, AccWidth::I16, false).expect("plans");
        let gaps = l.untouched_regions();
        assert!(!gaps.is_empty());
        for (start, end) in gaps {
            assert!(start < end);
            for &(a0, a1) in &l.allocations {
                assert!(
                    end <= a0 || start >= a1,
                    "gap [{start:#x},{end:#x}) overlaps allocation"
                );
            }
        }
    }

    #[test]
    fn state_one_token_rom_builds_from_synthetic_checkpoint() {
        let ck = synthetic_state_checkpoint(11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let rom = build_state_one_token_rom(&lowered).expect("builds");
        assert_eq!(rom.rom.len(), rom.rom_size.bytes());
        assert!(rom.token_end_pc > rom.token_start_pc);
        assert!(rom.weight_chunk_count >= 9, "state in-proj + 8 FFN matvecs");
        assert_eq!(rom.rom[0x0147], 0x19, "MBC5 cartridge type");
    }

    #[test]
    fn sram_full_head_declares_and_initializes_exactly_one_8kib_bank() {
        let ck = synthetic_state_checkpoint_with(StateTopology::D1024_DENSE, 0x51a7);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let rom = build_state_one_token_rom_with_paged_head_storage(
            &lowered,
            WeightLowering::V3,
            PagedHeadStorage::SramFull,
        )
        .expect("SRAM full-head ROM builds");

        assert_eq!(rom.rom[0x0147], 0x1A, "MBC5+RAM cartridge type");
        assert_eq!(rom.rom[0x0149], 0x02, "exactly 8 KiB SRAM");
        assert!(
            3 * lowered.topology.vocab <= SRAM_FULL_LOGITS_CAPACITY,
            "full i24 vector fits after the harness reservation"
        );
        // Boot prologue: DI; LD SP,nn; LD A,$0a; LD ($0000),A; XOR A;
        // LD ($4000),A. This pins both RAM enable and RAM-bank-0 selection.
        assert_eq!(
            &rom.rom[usize::from(ENTRY_POINT)..usize::from(ENTRY_POINT) + 13],
            &[
                0xF3, 0x31, 0xF0, 0xDF, 0x3E, 0x0A, 0xEA, 0x00, 0x00, 0xAF, 0xEA, 0x00, 0x40
            ]
        );
    }

    #[test]
    fn sram_full_head_rejects_single_page_topology() {
        let ck = synthetic_state_checkpoint(0x51);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let layout = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        assert!(matches!(
            plan_state_rom_with_paged_head_storage(
                &lowered,
                layout,
                0,
                WeightLowering::V3,
                false,
                PagedHeadStorage::SramFull,
            ),
            Err(ModelRomError::UnsupportedTopology { .. })
        ));
    }

    #[test]
    fn sram_full_head_rejects_vectors_past_the_bounded_8kib_window() {
        let topology = StateTopology {
            vocab: SRAM_FULL_LOGITS_CAPACITY / 3 + 1,
            ..StateTopology::D1024_DENSE
        };
        let ck = synthetic_state_checkpoint_with(topology, 0x8b);
        let lowered = IntStateLoweredModel::lower(&ck).expect("oversize paged model lowers");
        let layout = StateWramLayout::plan(topology, lowered.down_width, false)
            .expect("WRAM layout is independent of full SRAM size");
        assert!(matches!(
            plan_state_rom_with_paged_head_storage(
                &lowered,
                layout,
                0,
                WeightLowering::V3,
                false,
                PagedHeadStorage::SramFull,
            ),
            Err(ModelRomError::UnsupportedTopology { .. })
        ));
    }

    #[test]
    fn paged_embedding_selector_rejects_more_than_256_embedding_banks() {
        let topology = StateTopology {
            d_model: 192,
            d_ff: 16,
            n_blocks: 1,
            state_slots: 8,
            vocab: 4_097,
            n_experts: 1,
            logit_paging: crate::state_model_ref::LogitPaging::Paged,
        };
        topology
            .validate()
            .expect("generic paged topology validates");
        let checkpoint = synthetic_state_checkpoint_with(topology, 0x256b);
        let lowered = IntStateLoweredModel::lower(&checkpoint).expect("lowers");
        let layout = StateWramLayout::plan(topology, lowered.down_width, false).expect("plans");
        let error = match plan_state_rom_with(&lowered, layout, 0, WeightLowering::V3, false) {
            Err(error) => error,
            Ok(_) => panic!("emb_copy24 bank quotient must fit u8"),
        };
        assert!(
            matches!(
                error,
                ModelRomError::UnsupportedTopology { ref detail }
                    if detail.contains("257 banks") && detail.contains("at most 256")
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn explicit_wram_streamed_storage_is_byte_identical_to_legacy_builder() {
        let ck = synthetic_state_checkpoint_with(StateTopology::D1024_DENSE, 0x51);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let legacy = build_state_one_token_rom_lowered(&lowered, WeightLowering::V3)
            .expect("legacy paged ROM builds");
        let explicit = build_state_one_token_rom_with_paged_head_storage(
            &lowered,
            WeightLowering::V3,
            PagedHeadStorage::WramStreamed,
        )
        .expect("explicit streamed ROM builds");
        assert_eq!(legacy.rom, explicit.rom, "legacy ROM bytes are unchanged");
        assert_eq!(legacy.driver_bytes, explicit.driver_bytes);
        assert_eq!(legacy.bank_count, explicit.bank_count);
        assert_eq!((explicit.rom[0x0147], explicit.rom[0x0149]), (0x19, 0x00));
    }

    #[test]
    fn state_multi_token_rom_builds_and_rejects_bad_token_counts() {
        let ck = synthetic_state_checkpoint(11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let rom = build_state_multi_token_rom(&lowered, 256).expect("builds");
        assert_eq!(rom.n_tokens, 256);
        assert!(rom.token_start_pc < rom.token_boundary_pc);
        assert!(rom.token_boundary_pc < rom.token_end_pc);
        let one = build_state_one_token_rom(&lowered).expect("builds");
        assert_eq!(rom.weight_chunk_count, one.weight_chunk_count);
        assert_eq!(rom.table_bytes, one.table_bytes);
        assert!(rom.driver_bytes > one.driver_bytes);
        assert!(matches!(
            build_state_multi_token_rom(&lowered, 0),
            Err(ModelRomError::BadTokenCount { n_tokens: 0 })
        ));
        assert!(matches!(
            build_state_multi_token_rom(&lowered, 257),
            Err(ModelRomError::BadTokenCount { n_tokens: 257 })
        ));
    }

    #[test]
    fn state_sampling_rom_builds_and_shares_the_argmax_layout() {
        let ck = synthetic_state_checkpoint(11);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let cfg = crate::decode::SamplerConfig::new(8, 2253).expect("valid sampler");
        let rom = build_state_multi_token_sampling_rom(&lowered, 16, &cfg).expect("builds");
        let argmax = build_state_multi_token_rom(&lowered, 16).expect("builds");
        assert_eq!(rom.n_tokens, 16);
        assert_eq!(rom.weight_chunk_count, argmax.weight_chunk_count);
        assert_eq!(rom.table_bytes, argmax.table_bytes);
        assert_eq!(rom.layout, argmax.layout);
        assert!(
            rom.driver_bytes > argmax.driver_bytes + 256,
            "sampling driver must carry the sampler routines and the 256-byte exp LUT \
             ({} vs {})",
            rom.driver_bytes,
            argmax.driver_bytes
        );
        assert!(matches!(
            build_state_multi_token_sampling_rom(&lowered, 0, &cfg),
            Err(ModelRomError::BadTokenCount { n_tokens: 0 })
        ));
    }

    #[test]
    fn d192_one_token_rom_builds_with_wide_down_chunks_and_banked_tables() {
        let ck = synthetic_state_checkpoint_with(StateTopology::D192, 5);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert_eq!(lowered.down_width, AccWidth::I24);
        let rom = build_state_one_token_rom(&lowered).expect("builds");
        assert_eq!(rom.rom.len(), rom.rom_size.bytes());
        assert!(
            rom.bank_count > 256,
            "d192 weight code needs the 9-bit MBC5 bank space ({} banks)",
            rom.bank_count
        );
        assert!(rom.bank_count <= 512);
        assert!(
            rom.weight_code_bytes > 2 << 20,
            "several MiB of weight code"
        );
        assert_eq!(rom.rom[0x0147], 0x19, "MBC5 cartridge type");
    }

    // -- MoE ROM builder (deploy step 4) ------------------------------------

    #[test]
    fn moe_one_token_rom_builds_from_synthetic_moe_checkpoint() {
        // A small MoE checkpoint (d192 shape, 4 experts, single-page vocab)
        // must plan and assemble under V2 dispatch, with a MoePlan carrying one
        // (up, down) placement per (block, expert) and a router table per block.
        let ck =
            crate::state_model_ref::synthetic_moe_state_checkpoint(StateTopology::D192_MOE_TEST, 7);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert!(lowered.topology.is_moe());
        let layout = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        let plan = plan_state_rom_with(&lowered, layout, 0, WeightLowering::V2Dispatch, false)
            .expect("plans");
        let moe = plan.moe.as_ref().expect("MoE plan present");
        assert_eq!(moe.router_bank.len(), lowered.topology.n_blocks);
        assert_eq!(moe.scale_bank.len(), lowered.topology.n_blocks);
        assert_eq!(moe.disp_data.len(), lowered.topology.n_blocks);
        assert!(matches!(
            &moe.router_data,
            MoeRouterData::Rank2 { params, .. } if params.len() == lowered.topology.n_blocks
        ));
        for disp in &moe.disp_data {
            // MOE_DISP_ENTRY (14) bytes per expert dispatch entry.
            assert_eq!(disp.len(), lowered.topology.n_experts * 14);
        }
        // Every expert up/down stream got a distinct placement: the dispatch
        // tables encode distinct (matvec bank, stream pointer) pairs.
        let mut seen = std::collections::BTreeSet::new();
        for disp in &moe.disp_data {
            for e in 0..lowered.topology.n_experts {
                let o = e * 14;
                // up (bank, bc) and down (bank, bc)
                seen.insert((disp[o], disp[o + 1], disp[o + 2], disp[o + 3]));
                seen.insert((disp[o + 6], disp[o + 7], disp[o + 8], disp[o + 9]));
            }
        }
        assert_eq!(
            seen.len(),
            lowered.topology.n_blocks * lowered.topology.n_experts * 2,
            "each expert up/down stream is packed once (distinct dispatch entry)"
        );
        // Full ROM assembles.
        let rom = build_state_one_token_rom_lowered(&lowered, WeightLowering::V2Dispatch)
            .expect("builds");
        assert_eq!(rom.rom.len(), rom.rom_size.bytes());
        assert_eq!(rom.rom[0x0147], 0x19, "MBC5 cartridge type");

        // The REAL deployed shape (Paged vocab-1024, 8 experts) must also fit
        // the bank-0 driver budget and the 512-bank ROM budget. The router code
        // lives in the switchable router banks (not bank 0), which is what keeps
        // the paged-vocab driver under the 0x0150..0x4000 window.
        let ckr =
            crate::state_model_ref::synthetic_moe_state_checkpoint(StateTopology::D192_MOE, 7);
        let lr = IntStateLoweredModel::lower(&ckr).expect("lowers");
        let romr = build_state_one_token_rom_lowered(&lr, WeightLowering::V2Dispatch)
            .expect("real-shape MoE ROM builds within the bank-0 driver budget");
        assert!(romr.bank_count <= 512, "real MoE fits 512 banks");
    }

    #[test]
    fn moe_dispatch_selects_one_expert_per_token() {
        // MoE requires V2 dispatch; V3 must be rejected loudly.
        let ck =
            crate::state_model_ref::synthetic_moe_state_checkpoint(StateTopology::D192_MOE_TEST, 9);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let layout = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        assert!(matches!(
            plan_state_rom_with(&lowered, layout, 0, WeightLowering::V3, false),
            Err(ModelRomError::UnsupportedTopology { .. })
        ));
        // The host router selects exactly one expert per MoE block per token,
        // and the dispatch table has exactly n_experts entries per block.
        let mut state = lowered.zero_state();
        let trace = lowered.forward_at(3, &mut state);
        assert_eq!(
            trace.selected_experts.len(),
            lowered.topology.n_blocks,
            "one expert chosen per block"
        );
        for &e in &trace.selected_experts {
            assert!(e < lowered.topology.n_experts, "expert in range");
        }
    }

    #[test]
    fn dense_path_byte_identical_when_n_experts_is_1() {
        // A topology with n_experts == 1 is dense (is_moe() == false), so the
        // ROM builder never constructs a MoePlan and the emitted bytes are
        // byte-identical to the pure-dense ROM at the same lowering.
        let topo1 = StateTopology {
            n_experts: 1,
            ..StateTopology::D192
        };
        assert!(!topo1.is_moe());
        let ck = synthetic_state_checkpoint_with(topo1, 5);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let layout = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        let plan = plan_state_rom_with(&lowered, layout, 0, WeightLowering::V2Dispatch, false)
            .expect("plans");
        assert!(plan.moe.is_none(), "n_experts == 1 takes the dense path");

        let dense = synthetic_state_checkpoint_with(StateTopology::D192, 5);
        let dense_lowered = IntStateLoweredModel::lower(&dense).expect("lowers");
        let rom_moe1 = build_state_one_token_rom_lowered(&lowered, WeightLowering::V2Dispatch)
            .expect("builds");
        let rom_dense =
            build_state_one_token_rom_lowered(&dense_lowered, WeightLowering::V2Dispatch)
                .expect("builds");
        assert_eq!(
            rom_moe1.rom, rom_dense.rom,
            "n_experts == 1 ROM is byte-identical to the dense ROM"
        );
    }

    #[test]
    fn relocate_isqrt_flag_reserves_one_bank_and_moves_isqrt48() {
        // Same MoE checkpoint, planned both ways. Relocating `isqrt48` must add
        // exactly one bank (its dedicated switchable bank), place it right after
        // the MoE data banks, and shift `extras_bank0` by one. The non-relocated
        // plan keeps `isqrt_bank == None` and the original bank count.
        let ck = crate::state_model_ref::synthetic_moe_state_checkpoint(
            StateTopology::D192_MOE_TEST,
            13,
        );
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let layout0 = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        let layout1 = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("layout plans");
        let plan_off = plan_state_rom_with(&lowered, layout0, 2, WeightLowering::V2Dispatch, false)
            .expect("plans");
        let plan_on = plan_state_rom_with(&lowered, layout1, 2, WeightLowering::V2Dispatch, true)
            .expect("plans");
        assert!(plan_off.isqrt_bank.is_none());
        let ib = plan_on.isqrt_bank.expect("relocated isqrt bank present");
        assert_eq!(
            plan_on.bank_count,
            plan_off.bank_count + 1,
            "relocation reserves exactly one extra bank"
        );
        // The isqrt bank sits after the MoE data banks and before the extras.
        let moe = plan_on.moe.as_ref().expect("MoE plan");
        let after_moe = *moe.scale_bank.last().expect("scale bank") + 1;
        assert_eq!(ib, after_moe, "isqrt bank follows the MoE data banks");
        assert_eq!(
            plan_on.extras_bank0(),
            plan_off.extras_bank0() + 1,
            "extras shift by one when isqrt relocates"
        );

        // The relocated blob is byte-identical to a standalone `isqrt48` emitted
        // at the switchable-bank origin (pure code relocation, no edits).
        let blob = build_isqrt_bank().expect("isqrt bank builds");
        let mut ref_asm = ModelAsm::new(CHUNK_ENTRY);
        emit_isqrt48(&mut ref_asm);
        let (ref_bytes, _l) = ref_asm.finish().expect("ref isqrt");
        assert_eq!(blob, ref_bytes, "relocated isqrt48 == standalone isqrt48");
        assert!(blob.len() <= BANK_BYTES, "isqrt blob fits one bank");
    }

    #[test]
    fn direct_v2_model_builder_auto_relocates_isqrt() {
        let paged = synthetic_state_checkpoint_with(StateTopology::D1024_DENSE, 0x52);
        let paged = IntStateLoweredModel::lower(&paged).expect("paged lowers");
        let (paged_rom, paged_labels) =
            build_state_one_token_rom_debug(&paged, WeightLowering::V2Dispatch)
                .expect("Paged direct-V2 ROM fits via automatic relocation");
        assert!(!paged_labels.contains_key("isqrt48"));
        assert_eq!(
            (paged_rom.rom[0x0147], paged_rom.rom[0x0149]),
            (0x19, 0x00),
            "isqrt relocation does not imply SRAM"
        );

        let single = synthetic_state_checkpoint(0x52);
        let single = IntStateLoweredModel::lower(&single).expect("single-page lowers");
        let (single_rom, single_labels) =
            build_state_one_token_rom_debug(&single, WeightLowering::V2Dispatch)
                .expect("SinglePage direct-V2 ROM builds");
        assert!(
            !single_labels.contains_key("isqrt48"),
            "SinglePage direct-V2 also relocates the routine"
        );
        assert_eq!(
            (single_rom.rom[0x0147], single_rom.rom[0x0149]),
            (0x19, 0x00),
            "isqrt relocation remains independent of SRAM"
        );
    }

    #[test]
    fn isqrt48_lives_in_bank0_unless_relocated() {
        // The bank-0 routine/table emission hosts the `isqrt48` label for a
        // non-relocated plan and OMITS it for a relocated plan (where the blob
        // moves to its own switchable bank). This pins the lower-level plan
        // switch independently of the production builders, which now relocate
        // every direct-V2 ROM to leave deterministic bank-0 headroom.
        let ck = crate::state_model_ref::synthetic_moe_state_checkpoint(
            StateTopology::D192_MOE_TEST,
            21,
        );
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let cfg = crate::decode::SamplerConfig::new(8, 4242).expect("sampler");
        let routines_labels = |relocate: bool| {
            let layout = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
                .expect("layout plans");
            let plan =
                plan_state_rom_with(&lowered, layout, 0, WeightLowering::V2Dispatch, relocate)
                    .expect("plans");
            let mut asm = ModelAsm::new(ENTRY_POINT);
            emit_state_routines_and_tables(&mut asm, &lowered, &plan, Some(&cfg));
            let (_bytes, labels) = asm.finish().expect("routines assemble");
            labels
        };
        assert!(
            routines_labels(false).contains_key("isqrt48"),
            "non-relocated bank-0 routines still host isqrt48"
        );
        assert!(
            !routines_labels(true).contains_key("isqrt48"),
            "relocated bank-0 routines omit isqrt48 (moved to its own bank)"
        );
    }

    #[test]
    fn udiv254w_step_identity_holds_for_all_65024_transitions() {
        // Mirrors the exact 8-bit register arithmetic emitted by `emit_udiv254w`.
        let step = |r: u8, b: u8| -> (u8, u8) {
            let mut q = r;
            let (mut a, c1) = b.overflowing_add(r);
            if c1 {
                q = q.checked_add(1).expect("q fits u8");
                let (a2, c_adj) = a.overflowing_add(2);
                assert!(!c_adj, "carry reduction +2 never overflows");
                a = a2;
            }
            let (mut a, c2) = a.overflowing_add(r);
            if c2 {
                q = q.checked_add(1).expect("q fits u8");
                let (a2, c_adj) = a.overflowing_add(2);
                assert!(!c_adj, "carry reduction +2 never overflows");
                a = a2;
            }
            if a >= 254 {
                a -= 254;
                q = q.checked_add(1).expect("q fits u8");
            }
            (q, a)
        };
        for r in 0..254u8 {
            for b in 0..=255u8 {
                let num = 256u32 * u32::from(r) + u32::from(b);
                let (q, rem) = step(r, b);
                assert_eq!(u32::from(q), num / 254, "r={r} b={b}");
                assert_eq!(u32::from(rem), num % 254, "r={r} b={b}");
            }
        }
        // Full 32-bit numerator edge cases up to the i24-delta domain ceiling.
        for n in [
            0u32,
            1,
            253,
            254,
            255,
            65_535,
            65_536,
            0x00FF_FFFF,
            0x7EFF_FFFF,
            254 * (1 << 23) - 1,
        ] {
            let b = n.to_le_bytes();
            let (q2, r2) = step(b[3], b[2]);
            let (q1, r1) = step(r2, b[1]);
            let (q0, _r0) = step(r1, b[0]);
            let got = (u32::from(q2) << 16) | (u32::from(q1) << 8) | u32::from(q0);
            assert_eq!(got, n / 254, "n={n:#x}");
        }
    }

    #[test]
    fn gray_order_base4_is_bijection_with_single_step_transitions_and_exact_tmac_dot() {
        let g = gray_order(4, 4);
        assert_eq!(g.len(), 256);
        assert_eq!(g[0], vec![0, 0, 0, 0]);
        let rank4 = gray_rank_base4_lut();
        let mut seen = [false; 256];
        for (rank, tuple) in g.iter().enumerate() {
            let key = usize::from(tuple[0])
                | (usize::from(tuple[1]) << 2)
                | (usize::from(tuple[2]) << 4)
                | (usize::from(tuple[3]) << 6);
            assert!(!seen[key], "duplicate tuple {tuple:?}");
            seen[key] = true;
            assert_eq!(usize::from(rank4[key]), rank);
            if rank > 0 {
                let diffs: Vec<i8> = (0..4)
                    .map(|c| g[rank][c] as i8 - g[rank - 1][c] as i8)
                    .filter(|&d| d != 0)
                    .collect();
                assert_eq!(diffs.len(), 1, "rank {rank} changed != 1 coord");
                assert!(
                    diffs[0] == 1 || diffs[0] == -1,
                    "rank {rank} diff {}",
                    diffs[0]
                );
            }
        }
        // Exact signed dot equivalence via 4x2-bit planes + common -128*sum(q).
        let q: [i8; 32] = std::array::from_fn(|i| match i % 5 {
            0 => -127,
            1 => 127,
            2 => 0,
            3 => -1,
            _ => 42,
        });
        let w: [i8; 32] = std::array::from_fn(|i| match i % 6 {
            0 => -127,
            1 => 127,
            2 => -128,
            3 => 0,
            4 => 1,
            _ => -63,
        });
        let expected: i32 = w
            .iter()
            .zip(q.iter())
            .map(|(&wi, &qi)| i32::from(wi) * i32::from(qi))
            .sum();
        let c_off: i32 = -128 * q.iter().map(|&qi| i32::from(qi)).sum::<i32>();
        let mut tables = [[0i16; 256]; 8];
        for grp in 0..8 {
            for (rank, tuple) in g.iter().enumerate() {
                let mut sum = 0i16;
                for i in 0..4 {
                    sum += i16::from(tuple[i]) * i16::from(q[4 * grp + i]);
                }
                tables[grp][rank] = sum;
            }
        }
        let mut horner = 0i32;
        for plane in (0..4usize).rev() {
            let shift = 2 * plane;
            let mut psum = 0i16;
            for grp in 0..8 {
                let mut key = 0usize;
                for i in 0..4 {
                    let u = (i16::from(w[4 * grp + i]) + 128) as u8;
                    key |= usize::from((u >> shift) & 3) << (2 * i);
                }
                psum = psum
                    .checked_add(tables[grp][usize::from(rank4[key])])
                    .expect("8-group plane sum fits i16");
            }
            horner = horner * 4 + i32::from(psum);
        }
        assert_eq!(c_off + horner, expected);
    }

    #[test]
    fn compact_state_rows_require_exact_embedding_decay_and_space() {
        let t = StateTopology::D192;
        let ck = synthetic_state_checkpoint_with(t, 5);
        let mut model = IntStateLoweredModel::lower(&ck).unwrap();
        let stride = t.d_model + 4 * t.state_slots;
        model.emb_resid.fill(0);
        model.emb_resid[..2].copy_from_slice(&[-128, 127]);
        assert_eq!(shift_bands(&model, stride), Some([1, 2, 4, 8]));
        assert_eq!(shift_bands(&model, stride - 1), None);
        for value in [-129, 128] {
            model.emb_resid[0] = value;
            assert_eq!(shift_bands(&model, stride), None);
        }
        model.emb_resid[0] = 0;
        model.decay_u8[1] = 192;
        assert_eq!(shift_bands(&model, stride), None);
        for value in [0, 193] {
            model.decay_u8[..t.state_slots / 4].fill(value);
            assert_eq!(shift_bands(&model, stride), None);
        }
    }

    #[test]
    fn d192_v1024_production_plan_uses_precomputed_state_in_and_12_tmac_head_banks() {
        let topology = StateTopology {
            vocab: 1024,
            logit_paging: crate::state_model_ref::LogitPaging::Paged,
            ..StateTopology::D192
        };
        let ck = synthetic_state_checkpoint_with(topology, 0x1925);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let layout = StateWramLayout::plan(topology, lowered.down_width, true).expect("plans");
        assert!(
            !layout.dumps_enabled,
            "d192/V1024 shell uses production layout"
        );
        let plan = plan_state_rom_with_paged_head_storage(
            &lowered,
            layout,
            3,
            WeightLowering::V3,
            true,
            PagedHeadStorage::SramFull,
        )
        .expect("production plan builds within 512 banks");
        assert!(
            plan.precompute_state_in,
            "state_in precomputed in emb padding"
        );
        assert_eq!(
            plan.per_matvec_chunks.len(),
            topology.n_blocks * 2,
            "state_in matvec omitted from V3 chunks"
        );
        let tmac = plan.tmac_head.expect("SramFull builds T-MAC head plan");
        assert_eq!(tmac.groups_per_tile, 8);
        assert_eq!(tmac.n_tiles, 6);
        assert_eq!(tmac.banks_per_tile, 2);
        assert_eq!(tmac.weight_bank_count(), 12);
        assert_eq!(plan.head_bank_count(), 13);
        assert!(plan.bank_count <= 512);
    }

    #[test]
    fn gray_order_base3_is_bijection_and_exact_tmac_dot_including_wide_i24() {
        let g = gray_order(3, 4);
        assert_eq!(g.len(), 81);
        assert_eq!(g[0], vec![0, 0, 0, 0]);
        let rank3 = gray_rank_base3_lut();
        let mut seen = [false; 81];
        for (rank, tuple) in g.iter().enumerate() {
            let key = usize::from(tuple[0])
                + 3 * usize::from(tuple[1])
                + 9 * usize::from(tuple[2])
                + 27 * usize::from(tuple[3]);
            assert!(!seen[key], "duplicate tuple {tuple:?}");
            seen[key] = true;
            assert_eq!(usize::from(rank3[key]), rank);
            if rank > 0 {
                let diffs: Vec<i8> = (0..4)
                    .map(|c| g[rank][c] as i8 - g[rank - 1][c] as i8)
                    .filter(|&d| d != 0)
                    .collect();
                assert_eq!(diffs.len(), 1, "rank {rank} changed != 1 coord");
                assert!(diffs[0] == 1 || diffs[0] == -1);
            }
        }

        // Exact 48-group (32 primary + 16 suffix) dot product including act=0 (q=-128).
        let q192: [i16; 192] = std::array::from_fn(|i| match i % 5 {
            0 => -128,
            1 => 127,
            2 => 0,
            3 => -1,
            _ => 53,
        });
        let w192: [i8; 192] = std::array::from_fn(|i| match (i * 7 + 1) % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        });
        let expected_192: i32 = w192
            .iter()
            .zip(q192.iter())
            .map(|(&wi, &qi)| i32::from(wi) * i32::from(qi))
            .sum();
        let build_lut = |q4: &[i16]| -> [i16; 81] {
            let mut tbl = [0i16; 81];
            let mut cur = -q4[0] - q4[1] - q4[2] - q4[3];
            tbl[0] = cur;
            for k in 1..81 {
                for c in 0..4 {
                    let d = g[k][c] as i8 - g[k - 1][c] as i8;
                    if d != 0 {
                        cur += i16::from(d) * q4[c];
                    }
                }
                tbl[k] = cur;
            }
            tbl
        };
        let mut prim_sum = 0i16;
        for grp in 0..32 {
            let lut = build_lut(&q192[4 * grp..4 * grp + 4]);
            let r = usize::from(encode_tmac_trit4(&w192[4 * grp..4 * grp + 4], &rank3));
            prim_sum = prim_sum.checked_add(lut[r]).expect("primary fits i16");
        }
        let mut suff_sum = 0i16;
        for grp in 32..48 {
            let lut = build_lut(&q192[4 * grp..4 * grp + 4]);
            let r = usize::from(encode_tmac_trit4(&w192[4 * grp..4 * grp + 4], &rank3));
            suff_sum = suff_sum.checked_add(lut[r]).expect("suffix fits i16");
        }
        assert_eq!(i32::from(prim_sum) + i32::from(suff_sum), expected_192);

        // Wide i24 (384-dim = 3 tiles of 32 groups): sums beyond +/-32,767.
        for (sign, expected_total) in [(1i8, 384 * 127i32), (-1i8, -384 * 127i32)] {
            let q384 = [127i16; 384];
            let w384 = [sign; 384];
            let mut acc24 = 0i32;
            for tile in 0..3 {
                let mut tile_i16 = 0i16;
                for g_local in 0..32 {
                    let idx = tile * 128 + g_local * 4;
                    let lut = build_lut(&q384[idx..idx + 4]);
                    let r = usize::from(encode_tmac_trit4(&w384[idx..idx + 4], &rank3));
                    tile_i16 = tile_i16
                        .checked_add(lut[r])
                        .expect("each 32-group tile fits i16");
                }
                acc24 += i32::from(tile_i16);
            }
            assert_eq!(acc24, expected_total);
            assert!(acc24.abs() > 32_767, "exceeds i16 range");
        }
    }

    #[test]
    fn tmac_packed_e16_multi_bank_scales_and_rom_builds_within_512_banks() {
        let topo_v1024 = StateTopology {
            n_experts: 16,
            ..StateTopology::D192_MOE
        };
        let ck = crate::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint(topo_v1024, 3);
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        assert_eq!(lowered.router_kind_name(), "ternary_norm");

        // ternary_norm must be rejected under V2Dispatch.
        let layout_v2 = StateWramLayout::plan(topo_v1024, lowered.down_width, true).expect("plans");
        assert!(matches!(
            plan_state_rom_with_paged_head_storage(
                &lowered,
                layout_v2,
                3,
                WeightLowering::V2Dispatch,
                true,
                PagedHeadStorage::SramFull,
            ),
            Err(ModelRomError::UnsupportedTopology { .. })
        ));

        // Under TmacPacked + SramFull, E=16 splits each block's scales across 2
        // banks (14 pairs + 2 pairs) and stays comfortably within 512 banks.
        let layout = StateWramLayout::plan(topo_v1024, lowered.down_width, true).expect("plans");
        let plan = plan_state_rom_with_paged_head_storage(
            &lowered,
            layout,
            3,
            WeightLowering::TmacPacked,
            true,
            PagedHeadStorage::SramFull,
        )
        .expect("E=16 V=1024 TmacPacked shell plan fits 512 banks");
        assert!(plan.uses_sram());
        assert!(plan.tmac_ffn_lut_bank.is_some());
        assert!(plan.bank_count <= 512, "bank_count={}", plan.bank_count);
        let moe = plan.moe.as_ref().expect("MoE plan");
        assert!(moe.is_ternary_norm());
        assert_eq!(moe.router_bank.len(), 6);
        assert_eq!(
            moe.scale_bank.len(),
            12,
            "E=16 at d192/ff384 requires 2 scale banks per block"
        );
        // Experts 0..14 reference each block's first scale bank; experts 14..16
        // reference its second scale bank.
        for block in 0..6 {
            let s0 = moe.scale_bank[block * 2] as u16;
            let s1 = moe.scale_bank[block * 2 + 1] as u16;
            assert_eq!(s1, s0 + 1);
            for e in 0..16 {
                let off = e * MOE_DISP_ENTRY;
                let got_sbank = u16::from_le_bytes([
                    moe.disp_data[block][off + 12],
                    moe.disp_data[block][off + 13],
                ]);
                assert_eq!(got_sbank, if e < 14 { s0 } else { s1 });
            }
        }

        let rom = build_state_one_token_rom_with_paged_head_storage(
            &lowered,
            WeightLowering::TmacPacked,
            PagedHeadStorage::SramFull,
        )
        .expect("E=16 V=1024 TmacPacked ROM builds");
        assert!(rom.bank_count <= 512);
        assert_eq!((rom.rom[0x0147], rom.rom[0x0149]), (0x1A, 0x02));

        // Legacy Rank2 MoE (E=8, V=1024) also builds cleanly under TmacPacked + SramFull.
        let ck_r2 =
            crate::state_model_ref::synthetic_moe_state_checkpoint(StateTopology::D192_MOE, 5);
        let lowered_r2 = IntStateLoweredModel::lower(&ck_r2).expect("lowers");
        assert_eq!(lowered_r2.router_kind_name(), "rank2_fp32");
        let rom_r2 = build_state_one_token_rom_with_paged_head_storage(
            &lowered_r2,
            WeightLowering::TmacPacked,
            PagedHeadStorage::SramFull,
        )
        .expect("Rank2 E=8 TmacPacked ROM builds");
        assert!(rom_r2.bank_count <= 512);

        // V=2048 E=16 ternary_norm also fits 512 banks under TmacPacked + SramFull.
        let topo_v2048 = StateTopology {
            vocab: 2048,
            n_experts: 16,
            ..StateTopology::D192_MOE
        };
        let ck_v2048 =
            crate::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint(topo_v2048, 7);
        let lowered_v2048 = IntStateLoweredModel::lower(&ck_v2048).expect("lowers");
        let rom_v2048 = build_state_one_token_rom_with_paged_head_storage(
            &lowered_v2048,
            WeightLowering::TmacPacked,
            PagedHeadStorage::SramFull,
        )
        .expect("E=16 V=2048 TmacPacked ROM builds within 512 banks");
        assert!(
            rom_v2048.bank_count <= 512,
            "bank_count={}",
            rom_v2048.bank_count
        );
    }

    #[test]
    fn generated_head_fusion_checks_one_tile_including_short_tail() {
        let mut weights = [0i8; 33];
        assert!(!can_fuse_head_planes(&weights)); // 32 * 8
        weights[0] = -16;
        assert!(can_fuse_head_planes(&weights)); // 31 * 8 + 7
        assert!(can_fuse_head_planes(&[i8::MIN; 32]));
        assert!(can_fuse_head_planes(&[i8::MAX; 17])); // 17 * 15
        assert!(!can_fuse_head_planes(&[i8::MAX; 18]));
    }

    #[test]
    fn generated_head_fusion_preserves_patch_sites_and_fits_reservation() {
        for fused in [false, true] {
            let tpl = build_tmac_gen_head_row_template(fused).unwrap();
            if fused {
                assert!(tpl.bytes.len() < GEN_HEAD_ROW_BYTES);
            } else {
                assert_eq!(tpl.bytes.len(), GEN_HEAD_ROW_BYTES);
            }
            let mut previous = 0;
            for offset in tpl.lut_offs.into_iter().flatten().chain([tpl.out_off]) {
                assert!(offset > previous && offset + 2 <= tpl.bytes.len());
                previous = offset + 1;
            }
        }
    }

    #[test]
    fn tmac_packed_e27_auto_packs_generated_head_tiles_within_512_banks() {
        let topo_e27 = StateTopology {
            n_experts: 27,
            ..StateTopology::D192_MOE
        };
        let ck = crate::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint(topo_e27, 27);
        let lowered = IntStateLoweredModel::lower(&ck).expect("E=27 lowers");
        let layout = StateWramLayout::plan(topo_e27, lowered.down_width, true).expect("plans");
        // Simulate interactive shell extras (UI ~3 KiB, tokenizer ~4 KiB, id_bytes ~16 KiB).
        let plan = plan_state_rom_with_extra_lengths(
            &lowered,
            layout,
            &[3072, 4096, BANK_BYTES],
            WeightLowering::TmacPacked,
            true,
            PagedHeadStorage::SramFull,
        )
        .expect("E=27 V=1024 shell plan fits within 512 banks");
        assert!(plan.bank_count <= 512, "bank_count={}", plan.bank_count);
        let tmac = plan.tmac_head.expect("SramFull T-MAC head plan");
        assert!(
            tmac.gen_tiles >= 1,
            "E=27 must auto-upgrade at least 1 tied-head tile (got {})",
            tmac.gen_tiles
        );
        assert_eq!(plan.gen_head_chunks.len(), tmac.gen_tiles);
        for (tile, chunks) in plan.gen_head_chunks.iter().enumerate() {
            let mut covered = 0u16;
            for ch in chunks {
                assert_eq!(ch.id_lo, covered, "tile {tile} chunks must be contiguous");
                covered += ch.rows;
                assert!(usize::from(ch.bank) < plan.bank_count);
                let byte_len = GEN_HEAD_CHUNK_OVERHEAD + usize::from(ch.rows) * GEN_HEAD_ROW_BYTES;
                assert!(
                    usize::from(ch.cpu_start) + byte_len <= usize::from(CHUNK_ENTRY) + BANK_BYTES
                );
            }
            assert_eq!(usize::from(covered), topo_e27.vocab);
        }
    }

    fn small_hopfield_lowered(lowering_seed: u64) -> IntStateLoweredModel {
        use crate::state_model_ref::{
            HopfieldGeometry, LogitPaging, synthetic_hopfield_checkpoint,
            synthetic_ternary_norm_moe_state_checkpoint,
        };
        let topo = StateTopology {
            d_model: 48,
            d_ff: 96,
            n_blocks: 5,
            state_slots: 48,
            vocab: 64,
            n_experts: 4,
            logit_paging: LogitPaging::SinglePage,
        };
        let g = HopfieldGeometry {
            cache_len: 128,
            key_bits: 64,
            val_dim: 16,
            n_heads: 4,
            lut_units: 32,
        };
        let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, lowering_seed)
            .with_hopfield(synthetic_hopfield_checkpoint(
                topo.d_model,
                g,
                2,
                &[2, 4],
                lowering_seed,
            ))
            .expect("hopfield attaches");
        IntStateLoweredModel::lower(&ck).expect("lowers")
    }

    #[test]
    fn hopfield_layout_reserves_scratch_after_every_existing_buffer() {
        let lowered = small_hopfield_lowered(3);
        let plain = StateWramLayout::plan(lowered.topology, lowered.down_width, false)
            .expect("plain plans");
        let hop = StateWramLayout::plan_for_model(&lowered, false).expect("hopfield plans");
        assert!(plain.hopfield.is_none());
        let hw = hop.hopfield.expect("hopfield region");
        // Same dump level and identical addresses for every pre-existing buffer.
        assert_eq!(
            (plain.acc, plain.x, plain.state, plain.logits, plain.xdump),
            (hop.acc, hop.x, hop.state, hop.logits, hop.xdump)
        );
        assert_eq!(hw.zbuf & 0xFF, 0);
        assert!(hw.end <= STACK_ARENA_BASE);
        // The region is owned (excluded from the untouched-WRAM gate).
        for (lo, hi) in hop.untouched_regions() {
            assert!(hi <= hw.zbuf || lo >= hw.zbuf + 0x100, "zbuf untouched?");
            assert!(hi <= hw.ring_head || lo >= hw.end, "scratch untouched?");
        }
        assert!(hop.bytes_allocated >= plain.bytes_allocated + 0x100);
    }

    #[test]
    fn hopfield_roms_require_tmac_packed_and_declare_32kib_sram() {
        let lowered = small_hopfield_lowered(5);
        for lowering in [WeightLowering::V3, WeightLowering::V2Dispatch] {
            let err = build_state_multi_token_rom_lowered(&lowered, 4, lowering)
                .expect_err("Hopfield needs T-MAC projections");
            assert!(err.to_string().contains("TmacPacked"), "{err}");
        }
        let rom = build_state_multi_token_rom_lowered(&lowered, 4, WeightLowering::TmacPacked)
            .expect("Hopfield T-MAC ROM builds");
        assert_eq!((rom.rom[0x0147], rom.rom[0x0149]), (0x1A, 0x03));
        assert!(rom.layout.hopfield.is_some());
        // Hopfield bank: jump table + page-aligned popcount/exp/qsq tables.
        let plan = plan_state_rom_with(
            &lowered,
            rom.layout.clone(),
            0,
            WeightLowering::TmacPacked,
            true,
        )
        .expect("plans");
        let hop = plan.hopfield.as_ref().expect("hopfield plan");
        let bank = &hop.bank_bytes;
        assert_eq!(bank[0], 0xC3, "JP slot 0");
        for b in 0..=255u8 {
            assert_eq!(bank[0x100 + usize::from(b)], b.count_ones() as u8);
        }
        let h = lowered.hopfield.as_ref().expect("lowered hopfield");
        assert_eq!(&bank[0x200..0x300], &h.exp_lut_u8[..]);
        assert_eq!(&bank[0x300..0xB00], &build_qsq_rom0_tables()[..]);
        assert_eq!(hop.placements.q.len(), 2);
        assert_eq!(plan.extras_bank0(), hop.bank + 1);
    }

    #[test]
    fn hopfield_bank_rejects_geometry_the_fixed_kernels_cannot_encode() {
        use crate::state_model_ref::{
            HopfieldGeometry, LogitPaging, synthetic_hopfield_checkpoint,
            synthetic_ternary_norm_moe_state_checkpoint,
        };
        let topo = StateTopology {
            d_model: 48,
            d_ff: 96,
            n_blocks: 5,
            state_slots: 48,
            vocab: 64,
            n_experts: 4,
            logit_paging: LogitPaging::SinglePage,
        };
        // cache_len 129 escapes the two 64-slot SRAM banks.
        let g = HopfieldGeometry {
            cache_len: 129,
            key_bits: 64,
            val_dim: 16,
            n_heads: 4,
            lut_units: 32,
        };
        let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 9)
            .with_hopfield(synthetic_hopfield_checkpoint(48, g, 2, &[2, 4], 9))
            .expect("host accepts L=129");
        let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
        let err = build_state_multi_token_rom_lowered(&lowered, 4, WeightLowering::TmacPacked)
            .expect_err("device rejects L=129");
        assert!(err.to_string().contains("cache_len"), "{err}");
    }
}
