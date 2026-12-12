//! LR35902 backend for the split-head binary-key Hopfield memory
//! (`hopfield-int-semantics.v1`, `experiments/vsa-memory/lr35902_hopfield_spec.md`).
//!
//! Bit-exact twin of [`crate::state_model_ref::LoweredHopfield`] as driven by
//! `IntStateLoweredModel::step`:
//!
//! - **Projections** reuse the existing T-MAC 4x2-bit packed ternary matvec.
//!   `W_k`, `W_v` and every `W_q` stream through ROM0 `hop_mv_d` (the FFN-up
//!   primary + suffix bodies with a runtime row count) against the SAME
//!   `norm24` + `tmac_build_up48` LUT a slot builds once; each `W_o` streams
//!   through ROM0 `hop_mv_o` against a fresh `val_dim / 4`-group primary LUT
//!   built from `r + 128`. All six streams are packed into the shared T-MAC
//!   weight banks right after the MoE experts.
//! - **Ring + retrieval + epilogues** run in ONE dedicated switchable ROM bank
//!   (the Hopfield bank) holding a fixed jump table at `$4000`, a 256-byte
//!   aligned popcount LUT (`$4100`), the exported exp LUT (`$4200`),
//!   quarter-square multiply tables (`$4300..$4AFF`), a copy of the y residual
//!   LUT, per-reader recency-bias rows and precomputed `m_h * s` score tables,
//!   the V/O Q8.8 row scales, and the code.
//! - **KV ring** lives in MBC5 cartridge RAM banks 1 and 2 (32 KiB SRAM): slot
//!   `s` maps to `RAMB = 1 + (s >> 6)`, key `$A000 + 32 * (s & 63)`, value
//!   `$A800 + 64 * (s & 63)`. Every ring routine leaves `RAMB = 0`.
//!
//! Exact integer contracts implemented here:
//!
//! - key/query bits: bit `r` of byte `r >> 3` (LSB-first) iff the signed dot
//!   is `>= 0`;
//! - V/O epilogue: `p = sign(dot) * min(127, rne(|dot| * scale_raw / 256))`
//!   (round half to even, [`crate::state_model_ref::hopfield_scale_to_act`]);
//! - O residual add: `x += sext(y_resid_lut[p + 127])` mod 2^24;
//! - retrieval: XOR/popcount scores `z = m_h * (d_kh - 2 pop) + rb[h, age]`,
//!   signed i16 max, `w = EXP_LUT[min(z_max - z, 255)]` with zero-weight slot
//!   skipping, `den = sum w`, `acc[j] = sum w * v[j]` (i24), and the
//!   mathematical floor `floor((2 acc + den) / (2 den))` for every sign
//!   (negative numerators use `U = -N + D - 1`).

use super::*;
use crate::state_model_ref::{HOPFIELD_EXP_LUT_LEN, LoweredHopfield};

/// HRAM base of the per-head query-byte copy used by the score scan
/// (`$FF80..$FF80 + head_key_bytes`). Disjoint from the T-MAC/norm HRAM
/// scratch at `$FF90..$FFB7`.
pub const HOPFIELD_HRAM_Q: u8 = 0x80;
/// Largest per-head key byte count the HRAM query copy and the u8 `2 * pop`
/// score index support.
const MAX_HEAD_KEY_BYTES: usize = 15;
const MAX_CACHE_SLOTS: usize = 128;
// emit_head_pass doubles the remainder in u24 before subtracting den << 8.
const _: () = assert!(MAX_CACHE_SLOTS * 255 * 2 < 1 << 16);
/// Scalar scratch bytes appended to the Hopfield WRAM region.
const SCRATCH_SCALARS: usize = 48;

// Scalar scratch offsets (relative to `HopfieldWram::scratch`).
const S_S: u16 = 0; // current ring slot
const S_CNT: u16 = 1; // remaining slots in this pass
const S_AGE: u16 = 2; // age of the current slot
const S_ZMAX: u16 = 3; // i16 LE
const S_DEN: u16 = 5; // u16 LE
const S_KOFF: u16 = 7; // head key byte offset within a slot
const S_VOFF: u16 = 8; // head value byte offset within a slot
const S_BIAS: u16 = 9; // u16 pointer: recency bias row
const S_SCORE: u16 = 11; // u16 pointer: score table
const S_OUT: u16 = 13; // u16 pointer: r_i8 output cursor
const S_J: u16 = 15; // normalize channel counter
const S_NEG: u16 = 23; // sign flag
const S_ACCP: u16 = 24; // u16 pointer: accumulator cursor
/// Row count consumed by ROM0 `hop_mv_d` (`TmacTileRows::Mem`).
const S_ROWS: u16 = 34;
const S_DOTP: u16 = 35; // u16 pointer: dot cursor
const S_SCP: u16 = 37; // u16 pointer: scale cursor
const S_XP: u16 = 39; // u16 pointer: output / residual cursor
const S_ROWC: u16 = 41; // row counter

// Hopfield bank pages.
const POP_PAGE: u8 = 0x41;
const EXP_PAGE: u8 = 0x42;
const QLO_PAGE: u8 = 0x43;
const RLO_PAGE: u8 = 0x47;
const YLUT_ADDR: u16 = 0x4B00;
/// MBC5 RAM bank register.
const MBC5_RAMB: u16 = 0x4000;

/// WRAM owned by the Hopfield backend (allocated by
/// [`StateWramLayout::plan_with_hopfield`] after every other buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HopfieldWram {
    /// Page-aligned per-head score buffer: signed i16 `z` at `zbuf + 2 * age`.
    pub zbuf: u16,
    /// Next ring slot to write (`0..cache_len`).
    pub ring_head: u16,
    /// Valid ring entries (`0..=cache_len`).
    pub valid_len: u16,
    /// Packed query bits of the current read (`key_bytes`).
    pub q_bits: u16,
    /// Packed key bits of the current write (`key_bytes`).
    pub k_bits: u16,
    /// Signed `v_i8` until the write completes, then `r_i8` of the last read
    /// (`val_dim` bytes).
    pub vr: u16,
    /// Per-head i24 value accumulators (`3 * d_vh` bytes).
    pub acc: u16,
    /// Scalar scratch (`SCRATCH_SCALARS` bytes).
    pub scratch: u16,
    /// End of the contiguous (non-page) region.
    pub end: u16,
}

impl HopfieldWram {
    pub(crate) fn scratch_len(g: HopfieldGeometry) -> usize {
        2 + 2 * g.key_bytes() + g.val_dim + 3 * g.d_vh() + SCRATCH_SCALARS
    }

    pub(crate) fn at(zbuf: u16, base: u16, g: HopfieldGeometry) -> Self {
        let ring_head = base;
        let valid_len = base + 1;
        let q_bits = base + 2;
        let k_bits = q_bits + g.key_bytes() as u16;
        let vr = k_bits + g.key_bytes() as u16;
        let acc = vr + g.val_dim as u16;
        let scratch = acc + 3 * g.d_vh() as u16;
        let end = scratch + SCRATCH_SCALARS as u16;
        debug_assert_eq!(usize::from(end - base), Self::scratch_len(g));
        Self {
            zbuf,
            ring_head,
            valid_len,
            q_bits,
            k_bits,
            vr,
            acc,
            scratch,
            end,
        }
    }

    fn s(&self, off: u16) -> u16 {
        self.scratch + off
    }
}

/// T-MAC stream placements of the six Hopfield projections.
#[derive(Debug, Clone)]
pub(crate) struct HopfieldPlacements {
    pub(crate) k: V2MatvecPlacement,
    pub(crate) v: V2MatvecPlacement,
    /// One per reader, ascending `after_block`.
    pub(crate) q: Vec<V2MatvecPlacement>,
    pub(crate) o: Vec<V2MatvecPlacement>,
}

/// The Hopfield backend's slice of a [`StateRomPlan`].
pub(crate) struct HopfieldRomPlan {
    /// Dedicated switchable bank holding ring/retrieval code and tables.
    pub(crate) bank: usize,
    pub(crate) bank_bytes: Vec<u8>,
    pub(crate) placements: HopfieldPlacements,
    pub(crate) write_after_block: usize,
    pub(crate) reader_blocks: Vec<usize>,
    pub(crate) key_bits: usize,
    pub(crate) val_dim: usize,
}

impl HopfieldRomPlan {
    pub(crate) fn new(
        h: &LoweredHopfield,
        bank: usize,
        bank_bytes: Vec<u8>,
        placements: HopfieldPlacements,
    ) -> Self {
        Self {
            bank,
            bank_bytes,
            placements,
            write_after_block: h.write_after_block,
            reader_blocks: h.readers.iter().map(|r| r.after_block).collect(),
            key_bits: h.geometry.key_bits,
            val_dim: h.geometry.val_dim,
        }
    }

    fn reader_at(&self, block: usize) -> Option<usize> {
        self.reader_blocks.iter().position(|&b| b == block)
    }

    fn n_readers(&self) -> usize {
        self.reader_blocks.len()
    }
}

// Fixed Hopfield-bank entry points (3-byte JP slots from `$4000`).
const E_PACK_K: u16 = 0x4000;
const E_PACK_Q: u16 = 0x4003;
const E_QUANT_V: u16 = 0x4006;
const E_WRITE: u16 = 0x4009;
fn e_read(r: usize) -> u16 {
    0x400C + 3 * r as u16
}
fn e_apply_o(r: usize, n_readers: usize) -> u16 {
    0x400C + 3 * (n_readers + r) as u16
}

fn unsupported(detail: String) -> ModelRomError {
    ModelRomError::UnsupportedTopology { detail }
}

/// Planning-time gate: every feature the fixed kernels cannot encode fails
/// here, before any byte is emitted.
pub(crate) fn validate_device_support(
    model: &IntStateLoweredModel,
    layout: &StateWramLayout,
    lowering: WeightLowering,
) -> Result<(), ModelRomError> {
    let h = model.hopfield.as_ref().expect("caller checked");
    let g = h.geometry;
    let t = model.topology;
    if lowering != WeightLowering::TmacPacked {
        return Err(unsupported(format!(
            "Hopfield memory requires TmacPacked weight lowering (got {lowering:?})"
        )));
    }
    if layout.hopfield.is_none() {
        return Err(unsupported(
            "Hopfield memory requires a WRAM layout planned with StateWramLayout::plan_for_model \
             (this ROM builder does not reserve the Hopfield scratch region)"
                .to_string(),
        ));
    }
    let hkb = g.head_key_bytes();
    let checks: [(bool, String); 7] = [
        (
            g.key_bits.is_multiple_of(8) && (8..=248).contains(&g.key_bits),
            format!("key_bits {} must be a multiple of 8 in 8..=248", g.key_bits),
        ),
        (
            (1..=MAX_HEAD_KEY_BYTES).contains(&hkb),
            format!("head key bytes {hkb} outside 1..={MAX_HEAD_KEY_BYTES}"),
        ),
        (
            g.val_dim.is_multiple_of(4) && (4..=64).contains(&g.val_dim),
            format!("val_dim {} must be a multiple of 4 in 4..=64", g.val_dim),
        ),
        (
            (1..=MAX_CACHE_SLOTS).contains(&g.cache_len),
            format!(
                "cache_len {} outside 1..=128 (two 64-slot SRAM banks)",
                g.cache_len
            ),
        ),
        (
            h.readers.len() <= 8,
            format!("{} readers exceed the 8-slot jump table", h.readers.len()),
        ),
        (
            t.d_model <= 255,
            format!("d_model {} exceeds the u8 O row counter", t.d_model),
        ),
        (
            h.exp_lut_u8.len() == HOPFIELD_EXP_LUT_LEN,
            "exp LUT must have 256 entries".to_string(),
        ),
    ];
    for (ok, why) in checks {
        if !ok {
            return Err(unsupported(format!("Hopfield device geometry: {why}")));
        }
    }
    Ok(())
}

fn layer_of(
    rows: usize,
    cols: usize,
    w: &[i8],
) -> Result<crate::model_ref::TernaryLayer, ModelRomError> {
    crate::model_ref::TernaryLayer::new(rows, cols, w.to_vec(), vec![256; rows])
        .map_err(|e| unsupported(format!("Hopfield sign projection: {e}")))
}

/// Pack `W_k`, `W_v`, then per reader `W_q`, `W_o` into the shared T-MAC
/// weight banks (after the FFN streams; existing placements are unchanged).
pub(crate) fn pack_hopfield_streams(
    packer: &mut TmacBankPacker,
    h: &LoweredHopfield,
    d_model: usize,
    rank3: &[u8; 81],
) -> Result<HopfieldPlacements, ModelRomError> {
    let g = h.geometry;
    let k = pack_tmac_up_layer(packer, &layer_of(g.key_bits, d_model, &h.w_k)?, rank3);
    let v = pack_tmac_up_layer(packer, &h.w_v, rank3);
    let mut q = Vec::with_capacity(h.readers.len());
    let mut o = Vec::with_capacity(h.readers.len());
    for r in &h.readers {
        q.push(pack_tmac_up_layer(
            packer,
            &layer_of(g.key_bits, d_model, &r.w_q)?,
            rank3,
        ));
        o.push(pack_tmac_up_layer(packer, &r.w_o, rank3));
    }
    Ok(HopfieldPlacements { k, v, q, o })
}

// ---------------------------------------------------------------------------
// tiny instruction helpers
// ---------------------------------------------------------------------------

const RA: Reg8 = Reg8::A;
const RB: Reg8 = Reg8::B;
const RC: Reg8 = Reg8::C;
const RD: Reg8 = Reg8::D;
const RE: Reg8 = Reg8::E;
const RH: Reg8 = Reg8::H;
const RL: Reg8 = Reg8::L;

fn r(x: Reg8) -> AluSrc8 {
    AluSrc8::Reg(x)
}
fn imm(x: u8) -> AluSrc8 {
    AluSrc8::Imm(x)
}
const HLI: AluSrc8 = AluSrc8::HlIndirect;

fn add(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::AddA { src: s });
}
fn adc(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::AdcA { src: s });
}
fn sub(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::SubA { src: s });
}
fn sbc(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::SbcA { src: s });
}
fn and(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::AndA { src: s });
}
fn or(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::OrA { src: s });
}
fn xor(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::XorA { src: s });
}
fn cp(a: &mut ModelAsm, s: AluSrc8) {
    a.i(Instr::CpA { src: s });
}
fn inc(a: &mut ModelAsm, x: Reg8) {
    a.i(Instr::Inc8 {
        dst: IncDec8Target::Reg(x),
    });
}
fn dec(a: &mut ModelAsm, x: Reg8) {
    a.i(Instr::Dec8 {
        dst: IncDec8Target::Reg(x),
    });
}
fn inc16(a: &mut ModelAsm, x: Reg16Data) {
    a.i(Instr::Inc16 { dst: x });
}
fn dec16(a: &mut ModelAsm, x: Reg16Data) {
    a.i(Instr::Dec16 { dst: x });
}
fn ld_r_hl(a: &mut ModelAsm, x: Reg8) {
    a.i(Instr::Ld8RegFromHl { dst: x });
}
fn ld_hl_r(a: &mut ModelAsm, x: Reg8) {
    a.i(Instr::Ld8HlFromReg { src: x });
}
fn ld_a_ind(a: &mut ModelAsm, s: Reg16Addr) {
    a.i(Instr::LdAFromReg16Addr { src: s });
}
fn ld_ind_a(a: &mut ModelAsm, d: Reg16Addr) {
    a.i(Instr::LdReg16AddrFromA { dst: d });
}
fn ret(a: &mut ModelAsm) {
    a.i(Instr::Ret { cond: None });
}
fn push(a: &mut ModelAsm, x: Reg16Stack) {
    a.i(Instr::Push { src: x });
}
fn pop(a: &mut ModelAsm, x: Reg16Stack) {
    a.i(Instr::Pop { dst: x });
}
fn add_hl_hl(a: &mut ModelAsm, n: usize) {
    for _ in 0..n {
        a.i(Instr::AddHl { src: Reg16Data::HL });
    }
}
fn call_abs(a: &mut ModelAsm, addr: u16) {
    a.i(Instr::Call { cond: None, addr });
}

/// `lo = [addr]; hi = [addr + 1]` (clobbers A).
fn ld16_mem(a: &mut ModelAsm, lo: Reg8, hi: Reg8, addr: u16) {
    a_from(a, addr);
    ld_rr(a, lo, RA);
    a_from(a, addr + 1);
    ld_rr(a, hi, RA);
}

/// `[addr] = lo; [addr + 1] = hi` (clobbers A).
fn st16_mem(a: &mut ModelAsm, addr: u16, lo: Reg8, hi: Reg8) {
    ld_rr(a, RA, lo);
    a_to(a, addr);
    ld_rr(a, RA, hi);
    a_to(a, addr + 1);
}

fn st16_imm(a: &mut ModelAsm, addr: u16, value: u16) {
    ld_r_imm(a, RA, value as u8);
    a_to(a, addr);
    ld_r_imm(a, RA, (value >> 8) as u8);
    a_to(a, addr + 1);
}

fn st16_label(a: &mut ModelAsm, addr: u16, label: &str) {
    a.ld16_label(Reg16Data::HL, label, 0);
    st16_mem(a, addr, RL, RH);
}

/// `[addr] += k` (u16 LE, clobbers A).
fn add16_mem_imm(a: &mut ModelAsm, addr: u16, k: u8) {
    a_from(a, addr);
    add(a, imm(k));
    a_to(a, addr);
    a_from(a, addr + 1);
    adc(a, imm(0));
    a_to(a, addr + 1);
}

/// `[HL..HL+2] += sext(DE)` (i24 wrapping), leaving HL past the lane.
fn add_sext_de_to_hl24(a: &mut ModelAsm) {
    let pos = a.fresh("hb_sx");
    ld_r_hl(a, RA);
    add(a, r(RE));
    ld_ind_a(a, Reg16Addr::Hli);
    ld_r_hl(a, RA);
    adc(a, r(RD));
    ld_ind_a(a, Reg16Addr::Hli);
    ld_r_hl(a, RA);
    adc(a, imm(0));
    a.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(RD),
    });
    a.jr(Some(Cond::Z), &pos);
    dec(a, RA);
    a.label(&pos);
    ld_ind_a(a, Reg16Addr::Hli);
}

/// `A = A == 0 ? L - 1 : A - 1` (ring predecessor).
fn ring_pred(a: &mut ModelAsm, cache_len: usize) {
    let nz = a.fresh("hb_pred");
    or(a, r(RA));
    a.jr(Some(Cond::NZ), &nz);
    ld_r_imm(a, RA, cache_len as u8);
    a.label(&nz);
    dec(a, RA);
}

// ---------------------------------------------------------------------------
// Hopfield ROMX bank
// ---------------------------------------------------------------------------

fn popcount_table() -> Vec<u8> {
    (0..=255u8).map(|b| b.count_ones() as u8).collect()
}

/// Build the dedicated Hopfield ROMX bank payload (entered at `$4000`).
pub(crate) fn build_hopfield_bank(
    model: &IntStateLoweredModel,
    layout: &StateWramLayout,
) -> Result<Vec<u8>, ModelRomError> {
    let h = model.hopfield.as_ref().expect("caller checked");
    let hw = layout.hopfield.expect("validated layout");
    let g = h.geometry;
    let t = model.topology;
    let n_readers = h.readers.len();
    let n_heads = g.n_heads;
    let hkb = g.head_key_bytes();
    let d_vh = g.d_vh();
    let d_kh = g.d_kh();
    let cache_len = g.cache_len;
    let s = |off: u16| hw.s(off);

    let mut asm = ModelAsm::new(CHUNK_ENTRY);
    let a = &mut asm;

    // --- fixed jump table ---
    a.jp(None, "hb_pack_k");
    a.jp(None, "hb_pack_q");
    a.jp(None, "hb_quant_v");
    a.jp(None, "hb_write");
    for rd in 0..n_readers {
        a.jp(None, &format!("hb_read_{rd}"));
    }
    for rd in 0..n_readers {
        a.jp(None, &format!("hb_apply_o_{rd}"));
    }
    let jt = 3 * (4 + 2 * n_readers);
    a.bytes(vec![0u8; 0x100 - jt]);
    // --- page-aligned tables ---
    a.label("hb_pop");
    a.bytes(popcount_table()); // $4100
    a.label("hb_exp");
    a.bytes(h.exp_lut_u8.to_vec()); // $4200
    a.label("hb_qsq");
    a.bytes(build_qsq_rom0_tables()); // $4300..$4AFF
    a.label("hb_ylut");
    let mut y = Vec::with_capacity(2 * model.y_resid_lut.len());
    for v in &model.y_resid_lut {
        y.extend_from_slice(&v.to_le_bytes());
    }
    a.bytes(y); // $4B00
    for (rd, reader) in h.readers.iter().enumerate() {
        for hd in 0..n_heads {
            a.label(&format!("hb_bias_{rd}_{hd}"));
            a.bytes(
                reader.recency_bias_i8[hd * cache_len..(hd + 1) * cache_len]
                    .iter()
                    .map(|&b| b as u8)
                    .collect(),
            );
            a.label(&format!("hb_score_{rd}_{hd}"));
            let m = i32::from(reader.score_mult_u8[hd]);
            let mut tbl = Vec::with_capacity(2 * (d_kh + 1));
            for pop in 0..=d_kh as i32 {
                let z = m * (d_kh as i32 - 2 * pop);
                tbl.extend_from_slice(&(z as i16).to_le_bytes());
            }
            a.bytes(tbl);
        }
    }
    a.label("hb_vscale");
    let mut vs = Vec::with_capacity(2 * g.val_dim);
    for row in 0..g.val_dim {
        vs.extend_from_slice(&h.w_v.scale_raw(row).to_le_bytes());
    }
    a.bytes(vs);
    for (rd, reader) in h.readers.iter().enumerate() {
        a.label(&format!("hb_oscale_{rd}"));
        let mut os = Vec::with_capacity(2 * t.d_model);
        for row in 0..t.d_model {
            os.extend_from_slice(&reader.w_o.scale_raw(row).to_le_bytes());
        }
        a.bytes(os);
    }

    // --- sign packing: l.acc i16 rows -> LSB-first bits (acc >= 0 -> 1) ---
    for (label, dst) in [("hb_pack_k", hw.k_bits), ("hb_pack_q", hw.q_bits)] {
        a.label(label);
        ld16(a, Reg16Data::HL, layout.acc + 1);
        ld16(a, Reg16Data::DE, dst);
        ld_r_imm(a, RC, g.key_bytes() as u8);
        let byte_l = a.fresh("hb_pk_byte");
        let bit_l = a.fresh("hb_pk_bit");
        a.label(&byte_l);
        ld_r_imm(a, RB, 8);
        a.label(&bit_l);
        ld_r_hl(a, RA);
        inc16(a, Reg16Data::HL);
        inc16(a, Reg16Data::HL);
        add(a, r(RA)); // carry = sign
        a.i(Instr::Ccf); // carry = (dot >= 0)
        ld_a_ind(a, Reg16Addr::DE);
        a.i(Instr::Rra);
        ld_ind_a(a, Reg16Addr::DE);
        dec(a, RB);
        a.jr(Some(Cond::NZ), &bit_l);
        inc16(a, Reg16Data::DE);
        dec(a, RC);
        a.jr(Some(Cond::NZ), &byte_l);
        ret(a);
    }

    emit_bank_arith(a);

    // --- V quantize: l.acc dots -> vr (signed Int8 codes) ---
    a.label("hb_quant_v");
    st16_imm(a, s(S_DOTP), layout.acc);
    st16_label(a, s(S_SCP), "hb_vscale");
    st16_imm(a, s(S_XP), hw.vr);
    ld_r_imm(a, RA, g.val_dim as u8);
    a_to(a, s(S_ROWC));
    a.label("hb_qv_loop");
    ld16_mem(a, RL, RH, s(S_DOTP));
    ld16_mem(a, RE, RD, s(S_SCP));
    a.call("hb_proj");
    ld_rr(a, RB, RA);
    ld16_mem(a, RL, RH, s(S_XP));
    ld_hl_r(a, RB);
    inc16(a, Reg16Data::HL);
    st16_mem(a, s(S_XP), RL, RH);
    add16_mem_imm(a, s(S_DOTP), 2);
    add16_mem_imm(a, s(S_SCP), 2);
    a_from(a, s(S_ROWC));
    dec(a, RA);
    a_to(a, s(S_ROWC));
    a.jp(Some(Cond::NZ), "hb_qv_loop");
    ret(a);

    // --- O apply: l.acc dots -> RNE p -> x += sext(y_resid_lut[p + 127]) ---
    for rd in 0..n_readers {
        let loop_l = format!("hb_ao_loop_{rd}");
        a.label(&format!("hb_apply_o_{rd}"));
        st16_imm(a, s(S_DOTP), layout.acc);
        st16_label(a, s(S_SCP), &format!("hb_oscale_{rd}"));
        st16_imm(a, s(S_XP), layout.x);
        ld_r_imm(a, RA, t.d_model as u8);
        a_to(a, s(S_ROWC));
        a.label(&loop_l);
        ld16_mem(a, RL, RH, s(S_DOTP));
        ld16_mem(a, RE, RD, s(S_SCP));
        a.call("hb_proj");
        add(a, imm(127));
        ld_rr(a, RL, RA);
        ld_r_imm(a, RH, 0);
        add_hl_hl(a, 1);
        ld16(a, Reg16Data::DE, YLUT_ADDR);
        a.i(Instr::AddHl { src: Reg16Data::DE });
        ld_r_hl(a, RE);
        inc16(a, Reg16Data::HL);
        ld_r_hl(a, RD);
        ld16_mem(a, RL, RH, s(S_XP));
        add_sext_de_to_hl24(a);
        st16_mem(a, s(S_XP), RL, RH);
        add16_mem_imm(a, s(S_DOTP), 2);
        add16_mem_imm(a, s(S_SCP), 2);
        a_from(a, s(S_ROWC));
        dec(a, RA);
        a_to(a, s(S_ROWC));
        a.jp(Some(Cond::NZ), &loop_l);
        ret(a);
    }

    // --- slot address: A = slot -> RAMB = 1 + (s >> 6), HL = key, DE = value ---
    a.label("hb_slot_addr");
    ld_rr(a, RC, RA);
    a.i(Instr::Rlca);
    a.i(Instr::Rlca);
    and(a, imm(1));
    inc(a, RA);
    a_to(a, MBC5_RAMB);
    ld_rr(a, RA, RC);
    and(a, imm(63));
    ld_rr(a, RC, RA);
    ld_rr(a, RL, RA);
    ld_r_imm(a, RH, 0);
    add_hl_hl(a, 5);
    ld_rr(a, RA, RH);
    add(a, imm(0xA0));
    ld_rr(a, RH, RA);
    push(a, Reg16Stack::HL);
    ld_rr(a, RL, RC);
    ld_r_imm(a, RH, 0);
    add_hl_hl(a, 6);
    ld_rr(a, RA, RH);
    add(a, imm(0xA8));
    ld_rr(a, RD, RA);
    ld_rr(a, RE, RL);
    pop(a, Reg16Stack::HL);
    ret(a);

    // --- write: copy K then V into slot ring_head, publish metadata ---
    a.label("hb_write");
    a_from(a, hw.ring_head);
    a.call("hb_slot_addr");
    push(a, Reg16Stack::DE);
    ld16(a, Reg16Data::DE, hw.k_bits);
    ld_r_imm(a, RB, g.key_bytes() as u8);
    a.label("hb_wr_k");
    ld_a_ind(a, Reg16Addr::DE);
    inc16(a, Reg16Data::DE);
    ld_ind_a(a, Reg16Addr::Hli);
    dec(a, RB);
    a.jr(Some(Cond::NZ), "hb_wr_k");
    pop(a, Reg16Stack::HL);
    ld16(a, Reg16Data::DE, hw.vr);
    ld_r_imm(a, RB, g.val_dim as u8);
    a.label("hb_wr_v");
    ld_a_ind(a, Reg16Addr::DE);
    inc16(a, Reg16Data::DE);
    ld_ind_a(a, Reg16Addr::Hli);
    dec(a, RB);
    a.jr(Some(Cond::NZ), "hb_wr_v");
    a_from(a, hw.ring_head);
    inc(a, RA);
    cp(a, imm(cache_len as u8));
    a.jr(Some(Cond::NZ), "hb_wr_nowrap");
    xor(a, r(RA));
    a.label("hb_wr_nowrap");
    a_to(a, hw.ring_head);
    a_from(a, hw.valid_len);
    cp(a, imm(cache_len as u8));
    a.jr(Some(Cond::NC), "hb_wr_full");
    inc(a, RA);
    a_to(a, hw.valid_len);
    a.label("hb_wr_full");
    xor(a, r(RA));
    a_to(a, MBC5_RAMB);
    ret(a);

    // --- scan cursor: newest-first over valid_len slots ---
    a.label("hb_scan_init");
    a_from(a, hw.ring_head);
    ring_pred(a, cache_len);
    a_to(a, s(S_S));
    a_from(a, hw.valid_len);
    a_to(a, s(S_CNT));
    xor(a, r(RA));
    a_to(a, s(S_AGE));
    ret(a);
    a.label("hb_scan_next"); // Z set when the pass is complete
    ld16(a, Reg16Data::HL, s(S_AGE));
    a.i(Instr::Inc8 {
        dst: IncDec8Target::HlIndirect,
    });
    a_from(a, s(S_S));
    ring_pred(a, cache_len);
    a_to(a, s(S_S));
    ld16(a, Reg16Data::HL, s(S_CNT));
    a.i(Instr::Dec8 {
        dst: IncDec8Target::HlIndirect,
    });
    ret(a);

    emit_head_pass(a, layout, &hw, hkb, d_vh);

    // --- readers ---
    for rd in 0..n_readers {
        let ne = format!("hb_rd_ne_{rd}");
        let fin = format!("hb_rd_fin_{rd}");
        let zl = format!("hb_rd_z_{rd}");
        let al = format!("hb_rd_act_{rd}");
        a.label(&format!("hb_read_{rd}"));
        a_from(a, hw.valid_len);
        or(a, r(RA));
        a.jp(Some(Cond::NZ), &ne);
        ld16(a, Reg16Data::HL, hw.vr);
        ld_r_imm(a, RB, g.val_dim as u8);
        xor(a, r(RA));
        a.label(&zl);
        ld_ind_a(a, Reg16Addr::Hli);
        dec(a, RB);
        a.jr(Some(Cond::NZ), &zl);
        a.jp(None, &fin);
        a.label(&ne);
        for hd in 0..n_heads {
            ld_r_imm(a, RA, (hd * hkb) as u8);
            a_to(a, s(S_KOFF));
            ld_r_imm(a, RA, (hd * d_vh) as u8);
            a_to(a, s(S_VOFF));
            st16_label(a, s(S_BIAS), &format!("hb_bias_{rd}_{hd}"));
            st16_label(a, s(S_SCORE), &format!("hb_score_{rd}_{hd}"));
            st16_imm(a, s(S_OUT), hw.vr + (hd * d_vh) as u16);
            for b in 0..hkb {
                a_from(a, hw.q_bits + (hd * hkb + b) as u16);
                a.i(Instr::LdHighDirectFromA {
                    offset: HighDirectOffset::new(HOPFIELD_HRAM_Q + b as u8),
                });
            }
            a.call("hb_head_pass");
        }
        a.label(&fin);
        // r_i8 -> l.act as u8 zero-point-128 codes for the W_o LUT build.
        ld16(a, Reg16Data::HL, hw.vr);
        ld16(a, Reg16Data::DE, layout.act);
        ld_r_imm(a, RB, g.val_dim as u8);
        a.label(&al);
        ld_a_ind(a, Reg16Addr::Hli);
        xor(a, imm(0x80));
        ld_ind_a(a, Reg16Addr::DE);
        inc16(a, Reg16Data::DE);
        dec(a, RB);
        a.jr(Some(Cond::NZ), &al);
        xor(a, r(RA));
        a_to(a, MBC5_RAMB);
        ret(a);
    }

    let (bytes, labels) = asm.finish()?;
    for (name, want) in [
        ("hb_pop", 0x4100u16),
        ("hb_exp", 0x4200),
        ("hb_qsq", 0x4300),
        ("hb_ylut", YLUT_ADDR),
    ] {
        if labels[name] != want {
            return Err(unsupported(format!(
                "Hopfield bank table {name} at {:#06x}, expected {want:#06x}",
                labels[name]
            )));
        }
    }
    if labels["hb_pack_k"] < YLUT_ADDR {
        return Err(unsupported("Hopfield bank tables overlap".to_string()));
    }
    if bytes.len() > BANK_BYTES {
        return Err(unsupported(format!(
            "Hopfield bank needs {} bytes, exceeds one 16 KiB ROM bank",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Shared bank arithmetic: `hb_mul8` (quarter squares) and the
/// exact RNE projection epilogue `hb_proj`.
fn emit_bank_arith(a: &mut ModelAsm) {
    // hb_mul8: B = x, C = y -> DE = x * y = Q[x + y] - R[x + ~y]; clobbers A, HL.
    a.label("hb_mul8");
    ld_rr(a, RA, RB);
    add(a, r(RC));
    ld_rr(a, RL, RA);
    ld_r_imm(a, RA, QLO_PAGE);
    adc(a, imm(0));
    ld_rr(a, RH, RA);
    ld_r_hl(a, RE);
    inc(a, RH);
    inc(a, RH);
    ld_r_hl(a, RD);
    ld_rr(a, RA, RC);
    a.i(Instr::Cpl);
    add(a, r(RB));
    ld_rr(a, RL, RA);
    ld_r_imm(a, RA, RLO_PAGE);
    adc(a, imm(0));
    ld_rr(a, RH, RA);
    ld_rr(a, RA, RE);
    sub(a, HLI);
    ld_rr(a, RE, RA);
    inc(a, RH);
    inc(a, RH);
    ld_rr(a, RA, RD);
    sbc(a, HLI);
    ld_rr(a, RD, RA);
    ret(a);

    // hb_proj: HL -> i16 dot, DE -> u16 Q8.8 scale; A = signed Int8 code
    //   p = sign(dot) * min(127, rne(|dot| * scale / 256)).
    a.label("hb_proj");
    ld_a_ind(a, Reg16Addr::Hli);
    ld_rr(a, RC, RA);
    ld_r_hl(a, RB);
    ld_a_ind(a, Reg16Addr::DE);
    ld_rr(a, RL, RA);
    inc16(a, Reg16Data::DE);
    ld_a_ind(a, Reg16Addr::DE);
    ld_rr(a, RH, RA);
    // HL = scale. Take the magnitude in BC and save the sign in flags.
    a.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(RB),
    });
    push(a, Reg16Stack::AF);
    a.jr(Some(Cond::Z), "hb_pj_pos");
    xor(a, r(RA));
    sub(a, r(RC));
    ld_rr(a, RC, RA);
    ld_r_imm(a, RA, 0);
    sbc(a, r(RB));
    ld_rr(a, RB, RA);
    a.label("hb_pj_pos");
    // Arrange byte multiplier in B, word in H:C. If neither operand
    // fits a byte, the product is at least 65536 and always saturates.
    ld_rr(a, RA, RH);
    or(a, r(RA));
    a.jr(Some(Cond::NZ), "hb_pj_wide");
    ld_rr(a, RH, RB);
    ld_rr(a, RB, RL);
    a.jr(None, "hb_pj_mul");
    a.label("hb_pj_wide");
    ld_rr(a, RA, RB);
    or(a, r(RA));
    a.jr(Some(Cond::NZ), "hb_pj_sat");
    ld_rr(a, RB, RC);
    ld_rr(a, RC, RL);
    a.label("hb_pj_mul");
    push(a, Reg16Stack::HL);
    a.call("hb_mul8");
    pop(a, Reg16Stack::HL);
    ld_rr(a, RA, RH);
    or(a, r(RA));
    a.jr(Some(Cond::Z), "hb_pj_round");
    ld_rr(a, RC, RH);
    push(a, Reg16Stack::DE);
    a.call("hb_mul8");
    pop(a, Reg16Stack::HL);
    ld_rr(a, RA, RD);
    or(a, r(RA));
    a.jr(Some(Cond::NZ), "hb_pj_sat");
    ld_rr(a, RA, RE);
    add(a, r(RH));
    a.jr(Some(Cond::C), "hb_pj_sat");
    ld_rr(a, RD, RA);
    ld_rr(a, RE, RL);
    a.label("hb_pj_round");
    ld_rr(a, RA, RD);
    cp(a, imm(127));
    a.jr(Some(Cond::NC), "hb_pj_sat");
    ld_rr(a, RB, RD);
    ld_rr(a, RA, RE);
    cp(a, imm(0x81));
    a.jr(Some(Cond::NC), "hb_pj_up");
    cp(a, imm(0x80));
    a.jr(Some(Cond::NZ), "hb_pj_done");
    a.i(Instr::Bit {
        bit: BitIndex::B0,
        target: CbTarget::Reg(RB),
    });
    a.jr(Some(Cond::Z), "hb_pj_done");
    a.label("hb_pj_up");
    inc(a, RB);
    a.label("hb_pj_done");
    ld_rr(a, RA, RB);
    a.jr(None, "hb_pj_sign");
    a.label("hb_pj_sat");
    ld_r_imm(a, RA, 127);
    a.label("hb_pj_sign");
    ld_rr(a, RB, RA);
    pop(a, Reg16Stack::AF);
    ld_rr(a, RA, RB);
    a.i(Instr::Ret {
        cond: Some(Cond::Z),
    });
    a.i(Instr::Cpl);
    inc(a, RA);
    ret(a);
}

/// `hb_head_pass`: one head of one reader (parameters in scratch, query
/// bytes in HRAM). Pass 1 scores every valid slot newest-first and tracks the
/// signed max; pass 2 weights them through the exp LUT, skipping zero weights,
/// accumulating `den` and i24 `w * v`; finally the exact floor division.
fn emit_head_pass(
    a: &mut ModelAsm,
    layout: &StateWramLayout,
    hw: &HopfieldWram,
    hkb: usize,
    d_vh: usize,
) {
    let s = |off: u16| hw.s(off);
    let zpage = (hw.zbuf >> 8) as u8;
    a.label("hb_head_pass");
    a.call("hb_scan_init");
    st16_imm(a, s(S_ZMAX), 0x8000);
    // ---- pass 1: scores + signed max ----
    a.label("hb_p1");
    a_from(a, s(S_S));
    a.call("hb_slot_addr");
    a_from(a, s(S_KOFF));
    add(a, r(RL));
    ld_rr(a, RL, RA);
    ld_r_imm(a, RB, POP_PAGE);
    ld_r_imm(a, RD, 0);
    for b in 0..hkb {
        a.i(Instr::LdAFromHighDirect {
            offset: HighDirectOffset::new(HOPFIELD_HRAM_Q + b as u8),
        });
        xor(a, HLI);
        inc(a, RL);
        ld_rr(a, RC, RA);
        ld_a_ind(a, Reg16Addr::BC);
        add(a, r(RD));
        ld_rr(a, RD, RA);
    }
    // DE = score[2 * pop]
    ld_rr(a, RA, RD);
    add(a, r(RA));
    ld_rr(a, RC, RA);
    ld_r_imm(a, RB, 0);
    ld16_mem(a, RL, RH, s(S_SCORE));
    a.i(Instr::AddHl { src: Reg16Data::BC });
    ld_r_hl(a, RE);
    inc16(a, Reg16Data::HL);
    ld_r_hl(a, RD);
    // BC = sext(bias[age])
    ld16_mem(a, RL, RH, s(S_BIAS));
    a_from(a, s(S_AGE));
    add(a, r(RL));
    ld_rr(a, RL, RA);
    ld_rr(a, RA, RH);
    adc(a, imm(0));
    ld_rr(a, RH, RA);
    ld_r_hl(a, RA);
    ld_rr(a, RC, RA);
    add(a, r(RA));
    sbc(a, r(RA));
    ld_rr(a, RB, RA);
    // DE = z = score + bias
    ld_rr(a, RA, RE);
    add(a, r(RC));
    ld_rr(a, RE, RA);
    ld_rr(a, RA, RD);
    adc(a, r(RB));
    ld_rr(a, RD, RA);
    // zbuf[age] = z
    a_from(a, s(S_AGE));
    add(a, r(RA));
    ld_rr(a, RL, RA);
    ld_r_imm(a, RH, zpage);
    ld_hl_r(a, RE);
    inc(a, RL);
    ld_hl_r(a, RD);
    // signed max: compare (hi ^ $80, lo) unsigned
    a_from(a, s(S_ZMAX + 1));
    xor(a, imm(0x80));
    ld_rr(a, RB, RA);
    ld_rr(a, RA, RD);
    xor(a, imm(0x80));
    cp(a, r(RB));
    a.jr(Some(Cond::C), "hb_p1_nomax");
    a.jr(Some(Cond::NZ), "hb_p1_max");
    a_from(a, s(S_ZMAX));
    ld_rr(a, RB, RA);
    ld_rr(a, RA, RE);
    cp(a, r(RB));
    a.jr(Some(Cond::C), "hb_p1_nomax");
    a.label("hb_p1_max");
    st16_mem(a, s(S_ZMAX), RE, RD);
    a.label("hb_p1_nomax");
    a.call("hb_scan_next");
    a.jp(Some(Cond::NZ), "hb_p1");

    // ---- pass 2: weights, den, i24 value accumulation ----
    ld16(a, Reg16Data::HL, hw.acc);
    ld_r_imm(a, RB, (3 * d_vh) as u8);
    xor(a, r(RA));
    a.label("hb_p2_clr");
    ld_ind_a(a, Reg16Addr::Hli);
    dec(a, RB);
    a.jr(Some(Cond::NZ), "hb_p2_clr");
    a_to(a, s(S_DEN));
    a_to(a, s(S_DEN + 1));
    a.call("hb_scan_init");
    a.label("hb_p2");
    a_from(a, s(S_AGE));
    add(a, r(RA));
    ld_rr(a, RL, RA);
    ld_r_imm(a, RH, zpage);
    ld_r_hl(a, RE);
    inc(a, RL);
    ld_r_hl(a, RD);
    // t = z_max - z (u16, >= 0); index = t > 255 ? 255 : t
    a_from(a, s(S_ZMAX));
    sub(a, r(RE));
    ld_rr(a, RE, RA);
    a_from(a, s(S_ZMAX + 1));
    sbc(a, r(RD));
    a.jr(Some(Cond::Z), "hb_p2_lo");
    ld_r_imm(a, RE, 0xFF);
    a.label("hb_p2_lo");
    ld_r_imm(a, RH, EXP_PAGE);
    ld_rr(a, RL, RE);
    ld_r_hl(a, RA);
    or(a, r(RA));
    a.jp(Some(Cond::Z), "hb_p2_skip");
    ld_rr(a, RB, RA); // w
    ld16(a, Reg16Data::HL, s(S_DEN));
    add(a, HLI);
    ld_ind_a(a, Reg16Addr::Hli);
    ld_r_hl(a, RA);
    adc(a, imm(0));
    ld_hl_r(a, RA);
    push(a, Reg16Stack::BC);
    a_from(a, s(S_S));
    a.call("hb_slot_addr");
    pop(a, Reg16Stack::BC);
    a_from(a, s(S_VOFF));
    add(a, r(RE));
    ld_rr(a, RE, RA);
    ld16(a, Reg16Data::HL, hw.acc);
    for _ in 0..d_vh {
        // DE = value cursor (64-byte slot, INC E safe), HL = acc lane, B = w.
        let pos = a.fresh("hb_mac_pos");
        ld_a_ind(a, Reg16Addr::DE);
        inc(a, RE);
        push(a, Reg16Stack::DE);
        push(a, Reg16Stack::HL);
        ld_rr(a, RC, RA); // C = v (two's complement byte)
        add(a, r(RB));
        ld_rr(a, RL, RA);
        ld_r_imm(a, RA, QLO_PAGE);
        adc(a, imm(0));
        ld_rr(a, RH, RA);
        ld_r_hl(a, RE);
        inc(a, RH);
        inc(a, RH);
        ld_r_hl(a, RD);
        ld_rr(a, RA, RC);
        a.i(Instr::Cpl);
        add(a, r(RB));
        ld_rr(a, RL, RA);
        ld_r_imm(a, RA, RLO_PAGE);
        adc(a, imm(0));
        ld_rr(a, RH, RA);
        ld_rr(a, RA, RE);
        sub(a, HLI);
        ld_rr(a, RE, RA);
        inc(a, RH);
        inc(a, RH);
        ld_rr(a, RA, RD);
        sbc(a, HLI);
        ld_rr(a, RD, RA); // DE = w * u8(v)
        a.i(Instr::Bit {
            bit: BitIndex::B7,
            target: CbTarget::Reg(RC),
        });
        a.jr(Some(Cond::Z), &pos);
        ld_rr(a, RA, RD);
        sub(a, r(RB));
        ld_rr(a, RD, RA); // signed: w * v = w * u8(v) - 256 * w
        a.label(&pos);
        pop(a, Reg16Stack::HL);
        add_sext_de_to_hl24(a);
        pop(a, Reg16Stack::DE);
    }
    a.label("hb_p2_skip");
    a.call("hb_scan_next");
    a.jp(Some(Cond::NZ), "hb_p2");

    // ---- normalize: r[j] = floor((2 acc + den) / (2 den)) ----
    st16_imm(a, s(S_ACCP), hw.acc);
    ld_r_imm(a, RA, d_vh as u8);
    a_to(a, s(S_J));
    a.label("hb_nl");
    a_from(a, s(S_DEN));
    ld_rr(a, RB, RA);
    a_from(a, s(S_DEN + 1));
    or(a, r(RB));
    a.jr(Some(Cond::NZ), "hb_nl_dnz");
    xor(a, r(RA));
    a.jp(None, "hb_nl_store");
    a.label("hb_nl_dnz");
    ld16_mem(a, RL, RH, s(S_ACCP));
    ld_a_ind(a, Reg16Addr::Hli);
    ld_rr(a, RC, RA);
    ld_a_ind(a, Reg16Addr::Hli);
    ld_rr(a, RB, RA);
    ld_r_hl(a, RE); // E:B:C = acc (i24)
    a.i(Instr::Sla {
        target: CbTarget::Reg(RC),
    });
    a.i(Instr::Rl {
        target: CbTarget::Reg(RB),
    });
    a.i(Instr::Rl {
        target: CbTarget::Reg(RE),
    });
    a_from(a, s(S_DEN));
    add(a, r(RC));
    ld_rr(a, RC, RA);
    a_from(a, s(S_DEN + 1));
    adc(a, r(RB));
    ld_rr(a, RB, RA);
    ld_rr(a, RA, RE);
    adc(a, imm(0));
    ld_rr(a, RE, RA); // E:B:C = N = 2 acc + den (fits i24)
    xor(a, r(RA));
    a_to(a, s(S_NEG));
    a.i(Instr::Bit {
        bit: BitIndex::B7,
        target: CbTarget::Reg(RE),
    });
    a.jr(Some(Cond::Z), "hb_nl_npos");
    ld_r_imm(a, RA, 1);
    a_to(a, s(S_NEG));
    // U = -N + D - 1 (D = 2 den): exact floor via unsigned ceiling division.
    xor(a, r(RA));
    sub(a, r(RC));
    ld_rr(a, RC, RA);
    ld_r_imm(a, RA, 0);
    sbc(a, r(RB));
    ld_rr(a, RB, RA);
    ld_r_imm(a, RA, 0);
    sbc(a, r(RE));
    ld_rr(a, RE, RA);
    ld16_mem(a, RL, RH, s(S_DEN));
    add_hl_hl(a, 1);
    dec16(a, Reg16Data::HL);
    ld_rr(a, RA, RC);
    add(a, r(RL));
    ld_rr(a, RC, RA);
    ld_rr(a, RA, RB);
    adc(a, r(RH));
    ld_rr(a, RB, RA);
    ld_rr(a, RA, RE);
    adc(a, imm(0));
    ld_rr(a, RE, RA);
    a.label("hb_nl_npos");
    // Divide U by 2*den. Double E:HL seven times and conditionally
    // subtract den<<8 = (2*den)<<7 each time. The low bits freed by
    // shifting collect quotient bits. They cannot affect a comparison
    // because the divisor is byte-aligned. U < 128*(2*den), and even
    // twice (32640<<8) fits u24. At the end L & 127 is the quotient.
    ld_rr(a, RH, RB);
    ld_rr(a, RL, RC);
    ld16_mem(a, RC, RB, s(S_DEN));
    for _ in 0..7 {
        let skip = a.fresh("hb_div_skip");
        add_hl_hl(a, 1);
        a.i(Instr::Rl {
            target: CbTarget::Reg(RE),
        });
        ld_rr(a, RA, RH);
        sub(a, r(RC));
        ld_rr(a, RD, RA);
        ld_rr(a, RA, RE);
        sbc(a, r(RB));
        a.jr(Some(Cond::C), &skip);
        ld_rr(a, RE, RA);
        ld_rr(a, RH, RD);
        inc(a, RL);
        a.label(&skip);
    }
    ld_rr(a, RA, RL);
    a.i(Instr::AndA { src: imm(127) });
    ld_rr(a, RC, RA);
    a_from(a, s(S_NEG));
    or(a, r(RA));
    ld_rr(a, RA, RC);
    a.jr(Some(Cond::Z), "hb_nl_store");
    a.i(Instr::Cpl);
    inc(a, RA);
    a.label("hb_nl_store");
    ld_rr(a, RB, RA);
    ld16_mem(a, RL, RH, s(S_OUT));
    ld_hl_r(a, RB);
    inc16(a, Reg16Data::HL);
    st16_mem(a, s(S_OUT), RL, RH);
    a_from(a, s(S_ACCP));
    add(a, imm(3));
    a_to(a, s(S_ACCP));
    a_from(a, s(S_ACCP + 1));
    adc(a, imm(0));
    a_to(a, s(S_ACCP + 1));
    ld16(a, Reg16Data::HL, s(S_J));
    a.i(Instr::Dec8 {
        dst: IncDec8Target::HlIndirect,
    });
    a.jp(Some(Cond::NZ), "hb_nl");
    ret(a);
    let _ = layout;
}

// ---------------------------------------------------------------------------
// ROM0 orchestration
// ---------------------------------------------------------------------------

/// Empty the ring in O(1) (only `ring_head` / `valid_len`; poisoned slot
/// bytes are never read past `valid_len`). Emits nothing without Hopfield.
pub(crate) fn emit_ring_reset(asm: &mut ModelAsm, l: &StateWramLayout) {
    if let Some(hw) = l.hopfield {
        xor(asm, r(RA));
        a_to(asm, hw.ring_head);
        a_to(asm, hw.valid_len);
    }
}

fn hop_of(plan: &StateRomPlan) -> &HopfieldRomPlan {
    plan.hopfield.as_ref().expect("Hopfield plan")
}

fn call_hop(asm: &mut ModelAsm, plan: &StateRomPlan, entry: u16) {
    set_bank(asm, hop_of(plan).bank as u16);
    call_abs(asm, entry);
    super::emit_ui_poll(asm, true);
}

fn lut_bank(plan: &StateRomPlan) -> usize {
    plan.tmac_ffn_lut_bank
        .expect("TmacPacked plan carries tmac_ffn_lut_bank")
}

fn rows_addr(plan: &StateRomPlan) -> u16 {
    plan.layout.hopfield.expect("Hopfield layout").s(S_ROWS)
}

/// `l.acc[0..rows] = W x` for a `d_model`-fan-in projection on the live
/// `tmac_build_up48` LUT.
fn emit_mv_d(asm: &mut ModelAsm, plan: &StateRomPlan, rows: usize, p: V2MatvecPlacement) {
    ld_r_imm(asm, RA, rows as u8);
    a_to(asm, rows_addr(plan));
    emit_tmac_load_placement(asm, p);
    asm.call("hop_mv_d");
}

/// Shared norm + 48-group LUT of the post-block residual.
fn emit_slot_norm(asm: &mut ModelAsm, plan: &StateRomPlan) {
    asm.call("norm24");
    super::emit_ui_poll(asm, true);
    emit_tmac_call_build_up48(asm, lut_bank(plan));
    super::emit_ui_poll(asm, true);
}

/// Writer prefix: K (packed bits) and V (Int8 codes) on the live LUT.
fn emit_writer_kv(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let hop = hop_of(plan);
    emit_mv_d(asm, plan, hop.key_bits, hop.placements.k);
    call_hop(asm, plan, E_PACK_K);
    emit_mv_d(asm, plan, hop.val_dim, hop.placements.v);
    call_hop(asm, plan, E_QUANT_V);
}

/// Reader `rd` query bits on the live LUT.
fn emit_reader_q(asm: &mut ModelAsm, plan: &StateRomPlan, rd: usize) {
    let hop = hop_of(plan);
    emit_mv_d(asm, plan, hop.key_bits, hop.placements.q[rd]);
    call_hop(asm, plan, E_PACK_Q);
}

/// Reader `rd` retrieval, `W_o` on a fresh `val_dim / 4`-group LUT, and the
/// residual add.
fn emit_reader_read_o(asm: &mut ModelAsm, plan: &StateRomPlan, rd: usize) {
    let hop = hop_of(plan);
    call_hop(asm, plan, e_read(rd));
    set_bank(asm, lut_bank(plan) as u16);
    ld16(asm, Reg16Data::HL, plan.layout.act);
    ld_r_imm(asm, RA, (hop.val_dim / 4) as u8);
    call_abs(asm, CHUNK_ENTRY);
    emit_tmac_load_placement(asm, hop.placements.o[rd]);
    asm.call("hop_mv_o");
    call_hop(asm, plan, e_apply_o(rd, hop.n_readers()));
}

/// For the first *non-final* id the whole input state is known. Only the
/// recurrence, one KV write and the UI's router telemetry survive the pass.
/// Keep the normal recurrence and ring writer, and tabulate the intervening
/// pure function of the id. A single-id prompt still needs the full logits.
pub(crate) struct FirstWrite {
    kv_bytes: usize,
    routes: usize,
    rows_per_bank: usize,
    pub(crate) banks: usize,
}

impl FirstWrite {
    pub(crate) fn plan(model: &IntStateLoweredModel, used: usize) -> Option<Self> {
        let hop = model.hopfield.as_ref()?;
        let kv_bytes = hop.geometry.key_bytes() + hop.geometry.val_dim;
        let routes = hop.write_after_block + 1;
        if !model.topology.is_moe() || routes > super::UI_TEL_MAX_BLOCKS {
            return None;
        }
        let rows_per_bank = BANK_BYTES / (kv_bytes + routes);
        let banks = model.topology.vocab.div_ceil(rows_per_bank);
        // Never trade away a generated head tile or enlarge the cartridge.
        (used + banks <= used.next_power_of_two().min(512)).then_some(Self {
            kv_bytes,
            routes,
            rows_per_bank,
            banks,
        })
    }

    pub(crate) fn build(
        &self,
        model: &IntStateLoweredModel,
        learned: Option<&crate::asm_impl_shell::PromptTable>,
    ) -> Vec<Vec<u8>> {
        let mut banks = vec![Vec::new(); self.banks];
        for id in 0..model.topology.vocab {
            let mut ring = model.new_hopfield_state();
            let trace = model.step(id, &mut model.zero_state(), ring.as_mut());
            let write = trace.hopfield.expect("Hopfield").write.expect("one write");
            let bank = &mut banks[id / self.rows_per_bank];
            if let Some(table) = learned {
                let (keys, values) = table.row(id);
                bank.extend_from_slice(keys);
                bank.extend(values.iter().map(|&x| x as u8));
            } else {
                bank.extend(write.k_bits);
                bank.extend(write.v_i8.into_iter().map(|x| x as u8));
            }
            // UI route hints always describe the cold token projection.
            bank.extend(
                trace.selected_experts[..self.routes]
                    .iter()
                    .map(|&x| x as u8),
            );
        }
        banks
    }

    pub(crate) fn emit(&self, asm: &mut ModelAsm, bank0: u16, hw: HopfieldWram, sh: ShellWram) {
        asm.label("hop_first_token");
        asm.call("advance_state");
        // Divide the u16 id by the number of whole records per bank.
        // ADD HL,BC sets carry exactly when the subtraction did not borrow.
        a_from(asm, S_INPUT_ADDR);
        ld_rr(asm, Reg8::L, RA);
        a_from(asm, S_INPUT_HI_ADDR);
        ld_rr(asm, Reg8::H, RA);
        ld16(asm, Reg16Data::DE, bank0 - 1);
        ld16(
            asm,
            Reg16Data::BC,
            0u16.wrapping_sub(self.rows_per_bank as u16),
        );
        asm.label("first_bank");
        inc16(asm, Reg16Data::DE);
        asm.i(Instr::AddHl { src: Reg16Data::BC });
        asm.jr(Some(Cond::C), "first_bank");
        ld16(asm, Reg16Data::BC, self.rows_per_bank as u16);
        asm.i(Instr::AddHl { src: Reg16Data::BC });
        ld_rr(asm, RA, Reg8::E);
        a_to(asm, super::MBC5_ROMB0);
        ld_rr(asm, RA, Reg8::D);
        a_to(asm, super::MBC5_ROMB1);

        // HL = $4000 + remainder * record size. No record straddles banks.
        ld_rr(asm, Reg8::B, Reg8::H);
        ld_rr(asm, Reg8::C, Reg8::L);
        let stride = self.kv_bytes + self.routes;
        for bit in (0..stride.ilog2()).rev() {
            add_hl_hl(asm, 1);
            if stride & (1 << bit) != 0 {
                asm.i(Instr::AddHl { src: Reg16Data::BC });
            }
        }
        ld16(asm, Reg16Data::BC, CHUNK_ENTRY);
        asm.i(Instr::AddHl { src: Reg16Data::BC });
        // k_bits and vr are contiguous. copy_bytes advances HL.
        ld16(asm, Reg16Data::DE, hw.k_bits);
        ld_r_imm(asm, Reg8::B, self.kv_bytes as u8);
        asm.call("copy_bytes");
        for block in 0..self.routes {
            ld_a_ind(asm, Reg16Addr::Hli);
            a_to(asm, sh.ui_tel_experts() + block as u16);
        }
        a_to(asm, super::S_EXPERT_SEL_ADDR);
        ld_r_imm(asm, RA, self.routes as u8);
        a_to(asm, sh.ui_tel_routed());
        asm.jp(None, "hop_insert");
    }
}

/// ROM0 routines: the runtime-row projection matvecs, the shared forward
/// prefix (state stage + blocks `0..=write_after_block` + writer K/V), and
/// the prompt-prefill token entry (prefix + insert only).
pub(crate) fn emit_hopfield_rom0_routines(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let l = &plan.layout;
    let t = &l.topology;
    let hop = hop_of(plan);
    let p31_hi = (l.lut_lo_page >> 8) as u8;
    let groups = t.d_model / 4;
    let prim = groups.min(32);
    let suff = groups.saturating_sub(32);
    let rows = TmacTileRows::Mem(rows_addr(plan));

    asm.label("hop_mv_d");
    emit_tmac_tile_loop_rows(
        asm,
        l.acc,
        rows,
        prim,
        TmacDotKind::Primary { g: prim, p31_hi },
        TmacAccMode::Store16,
    );
    if suff > 0 {
        emit_tmac_tile_loop_rows(
            asm,
            l.acc,
            rows,
            suff,
            TmacDotKind::Suffix { suff, p31_hi },
            TmacAccMode::Add16,
        );
    }
    ret(asm);

    let og = hop.val_dim / 4;
    asm.label("hop_mv_o");
    emit_tmac_tile_loop(
        asm,
        l.acc,
        t.d_model,
        og,
        TmacDotKind::Primary { g: og, p31_hi },
        TmacAccMode::Store16,
    );
    ret(asm);

    // Shared prefix: everything a token needs before its KV insertion.
    asm.label("hop_prefix");
    let w = hop.write_after_block;
    let mut cur = ForwardCursor::new(plan);
    emit_forward_state_stage(asm, plan, &mut cur);
    for block in 0..=w {
        emit_forward_ffn_block(asm, plan, block, &mut cur);
        if block < w {
            emit_forward_block_xdump(asm, plan, block);
        }
    }
    emit_slot_norm(asm, plan);
    emit_writer_kv(asm, plan);
    ret(asm);

    // Intermediate prompt id: prefix, insert, restore RAMB = 0 (the write
    // does), and return without reads, later blocks, head or sampler.
    asm.label("hop_prefill_token");
    asm.call("hop_prefix");
    asm.label("hop_insert");
    call_hop(asm, plan, E_WRITE);
    ret(asm);
}

/// Full forward pass with the Hopfield memory (the last prompt id and every
/// generated id).
pub(crate) fn emit_hopfield_forward_body(asm: &mut ModelAsm, plan: &StateRomPlan) {
    let t = &plan.layout.topology;
    let hop = hop_of(plan);
    let w = hop.write_after_block;
    asm.call("hop_prefix");
    let own = hop.reader_at(w);
    if let Some(rd) = own {
        // Q on the still-live post-block-W LUT, then insert, then read
        // including the token just written (age 0).
        emit_reader_q(asm, plan, rd);
    }
    call_hop(asm, plan, E_WRITE);
    if let Some(rd) = own {
        emit_reader_read_o(asm, plan, rd);
    }
    emit_forward_block_xdump(asm, plan, w);
    let mut cur = ForwardCursor::at_tmac_block(plan, w + 1);
    for block in (w + 1)..t.n_blocks {
        emit_forward_ffn_block(asm, plan, block, &mut cur);
        if let Some(rd) = hop.reader_at(block) {
            emit_slot_norm(asm, plan);
            emit_reader_q(asm, plan, rd);
            emit_reader_read_o(asm, plan, rd);
        }
        emit_forward_block_xdump(asm, plan, block);
    }
    emit_forward_final_head(asm, plan);
}
