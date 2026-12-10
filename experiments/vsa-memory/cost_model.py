#!/usr/bin/env python3
"""LR35902 / DMG hardware cost model for GBLLM VSA & Hopfield story-memory candidates.

Every baseline number below is *measured*, not estimated: the E=27 and E=16
interactive cartridges were rebuilt bit-identically (ROM SHA-256 9f5a7187... /
d1e1d290..., identical to docs/experiments/interactive-scifi-moe-e27/README.md)
and one steady generated token was single-stepped in gbf-emu with per-phase
attribution (driver label ranges + tracked MBC5 ROMB writes for banked code).
4- and 5-block variants were built from `synthetic_ternary_norm_moe_state_checkpoint`
through the same interactive-subword shell builder (block gate relaxed in a
scratch copy only) to get real bank counts and confirm the per-block deltas.
See experiments/vsa-memory/hw_budget.md for the audit trail.

Mechanism costs (A1/A2/A3/B/C) are *derived*: they compose measured kernel
rates (T-MAC row cost, LUT-build cost, state-update cost per slot, ...) with
hand-counted LR35902 instruction sequences documented next to each constant.
They are planning estimates with explicit assumptions, not emulator results.

Run:  python experiments/vsa-memory/cost_model.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# DMG / MBC5 ground truth
# ---------------------------------------------------------------------------
DMG_T_HZ = 4_194_304
M_PER_SEC = DMG_T_HZ // 4  # 1,048,576 M-cycles/s
BANK_BYTES = 16_384
MAX_BANKS = 512  # 8 MiB MBC5 (ROMB0 + ROMB1 bit 8)
WRAM_BYTES = 8_192  # $C000..$DFFF
SRAM_BANK_BYTES = 8_192  # $A000..$BFFF per MBC5 RAM bank (RAMB @ $4000..$5FFF)

# Persistent-free RAM on the production interactive cartridges (measured by
# poisoning at idle and running prompt+tokenize+prefill+4 generated tokens):
WRAM_FREE_CONTIG = 0xDF00 - 0xD540  # 2,496 B  ($D540..$DEFF), never touched
WRAM_FREE_SCATTERED = 64 + 21 + 64  # $C240..$C27F, $C2EB..$C2FF, $C3C0..$C3FF
WRAM_STACK_SLACK = 0xDFC0 - 0xDF00  # 192 B of the stack arena never reached
HRAM_FREE = 16 + 71  # $FF80..$FF8F, $FFB8..$FFFE untouched
# SRAM bank 0: $A000..$A0FF is the harness canary (reserved, untouched);
# $A100..$BFFF is 100% overwritten every token (T-MAC FFN LUT pages P[0..30],
# norm24 thresholds, i24 logits $A100..$ACFF, head LUTs $B000..$BFFF).
SRAM0_PERSISTENT_FREE = 0
SRAM0_SCRATCH_TIME_MULTIPLEXED = 0x2000 - 0x100  # 7,936 B

# Bank-0 driver headroom before the QSQ tables at $3800 (measured from ROM).
BANK0_FREE = {"e27": 0x37FF - 0x27EE, "e16": 0x37FF - 0x2646}  # 4,113 / 4,537 B

# Embedding rows: stride 1024 B; 3*d (i24 emb) + 2*slots (precomputed state_in
# i16) = 960 B used => 64 spare bytes per token row usable for token-only
# keys/queries at ZERO ROM-bank and ZERO cycle cost (copied by emb_copy24-like code).
EMB_ROW_SPARE = 1024 - (3 * 192 + 2 * 192)  # 64 B

# MBC5 RAM bank switch: `ld a,n` (2) + `ld [$4000],a` (4) = 6 M; must restore RAMB=0
# before any T-MAC SRAM access => 12 M per memory access window.
RAMB_SWITCH_ROUNDTRIP = 12

# ---------------------------------------------------------------------------
# Measured per-token phase costs (M-cycles), steady generated token
# ---------------------------------------------------------------------------
MEASURED = {
    "e27": dict(
        token_profiled=11_130_095, token_mean_acceptance=11_126_854,  # 10.6114 s mean (23 tokens)
        prologue_emb=12_603, state_update=165_727, state_out_matvec=630_210,
        state_out_ep_resid=122_625, ffn_block_mean=1_083_923, final_norm=123_891,
        head_total=3_308_232, sampler=261_994, ui_tail=1_273,
        gen_tiles=2, banks=512, state_out_banks=29, prefill_intermediate=174_000,
    ),
    "e16": dict(
        token_profiled=9_971_022, token_mean_acceptance=round(9.516 * M_PER_SEC),
        prologue_emb=12_603, state_update=164_685, state_out_matvec=628_537,
        state_out_ep_resid=122_673, ffn_block_mean=1_071_613, final_norm=123_342,
        head_total=2_217_560, sampler=260_049, ui_tail=11_897,
        gen_tiles=6, banks=418, state_out_banks=28, prefill_intermediate=174_000,
    ),
}
# Per-FFN-block components (data-independent ones are identical across E and
# across real vs synthetic weights to the cycle):
FFN_NORM24 = 126_400  # norm24 incl. isqrt48 bank (data-dependent 125.6k..127.2k)
FFN_LUT_UP = 58_435  # 48 Gray-order 4-lane LUTs built once (shared by router + up)
FFN_UP_MATVEC = 274_452  # 384 rows x 48 packed bytes
FFN_UP_EP_GELU = 127_000  # up_ep16 requant + GELU LUT (data-dependent 119k..133k)
FFN_DOWN = 379_910  # 3 LUT rebuilds over 384 inputs + 192 rows x 96 packed bytes
FFN_DOWN_EP_RESID = 96_800  # down_ep24w + i24 residual add


def router_mcycles(n_experts: int) -> float:
    """ternary_norm shared-LUT router: fit to 18,232 (E=27) and 10,847 (E=16)."""
    return 671.4 * n_experts + 104


# Derived kernel rates
TMAC_ROW_192 = FFN_UP_MATVEC / 384  # 714.7 M per output row over a 192-wide input (LUT already built)
LUT_BUILD_PER_GROUP = FFN_LUT_UP / 48  # 1,217 M per 4-lane Gray LUT
UP_EP_PER_ROW = FFN_UP_EP_GELU / 384  # ~331 M/row int8 requant (+GELU)
RESID_EP_PER_ROW = FFN_DOWN_EP_RESID / 192  # ~504 M/row i24 dequant + residual add
STATE_UPDATE_PER_SLOT = 165_727 / 192  # 863 M/slot (decay mul + delta, i32)
STATE_OUT_PER_WEIGHT = 630_210 / (192 * 192)  # 17.1 M per V3 weight-as-code (i32 add/adc)
STATE_OUT_BANKS_PER_WEIGHT = 29 / (192 * 192)  # V3 i32 code ~12.9 B/weight
STATE_EP_PER_ROW = 122_625 / 192  # 638.7 M/row (state_out_ep + residual)

# Head tiles (32 lanes x V=1024)
HEAD_BASE = 3_884 + 22_551 + 2_577  # tmac_init_logits + fill + last-tile finalize
GEN_TILE = 364_758  # code-generated POP-stream tile (incl. 30,015 LUT build)
PACKED_TILE = 637_394  # packed Gray-order tile (incl. 32,114 LUT build)
GEN_TILE_SAVING = PACKED_TILE - GEN_TILE  # 272,636 M (0.260 s) per upgraded tile
GEN_ROWS_PER_BANK = 74  # (16384-11)//219
GEN_TILE_BANKS = 1024 * 219 / BANK_BYTES  # 13.69 banks
PACKED_TILE_BANKS = 2

# ---------------------------------------------------------------------------
# LR35902 micro-kernel costs (M-cycles), hand-counted
# ---------------------------------------------------------------------------
# XOR-popcount per key byte, unrolled template copied to WRAM with the query
# byte patched in as an immediate (WRAM is executable on DMG):
#   ld a,[hl+] 2 | xor q 2 | ld c,a 1 | ld a,[bc] 2 (B=popcnt LUT page) | add a,d 1 | ld d,a 1
XOR_POPCNT_PER_BYTE = 9
SCORE_OVERHEAD_PER_HEAD = 12  # ld d,0 + store score + per-head pointer bump
QUERY_PATCH_PER_BYTE = 6  # patch one immediate in the WRAM template
TOPK_SCAN_PER_ENTRY = 7  # ld a,[hl+] 2 | cp b 1 | jr c 3 (+1 avg)
TOPK_INSERT = 40  # insertion into a 4-slot sorted list (~k*ln(L/k) inserts)
SHIFT_ADD_PER_ELEM = 14  # i8 load 2 + sign-extend ~4 + sra ~4 + add16 4
EXP_BIAS_PER_SCORE = 12  # add ALiBi bias (ROM LUT) + exp LUT lookup
WEIGHT_SUM_PER_SCORE = 8  # 16-bit running sum
MAC_U8xI8_QSQ = 24  # quarter-square ROM0 tables + 24-bit accumulate
NORMALIZE_DIV = 150  # per output element 24/16 division
COPY_PER_BYTE = 5  # ld a,[hl+] 2 | ld [de],a 2 | inc e 1
ROTATE_PER_BYTE = 5  # physical band rotation of the i32 state
SIGNFLIP_I32_PER_SLOT = 22  # bit fetch + conditional 4-byte negate + copy
TRIT_DECODE_PER_SLOT = 10  # 2-bit code extract + 3-way branch
DELTA_RULE_ACTIVE_SLOT = 60  # h += (k*v - h) >> r, r=2, i32
I24_ADD_PER_ELEM = 15  # residual i24 add per element


# ---------------------------------------------------------------------------
# Baseline architecture & ROM-bank planner
# ---------------------------------------------------------------------------
@dataclass
class Arch:
    name: str
    n_experts: int
    n_blocks: int
    calib: str = "e27"  # which measured cartridge supplies state/head/sampler numbers
    extra_banks: float = 0.0  # banks consumed by a memory mechanism
    extra_mcycles: float = 0.0
    notes: list[str] = field(default_factory=list)


def router_bank_len(e: int) -> int:
    return 610 + 62 * e  # 2,284 B (E=27), 1,602 B (E=16) measured


def fixed_banks(e: int, nb: int, state_out_banks: int, gen_tiles: int) -> int:
    expert = math.ceil(2.25 * e * nb)  # E * (18,432 up + 18,432 down) packed bytes per block
    scales = nb * math.ceil(e * 1152 / 16_128)
    return (
        1  # bank 0 driver
        + expert
        + 1  # params
        + state_out_banks
        + 64  # embeddings (1024 rows x 1024 B)
        + PACKED_TILE_BANKS * (6 - gen_tiles)
        + 1  # head LUT builder
        + nb  # router banks
        + scales
        + 1  # FFN LUT builder
        + 1  # isqrt48
        + 3  # UI, tokenizer, id_bytes
    )


def gen_tail_rows(e: int, nb: int) -> int:
    router_tail = (BANK_BYTES - 11 - router_bank_len(e)) // 219
    return nb * router_tail + 66 + 61 + 57  # router tails + FFN-LUT + UI + tokenizer tails


def plan_banks(e: int, nb: int, state_out_banks: int, extra_banks: float) -> tuple[int, int]:
    """Greedy mirror of pack_tmac_gen_head_tiles: max gen tiles that fit 512 banks.

    Validated: E16b6=418 (real), E27b5=499, E27b4=435, E16b5=375, E16b4=336
    (synthetic, state_out=24), E27b6=512 with g=2 (real).
    """
    for g in range(6, -1, -1):
        base = fixed_banks(e, nb, state_out_banks, g) + math.ceil(extra_banks)
        rows = g * 1024
        whole = math.ceil(rows / GEN_ROWS_PER_BANK)
        if base + whole <= MAX_BANKS:
            return g, base + whole
        rows_left = max(0, rows - gen_tail_rows(e, nb))
        whole_t = math.ceil(rows_left / GEN_ROWS_PER_BANK)
        if base + whole_t <= MAX_BANKS:
            return g, MAX_BANKS  # packer takes every whole free bank, then spills into tails
    # Does not fit even with every head tile packed: report the overflow honestly.
    return 0, fixed_banks(e, nb, state_out_banks, 0) + math.ceil(extra_banks)


def baseline_mcycles(e: int, nb: int, gen_tiles: int, calib: str) -> float:
    m = MEASURED[calib]
    state = m["prologue_emb"] + m["state_update"] + m["state_out_matvec"] + m["state_out_ep_resid"]
    blk = m["ffn_block_mean"] - router_mcycles(m_e(calib)) + router_mcycles(e)
    head = HEAD_BASE + gen_tiles * GEN_TILE + (6 - gen_tiles) * PACKED_TILE
    return state + nb * blk + m["final_norm"] + head + m["sampler"] + m["ui_tail"]


def m_e(calib: str) -> int:
    return 27 if calib == "e27" else 16


def evaluate(arch: Arch, wram_bytes: int = 0, sram_bytes: int = 0) -> dict:
    so_banks = MEASURED[arch.calib]["state_out_banks"]
    g, banks = plan_banks(arch.n_experts, arch.n_blocks, so_banks, arch.extra_banks)
    mc = baseline_mcycles(arch.n_experts, arch.n_blocks, g, arch.calib) + arch.extra_mcycles
    base_g, base_banks = plan_banks(arch.n_experts, arch.n_blocks, so_banks, 0)
    return dict(
        arch=arch.name,
        wram_bytes=wram_bytes,
        sram_bytes=sram_bytes,
        rom_banks=banks,
        rom_banks_delta=round(arch.extra_banks, 2),
        gen_head_tiles=g,
        gen_tiles_lost=base_g - g,
        mcycles_per_tok=round(mc),
        mcycles_delta=round(arch.extra_mcycles + (base_g - g) * GEN_TILE_SAVING),
        sec_per_tok_dmg=round(mc / M_PER_SEC, 3),
        fits_wram=wram_bytes <= WRAM_FREE_CONTIG,
        fits_single_8k_sram=sram_bytes == 0 and wram_bytes <= WRAM_FREE_CONTIG,
        fits_512_banks=banks <= MAX_BANKS,
        notes=list(arch.notes),
    )


def baseline(e: int, nb: int) -> dict:
    calib = "e27" if e == 27 else "e16"
    return evaluate(Arch(f"MoE E={e} x {nb} blocks (baseline)", e, nb, calib))


# ---------------------------------------------------------------------------
# Candidate mechanisms: each returns (extra_mcycles, extra_banks, wram, sram, notes)
# ---------------------------------------------------------------------------
def a1_vsa_bipolar(d_state: int = 192, n_bands: int = 4, unbind_buffer: bool = True):
    rotate = d_state * 4 * ROTATE_PER_BYTE + n_bands * 30
    unbind = d_state * SIGNFLIP_I32_PER_SLOT + (d_state // 8) * 4
    if not unbind_buffer:
        unbind *= 2  # flip in place, run state_out, flip back
    mc = rotate + unbind
    wram = d_state * 4 if unbind_buffer else 0
    notes = [
        f"Pi(h): physical per-band rotation ({n_bands} bands) {rotate} M; state_out V3 code uses absolute "
        "state addresses so pointer-only rotation is not free",
        f"unbind q(.)h before state_out: {unbind} M ({'768 B buffer, state_out recompiled to read it' if unbind_buffer else 'in-place flip/unflip'})",
        "k,q in {+-1}^192 = 24+24 B fit the 64 B spare embedding row padding -> 0 banks, 0 fetch cycles",
        "k(.)v binding with token-only v folds into precomputed state_in (no runtime cost)",
        f"prefill intermediate token +{rotate} M (~{100 * rotate / 174_000:.1f}% of 174k advance_state)",
    ]
    return mc, 0.0, wram, 0, notes


def a2_ternary_selective(d_state: int = 192, density: float = 0.25, mode: str = "gated_decay"):
    nnz = round(d_state * density)
    if mode == "gated_decay":
        new = d_state * TRIT_DECODE_PER_SLOT + nnz * STATE_UPDATE_PER_SLOT
        mc = new - 165_727 * d_state / 192
        how = f"k=0 slots skip decay+write; {nnz} active slots keep the 863 M/slot decay update"
    else:  # delta rule on top of the existing decay update
        mc = d_state * TRIT_DECODE_PER_SLOT + nnz * DELTA_RULE_ACTIVE_SLOT
        how = f"delta rule h+= (k v - h)>>2 on {nnz} active slots on top of existing decay"
    notes = [
        how,
        "k ternary 48 B (2-bit) fits the 64 B embedding spare; k(48)+q(24)=72 B does NOT -> pack k base-3 "
        "(39 B) + q (24 B) = 63 B, or emb stride 2048 (+64 banks)",
        "state_out/epilogue unchanged (same 192-slot i32 state)",
    ]
    return mc, 0.0, 0, 0, notes


def a3_multi_state(n_blocks_sb: int = 2, slots: int = 192, share_lut: bool = True, tmac_out: bool = False):
    """Extra state blocks interleaved after FFN blocks (input = norm(x), not token-only)."""
    extra = n_blocks_sb - 1
    per_extra_in = slots * TMAC_ROW_192 + slots * 10 + (0 if share_lut else FFN_NORM24 + FFN_LUT_UP)
    per_block_update = slots * STATE_UPDATE_PER_SLOT
    if tmac_out:
        # requant i32 state -> u8 (~an up_ep16 row each) + Gray LUTs over slots/4 groups + 192 packed rows
        per_block_out = slots * UP_EP_PER_ROW + (slots / 4) * LUT_BUILD_PER_GROUP + 192 * (slots / 4) * (TMAC_ROW_192 / 48)
        out_banks = 192 * slots / 4 / BANK_BYTES + 0.05
    else:
        per_block_out = 192 * slots * STATE_OUT_PER_WEIGHT
        out_banks = 192 * slots * STATE_OUT_BANKS_PER_WEIGHT
    per_block_ep = 192 * STATE_EP_PER_ROW
    base_state = 165_727 + 630_210 + 122_625
    total = n_blocks_sb * (per_block_update + per_block_out + per_block_ep) + extra * per_extra_in
    mc = total - base_state
    in_banks = extra * (slots * 48 + slots * 2) / BANK_BYTES
    banks = n_blocks_sb * out_banks + in_banks - 29
    wram = n_blocks_sb * slots * 4 - 192 * 4
    notes = [
        f"{n_blocks_sb}x{slots} slots: state RAM {n_blocks_sb * slots * 4} B (+{wram} B) -> WRAM $D540 region",
        f"state_out {'T-MAC (requant state to u8; QAT change)' if tmac_out else 'V3 i32 weights-as-code (17.1 M/weight, 12.9 B/weight)'}",
        "extra blocks read norm(x): reuse the FFN block's norm24+LUTs when placed as a parallel branch"
        if share_lut else "extra blocks pay their own norm24 + LUT build (184.8k M each)",
        "prefill: interleaved blocks need x => every prompt token needs a forward up to that depth "
        "(intermediate prefill no longer 0.166 s/tok)",
    ]
    return mc, banks, max(wram, 0), 0, notes


def b_hopfield(L: int = 64, heads: int = 1, key_bits: int = 192, dv_per_head: int = 48,
               read: str = "topk", k: int = 4, storage: str = "sram1",
               qk_source: str = "x_proj_shared", v_source: str = "x_proj", out: str = "proj",
               alibi: bool = True):
    kb = key_bits // 8
    dv = heads * dv_per_head
    entry = heads * (kb + dv_per_head)
    mem = L * entry
    score = L * heads * (kb * XOR_POPCNT_PER_BYTE + SCORE_OVERHEAD_PER_HEAD) + heads * kb * QUERY_PATCH_PER_BYTE
    if read == "topk":
        combine = heads * (L * (TOPK_SCAN_PER_ENTRY + (4 if alibi else 0)) + 11 * TOPK_INSERT) + heads * k * dv_per_head * SHIFT_ADD_PER_ELEM
    else:
        combine = L * heads * (EXP_BIAS_PER_SCORE + WEIGHT_SUM_PER_SCORE) + L * dv * MAC_U8xI8_QSQ + dv * NORMALIZE_DIV
    write = entry * COPY_PER_BYTE + 40
    sram_banks_used = 0 if storage == "wram" else math.ceil(mem / SRAM_BANK_BYTES)
    bank_sw = RAMB_SWITCH_ROUNDTRIP * (sram_banks_used + 1)  # read pass(es) + write
    # projections (T-MAC on an FFN block's already-built LUTs)
    qk_rows = heads * key_bits
    proj = 0.0
    proj_bytes = 0
    if qk_source == "x_proj_shared":
        proj += qk_rows * (TMAC_ROW_192 + 10)
        proj_bytes += qk_rows * 50
    elif qk_source == "x_proj_separate":
        proj += 2 * qk_rows * (TMAC_ROW_192 + 10)
        proj_bytes += 2 * qk_rows * 50
    elif qk_source == "token_only":
        assert heads * kb <= EMB_ROW_SPARE, "key does not fit embedding padding"
    if v_source == "x_proj":
        proj += dv * (TMAC_ROW_192 + UP_EP_PER_ROW)
        proj_bytes += dv * 50
    if out == "proj":
        groups = dv / 4
        proj += groups * LUT_BUILD_PER_GROUP + 192 * groups * (TMAC_ROW_192 / 48) + 192 * RESID_EP_PER_ROW
        proj_bytes += 192 * (dv // 4 + 2)
    else:  # direct shift-add of a 192-wide value into the i24 residual
        proj += 192 * I24_ADD_PER_ELEM
    mc = score + combine + write + bank_sw + proj
    banks = proj_bytes / BANK_BYTES
    if storage == "wram":
        wram, sram = mem + heads * kb, 0
    else:
        wram, sram = heads * kb, mem
    sram_banks_needed = sram_banks_used
    notes = [
        f"L={L} x {heads} head(s) x {key_bits}-bit key x {dv_per_head} int8 val = {mem} B",
        f"memory ops {round(score + combine + write + bank_sw)} M (score {round(score)} + {read} {round(combine)} "
        f"+ write {write} + RAMB {bank_sw}); projections {round(proj)} M dominate",
        f"storage {storage}: " + (
            "WRAM $D540.. (fits single 8 KiB SRAM cart)" if storage == "wram" else
            f"MBC5 RAM bank(s) 1..{sram_banks_needed} -> header $0149 must be $03 (32 KiB) "
            + ("or $04 (128 KiB)" if sram_banks_needed > 3 else "")),
        "popcount LUT 256 B + exp LUT 256 B + ALiBi 64 B live in bank-0 ROM headroom (4.1 KiB free)",
        "SRAM bank 0 $AD00..$BFFF is NOT free: FFN LUT pages P[12..30] + head LUTs overwrite it every token",
    ]
    return mc, banks, wram, sram, notes


def c_rom_sdm(buckets: int = 64, per_bucket: int = 32, key_bits: int = 128, delta_bytes: int = 48,
              k: int = 4, query: str = "token_only"):
    kb = key_bits // 8
    entry = kb + delta_bytes
    bucket_bytes = per_bucket * entry
    per_bank = BANK_BYTES // bucket_bytes
    banks = math.ceil(buckets / per_bank)
    scan = per_bucket * (kb * XOR_POPCNT_PER_BYTE + SCORE_OVERHEAD_PER_HEAD) + kb * QUERY_PATCH_PER_BYTE
    sel = per_bucket * TOPK_SCAN_PER_ENTRY + 4 * TOPK_INSERT
    # 48 B delta = 192 ternary 2-bit lanes added straight into an i16 temp, then one i24 add
    # (64 B variant = the same 48 B ternary delta + 16 B per-entry scale/gate metadata)
    combine = k * 192 * 8 + 192 * I24_ADD_PER_ELEM
    q = 0 if query == "token_only" else key_bits * (TMAC_ROW_192 + 10)
    mc = 30 + 12 + scan + sel + combine + q
    notes = [
        f"{buckets} buckets x {per_bucket} x ({kb} B key + {delta_bytes} B delta) = "
        f"{buckets * bucket_bytes} B -> {banks} ROM banks ({per_bank} buckets/bank)",
        f"query {query}: " + ("16 B in embedding padding, 0 M" if query == "token_only" else f"{q:.0f} M T-MAC"),
        "read-only (static knowledge), no per-story write path; bucket = 6 query bits",
    ]
    return mc, float(banks), 64, 0, notes


def s_tmac_state_out():
    """Speed win, not memory: re-lower the existing 192x192 state_out from V3 i32 code to T-MAC."""
    mc, banks, _, _, _ = a3_multi_state(1, 192, tmac_out=True)
    return mc, banks, 0, 0, [
        f"state_out 630,210 M / 29 banks (V3 i32 weights-as-code) -> ~{630_210 + mc:,.0f} M / <1 bank (T-MAC)",
        "requires requantizing the i32 state to u8 before out-projection (QAT/numerics change)",
    ]


def with_mechanism(e: int, nb: int, label: str, mech) -> dict:
    mc, banks, wram, sram, notes = mech
    calib = "e27" if e == 27 else "e16"
    arch = Arch(f"E={e} x {nb}blk + {label}", e, nb, calib, extra_banks=banks, extra_mcycles=mc, notes=notes)
    return evaluate(arch, wram, sram)


# ---------------------------------------------------------------------------
def _fmt(r: dict) -> str:
    return (f"{r['arch']:<52} {r['sec_per_tok_dmg']:>7.3f}s {r['mcycles_per_tok']:>11,} "
            f"d={r['mcycles_delta']:>+10,} banks={r['rom_banks']:>3} (+{r['rom_banks_delta']:<5}) "
            f"gen={r['gen_head_tiles']} WRAM+{r['wram_bytes']:>5} SRAM+{r['sram_bytes']:>5} "
            f"1x8K={str(r['fits_single_8k_sram']):<5} 512={r['fits_512_banks']}")


def self_test() -> None:
    # Baselines must reproduce the measured profiles.
    assert abs(baseline_mcycles(27, 6, 2, "e27") - MEASURED["e27"]["token_profiled"]) < 2_000
    assert abs(baseline_mcycles(16, 6, 6, "e16") - MEASURED["e16"]["token_profiled"]) < 2_000
    # Planner must reproduce real/synthetic bank counts.
    assert plan_banks(16, 6, 28, 0) == (6, 418)
    assert plan_banks(27, 5, 24, 0) == (6, 499)
    assert plan_banks(27, 4, 24, 0) == (6, 435)
    assert plan_banks(16, 5, 24, 0) == (6, 375)
    assert plan_banks(16, 4, 24, 0) == (6, 336)
    assert plan_banks(27, 6, 29, 0) == (2, 512)
    assert WRAM_FREE_CONTIG == 2_496 and M_PER_SEC == 1_048_576


def main() -> None:
    self_test()
    print("== DMG ground truth ==")
    print(f"M-cycles/s {M_PER_SEC:,}; ROM {MAX_BANKS} banks x 16 KiB; WRAM free {WRAM_FREE_CONTIG} B contiguous "
          f"($D540..$DEFF) + {WRAM_FREE_SCATTERED} B scattered + {WRAM_STACK_SLACK} B stack slack; "
          f"SRAM bank0 persistent free {SRAM0_PERSISTENT_FREE} B (scratch {SRAM0_SCRATCH_TIME_MULTIPLEXED} B); "
          f"bank0 ROM free {BANK0_FREE}")
    print("\n== Baselines (measured anchors; 4/5-block from synthetic-validated planner) ==")
    for e in (27, 16):
        for nb in (6, 5, 4):
            print(_fmt(baseline(e, nb)))
    print("\n== Per-block savings ==")
    for e in (27, 16):
        m = MEASURED["e27" if e == 27 else "e16"]
        per = 2.25 * e + math.ceil(e * 1152 / 16_128) + 1
        print(f"E={e}: drop 1 FFN block = -{m['ffn_block_mean']:,} M (-{m['ffn_block_mean'] / M_PER_SEC:.3f} s), "
              f"-{per:.2f} ROM banks; gen-tile upgrade = -{GEN_TILE_SAVING:,} M (-{GEN_TILE_SAVING / M_PER_SEC:.3f} s) "
              f"for +{GEN_TILE_BANKS - PACKED_TILE_BANKS:.2f} banks")
    print("\n== Candidates ==")
    rows = []
    for e, nb in ((27, 6), (27, 5), (27, 4), (16, 6), (16, 5)):
        rows += [
            with_mechanism(e, nb, "A1 VSA bipolar + Pi", a1_vsa_bipolar()),
            with_mechanism(e, nb, "A2 ternary selective (25%)", a2_ternary_selective()),
            with_mechanism(e, nb, "A3 2x192 interleaved (V3 out)", a3_multi_state(2, 192)),
            with_mechanism(e, nb, "A3 3x96 interleaved (V3 out)", a3_multi_state(3, 96)),
            with_mechanism(e, nb, "A3 2x192 interleaved (T-MAC out)", a3_multi_state(2, 192, tmac_out=True)),
            with_mechanism(e, nb, "S T-MAC state_out (no memory)", s_tmac_state_out()),
            with_mechanism(e, nb, "B L64 1x192b/48v topk4 SRAM1", b_hopfield()),
            with_mechanism(e, nb, "B L64 4x48b/12v softmax SRAM1",
                           b_hopfield(heads=4, key_bits=48, dv_per_head=12, read="softmax")),
            with_mechanism(e, nb, "B L32 1x192b/48v topk4 WRAM", b_hopfield(L=32, storage="wram")),
            with_mechanism(e, nb, "B L128 1x192b/48v topk4 SRAM1+2", b_hopfield(L=128, storage="sram12")),
            with_mechanism(e, nb, "B L64 token-only qk, topk4 SRAM1", b_hopfield(qk_source="token_only")),
            with_mechanism(e, nb, "C ROM-SDM 64x32 128b/48B", c_rom_sdm()),
            with_mechanism(e, nb, "C ROM-SDM 64x32 128b/64B", c_rom_sdm(delta_bytes=64)),
        ]
    for r in rows:
        print(_fmt(r))
    print("\n== Mechanism notes ==")
    seen = set()
    for r in rows:
        key = r["arch"].split("+ ", 1)[1]
        if key in seen:
            continue
        seen.add(key)
        print(f"- {key}:")
        for n in r["notes"]:
            print(f"    * {n}")


if __name__ == "__main__":
    main()
