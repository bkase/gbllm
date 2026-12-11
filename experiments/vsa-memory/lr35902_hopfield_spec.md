# Champion L128 Hopfield memory on LR35902

For the 12k-step `b5_split128` E27 checkpoint, the proposed placement uses **506 of 512 ROM banks, all six generated vocabulary tiles, 448 bytes of WRAM, six bytes of HRAM and two cartridge RAM banks for the ring**. The planned cartridge image is 8 MiB and uses MBC5+RAM. A full-window estimate for the kernels below is **10.1 DMG seconds per generated token**. The 12k weights, validation text and current emitter support the bank and workload calculations. Wave 2 must still assemble the cartridge and measure its instruction stream.

The target has 192 Q19.5 residual lanes, 192 recurrent slots, five 384-wide MoE blocks, 27 ternary-norm experts per block, and a tied 1,024-token vocabulary. Block numbers are zero-based and refer to the residual **after** that block's FFN down add. One writer follows block 2. Readers follow blocks 2 and 4. Each has four 48-bit key heads and four 12-channel value heads. The window includes the current token. Heads 0 and 1 have learned age bias. Heads 2 and 3 have exactly zero bias. [Champion configuration](runs/hybrid_b5_split128_n_experts-27_s0_12000.json) · [Training retrieval contract](hopfield_mem.py) · [Measured hardware baseline](hw_budget.md)

## 1. Address map and machine ABI

All multibyte fields are little-endian. All address ranges in the tables include both endpoints. The addresses apply to the production interactive layout for this geometry with gate dumps disabled. Give `StateWramLayout` an optional allocation for the Hopfield region and include it in `allocations`, `bytes_allocated` and `untouched_regions()`. Reserve it when trying each dump level. Derive the addresses from the allocation or assert its exact base on this layout. A different topology or debug layout requires its own fit check. [WRAM planner and numeric kernels](../../gbf-kernel/src/asm_impl_state.rs)

| WRAM address | B | Owner |
|---|---:|---|
| `$C000..$C17F`, `$C180..$C23F` | 384 + 192 | Existing zp128 activation and state-output scratch |
| `$C280..$C2DF`, `$C2E0..$C2EA`, `$C300..$C3BF` | 96 + 11 + 192 | Existing arithmetic, controls and model scratch |
| `$C400..$C6FF`, `$C700..$C9FF` | 768 + 768 | Existing head LUTs including T-MAC P[31], logits, output and sampler pages |
| `$CA00..$CBFF`, `$CC00..$CCFF` | 512 + 256 | Paged sampler and interactive shell/tokenizer |
| `$CD00..$CFFF`, `$D000..$D23F`, `$D240..$D53F` | 768 + 576 + 768 | Existing `l.acc` overlay, `l.x` (i24), `l.state` (i32) |
| `$D540`, `$D541` | 1 + 1 | `ring_head` = next write slot 0..127, `valid_len` = count 0..128 |
| `$D542..$D559`, `$D55A..$D571` | 24 + 24 | `q_bits`, `k_bits` |
| `$D572..$D5A1` | 48 | Signed `v_i8` until insertion completes, then signed `r_i8` for one reader |
| `$D5A2..$D5C5` | 36 | `acc_buf[12]`, packed signed i24, one head at a time |
| `$D5C6..$D5C7`, `$D5C8..$D5C9` | 2 + 2 | Signed `z_max`, unsigned `den` |
| `$D5CA..$D5CF` | 6 | Reader index, head index, age, physical slot, remaining count, cached RAMB, respectively |
| `$D5D0..$D5D5` | 6 | Key cursor, value cursor, score-table row pointer (u16 each) |
| `$D5D6..$D5DD` | 8 | Numerator/work remainder and shifted divisor (4 B each) |
| `$D5DE..$D5DF` | 2 | Quotient magnitude and negate flag |
| `$D5E0..$D5E7` | 8 | Row-scale pointer (2), row count (1), weight (1), bias-row pointer (2), projection result cursor (2) |
| `$D5E8..$D5FF` | 24 | Reserved padding to align the score page |
| `$D600..$D6FF` | 256 | `z_buf[128]`, one head, indexed by age at `$D600 + 2*age` |
| `$D700..$DEFF`, `$DF00..$DFFF` | 2,048 + 256 | Contiguous WRAM margin and existing stack arena (SP initially `$DFF0`) |

The reservation is `$D700 - $D540 = 448` of the 2,496 available bytes, including padding. In HRAM reserve **`$FF80..$FF85`** for a copy of the current six query bytes during a head scan. Existing `$FF90..$FFAE` carries T-MAC scratch including the nine-bit weight bank, and `$FFB0..$FFB7` carries norm/quarter-square scratch. Treat the entire `$FF90..$FFB7` interval as clobbered across model calls. The shell runs with interrupts disabled. Enter the banked memory kernels with the ordinary WRAM stack live.

| Cartridge RAM bank | CPU addresses | Owner |
|---|---|---|
| 0 | `$A000..$A0FF` | Harness canary |
| 0 | `$A100..$BFFF` | Existing temporal overlays. Norm thresholds use `$A100..$A4FF`, FFN LUTs occupy pages `$A1..$BF`, full i24 logits use `$A100..$ACFF`, and head LUTs use `$B000..$BFFF` |
| 1 | `$A000..$A7FF` and `$A800..$B7FF` | Slots 0..63. Key stride 32 B, payload 24. Value stride 64 B, payload 48 |
| 2 | Same two ranges | Slots 64..127, same strides |
| 1 and 2 | `$B800..$BFFF` in each | Spare 2 KiB per bank |
| 3 | `$A000..$BFFF` | Spare 8 KiB |

For a physical slot `s`, set `RAMB = 1 + (s >> 6)`, `i = s & 63`, `key = $A000 + (i << 5)`, `value = $A800 + (i << 6)`. Shift in 16 bits. Write only offsets 0..23 and 0..47 respectively. Across all slots there are 9,216 live bytes and 12,288 reserved bytes including stride padding. Slot 63 starts at `$A7E0/$B7C0` in bank 1. Slot 64 starts at `$A000/$A800` in bank 2. Slot 127 repeats slot 63's addresses in bank 2.

In `assemble_state_rom` select `MbcType::Mbc5Ram` and `RamSize::Kib32` when the plan carries Hopfield. The assembled header bytes at `$0147..$0149` are `1A 08 03`. Preserve the existing header selection for other builds. The interactive shell already calls `emit_sram_init(plan.uses_sram())` at boot. It writes `$0A` to `$0000` and zero to `$4000`. Use that path on every Hopfield entry profile. The pinned GameRoy backend starts MBC5 RAM disabled, returns `$FF` on disabled CPU reads and drops disabled writes. Its debugger can inspect backing RAM directly, so a successful host poke proves nothing about the CPU enable sequence. [Cartridge header](../../gbf-hw/src/cartridge_header.rs) · [Emulator adapter](../../gbf-emu/src/adapter.rs) · [GameRoy MBC5 implementation](https://github.com/Rodrigodd/gameroy/blob/a5acdc921c0561ed93a077622b598df0e068583c/core/src/gameboy/cartridge.rs#L1368-L1433) · [MBC5 registers](https://raw.githubusercontent.com/gbdev/pandocs/master/src/MBC5.md)

A `LD ($4000),A` changes the **SRAM** window while execution continues in the same ROMX bank. `$2000` and `$3000` set the low eight and high one **ROM** bank bits. The only public postcondition of a ring read/write on RAMB is zero, including empty reads, partial windows and prefill-only exits. Use one common exit with `XOR A / LD ($4000),A / RET`. Other code may immediately use SRAM bank 0. Inside a scan compare the requested RAM bank against the shadow before switching. Invalidate/reinitialize the shadow at entry.

## 2. ROM placement and projection ABI

In this design all ring code and retrieval tables share one ROMX bank. Emit the six weight streams into the existing T-MAC weight packer **before** `finish()`. Append the Hopfield bank after the shell's UI, tokenizer and id-bytes extra banks, and reserve its entire 16,384 B in `extra_bank_lengths` before the generated-head planner runs. Build its payload with the same extra index at assembly. Keep the existing MoE placement indices stable.

| ROM banks (decimal) | Count | 12k checkpoint payload |
|---|---:|---|
| 0 | 1 | Driver, calls, GELU/`y_lut`, sampler LUT, quarter-square tables at `$3800..$3FFF` |
| 1..306 | 306 | 135 expert up/down pairs then K, V, Q1, O1, Q2, O2 |
| 307 | 1 | Existing model params and decay bytes |
| 308..335 | 28 | Generated `state_out` rows |
| 336..399 | 64 | 1,024 embedding rows at 1,024 B stride, including precomputed state input |
| 400 | 1 | Vocabulary head LUT builder |
| 401..415 | 15 | Five groups of one router + two expert-scale banks |
| 416, 417 | 2 | FFN LUT builder, relocated isqrt/square tables |
| 418..421 | 4 | UI, tokenizer, id-bytes, Hopfield code/tables |
| 422..505 | 84 | Six generated 32-lane tiles, 14 whole banks per tile |
| 506..511 | 6 | Image padding / available banks |

**Packing proof.** Expert streams occupy `135 * (384*192 + 192*384)/4 = 4,976,640` bytes. The six additional streams occupy `3*9,216 + 3*2,304 = 34,560` bytes. Walking `TmacBankPacker::push_row` with these tile widths ends at offset `$3700` in bank 306 (exclusive offset). Mirroring `encode_state_out_row` and its greedy whole-row packer on the ternarized 12k checkpoint gives **406,962 bytes including RETs in 28 chunks**. To reproduce the count, each nonempty row costs 11 bytes for the final store, 3 per nonzero run to reload HL, and 6 to zero BC/DE if the first weight is negative. A positive weight costs 12 bytes (8 for the first seed), a negative costs 15 plus 1 if the following column is nonzero. An empty row costs 8 bytes. Reserve a RET byte in each 16 KiB chunk. A generated head chunk fits `floor((16384-11)/219) = 74` rows. Each tile needs `ceil(1024/74) = 14` banks. The actual planner's whole-bank fast path therefore yields **422 + 6*14 = 506**, without relying on tails. The prior 508 estimate uses fractional projection budgets and a different `state_out` calibration. For a retrained checkpoint with S state-out chunks, this same placement uses **478 + S** banks on that fast path, up through S = 34. Compute the final bank numbers from the new plan. Assert `gen_tiles == n_tiles == 6`, `bank_count <= 512`, and 8 MiB image length when building the Champion. [ROM planner and generated row encoder](../../gbf-kernel/src/asm_impl_state.rs) · [Calibration model](cost_model.py)

| Hopfield ROMX CPU addresses | Content |
|---|---|
| `$4000..$40FF` | Fixed jump slots, one 3-byte JP each. In order from `$4000`: pack K, quantize V, pack Q, write slot, read r0, read r1, apply O1, apply O2 |
| `$4100..$41FF`, `$4200..$42FF` | Aligned popcount and Hopfield exponential LUT. Load exactly the exported exponential bytes |
| `$4300..$44FF` | Four signed age rows, 128 bytes each, in reader-major then head-major order (r0h0, r0h1, r1h0, r1h1) |
| `$4500..$4507` | `score_mult_u8[2][4]`, reader-major |
| `$4508..$4567`, `$4568..$46E7`, `$46E8..$4867` | V, O1, O2 row scales, 48/192/192 unsigned Q8.8 words LE |
| `$4900..$4C0F` | Precomputed 8 × 49 i16 products, `score[reader*4+h][pop] = m*(48-2*pop)` |
| `$4C10..$4E0F` | 256 pointers to MAC kernels, indexed by unsigned weight, u16 LE. Populate all reachable nonzero weights from the exported LUT |
| `$4E10..$5FFF` | Ring/epilogue code and generated shift-add kernels. Remaining entry-page space and alignment padding can also hold code if explicitly placed |
| `$6000..$7FFF` | Signed i16 products for frequent weights 1..16, two 256-byte planes per weight. Low page high byte = `$60 + 2*(w-1)`, high page follows. Index with the raw two's-complement value byte |

Check that the imported rows for content heads are zero before dropping them from ROM. Validate all section extents and jump targets at build time. The two exponent tables have different contracts. Keep the sampler's existing base-2 table in ROM0. For U=32, the Hopfield table has SHA-256 `7781a225814aa49ed01ddb010a879b905f65430360c8969d027197707f5a7ce2`.

**Calling across banks.** ROM0 owns orchestration. From ROM0, `set_bank(hop_bank)` costs 10 instruction bytes, followed by a 3-byte absolute CALL (or tail JP). A ROMX ring routine may call ROM0 arithmetic that preserves ROMB, including `mul16` and `resid_add24`. Return to ROM0 before mapping the LUT-builder, isqrt or a weight bank. A routine fetching instructions from ROMX cannot replace its own bank and then rely on RET there. The measured E27×6 driver ended at `$27EE` inclusive, leaving **4,113 B** up to `$3800`. That is a baseline measurement. Include the ROM0 projection row loops, dispatch, prefill and glue in the Champion's actual `ENTRY_POINT + driver.len() <= $3800` gate. Only the bank switch/call itself is 13 bytes. To resolve ROMX→ROM0 addresses, emit the driver against the fixed jump slots, finish its labels, then fix/assemble the banked calls to those labels. Record the full reserved Hopfield bank size in both planning passes.

| Projection | Rows × signed inputs | Weight bytes | Starting bank:CPU address | Input LUT / destination |
|---|---|---:|---|---|
| K | 192 × 192 | 9,216 | 304:`$7000` | Shared 48 groups → pack 24 B |
| V | 48 × 192 | 2,304 | 305:`$5400` | Same 48 → quantize 48 B |
| Q1 | 192 × 192 | 9,216 | 305:`$5D00` | Same 48 → pack 24 B |
| O1 | 192 × 48 | 2,304 | 306:`$4100` | New 12 groups of retrieved values → residual |
| Q2 | 192 × 192 | 9,216 | 306:`$4A00` | Fresh 48 groups → pack 24 B |
| O2 | 192 × 48 | 2,304 | 306:`$6E00` | New 12 groups of second reader's values → residual |

Reuse `pack_tmac_up_layer` and `gray_rank_base3_lut` for **all six** matrices, adapting sign-only weight slices to its packing input. Four ternary weights occupy **one Gray-rank byte**. The primary pass streams all rows' first 32 groups as `2*rank3`. The suffix pass streams all rows' remaining 16 groups as `162+rank3`. For 12 groups there is one primary pass. Zero-point compensation already happens in the LUT builder. Initialize `HRAM_TMAC_BANK_LO/HI` and `HL` with `emit_tmac_load_placement`. Keep the whole-row span check and nine-bit next-bank logic in the ROM0 streaming loop.

Factor the 32-group Store16 + 16-group Add16 bodies out of the fixed-`d_ff` up runner so both passes accept the correct row count (48, 192, or the existing 384). Rewind the **output cursor and row count** before the suffix pass, keeping the **weight stream cursor** advanced. For O use `emit_tmac_tile_loop` with Primary(12), Store16, 192 rows. `tmac_build_primary` at LUT-bank `$4000` takes `HL=l.act, A=12` *after* bank selection (which clobbers A). The full 192-input builder is the distinct entry at `$4003`. The output matrix visits 12 groups per row versus 48 for a 192-input projection and 96 for the existing 384-input FFN down projection. These are group-count ratios, not whole-kernel speedups.

At block 2 run `norm24` and the 48-group builder **once** after the down epilogue, then run K, V and (full forward only) Q1. Consume each `l.acc` result before the next dot overwrites it. The pack/quant routines touch neither SRAM bank 0 nor P[31] in WRAM. Commit K/V before either read. At block 4 run a fresh norm/build for Q2. After each read, copy the 48 signed r bytes to `l.act` with `XOR $80` (i.e. r+128), then build the 12-group primary LUT. Each new build kills the previous LUT. The block-2 FFN's *input* norm and *down* LUT both precede its final residual and cannot furnish the writer's input.

## 3. Integer kernels

**Norm, projections and residual.** `int_norm_quant24` is the Rust function behind `norm24`. For 192 signed i24 x lanes compute `r = isqrt(floor(sum(x²)/192) + 1)`. Each signed code is `sign(x) * min(127, floor((254*abs(x) + 8*r)/(16*r)))`. The device stores `q+128` in `l.act`. The packed matvec returns the true signed dot in `l.acc`. All K/V/Q dot magnitudes are at most 24,384 and both O dot magnitudes are at most 6,096, so signed i16 is sufficient.

For K and Q, ignore row scales. For row k, set bit `k&7` of byte `k>>3` iff the signed dot is at least zero. Process eight consecutive i16 rows per byte. Load each high byte, `ADD A,A` to carry its sign, `CCF` to convert nonnegative to 1, then `RR packed`. After eight rotations row 0 is in bit 0. This also packs eight zero dots as `$FF`. The six bytes of head h start at offset `6*h`.

For V and O use this exact projection on a signed dot and an unsigned Q8.8 scale word:

```text
mag = abs(dot) * scale_raw                 # unsigned 32-bit product
base = mag >> 8
rem = mag & 255
p_abs = min(127, base + (rem > 128 or (rem == 128 and (base & 1) == 1)))
p = -p_abs if dot < 0 else p_abs
```

Use the ROM0 `mul16` magnitude primitive (`BC=abs(dot), DE=scale_raw`, product at `MUL_R`) and preserve the original sign. Test saturation before discarding any upper bytes. `p` is a **signed code** representing `p*8/127`. V stores its two's-complement byte. For O, index the existing ROM0 `y_lut` by the **byte offset of the word** `2*(p+127)`, sign-extend its i16 entry to i24, and perform a three-byte wrapping add to `l.x[row]`. The entry equals nearest-even `p*256/127` in Q19.5 units; p = ±127 gives ±256. `resid_add24` accepts `B:DE` and advances `XPTR`. Initialize that pointer to `l.x` at the start of each O. The state-output epilogue divides a differently scaled product by 65,536. The FFN up epilogue uses half-away rounding and GELU. The FFN down epilogue scales directly to residual units. Only the signed dot, unsigned multiplier and residual-add primitives are shared here. [Integer model and residual LUT](../../gbf-kernel/src/state_model_ref.rs) · [Python integer projection](hopfield_mem.py)

**Tie contract for integration.** Nearest-even is explicit in Python `_exact_int8_proj` for V. Pin the same integer rule for O and in the Rust integer `hopfield_scale_to_act` used by the ROM oracle. The Wave 1 half-away variant fails the first tie vector. With `scale_raw=128`, dots of ±1 must yield zero, `±3` at the same scale must yield ±2, and `±5` must yield ±2. Run this gate against both executables. The current training `HopfieldReadHead.output` evaluates O with float32 `F.linear` and fake-quantization. On the validation sample in §5 it differs from mathematical integer nearest-even in **2,409/393,216** lanes at reader 1 and **2,146/393,216** at reader 2, all exact mathematical halves. Compare identical integer inputs and exported scales for byte parity. A training-side exact O oracle can use `_exact_int8_proj(W_o, r_codes)`; evaluating the original model's text quality uses the original float32 forward.

**Write.** With RAMB=0 on entry, select the target bank and copy K then V. After both copies publish `ring_head=(old_head+1)&127` and `valid_len=min(old_len+1,128)`. Use unsigned comparisons so a count of `$80` remains valid. Both readers use the same resulting metadata. Reset discards the validity of old SRAM contents in O(1).

**Read.** The following two passes run to completion independently for each head, leaving four consecutive sets of 12 signed bytes in `r_i8`. For an empty ring write all 48 zero result bytes and restore RAMB. With a nonempty ring, visit exactly `valid_len` slots in newest-first order in **both** passes. Initialize `s=(ring_head-1)&127` at the start of each pass, then decrement with `s=(s-1)&127`. Equivalently `s=(ring_head-1-age)&127`. The newest key is age 0 after insertion. A full scan starting in the middle of a bank can comprise three contiguous segments, including the head-bank revisit after wrap. Switch when crossing 0→127 or 64→63, rebase the pointer to the proper bank's slot 63, and keep age increasing. Each pass resets age, slot, count and cursor.

1. **Score and max.** Cache the six query bytes for this head at `$FF80..$FF85`. For each valid slot compute the Hamming distance of the six key bytes at `key + 6*h`. One unrolled byte can use `LDH A,[q_byte] / XOR [HL] / INC L / LD C,A / LD A,[BC] / ADD A,D / LD D,A`, where B=`$41` and D starts at zero (11 M/byte). `INC L` is safe inside this payload. Use a full cursor or the slot formula between slots. Popcount is 0..48. Concordant bits produce `s_int=48-2*pop`, from +48 to −48 in steps of 2. Fetch the LE score-table word at `$4900 + 98*(4*reader+h) + 2*pop`. Generate this table with signed multiplication by the exported u8 multiplier (0..127). For h < 2, add the sign-extended byte at `$4300 + 256*reader + 128*h + age`. For h ≥ 2 use the score term directly. Store each signed z at `z_buf+2*age` and update the signed i16 maximum. Seed the maximum from the first real score (or −32,768). For a signed compare, XOR both high bytes with `$80`, compare unsigned high bytes, then compare low bytes unsigned on equality. Bounds are −6,224..+6,223.
2. **Weights and values.** Clear all 36 accumulator bytes and both denominator bytes before each head. For every valid age compute the **16-bit** subtraction `t=z_max-z` with borrow between bytes (0..12,447). If the high byte is nonzero, index the exp LUT at 255. A zero high byte selects the low-byte index. The exported U=32 table has `EXP[0]=255`, `EXP[199]=1` and `EXP[200..255]=0`. On zero weight, advance the score/slot cursors without fetching any of the 12 values. On a nonzero weight add w once to unsigned `den`, then accumulate each `w * signed(value[j])` using the 12 bytes at `value+12*h`. Limit both passes to the valid count. Equal maxima each get 255.
3. **Normalize.** A nonempty head has at least one weight 255. For each channel return `floor((2*acc[j]+den)/(2*den))` as a signed byte. Clear or overwrite the output even in the empty case. Place output j at `r_i8[12*h+j]`. The next reader starts from its own Q and tables and reuses all the temporary space.

**Signed MAC.** All products fit i16 (−32,385..+32,385). Two exact entry paths fit in the same switchable bank. Dispatch **once per nonzero head-slot**, share its w across 12 channels and advance the scan cursor once after all 12. For weights 1..16 the two ROMX lookup planes contain `lo/hi(w * i8(index))` for every byte index 0..255. For larger reachable weights, the host emits a small constant-multiply loop per distinct w. The U=32 exp table has 98 distinct nonzero weights, so at most 82 such loops. For each larger w, emit one callable loop with its label immediately before PUSH DE.

```text
BC = SRAM source, DE = &acc_buf[0]
for each of the twelve channels:
    PUSH DE
    A = [BC]; INC C                       # values stay within one 64-byte slot
    E = A; ADD A,A; SBC A,A; D = A        # DE = signed v, HL = first v
    H = D; L = E
    for bits of w below its leading 1, MSB first (expanded by the host):
        ADD HL,HL
        if bit == 1: ADD HL,DE
    POP DE
    call add_signed_HL_to_acc_at_DE        # DE += 3, BC survives, Z = (E == $C6)
    JR NZ, next_channel_for_this_weight
    RET
```

The 82 large-weight loops occupy 1,996 bytes with this layout. Each has 16 fixed instruction bytes plus one byte per 16-bit add. The 82 constants need 684 such adds in total. This leaves 2,596 bytes in the main code region for the shared routines, in addition to any explicit entry-page slack. The add routine adds L, then H with carry. For the third byte add the carry and subtract 1 iff bit 7 of H is set. `BIT` preserves carry. `INC E` is safe for the 36-byte accumulator at `$D5A2`. An equivalent implementation performs `ADC A,0` on the old high accumulator byte and then conditionally `DEC A`. Use the same signed-extension rule for the two-table kernel. Its unrolled channel body uses DE for the SRAM source, HL for the acc cursor and BC for the table address. Read the raw signed byte into C, add the low plane byte, `INC B`, save the high plane byte in C, add it with carry, then propagate carry and its saved sign into the third byte. `DEC B` selects the low plane again. A channel takes 30 M with the sign branch balanced. Slot alignment permits `INC E` while reading its 12 bytes.

The fixed-w shift/add multiply alone takes `2*(floor(log2(w)) + popcount(w) - 1)` M, at most 28 M, and handles signed values directly. For comparison the existing ROM0 `mul16x8` entry with nonzero A and D=0 takes 71 M including CALL and RET, before signed correction and the accumulator update. It remains an exact cross-check using A=w, DE=abs(v), then negating HL when v<0. Its Q/R planes at `$3800/$3A00/$3C00/$3E00` are always visible from ROMX. The choice of a constant multiplier or a common-weight table saves cycles. ROM banking permits all three implementations.

**Signed division.** Let `a=acc[j]`. With `den <= 128*255 = 32640` and `|a| <= 127*den <= 4145280`, `D=2*den <= 65280` fits unsigned 16 bits. The signed numerator N lies in [−8,257,920, +8,323,200]. Thus widening to four bytes is convenient and covers even the nominal signed-25/unsigned-17-bit interface. Form N by sign-extending the three-byte accumulator *before* doubling and adding the zero-extended denominator. Use the following unsigned division after sign adjustment.

```text
if den == 0: return 0
D = 2 * zero_extend(den)
N = 2 * sign_extend_i24(a) + zero_extend(den)
negative = N < 0
U = (-N + D - 1) if negative else N
q = 0
for bit in 6,5,4,3,2,1,0:
    if U >= (D << bit): U -= (D << bit); q |= 1 << bit
result = -q if negative else q
return signed_byte(result)
```

Use unsigned multi-byte comparisons and subtract-with-borrow for U and the shifted divisor. Compute `D<<6` from den into the shifted-divisor scratch at the start of each lane, then shift right by one after each quotient bit. The quotient magnitude is at most 127 because the weighted mean is in [−127,127], and the formula rounds it to nearest with ties toward positive infinity. Hence seven quotient bits suffice. For N<0 write `−N=kD+r`, `0<=r<D`. The mathematical floor is −k when r=0 and −k−1 otherwise. Unsigned `((-N)+D-1)/D` returns k or k+1 in those same cases. Negating it gives the exact Euclidean quotient, including exact multiples. Test `(N,D)=(-1,2),(-2,2),(-3,2)` → −1,−1,−2. On the weighted-mean interface, equal weights on [−1,0] return 0, on [−2,−1] return −1, and on [0,1] return 1.

## 4. Shell and prefill

Update the MoE arm of `is_supported_interactive_subword_topology` from `6..=8` to `4..=8` and its diagnostic/doc text. Keep the existing paging, vocabulary, width, state-slot and expert bounds. When the memory plan is present, verify the supported geometry, reader order, split masks and placements separately. Features the fixed kernel cannot encode must fail at planning. Feed the exported per-slot decay bytes to the existing recurrent update; the Champion uses four contiguous bands of 48 slots with raw values 128, 224, 248 and 252. [Shell entry and warm loop](../../gbf-kernel/src/asm_impl_shell.rs) · [Python prefill](hybrids.py)

On every new generation at the shell's existing post-tokenization state reset, clear the recurrent state, `ring_head` and `valid_len`. Initialize ring metadata at cold boot as well for callers that can enter a token path directly. Ring SRAM, including padded bytes, may contain poison. Only valid entries participate. Preserve both input ID bytes as set from the existing tokenizer row.

| Operation | Intermediate BPE ID (indices 0..P−2) | Last BPE ID and each subsequent sampled feedback ID |
|---|---|---|
| Recurrent state | `advance_state` once, then generated state-out chunks and `state_out_ep` | Same |
| Blocks 0, 1, 2 | Run all three complete FFNs | Same |
| Post-block 2 | Shared norm/LUT, K, V, insert once, restore RAMB=0, return | Shared norm/LUT, K, V, Q1, insert once, read using Q1 including self, apply O1 |
| Blocks 3 and 4 | Skip | Run both, then Q2/read/O2 after block 4 |
| Vocabulary and sampler | Skip both, leave make zero RNG draws | Fresh final norm, full six-tile head and usual page fold. Existing `ss_gen_loop` draws once per generated token |

Factor a shared ROM0 prefix subroutine ending after **K/V projections**; full and prefix-only entries both call it. Prefix-only then inserts and returns. Full computes Q1 on the still-live LUT, inserts, reads, and continues. This avoids duplicating three blocks' driver code. In `ss_warm_loop` route the intermediate-ID call to this prefix when Hopfield is present. `ss_warm_last` still calls the full forward. When P=1, call the full path exactly once. P=0 remains an idle-shell submission. The final prompt ID's logits feed the first sample before any sampled ID is forwarded. Keep the original `advance_state`-only warm path for models without Hopfield. Prefix parity follows because this model's only cross-token mutable tensors are the recurrent state and KV, and both have reached their final values by this return.

## 5. Timing and acceptance

At 1,048,576 M-cycles/s, the previous 10.007 s/token figure is 10,492,630 M. Its cost function adds `FFN_NORM24 + FFN_LUT_UP` once **per read site**, already sharing K/V/Q1. Sharing saves 369,670 M (0.353 s) relative to an implementation that independently normalizes all three matrices. Deducting that from the published number would count the saving twice. The old model also assumes just 24 M per signed value MAC. [Hybrid budget loop](run_hybrids.py) · [Kernel rates](cost_model.py)

**Observed weights.** I used the 12k CPU Hard-QAT checkpoint (SHA-256 `759fb8a5eba016e4c242c2b265d80982833a37d9b7bc4d50a7e2096da9d319ca`). To reproduce, load `HybridModel` with the checkpoint design/state dict, call `set_qat(True,True)` and `eval()`, and run one batch of eight 256-token excerpts from Sci-Fi `val.npy` with empty initial state. Starts are `np.linspace(0, len(val)-256, 8, dtype=int)`. At each reader capture `retrieve`'s hard `w` under its valid mask for query positions 127..255 inclusive. That gives 132,096 full-window scores per head.

| Reader | Head 0 zero | Head 1 zero | Head 2 zero | Head 3 zero | Exported multipliers |
|---|---:|---:|---:|---:|---|
| Post-block 2 | 84.86% | 60.26% | 15.09% | 13.44% | 2, 3, 6, 4 |
| Post-block 4 | 33.75% | 14.03% | 11.52% | 39.12% | 5, 6, 7, 8 |

Of 1,056,768 candidate head-slots, 359,395 (34.009%) skip the twelve value loads/MACs, 465,590 (44.058%) use the common-weight product pages, and 231,783 (21.933%) use the shift/add path. All valid slots still participate in scoring and max selection. At the old model's 24 M/MAC, applying **only** the measured zero skip to the old estimate gives **9.911 s/token**. Even eliminating *all* MACs at that rate would give 9.725 s. The sample provides workload counts from Hard-QAT. Emitted DMG instruction counts and integer-oracle weight frequencies are still needed.

| Full L128 steady token | Planning M-cycles | Basis |
|---|---:|---|
| E27×5 baseline, six generated head tiles | 8,955,498 | Measured-component baseline |
| 12k state-out row-code adjustment | −57,911 | Same encoder and instruction costs give 628,761 M for baseline rows and 570,850 M for Champion rows, excluding chunk dispatch |
| Two norm/48-group builds | 369,670 | 2 × (126,400 + 58,435) |
| K/Q1/Q2 and signed-bit packing | 417,438 | 3 × 192 × (714.72 + 10), rounded |
| V and requantization | 50,182 | 48 × (714.72 + 330.73) |
| Two O dot products and 12-group LUT builds | 97,831 | 2 × (58,435/4 + 192 × 714.72/4), row-length extrapolation |
| O scale, grid conversion and residual | 105,600 | 384 × 275 M allowance. The 12k O scales all fit u8 |
| Both score and weight passes, excluding value MACs | 199,680 | 1,024 head-slots × 195 M, including 66 M for six XOR/popcounts, table lookup, max, score revisit, cursors, dispatch and denominator |
| Nonzero value MACs | 367,247 | 12,288 opportunities × (44.058% × 30 + 21.933% × 76) M |
| Normalization | 33,600 | 96 channels × 350 M for the bounded quotient |
| Insertion, outer dispatch and RAM bank switches | 2,000 | One 72-byte write and at most 3 segment selects per head per pass, one bank-0 restore per public read/write |
| **Estimated total** | **10,540,835** | **10.05 s/token** |

Varying O epilogue cost from 220 to 350 M/row, pass overhead from 150 to 235 M/head-slot, rare MAC cost from 64 to 84 M, division from 260 to 480 M and outer overhead from 1k to 5k M yields **9.95–10.16 s/token**. This is a sensitivity range based on instruction-cost assumptions. The updated time estimate supports approximately ten seconds per full-ring token. Reaching 9.3–9.6 s/token needs additional measured savings. The old 4,553,178 M prefix estimate also included the shared writer norm and LUT. Adjusting its state-out row count gives about 4.50 million M-cycles (4.29 s) per intermediate prompt ID. Early full reads on a cold ring scan fewer than 128 slots.

**Wave 2 acceptance.** Use the same checkpoint hash, exported tables, input IDs, initial state and RNG seed on both sides. Run `IntStateLoweredModel::step` with the same mutable `HopfieldRingState` on every token. Its write/read traces expose K, V, Q, r, both O dots and both residuals. The host `prefill` that steps all prompt IDs is an independent oracle for the shortened shell path. [Integer reference](../../gbf-kernel/src/state_model_ref.rs)

| Gate | Compare or assert |
|---|---|
| Packing and linkage | Verify every T-MAC tile row stays in one weight bank. Decode representative primary/suffix rows including a bank crossing. Assert ROM0 driver ends by `$3800`, Hopfield sections fit bank 421 (recomputed for other checkpoints), all six head tiles cover IDs 0..1023 once, image and header sizes match. |
| Scalar boundaries | Sign-pack all-zero dots and a single negative at each bit position. Check RNE ties of both signs, saturated p, unsigned 16-bit scale extremes, Q19.5 positive/negative wrap, `d=199/200/255/256`, signed bias −128, and both extreme multiplier values. Compare all 256 value byte indices at every reachable w against a widened signed multiply. |
| Ring and division | Poison all SRAM banks differently. Verify empty, 1, 63, 64, 65, 127 and 128 valid slots. Write at least 129 tokens. Check newest/oldest age after wrap, slot 63/64 and 127/0, both reads' denominators/outputs, padding, bank-0 canary, and RAMB on every exit. Include all-same keys/values, equal scores, all weights 255 (`den=32640`), extreme accumulators and negative half ties. |
| Prefix and shell | Differentially run full-forward-per-ID versus optimized prefix, fresh and preloaded full ring. Compare final recurrent state, live slots, ring metadata, final residual, all 1,024 i24 logits, sampled u16 IDs and RNG state. Check single-ID and repeated prompt submission, including IDs above 255. |
| Speed and quality | In the emulator record DMG M-cycles between consecutive token boundaries at full occupancy, prefix M/ID, first-output latency, weight histogram and selected bank transitions. Report sample size and distributions. Compare text or validation quality alongside device↔integer bit parity. A prefix-shortened shell trace cannot establish full-window speed. |
