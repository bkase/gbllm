# Champion interactive DMG shell architecture

Implement the polished layout in the **typed Hopfield subword shell**. Choose a 20-column story, an OAM keyboard cursor and a bank-independent compute callback. Keep the LCD scanning and interrupts disabled throughout inference. The timings and space figures below distinguish the shipped cartridge from proposed service budgets.

## Screen and text contract

Use unsigned BG addressing, 8×8 objects, SCX=SCY=0 and window off. Map A starts at $9800, map B at $9C00. Each hardware row is 32 bytes, of which 20 are visible. In screen coordinates:

| Rows | Idle / typing | Submitted / complete |
|---|---|---|
| 0 | Title and thin top rule | Same |
| 1–10 | Last story, initially blank | Prompt followed immediately by continuation, 200 visible cells |
| 11 | Raw prompt echo, including the keyboard's return-arrow tile | Remains intact until completion, then clears |
| 12 | Input hint / divider | Phase and token count |
| 13–16 | Existing 4×19 keyboard, same JOYP geometry | Mascot at pixel (8,104), ring, expert, block, memory occupancy and token bar |
| 17 | Controls | Status / completion |

On DONE keep the completed story visible. Restore the keyboard and accepting input on return to idle. Leave the DONE status until the next typing action. Preserve the existing one-frame-per-input-poll contract. A timed capture can dwell on DONE without delaying return to idle.

**Single painter.** Replace the typed-shell use of the shared LCD-off byte renderer with a UI-bank span entry taking HL=data, B=byte count. In `emit_subword_ui_gen_begin`, clear the story, set row=col=0, and pass HL=sh.prompt, B=[sh.plen] directly. Then publish the cursor. On each sample pass HL=tw.row_buf+1, B=[tw.row_buf] to the same entry after the existing ROMX-to-WRAM copy. Carry the same cursor across calls. Never insert an automatic separator. The current internal cursor is `sh.tcur`; export `subword_cell` as its alias. Publish row*20+col (200 is the one-past-end sentinel). Store row and col separately for the renderer. An exact right-edge fit uses col=20 until the next byte. A block cursor is shown at the following physical cell when that cell exists. Erase the old cursor before editing, including when the following operation is a newline or wrap.

Use **span-local wrapping** so typing the prompt needs no tokenizer access and painting a sampled token needs no lookahead into a future sample. Each run is one optional ASCII space plus subsequent non-space, non-LF bytes. A second space starts a new run. If the run exceeds the remaining columns at a nonzero column, advance once and drop its single leading separator. LF advances exactly once, even after an exact fit. Preserve leading spaces at column zero, except the separator consumed by that wrap. Non-printable bytes other than LF occupy one question-mark tile. When a later BPE fragment overflows mid-word, carry the already painted tail to the next row if the joined word fits there. Locate its start by scanning back to the last space on the current row. A word already starting at column zero may exceed a full line and break at a span boundary. This bounded 20-cell repair keeps “wishes” intact even when the model emits it in two pieces. These rules also cover an empty span, repeated spaces, consecutive LFs and punctuation.

Reference implementation for the new typed benchmark mirror (row-major tiles only):

```rust
fn expected_story_bg(prompt: &[u8], ids: &[u16], table: &[Vec<u8>]) -> [u8; 200] {
    fn next_line(bg: &mut [u8; 200], row: &mut usize, col: &mut usize) {
        *col = 0;
        if *row < 9 {
            *row += 1;
        } else {
            bg.copy_within(20..200, 0);
            bg[180..].fill(b' ');
        }
    }

    let mut bg = [b' '; 200];
    let (mut row, mut col) = (0, 0);
    for mut span in std::iter::once(prompt)
        .chain(ids.iter().map(|&id| table[usize::from(id)].as_slice()))
    {
        while let Some(&first) = span.first() {
            if first == b'\n' {
                next_line(&mut bg, &mut row, &mut col);
                span = &span[1..];
                continue;
            }
            let mut len = 1;
            while len < span.len() && !matches!(span[len], b' ' | b'\n') {
                len += 1;
            }
            let mut run = &span[..len];
            span = &span[len..];
            if col != 0 && len > 20 - col {
                let line = &mut bg[row * 20..row * 20 + col];
                let mut carry = [0; 20];
                let mut count = 0;
                if first != b' ' {
                    if let Some(space) = line.iter().rposition(|&tile| tile == b' ') {
                        let tail = &mut line[space + 1..];
                        if tail.len() + len <= 20 {
                            count = tail.len();
                            carry[..count].copy_from_slice(tail);
                            tail.fill(b' ');
                        }
                    }
                }
                next_line(&mut bg, &mut row, &mut col);
                bg[row * 20..row * 20 + count].copy_from_slice(&carry[..count]);
                col = count;
                if first == b' ' { run = &run[1..]; }
            }
            for &byte in run {
                if col == 20 { next_line(&mut bg, &mut row, &mut col); }
                bg[row * 20 + col] = if (32..=126).contains(&byte) { byte } else { b'?' };
                col += 1;
            }
        }
    }
    if row * 20 + col < 200 { bg[row * 20 + col] = 0xA0; }
    bg
}
```

SM83 wrap decision after the bounded lookahead (B=run length including separator, HL=run start, B≤20 for this shell). Branch before touching the destination. Preserve the remaining span count around the run.

```asm
    ld a,[col]
    or a
    jr z,.paint
    add a,b
    cp 21
    jr c,.paint
    call wrap_with_tail  ; preserves HL, B; next_line + optional carried prefix
    ld a,[hl]
    cp $20
    jr nz,.paint
    inc hl
    dec b
    jr z,.run_done
.paint                   ; B positive; sanitize + emit B bytes
```

For wrap_with_tail use the pre-edit row with the old cursor removed. Scan back at most col cells and copy the tail (≤19 bytes) to +D0 before clearing it. Use that scratch exclusively for the carry on this path and stream it to the hidden map. For a normal token, plan the edits while the LCD scans. A fresh VBlank is 1,140 M-cycles. Unroll short contiguous copies into row segments and bound the **whole** commit (including old cursor removal, holes and new cursor) before writing the visible map. For a general batch use the inactive map. Build it from the visible map with its cursor replaced by space, apply all edits there, then publish by changing only LCDC.3 at the next VBlank edge. Guard even *inactive* VRAM reads and writes against mode 3. A mode-0/1 STAT check immediately followed by one VRAM byte access is safe with IME clear and the following mode-2 margin. For repeated overflow, prewalk the span to count evicted rows, copy only surviving rows directly to their final position, then paint surviving new bytes. Clear vacated rows. Initialize both maps' chrome, and resolve current HUD, keyboard and prompt on the destination before the flip. Keep the active bit in UI WRAM. The renderer owns publication between token boundaries and can suspend animation commits during map preparation. This gives a single tear-free row scroll per publication. Global SCY always stays zero.

For the shipped forest case, replaying the pinned 24 IDs against the ROM's 16-byte decode rows produces the following visible lines. The final cursor is cell 126 (zero-based), and SHA-256 of all 200 raw row-major tiles is `0a2980652c4f3380634cd8773009b753284f736ef6cf26478bcab1bdbd5e87c7`.

```text
Deep in the forest,
a girl named Mia
found a strange
stone. The stone was
said to hold the
power to grant
wishes█
```

The five documented prompts and continuations are short enough for this viewport in ordinary wrapping. A 20-byte prompt and 24 tokens of up to 11 bytes can total **284** bytes before wrapping, and LFs can exhaust rows sooner. Scrolling is required. Remove the typed-polished branch from `sh.tfull` to `ss_gen_done`. End at the configured sample count. Mirror that rule in the polished host generator. Keep demo and legacy fill-stop behavior on their original paths.

## Pattern memory and objects

With LCDC=$93 on map A ($9B on B), tile n starts at $8000+16*n. DMG has one VRAM bank. $8800..$8FFF is the upper half of this same unsigned table. $9000..$97FF is the extra signed-address BG region and can stay unused.

| IDs (hex) | Pattern contents |
|---|---|
| 00–1F | 0A keyboard return-arrow glyph. Other IDs reserved |
| 20–7E | 95 printable ASCII glyphs, byte equals tile |
| 7F | Reserved |
| 80–87 | Top, bottom, sides and four corners |
| 88–90 | Nine bar fills, 0 through 8 pixels from left |
| 91–98 | Eight ring phases |
| 99–9C / 9D–9F | Four neural indicator levels / three star tiles |
| A0 | Solid story insertion cursor, existing test value |
| A1–AF | Reserved |
| B0–BF | Mascot. Four frames of TL,TR,BL,BR in consecutive tiles |
| C0–C3 | Four transparent-center keyboard bracket/sparkle frames |
| C4–FF | Free |

Keep the compile API's 128-tile font input. Upload its lower 128 patterns at boot, then only the named custom ranges. Replace the second 2,048-byte complemented-font upload and inverted-key stores in typed init/move. This frees 128 index positions before custom allocations. Boot waits for VBlank before disabling LCD once for initialization. Clear all 40 OAM entries before enabling sprites, including flags on active objects. Budget cold boot against the JS 100,000 M-cycle boot/idle cap (baseline 89,907). Initialize only visible chrome and lazily prepare the second map when necessary if a second full clear would exceed it. Set OBP0 to $E4 and give transparent pixels OBJ color 0. Objects 0..3 form the mascot, object 4 the selection bracket. For each screen position (x,y), OAM bytes are (y+16,x+8,tile,0). Hide unused objects with Y=0. In typing mode the bracket follows `sh.kbcur` at x=8*(index%19), y=8*(13+index/19). In compute mode hide it and show the mascot. The maximum active objects on a scanline here is two during compute. Use direct writes for these few bytes. No DMA buffer or HRAM DMA routine is needed.

## Compute checkpoints and timing

Emit hooks only for the polished plan. `emit_anim_ui` and `anim_tick` implement the older palette/scroll effect and its chunk frequency applies to a different lowering. The old charset shell uses prompt+$2A for its animation counter. On this shell that byte is the BPE token count.

“Stack home” means SP points into the live call stack in $DF00..$DFF0, including nested return addresses. Comparing SP with exactly $DFF0 would reject valid sites. DI stays in effect. Put the bounded service in **fixed ROM0** so it can also be reached from ROMX without touching MBC5 registers. For calls from separately assembled ROMX payloads, reserve a fixed ROM0 entry stub (e.g. an unused RST vector after verifying placement, or an explicitly allocated JP stub in the free driver interval). Use the same resolved absolute address in both emitters and assert the intervals in the packer. Prefer a three-byte JP at $37FD with a driver-end assertion at $37FD. This uses three bytes of the free interval. Never call out of a generated head row, V2 dispatch stream or state-out weight chunk before its SP-restoring return. Preserve AF, BC, DE and HL on every live-register path, including flags consumed by the next branch. Never write SPSAVE, model HRAM, tensor memory, SRAM, ROMB0/1, RAMB or RNG. Count the deepest nested call and saved pairs against the $DF00 stack floor.

| Checkpoint | Exact emission site | Intermediate prefill | Final prefill and full generation pass |
|---|---|---:|---:|
| State in / out | In `emit_forward_state_stage`, immediately after CALL advance_state and CALL state_out_ep | 2 | 2 |
| FFN | After each `emit_forward_ffn_block` in `hop_prefix` and `emit_hopfield_forward_body`, before xdump/slot work | blocks 0–2 | blocks 0–4 |
| Insert | After `call_hop(E_WRITE)` in both paths. Writer and shared reader Q work retain their existing order | 1 | 1 |
| Retrieval | After each complete `emit_reader_read_o`, including apply-O | 0 | blocks 2 and 4 |
| Head tiles | In SramFull tile loop, immediately after CALL tmac_gen_tile_run | 0 | 6 |

These are **six** semantic checkpoints per intermediate token and **sixteen** per full pass. Existing Deep-in-the-forest timings give only 1.34–1.40 opportunities/s during intermediate prefill and about 1.63/s during steady generation. Only a fraction would land in VBlank. Token 0 samples already-computed final-prefill logits. It has no separate full pass. Stage-only hooks cannot deliver smooth animation.

Add a second, cheap poll at regular work boundaries. Emit it after the state-out `chunk_run` bank call, after `tmac_gen_call_hl` while the descriptor and BC are still saved, and **between** row batches in `emit_tmac_tile_loop_rows`. Packed FFN rows advance HL through weights with an ordinary stack. Generated head chunks explicitly save SP to SPSAVE, repeatedly load SP from LUT addresses, then restore SP and RET. The descriptor loop is the correct side of that RET. For reads, poll at batch boundaries between completed `hb_p1` / `hb_p2` slots (preserve Z from `hb_scan_next`), and between heads. For FFN/head LUT builds, use the outer group loop after the group routine returns. Cover long norm, router, state and up/down epilogue lane loops by batches if their measured gaps exceed the service target. BPE can poll between merge passes on its ordinary stack. Do not use software counters or save four pairs **per row**: partition trips into batches retaining the existing hot row body and handle the final short batch. Start around 32 packed rows per poll, then choose batch sizes per loop from the instrumented disassembly. ROMX routines with fixed entry offsets require a fresh placement check after changes.

**Clock and admission.** In this dedicated shell initialize TAC disabled, TIMA=TMA=0, clear timer IF.2, then TAC=$04. Keep IE=0, IME=0. The DMG timer overflows every 65,536 M-cycles, exactly **16 Hz**. Observe the sticky request by polling IF, without servicing an interrupt. Compose a ring step per accepted beat and advance the four-frame mascot every other beat (8 poses/s). About 69 and 157 beats fall within representative 4.3 s and 9.8 s tokens. Separate hardware cadence from committed poses. Coalesced requests lose beats if service is late. At a site with dead AF the cheap poll is `ldh a,[$0F] / bit 2,a / call nz,ui_service` (8 M-cycles on miss). A live-AF caller must wrap the entire poll, or place it at a proven dead-AF site. Preserve the other pairs on the taken path. Do not ACK a deferred update. On successful service clear only IF.2. Poll opportunities of order 64/s are the starting budget. Measure actual inter-poll times, not just averages.

**PPU commit.** First prepare the values in CPU registers. Sample LY immediately before admission. Accept LY=144..150 for an entire bounded burst of at most 180 M-cycles from the LY read through the final write (at least two complete lines remain before line 153). Reject LY=151..153. To avoid VBlank starvation, also accept LY=1..95 on unobstructed story lines. Compute sprites and animated HUD cells are all below those lines. With SCX=0, window disabled and no OBJ on the admitted scanline, mode 0 has 204 dots. Observe mode 3, then its transition into mode 0. For a nonblocking entry, return with IF pending if the first STAT read is outside mode 3. After observing mode 3, wait only until it ends. Use a tight `ldh a,[rSTAT] / and 3 / cp 3 / jr z,.wait` loop. Allow 16 M-cycles from the physical transition through loop exit (poll period plus exit instructions) and cap the unrolled burst at 30 M-cycles (120 dots). For instance load A from a saved base register, write four consecutive tile numbers to $FE02/$FE06/$FE0A/$FE0E using four absolute stores and three INC A, then write a ring ID and one indicator tile from registers to their preselected destinations. With two LD A,r / LD [a16],A indicator stores this costs 30 M-cycles (1+16+3+10), including the last bus access. Resolve active-map address and all arithmetic before checking mode. A pose and ring update then appear together when the PPU later reaches the panel. Never use a late mode-0 sample alone to authorize an OAM write. Service idle OAM positions and larger telemetry updates in budgeted fresh VBlank batches. Keep global palette and scroll steady. [DMG rendering timing](https://raw.githubusercontent.com/gbdev/pandocs/master/src/Rendering.md) · [VRAM/OAM access](https://raw.githubusercontent.com/gbdev/pandocs/master/src/Accessing_VRAM_and_OAM.md) · [Timer registers](https://raw.githubusercontent.com/gbdev/pandocs/master/src/Timer_and_Divider_Registers.md)

**Liveness and cost gate.** Phase-lock can starve a poll gated on both LY and mode 3. At a due beat on LY=1..95, if the nonblocking attempt missed, allow the next due retry there to wait for mode 3 and then mode 0 (bounded to approximately one scanline plus poll slack). Alternatively use the early-VBlank burst. Record the largest gap between successful commits; require ≤125 ms through both prefill and full forward, plus sustained visible movement through BPE. Tune outer batch sizes or add a poll at an uncovered ordinary-stack loop if this fails. A simple budget for one second is 64 missed polls × 8 M + 16 taken services × 140 M = 2,752 M, leaving about 394 M/s for batching and other instrumentation below 0.3%. The 140 M is an *average allowance* including register saves, failed admissions, waiting and publication. Count all executed instructions, including gating on hot paths. At 1,048,576 M/s strict 0.3% allows ~13,527 extra M (12.9 ms) per 4.3 s and ~30,828 M (29.4 ms) per 9.8 s. Do not wait for the next VBlank at each model checkpoint. The current ROM has no such callback; exact achieved refresh and slowdown require a rebuilt cartridge. Gate on A/B cycle measurements as well as these budgets.

## Telemetry and storage

Use the planner's actual pointers. The shipped symbol page is $CC00. Reserve sixteen bytes in its two unused gaps; this changes neither page size nor tensor addresses:

| Offset from sh.prompt | UI owner |
|---|---|
| +14..+1F hex | phase, block, active map bit, beat/pose counter, retry flag, story row, story col, old cursor cell, span remaining, run length, scroll count, dirty HUD mask |
| +3A..+3D hex | last published phase count, block, expert, valid_len |

Both ranges lie in the existing cold-boot clear below +C0. The typed prompt occupies +00..+13, controls +20..+29, tokenizer fields +2A..+39, u16 IDs +40..+BF and decode buffer +C0..+FF. Assert these intervals disjoint in the typed planner. Do not allocate from the stack or reuse the legacy animation counter. For preplanned paint edits, the **typed** validated row currently has at most 11 decoded bytes, with stride ≤16; reserve +D0..+FF as up to 16 triples (cell or segment descriptor, value, auxiliary) during paint only, with a stride≤16 build assertion. A 20-byte prompt is already one contiguous source and can use short row spans directly. Streaming hidden-map scrolling needs no WRAM framebuffer.

Set phase on accepted START before the tokenizer call (BPE), after `subword_tokenize_done` (PREFILL), at warm-loop exit before the first sample (GEN), and before the completed screen is published (DONE). During warm loop show `[sh.widx]+1 / [tw.token_len]`. `sh.gcount` is the number already committed on entry to sampling; it still lags by one at `subword_token_boundary`. Display the committed count there as gcount+1 and the requested total from n_gen_tokens. Prefix/final passes retain their real phases. Write block 0..4 at FFN entry, sentinel $FF outside FFN. Mark expert valid only after the router setup call returns and read the low-byte index from S_EXPERT_SEL_ADDR ($C2E8); clear validity at next block entry. A reserved block flag bit can encode router-ready. Read the actual one-byte `plan.layout.hopfield.valid_len` (=ring_head+1) after insert, 0..128 inclusive. Store latest stable expert/block at router completion so the HUD can still show the last selection while in head work. Format digits outside the raster burst. For the bar use floor(8*N*done/total) pixels with a widened numerator for N cells. Map each cell to tile $88+clamp(pixels−8*i,0,8). A token bar can update differing cells at render publication. Show memory occupancy as a separate 0..128 count and expert as 00..26; never substitute animation time for a model fact. At semantic changes mark fields dirty. To bound cost, publish the latest values in small pieces at admitted beats, rotating the extra indicator cell across dirty fields. Prepare multi-digit field changes together and publish them in a single fit-checked transaction on a separate beat or in early VBlank.

## Space gates and parity evidence

The local Champion build report names ROM SHA-256 `f39f0f086ab853e83288269d1dcd79db47114e1aca809721a655dbd2c5f47f02`. Its ROM is padded to 8 MiB. Logical use is **506 / 512 banks**. The linked driver is **10,579 bytes** starting at $0150, so the next free address is **$2AA3**. $3800−$2AA3 = **3,421 bytes** before quarter-square tables. UI payload is **2,849 / 16,384 bytes**, leaving **13,535 bytes (13.22 KiB)** nominally. The tokenizer payload is 3,833 bytes. The planner tail-packs generated head chunks into available bank tails, including extra-bank tails. UI growth competes with those chunks. Keep art, font and text code in the existing UI bank, put only hooks and raster service in ROM0, and pass final extra lengths back through the packer. Assert driver/stub/table separation, bank_count≤512, n_tiles=gen_tiles=6 and 32 KiB SRAM. Report the resulting counts. The six spare banks are a cartridge-wide allowance, not an independent UI allowance.

* Compare baseline and candidate with the same compiled checkpoint, tokenizer, real typed inputs, deterministic seed $5EED, top-k 4, temperature 0.6 and generation cap 24. Run the five prompts in `docs/experiments/interactive-scifi-champion-b5-e27/README.md`, including “Deep in the forest” and “The ancient dragon”. Match all BPE IDs, sampled u16s and RNG at the same boundaries. For the forest case check the six prompt IDs and all 24 pinned IDs in `interactive-acceptance.js`, including 44 first and 946 last, and final RNG 565. Preserve optional second-session continuity. Compare recurrent state, ring data/metadata, selected expert and heap/logit snapshots at matched model boundaries for one run. Assert no debugger memory writes.
* Run `scripts/review/scifi-champion-b5-e27-acceptance/verify.sh` with the candidate ROM and matching symbol file and rerun `verify-interactive-subword` on the real export. Keep the existing public idle, tokenize-done, warm-boundary, token-boundary, generation-done and WRAM symbols. Add aliases for phase, block, active map, cell, valid_len and expert. Capture each row starting at selected map + 32*(1+row). Compare all 200 cells to the reference including spaces and $A0 at gen_begin, each token boundary and DONE. The existing JS pins IDs and materializes transcript tiles; the Rust runner already asserts tile equality. Update the JS to assert story cells independently too. Both currently start at row zero and the Rust mirror renders only generated IDs. Keep row 11 prompt/reset checks, existing JOYP release timing and returned-to-idle semantics. Update the visual golden and transcript hash only after the explicit tile comparison passes. Keep old host mirror and layout for the pretokenized demo, charset shell and non-polished typed builds.
* Exercise exact-fit + LF, exact-fit + space, prompt ending midrow, empty decoded span, double spaces, split BPE words, an invalid glyph, bottom-right cursor disappearance and two successive scrolls including a multi-LF token. Use a repeated-submit test to catch stale story/telemetry state. Record the instruction/bus trace for every raster burst type at the latest admitted scanline and verify OAM mode, VRAM mode, intact SP and all 9 ROM-bank bits plus RAMB on return. Use instrumented runs for diagnosis and an uninstrumented build for cycle comparison.
* Compare the old and new boundary M-cycle vectors with identical JOYP inputs, separately reporting BPE, individual intermediate prefills, final prefill, first sampled token, the 23 steady tokens and DONE. Also compare hooks-on/off builds with identical rendering. For the strict kernel overhead test compare from first model instruction to model return, excluding UI setup. Report end-to-end numbers alongside it, including story publication and scroll waits. Enforce <0.3% on intermediate and full model passes and the requested per-token end-to-end cap for the acceptance prompts. First-token and boundary-only intervals have their own much shorter baselines. Capture the distribution of successful beat intervals and max gap per phase. A moving idle cursor or a monitor-side animation cannot prove movement during inference.

## Real emulator recording

Add a `gbf-bench` binary named `record-dmg-video`. At this revision `anim-preview` targets the older charset shell and begins capture after warmup. The proposed recorder loads the **built .gb and matching .sym** in `Emulator` with `PostBootDmg`, uses the existing subword typing script, and streams actual completed 160×144 LCD frames from `framebuffer()`. Hold each JOYP state through one idle poll and release at the next as in the typed acceptance. Release START at tokenize-done. Continue frame sampling through every long forward pass and for 90 frames of completed story. Schedule captures against absolute device clock deadlines separated by **70,224 dots** (456×154), anchored to the first completed LCD frame after boot. Split runs at the next PC event or next capture deadline, whichever comes first; account for instruction overshoot from the emulator clock. Sample during typing and compute alike. Never fill missing compute frames with duplicates from token boundaries. Record phase transitions and their clocks as a verification log on stderr. Use one fixed four-color RGB24 palette, e.g. #E0F8D0, #88C070, #346856, #081820 in shade order. Only frame bytes go to stdout.

Proposed command after implementation (native cadence 262144/4389 frames/s):

```sh
set -o pipefail
base=artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive
cargo run --quiet --release -p gbf-bench --bin record-dmg-video -- \
  --rom "$base.gb" --sym "$base.sym" --prompt 'Deep in the forest' --rgb24 - | \
ffmpeg -f rawvideo -pixel_format rgb24 -video_size 160x144 \
  -framerate 262144/4389 -i pipe:0 -vf 'scale=640:576:flags=neighbor,setsar=1' \
  -c:v libx264 -preset slow -crf 12 -pix_fmt yuv420p -movflags +faststart champion-dmg.mp4
```

Verify the output dimensions/rational frame rate/frame count with ffprobe, duration against the device-clock log, and multiple distinct mascot/ring crops **within a single intermediate prefill and a single steady token**. Compare the final native story crop with the acceptance framebuffer. Keep the native capture at 1× emulated time.
