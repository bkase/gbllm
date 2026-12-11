# Pocket Oracle: UI/UX design for the Game Boy story engine

Design proposal for the interactive subword shell (`build_state_subword_shell_rom_impl` in `gbf-kernel/src/asm_impl_shell.rs`), targeting the stock DMG at 160×144. Nothing in this document is implemented yet. Cycle and byte figures marked "est." are estimates, not measurements.

## 1. The concept

**The screen is a page, and the page is the story.** You type the first line directly onto the page. When you press START, the Oracle keeps writing from your last letter. The prompt never moves and is never erased, so the finished screen reads as one continuous story: your words, then the model's.

Three hardware layers carry the whole design:

| Layer | Role | What it buys |
|---|---|---|
| BG (`$9800`) | **The page.** A framed, 18-column, word-wrapped story, up to 30 lines deep in the 32-row map. | Scrolling is one register (`SCY`). The story is never repainted. |
| Window (`$9C00`) | **The drawer.** Keyboard while typing, neural console while computing. | It slides in and out with one register (`WY`), like a commercial DMG menu. |
| Sprites | **The cast.** Tok the star-cat, the writing caret, thought sparks, stars. | Everything that moves during compute is a 1–2 byte OAM write or a palette write. |

The console has four live instruments, each driven by real model telemetry:

- **Thought constellation**: 27 sockets in a 3×9 grid, one per MoE expert. As each of the 5 blocks routes, a spark lands on the expert it picked. Every token draws a different 5-star constellation.
- **Memory crystal and bar**: a 128-pixel bar where one pixel is one Hopfield slot (`valid_len`), plus a breathing crystal and a 3-digit count.
- **Think meter**: a 128-pixel gauge that fills during each forward pass and empties when the token lands, like an ATB gauge.
- **Phase tab**: `READING 03/06`, then `WRITING 12/24`, then `THE END 24/24`. All three words are 7 letters, so the tab never changes width.

A full story takes about 257 s for the six-token flagship prompt (0.49 + 5 × 4.3 + 9.67 + 23 × 9.80, from the measured timings in `docs/experiments/interactive-scifi-champion-b5-e27/README.md`). The design gives that wait motion at three speeds: palette shimmer every few ticks, sparks and the meter every second or so, and a new word every 10 seconds.

## 2. What is verified and what is assumed

| Fact | Source | Status |
|---|---|---|
| Font is `tile == byte`, 128 tiles at `$8000`, inverted copy at `$8800`; only `$20..$7E` and `$0A` (return arrow) have glyphs | `subword_font_tiles`, `emit_subword_ui_init` | Verified |
| So tiles `$00..$1F` and `$80..$9F` are free, except `$0A` and `$8A`: 62 tiles, no font changes | derived | Verified |
| Interrupts are off for the whole session; VBlank is found by polling `LY` | module docs, `ui_wait_vbl` | Verified |
| `chunk_run` calls `anim_tick` once per weight chunk when `plan.animate` is set | `emit_chunk_run` | Verified for the charset shell |
| The **subword** shell has no `anim_tick` label today | grep of `asm_impl_shell.rs` | Needs wiring |
| The UI bank is not mapped during compute (weight banks occupy `$4000`) | `chunk_run`, `map_ui` call sites | Verified; tick needs a bank-0 trampoline |
| `EXPERT_SEL` lives at `$C2E8` | `S_EXPERT_SEL_ADDR` | Verified |
| `valid_len` is a WRAM byte in `HopfieldWram` | `asm_impl_state_hopfield.rs` | Verified; address comes from the layout |
| A live "active MoE block" byte exists | brief | **Not found by name in the code**; see section 10 |
| Tick rate is 15–30 Hz during the Champion's compute | brief | Assumed; all rates below are in ticks |
| The UI bank has 13.5 KiB free | brief | Assumed |
| Token render currently turns the LCD off every token | `emit_ui_render_bytes` | Verified; this design removes it |
| `ui_gen_end` currently erases the prompt row | `emit_subword_ui_gen_end` | Verified; this design removes it |
| Shell page bytes `+$69..+$BF` are unused | `SubwordTokenizerWram` docs | Appears free; confirm before allocating |

## 3. Architecture

### 3.1 Registers

| Register | Value | Notes |
|---|---|---|
| `LCDC` | `$F3` | LCD on, window map `$9C00`, window on, tile data `$8000`, BG map `$9800`, OBJ 8×8 on, BG on |
| `WX` | `7` | Window flush with the left edge |
| `WY` | `96` typing, `88` console, `144` hidden | Written only in VBlank on the frame clock |
| `SCY` | `0`, or `8 × (line − 10)` when scrolled | May be written mid-compute |
| `SCX` | `0` | ±1 only for the typing "nope" shake |

The LCD is turned off exactly once, at boot, to upload tiles and clear OAM (all 160 bytes to 0; power-on OAM is garbage). After that every VRAM write is either inside VBlank or a synced poke (3.5).

### 3.2 Tile IDs

BG and window tiles go in `$00..$1F`; sprite tiles go in `$80..$9F`. Upload both after the two existing font copies so they overwrite the blank control-character tiles. Skip `$0A` and `$8A`.

| ID | Tile | ID | Tile |
|---|---|---|---|
| `$00..$07` | `TL T TR L R BL B BR` | `$80..$86` | `TOK_OPEN BLINK HAPPY READ VISOR SCAN_A SCAN_B` |
| `$08 $09` | `TAB_L TAB_R` | `$87 $88` | `TOK_BODY TOK_CHEER` |
| `$0A` | reserved (font return arrow) | `$89` | `CARET` |
| `$0B` | `SOCKET` | `$8A` | reserved (inverted return arrow) |
| `$0C $0D $0E` | `ICON_MEM ICON_ZAP CAP_R` | `$8B $8C $8D` | `SPARK TWINKLE MOTE` |
| `$0F` | spare | `$8E..$9F` | 18 spare |
| `$10..$18` | `FILL0..FILL8` | | |
| `$19..$1C` | `CRY_TL CRY_TR CRY_BL CRY_BR` | | |
| `$1D $1E` | `ARROW_UP ARROW_DN` | | |
| `$1F` | spare | | |

That is 42 custom tiles (672 bytes of ROM) with 20 slots spare. Sprites can also use font tiles directly, because the font sits in the sprite-addressable `$8000` block and its paper colour is 0, which is transparent on a sprite. The flying-letter effects in section 7 rely on this and cost no tiles.

### 3.3 OAM table

| OAM # | Sprite | Tile | Attr |
|---|---|---|---|
| 0, 1 | Tok head left, right | per pose | `$00`, `$20` (X-flip) |
| 2, 3 | Tok body left, right | `TOK_BODY` or `TOK_CHEER` | `$00`, `$20` |
| 4 | Caret | `CARET` | `$10` (OBP1) |
| 5–9 | Thought sparks, one per MoE block 0–4 | `SPARK` | `$10` |
| 10–13 | Token-landing burst | `SPARK` | `$10` |
| 14 | Courier (a flying font glyph) | ASCII byte | `$00` |
| 15–22 | Celebration stars | `SPARK` or `TWINKLE` | `$10` |
| 23–39 | Unused, `Y = 0` | | |

Tok is horizontally symmetric, so each pose is one head tile drawn twice (the right copy X-flipped). The heaviest scanline has Tok (2) + 5 sparks + courier = 8 sprites, under the limit of 10.

Coordinates (OAM values, which are screen + (8, 16)):

- Caret: `X = 16 + 8·col`, `Y = 16 + 8·line − SCY`.
- Spark for expert `e`: `X = 40 + 8·(e mod 9)`, `Y = 112 + 8·(e div 9)`. Store these as a 54-byte `SOCKET_YX` table.
- Tok in the console: head at `Y = 112`, `X = 16 / 24`; body at `Y = 120`. In general `Y = WY + 24`.
- Tok while typing: head at `Y = 96`, `X = 136 / 144`; body at `Y = 104`. In general `Y = WY`. He stands on the keyboard's top edge and rides the drawer when it slides.

### 3.4 Palettes

Each palette colour has one job, so animation never touches text.

| Palette | Colour 0 `.` | Colour 1 `:` | Colour 2 `#` | Colour 3 `@` |
|---|---|---|---|---|
| `BGP` | paper (fixed) | **glow** (animated) | bevel grey (fixed) | ink (fixed) |
| `OBP0` (Tok, courier) | transparent | light (fixed) | **visor** (animated while thinking) | ink (fixed) |
| `OBP1` (caret, sparks, stars) | transparent | phase A | phase B | phase C |

Lookup tables, all indexed by `g = (tick >> 2) & 7`:

```text
GLOW_LUT  (BGP)   E4 E4 E8 E8 E4 E4 E0 E0    glow: light, dark, light, gone (one breath, about 1.5 s)
FLASH     (BGP)   EC                          glow snaps to ink for 2 ticks when a token lands
THINK_LUT (OBP0)  E4 D4 E4 D4 E4 E4 E4 E4    visor double-pulse; E4 constant outside WRITING
FX_LUT    (OBP1)  E4 B8 6C 98 (index g & 3)   colours 1/2/3 are three triangle waves, 90° apart
```

`FX_LUT` never maps a colour to shade 0, so the caret is always visible while it pulses. A `SPARK` has ink at its core, colour 2 on its arms and colour 1 at its tips, so the cycle reads as light radiating outward. Frame chrome uses only paper, grey and ink, so it stays rock steady while the crystal, the sockets and the bar tips breathe.

### 3.5 Two clocks

**Frame clock (60 Hz).** Runs in typing, in THE END, and in the slide transitions. The CPU is idle, so anything goes: smooth sprite motion, `WY` slides, multi-row VRAM writes in VBlank.

**Tick clock (15–30 Hz).** `anim_tick`, called from compute. This is the hard constraint, so it has a contract:

1. **No VBlank waits, no interrupts, no model state.** It reads telemetry and writes only PPU registers, OAM and BG-map bytes.
2. **Every tick: registers only.** Palettes, `SCY`. These are writable in every PPU mode.
3. **At most one poke per tick.** A poke is one `poke_sync` followed by at most **2 OAM bytes or 4 VRAM bytes**.
4. **Pokes are level-triggered.** Each compares a "wanted" WRAM byte with a "drawn" WRAM byte and writes the full wanted state. A skipped or dropped poke heals on a later tick.
5. **The body lives in the UI bank** behind a bank-0 trampoline of about 24 bytes: map the UI bank, call `ui_tick`, re-map the caller's weight bank from the `CHUNK_BANK` shadow, return.

```text
poke_sync:                      ; inline it; returns at the start of HBlank or inside VBlank
    ldh a,[LY]  / cp 144 / jr c,.wait
    cp 153      / jr c,.go      ; lines 144..152: VBlank, go now
.wait:
    ldh a,[STAT] / and 3 / cp 3 / jr nz,.wait     ; wait for mode 3 (drawing)
.hb:
    ldh a,[STAT] / and 3 / jr nz,.hb              ; wait for mode 0 (HBlank)
.go:
```

Why the byte limits: HBlank lasts 87–204 dots (22–51 M-cycles) depending on sprites and window, and the loop can detect it up to about 12 M-cycles late. OAM locks again when mode 2 starts, so 2 writes (5 M-cycles) is the safe ceiling. VRAM stays open through mode 2 (another 20 M-cycles), so 4 writes fit. Two DMG rules for OAM pokes: use `ld l,n` or `inc l` to step, never `inc hl`, `dec hl` or `ld a,[hli]` with HL in `$FE00..$FEFF` (the DMG OAM-corruption bug); and never leave a 4-sprite change half-applied on purpose, which is why Tok's head is exactly 2 bytes.

Worst-case sync wait is about 2 scanlines (230 M-cycles); the average is about 60.

```text
ui_tick:
    t = ++anim_fc
    if (t & 3) == 0:                         ; Tier R, registers
        g = (t >> 2) & 7
        BGP  = flash ? $EC : GLOW_LUT[g];  if flash: flash--
        OBP1 = FX_LUT[g & 3]
        OBP0 = (phase == WRITING) ? THINK_LUT[g] : $E4
    acc += 128                               ; think meter, 16-bit Bresenham
    if acc >= K: acc -= K; if px < 127: px++
    switch t & 3:                            ; Tier P, one poke at most
      0, 2: meter      if px != px_drawn        -> 2 BG bytes
      1:    telemetry  if blk != blk_drawn      -> spark[blk].YX = SOCKET_YX[EXPERT_SEL]   (2 OAM bytes)
                       elif valid_len != mem_drawn -> MEM frontier tile + digits            (<= 4 BG bytes)
      3:    actor      by (t >> 2) & 3:
                         0, 2: Tok head pose   (2 OAM bytes)
                         1:    FX step: hide burst pair, or move courier (2 OAM bytes)
                         3:    scroll step: if SCY < scy_target: SCY++, caret.Y-- (1 OAM byte)
```

The meter gets half the poke slots (about 11 Hz), which moves it roughly 1 px per update: a glide, not a stutter. `K` is the tick count of one forward pass. Keep two 16-bit values, `K_PRE` (intermediate prefill) and `K_FULL` (final prefill and generation), seeded from builder constants and overwritten at each boundary with the count just measured. The meter stops at 127 if a pass runs long and resets at the boundary.

## 4. The story engine

One routine, `story_put(b)`, lays out every byte that ever reaches the page: typed keys, the prompt re-layout, and generated tokens. It writes to an 18-byte WRAM line buffer, never to VRAM. `story_flush` then waits for VBlank and copies the line to BG row `line`, columns 1–18 (about 90 M-cycles), and moves the caret. There is no LCD-off, so sprites and the window never blink.

Normative layout rule (the host mirror must implement exactly this):

```text
state: line (BG map row, starts at 1), col 0..18, wstart 0..18, soft (bool), buf[18] (spaces)

story_put(b):
    c = b & $7F                               ; bit 7 = draw the inverted glyph (karaoke highlight)
    if c is not $0A and not in $20..$7E: b = '?' (keep bit 7); c = '?'
    if c == $0A:  flush; line++; col = 0; wstart = 0; soft = false; clear buf; return
    if c == ' ':
        if col == 0 and soft: return          ; swallow the space that caused a wrap
        if col == 18: flush; line++; col = 0; wstart = 0; soft = true; clear buf; return
        buf[col] = b; col++; wstart = col; return
    if col == 18:                             ; a glyph does not fit
        if wstart == 0:                       ; one 18-char run: hard break
            flush; line++; col = 0; clear buf
        else:                                 ; carry the unfinished word down
            n = 18 − wstart
            tail = buf[wstart..18]; buf[wstart..18] = spaces
            flush; line++
            buf = tail + spaces; col = n; wstart = 0
        soft = true
    buf[col] = b; col++; soft = false
    if line > LINE_MAX: tfull = 1
```

The carry is what fixes mid-word breaks when a word spans tokens. The flagship prompt hits it on the very first generated token: `Deep in the forest` fills line 1 exactly, then the token `, a girl` arrives, the comma does not fit, and `forest` moves down to join it:

```text
before the first token        after ", a girl"
|Deep in the forest|          |Deep in the       |
|                  |          |forest, a girl    |
```

All five acceptance stories, prompt included, fit without scrolling (10 lines are visible in the console state):

```text
"Deep in the forest" 112 chars -> 7 lines
"The ancient dragon" 114 chars -> 7 lines
"The wizard cast"     93 chars -> 6 lines
"The robot opened"    91 chars -> 6 lines
"A spaceship landed" 107 chars -> 7 lines
```

`LINE_MAX` is 10 without scrolling and 30 with it (section 8, S5). Reaching it sets `tfull`, which already ends generation early in the current shell.

**Typing** uses the same routine. A calls `story_put(key)` and flushes. B re-lays the whole prompt from scratch (reset, `story_put` each byte, flush the affected rows, at most 3 rows per VBlank). So the prompt is already on the page, already wrapped, when START is pressed. Nothing is "promoted"; it was never anywhere else.

**Karaoke highlight** (S4) also uses it: re-lay the prompt with bit 7 set on the bytes of the token being read. Inverted glyph tiles already exist at `byte + $80`, and an inverted space is a solid block, so the highlight is a continuous bar. The final re-layout with no highlight leaves `line`, `col`, `wstart` and `buf` exactly where generation should continue.

## 5. The four screens

Legend: `╭ ─ ╮ │ ╰ ╯` frame tiles, `┤ ├` tab ends, `·` socket, `✦` spark sprite, `/\ \/` crystal, `◆ ϟ` bar icons, `█ ▌ ░` fill tiles, `)` bar cap, `▮` caret sprite, `╔╗╚╝` Tok. Rows above the window line are BG; rows from the window line down are the window.

### State 1: typing (`WY = 96`, window rows 12–17)

```text
 0 |╭─┤POCKET ORACLE├──╮|
 1 |│Deep in the fo▮   │|
 2 |│                  │|
 3 |│                  │|
 4 |│  Write the first │|
 5 |│  line of a tale. │|
 6 |│  I will dream    │|
 7 |│  the rest...     │|
 8 |│                  │|
 9 |│                  │|
10 |│               ╔╗ │|
11 |│               ╚╝ │|
12 |─┤KEYS├──────┤14/20├|
13 |ABCDEFGHIJKLMNOPQRS |
14 |TUVWXYZabcdefghijkl |
15 |mnopqrstuvwxyz01234 |
16 |56789 .,!?-':;()"/↵ |
17 | A:KEY B:DEL ST:GO  |
```

- The keyboard keeps its 4×19 grid, key order and highlight (inverted tile), now in the window map. `ui_kb_addr` only needs a new base address.
- Row 12 is a rule, not a box, because 19 keys leave no room for side borders. The right tab shows the live prompt length.
- The four hint lines sit on the page and are erased on START.
- Tok stands on the keyboard edge, blinks about every 3 s and looks down (`TOK_READ`) for a few frames after each keypress.
- **Tactile keys**: on A, `WY` goes to 97 for 2 frames and back, so the whole keyboard dips 1 px under your thumb. If the prompt is full, or B is pressed on an empty prompt, `SCX` shakes ±1 for 4 frames instead. Both are register writes.
- The caret pulses through `FX_LUT`, stepped every 8 frames.

### State 2: prompt prefill (`WY = 88`, window rows 11–17)

```text
 0 |╭─┤POCKET ORACLE├──╮|
 1 |│Deep in the forest│|
 2 |│                  │|
 3 |│                  │|
 4 |│                  │|
 5 |│            t     │|
 6 |│                  │|
 7 |│                  │|
 8 |│                  │|
 9 |│                  │|
10 |│                  │|
11 |╭┤READING 03/06├───╮|
12 |│╔╗ ····✦····   /\ │|
13 |│╚╝ ····✦····   \/ │|
14 |│   ·········  002 │|
15 |│◆▌░░░░░░░░░░░░░░░)│|
16 |│ϟ███████▌░░░░░░░░)│|
17 |╰──────────────────╯|
```

- On START the keyboard drawer slides down (`WY` 96 to 144, 4 px per frame), the hints are erased, and BPE runs for 0.49 s with the page alone on screen. Then the console is painted while hidden and slides up (`WY` 144 to 88). Total added latency is about 0.45 s, once per story.
- The token being read is shown inverted on the page (` the` in the grid above is drawn with inverted tiles).
- A courier glyph, the token's first letter, peels off the word and drifts down into the crystal (`t` in the grid). It moves by ease-out chase: `pos += (target − pos) >> 2`, minimum 1 px, on each FX slot.
- Intermediate prefill tokens run only blocks 0–2, so only three sparks land. The final prompt token runs the full pass and all five land. The console is honest about that.
- At each token boundary: MEM bar and count advance, the crystal flashes, Tok cheers for 8 ticks, the counter in the tab ticks up, sparks clear, the meter resets.
- Tok alternates `TOK_READ` and `TOK_OPEN` every 8 ticks: he is reading your words.

### State 3: story generation

```text
 0 |╭─┤POCKET ORACLE├──╮|
 1 |│Deep in the       │|
 2 |│forest, a girl    │|
 3 |│named Mia found a │|
 4 |│strange stone. The│|
 5 |│stone was▮        │|
 6 |│                  │|
 7 |│                  │|
 8 |│                  │|
 9 |│                  │|
10 |│                  │|
11 |╭┤WRITING 12/24├───╮|
12 |│╔╗ ····✦··✦·   /\ │|
13 |│╚╝ ····✦····   \/ │|
14 |│   ·✦··✦····  018 │|
15 |│◆██▌░░░░░░░░░░░░░)│|
16 |│ϟ██████████▌░░░░░)│|
17 |╰──────────────────╯|
```

- The story continues on the same line, right after the prompt, through `story_put`.
- The caret sprite sits at the writing tip and pulses the whole time.
- Tok's visor becomes a scanner: a bright bar sweeps left to right and back across his face (6 steps), and his visor double-pulses through `THINK_LUT`.
- When a token lands: the new text appears, four sparks burst around the caret, `BGP` flashes for 2 ticks, Tok switches to `TOK_HAPPY` + `TOK_CHEER` and hops 2 px, the tab counter increments, the constellation clears.
- If the story passes line 10, `SCY` creeps up 1 px per scroll slot until the writing line is the bottom visible line (S5).

### State 4: the end

```text
 0 |╭─┤POCKET ORACLE├──╮|
 1 |│Deep in the       │|
 2 |│forest, a girl    │|
 3 |│named Mia found a │|
 4 |│strange stone. The│|
 5 |│stone was said to │|
 6 |│hold the power to │|
 7 |│grant wishes      │|
 8 |│                  │|
 9 |│                  │|
10 |│                  │|
11 |╭┤THE END 24/24├───╮|
12 |│╔╗ ····✦··✦·   /\ │|
13 |│╚╝ ····✦····   \/ │|
14 |│   ·✦··✦····  030 │|
15 |│◆███▌░░░░░░░░░░░░)│|
16 |│ START: NEW STORY │|
17 |╰──────────────────╯|
```

- The full story stays on the page. Nothing is cleared.
- The tab reads `THE END`, the think-meter row becomes `START: NEW STORY` (blinking at 1 Hz), and the last constellation and memory level stay on show.
- Celebration, on the frame clock: `BGP` flash; eight stars fly out from the caret and settle on the frame chrome, where they twinkle through `FX_LUT` like marquee lights; Tok does three hops (Y offsets `0 −2 −4 −5 −5 −4 −2 0`) and then idles happily. Star posts in screen pixels, all on chrome and clear of text: `(8,0) (136,0) (0,24) (0,56) (152,40) (152,72) (128,88) (144,88)`.
- UP and DOWN scroll the story if it is longer than the view (S5). `ARROW_UP` and `ARROW_DN` appear at columns 17 and 18 of the console's top border when there is more story in that direction.
- START or A begins a new story: the console slides out, the page wipes top to bottom, `SCY` returns to 0, and the keyboard slides in.

## 6. Pixel art

`.` is colour 0, `:` colour 1, `#` colour 2, `@` colour 3, in the roles given in 3.4. Section 6.6 has the same tiles as 2bpp bytes, generated from this art, so transcription is optional. The art was test-rendered at 160×144 against the committed `gbf-runtime/assets/font_8x8.bin`.

### 6.1 Frame chrome

A 1-px ink line with a 1-px grey bevel on the inside, rounded corners, and tab ends that let a title sit in the top border.

```text
TL        T         TR        L         R       
........  ........  ........  ..@#....  ....#@..
........  ........  ........  ..@#....  ....#@..
....@@@@  @@@@@@@@  @@@@....  ..@#....  ....#@..
...@####  ########  ####@...  ..@#....  ....#@..
..@#....  ........  ....#@..  ..@#....  ....#@..
..@#....  ........  ....#@..  ..@#....  ....#@..
..@#....  ........  ....#@..  ..@#....  ....#@..
..@#....  ........  ....#@..  ..@#....  ....#@..

BL        B         BR        TAB_L     TAB_R   
..@#....  ........  ....#@..  ......@.  .@......
..@#....  ........  ....#@..  .....@@.  .@@.....
..@#....  ........  ....#@..  @@@@@@@.  .@@@@@@@
..@#....  ........  ....#@..  #####@@.  .@@#####
...@####  ########  ####@...  .....@@.  .@@.....
....@@@@  @@@@@@@@  @@@@....  ......@.  .@......
........  ........  ........  ........  ........
........  ........  ........  ........  ........
```

### 6.2 Console pieces

`SOCKET` is drawn entirely in the glow colour, so the empty constellation breathes. The two icons include the left end of their bar.

```text
SOCKET    ICON_MEM  ICON_ZAP  CAP_R     ARROW_UP  ARROW_DN
........  ........  ........  ........  ........  ........
........  ..:...@@  ..@@..@@  @@......  ...@@...  ...@@...
...::...  .:#:.@..  .@@..@..  ..@.....  ..@@@@..  ...@@...
..:..:..  :#@#:@..  @@@@.@..  ..@.....  .@@@@@@.  .@@@@@@.
..:..:..  .:#:.@..  ..@@.@..  ..@.....  ...@@...  ..@@@@..
...::...  ..:..@..  .@@..@..  ..@.....  ...@@...  ...@@...
........  ......@@  .@....@@  @@......  ........  ........
........  ........  ........  ........  ........  ........
```

### 6.3 Fill tiles (meter and memory bar)

Nine tiles, `FILL0..FILL8`, for 0–8 filled pixels. Generate them rather than typing them in. For `FILLn`: rows 1 and 6 are all ink; rows 2 and 5 have grey in the first `n` pixels; rows 3 and 4 have ink in the first `n` pixels; and for `0 < n < 8`, pixel `n` of rows 3 and 4 is glow, so the leading edge sparkles.

```text
FILL0     FILL1     FILL3     FILL5     FILL7     FILL8   
........  ........  ........  ........  ........  ........
@@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@
........  #.......  ###.....  #####...  #######.  ########
........  @:......  @@@:....  @@@@@:..  @@@@@@@:  @@@@@@@@
........  @:......  @@@:....  @@@@@:..  @@@@@@@:  @@@@@@@@
........  #.......  ###.....  #####...  #######.  ########
@@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@  @@@@@@@@
........  ........  ........  ........  ........  ........
```

A bar's pixel position `p` (0–128) maps to tiles as: cell `p >> 3` gets `FILL[p & 7]`, every cell before it gets `FILL8`. An update therefore writes at most 2 cells.

### 6.4 Memory crystal (2×2 BG tiles)

Ink outline, grey shadow facets on the right, glow facets inside. The glow facets fade in and out with `GLOW_LUT` and snap to ink on the token flash. The left column below is `CRY_TL` over `CRY_BL`; the right column is `CRY_TR` over `CRY_BR`.

```text
.......@ @.......
......@: :@......
.....@:. .:@.....
....@:.: :.#@....
...@:.:: ::.#@...
..@:.::: :::.#@..
.@@@@@@@ @@@@@@@.
.@:.:::: :::.##@.

..@:.::: ::.##@..
...@:.:: :.##@...
....@:.: .##@....
.....@:. ##@.....
......@: #@......
.......@ @.......
........ ........
....#### ####....
```

### 6.5 Tok the star-cat (sprites)

Left-half tiles only; the right half is the same tile X-flipped. His eyes are transparent holes in a dark visor, so they shine paper-white.

```text
TOK_OPEN  TOK_BLINK  TOK_HAPPY  TOK_READ  TOK_VISOR
..@.....  ..@.....  ..@.....  ..@.....  ..@.....
.@:@....  .@:@....  .@:@....  .@:@....  .@:@....
.@@@@@@@  .@@@@@@@  .@@@@@@@  .@@@@@@@  .@@@@@@@
@.######  @.######  @.######  @.######  @.######
@.##..##  @.######  @.##.###  @.######  @.######
@.##..##  @.##..##  @.#.#.##  @.##..##  @.######
@.#####:  @.#####:  @.####..  @.##..#:  @.######
.@@@@@@@  .@@@@@@@  .@@@@@@@  .@@@@@@@  .@@@@@@@

TOK_SCAN_A  TOK_SCAN_B  TOK_BODY  TOK_CHEER
..@.....  ..@.....  ..@.....  @:@.....
.@:@....  .@:@....  .@@....#  .@@....#
.@@@@@@@  .@@@@@@@  @:@....#  ..@....#
@.#.:###  @.####.:  .@@.....  ..@.....
@.#.:###  @.####.:  ..@.....  ..@.....
@.#.:###  @.####.:  ..@@@@@@  ..@@@@@@
@.#.:###  @.####.:  ..@:@...  ..@:@...
.@@@@@@@  .@@@@@@@  ..@@@...  ..@@@...
```

Assembled poses (16×16):

```text
idle              reading           scan step 1       cheer           
..@..........@..  ..@..........@..  ..@..........@..  ..@..........@..
.@:@........@:@.  .@:@........@:@.  .@:@........@:@.  .@:@........@:@.
.@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.
@.############.@  @.############.@  @.####.:######.@  @.############.@
@.##..####..##.@  @.############.@  @.####.:######.@  @.##.######.##.@
@.##..####..##.@  @.##..####..##.@  @.####.:######.@  @.#.#.####.#.#.@
@.#####::#####.@  @.##..#::#..##.@  @.####.:######.@  @.####....####.@
.@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.  .@@@@@@@@@@@@@@.
..@..........@..  ..@..........@..  ..@..........@..  @:@..........@:@
.@@....##....@@.  .@@....##....@@.  .@@....##....@@.  .@@....##....@@.
@:@....##....@:@  @:@....##....@:@  @:@....##....@:@  ..@....##....@..
.@@..........@@.  .@@..........@@.  .@@..........@@.  ..@..........@..
..@..........@..  ..@..........@..  ..@..........@..  ..@..........@..
..@@@@@@@@@@@@..  ..@@@@@@@@@@@@..  ..@@@@@@@@@@@@..  ..@@@@@@@@@@@@..
..@:@......@:@..  ..@:@......@:@..  ..@:@......@:@..  ..@:@......@:@..
..@@@......@@@..  ..@@@......@@@..  ..@@@......@@@..  ..@@@......@@@..
```

| Pose | Head left | Head right (flipped) | Body |
|---|---|---|---|
| Idle | `TOK_OPEN` | `TOK_OPEN` | `TOK_BODY` |
| Blink (6 frames) | `TOK_BLINK` | `TOK_BLINK` | `TOK_BODY` |
| Reading | `TOK_READ` | `TOK_READ` | `TOK_BODY` |
| Scan step 0 / 1 | `TOK_SCAN_A` / `TOK_SCAN_B` | `TOK_VISOR` | `TOK_BODY` |
| Scan step 2 / 3 | `TOK_VISOR` | `TOK_SCAN_B` / `TOK_SCAN_A` | `TOK_BODY` |
| Cheer | `TOK_HAPPY` | `TOK_HAPPY` | `TOK_CHEER` |

The scan order is 0, 1, 2, 3, 2, 1, which puts the bar at x = 3, 6, 8, 11 and back.

Effects (OBP1):

```text
CARET     SPARK     TWINKLE   MOTE    
........  ...::...  ........  ........
.######.  ...##...  ...:....  ........
.#@@@@#.  ...@@...  ...#....  ........
.#@::@#.  :#@@@@#:  .:#@#:..  ...#:...
.#@::@#.  :#@@@@#:  ...#....  ...:....
.#@@@@#.  ...@@...  ...:....  ........
.######.  ...##...  ........  ........
........  ...::...  ........  ........
```

### 6.6 Tile bytes (2bpp, low plane then high plane per row)

```text
0x00 TL         00 00 00 00 0F 0F 10 1F 20 30 20 30 20 30 20 30
0x01 T          00 00 00 00 FF FF 00 FF 00 00 00 00 00 00 00 00
0x02 TR         00 00 00 00 F0 F0 08 F8 04 0C 04 0C 04 0C 04 0C
0x03 L          20 30 20 30 20 30 20 30 20 30 20 30 20 30 20 30
0x04 R          04 0C 04 0C 04 0C 04 0C 04 0C 04 0C 04 0C 04 0C
0x05 BL         20 30 20 30 20 30 20 30 10 1F 0F 0F 00 00 00 00
0x06 B          00 00 00 00 00 00 00 00 00 FF FF FF 00 00 00 00
0x07 BR         04 0C 04 0C 04 0C 04 0C 08 F8 F0 F0 00 00 00 00
0x08 TAB_L      02 02 06 06 FE FE 06 FE 06 06 02 02 00 00 00 00
0x09 TAB_R      40 40 60 60 7F 7F 60 7F 60 60 40 40 00 00 00 00
0x0B SOCKET     00 00 00 00 18 00 24 00 24 00 18 00 00 00 00 00
0x0C ICON_MEM   00 00 23 03 54 24 AC 74 54 24 24 04 03 03 00 00
0x0D ICON_ZAP   00 00 33 33 64 64 F4 F4 34 34 64 64 43 43 00 00
0x0E CAP_R      00 00 C0 C0 20 20 20 20 20 20 20 20 C0 C0 00 00
0x10 FILL0      00 00 FF FF 00 00 00 00 00 00 00 00 FF FF 00 00
0x11 FILL1      00 00 FF FF 00 80 C0 80 C0 80 00 80 FF FF 00 00
0x12 FILL2      00 00 FF FF 00 C0 E0 C0 E0 C0 00 C0 FF FF 00 00
0x13 FILL3      00 00 FF FF 00 E0 F0 E0 F0 E0 00 E0 FF FF 00 00
0x14 FILL4      00 00 FF FF 00 F0 F8 F0 F8 F0 00 F0 FF FF 00 00
0x15 FILL5      00 00 FF FF 00 F8 FC F8 FC F8 00 F8 FF FF 00 00
0x16 FILL6      00 00 FF FF 00 FC FE FC FE FC 00 FC FF FF 00 00
0x17 FILL7      00 00 FF FF 00 FE FF FE FF FE 00 FE FF FF 00 00
0x18 FILL8      00 00 FF FF 00 FF FF FF FF FF 00 FF FF FF 00 00
0x19 CRY_TL     01 01 03 02 06 04 0D 08 1B 10 37 20 7F 7F 6F 40
0x1A CRY_TR     80 80 C0 40 60 20 90 30 C8 18 E4 0C FE FE E2 0E
0x1B CRY_BL     37 20 1B 10 0D 08 06 04 03 02 01 01 00 00 00 0F
0x1C CRY_BR     C4 1C 88 38 10 70 20 E0 40 C0 80 80 00 00 00 F0
0x1D ARROW_UP   00 00 18 18 3C 3C 7E 7E 18 18 18 18 00 00 00 00
0x1E ARROW_DN   00 00 18 18 18 18 7E 7E 3C 3C 18 18 00 00 00 00
```

```text
0x80 TOK_OPEN   20 20 70 50 7F 7F 80 BF 80 B3 80 B3 81 BE 7F 7F
0x81 TOK_BLINK  20 20 70 50 7F 7F 80 BF 80 BF 80 B3 81 BE 7F 7F
0x82 TOK_HAPPY  20 20 70 50 7F 7F 80 BF 80 B7 80 AB 80 BC 7F 7F
0x83 TOK_READ   20 20 70 50 7F 7F 80 BF 80 BF 80 B3 81 B2 7F 7F
0x84 TOK_VISOR  20 20 70 50 7F 7F 80 BF 80 BF 80 BF 80 BF 7F 7F
0x85 TOK_SCAN_A 20 20 70 50 7F 7F 88 A7 88 A7 88 A7 88 A7 7F 7F
0x86 TOK_SCAN_B 20 20 70 50 7F 7F 81 BC 81 BC 81 BC 81 BC 7F 7F
0x87 TOK_BODY   20 20 60 61 E0 A1 60 60 20 20 3F 3F 38 28 38 38
0x88 TOK_CHEER  E0 A0 60 61 20 21 20 20 20 20 3F 3F 38 28 38 38
0x89 CARET      00 00 00 7E 3C 7E 3C 66 3C 66 3C 7E 00 7E 00 00
0x8B SPARK      18 00 00 18 18 18 BD 7E BD 7E 18 18 00 18 18 00
0x8C TWINKLE    00 00 10 00 00 10 54 38 00 10 10 00 00 00 00 00
0x8D MOTE       00 00 00 00 00 00 08 10 10 00 00 00 00 00 00 00
```

## 7. Choreography at a glance

| Moment | Clock | What happens | Cost |
|---|---|---|---|
| Key pressed | frame | Key dips (`WY+1`), glyph appears at the caret, Tok glances down | registers + 1 row blit |
| Key pressed (N2) | frame | The typed letter flies from its key to the caret as a sprite, 6 frames | 1 sprite |
| START | frame | Drawer down, hints erased, BPE, console up | about 0.45 s once |
| Prefill token starts | boundary | Highlight moves to the next token, courier launches | 1–2 row blits |
| Block `b` routes | tick | Spark `b` lands on socket `EXPERT_SEL` | 2 OAM bytes |
| Hopfield write | tick | MEM bar grows 1 px, count increments | up to 4 BG bytes |
| During a pass | tick | Meter glides, palettes breathe, Tok reads or scans | 2 bytes per poke |
| Token lands | boundary | Text, caret, burst, flash, cheer, counter, clear sparks, reset meter | 1 VBlank (2 on a line change) |
| Line 11 reached (S5) | tick | `SCY` creeps 8 px, caret follows | 1 OAM byte per step |
| Story ends | frame | Flash, star scatter, three hops, `THE END` | free |

Boundary work in one VBlank, est.: line blit 90 + counters 20 + meter reset 50 + about 30 OAM bytes 120 = under 300 of the roughly 1140 M-cycles available.

## 8. The cut line

Build in this order. Each item leaves a working ROM. Everything in **Must** is needed to answer the brief; **Should** items are independent of each other and are the first to drop under pressure.

### Must have

| # | Item | Why | ROM est. |
|---|---|---|---|
| M1 | Layers: `LCDC $F3`, window map, custom tile upload, OAM clear, keyboard moved to the window | Foundation for everything else | 0.2 KiB + 0.7 KiB tiles |
| M2 | Story engine: `story_put`, `story_flush`, type-on-the-page, no LCD-off, no erase at the end | "See the full story"; fixes mid-word breaks | 0.35 KiB |
| M3 | Frame chrome, console layout, phase tab with counters updated at boundaries | The cartridge look; prefill progress | 0.3 KiB |
| M4 | `anim_tick` in the subword shell: trampoline, `ui_tick`, palette tier, `poke_sync` | Enables all live motion | 0.15 KiB + 24 B in bank 0 |
| M5 | Think meter | The one thing that moves all the time | 0.1 KiB |
| M6 | Caret sprite with palette pulse | Writing-tip cursor | under 0.1 KiB |
| M7 | Tok: four sprites, pose per phase, cheer at boundaries | The mascot | 0.15 KiB |
| M8 | Thought constellation from `EXPERT_SEL` | "Watch the 27-expert brain think" | 0.15 KiB |
| M9 | MEM bar, crystal and count, updated at boundaries | "Watch memory fill up" | 0.1 KiB |
| M10 | THE END state: story kept, `START: NEW STORY`, Tok happy, stars twinkling on their posts | Completion | 0.2 KiB |

Must total is about 2.5 KiB est. against 13.5 KiB free.

### Should have

| # | Item | Depends on | Risk |
|---|---|---|---|
| S1 | Drawer slides (`WY`) on START and on new story; tactile key dip and "nope" shake | M1 | Low; registers only |
| S2 | Live MEM update on the tick when `valid_len` changes mid-pass | M4, M9 | Low |
| S3 | Token-landing burst (4 sprites, hidden again after 12 ticks) | M4 | Low |
| S4 | Karaoke highlight of the token being read | M2, per-token byte lengths from `id_bytes` | Medium; needs a row-length lookup at the warm boundary |
| S5 | Scrolling: `LINE_MAX = 30`, `SCY` creep, UP/DOWN review in THE END | M2 | Medium; caret must track `SCY` |

### Nice to have

| # | Item |
|---|---|
| N1 | Courier glyph flying from the prompt into the crystal during prefill |
| N2 | Typed letter flying from the key to the caret |
| N3 | Star scatter and three-hop choreography at the end (M10 ships with stars already on their posts) |
| N4 | Page wipe, top to bottom, when a new story starts |
| N5 | Burst tile frames `SPARK`, `TWINKLE`, `MOTE` instead of show-then-hide |

If only one Should item ships, make it S1: it costs almost nothing and is what makes the cartridge feel manufactured.

## 9. Budgets and gates

**VRAM.** 42 of 62 free tile slots. No change to the font or the inverted font.

**WRAM** (shell page, zeroed at boot by the existing `ss_zero` loop): `buf[18]`, `line`, `col`, `wstart`, `soft`, `ui_state`, `phase`, `anim_fc`, `acc` (2), `K_PRE` (2), `K_FULL` (2), `px`, `px_drawn`, `blk_drawn`, `mem_drawn`, `mem_bcd` (3), `flash`, `tok_pose`, `fx_timer`, `scy_target`, courier `x, y`. About 45 bytes.

**Bank 0.** The driver is checked against `DriverOverflowsBank0` and has been tight before. This design adds: the tick trampoline (about 24 bytes), two new UI call sites (`ui.submit` before the tokenizer, `ui.warm_boundary` in the warm loop; about 13 bytes each), and `animate = true`. `ui.render_bytes` and `ui.gen_end` keep their call sites and change behaviour. The THE END state lives entirely inside `ui_frame`, so the idle loop is untouched.

**Cycles (est.).** A tick averages about 150 M-cycles and peaks near 300. At 22 Hz that is about 0.3% of compute. A boundary adds at most one extra VBlank wait over today. Proposed gate: **steady generation mean at or below 9.90 s/token** (measured today: 9.804), failing the change above that. Re-measure the README timing table after the tick lands.

**Verification that must change with this design:**

- The host mirror of the transcript (`expected_subword_transcript_bg` and its callers) must implement the section 4 rule and the new cell positions: story at BG rows 1+, columns 1–18, prompt included.
- Keyboard-highlight checks must read the window map at `$9C00`.
- Multi-prompt scripts need one START press to leave THE END before typing the next prompt.
- Token IDs, the u16 sequence and RNG draws are untouched: the UI reads telemetry and never writes model state.

**Suggested new checks:** the section 4 rule as a host unit test over the five acceptance stories (expected line counts are in section 4); and at every token boundary, an emulator assertion that OAM and the console cells equal the "wanted" WRAM state, which catches any dropped poke.

## 10. Open items for the implementer

1. **Block index telemetry.** The constellation needs to know *which* block just routed, because two consecutive blocks can pick the same expert. I found `EXPERT_SEL` but no named block-index byte. If none exists, add a one-byte store per block in the driver (about 5 bytes and 5 M-cycles per block). Without it, M8 can only react to changes in `EXPERT_SEL` and will sometimes show four sparks instead of five.
2. **Tick coverage.** Confirm the tick fires through the T-MAC expert kernels, the Hopfield scans and the generated head tiles, not just `chunk_run`. A gap longer than about half a second would freeze the meter visibly. If the head has no checkpoints, let the meter reach about 80% by the head and glide the rest at a slower slope.
3. **Trampoline bank restore.** The trampoline must re-map whatever bank its caller expects. `chunk_run` reloads from `CHUNK_BANK` on the next iteration; other tick sites may not.
4. **HBlank margin in the emulator.** The 2-byte OAM limit assumes worst-case mode 3. If the project emulator reports dropped OAM writes, lower sprite density on the console rows before relaxing the limit.
5. **Prompts with many typed newlines** can run past the 11 visible typing lines. With S5 the page scrolls; without it, cap typed newlines or let the caret go under the keyboard.
6. **Prompt cap.** The cap stays at 20 bytes. A 20-character prompt wraps onto two page lines; that is expected.
