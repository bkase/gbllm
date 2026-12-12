//! Pocket Oracle subword cartridge display.
//!
//! Boot draws an original four-shade title before restoring the normal font.
//! The page retains the 18-column host wrap contract. The window holds the
//! keyboard or two progress rails. Only the caret follows text during generation.
//! The 16 Hz ROM0 service updates the lower rail via bounded PPU writes.
//! The upper rail advances at prompt and generated-token boundaries in VBlank.

#[path = "asm_impl_shell_oracle/orbit.rs"]
mod orbit;

use std::collections::BTreeMap;

use crate::asm_impl_model::{CHUNK_ENTRY, ModelAsm};
use crate::asm_impl_state::ShellWram;
use crate::asm_text::emit_text;

// ---------------------------------------------------------------------------
// public geometry (host mirror + harnesses)
// ---------------------------------------------------------------------------

/// Story columns per page line (BG columns `1..=18`).
pub const ORACLE_STORY_COLS: usize = 18;
/// BG row of the first story line.
pub const ORACLE_STORY_FIRST_ROW: u8 = 1;
/// Last story line visible above the console; a later line sets `tfull`
/// (generation stops after the current token).
pub const ORACLE_LINE_MAX: u8 = 10;
/// BG rows the host mirror compares (`1..=ORACLE_STORY_CHECK_ROWS`): the ten
/// visible lines plus the two overflow rows hidden under the console.
pub const ORACLE_STORY_CHECK_ROWS: u8 = 12;
/// Window tile map base (drawer).
pub const ORACLE_WINDOW_MAP: u16 = 0x9C00;
/// First character of the phase indicator in the console window.
pub const ORACLE_PHASE_ADDR: u16 = ORACLE_WINDOW_MAP + 32 + 2;
/// Window row of the first keyboard row while typing.
pub const ORACLE_KB_WINDOW_ROW: u8 = 1;
/// Typed newlines are accepted only while the prompt is on lines `< this`.
pub const ORACLE_PROMPT_NEWLINE_LINE_LIMIT: u8 = 7;
/// `ui_state` value while the keyboard accepts input.
pub const ORACLE_STATE_TYPING: u8 = 0;
/// `ui_state` value while THE END holds the finished story.
pub const ORACLE_STATE_DONE: u8 = 1;
/// `ui_phase` values.
pub const ORACLE_PHASE_TYPING: u8 = 0;
pub const ORACLE_PHASE_READING: u8 = 1;
pub const ORACLE_PHASE_WRITING: u8 = 2;
pub const ORACLE_PHASE_DONE: u8 = 3;
/// Cold launch only. Returns to typing automatically or on a button press.
pub const ORACLE_PHASE_TITLE: u8 = 4;
/// Caret OAM entry.
pub const ORACLE_CARET_OAM: u16 = 0xFE10;
/// Typing / console `WY`.
pub const ORACLE_WY_TYPING: u8 = 96;
pub const ORACLE_WY_CONSOLE: u8 = 88;

// ---------------------------------------------------------------------------
// tiles (2bpp, generated from the design doc's pixel art, section 6.6)
// ---------------------------------------------------------------------------

const T_TL: u8 = 0x00;
const T_T: u8 = 0x01;
const T_TR: u8 = 0x02;
const T_TAB_L: u8 = 0x08;
const T_TAB_R: u8 = 0x09;
const T_FILL0: u8 = 0x10;
const T_FILL8: u8 = 0x18;
const S_TOK_OPEN: u8 = 0x80;
const S_TOK_BLINK: u8 = 0x81;
const S_TOK_READ: u8 = 0x83;
const S_TOK_BODY: u8 = 0x87;
const S_CARET: u8 = 0x89;
const S_BRACKET: u8 = 0x8E;

// Low-contrast rails and registration marks leave the text at full contrast.
const BG_TILE_ROWS: &[(u8, [u8; 16])] = &[
    (
        T_TL,
        hex16("00 00 00 00 00 00 1F 00 10 00 10 00 10 00 00 00"),
    ),
    (
        T_TR,
        hex16("00 00 00 00 00 00 F8 00 08 00 08 00 08 00 00 00"),
    ),
    (
        T_T,
        hex16("00 00 00 00 00 00 FF 00 00 00 00 00 00 00 00 00"),
    ),
    (
        T_TAB_L,
        hex16("00 00 00 00 00 20 C0 70 00 20 00 00 00 00 00 00"),
    ),
    (
        T_TAB_R,
        hex16("00 00 00 00 00 04 03 0E 00 04 00 00 00 00 00 00"),
    ),
];

const OBJ_TILE_ROWS: &[(u8, [u8; 16])] = &[
    (
        0x80,
        hex16("20 20 70 50 7F 7F 80 BF 80 B3 80 B3 81 BE 7F 7F"),
    ),
    (
        0x81,
        hex16("20 20 70 50 7F 7F 80 BF 80 BF 80 B3 81 BE 7F 7F"),
    ),
    (
        0x83,
        hex16("20 20 70 50 7F 7F 80 BF 80 BF 80 B3 81 B2 7F 7F"),
    ),
    (
        0x87,
        hex16("20 20 60 61 E0 A1 60 60 20 20 3F 3F 38 28 38 38"),
    ),
    // Steady insertion mark in the same bright shade as the story.
    (
        S_CARET,
        hex16("00 00 00 00 00 00 00 00 00 00 00 00 00 00 7E 7E"),
    ),
    // Keyboard bracket: four ink corners, recoloured through OBP1.
    (
        0x8E,
        hex16("C3 C3 81 81 00 00 00 00 00 00 00 00 81 81 C3 C3"),
    ),
];

const fn hex_nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'A'..=b'F' => c - b'A' + 10,
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("hex digit"),
    }
}

const fn hex16(s: &str) -> [u8; 16] {
    let b = s.as_bytes();
    let mut out = [0u8; 16];
    let mut i = 0;
    let mut n = 0;
    while i < b.len() {
        if b[i] == b' ' {
            i += 1;
            continue;
        }
        out[n] = (hex_nibble(b[i]) << 4) | hex_nibble(b[i + 1]);
        n += 1;
        i += 2;
    }
    assert!(n == 16, "tile rows are 16 bytes");
    out
}

// Use spare control slots for a lower-contrast heading and secondary
// caption. Keep the story and phase text in the original ASCII tile set.
const CAPTION: &[u8] = b"POCKETRALNX";
const CAPTION_IDS: &[u8] = &[3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 25];

fn caption(row: &mut [u8]) {
    for tile in row {
        if let Some(index) = CAPTION.iter().position(|ch| ch == tile) {
            *tile = CAPTION_IDS[index];
        }
    }
}

/// The 32 BG tiles uploaded over font tiles `$00..$1F` (tile `$0A` keeps the
/// font's return-arrow glyph).
fn bg_tile_block(font: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 32 * 16];
    out[0x0A * 16..0x0B * 16].copy_from_slice(&font[0x0A * 16..0x0B * 16]);
    for (&ch, &id) in CAPTION.iter().zip(CAPTION_IDS) {
        for y in 0..8 {
            out[usize::from(id) * 16 + y * 2 + 1] = font[usize::from(ch) * 16 + y * 2 + 1];
        }
    }
    for width in 0..=8 {
        let ink = (0xff00u16 >> width) as u8;
        let start = (usize::from(T_FILL0) + width) * 16;
        // Two bright rows of fill over a one-row dim track. The leading
        // edge stays visible even when the LCD's middle shades blend.
        out[start + 6..start + 10].copy_from_slice(&[0xff, ink, ink, ink]);
    }
    for (id, bytes) in BG_TILE_ROWS {
        let i = usize::from(*id) * 16;
        out[i..i + 16].copy_from_slice(bytes);
    }
    out
}

/// The 32 OBJ tiles uploaded over the inverted control-byte tiles
/// `$80..$9F` (tile `$8A` keeps the inverted return arrow for the keyboard).
fn obj_tile_block(font: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFFu8; 32 * 16];
    for (i, b) in font[0x0A * 16..0x0B * 16].iter().enumerate() {
        out[0x0A * 16 + i] = !b;
    }
    for (id, bytes) in OBJ_TILE_ROWS {
        let i = usize::from(*id - 0x80) * 16;
        out[i..i + 16].copy_from_slice(bytes);
    }
    // A static distant ridge, in the unused inverted control slots.
    // No keyboard key uses these IDs.
    out[16 * 16..].fill(0);
    for (x, &h) in orbit::RIDGE.iter().enumerate() {
        for y in 0..usize::from(h) {
            let start = (16 + x / 8) * 16 + (7 - y) * 2;
            let bit = 0x80 >> (x % 8);
            out[start + usize::from(y + 1 == usize::from(h))] |= bit;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// static layouts
// ---------------------------------------------------------------------------

const HINT_ROWS: [&[u8; 18]; 4] = [
    b" Open a channel.  ",
    b"                  ",
    b" Type the start of",
    b" a space story.   ",
];
const PAGE_TITLE: &[u8; 13] = b"POCKET ORACLE";
const STATUS_ROW: &[u8; 20] = b" A:KEY B:DEL ST:GO  ";
const PHASE_WORDS: &[u8; 21] = b"READINGWRITINGTHE END";
const NEW_STORY: &[u8; 16] = b"START: NEW STORY";

fn page_row0() -> [u8; 20] {
    let mut r = [T_T; 20];
    r[0] = T_TL;
    r[2] = T_TAB_L;
    r[3..16].copy_from_slice(PAGE_TITLE);
    caption(&mut r[3..16]);
    r[16] = T_TAB_R;
    r[19] = T_TR;
    r
}

fn typing_panel(key_bytes: &[u8]) -> Vec<u8> {
    let mut rows = vec![b' '; 6 * 20];
    let r0 = &mut rows[0..20];
    r0.fill(T_T);
    r0[1] = T_TAB_L;
    r0[2..6].copy_from_slice(b"KEYS");
    r0[6] = T_TAB_R;
    r0[13] = T_TAB_L;
    r0[14..19].copy_from_slice(b"00/20");
    r0[19] = T_TAB_R;
    for (cell, &b) in key_bytes.iter().enumerate() {
        let row = 1 + cell / 19;
        rows[row * 20 + cell % 19] = b;
    }
    rows[5 * 20..6 * 20].copy_from_slice(STATUS_ROW);
    rows
}

fn console_panel() -> Vec<u8> {
    let mut rows = vec![b' '; 7 * 20];
    rows[0..20].fill(T_T);
    rows[62..78].copy_from_slice(b"NEXT TOKEN      ");
    caption(&mut rows[62..78]);
    for row in [2, 4] {
        rows[row * 20 + 2..row * 20 + 18].fill(T_FILL0);
    }
    for col in 0..16 {
        rows[122 + col] = 0x90 + col as u8;
    }
    rows
}

// ---------------------------------------------------------------------------
// WRAM (shell page offsets +$68..+$BF, zeroed by the cold-boot clear)
// ---------------------------------------------------------------------------

/// Pocket Oracle WRAM map inside the shell page.
#[derive(Debug, Clone, Copy)]
pub struct OracleWram {
    pub tel_routed: u16,
    pub tel_exp: u16,
    pub phase: u16,
    pub fc: u16,
    pub px: u16,
    pub px_drawn: u16,
    pub acc: u16,
    pub k: u16,
    pub beats: u16,
    pub k_pre: u16,
    pub k_full: u16,
    pub spk_drawn: u16,
    pub mem_bar: u16,
    pub mem_dig: u16,
    pub cheer: u16,
    pub pose_l: u16,
    pub pose_r: u16,
    pub body: u16,
    pub flash: u16,
    pub burst: u16,
    pub line: u16,
    pub col: u16,
    pub wstart: u16,
    pub soft: u16,
    pub frame: u16,
    pub state: u16,
    pub wy: u16,
    pub sub: u16,
    pub buf: u16,
    pub memsrc: u16,
    pub glance: u16,
    pub dip: u16,
    pub shake: u16,
    pub hop: u16,
    pub oldline: u16,
    pub tmp: u16,
    pub blink: u16,
    pub caret_y: u16,
    pub caret_x: u16,
    pub carry: u16,
    /// Think-meter step per beat, 8.8 fixed point (`32768 / K`).
    pub step: u16,
}

impl OracleWram {
    #[must_use]
    pub fn at(sh: &ShellWram) -> Self {
        let p = sh.prompt;
        let w = Self {
            tel_routed: sh.ui_tel_routed(),
            tel_exp: sh.ui_tel_experts(),
            phase: p + 0x71,
            fc: p + 0x72,
            px: p + 0x73,
            px_drawn: p + 0x74,
            acc: p + 0x75,
            k: p + 0x77,
            beats: p + 0x79,
            k_pre: p + 0x7B,
            k_full: p + 0x7D,
            spk_drawn: p + 0x7F,
            mem_bar: p + 0x80,
            mem_dig: p + 0x81,
            cheer: p + 0x82,
            pose_l: p + 0x83,
            pose_r: p + 0x84,
            body: p + 0x85,
            flash: p + 0x86,
            burst: p + 0x87,
            line: p + 0x88,
            col: p + 0x89,
            wstart: p + 0x8A,
            soft: p + 0x8B,
            frame: p + 0x8C,
            state: p + 0x8D,
            wy: p + 0x8E,
            sub: p + 0x8F,
            buf: p + 0x90,
            memsrc: p + 0xA2,
            glance: p + 0xA3,
            dip: p + 0xA4,
            shake: p + 0xA5,
            hop: p + 0xA6,
            oldline: p + 0xA7,
            tmp: p + 0xA8,
            blink: p + 0xA9,
            caret_y: p + 0xAA,
            caret_x: p + 0xAB,
            carry: p + 0xAC, // 18 bytes, +$AC..+$BD
            step: p + 0xBE,  // 2 bytes, +$BE..+$BF
        };
        debug_assert!(w.tel_exp + crate::asm_impl_state::UI_TEL_MAX_BLOCKS as u16 <= w.phase);
        debug_assert!(
            w.carry + 18 <= w.step,
            "carry scratch precedes the meter step"
        );
        debug_assert!(
            w.step + 2 <= p + 0xC0,
            "Oracle WRAM stays below the row buffer"
        );
        w
    }
}

/// Build-time inputs for the Oracle code.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OracleConfig {
    pub n_gen_tokens: u8,
    /// Seed beat counts for the think meter (calibrated after each pass).
    pub k_pre_seed: u16,
    pub k_full_seed: u16,
}

// ---------------------------------------------------------------------------
// template helper
// ---------------------------------------------------------------------------

fn vars(sh: &ShellWram, w: &OracleWram, tfull: u16, token_len: u16) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = Vec::new();
    let mut add = |k: &str, a: u16| v.push((k.to_string(), format!("${a:04x}")));
    add("TEL_ROUTED", w.tel_routed);
    add("TEL_EXP", w.tel_exp);
    add("PHASE", w.phase);
    add("FC", w.fc);
    add("PX_DRAWN", w.px_drawn);
    add("PX", w.px);
    add("ACC1", w.acc + 1);
    add("ACC", w.acc);
    add("K_PRE1", w.k_pre + 1);
    add("K_PRE", w.k_pre);
    add("K_FULL1", w.k_full + 1);
    add("K_FULL", w.k_full);
    add("K1", w.k + 1);
    add("K", w.k);
    add("BEATS1", w.beats + 1);
    add("BEATS", w.beats);
    add("SPK", w.spk_drawn);
    add("MEM_BAR", w.mem_bar);
    add("MEM_DIG", w.mem_dig);
    add("CHEER", w.cheer);
    add("POSE_L", w.pose_l);
    add("POSE_R", w.pose_r);
    add("BODY", w.body);
    add("FLASH", w.flash);
    add("BURST", w.burst);
    add("LINE", w.line);
    add("COL", w.col);
    add("WSTART", w.wstart);
    add("SOFT", w.soft);
    add("FRAME", w.frame);
    add("STATE", w.state);
    add("WYV", w.wy);
    add("SUB", w.sub);
    add("BUF", w.buf);
    add("MEMSRC", w.memsrc);
    add("GLANCE", w.glance);
    add("DIP", w.dip);
    add("SHAKE", w.shake);
    add("HOP", w.hop);
    add("OLDLINE", w.oldline);
    add("TMP", w.tmp);
    add("BLINK", w.blink);
    add("CARET_Y", w.caret_y);
    add("CARET_X", w.caret_x);
    add("CARRY", w.carry);
    add("STEP1", w.step + 1);
    add("STEP", w.step);
    add("PLEN", sh.plen);
    add("SUBMIT", sh.submit);
    add("KBCUR", sh.kbcur);
    add("JOY_CUR", sh.joy_cur);
    add("JOY_PREV", sh.joy_prev);
    add("WIDX", sh.widx);
    add("GCOUNT", sh.gcount);
    add("TFULL", tfull);
    add("TOKLEN", token_len);
    add("PROMPT", sh.prompt);
    let mut num = |k: &str, n: u8| v.push((k.to_string(), format!("${n:02x}")));
    num("PROMPT_HI", (sh.prompt >> 8) as u8);
    num("T_FILL0", T_FILL0);
    num("T_FILL8", T_FILL8);
    num("S_OPEN", S_TOK_OPEN);
    num("S_BLINK", S_TOK_BLINK);
    num("S_READ", S_TOK_READ);
    num("S_BODY", S_TOK_BODY);
    num("S_CARET", S_CARET);
    num("S_BRACKET", S_BRACKET);
    num("LINE_MAX1", ORACLE_LINE_MAX + 1);
    num("NL_LIMIT", ORACLE_PROMPT_NEWLINE_LINE_LIMIT);
    // longest keys first so `{K}` does not clobber `{K_PRE}` etc.
    v.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    v
}

fn tpl(src: &str, v: &[(String, String)]) -> String {
    let mut out = src.to_string();
    for (k, val) in v {
        out = out.replace(&format!("{{{k}}}"), val);
    }
    assert!(
        !out.contains('{'),
        "unresolved template variable in Oracle asm: {}",
        out.lines().find(|l| l.contains('{')).unwrap_or("")
    );
    out
}

/// Inline bounded PPU sync: falls through at the start of an HBlank (after
/// observing mode 3) or inside VBlank with >= 2 lines left. Clobbers A/F.
fn sync(tag: &str) -> String {
    format!(
        ".{tag}_top:\n ldh a,[$41]\n and 3\n cp 3\n jr z,.{tag}_m3\n dec a\n jr nz,.{tag}_top\n \
         ldh a,[$44]\n cp 152\n jr c,.{tag}_go\n jr .{tag}_top\n.{tag}_m3:\n ldh a,[$41]\n and 3\n \
         jr nz,.{tag}_m3\n.{tag}_go:\n"
    )
}

fn db(bytes: &[u8]) -> String {
    let mut s = String::new();
    for chunk in bytes.chunks(16) {
        let items: Vec<String> = chunk.iter().map(|b| format!("${b:02x}")).collect();
        s.push_str(" db ");
        s.push_str(&items.join(","));
        s.push('\n');
    }
    s
}

// ---------------------------------------------------------------------------
// ROM0: the 16 Hz compute service
// ---------------------------------------------------------------------------

/// Emit `ui_tick` and its tables into the bank-0 driver.
pub(crate) fn emit_oracle_tick(
    asm: &mut ModelAsm,
    sh: &ShellWram,
    w: &OracleWram,
    tfull: u16,
    token_len: u16,
) {
    let v = vars(sh, w, tfull, token_len);
    let src = format!(
        r#"
ui_tick:
 push bc
 push de
 push hl
 ldh a,[$0f]
 and $fb
 ldh [$0f],a
 ld hl,{{FC}}
 inc [hl]
 ld hl,{{BEATS}}
 inc [hl]
 jr nz,.b1
 ld hl,{{BEATS1}}
 inc [hl]
.b1:
 ; think meter: ACC (8.8) += STEP, px = min(int(ACC), 127)
 ld hl,{{ACC}}
 ld a,[{{STEP}}]
 add [hl]
 ld [hl+],a
 ld a,[{{STEP1}}]
 adc [hl]
 jr nc,.ns
 ld a,$ff
.ns:
 ld [hl],a
 cp 128
 jr c,.px
 ld a,127
.px:
 ld [{{PX}}],a
 ld b,a
 ld a,[{{PX_DRAWN}}]
 cp b
 jr z,.done
 ld a,b
 ld [{{PX_DRAWN}}],a
 ld hl,$9c82
 call oracle_bar_poke
.done:
 pop hl
 pop de
 pop bc
 ret

; B = pixel count 0..128, HL = cell 0 of a 16-cell bar row. One bounded
; VRAM commit: the frontier cell plus the (now full) cell before it.
oracle_bar_poke:
 ld a,b
 cp 128
 jr c,.n
 ld a,l
 add 15
 ld l,a
 ld e,a
 dec e
 ld d,{{T_FILL8}}
 ld b,d
 jr .w
.n:
 srl a
 srl a
 srl a
 ld e,a
 add l
 ld l,a
 ld a,b
 and 7
 add {{T_FILL0}}
 ld d,a
 ld a,e
 or a
 ld e,l
 ld b,{{T_FILL8}}
 jr z,.z
 dec e
 jr .w
.z:
 ld b,d
.w:
{sync_bar} ld [hl],d
 ld l,e
 ld [hl],b
 ret

"#,
        sync_bar = sync("sr"),
    );
    emit_text(asm, &tpl(&src, &v));
}

// ---------------------------------------------------------------------------
// UI bank
// ---------------------------------------------------------------------------

/// UI-bank entry points.
pub(crate) struct OracleUiEntries {
    pub init: u16,
    pub frame: u16,
    pub gen_begin: u16,
    pub warm: u16,
    pub token: u16,
    pub gen_end: u16,
    /// Every UI-bank label (addresses inside `$4000..$7FFF`).
    pub labels: BTreeMap<String, u16>,
}

fn unrolled_copy(n: usize) -> String {
    // HL = dst (VRAM), DE = src in one WRAM page (no low-byte carry).
    let mut s = String::new();
    for _ in 0..n {
        s.push_str(" ld a,[de]\n inc e\n ld [hl+],a\n");
    }
    s
}

fn rom_copy(n: usize) -> String {
    // HL = dst (VRAM), DE = src anywhere (ROM templates may cross pages).
    let mut s = String::new();
    for _ in 0..n {
        s.push_str(" ld a,[de]\n inc de\n ld [hl+],a\n");
    }
    s
}

fn fill_a(n: usize) -> String {
    " ld [hl+],a\n".repeat(n)
}

/// Build the Pocket Oracle UI bank: code, tiles, panels and text.
pub(crate) fn build_oracle_ui_bank(
    font_tiles: &[u8],
    key_bytes: &[u8],
    sh: &ShellWram,
    token_len: u16,
    cfg: OracleConfig,
) -> Result<(Vec<u8>, OracleUiEntries), crate::asm_impl_model::ModelRomError> {
    let w = OracleWram::at(sh);
    let tfull = sh.tfull;
    let v = vars(sh, &w, tfull, token_len);
    let mut asm = ModelAsm::new(CHUNK_ENTRY);
    let n_gen = cfg.n_gen_tokens;
    let k_pre_lo = (cfg.k_pre_seed & 0xFF) as u8;
    let k_pre_hi = (cfg.k_pre_seed >> 8) as u8;
    let k_full_lo = (cfg.k_full_seed & 0xFF) as u8;
    let k_full_hi = (cfg.k_full_seed >> 8) as u8;
    let flush_copy = unrolled_copy(ORACLE_STORY_COLS);
    let row20 = rom_copy(20);
    let word7 = rom_copy(7);
    let (title_tiles, title_map) = orbit::title();
    let title_size = title_tiles.len();
    let phase_addr = ORACLE_PHASE_ADDR;
    let title_phase = ORACLE_PHASE_TITLE;
    let meter_clear = fill_a(16);

    let src = format!(
        r#"
; ======================================================================
; PPU helpers
; ======================================================================
ui_wait_vbl:
.out:
 ldh a,[$44]
 cp 144
 jr nc,.out
.in:
 ldh a,[$44]
 cp 144
 jr c,.in
 ret

; Return inside VBlank with >= 3 lines left, waiting for the next edge if
; needed. Clobbers A/F.
ui_ensure_vbl:
 ldh a,[$40]
 bit 7,a
 ret z
 ldh a,[$44]
 cp 144
 jr c,ui_wait_vbl
 cp 151
 ret c
 jr ui_wait_vbl

ui_joypad:
 ld a,[{{JOY_CUR}}]
 ld [{{JOY_PREV}}],a
 ld a,$20
 ldh [$00],a
 ldh a,[$00]
 ldh a,[$00]
 and $0f
 ld c,a
 ld b,0
 bit 2,c
 jr z,.d0
 set 4,b
.d0:
 bit 3,c
 jr z,.d1
 set 5,b
.d1:
 bit 1,c
 jr z,.d2
 set 6,b
.d2:
 bit 0,c
 jr z,.d3
 set 7,b
.d3:
 ld a,$10
 ldh [$00],a
 ldh a,[$00]
 ldh a,[$00]
 and $0f
 or b
 cpl
 ld [{{JOY_CUR}}],a
 ld a,$30
 ldh [$00],a
 ret

; D = newly pressed buttons (active high) after ui_joypad.
ui_edges:
 ld a,[{{JOY_PREV}}]
 cpl
 ld b,a
 ld a,[{{JOY_CUR}}]
 and b
 ld d,a
 ret

; A = keyboard cell 0..75 -> A = ASCII byte. Preserves BC, DE.
ui_key_byte:
 push de
 ld e,a
 ld d,0
 ld hl,oracle_key_bytes
 add hl,de
 ld a,[hl]
 pop de
 ret

; A = keyboard cell -> HL = window map address. Preserves C, D, E.
ui_kb_addr:
 ld b,0
.div:
 cp 19
 jr c,.dd
 sub 19
 inc b
 jr .div
.dd:
 ld l,a
 ld a,b
 inc a
 swap a
 add a
 add l
 ld l,a
 ld h,$9c
 ret

; Bracket sprite for cell A (OAM 14). Preserves DE.
ui_bracket:
 ld b,0
.div:
 cp 19
 jr c,.dd
 sub 19
 inc b
 jr .div
.dd:
 add a
 add a
 add a
 add 8
 ld c,a
 ld a,b
 add a
 add a
 add a
 add 120
 ld hl,$fe38
 ld [hl],a
 inc l
 ld [hl],c
 ret

; E = old cell, C = new cell.
ui_kb_move:
 call ui_ensure_vbl
 ld a,c
 ld [{{KBCUR}}],a
 ld a,e
 call ui_key_byte
 ld d,a
 ld a,e
 call ui_kb_addr
 ld [hl],d
 ld a,c
 call ui_key_byte
 add $80
 ld d,a
 ld a,c
 call ui_kb_addr
 ld [hl],d
 ld a,c
 call ui_bracket
 ret

; A = 0..99 -> D = tens char, E = ones char.
ui_dec2:
 ld d,$30
.l:
 cp 10
 jr c,.o
 sub 10
 inc d
 jr .l
.o:
 add $30
 ld e,a
 ret

; Typing tab counter "nn/20".
ui_ty_counter:
 call ui_ensure_vbl
 ld a,[{{PLEN}}]
 call ui_dec2
 ld hl,$9c0e
 ld [hl],d
 inc l
 ld [hl],e
 ret

; Write A at HL, matching the total's two or three digit width.
; The largest generation budget is 200. Preserve BC for the ratio.
ui_count:
 ld e,a
 ld a,c
 cp 100
 ld a,e
 jr c,.pair
 ld d,$30
.hundreds:
 cp 100
 jr c,.emit
 sub 100
 inc d
 jr .hundreds
.emit:
 ld [hl],d
 inc l
.pair:
 call ui_dec2
 ld [hl],d
 inc l
 ld [hl],e
 inc l
 ret

; Phase tab: A = word index (0 READING, 1 WRITING, 2 THE END),
; B = count, C = total. Caller guarantees VBlank.
ui_draw_tab:
 ld e,a
 add a
 add a
 add a
 sub e
 ld e,a
 ld d,0
 ld hl,oracle_phase_words
 add hl,de
 ld d,h
 ld e,l
 ld hl,{phase_addr}
{word7} inc l
 inc l
 ld a,c
 cp 100
 jr nc,.wide
 inc l
 inc l
.wide:
 ld a,b
 call ui_count
 ld a,$2f
 ld [hl+],a
 ld a,c
 call ui_count
 ; Floor(128 * completed / total), with 7 fractional bits.
 ; Input: 0 <= B <= C, C nonzero. Carry retains the ninth remainder bit.
 ld a,b
 cp c
 ld b,128
 jr nc,.bar
 ld b,0
 ld d,7
.ratio:
 sla b
 add a
 jr c,.one
 cp c
 jr c,.next
.one:
 sub c
 inc b
.next:
 dec d
 jr nz,.ratio
.bar:
 ; A complete rail needs more than the late part of a VBlank.
 ldh a,[$44]
 cp 144
 jr c,.wait
 cp 149
 jr c,.draw
.wait:
 call ui_wait_vbl
.draw:
 ld hl,$9c42
 jp ui_bar_full

; HL = 16-cell bar row, B = pixels 0..128. Full redraw (VBlank only).
ui_bar_full:
 ld c,16
.l:
 ld a,b
 cp 8
 jr c,.p
 sub 8
 ld b,a
 ld a,{{T_FILL8}}
 ld [hl+],a
 jr .n
.p:
 add {{T_FILL0}}
 ld [hl+],a
 ld b,0
.n:
 dec c
 jr nz,.l
 ret

; Tok OAM 0..3 at head Y = A, left X = B (VBlank only).
ui_tok_place:
 ld hl,$fe00
 ld c,a
 ld [hl],c
 inc l
 ld [hl],b
 ld l,$04
 ld [hl],c
 inc l
 ld a,b
 add 8
 ld d,a
 ld [hl],d
 ld l,$08
 ld a,c
 add 8
 ld [hl],a
 inc l
 ld [hl],b
 ld l,$0c
 ld [hl],a
 inc l
 ld [hl],d
 ret

; Tok tiles: D = head (both halves), B = body (VBlank only). Syncs the
; tick's drawn-state bytes.
ui_tok_tiles:
 ld hl,$fe02
 ld [hl],d
 ld l,$06
 ld [hl],d
 ld l,$0a
 ld [hl],b
 ld l,$0e
 ld [hl],b
 ld a,d
 ld [{{POSE_L}}],a
 ld [{{POSE_R}}],a
 ld a,b
 ld [{{BODY}}],a
 ret

; Hide OAM entries [B, B+C) (VBlank only).
ui_hide_oam:
 ld a,b
 add a
 add a
 ld l,a
 ld h,$fe
 xor a
.l:
 ld [hl],a
 inc l
 inc l
 inc l
 inc l
 dec c
 jr nz,.l
 ret

; Caret OAM 4 at the writing tip (VBlank only). An exact 18-column fit
; shows the caret at the start of the next line.
ui_caret:
 call ui_ensure_vbl
 ld a,[{{LINE}}]
 ld b,a
 ld a,[{{COL}}]
 cp 18
 jr c,.k
 inc b
 xor a
.k:
 add a
 add a
 add a
 add 16
 ld c,a
 ld a,b
 cp 11
 jr c,.v
 xor a
 jr .w
.v:
 add a
 add a
 add a
 add 16
.w:
 ld [{{CARET_Y}}],a
 ld hl,$fe10
 ld [hl],a
 inc l
 ld [hl],c
 ld a,c
 ld [{{CARET_X}}],a
 ret

; ======================================================================
; Story engine (normative wrap rule; host mirror: oracle_story_layout)
; ======================================================================
ui_story_reset:
 ld a,1
 ld [{{LINE}}],a
 xor a
 ld [{{COL}}],a
 ld [{{WSTART}}],a
 ld [{{SOFT}}],a
 ld [{{TFULL}}],a
 jr ui_buf_clear

ui_buf_clear:
 ld hl,{{BUF}}
 ld b,18
 ld a,$20
.f:
 ld [hl+],a
 dec b
 jr nz,.f
 ret

; Copy the line buffer to BG row LINE, columns 1..18.
ui_story_flush:
 call ui_ensure_vbl
 ld a,[{{LINE}}]
 cp 31
 ret nc
 ld l,a
 ld h,0
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 ld de,$9801
 add hl,de
 ld de,{{BUF}}
{flush_copy} ret

ui_story_newline:
 call ui_story_flush
 ld a,[{{LINE}}]
 inc a
 ld [{{LINE}}],a
 cp {{LINE_MAX1}}
 jr c,.ok
 ld a,1
 ld [{{TFULL}}],a
.ok:
 xor a
 ld [{{COL}}],a
 ld [{{WSTART}}],a
 jr ui_buf_clear

; A = byte. Preserves BC and HL.
ui_story_put:
 push bc
 push hl
 cp $0a
 jp z,.nl
 cp $20
 jr c,.q
 cp $7f
 jr c,.ok
.q:
 ld a,$3f
.ok:
 ld c,a
 cp $20
 jr nz,.glyph
 ld a,[{{COL}}]
 or a
 jr nz,.sp1
 ld a,[{{SOFT}}]
 or a
 jp nz,.out
 xor a
.sp1:
 cp 18
 jr nz,.sp2
 call ui_story_newline
 ld a,1
 ld [{{SOFT}}],a
 jp .out
.sp2:
 call .store
 ld [{{WSTART}}],a
 jp .out
.glyph:
 ld a,[{{COL}}]
 cp 18
 jr nz,.g2
 ld a,[{{WSTART}}]
 or a
 jr z,.hard
 cp 18
 jr z,.hard
 ld b,a
 ld a,18
 sub b
 ld [{{TMP}}],a
 ld hl,{{BUF}}
 ld a,l
 add b
 ld l,a
 ld de,{{CARRY}}
 ld a,[{{TMP}}]
 ld b,a
.cl:
 ld a,[hl]
 ld [de],a
 ld [hl],$20
 inc hl
 inc de
 dec b
 jr nz,.cl
 push bc
 call ui_story_newline
 pop bc
 ld hl,{{CARRY}}
 ld de,{{BUF}}
 ld a,[{{TMP}}]
 ld [{{COL}}],a
 ld b,a
.cp:
 ld a,[hl+]
 ld [de],a
 inc de
 dec b
 jr nz,.cp
 jr .g1
.hard:
 call ui_story_newline
.g1:
 ld a,1
 ld [{{SOFT}}],a
.g2:
 ld a,[{{COL}}]
 call .store
 xor a
 ld [{{SOFT}}],a
.out:
 pop hl
 pop bc
 ret
.nl:
 call ui_story_newline
 xor a
 ld [{{SOFT}}],a
 jr .out
.store:
 ld hl,{{BUF}}
 add l
 ld l,a
 ld [hl],c
 ld a,[{{COL}}]
 inc a
 ld [{{COL}}],a
 ret

; Blank page row A (restoring a typing hint on rows 4..7).
ui_page_blank_row:
 ld b,a
 call ui_ensure_vbl
 ld a,b
 ld l,a
 ld h,0
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 ld de,$9801
 add hl,de
 ld a,[{{PHASE}}]
 or a
 jr nz,.sp
 ld a,b
 sub 4
 cp 4
 jr nc,.sp
 ld e,a
 add a
 add a
 add a
 add e
 add a
 ld e,a
 ld d,0
 push hl
 ld hl,oracle_hints
 add hl,de
 ld d,h
 ld e,l
 pop hl
 ld b,18
.h:
 ld a,[de]
 inc de
 ld [hl+],a
 dec b
 jr nz,.h
 ret
.sp:
 ld b,18
 ld a,$20
.s:
 ld [hl+],a
 dec b
 jr nz,.s
 ret

; ======================================================================
; Panels
; ======================================================================
; Copy B rows of 20 tiles from DE (ROM template) to window rows from HL.
ui_panel_rows:
.r:
 push bc
{row20} pop bc
 ld a,l
 add 12
 ld l,a
 jr nc,.nc
 inc h
.nc:
 dec b
 jr nz,.r
 ret

ui_hints_draw:
 ld a,4
 call ui_page_blank_row
 ld a,5
 call ui_page_blank_row
 ld a,6
 call ui_page_blank_row
 ld a,7
 jp ui_page_blank_row

; Highlight the key under the cursor (inverted tile + bracket).
ui_kb_highlight:
 call ui_ensure_vbl
 ld a,[{{KBCUR}}]
 ld c,a
 call ui_key_byte
 add $80
 ld d,a
 ld a,c
 call ui_kb_addr
 ld [hl],d
 ld a,c
 jp ui_bracket

; ======================================================================
; Boot
; ======================================================================
ui_copy:
 inc b
 inc c
 jr .s
.l:
 ld a,[hl+]
 ld [de],a
 inc de
.s:
 dec c
 jr nz,.l
 dec b
 jr nz,.l
 ret

ui_fill:
 inc b
 inc c
 jr .s
.l:
 ld [hl+],a
.s:
 dec c
 jr nz,.l
 dec b
 jr nz,.l
 ret

ui_init:
 call ui_wait_vbl
 xor a
 ldh [$40],a
 ldh [$42],a
 ldh [$43],a
 ldh [$ff],a
 ldh [$07],a
 ldh [$05],a
 ldh [$06],a
 ; Light ink on a dark sky. The title owns VRAM until the first
 ; keyboard load. Exit only in VBlank before switching off the LCD.
 ld a,{title_phase}
 ld [{{PHASE}}],a
 ld hl,oracle_launch_tiles
 ld de,$8000
 ld bc,{title_size}
 call ui_copy
 ld hl,oracle_launch_map
 ld de,$9800
 ld bc,576
 call ui_copy
 ld a,$1b
 ldh [$47],a
 ld a,$91
 ldh [$40],a
 ld hl,$9a02
 ; 96 frames. Light the first segment immediately, then every six
 ; frames so the completed indicator stays visible before the handoff.
 ld bc,$6001
.title:
 call ui_wait_vbl
 push bc
 call ui_joypad
 pop bc
 ld a,[{{JOY_CUR}}]
 or a
 jr nz,.enter
 dec c
 jr nz,.hold
 ld c,6
 ld a,1
 ld [hl+],a
.hold:
 dec b
 jr nz,.title
.enter:
 xor a
 ldh [$40],a
 ld a,$1b
 ldh [$48],a
 ldh [$49],a
 ld a,7
 ldh [$4b],a
 ld a,96
 ldh [$4a],a
 ld [{{WYV}}],a
 ld hl,subword_font
 ld de,$8000
 ld bc,$0800
 call ui_copy
 ld hl,subword_font
 ld de,$8800
 ld bc,$0800
.inv:
 ld a,[hl+]
 cpl
 ld [de],a
 inc de
 dec c
 jr nz,.inv
 dec b
 jr nz,.inv
 ld hl,oracle_bg_tiles
 ld de,$8000
 ld bc,$0200
 call ui_copy
 ld hl,oracle_obj_tiles
 ld de,$8800
 ld bc,$0200
 call ui_copy
 ld hl,$9800
 ld bc,$0800
 ld a,$20
 call ui_fill
 ld hl,$fe00
 ld b,160
 xor a
.oam:
 ld [hl],a
 inc l
 dec b
 jr nz,.oam
 ; page chrome
 ld hl,$9800
 ld de,oracle_page_row0
{row20} nop
 ; hints, keyboard panel
 xor a
 ld [{{PHASE}}],a
 call ui_hints_draw
 ld hl,$9c00
 ld de,oracle_typing_panel
 ld b,6
 call ui_panel_rows
 ; sprites: Tok, caret, bracket
 ld hl,$fe07
 ld [hl],$20
 ld l,$0f
 ld [hl],$20
 ld l,$12
 ld [hl],{{S_CARET}}
 inc l
 ld [hl],$10
 ld l,$3a
 ld [hl],{{S_BRACKET}}
 inc l
 ld [hl],$10
 ld d,{{S_OPEN}}
 ld b,{{S_BODY}}
 call ui_tok_tiles
 ld a,96
 ld b,136
 call ui_tok_place
 call ui_story_reset
 call ui_caret
 call ui_kb_highlight
 ld a,{k_pre_lo}
 ld [{{K_PRE}}],a
 ld a,{k_pre_hi}
 ld [{{K_PRE1}}],a
 ld a,{k_full_lo}
 ld [{{K_FULL}}],a
 ld a,{k_full_hi}
 ld [{{K_FULL1}}],a
 ; 16 Hz beat clock: TAC = 4096 Hz, TIMA overflow every 65536 M-cycles.
 ldh a,[$0f]
 and $fb
 ldh [$0f],a
 ld a,$04
 ldh [$07],a
 ld a,$f3
 ldh [$40],a
 ret

; ======================================================================
; Idle frame (60 Hz frame clock)
; ======================================================================
ui_frame:
 call ui_wait_vbl
 ld hl,{{FRAME}}
 inc [hl]
 ld a,[{{STATE}}]
 or a
 jp z,ui_ty_frame
 dec a
 jp z,ui_done_frame
 dec a
 jp z,ui_new_out
 dec a
 jp z,ui_new_wipe
 dec a
 jp z,ui_new_paint
 jp ui_new_in

; ---------------- typing ----------------
ui_ty_frame:
 ld a,[{{FRAME}}]
 ld c,a
 ld a,[{{DIP}}]
 or a
 jr z,.nodip
 dec a
 ld [{{DIP}}],a
 jr nz,.nodip
 ld a,96
 ldh [$4a],a
.nodip:
 ld a,[{{SHAKE}}]
 or a
 jr z,.noshake
 dec a
 ld [{{SHAKE}}],a
 ld b,0
 jr z,.sx
 ld b,1
 bit 0,a
 jr z,.sx
 ld b,$ff
.sx:
 ld a,b
 ldh [$43],a
.noshake:
 ld d,{{S_OPEN}}
 ld a,[{{GLANCE}}]
 or a
 jr z,.ng
 dec a
 ld [{{GLANCE}}],a
 ld d,{{S_READ}}
 jr .tt
.ng:
 ld a,c
 and $7f
 cp 6
 jr nc,.tt
 ld d,{{S_BLINK}}
.tt:
 ld b,{{S_BODY}}
 call ui_tok_tiles
 ldh a,[$4a]
 ld b,136
 call ui_tok_place
 call ui_joypad
 call ui_edges
 ; Right
 bit 7,d
 jr z,.nr
 ld a,[{{KBCUR}}]
 cp 75
 jr z,.nr
 ld e,a
 ld c,a
 inc c
 push de
 call ui_kb_move
 pop de
.nr:
 bit 6,d
 jr z,.nl
 ld a,[{{KBCUR}}]
 or a
 jr z,.nl
 ld e,a
 ld c,a
 dec c
 push de
 call ui_kb_move
 pop de
.nl:
 bit 4,d
 jr z,.nu
 ld a,[{{KBCUR}}]
 cp 19
 jr c,.nu
 ld e,a
 sub 19
 ld c,a
 push de
 call ui_kb_move
 pop de
.nu:
 bit 5,d
 jr z,.nd
 ld a,[{{KBCUR}}]
 cp 57
 jr nc,.nd
 ld e,a
 add 19
 ld c,a
 push de
 call ui_kb_move
 pop de
.nd:
 bit 0,d
 jr z,.na
 push de
 call ui_ty_type
 pop de
.na:
 bit 1,d
 jr z,.nb
 push de
 call ui_ty_back
 pop de
.nb:
 bit 3,d
 ret z
 ld a,[{{PLEN}}]
 or a
 jr z,ui_nope
 ld a,1
 ld [{{SUBMIT}}],a
 ret

ui_nope:
 ld a,4
 ld [{{SHAKE}}],a
 ret

ui_ty_type:
 ld a,[{{PLEN}}]
 cp 20
 jr nc,ui_nope
 ld c,a
 ld a,[{{KBCUR}}]
 call ui_key_byte
 ld e,a
 cp $0a
 jr nz,.ok
 ld a,[{{LINE}}]
 cp {{NL_LIMIT}}
 jr nc,ui_nope
.ok:
 ld h,{{PROMPT_HI}}
 ld l,c
 ld [hl],e
 ld a,c
 inc a
 ld [{{PLEN}}],a
 ld a,e
 call ui_story_put
 call ui_story_flush
 call ui_caret
 call ui_ty_counter
 ld a,8
 ld [{{GLANCE}}],a
 ld a,2
 ld [{{DIP}}],a
 ld a,97
 ldh [$4a],a
 ret

ui_ty_back:
 ld a,[{{PLEN}}]
 or a
 jr z,ui_nope
 dec a
 ld [{{PLEN}}],a
 ld a,[{{LINE}}]
 ld [{{OLDLINE}}],a
 call ui_story_reset
 ld a,[{{PLEN}}]
 or a
 jr z,.fl
 ld b,a
 ld hl,{{PROMPT}}
.re:
 ld a,[hl+]
 call ui_story_put
 dec b
 jr nz,.re
.fl:
 call ui_story_flush
.cl:
 ld a,[{{LINE}}]
 ld b,a
 ld a,[{{OLDLINE}}]
 cp b
 jr z,.cx
 jr c,.cx
 call ui_page_blank_row
 ld a,[{{OLDLINE}}]
 dec a
 ld [{{OLDLINE}}],a
 jr .cl
.cx:
 call ui_caret
 jp ui_ty_counter

; ---------------- THE END ----------------
ui_done_frame:
 call ui_joypad
 call ui_edges
 bit 3,d
 ret z
 ld a,2
 ld [{{STATE}}],a
 ret

; ---------------- new story transition ----------------
ui_new_out:
 ld a,[{{WYV}}]
 add 4
 ld [{{WYV}}],a
 ldh [$4a],a
 cp 144
 ret c
 ld a,3
 ld [{{STATE}}],a
 ld a,1
 ld [{{SUB}}],a
 ld b,4
 ld c,1
 jp ui_hide_oam

ui_new_wipe:
 ld a,[{{SUB}}]
 push af
 ld l,a
 ld h,0
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 add hl,hl
 ld de,$9801
 add hl,de
 ld b,18
 ld a,$20
.s:
 ld [hl+],a
 dec b
 jr nz,.s
 pop af
 inc a
 ld [{{SUB}}],a
 cp 13
 ret c
 ld a,4
 ld [{{STATE}}],a
 xor a
 ld [{{SUB}}],a
 ret

ui_new_paint:
 ld a,[{{SUB}}]
 or a
 jr nz,.p1
 inc a
 ld [{{SUB}}],a
 ld hl,$9c00
 ld de,oracle_typing_panel
 ld b,3
 jp ui_panel_rows
.p1:
 dec a
 jr nz,.p2
 ld a,2
 ld [{{SUB}}],a
 xor a
 ld [{{KBCUR}}],a
 ld hl,$9c60
 ld de,oracle_typing_panel+60
 ld b,3
 call ui_panel_rows
 jp ui_kb_highlight
.p2:
 xor a
 ld [{{PHASE}}],a
 ld [{{PLEN}}],a
 ld [{{TOKLEN}}],a
 call ui_hints_draw
 call ui_story_reset
 call ui_caret
 ld d,{{S_OPEN}}
 ld b,{{S_BODY}}
 call ui_tok_tiles
 ld a,5
 ld [{{STATE}}],a
 ret

ui_new_in:
 ld a,[{{WYV}}]
 sub 4
 ld [{{WYV}}],a
 ldh [$4a],a
 ld b,136
 call ui_tok_place
 ld a,[{{WYV}}]
 cp 97
 ret nc
 xor a
 ld [{{STATE}}],a
 jp ui_kb_highlight

; ======================================================================
; Generation boundaries (called from the driver)
; ======================================================================
; Slide the keyboard out, paint the console while hidden, slide it in.
ui_gen_begin:
 call ui_wait_vbl
 xor a
 ld [$fe38],a
 ldh [$43],a
.so:
 call ui_wait_vbl
 ld a,[{{WYV}}]
 add 4
 ld [{{WYV}}],a
 ldh [$4a],a
 ld b,136
 call ui_tok_place
 ld a,[{{WYV}}]
 cp 144
 jr c,.so
 ; erase hint rows below the prompt
 ld a,1
 ld [{{PHASE}}],a
 ld a,[{{LINE}}]
 inc a
 cp 4
 jr nc,.e1
 ld a,4
.e1:
 cp 8
 jr nc,.e2
 push af
 call ui_page_blank_row
 pop af
 inc a
 jr .e1
.e2:
 call ui_wait_vbl
 ld hl,$9c00
 ld de,oracle_console_panel
 ld b,4
 call ui_panel_rows
 call ui_wait_vbl
 ld hl,$9c80
 ld de,oracle_console_panel+80
 ld b,3
 call ui_panel_rows
 call ui_wait_vbl
 ld b,0
 ld c,4
 call ui_hide_oam
 ld b,0
 ld a,[{{TOKLEN}}]
 ld c,a
 xor a
 call ui_draw_tab
 ld a,[{{TOKLEN}}]
 dec a
 ld a,1
 jr z,.kf
 xor a
.kf:
 call ui_k_begin
.si:
 call ui_wait_vbl
 ld a,[{{WYV}}]
 sub 4
 ld [{{WYV}}],a
 ldh [$4a],a
 cp 89
 jr nc,.si
 xor a
 ldh [$05],a
 ldh a,[$0f]
 and $fb
 ldh [$0f],a
 ret

; Pass bookkeeping. A = 1 if the pass that just ended was a full forward.
ui_k_store:
 ld c,a
 ld a,[{{BEATS1}}]
 or a
 jr nz,.s
 ld a,[{{BEATS}}]
 cp 8
 ret c
.s:
 ld a,[{{BEATS}}]
 ld e,a
 ld a,[{{BEATS1}}]
 ld d,a
 ld a,c
 or a
 jr z,.pre
 ld a,e
 ld [{{K_FULL}}],a
 ld a,d
 ld [{{K_FULL1}}],a
 ret
.pre:
 ld a,e
 ld [{{K_PRE}}],a
 ld a,d
 ld [{{K_PRE1}}],a
 ret

; Begin a pass. A = 0 for an intermediate prefill pass, else full.
ui_k_begin:
 or a
 ld hl,{{K_PRE}}
 jr z,.p
 ld hl,{{K_FULL}}
.p:
 ld a,[hl+]
 ld e,a
 ld d,[hl]
 ld a,d
 or a
 jr nz,.ok
 ld a,e
 cp 16
 jr nc,.ok
 ld e,16
.ok:
 ld a,e
 ld [{{K}}],a
 ld a,d
 ld [{{K1}}],a
 call ui_step_calc
 xor a
 ld [{{BEATS}}],a
 ld [{{BEATS1}}],a
 ld [{{ACC}}],a
 ld [{{ACC1}}],a
 ld [{{PX}}],a
 ld [{{PX_DRAWN}}],a
 ld [{{TEL_ROUTED}}],a
 ret

; DE = K (beats per pass, >= 16) -> STEP = 32768 / K (8.8 px per beat).
ui_step_calc:
 ld hl,0
 ld bc,$8000
 ld a,16
 ld [{{TMP}}],a
.l:
 sla c
 rl b
 rl l
 rl h
 ld a,l
 sub e
 ld [{{CARRY}}],a
 ld a,h
 sbc d
 jr c,.n
 ld h,a
 ld a,[{{CARRY}}]
 ld l,a
 inc c
.n:
 ld a,[{{TMP}}]
 dec a
 ld [{{TMP}}],a
 jr nz,.l
 ld a,c
 ld [{{STEP}}],a
 ld a,b
 ld [{{STEP1}}],a
 ret

; Shared boundary HUD (caller is inside a fresh VBlank).
ui_boundary_hud:
 ld hl,$9c82
 ld a,{{T_FILL0}}
{meter_clear} ret

; After each prompt prefill pass (widx = index just processed).
ui_warm:
 ld a,[{{WIDX}}]
 inc a
 ld b,a
 ld a,[{{TOKLEN}}]
 cp b
 ld a,1
 jr z,.f
 xor a
.f:
 call ui_k_store
 call ui_wait_vbl
 call ui_boundary_hud
 ld a,[{{WIDX}}]
 inc a
 ld b,a
 ld a,[{{TOKLEN}}]
 cp b
 jr z,.gen
 ld a,[{{TOKLEN}}]
 ld c,a
 xor a
 call ui_draw_tab
 ld a,[{{WIDX}}]
 add 2
 ld b,a
 ld a,[{{TOKLEN}}]
 cp b
 ld a,1
 jr z,.kb
 xor a
.kb:
 jp ui_k_begin
.gen:
 ld a,2
 ld [{{PHASE}}],a
 ld b,0
 ld c,{n_gen}
 ld a,1
 call ui_draw_tab
 ld a,1
 jp ui_k_begin

; After each sampled token. HL = [len, bytes...] decoded row in WRAM.
ui_token:
 ld a,[hl+]
 or a
 jr z,.hud
 ld b,a
.lp:
 ld a,[hl+]
 call ui_story_put
 dec b
 jr nz,.lp
.hud:
 ld a,1
 call ui_k_store
 call ui_wait_vbl
 call ui_story_flush
 call ui_caret
 call ui_boundary_hud
 ld a,[{{GCOUNT}}]
 inc a
 ld b,a
 ld c,{n_gen}
 ld a,1
 call ui_draw_tab
 ld a,1
 jp ui_k_begin

; Generation finished: THE END holds the full story until START.
ui_gen_end:
 call ui_wait_vbl
 ld a,[{{GCOUNT}}]
 ld b,a
 ld c,{n_gen}
 ld a,2
 call ui_draw_tab
 call ui_wait_vbl
 ld hl,$9c62
 ld de,oracle_new_story
 ld b,16
.t:
 ld a,[de]
 inc de
 ld [hl+],a
 dec b
 jr nz,.t
 ld hl,$9c82
 ld a,$20
{meter_clear} xor a
 ld [$fe10],a
 ld a,3
 ld [{{PHASE}}],a
 ld a,1
 ld [{{STATE}}],a
 xor a
 ld [{{PLEN}}],a
 ld [{{TOKLEN}}],a
 ret

; ======================================================================
; Data
; ======================================================================
oracle_launch_tiles:
{launch_tiles}oracle_launch_map:
{launch_map}oracle_phase_words:
{words}oracle_new_story:
{newstory}oracle_hints:
{hints}oracle_page_row0:
{row0}oracle_key_bytes:
{keys}oracle_typing_panel:
{typing}oracle_console_panel:
{console}oracle_bg_tiles:
{bgt}oracle_obj_tiles:
{objt}subword_font:
{font}"#,
        launch_tiles = db(&title_tiles),
        launch_map = db(&title_map),
        words = db(PHASE_WORDS),
        newstory = db(NEW_STORY),
        hints = db(&HINT_ROWS
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<u8>>()),
        row0 = db(&page_row0()),
        keys = db(key_bytes),
        typing = db(&typing_panel(key_bytes)),
        console = db(&console_panel()),
        bgt = db(&bg_tile_block(font_tiles)),
        objt = db(&obj_tile_block(font_tiles)),
        font = db(font_tiles),
    );
    emit_text(&mut asm, &tpl(&src, &v));
    let (bytes, labels) = asm.finish()?;
    if bytes.len() > crate::asm_impl_model::BANK_BYTES {
        return Err(crate::asm_impl_model::ModelRomError::UiBankOverflow { bytes: bytes.len() });
    }
    let entries = OracleUiEntries {
        init: labels["ui_init"],
        frame: labels["ui_frame"],
        gen_begin: labels["ui_gen_begin"],
        warm: labels["ui_warm"],
        token: labels["ui_token"],
        gen_end: labels["ui_gen_end"],
        labels,
    };
    Ok((bytes, entries))
}

// ---------------------------------------------------------------------------
// host mirror
// ---------------------------------------------------------------------------

/// Host mirror of the device story engine (`ui_story_put`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleStoryLayout {
    /// BG rows `1..=ORACLE_STORY_CHECK_ROWS`, columns `1..=18`.
    pub rows: Vec<[u8; ORACLE_STORY_COLS]>,
    pub line: u8,
    pub col: u8,
    pub tfull: bool,
}

impl OracleStoryLayout {
    #[must_use]
    pub fn new() -> Self {
        Self {
            rows: vec![[b' '; ORACLE_STORY_COLS]; usize::from(ORACLE_STORY_CHECK_ROWS)],
            line: 1,
            col: 0,
            tfull: false,
        }
    }
}

impl Default for OracleStoryLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// Incremental host mirror state (buffer semantics identical to the ROM).
#[derive(Debug, Clone)]
pub struct OracleStoryEngine {
    pub layout: OracleStoryLayout,
    buf: [u8; ORACLE_STORY_COLS],
    wstart: usize,
    soft: bool,
}

impl Default for OracleStoryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleStoryEngine {
    #[must_use]
    pub fn new() -> Self {
        Self {
            layout: OracleStoryLayout::new(),
            buf: [b' '; ORACLE_STORY_COLS],
            wstart: 0,
            soft: false,
        }
    }

    fn flush(&mut self) {
        let row = usize::from(self.layout.line);
        if (1..=usize::from(ORACLE_STORY_CHECK_ROWS)).contains(&row) {
            self.layout.rows[row - 1] = self.buf;
        }
    }

    fn newline(&mut self) {
        self.flush();
        self.layout.line += 1;
        if self.layout.line > ORACLE_LINE_MAX {
            self.layout.tfull = true;
        }
        self.layout.col = 0;
        self.wstart = 0;
        self.buf = [b' '; ORACLE_STORY_COLS];
    }

    /// Lay out one byte exactly like `ui_story_put`.
    pub fn put(&mut self, byte: u8) {
        let cols = ORACLE_STORY_COLS as u8;
        if byte == b'\n' {
            self.newline();
            self.soft = false;
            return;
        }
        let c = if (0x20..0x7F).contains(&byte) {
            byte
        } else {
            b'?'
        };
        if c == b' ' {
            if self.layout.col == 0 && self.soft {
                return;
            }
            if self.layout.col == cols {
                self.newline();
                self.soft = true;
                return;
            }
            self.buf[usize::from(self.layout.col)] = b' ';
            self.layout.col += 1;
            self.wstart = usize::from(self.layout.col);
            return;
        }
        if self.layout.col == cols {
            if self.wstart == 0 || self.wstart == ORACLE_STORY_COLS {
                self.newline();
            } else {
                let n = ORACLE_STORY_COLS - self.wstart;
                let mut tail = [b' '; ORACLE_STORY_COLS];
                tail[..n].copy_from_slice(&self.buf[self.wstart..]);
                self.buf[self.wstart..].fill(b' ');
                self.newline();
                self.buf[..n].copy_from_slice(&tail[..n]);
                self.layout.col = n as u8;
            }
            self.soft = true;
        }
        self.buf[usize::from(self.layout.col)] = c;
        self.layout.col += 1;
        self.soft = false;
    }

    /// Commit the open line buffer (the ROM flushes after every key and
    /// every token).
    pub fn commit(&mut self) {
        self.flush();
    }
}

/// Lay out a whole story (prompt bytes, then each token's bytes) and return
/// the committed page.
#[must_use]
pub fn oracle_story_layout<'a>(spans: impl IntoIterator<Item = &'a [u8]>) -> OracleStoryLayout {
    let mut e = OracleStoryEngine::new();
    for span in spans {
        for &b in span {
            e.put(b);
        }
        e.commit();
    }
    e.layout
}

/// OAM (Y, X) the ROM draws the caret at for a layout (`Y = 0`: hidden).
#[must_use]
pub fn oracle_caret_yx(layout: &OracleStoryLayout) -> (u8, u8) {
    let (mut line, mut col) = (layout.line, layout.col);
    if usize::from(col) >= ORACLE_STORY_COLS {
        line += 1;
        col = 0;
    }
    let x = 16 + 8 * col;
    let y = if line < 11 { 16 + 8 * line } else { 0 };
    (y, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(layout: &OracleStoryLayout, n: usize) -> Vec<String> {
        layout.rows[..n]
            .iter()
            .map(|r| String::from_utf8_lossy(r).into_owned())
            .collect()
    }

    #[test]
    fn flagship_story_carries_the_split_word() {
        let page = oracle_story_layout([b"Deep in the forest".as_slice(), b", a girl".as_slice()]);
        assert_eq!(
            text(&page, 2),
            vec!["Deep in the       ", "forest, a girl    "]
        );
        assert_eq!((page.line, page.col), (2, 14));
    }

    #[test]
    fn exact_fit_space_and_newline_rules() {
        // Exact fit then a space: the space is swallowed by the wrap.
        let page = oracle_story_layout([b"abcdefghijklmnopqr".as_slice(), b" st".as_slice()]);
        assert_eq!(
            text(&page, 2),
            vec!["abcdefghijklmnopqr", "st                "]
        );
        // A run longer than a line breaks hard.
        let page = oracle_story_layout([b"abcdefghijklmnopqrstu".as_slice()]);
        assert_eq!(
            text(&page, 2),
            vec!["abcdefghijklmnopqr", "stu               "]
        );
        // Newline and unprintable bytes.
        let page = oracle_story_layout([b"A\x01\n\x7fZ".as_slice()]);
        assert_eq!(
            text(&page, 2),
            vec!["A?                ", "?Z                "]
        );
    }

    #[test]
    fn progress_and_caret_survive_indistinguishable_middle_shades() {
        let font = [0; 2048];
        let bg = bg_tile_block(&font);
        let obj = obj_tile_block(&font);
        // In the reversed palette, both bitplanes set means maximum brightness.
        for width in 0..=8 {
            let start = (usize::from(T_FILL0) + width) * 16;
            for x in 0..8 {
                let bit = 0x80 >> x;
                let bright = |row: usize| bg[start + row] & bg[start + row + 1] & bit != 0;
                assert_eq!(bright(6), x < width);
                assert_eq!(bright(8), x < width);
            }
            // Only the first row extends across the empty part of the track.
            assert_eq!(bg[start + 6], 0xff);
            assert_eq!(bg[start + 8], bg[start + 9]);
        }
        let last_row = usize::from(S_CARET - 0x80) * 16 + 14;
        assert_eq!(&obj[last_row..last_row + 2], &[0x7e, 0x7e]);
    }

    #[test]
    fn tiles_and_panels_are_well_formed() {
        let font = vec![0u8; 2048];
        assert_eq!(bg_tile_block(&font).len(), 512);
        assert_eq!(obj_tile_block(&font).len(), 512);
        assert_eq!(console_panel().len(), 140);
        assert_eq!(typing_panel(&[b'A'; 76]).len(), 120);
        let panel = console_panel();
        for start in [42, 82] {
            assert_eq!(&panel[start..start + 16], &[T_FILL0; 16]);
        }
        let (tiles, map) = orbit::title();
        assert_eq!(map.len(), 32 * 18);
        assert_eq!(tiles.len() % 16, 0);
        assert!(tiles.len() <= 256 * 16);
        assert!(map.iter().all(|&id| usize::from(id) < tiles.len() / 16));
        assert_eq!(&map[16 * 32 + 2..16 * 32 + 18], &[0; 16]);
        assert_ne!(tiles[..16], tiles[16..32]);
        assert_eq!(page_row0().len(), 20);
    }
}
