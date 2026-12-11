//! Record a real Game Boy DMG video of the Pocket Oracle cartridge.
//!
//! Boots the compiled `.gb` (with its `.sym`) in `gbf-emu` (`PostBootDmg`),
//! types the prompt purely through JOYP press/release frames, presses START,
//! and samples *completed* 160x144 LCD frames (always at the VBlank edge of
//! the emulated PPU) through typing, the drawer slide, prompt prefill,
//! generation and THE END. Frames are piped to `/usr/bin/ffmpeg` with the
//! classic DMG olive palette, 4x nearest-neighbour, H.264 yuv420p.
//!
//! Every captured frame is a real emulated frame; frames are never
//! duplicated. Phase transitions and their device clocks go to stderr.
//!
//! Usage:
//! `record-dmg-video --rom X.gb --sym X.sym --prompt 'Deep in the forest'
//!   --out video.mp4 --keyframes DIR [--prefill-interval M] [--gen-interval M]
//!   [--max-tokens N]`

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use gbf_bench::subword_demo::subword_typing_script;
use gbf_emu::{
    BootMode, ClockCycles, CycleBudget, DMG_FRAME_CLOCK_CYCLES, DeterminismPolicy, Emulator,
    Framebuffer, JoypadFrame, Predicate, RunOutcome, TraceDropPolicy, TrapAction, TrapKind,
};
use gbf_hw::joypad::Button;
use gbf_kernel::asm_impl_shell::SUBWORD_KEY_BYTES;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const PALETTE: [[u8; 3]; 4] = [
    [0x9b, 0xbc, 0x0f],
    [0x8b, 0xac, 0x0f],
    [0x30, 0x62, 0x30],
    [0x0f, 0x38, 0x0f],
];
const T_PER_M: u64 = 4;
const M_PER_S: f64 = 1_048_576.0;
const FRAME_T: u64 = DMG_FRAME_CLOCK_CYCLES.0;

struct Args {
    rom: PathBuf,
    sym: PathBuf,
    prompt: String,
    out: PathBuf,
    keyframes: PathBuf,
    prefill_interval_m: u64,
    gen_interval_m: u64,
    max_tokens: usize,
    done_frames: usize,
}

fn parse_args() -> Res<Args> {
    let mut map = BTreeMap::new();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let k = argv[i].trim_start_matches("--").to_string();
        let v = argv.get(i + 1).cloned().ok_or("missing value")?;
        map.insert(k, v);
        i += 2;
    }
    let get = |k: &str| map.get(k).cloned();
    Ok(Args {
        rom: PathBuf::from(get("rom").ok_or("--rom required")?),
        sym: PathBuf::from(get("sym").ok_or("--sym required")?),
        prompt: get("prompt").unwrap_or_else(|| "Deep in the forest".into()),
        out: PathBuf::from(get("out").ok_or("--out required")?),
        keyframes: PathBuf::from(get("keyframes").ok_or("--keyframes required")?),
        prefill_interval_m: get("prefill-interval").map_or(Ok(190_000), |s| s.parse())?,
        gen_interval_m: get("gen-interval").map_or(Ok(800_000), |s| s.parse())?,
        max_tokens: get("max-tokens").map_or(Ok(usize::MAX), |s| s.parse())?,
        done_frames: get("done-frames").map_or(Ok(105), |s| s.parse())?,
    })
}

fn parse_sym(text: &str) -> BTreeMap<String, u16> {
    text.lines()
        .filter_map(|line| {
            let (addr, name) = line.trim().split_once(' ')?;
            let (_, a) = addr.split_once(':')?;
            Some((name.trim().to_string(), u16::from_str_radix(a, 16).ok()?))
        })
        .collect()
}

fn rgb(fb: &Framebuffer) -> Vec<u8> {
    fb.as_bytes()
        .iter()
        .flat_map(|&p| PALETTE[usize::from(p.min(3))])
        .collect()
}

fn write_png(path: &Path, fb: &Framebuffer, scale: usize) -> Res<()> {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    let (w, h) = (Framebuffer::WIDTH * scale, Framebuffer::HEIGHT * scale);
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            raw.extend_from_slice(&PALETTE[usize::from(fb.pixel(x / scale, y / scale).min(3))]);
        }
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::best());
    z.write_all(&raw)?;
    let idat = z.finish()?;
    let chunk = |out: &mut Vec<u8>, tag: &[u8], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = Vec::with_capacity(4 + data.len());
        c.extend_from_slice(tag);
        c.extend_from_slice(data);
        out.extend_from_slice(&c);
        out.extend_from_slice(&crc32(&c).to_be_bytes());
    };
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &idat);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png)?;
    Ok(())
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    Warm,
    Token,
    Done,
}

struct Rec {
    emu: Emulator,
    ff: Child,
    frames: usize,
    anchor: u64,
    last_frame_index: Option<u64>,
    trap_pcs: Vec<(u16, Event)>,
    trap_ids: Vec<gbf_emu::BreakpointId>,
    events: Vec<(Event, u64)>,
    sym: BTreeMap<String, u16>,
}

impl Rec {
    fn clock(&self) -> u64 {
        self.emu.clock_count().0
    }

    fn m(&self) -> u64 {
        self.clock() / T_PER_M
    }

    fn arm(&mut self) {
        for &(pc, _) in &self.trap_pcs.clone() {
            let id = self
                .emu
                .traps()
                .add_pc(pc, Predicate::Always, TrapAction::HaltAndReport);
            self.trap_ids.push(id);
        }
    }

    fn disarm(&mut self) {
        for id in std::mem::take(&mut self.trap_ids) {
            self.emu.traps().remove(id);
        }
    }

    /// Run to an absolute clock, recording (and stepping past) trapped events.
    fn advance_to(&mut self, target: u64) -> Res<()> {
        while self.clock() < target {
            let budget = CycleBudget::Clock(ClockCycles(target - self.clock()));
            match self.emu.run_fast_for(budget)? {
                RunOutcome::TrapHit {
                    kind: TrapKind::Pc { addr },
                    ..
                } => {
                    let ev = self
                        .trap_pcs
                        .iter()
                        .find(|(pc, _)| *pc == addr)
                        .map(|(_, e)| *e)
                        .ok_or("unexpected trap")?;
                    let at = self.clock() / T_PER_M;
                    self.events.push((ev, at));
                    self.disarm();
                    self.emu.step()?;
                    self.arm();
                }
                RunOutcome::BudgetElapsed { .. } => {}
                other => return Err(format!("unexpected run outcome {other:?}").into()),
            }
        }
        Ok(())
    }

    /// Advance to the next VBlank edge (LY = 145) and emit that completed
    /// frame. Never emits the same emulated frame twice.
    fn capture_next(&mut self) -> Res<Framebuffer> {
        let now = self.clock();
        let mut k = (now.saturating_sub(self.anchor)).div_ceil(FRAME_T);
        if self.last_frame_index == Some(k) {
            k += 1;
        }
        let target = self.anchor + k * FRAME_T + 456;
        self.advance_to(target)?;
        let ly = self.emu.ppu_ly();
        if !(144..=153).contains(&ly) {
            return Err(format!("capture outside VBlank (LY={ly})").into());
        }
        self.last_frame_index = Some(k);
        self.emit_current()
    }

    /// Real-time 30 fps from the 60 Hz LCD: skip one emulated frame, emit
    /// the next completed one.
    fn capture_30fps(&mut self) -> Res<Framebuffer> {
        let now = self.clock();
        let mut k = (now.saturating_sub(self.anchor)).div_ceil(FRAME_T);
        if self.last_frame_index == Some(k) {
            k += 1;
        }
        self.advance_to(self.anchor + k * FRAME_T + 456)?;
        self.last_frame_index = Some(k);
        self.capture_next()
    }

    fn emit_current(&mut self) -> Res<Framebuffer> {
        let fb = self.emu.framebuffer();
        self.ff
            .stdin
            .as_mut()
            .ok_or("ffmpeg stdin")?
            .write_all(&rgb(&fb))?;
        self.frames += 1;
        Ok(fb)
    }

    fn peek(&self, name: &str) -> Res<u8> {
        let a = *self.sym.get(name).ok_or(format!("symbol {name}"))?;
        Ok(self.emu.peek(a)?)
    }
}

fn main() -> Res<()> {
    let args = parse_args()?;
    std::fs::create_dir_all(&args.keyframes)?;
    let rom = std::fs::read(&args.rom)?;
    let sym = parse_sym(&std::fs::read_to_string(&args.sym)?);
    let need = |n: &str| -> Res<u16> {
        sym.get(n)
            .copied()
            .ok_or_else(|| format!("missing {n}").into())
    };
    let idle = need("subword_shell_idle")?;
    let tokenize_done = need("subword_tokenize_done")?;
    let warm = need("subword_warm_boundary")?;
    let token = need("subword_token_boundary")?;
    let done = need("subword_generation_done")?;

    let ff = Command::new("/usr/bin/ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "160x144",
            "-framerate",
            "30",
            "-i",
            "pipe:0",
            "-vf",
            "scale=640:576:flags=neighbor,setsar=1",
            "-sws_flags",
            "neighbor",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(&args.out)
        .stdin(Stdio::piped())
        .spawn()?;

    let emu = Emulator::builder()
        .boot_mode(BootMode::PostBootDmg)
        .policy(DeterminismPolicy::default())
        .trace_drop_policy(TraceDropPolicy::DropOldest)
        .load_rom(&rom)?;
    let mut r = Rec {
        emu,
        ff,
        frames: 0,
        anchor: 0,
        last_frame_index: None,
        trap_pcs: vec![
            (warm, Event::Warm),
            (token, Event::Token),
            (done, Event::Done),
        ],
        trap_ids: Vec::new(),
        events: Vec::new(),
        sym,
    };
    let frame_budget = CycleBudget::Clock(DMG_FRAME_CLOCK_CYCLES.saturating_mul(600));
    let run_idle = |r: &mut Rec| -> Res<()> {
        r.emu.step()?;
        match r.emu.run_fast_until_pc(idle, frame_budget)? {
            RunOutcome::TrapHit { .. } => Ok(()),
            o => Err(format!("idle not reached: {o:?}").into()),
        }
    };
    match r.emu.run_fast_until_pc(idle, frame_budget)? {
        RunOutcome::TrapHit { .. } => {}
        o => return Err(format!("boot: {o:?}").into()),
    }
    // Anchor the frame grid on a real VBlank edge.
    let mut prev = r.emu.ppu_ly();
    loop {
        r.emu.step()?;
        let ly = r.emu.ppu_ly();
        if ly == 144 && prev != 144 {
            break;
        }
        prev = ly;
    }
    r.anchor = r.clock() - 4;
    eprintln!("[boot] idle reached; frame grid anchored at M={}", r.m());

    // ---- Phase 1: idle + typing (30 fps = every other 60 Hz idle frame) ----
    run_idle(&mut r)?;
    for _ in 0..12 {
        run_idle(&mut r)?;
        run_idle(&mut r)?;
        r.capture_next()?;
    }
    let script = subword_typing_script(args.prompt.as_bytes(), &SUBWORD_KEY_BYTES)
        .ok_or("prompt not typable")?;
    let typing_kf_at = script.len() * 3 / 4;
    for (i, f) in script.iter().enumerate() {
        r.emu.set_joypad(*f);
        run_idle(&mut r)?;
        if i % 2 == 1 {
            let fb = r.capture_next()?;
            if i == typing_kf_at | 1 {
                write_png(&args.keyframes.join("keyframe_typing.png"), &fb, 4)?;
            }
        }
    }
    r.emu.set_joypad(JoypadFrame::default());
    for _ in 0..6 {
        run_idle(&mut r)?;
        run_idle(&mut r)?;
        r.capture_next()?;
    }
    eprintln!(
        "[typing] prompt {:?} entered with {} JOYP frames; video frames so far {}",
        args.prompt,
        script.len(),
        r.frames
    );

    // ---- Phase 2: START, BPE, drawer slide and prefill ----
    r.emu.set_joypad(JoypadFrame::pressed(Button::Start));
    r.emu.step()?;
    match r.emu.run_fast_until_pc(
        tokenize_done,
        CycleBudget::Clock(ClockCycles(FRAME_T * 600)),
    )? {
        RunOutcome::TrapHit { .. } => {}
        o => return Err(format!("tokenizer: {o:?}").into()),
    }
    r.emu.set_joypad(JoypadFrame::default());
    let start_m = r.m();
    eprintln!("[bpe] tokenize done at M={start_m}");
    let typing_frames = r.frames;
    r.arm();
    // Slide + console paint: every other native frame for ~0.6 s.
    for _ in 0..18 {
        r.capture_30fps()?;
    }
    let token_len = r.peek("subword_prompt_token_len")?;
    let mut warm_seen = 0usize;
    let mut tokens = 0usize;
    let mut prefill_kf = false;
    let mut gen_kf = false;
    let mut next = r.m() + args.prefill_interval_m;
    let mut last_event_m = r.m();
    'compute: loop {
        let interval = if tokens == 0 {
            args.prefill_interval_m
        } else {
            args.gen_interval_m
        };
        r.advance_to(next * T_PER_M)?;
        for (ev, now) in std::mem::take(&mut r.events) {
            match ev {
                Event::Warm => {
                    warm_seen += 1;
                    eprintln!(
                        "[prefill] warm boundary {warm_seen}/{token_len} at M={now} (+{:.3} s)",
                        (now - last_event_m) as f64 / M_PER_S
                    );
                    // Short beat: the tab ticks up, Tok cheers, the crystal flashes.
                    for _ in 0..4 {
                        r.capture_30fps()?;
                    }
                }
                Event::Token => {
                    tokens += 1;
                    eprintln!(
                        "[generate] token {tokens} at M={now} (+{:.3} s) phase={} beats={}",
                        (now - last_event_m) as f64 / M_PER_S,
                        r.peek("subword_ui_phase")?,
                        r.peek("subword_ui_beats")?
                    );
                    if std::env::var("ORACLE_DEBUG").is_ok() {
                        let mb = r.emu.peek(0xCC80)?;
                        let md = r.emu.peek(0xCC81)?;
                        let dg = r.emu.peek_range(0x9C6F, 3)?;
                        let fc = r.emu.peek(0xCC72)?;
                        eprintln!("   dbg mem_bar={mb} mem_dig={md} digits={dg:?} fc={fc}");
                    }
                    // Crisp 0.3 s landing beat: nine consecutive 30 fps frames.
                    for _ in 0..9 {
                        r.capture_30fps()?;
                    }
                }
                Event::Done => {
                    eprintln!("[done] generation done at M={now}");
                    break 'compute;
                }
            }
            last_event_m = now;
        }
        if r.m() >= next {
            let fb = r.capture_next()?;
            let routed = r.peek("subword_ui_tel_routed")?;
            if !prefill_kf && tokens == 0 && warm_seen >= 2 && routed >= 3 {
                write_png(&args.keyframes.join("keyframe_prefill.png"), &fb, 4)?;
                eprintln!("[keyframe] prefill at M={} routed={routed}", r.m());
                prefill_kf = true;
            }
            if !gen_kf && tokens >= 12 && routed >= 5 {
                write_png(&args.keyframes.join("keyframe_generating.png"), &fb, 4)?;
                eprintln!("[keyframe] generating at M={} routed={routed}", r.m());
                gen_kf = true;
            }
            next = r.m() + interval;
        }
        if tokens >= args.max_tokens {
            eprintln!("[stop] --max-tokens reached");
            break;
        }
    }
    r.disarm();
    let compute_frames = r.frames - typing_frames;

    // ---- Phase 4: THE END (frame clock, 30 fps) ----
    for i in 0..args.done_frames {
        run_idle(&mut r)?;
        run_idle(&mut r)?;
        let fb = r.capture_next()?;
        if i == args.done_frames * 2 / 3 {
            write_png(&args.keyframes.join("keyframe_done.png"), &fb, 4)?;
        }
    }
    eprintln!(
        "[video] {} frames ({:.2} s at 30 fps): typing {:.2} s, prefill+generation {:.2} s, THE END {:.2} s; ui_state={} phase={}",
        r.frames,
        r.frames as f64 / 30.0,
        typing_frames as f64 / 30.0,
        compute_frames as f64 / 30.0,
        (r.frames - typing_frames - compute_frames) as f64 / 30.0,
        r.peek("subword_ui_state")?,
        r.peek("subword_ui_phase")?
    );
    drop(r.ff.stdin.take());
    let status = r.ff.wait()?;
    if !status.success() {
        return Err(format!("ffmpeg failed: {status}").into());
    }
    Ok(())
}
