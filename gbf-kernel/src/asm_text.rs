//! Tiny text front end for [`ModelAsm`]: parses RGBDS-flavoured LR35902
//! mnemonics into the same typed [`Instr`] / label ops the builder DSL emits,
//! so long hand-written routines (the Pocket Oracle UI) stay reviewable.
//!
//! Supported syntax (one instruction per line, `;` comments):
//!
//! - `name:` global label; `.name:` local label, expanded to
//!   `<last global>.name` (references to `.name` expand the same way);
//! - registers `a b c d e h l`, pairs `bc de hl sp af`, `[hl]`, `[hl+]`,
//!   `[hl-]`, `[bc]`, `[de]`, `[c]` (`$FF00+C`), `[nn]` direct;
//! - numbers `123`, `$7F`, `0x7F`, `%1010`, optional leading `-`;
//! - `ld rr, label[+/-off]`, `jr/jp/call [cc,] label`, `jp hl`;
//! - `db b0, b1, ...` raw bytes and `dw label` resolved words.
//!
//! The parser panics on malformed input: every call site is a compile-time
//! constant string, exercised by the unit tests of each ROM builder.

use gbf_asm::isa::{
    AluSrc8, BitIndex, CbTarget, Cond, DirectAddr, HighDirectOffset, IncDec8Target, Instr, Reg8,
    Reg16Addr, Reg16Data, Reg16Stack, RstVector,
};

use crate::asm_impl_model::ModelAsm;

fn parse_num(tok: &str) -> Option<i64> {
    let t = tok.trim();
    let (neg, t) = match t.strip_prefix('-') {
        Some(rest) => (true, rest.trim()),
        None => (false, t),
    };
    let v = if let Some(h) = t.strip_prefix('$') {
        i64::from_str_radix(h, 16).ok()?
    } else if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()?
    } else if let Some(b) = t.strip_prefix('%') {
        i64::from_str_radix(b, 2).ok()?
    } else if t.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        t.parse::<i64>().ok()?
    } else {
        return None;
    };
    Some(if neg { -v } else { v })
}

fn imm8(tok: &str) -> u8 {
    let v = parse_num(tok).unwrap_or_else(|| panic!("asm_text: bad imm8 {tok:?}"));
    assert!(
        (-128..=255).contains(&v),
        "asm_text: imm8 out of range {tok:?}"
    );
    v as u8
}

fn imm16(tok: &str) -> u16 {
    let v = parse_num(tok).unwrap_or_else(|| panic!("asm_text: bad imm16 {tok:?}"));
    assert!(
        (-32768..=65535).contains(&v),
        "asm_text: imm16 out of range {tok:?}"
    );
    v as u16
}

fn reg8(tok: &str) -> Option<Reg8> {
    Some(match tok {
        "a" => Reg8::A,
        "b" => Reg8::B,
        "c" => Reg8::C,
        "d" => Reg8::D,
        "e" => Reg8::E,
        "h" => Reg8::H,
        "l" => Reg8::L,
        _ => return None,
    })
}

fn reg16(tok: &str) -> Option<Reg16Data> {
    Some(match tok {
        "bc" => Reg16Data::BC,
        "de" => Reg16Data::DE,
        "hl" => Reg16Data::HL,
        "sp" => Reg16Data::SP,
        _ => return None,
    })
}

fn cond(tok: &str) -> Option<Cond> {
    Some(match tok {
        "nz" => Cond::NZ,
        "z" => Cond::Z,
        "nc" => Cond::NC,
        "c" => Cond::C,
        _ => return None,
    })
}

/// Operand classification.
#[derive(Debug, Clone)]
enum Op {
    R(Reg8),
    RR(Reg16Data),
    Af,
    IndHl,
    IndHli,
    IndHld,
    IndBc,
    IndDe,
    IndC,
    Ind(u16),
    Imm(i64),
    Label(String, i32),
}

struct Parser {
    global: String,
}

impl Parser {
    fn qualify(&self, name: &str) -> String {
        if let Some(local) = name.strip_prefix('.') {
            format!("{}.{local}", self.global)
        } else {
            name.to_string()
        }
    }

    fn operand(&self, raw: &str) -> Op {
        let t = raw.trim();
        let lower = t.to_ascii_lowercase();
        if let Some(inner) = lower.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let inner = inner.replace(' ', "");
            return match inner.as_str() {
                "hl" => Op::IndHl,
                "hl+" | "hli" => Op::IndHli,
                "hl-" | "hld" => Op::IndHld,
                "bc" => Op::IndBc,
                "de" => Op::IndDe,
                "c" | "$ff00+c" | "0xff00+c" => Op::IndC,
                other => Op::Ind(imm16(other)),
            };
        }
        if let Some(r) = reg8(&lower) {
            return Op::R(r);
        }
        if let Some(rr) = reg16(&lower) {
            return Op::RR(rr);
        }
        if lower == "af" {
            return Op::Af;
        }
        if let Some(v) = parse_num(t) {
            return Op::Imm(v);
        }
        // label [+|- offset]
        let (name, off) = match t.find(['+', '-']) {
            Some(i) if i > 0 => {
                let off = parse_num(&t[i..].replace('+', "")).expect("label offset");
                (t[..i].trim(), off as i32)
            }
            _ => (t, 0),
        };
        Op::Label(self.qualify(name), off)
    }
}

fn alu_src(op: &Op) -> AluSrc8 {
    match op {
        Op::R(r) => AluSrc8::Reg(*r),
        Op::IndHl => AluSrc8::HlIndirect,
        Op::Imm(v) => AluSrc8::Imm(imm8(&v.to_string())),
        other => panic!("asm_text: bad ALU source {other:?}"),
    }
}

fn cb_target(op: &Op) -> CbTarget {
    match op {
        Op::R(r) => CbTarget::Reg(*r),
        Op::IndHl => CbTarget::HlIndirect,
        other => panic!("asm_text: bad CB target {other:?}"),
    }
}

fn direct(addr: u16) -> DirectAddr {
    DirectAddr::new(addr).unwrap_or_else(|| panic!("asm_text: direct address {addr:#06x}"))
}

fn split_operands(rest: &str) -> Vec<String> {
    if rest.trim().is_empty() {
        return Vec::new();
    }
    rest.split(',').map(|s| s.trim().to_string()).collect()
}

/// Assemble `src` into `asm`. See the module docs for the accepted syntax.
pub(crate) fn emit_text(asm: &mut ModelAsm, src: &str) {
    let mut p = Parser {
        global: asm.last_global_label().unwrap_or_default(),
    };
    for raw_line in src.lines() {
        let line = raw_line.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        // Labels (possibly followed by an instruction on the same line).
        let mut line = line;
        if let Some(colon) = line.find(':') {
            let head = &line[..colon];
            if !head.contains(' ') && !head.contains('[') && !head.contains(',') {
                let name = head.trim();
                if name.starts_with('.') {
                    asm.label(&p.qualify(name));
                } else {
                    p.global = name.to_string();
                    asm.set_last_global_label(name);
                    asm.label(name);
                }
                line = line[colon + 1..].trim();
                if line.is_empty() {
                    continue;
                }
            }
        }
        let (mn, rest) = match line.find(char::is_whitespace) {
            Some(i) => (&line[..i], &line[i..]),
            None => (line, ""),
        };
        let mn = mn.to_ascii_lowercase();
        let ops_raw = split_operands(rest);
        if mn == "db" {
            let bytes: Vec<u8> = ops_raw.iter().map(|t| imm8(t)).collect();
            asm.bytes(bytes);
            continue;
        }
        if mn == "dw" {
            for t in &ops_raw {
                match p.operand(t) {
                    Op::Imm(v) => asm.bytes(imm16(&v.to_string()).to_le_bytes().to_vec()),
                    Op::Label(name, 0) => asm.word_label(&name),
                    other => panic!("asm_text: bad dw operand {other:?}"),
                }
            }
            continue;
        }
        let ops: Vec<Op> = ops_raw.iter().map(|t| p.operand(t)).collect();
        emit_one(asm, &p, &mn, &ops_raw, &ops, raw_line);
    }
}

fn emit_one(asm: &mut ModelAsm, p: &Parser, mn: &str, raw: &[String], ops: &[Op], line: &str) {
    let bad = || -> ! { panic!("asm_text: cannot encode {line:?}") };
    let i = |asm: &mut ModelAsm, instr: Instr| asm.i(instr);
    match (mn, ops) {
        ("nop", []) => i(asm, Instr::Nop),
        ("halt", []) => i(asm, Instr::Halt),
        ("di", []) => i(asm, Instr::Di),
        ("ei", []) => i(asm, Instr::Ei),
        ("ccf", []) => i(asm, Instr::Ccf),
        ("scf", []) => i(asm, Instr::Scf),
        ("cpl", []) => i(asm, Instr::Cpl),
        ("daa", []) => i(asm, Instr::Daa),
        ("rla", []) => i(asm, Instr::Rla),
        ("rra", []) => i(asm, Instr::Rra),
        ("rlca", []) => i(asm, Instr::Rlca),
        ("rrca", []) => i(asm, Instr::Rrca),
        ("ret", []) => i(asm, Instr::Ret { cond: None }),
        ("reti", []) => i(asm, Instr::Reti),
        ("ret", [Op::R(Reg8::C)]) => i(
            asm,
            Instr::Ret {
                cond: Some(Cond::C),
            },
        ),
        ("ret", [_]) => {
            let c = cond(&raw[0].to_ascii_lowercase()).unwrap_or_else(|| bad());
            i(asm, Instr::Ret { cond: Some(c) });
        }
        ("rst", [Op::Imm(v)]) => {
            let vector = match *v {
                0x00 => RstVector::V00,
                0x08 => RstVector::V08,
                0x10 => RstVector::V10,
                0x18 => RstVector::V18,
                0x20 => RstVector::V20,
                0x28 => RstVector::V28,
                0x30 => RstVector::V30,
                0x38 => RstVector::V38,
                _ => bad(),
            };
            i(asm, Instr::Rst { vector });
        }
        ("jp", [Op::RR(Reg16Data::HL)]) | ("jp", [Op::IndHl]) => i(asm, Instr::JpHl),
        ("jr" | "jp" | "call", _) => {
            let (c, target) = match ops.len() {
                1 => (None, &ops[0]),
                2 => (
                    Some(cond(&raw[0].to_ascii_lowercase()).unwrap_or_else(|| bad())),
                    &ops[1],
                ),
                _ => bad(),
            };
            match target {
                Op::Label(name, 0) => match mn {
                    "jr" => asm.jr(c, name),
                    "jp" => asm.jp(c, name),
                    _ => asm.call_cond(c, name),
                },
                Op::Imm(v) => {
                    let addr = imm16(&v.to_string());
                    match mn {
                        "jp" => i(asm, Instr::JpAbs { cond: c, addr }),
                        "call" => i(asm, Instr::Call { cond: c, addr }),
                        _ => bad(),
                    }
                }
                // `c` parsed as a register when it is really the label "c"? never.
                _ => bad(),
            }
        }
        ("push" | "pop", [op]) => {
            let rr = match op {
                Op::RR(Reg16Data::BC) => Reg16Stack::BC,
                Op::RR(Reg16Data::DE) => Reg16Stack::DE,
                Op::RR(Reg16Data::HL) => Reg16Stack::HL,
                Op::Af => Reg16Stack::AF,
                _ => bad(),
            };
            if mn == "push" {
                i(asm, Instr::Push { src: rr });
            } else {
                i(asm, Instr::Pop { dst: rr });
            }
        }
        ("inc" | "dec", [Op::RR(rr)]) => {
            if mn == "inc" {
                i(asm, Instr::Inc16 { dst: *rr });
            } else {
                i(asm, Instr::Dec16 { dst: *rr });
            }
        }
        ("inc" | "dec", [op]) => {
            let dst = match op {
                Op::R(r) => IncDec8Target::Reg(*r),
                Op::IndHl => IncDec8Target::HlIndirect,
                _ => bad(),
            };
            if mn == "inc" {
                i(asm, Instr::Inc8 { dst });
            } else {
                i(asm, Instr::Dec8 { dst });
            }
        }
        ("add", [Op::RR(Reg16Data::HL), Op::RR(rr)]) => i(asm, Instr::AddHl { src: *rr }),
        ("add", [Op::RR(Reg16Data::SP), Op::Imm(v)]) => i(asm, Instr::AddSp { off: *v as i8 }),
        ("add" | "adc" | "sub" | "sbc" | "and" | "or" | "xor" | "cp", _) => {
            // Accept both `add a, x` and `add x`.
            let src = match ops {
                [Op::R(Reg8::A), s] => s,
                [s] => s,
                _ => bad(),
            };
            let src = alu_src(src);
            let instr = match mn {
                "add" => Instr::AddA { src },
                "adc" => Instr::AdcA { src },
                "sub" => Instr::SubA { src },
                "sbc" => Instr::SbcA { src },
                "and" => Instr::AndA { src },
                "or" => Instr::OrA { src },
                "xor" => Instr::XorA { src },
                _ => Instr::CpA { src },
            };
            i(asm, instr);
        }
        ("rlc" | "rrc" | "rl" | "rr" | "sla" | "sra" | "srl" | "swap", [t]) => {
            let target = cb_target(t);
            i(
                asm,
                match mn {
                    "rlc" => Instr::Rlc { target },
                    "rrc" => Instr::Rrc { target },
                    "rl" => Instr::Rl { target },
                    "rr" => Instr::Rr { target },
                    "sla" => Instr::Sla { target },
                    "sra" => Instr::Sra { target },
                    "srl" => Instr::Srl { target },
                    _ => Instr::Swap { target },
                },
            );
        }
        ("bit" | "res" | "set", [Op::Imm(b), t]) => {
            let bit = BitIndex::new(*b as u8).unwrap_or_else(|| bad());
            let target = cb_target(t);
            i(
                asm,
                match mn {
                    "bit" => Instr::Bit { bit, target },
                    "res" => Instr::Res { bit, target },
                    _ => Instr::Set { bit, target },
                },
            );
        }
        ("ldh", [Op::R(Reg8::A), Op::Ind(addr)]) => i(
            asm,
            Instr::LdAFromHighDirect {
                offset: HighDirectOffset::new(high(*addr)),
            },
        ),
        ("ldh", [Op::Ind(addr), Op::R(Reg8::A)]) => i(
            asm,
            Instr::LdHighDirectFromA {
                offset: HighDirectOffset::new(high(*addr)),
            },
        ),
        ("ld", [dst, src]) => emit_ld(asm, p, dst, src, line),
        _ => bad(),
    }
}

fn high(addr: u16) -> u8 {
    if addr >= 0xFF00 {
        (addr & 0xFF) as u8
    } else {
        assert!(addr <= 0xFF, "asm_text: ldh offset {addr:#x}");
        addr as u8
    }
}

fn emit_ld(asm: &mut ModelAsm, _p: &Parser, dst: &Op, src: &Op, line: &str) {
    let bad = || -> ! { panic!("asm_text: cannot encode ld {line:?}") };
    let instr = match (dst, src) {
        (Op::R(d), Op::R(s)) => Instr::Ld8Reg { dst: *d, src: *s },
        (Op::R(d), Op::Imm(v)) => Instr::Ld8RegFromImm {
            dst: *d,
            imm: imm8(&v.to_string()),
        },
        (Op::R(d), Op::IndHl) => Instr::Ld8RegFromHl { dst: *d },
        (Op::IndHl, Op::R(s)) => Instr::Ld8HlFromReg { src: *s },
        (Op::IndHl, Op::Imm(v)) => Instr::Ld8HlFromImm {
            imm: imm8(&v.to_string()),
        },
        (Op::R(Reg8::A), Op::IndHli) => Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hli,
        },
        (Op::R(Reg8::A), Op::IndHld) => Instr::LdAFromReg16Addr {
            src: Reg16Addr::Hld,
        },
        (Op::R(Reg8::A), Op::IndBc) => Instr::LdAFromReg16Addr { src: Reg16Addr::BC },
        (Op::R(Reg8::A), Op::IndDe) => Instr::LdAFromReg16Addr { src: Reg16Addr::DE },
        (Op::IndHli, Op::R(Reg8::A)) => Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hli,
        },
        (Op::IndHld, Op::R(Reg8::A)) => Instr::LdReg16AddrFromA {
            dst: Reg16Addr::Hld,
        },
        (Op::IndBc, Op::R(Reg8::A)) => Instr::LdReg16AddrFromA { dst: Reg16Addr::BC },
        (Op::IndDe, Op::R(Reg8::A)) => Instr::LdReg16AddrFromA { dst: Reg16Addr::DE },
        (Op::R(Reg8::A), Op::IndC) => Instr::LdAFromHighC,
        (Op::IndC, Op::R(Reg8::A)) => Instr::LdHighCFromA,
        (Op::R(Reg8::A), Op::Ind(addr)) => {
            if *addr >= 0xFF00 {
                Instr::LdAFromHighDirect {
                    offset: HighDirectOffset::new((*addr & 0xFF) as u8),
                }
            } else {
                Instr::LdAFromDirect {
                    addr: direct(*addr),
                }
            }
        }
        (Op::Ind(addr), Op::R(Reg8::A)) => {
            if *addr >= 0xFF00 {
                Instr::LdHighDirectFromA {
                    offset: HighDirectOffset::new((*addr & 0xFF) as u8),
                }
            } else {
                Instr::LdDirectFromA {
                    addr: direct(*addr),
                }
            }
        }
        (Op::Ind(addr), Op::RR(Reg16Data::SP)) => Instr::LdDirectFromSp { addr: *addr },
        (Op::RR(Reg16Data::SP), Op::RR(Reg16Data::HL)) => Instr::LdSpFromHl,
        (Op::RR(d), Op::Imm(v)) => Instr::Ld16Imm {
            dst: *d,
            imm: imm16(&v.to_string()),
        },
        (Op::RR(d), Op::Label(name, off)) => {
            asm.ld16_label(*d, name, *off);
            return;
        }
        _ => bad(),
    };
    asm.i(instr);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assemble(src: &str) -> Vec<u8> {
        let mut asm = ModelAsm::new(0x0150);
        emit_text(&mut asm, src);
        asm.finish().expect("assembles").0
    }

    #[test]
    fn encodes_common_forms() {
        let bytes = assemble(
            "start:\n ld a,[hl+]\n ld [de],a\n inc e\n ldh a,[$44]\n cp 144\n jr c,.x\n \
             .x: ld hl,start+1\n push af\n pop bc\n call nz,start\n ret z\n bit 2,a\n \
             ld [$c000],a\n ld a,[$ff0f]\n db 1,2,$ff\n",
        );
        assert_eq!(
            bytes,
            vec![
                0x2A, 0x12, 0x1C, 0xF0, 0x44, 0xFE, 144, 0x38, 0x00, 0x21, 0x51, 0x01, 0xF5, 0xC1,
                0xC4, 0x50, 0x01, 0xC8, 0xCB, 0x57, 0xEA, 0x00, 0xC0, 0xF0, 0x0F, 1, 2, 0xFF,
            ]
        );
    }
}
