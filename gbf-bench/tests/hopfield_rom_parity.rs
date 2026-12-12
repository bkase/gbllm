//! LR35902 split-head binary-key Hopfield memory: bit-exact emulator parity
//! against `IntStateLoweredModel::step` (lr35902_hopfield_spec.md, Wave 2).
//!
//! Every gate here runs the real cartridge in `gbf-emu` and compares, token by
//! token, with the host integer reference carrying the same recurrent state
//! and `HopfieldRingState`:
//! - all i24 logits / u16 argmax, final residual, recurrent state;
//! - ring metadata, last write's key bits / value codes, last read's query
//!   bits and retrieved `r_i8`;
//! - every live SRAM ring slot (keys + values) read through the MBC5 bus;
//! - `RAMB = 0` and the `$A000..$A0FF` harness canary after every token.

use gbf_bench::one_token::DMG_M_CYCLES_PER_SECOND;
use gbf_bench::subword_demo::{subword_font_tiles, subword_typing_script};
use gbf_data::bpe::BpeModel;
use gbf_emu::{
    BootMode, ClockCycles, CycleBudget, DeterminismPolicy, Emulator, JoypadFrame, RunOutcome,
    TraceDropPolicy,
};
use gbf_kernel::asm_impl_shell::{
    PromptExperiment, PromptTable, SUBWORD_KEY_BYTES, build_state_subword_shell_rom,
};
use gbf_kernel::asm_impl_state::{
    PagedHeadStorage, S_ARGMAX_ADDR, S_INPUT_ADDR, S_INPUT_HI_ADDR, S_RNG_ADDR, S_SAMPLED_ADDR,
    S_SAMPLED_HI_ADDR, SRAM_FULL_LOGITS_BASE, StateMultiTokenRom, WeightLowering,
    build_state_multi_token_rom_lowered,
    build_state_multi_token_sampling_rom_with_paged_head_storage,
};
use gbf_kernel::decode::{SamplerConfig, XorShift16, sample_topk_from_candidates_trace};
use gbf_kernel::state_model_ref::{
    HopfieldGeometry, HopfieldRingState, IntStateLoweredModel, LogitPaging, StateCheckpoint,
    StateTopology, synthetic_hopfield_checkpoint, synthetic_ternary_norm_moe_state_checkpoint,
};

const CANARY_BASE: u16 = 0xA000;

fn emu_for(rom: &[u8]) -> Emulator {
    Emulator::builder()
        .boot_mode(BootMode::PostBootDmg)
        .policy(DeterminismPolicy::default())
        .trace_drop_policy(TraceDropPolicy::DropOldest)
        .load_rom(rom)
        .expect("load ROM")
}

fn budget() -> CycleBudget {
    CycleBudget::Clock(ClockCycles(40_000_000_000))
}

fn run_to(emu: &mut Emulator, pc: u16) {
    emu.step().expect("step");
    match emu.run_fast_until_pc(pc, budget()) {
        Ok(RunOutcome::TrapHit { .. }) => {}
        other => panic!("did not reach {pc:#06x}: {other:?}"),
    }
}

/// Read cartridge RAM bank `bank` through the real MBC5 bus, then restore
/// RAMB = 0 (the cartridge's own public postcondition).
fn sram_read(emu: &mut Emulator, bank: u8, addr: u16, len: usize) -> Vec<u8> {
    emu.bus_write(0x4000, bank).expect("RAMB");
    let out = (0..len)
        .map(|i| emu.bus_read(addr + i as u16).expect("SRAM read"))
        .collect();
    emu.bus_write(0x4000, 0).expect("RAMB 0");
    out
}

fn sram_fill(emu: &mut Emulator, bank: u8, f: impl Fn(u16) -> u8) {
    emu.bus_write(0x4000, bank).expect("RAMB");
    for addr in 0xA000u16..=0xBFFF {
        emu.bus_write(addr, f(addr)).expect("SRAM poison");
    }
    emu.bus_write(0x4000, 0).expect("RAMB 0");
}

fn slot_key_addr(slot: usize) -> (u8, u16) {
    (1 + (slot >> 6) as u8, 0xA000 + 32 * (slot as u16 & 63))
}

fn slot_val_addr(slot: usize) -> (u8, u16) {
    (1 + (slot >> 6) as u8, 0xA800 + 64 * (slot as u16 & 63))
}

fn i24_bytes(v: &[i32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| x.to_le_bytes()[..3].to_vec())
        .collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn as_u8(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&b| b as u8).collect()
}

fn check_ring(emu: &mut Emulator, ring: &HopfieldRingState, all_slots: bool, last_slot: usize) {
    let slots: Vec<usize> = if all_slots {
        (0..ring.valid_len)
            .map(|age| ring.slot_for_age(age))
            .collect()
    } else {
        vec![last_slot]
    };
    for s in slots {
        let (kb, ka) = slot_key_addr(s);
        let (vb, va) = slot_val_addr(s);
        assert_eq!(
            sram_read(emu, kb, ka, ring.key_bytes()),
            ring.slot_key(s),
            "SRAM key slot {s}"
        );
        assert_eq!(
            sram_read(emu, vb, va, ring.val_dim()),
            as_u8(ring.slot_value(s)),
            "SRAM value slot {s}"
        );
    }
}

/// Small 5-block ternary-norm MoE (SinglePage vocab, argmax feedback) with a
/// Hopfield memory writing after block 2 and reading after blocks 2 and 4.
fn small_hopfield_model(geometry: HopfieldGeometry, seed: u64) -> IntStateLoweredModel {
    let topo = StateTopology {
        d_model: 48,
        d_ff: 96,
        n_blocks: 5,
        state_slots: 48,
        vocab: 64,
        n_experts: 4,
        logit_paging: LogitPaging::SinglePage,
    };
    let base = synthetic_ternary_norm_moe_state_checkpoint(topo, seed);
    let h = synthetic_hopfield_checkpoint(topo.d_model, geometry, 2, &[2, 4], seed ^ 0x5eed);
    let ck: StateCheckpoint = base.with_hopfield(h).expect("hopfield attaches");
    IntStateLoweredModel::lower(&ck).expect("lowers")
}

/// Run `n_tokens` argmax-feedback tokens on device and on host, asserting
/// bit-exact parity at every token boundary. Returns per-token M-cycles.
fn run_multi_token_parity(
    lowered: &IntStateLoweredModel,
    rom: &StateMultiTokenRom,
    seed_id: u8,
    full_ring_every: usize,
) -> Vec<u64> {
    let t = lowered.topology;
    let l = &rom.layout;
    let hw = l.hopfield.expect("Hopfield WRAM");
    assert_eq!(
        (rom.rom[0x0147], rom.rom[0x0148] <= 0x08, rom.rom[0x0149]),
        (0x1A, true, 0x03),
        "Hopfield ROM declares MBC5+RAM with 32 KiB SRAM"
    );
    let mut emu = emu_for(&rom.rom);
    run_to(&mut emu, rom.token_start_pc);
    emu.poke(S_INPUT_ADDR, seed_id).expect("seed id");
    // Poison every SRAM bank differently; plant the harness canary.
    for bank in 1..4u8 {
        sram_fill(&mut emu, bank, |a| {
            (a as u8) ^ (a >> 8) as u8 ^ (0x3C * bank)
        });
    }
    let canary: Vec<u8> = (0..256u16)
        .map(|i| 0xC3 ^ (i as u8).wrapping_mul(37))
        .collect();
    for (i, &b) in canary.iter().enumerate() {
        emu.poke(CANARY_BASE + i as u16, b).expect("canary");
    }

    let mut st = lowered.zero_state();
    let mut ring = lowered.new_hopfield_state().expect("hopfield model");
    let mut prev = usize::from(seed_id);
    let mut cycles = Vec::with_capacity(usize::from(rom.n_tokens));
    for tok in 0..usize::from(rom.n_tokens) {
        let trace = lowered.step(prev, &mut st, Some(&mut ring));
        let start = emu.m_cycle_count_floor().0;
        if tok + 1 == usize::from(rom.n_tokens) {
            run_to(&mut emu, rom.token_end_pc);
        } else {
            run_to(&mut emu, rom.token_boundary_pc);
        }
        cycles.push(emu.m_cycle_count_floor().0 - start);
        let ht = trace.hopfield.as_ref().expect("hopfield trace");
        let w = ht.write.as_ref().expect("write");
        let ctx = format!("token {tok} (prev {prev})");

        assert_eq!(
            emu.peek_range(l.logits, 3 * t.vocab).expect("logits"),
            i24_bytes(&trace.logits),
            "{ctx}: i24 logits"
        );
        assert_eq!(
            usize::from(emu.peek(S_ARGMAX_ADDR).expect("argmax")),
            trace.argmax_full,
            "{ctx}: argmax"
        );
        assert_eq!(
            emu.peek_range(l.x, 3 * t.d_model).expect("x"),
            i24_bytes(trace.block_residuals.last().expect("blocks")),
            "{ctx}: final residual"
        );
        if let Some(xdump) = l.xdump {
            for (b, xr) in trace.block_residuals.iter().enumerate() {
                assert_eq!(
                    emu.peek_range(xdump + (3 * t.d_model * b) as u16, 3 * t.d_model)
                        .expect("xdump"),
                    i24_bytes(xr),
                    "{ctx}: residual after block {b}"
                );
            }
        }
        assert_eq!(
            emu.peek_range(l.state, 4 * t.state_slots).expect("state"),
            i32_bytes(&st),
            "{ctx}: recurrent state"
        );
        assert_eq!(
            (
                usize::from(emu.peek(hw.ring_head).expect("head")),
                usize::from(emu.peek(hw.valid_len).expect("len"))
            ),
            (ring.head, ring.valid_len),
            "{ctx}: ring metadata"
        );
        assert_eq!(
            emu.peek_range(hw.k_bits, ring.key_bytes()).expect("k"),
            w.k_bits,
            "{ctx}: key bits"
        );
        let last_read = ht.reads.last().expect("reads");
        assert_eq!(
            emu.peek_range(hw.q_bits, ring.key_bytes()).expect("q"),
            last_read.q_bits,
            "{ctx}: last query bits"
        );
        assert_eq!(
            emu.peek_range(hw.vr, ring.val_dim()).expect("r"),
            as_u8(&last_read.retrieval.r_i8),
            "{ctx}: last retrieval r_i8"
        );
        let full = full_ring_every > 0
            && (tok % full_ring_every == 0 || tok + 1 == usize::from(rom.n_tokens));
        check_ring(&mut emu, &ring, full, w.slot);
        assert_eq!(
            emu.peek_range(CANARY_BASE, 256).expect("canary"),
            canary,
            "{ctx}: $A000..$A0FF canary"
        );
        prev = trace.argmax_full;
    }
    cycles
}

#[test]
fn hopfield_multi_token_l128_wraps_crosses_sram_banks_and_is_bit_exact() {
    // L = 128: slots 63/64 cross SRAM bank 1 -> 2, and 140 tokens wrap 127 -> 0.
    let g = HopfieldGeometry {
        cache_len: 128,
        key_bits: 64,
        val_dim: 16,
        n_heads: 4,
        lut_units: 32,
    };
    let lowered = small_hopfield_model(g, 0x40F1);
    let rom = build_state_multi_token_rom_lowered(&lowered, 140, WeightLowering::TmacPacked)
        .expect("Hopfield multi-token ROM builds");
    let cycles = run_multi_token_parity(&lowered, &rom, 7, 16);
    eprintln!(
        "Hopfield d48 L128: first token {} M, token 139 (full ring) {} M",
        cycles[0], cycles[139]
    );
}

#[test]
fn hopfield_multi_token_odd_geometry_short_ring_is_bit_exact() {
    // Non-power-of-two ring (L = 5) wraps every 5 tokens; 2 heads x 3 key bytes,
    // 8 value dims (d_vh = 4), lut_units 4 makes many weights tiny/zero.
    let g = HopfieldGeometry {
        cache_len: 5,
        key_bits: 48,
        val_dim: 8,
        n_heads: 2,
        lut_units: 4,
    };
    let lowered = small_hopfield_model(g, 0x0DD5);
    let rom = build_state_multi_token_rom_lowered(&lowered, 24, WeightLowering::TmacPacked)
        .expect("Hopfield multi-token ROM builds");
    run_multi_token_parity(&lowered, &rom, 33, 1);
}

#[test]
fn hopfield_identical_keys_all_weights_255_extreme_den_and_negative_accs_are_bit_exact() {
    // W_k = 0 makes every key all-ones; score multipliers and biases are zero,
    // so every live slot scores equal: every weight is EXP[0] = 255 and a full
    // L = 128 ring reaches den = 32640 with |acc| up to 127 * 32640 (both
    // signs), exercising the extreme division and exact floor on negatives.
    let g = HopfieldGeometry {
        cache_len: 128,
        key_bits: 32,
        val_dim: 16,
        n_heads: 2,
        lut_units: 32,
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
    let base = synthetic_ternary_norm_moe_state_checkpoint(topo, 0xE0E0);
    let mut h = synthetic_hopfield_checkpoint(topo.d_model, g, 2, &[2, 4], 0x1D);
    // Mix half-step rounding with wide Q8.8 multipliers and saturation.
    // The usual synthetic fixture only generates scales in 16..=79.
    let weights = (0..g.val_dim)
        .flat_map(|row| h.w_v.row(row).iter().copied())
        .collect();
    h.w_v = gbf_kernel::model_ref::TernaryLayer::new(
        g.val_dim,
        topo.d_model,
        weights,
        vec![
            1, 127, 128, 129, 254, 255, 256, 257, 383, 511, 512, 513, 1023, 32767, 32768, 65535,
        ],
    )
    .expect("mixed projection scales");
    h.w_k.iter_mut().for_each(|w| *w = 0);
    for r in &mut h.readers {
        r.score_mult_u8.iter_mut().for_each(|m| *m = 0);
        r.recency_bias_i8.iter_mut().for_each(|b| *b = 0);
    }
    let lowered =
        IntStateLoweredModel::lower(&base.with_hopfield(h).expect("attaches")).expect("lowers");
    let rom = build_state_multi_token_rom_lowered(&lowered, 132, WeightLowering::TmacPacked)
        .expect("Hopfield multi-token ROM builds");
    run_multi_token_parity(&lowered, &rom, 9, 32);
    // Host-side witness that the extreme regime was reached.
    let mut st = lowered.zero_state();
    let mut ring = lowered.new_hopfield_state().expect("ring");
    let mut prev = 9usize;
    let mut saw_full_den = false;
    let mut saw_negative_r = false;
    for _ in 0..132 {
        let tr = lowered.step(prev, &mut st, Some(&mut ring));
        for rd in &tr.hopfield.as_ref().expect("trace").reads {
            saw_full_den |= rd.retrieval.den.iter().all(|&d| d == 255 * 128);
            saw_negative_r |= rd.retrieval.r_i8.iter().any(|&r| r < 0);
        }
        prev = tr.argmax_full;
    }
    assert!(saw_full_den, "full ring must reach den = 32640");
    assert!(saw_negative_r, "negative retrieved means must occur");
}

// ---------------------------------------------------------------------------
// Champion shape: E27 x 5 blocks, d192, V1024, L128 split-head memory
// ---------------------------------------------------------------------------

fn champion_model(seed: u64) -> IntStateLoweredModel {
    let topo = StateTopology {
        n_experts: 27,
        n_blocks: 5,
        ..StateTopology::D192_MOE
    };
    let base = synthetic_ternary_norm_moe_state_checkpoint(topo, seed);
    let h =
        synthetic_hopfield_checkpoint(topo.d_model, HopfieldGeometry::CHAMPION, 2, &[2, 4], seed);
    IntStateLoweredModel::lower(&base.with_hopfield(h).expect("attaches")).expect("lowers")
}

fn host_pick(
    trace: &gbf_kernel::state_model_ref::IntStateForwardTrace,
    cfg: &SamplerConfig,
    rng: &mut XorShift16,
) -> usize {
    let cands: Vec<(i32, usize)> = trace
        .topk_heap
        .iter()
        .take(usize::from(cfg.k()))
        .map(|e| (e.logit, e.id))
        .collect();
    sample_topk_from_candidates_trace(&cands, cfg.scale_q16(), rng).picked
}

#[test]
fn hopfield_champion_e27x5_sampling_rom_full_logit_state_and_ring_parity() {
    let lowered = champion_model(0xC4A3);
    let t = lowered.topology;
    let cfg =
        SamplerConfig::from_temperature(4, lowered.logit_dequant_step(), 0.6).expect("sampler");
    let n_tokens = 4u16;
    let rom = build_state_multi_token_sampling_rom_with_paged_head_storage(
        &lowered,
        n_tokens,
        &cfg,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("Champion E27x5 + Hopfield sampling ROM builds");
    assert!(rom.bank_count <= 512, "banks = {}", rom.bank_count);
    assert_eq!((rom.rom[0x0147], rom.rom[0x0149]), (0x1A, 0x03));
    let l = &rom.layout;
    let hw = l.hopfield.expect("Hopfield WRAM");

    let seed_rng = 0xBEEFu16;
    let seed_id = 300u16; // > 255: wide embedding row
    let mut emu = emu_for(&rom.rom);
    run_to(&mut emu, rom.token_start_pc);
    emu.poke(S_INPUT_ADDR, seed_id as u8).expect("id lo");
    emu.poke(S_INPUT_HI_ADDR, (seed_id >> 8) as u8)
        .expect("id hi");
    emu.poke(S_RNG_ADDR, seed_rng as u8).expect("rng lo");
    emu.poke(S_RNG_ADDR + 1, (seed_rng >> 8) as u8)
        .expect("rng hi");
    for bank in 1..4u8 {
        sram_fill(&mut emu, bank, |a| 0x96 ^ (a as u8).wrapping_mul(bank));
    }

    let mut st = lowered.zero_state();
    let mut ring = lowered.new_hopfield_state().expect("ring");
    let mut rng = XorShift16::new(seed_rng);
    let mut prev = usize::from(seed_id);
    for tok in 0..usize::from(n_tokens) {
        let trace = lowered.step(prev, &mut st, Some(&mut ring));
        let pick = host_pick(&trace, &cfg, &mut rng);
        let start = emu.m_cycle_count_floor().0;
        let last = tok + 1 == usize::from(n_tokens);
        run_to(
            &mut emu,
            if last {
                rom.token_end_pc
            } else {
                rom.token_boundary_pc
            },
        );
        let m = emu.m_cycle_count_floor().0 - start;
        eprintln!(
            "Champion E27x5+Hopfield token {tok}: {m} M-cycles ({:.3} s/tok), valid_len {}",
            m as f64 / DMG_M_CYCLES_PER_SECOND as f64,
            ring.valid_len
        );
        // Fixed checkpoint and RNG. Before the word square, Hopfield and
        // SRAM scan optimizations these steps took 9.06–9.23 million M-cycles.
        assert!(m < 8_600_000, "Champion token {tok} took {m} M-cycles");
        let ctx = format!("champion token {tok}");
        let logits: Vec<i32> = trace.logit_pages.iter().flatten().copied().collect();
        assert_eq!(
            emu.peek_range(SRAM_FULL_LOGITS_BASE, 3 * t.vocab)
                .expect("logits"),
            i24_bytes(&logits),
            "{ctx}: all 1024 i24 logits"
        );
        assert_eq!(
            emu.peek_range(l.state, 4 * t.state_slots).expect("state"),
            i32_bytes(&st),
            "{ctx}: recurrent state"
        );
        assert_eq!(
            emu.peek_range(l.x, 3 * t.d_model).expect("x"),
            i24_bytes(trace.block_residuals.last().expect("x")),
            "{ctx}: final residual"
        );
        assert_eq!(
            (
                usize::from(emu.peek(hw.ring_head).expect("head")),
                usize::from(emu.peek(hw.valid_len).expect("len"))
            ),
            (ring.head, ring.valid_len),
            "{ctx}: ring metadata"
        );
        let ht = trace.hopfield.as_ref().expect("trace");
        assert_eq!(
            emu.peek_range(hw.vr, ring.val_dim()).expect("r"),
            as_u8(&ht.reads.last().expect("read").retrieval.r_i8),
            "{ctx}: r_i8"
        );
        check_ring(&mut emu, &ring, true, 0);
        let sampled = u16::from_le_bytes([
            emu.peek(S_SAMPLED_ADDR).expect("lo"),
            emu.peek(S_SAMPLED_HI_ADDR).expect("hi"),
        ]);
        assert_eq!(usize::from(sampled), pick, "{ctx}: sampled id");
        prev = pick;
    }
}

fn synthetic_bpe(vocab: usize) -> (BpeModel, Vec<Vec<u8>>, Vec<(u16, u16)>) {
    let mut merges = Vec::with_capacity(vocab - 256);
    let mut id_bytes: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
    let mut hex = serde_json::Map::with_capacity(vocab);
    for b in 0..=u8::MAX {
        hex.insert(b.to_string(), serde_json::json!(format!("{b:02x}")));
    }
    for rank in 0..(vocab - 256) {
        // Exercise the last and first 75-byte records on either side of
        // a bank boundary (218 rows/bank), and the final vocabulary id.
        let (a, b) = match 256 + rank {
            435 => (88, 65),  // XA
            436 => (88, 66),  // XB
            1023 => (88, 67), // XC
            _ => ((rank / 256) as u16, (rank % 256) as u16),
        };
        merges.push((a, b));
        id_bytes.push(vec![a as u8, b as u8]);
        hex.insert(
            (256 + rank).to_string(),
            serde_json::json!(format!("{:02x}{:02x}", a as u8, b as u8)),
        );
    }
    let doc = serde_json::json!({
        "format": "gbllm_bpe.v2",
        "base_vocab": 256,
        "vocab_size": vocab,
        "merges": merges,
        "id_bytes_hex": hex,
    });
    let bpe = BpeModel::from_json(&doc.to_string()).expect("bpe");
    (bpe, id_bytes, merges)
}

#[test]
fn hopfield_champion_e27x5_typed_shell_prefill_and_generation_match_host() {
    check_shell_prefill(None);
}

#[test]
fn experimental_prompt_table_preserves_state_and_writes_expected_slots() {
    for tail in [0, 1, 2] {
        check_shell_prefill(Some(PromptExperiment::ColdTail(tail)));
    }
}

#[test]
fn distilled_prompt_writes_check_shape_and_match_every_live_slot() {
    let mut rows = vec![0u8; 1024 * 72];
    assert!(PromptTable::decode(&rows[..rows.len() - 1]).is_err());
    rows[24] = 128;
    assert!(PromptTable::decode(&rows).is_err());
    for (id, row) in rows.chunks_exact_mut(72).enumerate() {
        row[..24].fill(id as u8);
        row[24..].fill((id % 127 + 1) as u8);
        row[25] = 129;
    }
    check_shell_prefill(Some(PromptExperiment::Distilled(
        PromptTable::decode(&rows).unwrap(),
    )));
}

fn check_shell_prefill(experiment: Option<PromptExperiment>) {
    let tail = experiment.as_ref().map(PromptExperiment::tail);
    let lowered = champion_model(0x5EE1);
    let cfg =
        SamplerConfig::from_temperature(4, lowered.logit_dequant_step(), 0.6).expect("sampler");
    let (bpe, id_bytes, merges) = synthetic_bpe(lowered.topology.vocab);
    let n_gen = 3u8;
    let rom = if tail.is_none() {
        build_state_subword_shell_rom(
            &lowered,
            &cfg,
            n_gen,
            &subword_font_tiles(),
            &id_bytes,
            &merges,
        )
    } else {
        gbf_kernel::asm_impl_shell::build_state_subword_shell_rom_with_prompt_experiment(
            &lowered,
            &cfg,
            n_gen,
            &subword_font_tiles(),
            &id_bytes,
            &merges,
            gbf_kernel::asm_impl_shell::SUBWORD_SHELL_DEFAULT_RNG_SEED,
            experiment,
        )
    }
    .expect("Champion interactive shell ROM builds");
    assert_eq!(rom.prompt_experiment.as_ref().map(|mode| mode.tail()), tail);
    eprintln!(
        "Champion shell: {} banks, {} / {} generated head tiles, Hopfield bank {:?}, driver {} B",
        rom.bank_count,
        rom.generated_head_tiles,
        rom.head_tiles,
        rom.hopfield_bank,
        rom.driver_bytes
    );
    assert!(rom.bank_count <= 512, "banks = {}", rom.bank_count);
    assert_eq!(rom.head_tiles, 6);
    assert_eq!(rom.generated_head_tiles, 6, "all six head tiles generated");
    assert_eq!(rom.rom.len(), 8 << 20, "8 MiB image");
    assert_eq!((rom.rom[0x0147], rom.rom[0x0149]), (0x1A, 0x03));
    let hw = rom.layout.hopfield.expect("Hopfield WRAM");

    // Keep the same cartridge running across prompts. Only the sampler's
    // RNG should carry over when START returns to the keyboard.
    let mut emu = emu_for(&rom.rom);
    match emu.run_fast_until_pc(rom.idle_pc, budget()) {
        Ok(RunOutcome::TrapHit { .. }) => {}
        other => panic!("boot: {other:?}"),
    }
    for bank in 1..4u8 {
        sram_fill(&mut emu, bank, |a| 0x5A ^ (a >> 3) as u8 ^ bank);
    }
    let mut rng = XorShift16::new(rom.rng_seed);
    for (prompt, first) in [
        ("ABCDE", 65),
        ("XAZ", 435),
        ("XBZ", 436),
        ("XCZ", 1023),
        ("Q", 81),
    ] {
        let prompt_ids = bpe.encode(prompt);
        assert_eq!(prompt_ids[0], first);
        // Host: prefill every prompt id with the full step (independent oracle
        // for the device's shortened prefix path), then sample/feed back.
        let mut st = lowered.zero_state();
        let mut ring = lowered.new_hopfield_state().expect("ring");
        let rng_before = rng.state();
        let mut trace = None;
        let lookup = |i| tail.is_some_and(|n| prompt_ids.len() - i - 1 > usize::from(n));
        for (i, &id) in prompt_ids.iter().enumerate() {
            if lookup(i) {
                gbf_bench::subword_demo::experimental_prompt_step(
                    &lowered,
                    id.into(),
                    &mut st,
                    &mut ring,
                    rom.prompt_experiment.as_ref().unwrap(),
                );
            } else {
                trace = Some(lowered.step(usize::from(id), &mut st, Some(&mut ring)));
            }
        }
        let mut trace = trace.expect("prompt");
        let mut host_seq = Vec::new();
        for g in 0..n_gen {
            let pick = host_pick(&trace, &cfg, &mut rng);
            host_seq.push(pick as u16);
            if g + 1 < n_gen {
                trace = lowered.step(pick, &mut st, Some(&mut ring));
            }
        }
        let script = subword_typing_script(prompt.as_bytes(), &SUBWORD_KEY_BYTES).expect("script");
        for frame in &script {
            emu.set_joypad(*frame);
            run_to(&mut emu, rom.idle_pc);
        }
        emu.set_joypad(JoypadFrame::pressed(gbf_hw::joypad::Button::Start));
        run_to(&mut emu, rom.tokenize_done_pc);
        emu.set_joypad(JoypadFrame::default());
        let n_ids = usize::from(emu.peek(rom.prompt_token_len_addr).expect("len"));
        let dev_ids: Vec<u16> = emu
            .peek_range(rom.prompt_ids_addr, 2 * n_ids)
            .expect("ids")
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(dev_ids, prompt_ids, "on-device BPE");
        let mut warm_state = lowered.zero_state();
        let mut warm_ring = lowered.new_hopfield_state().expect("ring");
        for (i, &id) in dev_ids.iter().enumerate() {
            // Independently reconstruct the expected write, always advancing
            // the true state even when the KV projection starts from zero.
            let before = warm_ring.clone();
            let mut expected = lowered.step(usize::from(id), &mut warm_state, Some(&mut warm_ring));
            if lookup(i) {
                let mut cold = before.clone();
                expected =
                    lowered.step(usize::from(id), &mut lowered.zero_state(), Some(&mut cold));
                if matches!(rom.prompt_experiment, Some(PromptExperiment::Distilled(_))) {
                    warm_ring = before;
                    let mut values = [(id % 127 + 1) as i8; 48];
                    values[1] = -127;
                    warm_ring.push(&[id as u8; 24], &values);
                } else {
                    warm_ring = cold;
                }
            }
            let start = emu.m_cycle_count_floor().0;
            run_to(&mut emu, rom.warm_boundary_pc);
            let m = emu.m_cycle_count_floor().0 - start;
            eprintln!(
                "  prompt {prompt:?} id {i}/{n_ids} ({}): {m} M ({:.3} s)",
                if i + 1 == n_ids {
                    "full forward"
                } else {
                    "prefix + insert"
                },
                m as f64 / DMG_M_CYCLES_PER_SECOND as f64
            );
            assert_eq!(
                emu.peek(hw.valid_len).expect("len"),
                (i + 1) as u8,
                "prefill ring growth"
            );
            assert_eq!(usize::from(emu.peek(hw.ring_head).unwrap()), warm_ring.head);
            check_ring(&mut emu, &warm_ring, true, i);
            assert_eq!(
                emu.peek_range(rom.layout.state, 4 * warm_state.len())
                    .unwrap(),
                i32_bytes(&warm_state)
            );
            assert_eq!(
                emu.peek_range(S_RNG_ADDR, 2).unwrap(),
                rng_before.to_le_bytes()
            );
            if i > 0 && i + 1 < n_ids {
                assert!(m < 3_600_000, "prefix insert took {m} M");
            }
            if i > 0 && lookup(i) {
                assert!(m < 80_000, "lookup insert took {m} M");
            }
            if (i == 0 && n_ids > 1) || lookup(i) {
                assert!(m < 620_000, "cold insert took {m} M");
                let sh = rom.layout.shell.unwrap();
                assert_eq!(
                    emu.peek_range(sh.ui_tel_experts(), 3).unwrap(),
                    expected.selected_experts[..3]
                        .iter()
                        .map(|&e| e as u8)
                        .collect::<Vec<_>>()
                );
            }
        }
        let mut dev_seq = Vec::new();
        for g in 0..n_gen {
            let start = emu.m_cycle_count_floor().0;
            run_to(&mut emu, rom.token_boundary_pc);
            let m = emu.m_cycle_count_floor().0 - start;
            eprintln!(
                "  gen {g}: {m} M ({:.3} s, includes sample/render)",
                m as f64 / DMG_M_CYCLES_PER_SECOND as f64
            );
            dev_seq.push(u16::from_le_bytes([
                emu.peek(S_SAMPLED_ADDR).expect("lo"),
                emu.peek(S_SAMPLED_HI_ADDR).expect("hi"),
            ]));
        }
        assert_eq!(dev_seq, host_seq, "prompt {prompt:?}: sampled u16 ids");
        // Final carried state after P prompt steps + (n_gen - 1) feedback steps.
        assert_eq!(
            emu.peek_range(rom.layout.state, 4 * lowered.topology.state_slots)
                .expect("state"),
            i32_bytes(&st),
            "prompt {prompt:?}: final recurrent state"
        );
        assert_eq!(
            (
                usize::from(emu.peek(hw.ring_head).expect("head")),
                usize::from(emu.peek(hw.valid_len).expect("len"))
            ),
            (ring.head, ring.valid_len),
            "prompt {prompt:?}: ring metadata"
        );
        check_ring(&mut emu, &ring, true, 0);
        for _ in 0..8 {
            run_to(&mut emu, rom.idle_pc);
        }
        emu.set_joypad(JoypadFrame::pressed(gbf_hw::joypad::Button::Start));
        run_to(&mut emu, rom.idle_pc);
        emu.set_joypad(JoypadFrame::default());
        for _ in 0..60 {
            run_to(&mut emu, rom.idle_pc);
        }
    }
}

/// Full-occupancy timing + parity: 132 Champion tokens (ring wraps at 128).
/// Long-running (~1.4 G M-cycles); run with `--ignored --release`.
#[test]
#[ignore = "long: ~1.4e9 emulated M-cycles; run with --release --ignored"]
fn hopfield_champion_e27x5_full_ring_steady_state_timing_and_parity() {
    let lowered = champion_model(0xF011);
    let t = lowered.topology;
    let cfg =
        SamplerConfig::from_temperature(4, lowered.logit_dequant_step(), 0.6).expect("sampler");
    let n_tokens = 132u16;
    let rom = build_state_multi_token_sampling_rom_with_paged_head_storage(
        &lowered,
        n_tokens,
        &cfg,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("Champion sampling ROM builds");
    let l = &rom.layout;
    let hw = l.hopfield.expect("Hopfield WRAM");
    let mut emu = emu_for(&rom.rom);
    run_to(&mut emu, rom.token_start_pc);
    emu.poke(S_INPUT_ADDR, 17).expect("id");
    emu.poke(S_RNG_ADDR, 0x37).expect("rng");
    emu.poke(S_RNG_ADDR + 1, 0x13).expect("rng");
    let mut st = lowered.zero_state();
    let mut ring = lowered.new_hopfield_state().expect("ring");
    let mut rng = XorShift16::new(0x1337);
    let mut prev = 17usize;
    let mut cycles = Vec::new();
    for tok in 0..usize::from(n_tokens) {
        let trace = lowered.step(prev, &mut st, Some(&mut ring));
        let pick = host_pick(&trace, &cfg, &mut rng);
        let start = emu.m_cycle_count_floor().0;
        let last = tok + 1 == usize::from(n_tokens);
        run_to(
            &mut emu,
            if last {
                rom.token_end_pc
            } else {
                rom.token_boundary_pc
            },
        );
        cycles.push(emu.m_cycle_count_floor().0 - start);
        let sampled = u16::from_le_bytes([
            emu.peek(S_SAMPLED_ADDR).expect("lo"),
            emu.peek(S_SAMPLED_HI_ADDR).expect("hi"),
        ]);
        assert_eq!(usize::from(sampled), pick, "token {tok}: sampled id");
        if tok % 32 == 0 || tok >= 126 {
            let logits: Vec<i32> = trace.logit_pages.iter().flatten().copied().collect();
            assert_eq!(
                emu.peek_range(SRAM_FULL_LOGITS_BASE, 3 * t.vocab)
                    .expect("logits"),
                i24_bytes(&logits),
                "token {tok}: logits"
            );
            assert_eq!(
                emu.peek_range(l.state, 4 * t.state_slots).expect("state"),
                i32_bytes(&st),
                "token {tok}: state"
            );
            assert_eq!(
                usize::from(emu.peek(hw.valid_len).expect("len")),
                ring.valid_len
            );
        }
        prev = pick;
    }
    check_ring(&mut emu, &ring, true, 0);
    let full: Vec<u64> = cycles[128..].to_vec();
    // Budget both readers scanning all 128 slots.
    assert!(full.iter().all(|&m| m < 9_600_000), "full ring: {full:?}");
    let mean = full.iter().sum::<u64>() as f64 / full.len() as f64;
    eprintln!(
        "Champion full-ring (valid_len=128) tokens 128..131: {full:?} M; mean {:.0} M = {:.3} s/tok; \
         token 0 (L=1) {} M = {:.3} s",
        mean,
        mean / DMG_M_CYCLES_PER_SECOND as f64,
        cycles[0],
        cycles[0] as f64 / DMG_M_CYCLES_PER_SECOND as f64
    );
}

#[test]
fn state_updates_match_signed_ties_and_saturation() {
    for compact in [true, false] {
        check_state_update_rails(compact);
    }
}

fn check_state_update_rails(compact: bool) {
    use gbf_kernel::model_ref::TernaryLayer;
    use gbf_kernel::state_model_ref::STATE_CLAMP;
    let mut model = champion_model(0x541F);
    let d = model.topology.d_model;
    let mut h = model.zero_state();
    // Repeated +16 normalized inputs. The first two rows force signed
    // saturation. The third gives exactly -2^23 before the symmetric clamp.
    model.emb_resid[..d].fill(32);
    // An unused row outside i8 forces the general multiply path.
    if !compact {
        model.emb_resid[d] = 128;
    }
    let mut weights = vec![0; d * d];
    weights[..d].fill(1);
    weights[d..2 * d].fill(-1);
    weights[2 * d..2 * d + 16].fill(-1);
    let mut scales = vec![u16::MAX; d];
    scales[2] = 32768;
    model.state_in.layer = TernaryLayer::new(d, d, weights, scales).unwrap();
    model.state_in.biases.fill(0);
    model.state_in.biases[..3].copy_from_slice(&[-128 * d as i32, 128 * d as i32, 128 * 16]);
    for (i, slot) in h.iter_mut().enumerate() {
        let shift = [1, 3, 6, 8][i / (d / 4)];
        model.decay_u8[i] = (256u16 - (256 >> shift)) as u8;
        let half = 1 << (shift - 1);
        *slot = [
            half - 1,
            half,
            half + 1,
            1 - half,
            -half,
            -half - 1,
            STATE_CLAMP,
            -STATE_CLAMP,
        ][i % 8];
    }
    h[2] = 0;
    let cfg = SamplerConfig::from_temperature(4, model.logit_dequant_step(), 0.6).unwrap();
    let rom = build_state_multi_token_sampling_rom_with_paged_head_storage(
        &model,
        1,
        &cfg,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .unwrap();
    let mut emu = emu_for(&rom.rom);
    run_to(&mut emu, rom.token_start_pc);
    for (offset, byte) in i32_bytes(&h).into_iter().enumerate() {
        emu.poke(rom.layout.state + offset as u16, byte).unwrap();
    }
    emu.poke(S_INPUT_ADDR, 0).unwrap();
    emu.poke(S_INPUT_HI_ADDR, 0).unwrap();
    let _ = model.step(0, &mut h, model.new_hopfield_state().as_mut());
    assert_eq!(&h[..3], &[STATE_CLAMP, -STATE_CLAMP, -STATE_CLAMP]);
    run_to(&mut emu, rom.token_end_pc);
    assert_eq!(
        emu.peek_range(rom.layout.state, 4 * d).unwrap(),
        i32_bytes(&h)
    );
}
