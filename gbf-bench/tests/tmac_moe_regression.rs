//! End-to-end emulator regression gates for PR A2:
//! - `WeightLowering::TmacPacked` (Gray-order 4-trit SRAM/WRAM T-MAC FFN)
//! - Shared-table `ternary_norm` MoE router (single norm24 + single LUT build)
//! - Multi-bank per-block expert scale packing (`E = 16`, forcing expert 15)
//! - Legacy `rank2_fp32` MoE compatibility under `TmacPacked + SramFull`
//! - Interactive typed subword shell admission (`build_state_subword_shell_rom`)
//! - Wide `V = 2048` (`groups_per_tile = 2`, IDs > 1023) `TmacPacked + SramFull`

use gbf_bench::one_token::DMG_M_CYCLES_PER_SECOND;
use gbf_bench::subword_demo::{run_typed_subword_shell_session, subword_font_tiles};
use gbf_data::bpe::BpeModel;
use gbf_emu::{
    BootMode, ClockCycles, CycleBudget, DeterminismPolicy, Emulator, RunOutcome, TraceDropPolicy,
};
use gbf_kernel::asm_impl_shell::build_state_subword_shell_rom;
use gbf_kernel::asm_impl_state::{
    PagedHeadStorage, S_ARGMAX_ADDR, S_EXPERT_SEL_ADDR, S_INPUT_ADDR, S_INPUT_HI_ADDR,
    S_SAMPLED_HI_ADDR, SRAM_FULL_LOGITS_BASE, StateOneTokenRom, WeightLowering,
    build_state_one_token_rom_with_paged_head_storage,
};
use gbf_kernel::decode::SamplerConfig;
use gbf_kernel::model_ref::IntForwardStats;
use gbf_kernel::state_model_ref::{
    BlockFfn, IntStateLoweredModel, LogitPaging, StateCheckpoint, StateMoeRouter, StateTopology,
    TernaryNormRouter, int_norm_quant24, synthetic_moe_state_checkpoint,
    synthetic_ternary_norm_moe_state_checkpoint,
};

const HARNESS_CANARY_BASE: u16 = 0xA000;
const HARNESS_CANARY_LEN: usize = 256;

fn replace_block_router(
    ck: &StateCheckpoint,
    block_idx: usize,
    new_router: TernaryNormRouter,
) -> StateCheckpoint {
    let topo = ck.topology();
    let embedding: Vec<f32> = (0..topo.vocab)
        .flat_map(|id| ck.embedding_row_at(id).iter().copied())
        .collect();
    let mut blocks = ck.blocks().to_vec();
    match &mut blocks[block_idx] {
        BlockFfn::Moe { router, .. } => {
            *router = StateMoeRouter::TernaryNorm(new_router);
        }
        BlockFfn::Dense { .. } => panic!("expected MoE block at {block_idx}"),
    }
    StateCheckpoint::new_blocks(
        topo,
        embedding,
        ck.state_in.clone(),
        ck.state_out.clone(),
        ck.decay_raw().to_vec(),
        blocks,
    )
    .expect("rebuilt checkpoint validates")
}

fn synthetic_bpe(vocab: usize) -> (BpeModel, Vec<Vec<u8>>, Vec<(u16, u16)>) {
    assert!(vocab >= 256);
    let mut merges = Vec::with_capacity(vocab - 256);
    let mut id_bytes: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
    let mut id_bytes_hex = serde_json::Map::with_capacity(vocab);
    for b in 0..=u8::MAX {
        id_bytes_hex.insert(b.to_string(), serde_json::json!(format!("{b:02x}")));
    }
    for rank in 0..(vocab - 256) {
        let a = (rank / 256) as u16;
        let b = (rank % 256) as u16;
        merges.push((a, b));
        id_bytes.push(vec![a as u8, b as u8]);
        id_bytes_hex.insert(
            (256 + rank).to_string(),
            serde_json::json!(format!("{:02x}{:02x}", a as u8, b as u8)),
        );
    }
    let doc = serde_json::json!({
        "format": "gbllm_bpe.v2",
        "base_vocab": 256,
        "vocab_size": vocab,
        "merges": merges,
        "id_bytes_hex": id_bytes_hex,
    });
    let text = serde_json::to_string(&doc).expect("serialize synthetic bpe");
    let bpe = BpeModel::from_json(&text).expect("parse synthetic bpe");
    (bpe, id_bytes, merges)
}

/// Run a one-token `SramFull` ROM in `gbf-emu` with:
/// - a 256-byte canary in `$A000..$A0FF` (asserted untouched after the forward),
/// - poisoned SRAM across the entire `$A100..$BFFF` workspace (logits + LUTs),
/// - bit-exact assertions on all `3 * vocab` SRAM i24 logits, `argmax16`,
///   `S_EXPERT_SEL_ADDR`, final WRAM logit page, and `topk_heap`.
/// Returns measured DMG M-cycles for the token forward pass.
fn run_poisoned_sram_one_token_gate(
    rom: &StateOneTokenRom,
    lowered: &IntStateLoweredModel,
    input_id: usize,
) -> u64 {
    let t = lowered.topology;
    assert_eq!(
        (rom.rom[0x0147], rom.rom[0x0149]),
        (0x1A, 0x02),
        "TmacPacked + SramFull must declare MBC5+RAM 8 KiB"
    );

    let mut host_state = lowered.zero_state();
    let trace = lowered.forward_at(input_id, &mut host_state);
    let expected_full_logits: Vec<u8> = trace
        .logit_pages
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes()[..3].to_vec())
        .collect();
    assert_eq!(expected_full_logits.len(), 3 * t.vocab);

    let mut emu = Emulator::builder()
        .boot_mode(BootMode::PostBootDmg)
        .policy(DeterminismPolicy::default())
        .trace_drop_policy(TraceDropPolicy::HaltAndError)
        .load_rom(&rom.rom)
        .expect("load ROM");
    emu.poke(S_INPUT_ADDR, (input_id & 0xFF) as u8)
        .expect("poke input low");
    emu.poke(S_INPUT_HI_ADDR, (input_id >> 8) as u8)
        .expect("poke input high");
    for slot in 0..t.state_slots {
        for k in 0..4u16 {
            emu.poke(rom.layout.state + (4 * slot) as u16 + k, 0)
                .expect("zero state");
        }
    }

    let budget = CycleBudget::Clock(ClockCycles(4_000_000_000));
    assert!(matches!(
        emu.run_fast_until_pc(rom.token_start_pc, budget),
        Ok(RunOutcome::TrapHit { .. })
    ));

    // Plant 256-byte canary in $A000..$A0FF and poison ALL of $A100..$BFFF.
    let canary: Vec<u8> = (0..HARNESS_CANARY_LEN)
        .map(|i| 0xC3 ^ (i as u8).wrapping_mul(37))
        .collect();
    for (i, &byte) in canary.iter().enumerate() {
        emu.poke(HARNESS_CANARY_BASE + i as u16, byte)
            .expect("plant harness canary");
    }
    for addr in SRAM_FULL_LOGITS_BASE..=0xBFFF {
        emu.poke(addr, 0x5A ^ (addr as u8) ^ ((addr >> 8) as u8))
            .expect("poison SRAM workspace");
    }

    let start_m = emu.m_cycle_count_floor().0;
    assert!(matches!(
        emu.run_fast_until_pc(rom.token_end_pc, budget),
        Ok(RunOutcome::TrapHit { .. })
    ));
    let cycles = emu.m_cycle_count_floor().0.saturating_sub(start_m);

    // 1. $A000..$A0FF harness reservation untouched.
    let got_canary = emu
        .peek_range(HARNESS_CANARY_BASE, HARNESS_CANARY_LEN)
        .expect("read harness canary");
    assert_eq!(
        got_canary, canary,
        "T-MAC FFN/head corrupted the $A000..$A0FF harness reservation"
    );

    // 2. All 3 * vocab raw i24 logits in SRAM bit-exact.
    let sram_logits = emu
        .peek_range(SRAM_FULL_LOGITS_BASE, 3 * t.vocab)
        .expect("read full SRAM logits");
    assert_eq!(
        sram_logits, expected_full_logits,
        "SRAM i24 logits diverged from IntStateLoweredModel"
    );

    // 3. u16 argmax parity.
    let argmax_lo = emu.peek(S_ARGMAX_ADDR).expect("argmax lo");
    let argmax_hi = emu.peek(S_SAMPLED_HI_ADDR).expect("argmax hi");
    assert_eq!(
        usize::from(u16::from_le_bytes([argmax_lo, argmax_hi])),
        trace.argmax_full,
        "u16 argmax parity"
    );

    // 4. Final block's selected expert matches host.
    if let Some(&expected_last_expert) = trace.selected_experts.last() {
        let got_expert = usize::from(emu.peek(S_EXPERT_SEL_ADDR).expect("expert sel"));
        assert_eq!(
            got_expert, expected_last_expert,
            "S_EXPERT_SEL_ADDR mismatch on final block"
        );
    }

    // 5. Final WRAM logit page + topk_heap match host.
    let expected_last_page: Vec<u8> = trace
        .logits
        .iter()
        .flat_map(|v| v.to_le_bytes()[..3].to_vec())
        .collect();
    assert_eq!(
        emu.peek_range(rom.layout.logits, expected_last_page.len())
            .expect("last WRAM logit page"),
        expected_last_page
    );
    let pg = rom.layout.paged.expect("paged layout");
    assert_eq!(
        emu.peek_range(pg.best_logit, 3).unwrap(),
        trace.topk_heap[0].logit.to_le_bytes()[..3],
        "best logit must match the last occupied sorted heap slot"
    );
    assert_eq!(
        usize::from(emu.peek(pg.heap_count).expect("heap count")),
        trace.topk_heap.len()
    );
    for (host_rank, host) in trace.topk_heap.iter().enumerate() {
        let slot = trace.topk_heap.len() - 1 - host_rank;
        let lb = emu
            .peek_range(pg.heap_logit + 3 * slot as u16, 3)
            .expect("heap logit");
        let sign = if lb[2] & 0x80 == 0 { 0 } else { 0xFF };
        let logit = i32::from_le_bytes([lb[0], lb[1], lb[2], sign]);
        let ib = emu
            .peek_range(pg.heap_id + 2 * slot as u16, 2)
            .expect("heap id");
        assert_eq!(
            (logit, usize::from(u16::from_le_bytes([ib[0], ib[1]]))),
            (host.logit, host.id)
        );
    }

    cycles
}

#[test]
fn tmac_moe_e16_v1024_ternary_norm_forces_expert_15_passes_canary_parity_and_latency() {
    let topo = StateTopology {
        n_experts: 16,
        ..StateTopology::D192_MOE
    };
    let input_id = 65usize; // 'A'
    let base_ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0xA216);
    let base_lowered = IntStateLoweredModel::lower(&base_ck).expect("base lowers");
    let mut s = base_lowered.zero_state();
    let base_trace = base_lowered.forward_at(input_id, &mut s);

    // Force block 5 (last block) to select expert 15 (which lives in block 5's
    // second scale bank, exercising multi-bank per-block scale packing).
    let mut stats = IntForwardStats::new();
    let q5 = int_norm_quant24(&base_trace.block_residuals[4], &mut stats);
    let mut w_tern = vec![0i8; topo.n_experts * topo.d_model];
    for i in 0..topo.d_model {
        w_tern[15 * topo.d_model + i] = if q5[i] > 0 {
            1
        } else if q5[i] < 0 {
            -1
        } else {
            0
        };
    }
    let router5 = TernaryNormRouter::new(topo.d_model, topo.n_experts, w_tern).expect("router5");
    let ck = replace_block_router(&base_ck, 5, router5);
    let lowered = IntStateLoweredModel::lower(&ck).expect("lowers");
    let mut host_s = lowered.zero_state();
    let host_trace = lowered.forward_at(input_id, &mut host_s);
    assert_eq!(
        host_trace.selected_experts[5], 15,
        "block 5 must route to expert 15"
    );

    // 1. One-token poisoned-SRAM + $A000..$A0FF canary + bit-exact logits + latency gate.
    let one_rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("E=16 V=1024 TmacPacked one-token ROM builds");
    assert!(
        one_rom.bank_count > 256 && one_rom.bank_count <= 512,
        "must cross 9-bit MBC5 bank 255->256 and fit <= 512 banks (got {})",
        one_rom.bank_count
    );
    let cycles = run_poisoned_sram_one_token_gate(&one_rom, &lowered, input_id);
    let secs = cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
    eprintln!(
        "TmacPacked E=16 V=1024 ternary_norm one-token: {} banks, {} M-cycles ({:.2} s/tok)",
        one_rom.bank_count, cycles, secs
    );
    assert!(
        secs <= 16.0,
        "DMG latency {secs:.2} s/tok exceeded 16.0 s/tok budget ({cycles} M-cycles)"
    );

    // 2. Full interactive typed subword shell multi-token generation gate.
    let (bpe, id_bytes, merges) = synthetic_bpe(topo.vocab);
    let cfg = SamplerConfig::from_temperature(4, lowered.logit_dequant_step(), 0.6)
        .expect("valid sampler");
    let shell_rom =
        build_state_subword_shell_rom(&lowered, &cfg, 2, &subword_font_tiles(), &id_bytes, &merges)
            .expect("E=16 V=1024 interactive subword shell ROM builds");
    assert_eq!(shell_rom.weight_lowering, WeightLowering::TmacPacked);
    assert_eq!(shell_rom.paged_head_storage, PagedHeadStorage::SramFull);
    assert!(
        shell_rom.bank_count <= 512,
        "shell banks={}",
        shell_rom.bank_count
    );
    let session = run_typed_subword_shell_session(&shell_rom, &lowered, &cfg, &bpe, &id_bytes, "A")
        .expect("interactive E=16 shell session runs");
    assert!(session.rng_seed_initialized, "RNG seed initialized");
    assert!(session.prompt_bytes_match, "typed prompt bytes match");
    assert!(session.prompt_echo_ok, "prompt echo matches");
    assert!(session.tokenization_matches, "on-device BPE matches host");
    assert!(
        session.generation.sequence_matches,
        "sampled multi-token IDs match host bit-for-bit"
    );
    assert!(
        session.generation.transcript_bg_ok,
        "rendered transcript BG matches host: {:?}",
        session.generation.bg_first_mismatch
    );
    assert!(session.returned_to_idle, "shell returned to idle");
    assert!(session.prompt_reset_ok, "prompt reset after generation");
    assert!(
        session.host_poke_addresses.is_empty(),
        "zero host pokes during interactive session: {:?}",
        session.host_poke_addresses
    );
    for (idx, &m_cycles) in session
        .generation
        .warmup_m_cycles
        .iter()
        .chain(session.generation.generation_m_cycles.iter())
        .enumerate()
    {
        let tok_secs = m_cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
        eprintln!("TmacPacked E=16 shell step {idx}: {m_cycles} M-cycles ({tok_secs:.2} s/tok)");
        assert!(
            tok_secs <= 16.0,
            "shell step {idx} latency {tok_secs:.2} s/tok exceeded 16.0 s/tok"
        );
    }
}

#[test]
fn tmac_moe_legacy_rank2_e8_v1024_is_bit_exact() {
    let ck = synthetic_moe_state_checkpoint(StateTopology::D192_MOE, 0x802);
    let lowered = IntStateLoweredModel::lower(&ck).expect("Rank2 E=8 lowers");
    assert_eq!(lowered.router_kind_name(), "rank2_fp32");
    let rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("Rank2 E=8 TmacPacked ROM builds");
    assert!(rom.bank_count <= 512, "banks={}", rom.bank_count);
    let cycles = run_poisoned_sram_one_token_gate(&rom, &lowered, 12);
    let secs = cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
    eprintln!(
        "TmacPacked Rank2 E=8 V=1024: {} banks, {} M-cycles ({:.2} s/tok)",
        rom.bank_count, cycles, secs
    );
}

#[test]
fn tmac_ternary_norm_router_on_device_all_negative_and_exact_tie_break() {
    let topo = StateTopology {
        d_model: 192,
        d_ff: 384,
        n_blocks: 2,
        state_slots: 192,
        vocab: 1024,
        n_experts: 4,
        logit_paging: LogitPaging::Paged,
    };
    let input_id = 42usize;
    let base_ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0x71E0);
    let base_lowered = IntStateLoweredModel::lower(&base_ck).expect("base lowers");
    let mut s = base_lowered.zero_state();
    let t0 = base_lowered.forward_at(input_id, &mut s);

    // Block 0: ALL experts score strictly negative; expert 2 is least negative
    // (one nonzero lane zeroed out) and must win.
    let q0: Vec<i16> = t0
        .block0_norm_act
        .iter()
        .map(|&a| i16::from(a) - 128)
        .collect();
    let first_nz = q0
        .iter()
        .position(|&v| v != 0)
        .expect("block0 q has nonzero lane");
    let mut w0 = vec![0i8; topo.n_experts * topo.d_model];
    for e in 0..topo.n_experts {
        for i in 0..topo.d_model {
            w0[e * topo.d_model + i] = if q0[i] > 0 {
                -1
            } else if q0[i] < 0 {
                1
            } else {
                0
            };
        }
    }
    w0[2 * topo.d_model + first_nz] = 0;
    let r0 = TernaryNormRouter::new(topo.d_model, topo.n_experts, w0).expect("r0");
    let (chosen0, scores0) = r0.route_q_with_scores(&q0);
    assert_eq!(chosen0, 2);
    assert!(
        scores0.iter().all(|&sc| sc < 0),
        "all block 0 scores must be strictly negative: {scores0:?}"
    );
    let ck1 = replace_block_router(&base_ck, 0, r0);

    // Recompute block 1's exact input q1 after block 0 routes to expert 2.
    let l1 = IntStateLoweredModel::lower(&ck1).expect("ck1 lowers");
    let mut s1 = l1.zero_state();
    let t1 = l1.forward_at(input_id, &mut s1);
    let mut stats = IntForwardStats::new();
    let q1 = int_norm_quant24(&t1.block_residuals[0], &mut stats);

    // Block 1: experts 1 and 3 tie exactly at the strictly positive max; lowest
    // index (1) must win under strict `>`.
    let mut w1 = vec![0i8; topo.n_experts * topo.d_model];
    for e in [1usize, 3usize] {
        for i in 0..topo.d_model {
            w1[e * topo.d_model + i] = if q1[i] > 0 {
                1
            } else if q1[i] < 0 {
                -1
            } else {
                0
            };
        }
    }
    let r1 = TernaryNormRouter::new(topo.d_model, topo.n_experts, w1).expect("r1");
    let (chosen1, scores1) = r1.route_q_with_scores(&q1);
    assert_eq!(chosen1, 1);
    assert_eq!(scores1[1], scores1[3], "experts 1 and 3 must tie exactly");
    assert!(scores1[1] > scores1[0] && scores1[1] > scores1[2]);
    let ck = replace_block_router(&ck1, 1, r1);

    let lowered = IntStateLoweredModel::lower(&ck).expect("final lowers");
    let mut host_s = lowered.zero_state();
    let host_trace = lowered.forward_at(input_id, &mut host_s);
    assert_eq!(host_trace.selected_experts, vec![2, 1]);

    let rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("tie/all-neg ROM builds");
    run_poisoned_sram_one_token_gate(&rom, &lowered, input_id);
}

#[test]
fn tmac_moe_e16_v2048_ternary_norm_high_id_is_bit_exact() {
    let topo = StateTopology {
        vocab: 2048,
        n_experts: 16,
        ..StateTopology::D192_MOE
    };
    let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0x2048);
    let lowered = IntStateLoweredModel::lower(&ck).expect("E=16 V=2048 lowers");
    let rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("E=16 V=2048 TmacPacked ROM builds");
    assert!(rom.bank_count <= 512, "banks={}", rom.bank_count);
    let input_id = 1500usize; // > 1023 exercises wide u16 embedding + V=2048 head
    let cycles = run_poisoned_sram_one_token_gate(&rom, &lowered, input_id);
    let secs = cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
    eprintln!(
        "TmacPacked E=16 V=2048 ternary_norm: {} banks, {} M-cycles ({:.2} s/tok)",
        rom.bank_count, cycles, secs
    );
}

#[test]
fn generated_head_boundary_rows_match_all_reference_logits() {
    let topo = StateTopology {
        n_experts: 27,
        ..StateTopology::D192_MOE
    };
    let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0xE270);
    let mut embedding: Vec<f32> = (0..topo.vocab)
        .flat_map(|id| ck.embedding_row_at(id).iter().copied())
        .collect();
    // Alternate the two paths in the first generated tile. Pin the peak
    // so a single -16 code moves the nibble sum from 256 to 255.
    let peak = embedding.iter().map(|v| v.abs()).fold(0.0, f32::max);
    for id in 0..8 {
        let start = id * topo.d_model;
        embedding[start..start + 32].fill(0.0);
        if id % 2 == 0 {
            embedding[start + id] = -16.0 * peak / 127.0;
        }
        embedding[start + 32] = peak;
    }
    let fixture = StateCheckpoint::new_blocks(
        topo,
        embedding,
        ck.state_in.clone(),
        ck.state_out.clone(),
        ck.decay_raw().to_vec(),
        ck.blocks().to_vec(),
    )
    .unwrap();
    let lowered = IntStateLoweredModel::lower(&fixture).unwrap();
    for id in 0..8 {
        let sum: i32 = lowered.head_i8_row_at(id)[..32]
            .iter()
            .map(|&w| (i32::from(w) + 128) >> 4)
            .sum();
        assert_eq!(sum, if id % 2 == 0 { 255 } else { 256 });
    }
    let rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .unwrap();
    run_poisoned_sram_one_token_gate(&rom, &lowered, 65);
}

#[test]
fn tmac_moe_e27_v1024_max_bank_tail_packed_gen_head_is_bit_exact_and_fast() {
    let topo = StateTopology {
        n_experts: 27,
        ..StateTopology::D192_MOE
    };
    let input_id = 65usize; // 'A'
    let base_ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0xE270);
    let base_lowered = IntStateLoweredModel::lower(&base_ck).expect("E=27 base lowers");
    let mut s = base_lowered.zero_state();
    let base_trace = base_lowered.forward_at(input_id, &mut s);

    // Force block 5 to select expert 26 (the highest expert index, residing in
    // block 5's second scale bank and high ROMX banks > 255).
    let mut stats = IntForwardStats::new();
    let q5 = int_norm_quant24(&base_trace.block_residuals[4], &mut stats);
    let mut w_tern = vec![0i8; topo.n_experts * topo.d_model];
    for i in 0..topo.d_model {
        w_tern[26 * topo.d_model + i] = if q5[i] > 0 {
            1
        } else if q5[i] < 0 {
            -1
        } else {
            0
        };
    }
    let router5 = TernaryNormRouter::new(topo.d_model, topo.n_experts, w_tern).expect("router5");
    let ck = replace_block_router(&base_ck, 5, router5);
    let lowered = IntStateLoweredModel::lower(&ck).expect("E=27 lowers");
    let mut host_s = lowered.zero_state();
    let host_trace = lowered.forward_at(input_id, &mut host_s);
    assert_eq!(
        host_trace.selected_experts[5], 26,
        "block 5 must route to expert 26"
    );

    // 1. One-token poisoned-SRAM + $A000..$A0FF canary + bit-exact logits gate.
    let one_rom = build_state_one_token_rom_with_paged_head_storage(
        &lowered,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .expect("E=27 V=1024 TmacPacked one-token ROM builds");
    assert!(
        one_rom.bank_count <= 512,
        "E=27 one-token banks={}",
        one_rom.bank_count
    );
    let cycles = run_poisoned_sram_one_token_gate(&one_rom, &lowered, input_id);
    let secs = cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
    eprintln!(
        "TmacPacked E=27 V=1024 ternary_norm one-token: {} banks, {} M-cycles ({:.2} s/tok)",
        one_rom.bank_count, cycles, secs
    );

    // 2. Full interactive typed subword shell multi-token generation gate
    // (exercises hybrid generated + packed tied-head tiles AND shared-bank tail placement).
    let (bpe, id_bytes, merges) = synthetic_bpe(topo.vocab);
    let cfg = SamplerConfig::from_temperature(4, lowered.logit_dequant_step(), 0.6)
        .expect("valid sampler");
    let shell_rom =
        build_state_subword_shell_rom(&lowered, &cfg, 2, &subword_font_tiles(), &id_bytes, &merges)
            .expect("E=27 V=1024 interactive subword shell ROM builds within 512 banks");
    assert_eq!(shell_rom.weight_lowering, WeightLowering::TmacPacked);
    assert_eq!(shell_rom.paged_head_storage, PagedHeadStorage::SramFull);
    assert!(
        shell_rom.bank_count <= 512,
        "E=27 shell banks={}",
        shell_rom.bank_count
    );
    let session = run_typed_subword_shell_session(&shell_rom, &lowered, &cfg, &bpe, &id_bytes, "A")
        .expect("interactive E=27 shell session runs");
    assert!(session.rng_seed_initialized, "RNG seed initialized");
    assert!(session.prompt_bytes_match, "typed prompt bytes match");
    assert!(session.prompt_echo_ok, "prompt echo matches");
    assert!(session.tokenization_matches, "on-device BPE matches host");
    assert!(
        session.generation.sequence_matches,
        "sampled multi-token IDs match host bit-for-bit"
    );
    assert!(
        session.generation.transcript_bg_ok,
        "rendered transcript BG matches host: {:?}",
        session.generation.bg_first_mismatch
    );
    assert!(session.returned_to_idle, "shell returned to idle");
    assert!(session.prompt_reset_ok, "prompt reset after generation");
    assert!(
        session.host_poke_addresses.is_empty(),
        "zero host pokes during interactive session: {:?}",
        session.host_poke_addresses
    );
    let steady_cycles = *session
        .generation
        .generation_m_cycles
        .last()
        .expect("generation cycles recorded");
    let steady_secs = steady_cycles as f64 / DMG_M_CYCLES_PER_SECOND as f64;
    eprintln!(
        "TmacPacked E=27 shell ({} banks): warmup = {:.2} s/tok, steady = {} M-cycles ({:.2} s/tok)",
        shell_rom.bank_count,
        session.generation.warmup_m_cycles[0] as f64 / DMG_M_CYCLES_PER_SECOND as f64,
        steady_cycles,
        steady_secs,
    );
    assert!(
        steady_secs <= 12.5,
        "E=27 steady DMG latency {steady_secs:.2} s/tok exceeded 12.5 s/tok target"
    );
}

#[test]
fn norm_and_projection_rounding_saturation_and_wide_scales_match_device() {
    use gbf_bench::stateful::run_state_rom_gate_lowered;
    use gbf_kernel::model_ref::{BlockWeights, TernaryLayer};
    use gbf_kernel::state_model_ref::AccWidth;

    let t = StateTopology {
        n_blocks: 1,
        d_ff: 384,
        ..StateTopology::ARM_B
    };
    let d = t.d_model;
    let zero = || TernaryLayer::new(d, d, vec![0; d * d], vec![1; d]).unwrap();
    // Constant residual => normalized +16. One tap tests products
    // 112, 128 and 144 around the rounding tie, and 2024*16 = 126.5
    // grid units. Full rows force both operands above 255.
    let mut weights = vec![1; d * t.d_ff];
    let scales = [7, 8, 9, 2023, 2024, 2025, 4095, 4096, u16::MAX];
    let mut up_scales = vec![256; t.d_ff];
    up_scales[t.d_ff - 1] = 17; // 1024 * 17 exercises the wide accumulator with a byte scale.
    for (i, &scale) in scales.iter().enumerate() {
        for (row, sign) in [(2 * i, 1), (2 * i + 1, -1)] {
            weights[row * d..(row + 1) * d].fill(0);
            weights[row * d] = sign;
            up_scales[row] = scale;
        }
    }
    let up = TernaryLayer::new(t.d_ff, d, weights, up_scales).unwrap();
    // Alternate signs and straddle the fast-path scale limit at 255.
    let down = TernaryLayer::new(
        d,
        t.d_ff,
        (0..d * t.d_ff)
            .map(|i| if (i / t.d_ff) % 2 == 0 { 1 } else { -1 })
            .collect(),
        (0..d).map(|i| if i % 4 < 2 { 255 } else { 256 }).collect(),
    )
    .unwrap();
    // The second input has RMS divisor r=127. The first six magnitudes
    // straddle the first norm threshold (254 * 4 == 8 * 127) on both signs.
    let mut embedding = vec![1.0; d * t.vocab];
    embedding[d..2 * d].fill(134.0 / 32.0);
    for (dst, raw) in embedding[d..].iter_mut().zip([3, 4, 5, -3, -4, -5]) {
        *dst = raw as f32 / 32.0;
    }
    // For r=2,120,000 the first search probe T[64] = 1016*r exceeds
    // 2^31. A byte-swapped clamp would accept bit 6 instead of rejecting it.
    embedding[2 * d..3 * d].fill(2_120_000.0 / 32.0);
    // Exercise both boundaries of the word-square path. 255*255*2
    // requires all 17 cross-term bits, and the sum spans more than u32.
    for (i, raw) in [2047, 2048, 65535, 65536].into_iter().enumerate() {
        let start = (3 + i) * d;
        embedding[start..start + d].fill(raw as f32 / 32.0);
        embedding[start] *= -1.0;
    }
    let ck = StateCheckpoint::new(
        t,
        embedding,
        zero(),
        zero(),
        vec![128; d],
        vec![BlockWeights { up, down }],
    )
    .unwrap();
    let model = IntStateLoweredModel::lower(&ck).unwrap();
    assert_eq!(model.down_width, AccWidth::I24);
    let trace = model.forward(0, &mut model.zero_state());
    assert_eq!(&trace.block0_up_acc[..4], &[16, -16, 16, -16]);
    assert_eq!(trace.block0_up_acc[t.d_ff - 1], 1024);
    assert!(trace.block0_down_acc[0] > 32767);
    assert!(trace.block0_down_acc[1] < -32768);
    let tie = model.forward(1, &mut model.zero_state());
    assert_eq!(&tie.block0_norm_act[..6], &[128, 129, 129, 128, 127, 127]);
    let large = model.forward(2, &mut model.zero_state());
    assert_eq!(large.block0_norm_act, vec![144; d]);
    assert!(trace.block0_down_acc[0] * 255 >= 1 << 23);
    let cases = (0..7)
        .map(|id| (0, id, model.zero_state()))
        .collect::<Vec<_>>();
    for lowering in [WeightLowering::TmacPacked, WeightLowering::V3] {
        let report = run_state_rom_gate_lowered(&model, &cases, lowering).unwrap();
        assert!(report.all_byte_exact, "{lowering:?}: {:?}", report.runs);
    }
}

#[test]
fn sram_topk_keeps_lowest_ids_across_pages_when_all_logits_tie() {
    use gbf_kernel::state_model_ref::synthetic_state_checkpoint_with;
    let ck = synthetic_state_checkpoint_with(StateTopology::D1024_DENSE, 0x7030);
    let mut model = IntStateLoweredModel::lower(&ck).unwrap();
    model.head_i8.fill(0);
    let rom = build_state_one_token_rom_with_paged_head_storage(
        &model,
        WeightLowering::TmacPacked,
        PagedHeadStorage::SramFull,
    )
    .unwrap();
    run_poisoned_sram_one_token_gate(&rom, &model, 7);
}

#[test]
fn tmac_byte_lookup_boundary_on_primary_and_split_pages() {
    use gbf_bench::stateful::run_state_rom_gate_lowered;
    use gbf_kernel::model_ref::{BlockWeights, TernaryLayer};

    let t = StateTopology {
        n_blocks: 1,
        d_model: 192,
        state_slots: 192,
        d_ff: 192,
        ..StateTopology::ARM_B
    };
    let d = t.d_model;
    let zero = || TernaryLayer::new(d, d, vec![0; d * d], vec![1; d]).unwrap();
    // RMS divisor 32, four magnitudes [31 or 32, 32, 32, 32]. Match
    // signs so one lookup must return 255 or 256 after the +128 bias.
    // The last group of either tile uses the non-contiguous WRAM page.
    let mut embedding = vec![31.0 / 32.0; d * t.vocab];
    let mut weights = vec![0; d * d];
    for (id, start) in [124, 124, 188, 188].into_iter().enumerate() {
        for (i, sign) in [1, -1, 1, -1].into_iter().enumerate() {
            let raw = if id % 2 == 0 && i == 0 { 62.0 } else { 64.0 };
            embedding[id * d + start + i] = f32::from(sign) * raw / 32.0;
            weights[id * d + start + i] = sign;
        }
    }
    let up = TernaryLayer::new(d, d, weights, vec![64; d]).unwrap();
    let ck = StateCheckpoint::new(
        t,
        embedding,
        zero(),
        zero(),
        vec![128; d],
        vec![BlockWeights { up, down: zero() }],
    )
    .unwrap();
    let model = IntStateLoweredModel::lower(&ck).unwrap();
    let cases = (0..4)
        .map(|id| {
            let trace = model.forward(id, &mut model.zero_state());
            assert_eq!(trace.block0_up_acc[id as usize], 127 + i16::from(id % 2));
            (0, id, model.zero_state())
        })
        .collect::<Vec<_>>();
    let report = run_state_rom_gate_lowered(&model, &cases, WeightLowering::TmacPacked).unwrap();
    assert!(report.all_byte_exact, "{:?}", report.runs);
    for pair in report.runs.chunks_exact(2) {
        assert!(
            pair[0].m_cycles < pair[1].m_cycles,
            "narrow path should save cycles"
        );
    }
}
