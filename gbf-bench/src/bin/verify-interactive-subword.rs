//! Verify bit-exact host-vs-ROM parity and DMG timing for an interactive
//! subword cartridge (`interactive-subword-dmg` profile) on one or more
//! joypad-typed prompts.
//!
//! Usage:
//! `cargo run --release -p gbf-bench --bin verify-interactive-subword -- \
//!     <ckpt_dir> <tokenizer.json> <n_gen> <prompt1> [prompt2 ...]`
//!
//! Before the prompts, optionally pass `--experimental-tail N new.gb` or
//! `--experimental-kv table.bin new.gb` to test approximate prompt writes.

use std::path::PathBuf;

use gbf_bench::one_token::DMG_M_CYCLES_PER_SECOND;
use gbf_bench::stateful::load_state_checkpoint;
use gbf_bench::subword_demo::{
    expected_oracle_story, oracle_story_text, oracle_story_tiles, run_typed_subword_shell_session,
    subword_font_tiles,
};
use gbf_data::bpe::BpeModel;
use gbf_kernel::asm_impl_shell::{
    PromptExperiment, SUBWORD_SHELL_DEFAULT_RNG_SEED,
    build_state_subword_shell_rom_with_prompt_experiment,
};
use gbf_kernel::decode::SamplerConfig;
use gbf_kernel::state_model_ref::{IntStateLoweredModel, LogitPaging};

const TOP_K: u8 = 4;
const TEMPERATURE: f64 = 0.6;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err(
            "usage: verify-interactive-subword <ckpt_dir> <tokenizer.json> <n_gen> <prompt1> [prompt2 ...]"
                .into(),
        );
    }
    let ckpt_dir = PathBuf::from(&args[1]);
    let tokenizer_path = PathBuf::from(&args[2]);
    let n_gen: u8 = args[3].parse()?;
    // The experimental form must be explicit and cannot overwrite a ROM.
    let (experiment, prompts) = match args[4..].split_first() {
        Some((flag, rest)) if flag == "--experimental-kv" => {
            if rest.len() < 3 {
                return Err("expected --experimental-kv table.bin new.gb prompt ...".into());
            }
            (
                Some(gbf_bench::subword_demo::load_prompt_table(
                    &ckpt_dir,
                    rest[0].as_ref(),
                )?),
                &rest[2..],
            )
        }
        Some((flag, rest)) if flag == "--experimental-tail" => {
            if rest.len() < 3 {
                return Err("expected --experimental-tail N new.gb prompt ...".into());
            }
            (
                Some(PromptExperiment::ColdTail(rest[0].parse::<u8>()?)),
                &rest[2..],
            )
        }
        _ => (None, &args[4..]),
    };

    let bundle = load_state_checkpoint(&ckpt_dir)?;
    let topo = bundle.topology;
    if topo.logit_paging != LogitPaging::Paged {
        return Err("checkpoint must use paged wide-vocabulary logits".into());
    }
    let lowered = IntStateLoweredModel::lower(&bundle.checkpoint)?;
    let bpe = BpeModel::from_json(&std::fs::read_to_string(&tokenizer_path)?)?;
    if bpe.vocab_size() != topo.vocab {
        return Err(format!(
            "BPE vocab {} does not match checkpoint vocab {}",
            bpe.vocab_size(),
            topo.vocab
        )
        .into());
    }
    let id_bytes: Vec<Vec<u8>> = (0..topo.vocab)
        .map(|id| bpe.id_bytes(id as u16).expect("id in vocab").to_vec())
        .collect();
    let sampler =
        SamplerConfig::from_temperature(TOP_K, lowered.logit_dequant_step(), TEMPERATURE)?;
    let rom = build_state_subword_shell_rom_with_prompt_experiment(
        &lowered,
        &sampler,
        n_gen,
        &subword_font_tiles(),
        &id_bytes,
        bpe.merges(),
        SUBWORD_SHELL_DEFAULT_RNG_SEED,
        experiment,
    )?;
    match &rom.prompt_experiment {
        Some(PromptExperiment::ColdTail(n)) => {
            println!("EXPERIMENTAL cold prompt table with {n} contextual intermediate tokens");
        }
        Some(PromptExperiment::Distilled(_)) => {
            println!("EXPERIMENTAL distilled prompt table");
        }
        None => {}
    }

    println!(
        "ROM built: d{} ff{} blocks={} experts={} vocab={} banks={} lowering={:?} head={:?}",
        topo.d_model,
        topo.d_ff,
        topo.n_blocks,
        topo.n_experts,
        topo.vocab,
        rom.bank_count,
        rom.weight_lowering,
        rom.paged_head_storage,
    );
    println!(
        "  head_tiles={}/{} generated, driver_bytes={} (bank 0 end ${:04X}), ui_bank_bytes={}, tokenizer_bank_bytes={}",
        rom.generated_head_tiles,
        rom.head_tiles,
        rom.driver_bytes,
        0x0150 + rom.driver_bytes,
        rom.ui_bank_bytes,
        rom.tokenizer_bank_bytes,
    );

    let m_per_sec = DMG_M_CYCLES_PER_SECOND as f64;
    for prompt in prompts {
        let res =
            run_typed_subword_shell_session(&rom, &lowered, &sampler, &bpe, &id_bytes, prompt)?;
        if !res.all_gates_pass() {
            return Err(format!("PARITY GATE FAILED for prompt {prompt:?}: {res:#?}").into());
        }
        let gen_m = &res.generation.generation_m_cycles;
        let warm = &res.generation.warmup_m_cycles;
        let prefill = warm.iter().sum::<u64>();
        let first = res.tokenization_m_cycles + prefill + gen_m.first().copied().unwrap_or(0);
        println!(
            "  prefill_m={warm:?} prefill_s={:.3} start_to_first_s={:.3}",
            prefill as f64 / m_per_sec,
            first as f64 / m_per_sec,
        );
        let steady = if gen_m.len() > 1 {
            &gen_m[1..]
        } else {
            &gen_m[..]
        };
        let mean_s = steady.iter().map(|&c| c as f64).sum::<f64>()
            / (steady.len().max(1) as f64)
            / m_per_sec;
        let max_s = steady.iter().copied().max().unwrap_or(0) as f64 / m_per_sec;
        let min_s = steady.iter().copied().min().unwrap_or(0) as f64 / m_per_sec;
        let decoded: Vec<u8> = res
            .generation
            .device_sequence
            .iter()
            .flat_map(|&id| id_bytes[usize::from(id)].iter().copied())
            .collect();
        let decoded_str = String::from_utf8_lossy(&decoded);
        println!(
            "PASS prompt={prompt:?} bpe_ids={:?} tok_s={:.3} steady=[min={:.3}s mean={:.3}s max={:.3}s]",
            res.host_prompt_ids,
            res.tokenization_m_cycles as f64 / m_per_sec,
            min_s,
            mean_s,
            max_s,
        );
        println!("  device_ids={:?}", res.generation.device_sequence);
        println!("  output={decoded_str:?}");
        let page = expected_oracle_story(
            prompt.as_bytes(),
            &res.generation.device_sequence,
            &id_bytes,
        );
        println!(
            "  story page (VRAM == host mirror, sha256 {}):",
            res.generation.transcript_sha256
        );
        for line in oracle_story_text(&oracle_story_tiles(&page))
            .iter()
            .take(usize::from(page.line))
        {
            println!("    |{line:<18}|");
        }
        println!(
            "  the_end_ok={} returned_to_idle={} prompt_reset_ok={} steady_tokens={}",
            res.the_end_ok,
            res.returned_to_idle,
            res.prompt_reset_ok,
            steady.len()
        );
    }
    if rom.prompt_experiment.is_some() {
        use std::io::Write;
        std::fs::File::create_new(&args[6])?.write_all(&rom.rom)?;
    }
    Ok(())
}
