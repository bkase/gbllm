//! Integer features for experiments/vsa-memory/associative_probe.py.
//! Each input row is a fresh stream of little-endian u16 IDs. For each
//! prediction starting at the last prompt input, write the final normalized
//! activation (signed bytes) then vocabulary logits (little-endian f32 nats).
use gbf_bench::stateful::load_state_checkpoint;
use gbf_bench::subword_demo::experimental_prompt_step;
use gbf_kernel::state_model_ref::IntStateLoweredModel;
use std::io::{Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, ckpt, width, prompt, tail] = args.as_slice() else {
        return Err("expected ckpt_dir row_width prompt_length exact|tail_length".into());
    };
    let width = width.parse::<usize>()?;
    let prompt = prompt.parse::<usize>()?;
    let experiment = if tail == "exact" {
        None
    } else if let Some(path) = tail.strip_prefix("kv=") {
        Some(gbf_bench::subword_demo::load_prompt_table(
            ckpt.as_ref(),
            path.as_ref(),
        )?)
    } else {
        Some(gbf_kernel::asm_impl_shell::PromptExperiment::ColdTail(
            tail.parse()?,
        ))
    };
    if !(1..=4096).contains(&width) || !(1..=width).contains(&prompt) {
        return Err("need 1 <= prompt_length <= row_width <= 4096".into());
    }
    let bundle = load_state_checkpoint(std::path::Path::new(ckpt))?;
    let model = IntStateLoweredModel::lower(&bundle.checkpoint)?;
    if model.topology.d_model != 192
        || model.topology.vocab != 1024
        || model.hopfield.as_ref().map(|h| h.geometry)
            != Some(gbf_kernel::state_model_ref::HopfieldGeometry::CHAMPION)
    {
        return Err("probe requires a d192 V1024 Hopfield model".into());
    }
    let mut input = Vec::new();
    std::io::stdin().lock().read_to_end(&mut input)?;
    if input.is_empty() || !input.len().is_multiple_of(width * 2) {
        return Err("expected whole input rows".into());
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let scale = model.logit_dequant_step();
    for row in input.chunks_exact(width * 2) {
        let mut state = model.zero_state();
        let mut ring = model.new_hopfield_state().unwrap();
        for (i, bytes) in row.chunks_exact(2).enumerate() {
            let id = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
            if id >= model.topology.vocab {
                return Err("token outside vocabulary".into());
            }
            if let Some(mode) = experiment
                .as_ref()
                .filter(|m| prompt.saturating_sub(i + 1) > usize::from(m.tail()))
            {
                experimental_prompt_step(&model, id, &mut state, &mut ring, mode);
                continue;
            }
            let trace = model.step(id, &mut state, Some(&mut ring));
            if i + 1 >= prompt {
                for q in trace.final_q {
                    out.write_all(&i8::try_from(q)?.to_le_bytes())?;
                }
                for logit in trace.logit_pages.iter().flatten() {
                    out.write_all(&((f64::from(*logit) * scale) as f32).to_le_bytes())?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}
