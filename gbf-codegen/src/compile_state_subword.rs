//! Production compiler path for the JOYP-driven recurrent subword cartridge.
//!
//! The benchmark crate may execute and measure this ROM, but it does not own
//! any import, lowering, or assembly step in this path.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use gbf_data::bpe::BpeModel;
use gbf_foundation::sha256;
use gbf_kernel::asm_impl_shell::{
    SUBWORD_FONT_BYTES, SUBWORD_NEWLINE_BYTE, SubwordShellRom,
    build_state_subword_shell_rom_with_seed,
};
use gbf_kernel::asm_impl_state::{
    PagedHeadStorage, S_RNG_ADDR, S_SAMPLED_ADDR, S_SAMPLED_HI_ADDR, WeightLowering,
};
use gbf_kernel::decode::{SamplerConfig, SamplerConfigError};
use gbf_kernel::state_model_ref::{
    HOPFIELD_INT_SEMANTICS_VERSION, HopfieldCheckpoint, IntStateLoweredModel, LogitPaging,
    StateTopology,
};
use serde::Serialize;

use crate::import_state_checkpoint::{StateCheckpointImportError, import_state_checkpoint};

pub const INTERACTIVE_SUBWORD_PROFILE: &str = "interactive-subword-dmg";
pub const INTERACTIVE_SUBWORD_BUILD_REPORT_SCHEMA: &str = "gbf_interactive_subword_build_report.v1";
pub const INTERACTIVE_SUBWORD_COMPILE_REQUEST_SCHEMA: &str =
    "gbf_interactive_subword_compile_request.v1";

/// The deployed cartridge's pinned defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct InteractiveSubwordCompileOptions {
    pub n_tokens: u8,
    pub top_k: u8,
    pub temperature: f64,
    pub rng_seed: u16,
}

impl Default for InteractiveSubwordCompileOptions {
    fn default() -> Self {
        Self {
            n_tokens: 24,
            top_k: 4,
            temperature: 0.6,
            rng_seed: 0x5EED,
        }
    }
}

/// Program-level admission check for the interactive subword profile.
///
/// Dense paged-vocabulary checkpoints are always admitted. Production MoE
/// checkpoints must be `d_model = 192`, `d_ff in {384, 512}`,
/// `state_slots = 192`, `4 <= n_blocks <= 8` (the 5-block champion MoE
/// included), `2 <= n_experts <= 28`, `vocab in {1024, 2048}`, paged logits.
///
/// This is the compiler IR's admission rule. The ROM backend applies the same
/// geometry gate in
/// `gbf_kernel::asm_impl_shell::is_supported_interactive_subword_topology`
/// and fails loud at the ROM stage on anything it cannot emit (including
/// Hopfield geometries its fixed kernels cannot encode), never silently.
#[must_use]
pub fn is_admissible_interactive_subword_topology(t: StateTopology) -> bool {
    if t.logit_paging != LogitPaging::Paged {
        return false;
    }
    if !t.is_moe() {
        return true;
    }
    t.d_model == 192
        && matches!(t.d_ff, 384 | 512)
        && t.state_slots == 192
        && (4..=8).contains(&t.n_blocks)
        && (2..=28).contains(&t.n_experts)
        && matches!(t.vocab, 1024 | 2048)
}

/// Program facts of the optional split-head binary-key Hopfield memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HopfieldProgramFacts {
    pub int_semantics: &'static str,
    pub cache_len: usize,
    pub key_bits: usize,
    pub val_dim: usize,
    pub n_heads: usize,
    pub lut_units: u32,
    pub write_after_block: usize,
    pub read_after_blocks: Vec<usize>,
}

impl HopfieldProgramFacts {
    #[must_use]
    pub fn from_checkpoint(h: &HopfieldCheckpoint) -> Self {
        Self {
            int_semantics: HOPFIELD_INT_SEMANTICS_VERSION,
            cache_len: h.geometry.cache_len,
            key_bits: h.geometry.key_bits,
            val_dim: h.geometry.val_dim,
            n_heads: h.geometry.n_heads,
            lut_units: h.geometry.lut_units,
            write_after_block: h.write_after_block,
            read_after_blocks: h.read_after_blocks(),
        }
    }
}

/// Narrow, truthful IR for the model class this backend actually accepts.
///
/// This is intentionally not `DenseBigramProgram` and not a fabricated
/// `GbInferIR`: it represents recurrent state, wide u16 token ids, byte-BPE,
/// on-device prefill/generation, and the JOYP shell directly.
#[derive(Debug, Clone)]
pub struct StatefulSubwordProgram {
    pub topology: StateTopology,
    pub id_bytes: Vec<Vec<u8>>,
    pub merges: Vec<(u16, u16)>,
    pub max_token_bytes: usize,
    /// Optional split-head binary-key Hopfield memory carried by the export.
    pub hopfield: Option<HopfieldProgramFacts>,
}

impl StatefulSubwordProgram {
    fn from_tokenizer(
        topology: StateTopology,
        hopfield: Option<&HopfieldCheckpoint>,
        tokenizer: &BpeModel,
    ) -> Result<Self, InteractiveSubwordCompileError> {
        if !is_admissible_interactive_subword_topology(topology) {
            return Err(InteractiveSubwordCompileError::UnsupportedProgram {
                reason: format!(
                    "interactive subword profile requires a dense paged-vocabulary recurrent checkpoint \
                     or production MoE paged checkpoint (d192/ff in {{384, 512}}/slots192/4..=8blk, 2<=E<=28, V in {{1024, 2048}}); \
                     got d_model={} d_ff={} slots={} blocks={} experts={} vocab={} paging={:?}",
                    topology.d_model,
                    topology.d_ff,
                    topology.state_slots,
                    topology.n_blocks,
                    topology.n_experts,
                    topology.vocab,
                    topology.logit_paging,
                ),
            });
        }
        if tokenizer.vocab_size() != topology.vocab {
            return Err(InteractiveSubwordCompileError::UnsupportedProgram {
                reason: format!(
                    "tokenizer vocab {} does not match checkpoint vocab {}",
                    tokenizer.vocab_size(),
                    topology.vocab
                ),
            });
        }
        let id_bytes = (0..topology.vocab)
            .map(|id| {
                tokenizer
                    .id_bytes(id as u16)
                    .expect("id is inside validated tokenizer vocab")
                    .to_vec()
            })
            .collect();
        Ok(Self {
            topology,
            id_bytes,
            merges: tokenizer.merges().to_vec(),
            max_token_bytes: tokenizer.max_token_len(),
            hopfield: hopfield.map(HopfieldProgramFacts::from_checkpoint),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordCompileRequest {
    pub schema: &'static str,
    pub profile: &'static str,
    pub checkpoint_export: String,
    pub tokenizer: String,
    pub options: InteractiveSubwordCompileOptions,
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordArtifactFacts {
    pub checkpoint_schema: String,
    pub trainer_git_sha: Option<String>,
    pub checkpoint_manifest_sha256: String,
    pub tensors_verified_sha256: usize,
    pub tokenizer_format: String,
    pub tokenizer_sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatefulSubwordProgramFacts {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_blocks: usize,
    pub state_slots: usize,
    pub n_experts: usize,
    pub router_kind: &'static str,
    pub vocab: usize,
    pub token_id_width_bits: u8,
    pub tokenizer_merges: usize,
    pub max_token_bytes: usize,
    pub operations: Vec<&'static str>,
    /// Present only for Hopfield-memory exports (omitted from the report JSON
    /// otherwise, so pre-Hopfield build reports are byte-identical).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hopfield: Option<HopfieldProgramFacts>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordSamplerFacts {
    pub top_k: u8,
    pub requested_temperature: f64,
    pub effective_temperature: f64,
    pub scale_q16: u16,
    pub rng: &'static str,
    pub rng_seed: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordRomFacts {
    pub sha256: String,
    pub rom_bytes: usize,
    pub bank_count: u16,
    pub rom_size: String,
    pub cartridge: &'static str,
    pub cartridge_ram_bytes: usize,
    pub driver_bytes: usize,
    pub ui_bank_bytes: usize,
    pub tokenizer_bank_bytes: usize,
    pub table_bytes: usize,
    pub weight_lowering: &'static str,
    pub paged_head_storage: &'static str,
    pub prompt_capacity_bytes: u8,
    pub generation_tokens: u8,
    pub idle_pc: u16,
    pub tokenize_done_pc: u16,
    pub warm_boundary_pc: u16,
    pub forward_pass_pc: u16,
    pub token_boundary_pc: u16,
    pub generation_done_pc: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordStageCoverage {
    pub real_dataflow: Vec<&'static str>,
    pub not_wired: Vec<&'static str>,
    pub notes: Vec<&'static str>,
}

impl InteractiveSubwordStageCoverage {
    fn current(lowering: WeightLowering, is_moe: bool) -> Self {
        let program_stage = if is_moe {
            "StatefulSubwordProgram construction (MoE recurrent + byte-BPE)"
        } else {
            "StatefulSubwordProgram construction (dense recurrent + byte-BPE)"
        };
        let backend_stage = match lowering {
            WeightLowering::V3 => "V3 weights-as-code stateful subword backend",
            WeightLowering::V2Dispatch => "V2Dispatch base-81 stateful subword backend",
            WeightLowering::TmacPacked => "TmacPacked Gray-order T-MAC stateful subword backend",
        };
        Self {
            real_dataflow: vec![
                "import_state_checkpoint (manifest topology + per-tensor sha256)",
                program_stage,
                "IntStateLoweredModel integer lowering",
                "WRAM and SramFull wide-head storage planning",
                backend_stage,
                "gbf-asm MBC5+RAM ROM assembly",
            ],
            not_wired: vec![
                "generic Stage 0 ArtifactView validation",
                "generic GbInferIR lowering",
                "generic window / overlay / arena scheduling",
                "generic stage cache",
            ],
            notes: vec![
                "The model-class IR is deliberately narrow; no generic compiler products are fabricated.",
                "The benchmark crate consumes the compiler output only for emulator and latency gates.",
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct InteractiveSubwordBuildReport {
    pub schema: &'static str,
    pub bead: &'static str,
    pub profile: &'static str,
    pub compiler_crate: &'static str,
    pub compiler_version: &'static str,
    pub compiler_git_revision: Option<&'static str>,
    pub artifact: InteractiveSubwordArtifactFacts,
    pub program: StatefulSubwordProgramFacts,
    pub sampler: InteractiveSubwordSamplerFacts,
    pub rom: InteractiveSubwordRomFacts,
    pub stage_coverage: InteractiveSubwordStageCoverage,
}

#[derive(Debug, Clone)]
pub struct CompiledInteractiveSubword {
    pub rom: SubwordShellRom,
    pub lowered_model: IntStateLoweredModel,
    pub program: StatefulSubwordProgram,
    pub request: InteractiveSubwordCompileRequest,
    pub report: InteractiveSubwordBuildReport,
}

#[derive(Debug)]
pub enum InteractiveSubwordCompileError {
    Import(StateCheckpointImportError),
    Io { path: PathBuf, reason: String },
    Tokenizer(String),
    UnsupportedProgram { reason: String },
    Lowering(String),
    Sampler(SamplerConfigError),
    Rom(gbf_kernel::asm_impl_model::ModelRomError),
    Serialize(String),
}

impl fmt::Display for InteractiveSubwordCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(error) => write!(f, "state checkpoint import: {error}"),
            Self::Io { path, reason } => write!(f, "io {}: {reason}", path.display()),
            Self::Tokenizer(reason) => write!(f, "tokenizer: {reason}"),
            Self::UnsupportedProgram { reason } => write!(f, "program: {reason}"),
            Self::Lowering(reason) => write!(f, "integer lowering: {reason}"),
            Self::Sampler(error) => write!(f, "sampler: {error}"),
            Self::Rom(error) => write!(f, "ROM backend: {error}"),
            Self::Serialize(reason) => write!(f, "output serialization: {reason}"),
        }
    }
}

impl Error for InteractiveSubwordCompileError {}

impl From<StateCheckpointImportError> for InteractiveSubwordCompileError {
    fn from(error: StateCheckpointImportError) -> Self {
        Self::Import(error)
    }
}

impl From<SamplerConfigError> for InteractiveSubwordCompileError {
    fn from(error: SamplerConfigError) -> Self {
        Self::Sampler(error)
    }
}

impl From<gbf_kernel::asm_impl_model::ModelRomError> for InteractiveSubwordCompileError {
    fn from(error: gbf_kernel::asm_impl_model::ModelRomError) -> Self {
        Self::Rom(error)
    }
}

fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> InteractiveSubwordCompileError {
    let path = path.to_path_buf();
    move |error| InteractiveSubwordCompileError::Io {
        path,
        reason: error.to_string(),
    }
}

/// Build the byte-indexed 8x8 font embedded in the production cartridge.
#[must_use]
pub fn subword_font_tiles() -> Vec<u8> {
    const NEWLINE_GLYPH: [u8; 16] = [
        0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x12, 0x12, 0x3E, 0x3E, 0x10, 0x10, 0x00, 0x00, 0x00,
        0x00,
    ];
    let font = gbf_runtime::text::font_bytes();
    let mut out = Vec::with_capacity(SUBWORD_FONT_BYTES);
    for byte in 0..128u8 {
        if byte == SUBWORD_NEWLINE_BYTE {
            out.extend_from_slice(&NEWLINE_GLYPH);
        } else if (0x20..0x7F).contains(&byte) {
            let ascii = byte as usize;
            out.extend_from_slice(&font[ascii * 16..ascii * 16 + 16]);
        } else {
            out.extend_from_slice(&[0u8; 16]);
        }
    }
    out
}

fn storage_name(storage: PagedHeadStorage) -> &'static str {
    match storage {
        PagedHeadStorage::WramStreamed => "WramStreamed",
        PagedHeadStorage::SramFull => "SramFull",
    }
}

fn lowering_name(lowering: WeightLowering) -> &'static str {
    match lowering {
        WeightLowering::V3 => "V3",
        WeightLowering::V2Dispatch => "V2Dispatch",
        WeightLowering::TmacPacked => "TmacPacked",
    }
}

/// Compile a verified recurrent export and tokenizer into the interactive ROM.
pub fn compile_interactive_subword(
    checkpoint_export: &Path,
    tokenizer_path: &Path,
    options: &InteractiveSubwordCompileOptions,
) -> Result<CompiledInteractiveSubword, InteractiveSubwordCompileError> {
    let bundle = import_state_checkpoint(checkpoint_export)?;
    let tokenizer_bytes = std::fs::read(tokenizer_path).map_err(io_error(tokenizer_path))?;
    let tokenizer_json: serde_json::Value = serde_json::from_slice(&tokenizer_bytes)
        .map_err(|error| InteractiveSubwordCompileError::Tokenizer(error.to_string()))?;
    let tokenizer_format = tokenizer_json["format"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    if tokenizer_format != "gbllm_bpe.v2" {
        return Err(InteractiveSubwordCompileError::Tokenizer(format!(
            "unexpected format {tokenizer_format:?}"
        )));
    }
    let tokenizer_text = std::str::from_utf8(&tokenizer_bytes)
        .map_err(|error| InteractiveSubwordCompileError::Tokenizer(error.to_string()))?;
    let tokenizer = BpeModel::from_json(tokenizer_text)
        .map_err(|error| InteractiveSubwordCompileError::Tokenizer(error.to_string()))?;
    let program = StatefulSubwordProgram::from_tokenizer(
        bundle.topology,
        bundle.checkpoint.hopfield(),
        &tokenizer,
    )?;
    let lowered_model = IntStateLoweredModel::lower(&bundle.checkpoint)
        .map_err(|error| InteractiveSubwordCompileError::Lowering(error.to_string()))?;
    // A Hopfield memory is lowered by the LR35902 backend (KV ring in MBC5
    // SRAM banks 1..2, dedicated retrieval bank, prefix-only prompt prefill);
    // geometries its fixed kernels cannot encode fail at ROM planning.
    let sampler = SamplerConfig::from_temperature(
        options.top_k,
        lowered_model.logit_dequant_step(),
        options.temperature,
    )?;
    let rom = build_state_subword_shell_rom_with_seed(
        &lowered_model,
        &sampler,
        options.n_tokens,
        &subword_font_tiles(),
        &program.id_bytes,
        &program.merges,
        options.rng_seed,
    )?;

    let request = InteractiveSubwordCompileRequest {
        schema: INTERACTIVE_SUBWORD_COMPILE_REQUEST_SCHEMA,
        profile: INTERACTIVE_SUBWORD_PROFILE,
        checkpoint_export: checkpoint_export.display().to_string(),
        tokenizer: tokenizer_path.display().to_string(),
        options: *options,
    };
    let topology = program.topology;
    let report = InteractiveSubwordBuildReport {
        schema: INTERACTIVE_SUBWORD_BUILD_REPORT_SCHEMA,
        bead: "bd-3mi",
        profile: INTERACTIVE_SUBWORD_PROFILE,
        compiler_crate: env!("CARGO_PKG_NAME"),
        compiler_version: env!("CARGO_PKG_VERSION"),
        compiler_git_revision: option_env!("GBF_COMPILER_GIT_REVISION"),
        artifact: InteractiveSubwordArtifactFacts {
            checkpoint_schema: bundle.manifest_schema,
            trainer_git_sha: (!bundle.manifest_git_sha.is_empty())
                .then_some(bundle.manifest_git_sha),
            checkpoint_manifest_sha256: bundle.manifest_sha256,
            tensors_verified_sha256: bundle.tensors_verified,
            tokenizer_format,
            tokenizer_sha256: sha256(&tokenizer_bytes).to_hex(),
        },
        program: StatefulSubwordProgramFacts {
            d_model: topology.d_model,
            d_ff: topology.d_ff,
            n_blocks: topology.n_blocks,
            state_slots: topology.state_slots,
            n_experts: topology.n_experts,
            router_kind: lowered_model.router_kind_name(),
            vocab: topology.vocab,
            token_id_width_bits: 16,
            tokenizer_merges: program.merges.len(),
            max_token_bytes: program.max_token_bytes,
            operations: vec![
                "JOYP prompt entry",
                "byte-BPE tokenization",
                "recurrent prefill",
                "integer stateful forward",
                "top-k temperature sampling",
                "u16 token feedback",
                "literal-byte transcript render",
            ],
            hopfield: program.hopfield.clone(),
        },
        sampler: InteractiveSubwordSamplerFacts {
            top_k: sampler.k(),
            requested_temperature: options.temperature,
            effective_temperature: sampler
                .effective_temperature(lowered_model.logit_dequant_step()),
            scale_q16: sampler.scale_q16(),
            rng: "XorShift16(7,9,8)",
            rng_seed: rom.rng_seed,
        },
        rom: InteractiveSubwordRomFacts {
            sha256: sha256(&rom.rom).to_hex(),
            rom_bytes: rom.rom.len(),
            bank_count: rom.bank_count,
            rom_size: format!("{:?}", rom.rom_size),
            cartridge: if rom.rom[0x0147] == 0x1A {
                "MBC5+RAM"
            } else {
                "MBC5"
            },
            cartridge_ram_bytes: match rom.rom[0x0149] {
                0x02 => 8 * 1024,
                0x03 => 32 * 1024,
                _ => 0,
            },
            driver_bytes: rom.driver_bytes,
            ui_bank_bytes: rom.ui_bank_bytes,
            tokenizer_bank_bytes: rom.tokenizer_bank_bytes,
            table_bytes: rom.table_bytes,
            weight_lowering: lowering_name(rom.weight_lowering),
            paged_head_storage: storage_name(rom.paged_head_storage),
            prompt_capacity_bytes: gbf_kernel::asm_impl_shell::SUBWORD_SHELL_PROMPT_CAP,
            generation_tokens: rom.n_gen_tokens,
            idle_pc: rom.idle_pc,
            tokenize_done_pc: rom.tokenize_done_pc,
            warm_boundary_pc: rom.warm_boundary_pc,
            forward_pass_pc: rom.forward_pass_pc,
            token_boundary_pc: rom.token_boundary_pc,
            generation_done_pc: rom.gen_done_pc,
        },
        stage_coverage: InteractiveSubwordStageCoverage::current(
            rom.weight_lowering,
            topology.is_moe(),
        ),
    };

    Ok(CompiledInteractiveSubword {
        rom,
        lowered_model,
        program,
        request,
        report,
    })
}

/// RGBDS-compatible symbols used by the debugger acceptance harness.
#[must_use]
pub fn interactive_subword_symbols(rom: &SubwordShellRom) -> String {
    format!(
        "00:{:04x} subword_shell_idle\n\
         00:{:04x} subword_tokenize_done\n\
         00:{:04x} subword_warm_boundary\n\
         00:{:04x} subword_forward_pass\n\
         00:{:04x} subword_token_boundary\n\
         00:{:04x} subword_generation_done\n\
         00:{:04x} subword_prompt_bytes\n\
         00:{:04x} subword_prompt_byte_len\n\
         00:{:04x} subword_prompt_token_ids\n\
         00:{:04x} subword_prompt_token_len\n\
         00:{S_RNG_ADDR:04x} subword_rng\n\
         00:{S_SAMPLED_ADDR:04x} subword_sampled_lo\n\
         00:{S_SAMPLED_HI_ADDR:04x} subword_sampled_hi\n\
         00:{:04x} subword_ui_tick\n\
         00:{:04x} subword_ui_state\n\
         00:{:04x} subword_ui_phase\n\
         00:{:04x} subword_story_line\n\
         00:{:04x} subword_story_col\n\
         00:{:04x} subword_ui_tel_routed\n\
         00:{:04x} subword_ui_tel_experts\n\
         00:{:04x} subword_ui_beats\n\
         00:{:04x} subword_ui_meter_px\n",
        rom.idle_pc,
        rom.tokenize_done_pc,
        rom.warm_boundary_pc,
        rom.forward_pass_pc,
        rom.token_boundary_pc,
        rom.gen_done_pc,
        rom.prompt_bytes_addr,
        rom.prompt_byte_len_addr,
        rom.prompt_ids_addr,
        rom.prompt_token_len_addr,
        rom.driver_labels.get("ui_tick").copied().unwrap_or(0),
        rom.oracle_wram.state,
        rom.oracle_wram.phase,
        rom.oracle_wram.line,
        rom.oracle_wram.col,
        rom.oracle_wram.tel_routed,
        rom.oracle_wram.tel_exp,
        rom.oracle_wram.beats,
        rom.oracle_wram.px,
    )
}

#[derive(Debug, Clone)]
pub struct InteractiveSubwordBuildOutputs {
    pub rom_path: PathBuf,
    pub symbols_path: PathBuf,
    pub report_path: PathBuf,
    pub request_path: PathBuf,
}

/// Write the compiler-owned output packet into `out_dir`.
pub fn write_interactive_subword_outputs(
    compiled: &CompiledInteractiveSubword,
    out_dir: &Path,
) -> Result<InteractiveSubwordBuildOutputs, InteractiveSubwordCompileError> {
    std::fs::create_dir_all(out_dir).map_err(io_error(out_dir))?;
    let rom_path = out_dir.join("rom.gb");
    let symbols_path = out_dir.join("rom.sym");
    let report_path = out_dir.join("build_report.json");
    let request_path = out_dir.join("compile_request.json");
    std::fs::write(&rom_path, &compiled.rom.rom).map_err(io_error(&rom_path))?;
    std::fs::write(&symbols_path, interactive_subword_symbols(&compiled.rom))
        .map_err(io_error(&symbols_path))?;
    let report = serde_json::to_vec_pretty(&compiled.report)
        .map_err(|error| InteractiveSubwordCompileError::Serialize(error.to_string()))?;
    std::fs::write(&report_path, report).map_err(io_error(&report_path))?;
    let request = serde_json::to_vec_pretty(&compiled.request)
        .map_err(|error| InteractiveSubwordCompileError::Serialize(error.to_string()))?;
    std::fs::write(&request_path, request).map_err(io_error(&request_path))?;
    Ok(InteractiveSubwordBuildOutputs {
        rom_path,
        symbols_path,
        report_path,
        request_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployed_options_are_pinned() {
        assert_eq!(
            InteractiveSubwordCompileOptions::default(),
            InteractiveSubwordCompileOptions {
                n_tokens: 24,
                top_k: 4,
                temperature: 0.6,
                rng_seed: 0x5EED,
            }
        );
    }

    #[test]
    fn compiler_owns_the_exact_subword_font_asset() {
        let font = subword_font_tiles();
        assert_eq!(font.len(), SUBWORD_FONT_BYTES);
        let newline = usize::from(SUBWORD_NEWLINE_BYTE) * 16;
        assert!(font[newline..newline + 16].iter().any(|&byte| byte != 0));
    }

    #[test]
    fn compile_request_json_shape_is_pinned() {
        let request = InteractiveSubwordCompileRequest {
            schema: INTERACTIVE_SUBWORD_COMPILE_REQUEST_SCHEMA,
            profile: INTERACTIVE_SUBWORD_PROFILE,
            checkpoint_export: "/artifact/ckpt".to_string(),
            tokenizer: "/artifact/tokenizer.json".to_string(),
            options: InteractiveSubwordCompileOptions::default(),
        };
        assert_eq!(
            serde_json::to_value(request).expect("request serializes"),
            serde_json::json!({
                "schema": "gbf_interactive_subword_compile_request.v1",
                "profile": "interactive-subword-dmg",
                "checkpoint_export": "/artifact/ckpt",
                "tokenizer": "/artifact/tokenizer.json",
                "options": {
                    "n_tokens": 24,
                    "top_k": 4,
                    "temperature": 0.6,
                    "rng_seed": 24301
                }
            })
        );
    }

    /// Build a valid 1024-token gbllm_bpe.v2 artifact.
    fn write_test_tokenizer_1024(tok_path: &Path) {
        let mut merges = Vec::with_capacity(1024 - 256);
        let mut id_bytes_hex = serde_json::Map::with_capacity(1024);
        for b in 0..=u8::MAX {
            id_bytes_hex.insert(b.to_string(), serde_json::json!(format!("{b:02x}")));
        }
        for rank in 0..(1024 - 256) {
            let a = (rank / 256) as u16;
            let b = (rank % 256) as u16;
            merges.push((a, b));
            id_bytes_hex.insert(
                (256 + rank).to_string(),
                serde_json::json!(format!("{:02x}{:02x}", a as u8, b as u8)),
            );
        }
        let tok_doc = serde_json::json!({
            "format": "gbllm_bpe.v2",
            "base_vocab": 256,
            "vocab_size": 1024,
            "merges": merges,
            "id_bytes_hex": id_bytes_hex,
        });
        std::fs::write(
            tok_path,
            serde_json::to_vec(&tok_doc).expect("serialize tokenizer"),
        )
        .expect("write tokenizer");
    }

    #[test]
    fn program_admission_accepts_4_to_8_block_production_moe_and_covers_the_backend_gate() {
        let five = StateTopology {
            n_experts: 27,
            n_blocks: 5,
            ..StateTopology::D192_MOE
        };
        for n_blocks in 4..=8 {
            assert!(is_admissible_interactive_subword_topology(StateTopology {
                n_blocks,
                ..five
            }));
        }
        for n_blocks in [3, 9] {
            assert!(!is_admissible_interactive_subword_topology(StateTopology {
                n_blocks,
                ..five
            }));
        }
        assert!(!is_admissible_interactive_subword_topology(StateTopology {
            logit_paging: LogitPaging::SinglePage,
            ..five
        }));
        // Every topology the ROM backend accepts is admitted by the program
        // rule (the program rule is the superset; the backend widens later).
        for n_blocks in 1..=10 {
            for n_experts in [1, 2, 8, 27, 28, 29] {
                for vocab in [512, 1024, 2048] {
                    let t = StateTopology {
                        n_blocks,
                        n_experts,
                        vocab,
                        ..StateTopology::D192_MOE
                    };
                    if gbf_kernel::asm_impl_shell::is_supported_interactive_subword_topology(t) {
                        assert!(is_admissible_interactive_subword_topology(t), "{t:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn hopfield_program_facts_serialize_only_when_present() {
        let h = gbf_kernel::state_model_ref::synthetic_hopfield_checkpoint(
            192,
            gbf_kernel::state_model_ref::HopfieldGeometry::CHAMPION,
            2,
            &[2, 4],
            1,
        );
        let facts = HopfieldProgramFacts::from_checkpoint(&h);
        assert_eq!(
            serde_json::to_value(&facts).expect("serializes"),
            serde_json::json!({
                "int_semantics": "hopfield-int-semantics.v1",
                "cache_len": 128,
                "key_bits": 192,
                "val_dim": 48,
                "n_heads": 4,
                "lut_units": 32,
                "write_after_block": 2,
                "read_after_blocks": [2, 4],
            })
        );
        let mut program = StatefulSubwordProgramFacts {
            d_model: 192,
            d_ff: 384,
            n_blocks: 5,
            state_slots: 192,
            n_experts: 27,
            router_kind: "ternary_norm",
            vocab: 1024,
            token_id_width_bits: 16,
            tokenizer_merges: 768,
            max_token_bytes: 2,
            operations: vec![],
            hopfield: None,
        };
        let without = serde_json::to_value(&program).expect("serializes");
        assert!(
            without.get("hopfield").is_none(),
            "absent field keeps report shape"
        );
        program.hopfield = Some(facts);
        let with = serde_json::to_value(&program).expect("serializes");
        assert_eq!(
            with["hopfield"]["read_after_blocks"],
            serde_json::json!([2, 4])
        );
    }

    #[test]
    fn compiles_champion_shaped_hopfield_export_end_to_end() {
        let topo = StateTopology {
            n_experts: 2,
            n_blocks: 5,
            ..StateTopology::D192_MOE
        };
        let ck = gbf_kernel::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint(topo, 41)
            .with_hopfield(gbf_kernel::state_model_ref::synthetic_hopfield_checkpoint(
                192,
                gbf_kernel::state_model_ref::HopfieldGeometry::CHAMPION,
                2,
                &[2, 4],
                41,
            ))
            .expect("hopfield attaches");
        let root = tempfile::tempdir().expect("tempdir");
        let ckpt_dir = root.path().join("ckpt");
        let out_dir = root.path().join("out");
        let tok_path = root.path().join("tokenizer.json");
        std::fs::create_dir_all(&ckpt_dir).expect("create ckpt dir");
        crate::import_state_checkpoint::write_synthetic_ternary_norm_moe_export(&ckpt_dir, &ck)
            .expect("write synthetic hopfield export");
        write_test_tokenizer_1024(&tok_path);
        let compiled = compile_interactive_subword(
            &ckpt_dir,
            &tok_path,
            &InteractiveSubwordCompileOptions::default(),
        )
        .expect("Hopfield export compiles to an interactive cartridge");
        assert!(compiled.lowered_model.hopfield.is_some());
        assert!(compiled.rom.hopfield_bank.is_some());
        assert!(compiled.rom.layout.hopfield.is_some());
        let outputs = write_interactive_subword_outputs(&compiled, &out_dir).expect("outputs");
        let report: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&outputs.report_path).expect("read report"),
        )
        .expect("parse report");
        assert_eq!(report["rom"]["cartridge"], "MBC5+RAM");
        assert_eq!(report["rom"]["cartridge_ram_bytes"], 32 * 1024);
        assert_eq!(
            report["program"]["hopfield"]["int_semantics"],
            HOPFIELD_INT_SEMANTICS_VERSION
        );
        assert!(report["rom"]["bank_count"].as_u64().unwrap() <= 512);
    }

    #[test]
    fn compiles_synthetic_ternary_norm_moe_export_and_reports_tmac_packed() {
        let topo = StateTopology {
            n_experts: 2,
            ..StateTopology::D192_MOE
        };
        let ck = gbf_kernel::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint(topo, 31);
        let uniq = format!(
            "gbf-codegen-tmac-moe-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(uniq);
        let ckpt_dir = root.join("ckpt");
        let out_dir = root.join("out");
        let tok_path = root.join("tokenizer.json");
        std::fs::create_dir_all(&ckpt_dir).expect("create ckpt dir");
        crate::import_state_checkpoint::write_synthetic_ternary_norm_moe_export(&ckpt_dir, &ck)
            .expect("write synthetic ternary_norm export");

        write_test_tokenizer_1024(&tok_path);

        let opts = InteractiveSubwordCompileOptions {
            n_tokens: 4,
            top_k: 4,
            temperature: 0.6,
            rng_seed: 0x5EED,
        };
        let compiled = compile_interactive_subword(&ckpt_dir, &tok_path, &opts)
            .expect("compile ternary_norm MoE interactive subword cartridge");
        let outputs =
            write_interactive_subword_outputs(&compiled, &out_dir).expect("write compiler outputs");
        let report_text = std::fs::read_to_string(&outputs.report_path).expect("read build report");
        let report: serde_json::Value =
            serde_json::from_str(&report_text).expect("parse build report");
        assert_eq!(report["program"]["n_experts"], 2);
        assert_eq!(report["program"]["router_kind"], "ternary_norm");
        assert_eq!(report["rom"]["weight_lowering"], "TmacPacked");
        assert_eq!(report["rom"]["paged_head_storage"], "SramFull");
        assert_eq!(report["rom"]["cartridge"], "MBC5+RAM");
        assert_eq!(report["rom"]["cartridge_ram_bytes"], 8192);
        assert!(
            report["rom"]["bank_count"].as_u64().unwrap() <= 512,
            "bank_count={}",
            report["rom"]["bank_count"]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
