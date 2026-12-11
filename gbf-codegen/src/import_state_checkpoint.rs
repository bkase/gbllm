//! Import the recurrent state-checkpoint artifacts consumed by deployable ROMs.
//!
//! This is a compiler boundary, not benchmark infrastructure: every tensor is
//! resolved through the manifest and SHA-256 checked before model lowering.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use gbf_foundation::sha256;
use gbf_kernel::model_ref::TernaryLayer;
use gbf_kernel::state_model_ref::{
    BlockFfn, HOPFIELD_EXP_LUT_LEN, HopfieldCheckpoint, HopfieldGeometry, HopfieldReaderCheckpoint,
    LogitPaging, LowRankRouter, StateCheckpoint, StateMoeRouter, StateTopology, TernaryNormRouter,
};

/// Dense recurrent checkpoint schema emitted by the hardened-export bridge.
pub const DENSE_STATE_CHECKPOINT_SCHEMA: &str = "f_s5_state_checkpoint_export.v1";
/// Top-1 MoE recurrent checkpoint schema emitted by the S8 bridge.
pub const MOE_STATE_CHECKPOINT_SCHEMA: &str = "f_s8_moe_state_checkpoint_export.v2";

/// Keys accepted inside the optional top-level `"hopfield"` manifest block
/// (either schema). Exports without the block import exactly as before.
const HOPFIELD_MANIFEST_KEYS: [&str; 12] = [
    "cache_len",
    "key_bits",
    "val_dim",
    "n_heads",
    "lut_units",
    "write_after_block",
    "read_after_blocks",
    "exp_lut_u8",
    "writer",
    "readers",
    "retrieval",
    "include_self",
];

/// Loaded stateful checkpoint plus verified provenance facts.
#[derive(Debug)]
pub struct StateCheckpointBundle {
    pub checkpoint: StateCheckpoint,
    pub topology: StateTopology,
    pub manifest_schema: String,
    pub manifest_git_sha: String,
    pub manifest_sha256: String,
    pub tensors_verified: usize,
}

#[derive(Debug)]
pub enum StateCheckpointImportError {
    Io { path: PathBuf, reason: String },
    Manifest { reason: String },
    ShaMismatch { tensor: String },
    Model(String),
}

impl fmt::Display for StateCheckpointImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(f, "io {}: {reason}", path.display()),
            Self::Manifest { reason } => write!(f, "manifest: {reason}"),
            Self::ShaMismatch { tensor } => write!(f, "sha256 mismatch for tensor {tensor}"),
            Self::Model(reason) => write!(f, "model: {reason}"),
        }
    }
}

impl Error for StateCheckpointImportError {}

/// Load and integrity-check a dense or MoE recurrent checkpoint export.
pub fn import_state_checkpoint(
    export_dir: &Path,
) -> Result<StateCheckpointBundle, StateCheckpointImportError> {
    let manifest_path = export_dir.join("manifest.json");
    let manifest_bytes =
        std::fs::read(&manifest_path).map_err(|e| StateCheckpointImportError::Io {
            path: manifest_path.clone(),
            reason: e.to_string(),
        })?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        StateCheckpointImportError::Manifest {
            reason: e.to_string(),
        }
    })?;
    let schema = manifest["schema"].as_str().unwrap_or_default().to_string();
    let is_moe_schema = match schema.as_str() {
        DENSE_STATE_CHECKPOINT_SCHEMA => false,
        MOE_STATE_CHECKPOINT_SCHEMA => true,
        _ => {
            return Err(StateCheckpointImportError::Manifest {
                reason: format!("unexpected schema {schema:?}"),
            });
        }
    };
    let git_sha = manifest["git_sha"].as_str().unwrap_or_default().to_string();

    let topo = &manifest["topology"];
    let dim = |v: &serde_json::Value, what: &str| -> Result<usize, StateCheckpointImportError> {
        v.as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| StateCheckpointImportError::Manifest {
                reason: format!("topology.{what} missing or non-integer"),
            })
    };
    let manifest_is_moe = topo["moe"].as_bool() == Some(true);
    if manifest_is_moe != is_moe_schema {
        return Err(StateCheckpointImportError::Manifest {
            reason: format!("schema {schema:?} and topology.moe {manifest_is_moe} disagree"),
        });
    }
    let n_experts = if is_moe_schema {
        dim(&topo["n_experts_per_block"], "n_experts_per_block")?
    } else {
        1
    };
    let vocab = dim(&topo["vocab"], "vocab")?;
    let logit_paging = if vocab > gbf_kernel::state_model_ref::LOGIT_PAGE_IDS {
        LogitPaging::Paged
    } else {
        LogitPaging::SinglePage
    };
    let topology = StateTopology {
        d_model: dim(&topo["d_model"], "d_model")?,
        d_ff: dim(&topo["d_ff"], "d_ff")?,
        n_blocks: dim(&topo["n_blocks"], "n_blocks")?,
        state_slots: dim(
            &topo["sequence_state_params"]["state_slots"],
            "sequence_state_params.state_slots",
        )?,
        vocab,
        n_experts,
        logit_paging,
    };

    let tensors =
        manifest["tensors"]
            .as_array()
            .ok_or_else(|| StateCheckpointImportError::Manifest {
                reason: "missing tensors array".into(),
            })?;
    let mut verified = 0usize;
    let mut load_with_entry =
        |name: &str| -> Result<(&serde_json::Value, Vec<u8>), StateCheckpointImportError> {
            let entry = tensors
                .iter()
                .find(|tensor| tensor["name"].as_str() == Some(name))
                .ok_or_else(|| StateCheckpointImportError::Manifest {
                    reason: format!("tensor {name} missing"),
                })?;
            let file =
                entry["file"]
                    .as_str()
                    .ok_or_else(|| StateCheckpointImportError::Manifest {
                        reason: format!("tensor {name} missing file"),
                    })?;
            let path = export_dir.join(file);
            let bytes = std::fs::read(&path).map_err(|e| StateCheckpointImportError::Io {
                path,
                reason: e.to_string(),
            })?;
            let expected = entry["sha256"].as_str().unwrap_or_default();
            if sha256(&bytes).to_hex() != expected {
                return Err(StateCheckpointImportError::ShaMismatch {
                    tensor: name.to_string(),
                });
            }
            verified += 1;
            Ok((entry, bytes))
        };
    macro_rules! load {
        ($name:expr) => {
            load_with_entry($name).map(|(_, bytes)| bytes)
        };
    }

    let emb_bytes = load!("embedding")?;
    if emb_bytes.len() != topology.vocab * topology.d_model * 4 {
        return Err(StateCheckpointImportError::Manifest {
            reason: format!("embedding byte length {}", emb_bytes.len()),
        });
    }
    let embedding: Vec<f32> = emb_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let decay_bytes = load!("state_decay")?;
    let decay_raw: Vec<u16> = decay_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();

    let decode_ternary = |tern: &[u8],
                          scales: &[u8],
                          rows: usize,
                          cols: usize|
     -> Result<TernaryLayer, StateCheckpointImportError> {
        let weights: Vec<i8> = tern.iter().map(|&b| b as i8).collect();
        let scales_raw: Vec<u16> = scales
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        TernaryLayer::new(rows, cols, weights, scales_raw)
            .map_err(|e| StateCheckpointImportError::Model(e.to_string()))
    };
    macro_rules! ternary {
        ($base:expr, $rows:expr, $cols:expr) => {{
            let base: String = $base;
            let tern = load!(&format!("{base}.ternary"))?;
            let scales = load!(&format!("{base}.scales"))?;
            decode_ternary(&tern, &scales, $rows, $cols)
        }};
    }

    let state_in = ternary!(
        "state_input_to_state".to_string(),
        topology.state_slots,
        topology.d_model
    )?;
    let state_out = ternary!(
        "state_state_to_output".to_string(),
        topology.d_model,
        topology.state_slots
    )?;

    let checkpoint = if is_moe_schema {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MoeRouterTag {
            LegacyAnyRank,
            Rank2Fp32,
            TernaryNorm,
        }
        let router_tag = match topo.get("router_type") {
            None | Some(serde_json::Value::Null) => MoeRouterTag::LegacyAnyRank,
            Some(serde_json::Value::String(s)) if s == "rank2_fp32" => MoeRouterTag::Rank2Fp32,
            Some(serde_json::Value::String(s)) if s == "ternary_norm" => MoeRouterTag::TernaryNorm,
            Some(other) => {
                return Err(StateCheckpointImportError::Manifest {
                    reason: format!("unsupported topology.router_type {other}"),
                });
            }
        };
        let semantics_kind = manifest
            .get("router_semantics")
            .and_then(|v| v.get("kind"))
            .and_then(serde_json::Value::as_str);
        match router_tag {
            MoeRouterTag::TernaryNorm => {
                if semantics_kind != Some("ternary_norm") {
                    return Err(StateCheckpointImportError::Manifest {
                        reason: format!(
                            "ternary_norm export requires router_semantics.kind=\"ternary_norm\", got {semantics_kind:?}"
                        ),
                    });
                }
            }
            MoeRouterTag::LegacyAnyRank | MoeRouterTag::Rank2Fp32 => {
                if semantics_kind == Some("ternary_norm") {
                    return Err(StateCheckpointImportError::Manifest {
                        reason: "mixed router manifest: legacy router_type with ternary_norm router_semantics".into(),
                    });
                }
            }
        }
        let layers =
            manifest["layers"]
                .as_array()
                .ok_or_else(|| StateCheckpointImportError::Manifest {
                    reason: "MoE manifest missing layers array".into(),
                })?;
        if layers.len() != topology.n_blocks {
            return Err(StateCheckpointImportError::Manifest {
                reason: format!(
                    "MoE manifest layers length {} != topology.n_blocks {}",
                    layers.len(),
                    topology.n_blocks
                ),
            });
        }
        let has_tensor = |name: &str| tensors.iter().any(|t| t["name"].as_str() == Some(name));
        macro_rules! load_f32 {
            ($name:expr) => {{
                let name: String = $name;
                let bytes = load!(&name)?;
                if bytes.len() % 4 != 0 {
                    return Err(StateCheckpointImportError::Manifest {
                        reason: format!("router tensor {name} not f32-aligned"),
                    });
                }
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<f32>>()
            }};
        }
        let mut blocks = Vec::with_capacity(topology.n_blocks);
        for (k, layer) in layers.iter().enumerate() {
            let router = match router_tag {
                MoeRouterTag::TernaryNorm => {
                    if layer.get("router_rank").is_some_and(|v| !v.is_null()) {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "layers[{k}] must omit router_rank for ternary_norm router"
                            ),
                        });
                    }
                    let router_obj = layer["router"].as_object().ok_or_else(|| {
                        StateCheckpointImportError::Manifest {
                            reason: format!("layers[{k}].router missing or not an object"),
                        }
                    })?;
                    if router_obj.len() != 1 || !router_obj.contains_key("w_tern") {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "layers[{k}].router must contain only w_tern for ternary_norm"
                            ),
                        });
                    }
                    let expected_name = format!("block{k}_router.ternary");
                    let w_tern_name = router_obj["w_tern"].as_str().ok_or_else(|| {
                        StateCheckpointImportError::Manifest {
                            reason: format!("layers[{k}].router.w_tern must be a string"),
                        }
                    })?;
                    if w_tern_name != expected_name {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "layers[{k}].router.w_tern {w_tern_name:?} != {expected_name:?}"
                            ),
                        });
                    }
                    for legacy_suffix in [
                        "router_input_projection",
                        "router_input_bias",
                        "router_expert_projection",
                        "router_expert_bias",
                    ] {
                        let legacy_name = format!("block{k}_{legacy_suffix}");
                        if has_tensor(&legacy_name) {
                            return Err(StateCheckpointImportError::Manifest {
                                reason: format!(
                                    "mixed router payload: ternary_norm export also contains {legacy_name}"
                                ),
                            });
                        }
                    }
                    let (entry, raw_bytes) = load_with_entry(w_tern_name)?;
                    let expected_shape = [topology.n_experts as u64, topology.d_model as u64];
                    let actual_shape: Vec<u64> = entry["shape"]
                        .as_array()
                        .map(|arr| arr.iter().filter_map(serde_json::Value::as_u64).collect())
                        .unwrap_or_default();
                    if actual_shape.as_slice() != expected_shape {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "tensor {w_tern_name} shape {actual_shape:?} != {expected_shape:?}"
                            ),
                        });
                    }
                    let dtype_str = entry["dtype"].as_str().unwrap_or_default();
                    if !dtype_str.starts_with("i8") {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!("tensor {w_tern_name} dtype {dtype_str:?} must be i8"),
                        });
                    }
                    if entry["layout"].as_str() != Some("row_major") {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "tensor {w_tern_name} layout {:?} != \"row_major\"",
                                entry["layout"].as_str()
                            ),
                        });
                    }
                    let expected_len = topology.n_experts * topology.d_model;
                    if raw_bytes.len() != expected_len {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "tensor {w_tern_name} byte length {} != {expected_len}",
                                raw_bytes.len()
                            ),
                        });
                    }
                    let weights: Vec<i8> = raw_bytes.iter().map(|&b| b as i8).collect();
                    let r = TernaryNormRouter::new(topology.d_model, topology.n_experts, weights)
                        .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?;
                    StateMoeRouter::TernaryNorm(r)
                }
                MoeRouterTag::LegacyAnyRank | MoeRouterTag::Rank2Fp32 => {
                    if layer["router"].get("w_tern").is_some()
                        || has_tensor(&format!("block{k}_router.ternary"))
                    {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "mixed router payload: low-rank export also contains block{k}_router.ternary"
                            ),
                        });
                    }
                    let router_rank = layer["router_rank"]
                        .as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| StateCheckpointImportError::Manifest {
                            reason: format!("layers[{k}].router_rank missing"),
                        })?;
                    if router_tag == MoeRouterTag::Rank2Fp32 && router_rank != 2 {
                        return Err(StateCheckpointImportError::Manifest {
                            reason: format!(
                                "topology.router_type=\"rank2_fp32\" requires layers[{k}].router_rank == 2, got {router_rank}"
                            ),
                        });
                    }
                    let r = LowRankRouter::new(
                        router_rank,
                        topology.d_model,
                        topology.n_experts,
                        load_f32!(format!("block{k}_router_input_projection")),
                        load_f32!(format!("block{k}_router_input_bias")),
                        load_f32!(format!("block{k}_router_expert_projection")),
                        load_f32!(format!("block{k}_router_expert_bias")),
                    )
                    .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?;
                    StateMoeRouter::Rank2(r)
                }
            };
            let mut experts = Vec::with_capacity(topology.n_experts);
            for e in 0..topology.n_experts {
                experts.push((
                    ternary!(
                        format!("block{k}_expert{e}_up"),
                        topology.d_ff,
                        topology.d_model
                    )?,
                    ternary!(
                        format!("block{k}_expert{e}_down"),
                        topology.d_model,
                        topology.d_ff
                    )?,
                ));
            }
            blocks.push(BlockFfn::Moe { router, experts });
        }
        StateCheckpoint::new_moe(topology, embedding, state_in, state_out, decay_raw, blocks)
            .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?
    } else {
        if topo.get("router_type").is_some_and(|v| !v.is_null()) {
            return Err(StateCheckpointImportError::Manifest {
                reason: "dense checkpoint must not declare topology.router_type".into(),
            });
        }
        let mut blocks = Vec::with_capacity(topology.n_blocks);
        for k in 0..topology.n_blocks {
            blocks.push(gbf_kernel::model_ref::BlockWeights {
                up: ternary!(format!("block{k}_up"), topology.d_ff, topology.d_model)?,
                down: ternary!(format!("block{k}_down"), topology.d_model, topology.d_ff)?,
            });
        }
        StateCheckpoint::new(topology, embedding, state_in, state_out, decay_raw, blocks)
            .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?
    };

    // Optional split-head binary-key Hopfield memory (hopfield-int-semantics.v1).
    let checkpoint = match manifest.get("hopfield") {
        None | Some(serde_json::Value::Null) => checkpoint,
        Some(doc) => {
            let hopfield = parse_hopfield(doc, &topology, &mut load_with_entry)?;
            checkpoint
                .with_hopfield(hopfield)
                .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?
        }
    };

    Ok(StateCheckpointBundle {
        checkpoint,
        topology,
        manifest_schema: schema,
        manifest_git_sha: git_sha,
        manifest_sha256: sha256(&manifest_bytes).to_hex(),
        tensors_verified: verified,
    })
}

/// Compatibility name for callers migrating from the former benchmark owner.
pub use import_state_checkpoint as load_state_checkpoint;

fn hopfield_manifest_error(reason: impl Into<String>) -> StateCheckpointImportError {
    StateCheckpointImportError::Manifest {
        reason: format!("hopfield: {}", reason.into()),
    }
}

/// Load one Hopfield tensor through the sha-verifying loader and check its
/// declared shape, dtype prefix, layout, and byte length.
fn load_hopfield_tensor<'a, F>(
    load: &mut F,
    name: &str,
    shape: &[usize],
    dtype_prefix: &str,
    elem_bytes: usize,
) -> Result<Vec<u8>, StateCheckpointImportError>
where
    F: FnMut(&str) -> Result<(&'a serde_json::Value, Vec<u8>), StateCheckpointImportError>,
{
    let (entry, bytes) = load(name)?;
    let actual_shape: Vec<u64> = entry["shape"]
        .as_array()
        .map(|arr| arr.iter().filter_map(serde_json::Value::as_u64).collect())
        .unwrap_or_default();
    let expected_shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    if actual_shape != expected_shape {
        return Err(hopfield_manifest_error(format!(
            "tensor {name} shape {actual_shape:?} != {expected_shape:?}"
        )));
    }
    let dtype = entry["dtype"].as_str().unwrap_or_default();
    if !dtype.starts_with(dtype_prefix) {
        return Err(hopfield_manifest_error(format!(
            "tensor {name} dtype {dtype:?} must be {dtype_prefix}"
        )));
    }
    if let Some(layout) = entry.get("layout").filter(|v| !v.is_null())
        && layout.as_str() != Some("row_major")
    {
        return Err(hopfield_manifest_error(format!(
            "tensor {name} layout {layout} != \"row_major\""
        )));
    }
    let expected_len = shape.iter().product::<usize>() * elem_bytes;
    if bytes.len() != expected_len {
        return Err(hopfield_manifest_error(format!(
            "tensor {name} byte length {} != {expected_len}",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Parse and integrity-check the optional `"hopfield"` manifest block. Every
/// referenced tensor is resolved through the top-level `"tensors"` array and
/// SHA-256 verified; structural validation (trits, placements, table ranges)
/// is re-run by [`StateCheckpoint::with_hopfield`].
fn parse_hopfield<'a, F>(
    doc: &serde_json::Value,
    topology: &StateTopology,
    load: &mut F,
) -> Result<HopfieldCheckpoint, StateCheckpointImportError>
where
    F: FnMut(&str) -> Result<(&'a serde_json::Value, Vec<u8>), StateCheckpointImportError>,
{
    let obj = doc
        .as_object()
        .ok_or_else(|| hopfield_manifest_error("block must be an object"))?;
    if let Some(unknown) = obj
        .keys()
        .find(|k| !HOPFIELD_MANIFEST_KEYS.contains(&k.as_str()))
    {
        return Err(hopfield_manifest_error(format!("unknown key {unknown:?}")));
    }
    // Only the pinned retrieval mode is lowered: whole-window softmax LUT with
    // the current token visible at age 0.
    if let Some(r) = obj.get("retrieval")
        && r.as_str() != Some("softmax_lut")
    {
        return Err(hopfield_manifest_error(format!(
            "unsupported retrieval {r} (only \"softmax_lut\")"
        )));
    }
    if let Some(v) = obj.get("include_self")
        && v.as_bool() != Some(true)
    {
        return Err(hopfield_manifest_error(format!(
            "unsupported include_self {v} (only true)"
        )));
    }
    let uint = |v: &serde_json::Value, what: &str| -> Result<usize, StateCheckpointImportError> {
        v.as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| hopfield_manifest_error(format!("{what} missing or non-integer")))
    };
    let u8_array = |v: &serde_json::Value,
                    what: &str,
                    len: usize|
     -> Result<Vec<u8>, StateCheckpointImportError> {
        let arr = v
            .as_array()
            .ok_or_else(|| hopfield_manifest_error(format!("{what} must be an array")))?;
        if arr.len() != len {
            return Err(hopfield_manifest_error(format!(
                "{what} has {} entries, expected {len}",
                arr.len()
            )));
        }
        arr.iter()
            .enumerate()
            .map(|(i, e)| {
                e.as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| hopfield_manifest_error(format!("{what}[{i}] = {e} not a u8")))
            })
            .collect()
    };
    let tensor_name =
        |v: &serde_json::Value, what: &str| -> Result<String, StateCheckpointImportError> {
            v.as_str().map(str::to_string).ok_or_else(|| {
                hopfield_manifest_error(format!("{what} must be a tensor name string"))
            })
        };
    let as_i8 = |bytes: Vec<u8>| -> Vec<i8> { bytes.into_iter().map(|b| b as i8).collect() };
    let as_u16 = |bytes: Vec<u8>| -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };
    let model_err = |e: gbf_kernel::model_ref::ModelRefError| {
        StateCheckpointImportError::Model(format!("hopfield: {e}"))
    };

    let lut_units = uint(&doc["lut_units"], "lut_units")?;
    let geometry = HopfieldGeometry {
        cache_len: uint(&doc["cache_len"], "cache_len")?,
        key_bits: uint(&doc["key_bits"], "key_bits")?,
        val_dim: uint(&doc["val_dim"], "val_dim")?,
        n_heads: uint(&doc["n_heads"], "n_heads")?,
        lut_units: u32::try_from(lut_units)
            .map_err(|_| hopfield_manifest_error("lut_units does not fit u32"))?,
    };
    geometry
        .validate()
        .map_err(|e| StateCheckpointImportError::Model(e.to_string()))?;
    let d_model = topology.d_model;
    let write_after_block = uint(&doc["write_after_block"], "write_after_block")?;
    let exp_lut_vec = u8_array(&doc["exp_lut_u8"], "exp_lut_u8", HOPFIELD_EXP_LUT_LEN)?;
    let mut exp_lut_u8 = [0u8; HOPFIELD_EXP_LUT_LEN];
    exp_lut_u8.copy_from_slice(&exp_lut_vec);

    let writer = doc["writer"]
        .as_object()
        .ok_or_else(|| hopfield_manifest_error("writer must be an object"))?;
    if let Some(unknown) = writer
        .keys()
        .find(|k| !["w_k", "w_v", "w_v_scale"].contains(&k.as_str()))
    {
        return Err(hopfield_manifest_error(format!(
            "writer: unknown key {unknown:?}"
        )));
    }
    let w_k_name = tensor_name(&doc["writer"]["w_k"], "writer.w_k")?;
    let w_v_name = tensor_name(&doc["writer"]["w_v"], "writer.w_v")?;
    let w_v_scale_name = tensor_name(&doc["writer"]["w_v_scale"], "writer.w_v_scale")?;
    let w_k = as_i8(load_hopfield_tensor(
        load,
        &w_k_name,
        &[geometry.key_bits, d_model],
        "i8",
        1,
    )?);
    let w_v_w = as_i8(load_hopfield_tensor(
        load,
        &w_v_name,
        &[geometry.val_dim, d_model],
        "i8",
        1,
    )?);
    let w_v_scale = as_u16(load_hopfield_tensor(
        load,
        &w_v_scale_name,
        &[geometry.val_dim],
        "u16",
        2,
    )?);
    let w_v = TernaryLayer::new(geometry.val_dim, d_model, w_v_w, w_v_scale).map_err(model_err)?;

    let readers_doc = doc["readers"]
        .as_array()
        .ok_or_else(|| hopfield_manifest_error("readers must be an array"))?;
    let mut readers = Vec::with_capacity(readers_doc.len());
    for (i, rd) in readers_doc.iter().enumerate() {
        let ro = rd
            .as_object()
            .ok_or_else(|| hopfield_manifest_error(format!("readers[{i}] must be an object")))?;
        if let Some(unknown) = ro.keys().find(|k| {
            ![
                "after_block",
                "w_q",
                "w_o",
                "w_o_scale",
                "score_mult_u8",
                "recency_bias_i8",
            ]
            .contains(&k.as_str())
        }) {
            return Err(hopfield_manifest_error(format!(
                "readers[{i}]: unknown key {unknown:?}"
            )));
        }
        let after_block = uint(&rd["after_block"], &format!("readers[{i}].after_block"))?;
        let w_q_name = tensor_name(&rd["w_q"], &format!("readers[{i}].w_q"))?;
        let w_o_name = tensor_name(&rd["w_o"], &format!("readers[{i}].w_o"))?;
        let w_o_scale_name = tensor_name(&rd["w_o_scale"], &format!("readers[{i}].w_o_scale"))?;
        let rb_name = tensor_name(
            &rd["recency_bias_i8"],
            &format!("readers[{i}].recency_bias_i8"),
        )?;
        let score_mult_u8 = u8_array(
            &rd["score_mult_u8"],
            &format!("readers[{i}].score_mult_u8"),
            geometry.n_heads,
        )?;
        let w_q = as_i8(load_hopfield_tensor(
            load,
            &w_q_name,
            &[geometry.key_bits, d_model],
            "i8",
            1,
        )?);
        let w_o_w = as_i8(load_hopfield_tensor(
            load,
            &w_o_name,
            &[d_model, geometry.val_dim],
            "i8",
            1,
        )?);
        let w_o_scale = as_u16(load_hopfield_tensor(
            load,
            &w_o_scale_name,
            &[d_model],
            "u16",
            2,
        )?);
        let recency_bias_i8 = as_i8(load_hopfield_tensor(
            load,
            &rb_name,
            &[geometry.n_heads, geometry.cache_len],
            "i8",
            1,
        )?);
        let w_o =
            TernaryLayer::new(d_model, geometry.val_dim, w_o_w, w_o_scale).map_err(model_err)?;
        readers.push(HopfieldReaderCheckpoint {
            after_block,
            w_q,
            w_o,
            score_mult_u8,
            recency_bias_i8,
        });
    }
    let declared: Vec<usize> = doc["read_after_blocks"]
        .as_array()
        .ok_or_else(|| hopfield_manifest_error("read_after_blocks must be an array"))?
        .iter()
        .map(|v| uint(v, "read_after_blocks[]"))
        .collect::<Result<_, _>>()?;
    let actual: Vec<usize> = readers.iter().map(|r| r.after_block).collect();
    if declared != actual {
        return Err(hopfield_manifest_error(format!(
            "read_after_blocks {declared:?} != readers[].after_block {actual:?}"
        )));
    }
    Ok(HopfieldCheckpoint {
        geometry,
        write_after_block,
        exp_lut_u8,
        w_k,
        w_v,
        readers,
    })
}

#[cfg(test)]
pub(crate) fn write_synthetic_ternary_norm_moe_export(
    export_dir: &Path,
    ck: &StateCheckpoint,
) -> Result<(), StateCheckpointImportError> {
    use serde_json::json;

    let topo = ck.topology();
    let tdir = export_dir.join("tensors");
    std::fs::create_dir_all(&tdir).map_err(|e| StateCheckpointImportError::Io {
        path: tdir.clone(),
        reason: e.to_string(),
    })?;
    let mut tensor_index = Vec::new();
    let mut write_tensor = |name: &str,
                            file: &str,
                            role: &str,
                            dtype: &str,
                            shape: serde_json::Value,
                            bytes: &[u8]|
     -> Result<(), StateCheckpointImportError> {
        let path = export_dir.join(file);
        std::fs::write(&path, bytes).map_err(|e| StateCheckpointImportError::Io {
            path,
            reason: e.to_string(),
        })?;
        tensor_index.push(json!({
            "name": name,
            "role": role,
            "dtype": dtype,
            "shape": shape,
            "layout": "row_major",
            "file": file,
            "sha256": sha256(bytes).to_hex(),
        }));
        Ok(())
    };

    let emb_bytes: Vec<u8> = (0..topo.vocab)
        .flat_map(|id| {
            ck.embedding_row_at(id)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        })
        .collect();
    write_tensor(
        "embedding",
        "tensors/embedding.f32.bin",
        "token_embedding_and_tied_head",
        "f32_le",
        json!([topo.vocab, topo.d_model]),
        &emb_bytes,
    )?;

    let emit_tern = |base: &str,
                     role: &str,
                     layer: &TernaryLayer,
                     write_tensor: &mut dyn FnMut(
        &str,
        &str,
        &str,
        &str,
        serde_json::Value,
        &[u8],
    )
        -> Result<(), StateCheckpointImportError>|
     -> Result<(), StateCheckpointImportError> {
        let mut tern = Vec::with_capacity(layer.rows() * layer.cols());
        let mut scales = Vec::with_capacity(layer.rows() * 2);
        for r in 0..layer.rows() {
            tern.extend(layer.row(r).iter().map(|&w| w as u8));
            scales.extend_from_slice(&layer.scale_raw(r).to_le_bytes());
        }
        write_tensor(
            &format!("{base}.ternary"),
            &format!("tensors/{base}.ternary.i8.bin"),
            &format!("{role}_ternary_weights"),
            "i8 (values in {-1,0,1})",
            json!([layer.rows(), layer.cols()]),
            &tern,
        )?;
        write_tensor(
            &format!("{base}.scales"),
            &format!("tensors/{base}.scales.q8_8_u16le.bin"),
            &format!("{role}_per_output_row_scale"),
            "u16_le (Q8.8; f32 = raw/256)",
            json!([layer.rows()]),
            &scales,
        )?;
        Ok(())
    };

    emit_tern(
        "state_input_to_state",
        "state_in_projection",
        &ck.state_in,
        &mut write_tensor,
    )?;
    emit_tern(
        "state_state_to_output",
        "state_out_projection",
        &ck.state_out,
        &mut write_tensor,
    )?;
    let decay_bytes: Vec<u8> = ck
        .decay_raw()
        .iter()
        .flat_map(|d| d.to_le_bytes())
        .collect();
    write_tensor(
        "state_decay",
        "tensors/state_decay.q8_8_u16le.bin",
        "linear_state_per_slot_decay",
        "u16_le (Q8.8; f32 = raw/256)",
        json!([topo.state_slots]),
        &decay_bytes,
    )?;

    let mut layers = Vec::with_capacity(topo.n_blocks);
    for (bi, block) in ck.blocks().iter().enumerate() {
        let BlockFfn::Moe {
            router: StateMoeRouter::TernaryNorm(r),
            experts,
        } = block
        else {
            panic!("write_synthetic_ternary_norm_moe_export requires TernaryNorm MoE blocks");
        };
        let rname = format!("block{bi}_router.ternary");
        let rbytes: Vec<u8> = r.w_tern().iter().map(|&w| w as u8).collect();
        write_tensor(
            &rname,
            &format!("tensors/{rname}.i8.bin"),
            "top1_ternary_norm_router_weights",
            "i8 (values in {-1,0,1})",
            json!([topo.n_experts, topo.d_model]),
            &rbytes,
        )?;
        let mut exp_docs = Vec::with_capacity(experts.len());
        for (ei, (up, down)) in experts.iter().enumerate() {
            let ubase = format!("block{bi}_expert{ei}_up");
            let dbase = format!("block{bi}_expert{ei}_down");
            emit_tern(&ubase, "ffn_up", up, &mut write_tensor)?;
            emit_tern(&dbase, "ffn_down", down, &mut write_tensor)?;
            exp_docs.push(json!({
                "up_ternary": format!("{ubase}.ternary"),
                "up_scales": format!("{ubase}.scales"),
                "down_ternary": format!("{dbase}.ternary"),
                "down_scales": format!("{dbase}.scales"),
            }));
        }
        layers.push(json!({
            "index": bi,
            "kind": "prenorm_residual_top1_moe_ffn",
            "n_experts": topo.n_experts,
            "router": {"w_tern": rname},
            "experts": exp_docs,
            "up_shape": [topo.d_ff, topo.d_model],
            "down_shape": [topo.d_model, topo.d_ff],
        }));
    }

    let hopfield_doc = match ck.hopfield() {
        None => None,
        Some(h) => {
            let g = h.geometry;
            let i8_bytes = |w: &[i8]| -> Vec<u8> { w.iter().map(|&v| v as u8).collect() };
            let tern_bytes = |l: &TernaryLayer| -> (Vec<u8>, Vec<u8>) {
                let mut tern = Vec::with_capacity(l.rows() * l.cols());
                let mut scales = Vec::with_capacity(l.rows() * 2);
                for r in 0..l.rows() {
                    tern.extend(l.row(r).iter().map(|&w| w as u8));
                    scales.extend_from_slice(&l.scale_raw(r).to_le_bytes());
                }
                (tern, scales)
            };
            let tern_dtype = "i8 (values in {-1,0,1})";
            let scale_dtype = "u16_le (Q8.8; f32 = raw/256)";
            write_tensor(
                "hopfield_writer_w_k",
                "tensors/hopfield_writer_w_k.i8.bin",
                "hopfield_writer_sign_key_projection",
                tern_dtype,
                json!([g.key_bits, topo.d_model]),
                &i8_bytes(&h.w_k),
            )?;
            let (wv, wv_scale) = tern_bytes(&h.w_v);
            write_tensor(
                "hopfield_writer_w_v",
                "tensors/hopfield_writer_w_v.i8.bin",
                "hopfield_writer_value_projection",
                tern_dtype,
                json!([g.val_dim, topo.d_model]),
                &wv,
            )?;
            write_tensor(
                "hopfield_writer_w_v_scale",
                "tensors/hopfield_writer_w_v_scale.q8_8_u16le.bin",
                "hopfield_writer_value_projection_row_scale",
                scale_dtype,
                json!([g.val_dim]),
                &wv_scale,
            )?;
            let mut readers = Vec::with_capacity(h.readers.len());
            for (i, r) in h.readers.iter().enumerate() {
                let base = format!("hopfield_r{i}");
                write_tensor(
                    &format!("{base}_w_q"),
                    &format!("tensors/{base}_w_q.i8.bin"),
                    "hopfield_reader_sign_query_projection",
                    tern_dtype,
                    json!([g.key_bits, topo.d_model]),
                    &i8_bytes(&r.w_q),
                )?;
                let (wo, wo_scale) = tern_bytes(&r.w_o);
                write_tensor(
                    &format!("{base}_w_o"),
                    &format!("tensors/{base}_w_o.i8.bin"),
                    "hopfield_reader_output_projection",
                    tern_dtype,
                    json!([topo.d_model, g.val_dim]),
                    &wo,
                )?;
                write_tensor(
                    &format!("{base}_w_o_scale"),
                    &format!("tensors/{base}_w_o_scale.q8_8_u16le.bin"),
                    "hopfield_reader_output_projection_row_scale",
                    scale_dtype,
                    json!([topo.d_model]),
                    &wo_scale,
                )?;
                write_tensor(
                    &format!("{base}_recency_bias"),
                    &format!("tensors/{base}_recency_bias.i8.bin"),
                    "hopfield_reader_recency_bias_by_age",
                    "i8",
                    json!([g.n_heads, g.cache_len]),
                    &i8_bytes(&r.recency_bias_i8),
                )?;
                readers.push(json!({
                    "after_block": r.after_block,
                    "w_q": format!("{base}_w_q"),
                    "w_o": format!("{base}_w_o"),
                    "w_o_scale": format!("{base}_w_o_scale"),
                    "score_mult_u8": r.score_mult_u8,
                    "recency_bias_i8": format!("{base}_recency_bias"),
                }));
            }
            Some(json!({
                "cache_len": g.cache_len,
                "key_bits": g.key_bits,
                "val_dim": g.val_dim,
                "n_heads": g.n_heads,
                "lut_units": g.lut_units,
                "write_after_block": h.write_after_block,
                "read_after_blocks": h.read_after_blocks(),
                "exp_lut_u8": h.exp_lut_u8.to_vec(),
                "writer": {
                    "w_k": "hopfield_writer_w_k",
                    "w_v": "hopfield_writer_w_v",
                    "w_v_scale": "hopfield_writer_w_v_scale",
                },
                "readers": readers,
            }))
        }
    };

    let mut manifest = json!({
        "schema": MOE_STATE_CHECKPOINT_SCHEMA,
        "git_sha": "synthetic",
        "topology": {
            "family": "linear_state_multi_timescale_then_top1_moe_ffn",
            "moe": true,
            "n_experts_per_block": topo.n_experts,
            "router_type": "ternary_norm",
            "d_model": topo.d_model,
            "d_ff": topo.d_ff,
            "n_blocks": topo.n_blocks,
            "vocab": topo.vocab,
            "tied_head": true,
            "sequence_state_kind": "linear_state_multi_timescale",
            "sequence_state_params": {
                "state_slots": topo.state_slots,
                "decay_policy": "MultiTimescale",
            },
        },
        "router_semantics": {
            "kind": "ternary_norm",
        },
        "layers": layers,
        "tensors": tensor_index,
    });
    if let Some(h) = hopfield_doc {
        manifest["hopfield"] = h;
    }
    let manifest_path = export_dir.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).expect("manifest serializes"),
    )
    .map_err(|e| StateCheckpointImportError::Io {
        path: manifest_path,
        reason: e.to_string(),
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gbf_kernel::state_model_ref::{
        IntStateLoweredModel, synthetic_ternary_norm_moe_state_checkpoint,
    };

    #[test]
    fn imports_committed_dense_state_checkpoint() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let export = root.join("experiments/S5/state-ab/checkpoint-export");
        let bundle = import_state_checkpoint(&export).expect("committed state export imports");
        assert_eq!(bundle.manifest_schema, DENSE_STATE_CHECKPOINT_SCHEMA);
        assert_eq!(bundle.topology.n_experts, 1);
        assert!(bundle.tensors_verified > 0);
        assert!(
            bundle.checkpoint.hopfield().is_none(),
            "pre-Hopfield exports import with no memory block"
        );
    }

    #[test]
    fn imports_ternary_norm_moe_checkpoint_and_rejects_corrupt_variants() {
        let topo = StateTopology {
            d_model: 16,
            d_ff: 32,
            n_blocks: 2,
            state_slots: 16,
            vocab: 48,
            n_experts: 4,
            logit_paging: LogitPaging::SinglePage,
        };
        let ck = synthetic_ternary_norm_moe_state_checkpoint(topo, 0x1234);
        let dir = tempfile::tempdir().expect("tempdir");
        write_synthetic_ternary_norm_moe_export(dir.path(), &ck).expect("writes export");

        let bundle = import_state_checkpoint(dir.path()).expect("imports ternary_norm MoE");
        assert_eq!(bundle.manifest_schema, MOE_STATE_CHECKPOINT_SCHEMA);
        assert_eq!(bundle.topology, topo);
        assert_eq!(bundle.checkpoint.router_kind_name(), "ternary_norm");

        // Corrupt a trit to 2 and update its sha256 -> Model error (InvalidRouterTrit).
        let rpath = dir.path().join("tensors/block0_router.ternary.i8.bin");
        let mut rbytes = std::fs::read(&rpath).expect("read router bytes");
        rbytes[0] = 2u8;
        std::fs::write(&rpath, &rbytes).expect("write bad trit");
        // Without updating sha256 -> ShaMismatch.
        assert!(matches!(
            import_state_checkpoint(dir.path()),
            Err(StateCheckpointImportError::ShaMismatch { .. })
        ));
        let man_path = dir.path().join("manifest.json");
        let mut man: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).expect("read manifest"))
                .expect("parse manifest");
        for t in man["tensors"].as_array_mut().unwrap() {
            if t["name"] == "block0_router.ternary" {
                t["sha256"] = serde_json::Value::String(sha256(&rbytes).to_hex());
            }
        }
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man).unwrap()).unwrap();
        assert!(matches!(
            import_state_checkpoint(dir.path()),
            Err(StateCheckpointImportError::Model(_))
        ));

        // Unknown router_type rejected.
        man["topology"]["router_type"] = serde_json::Value::String("bogus".into());
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man).unwrap()).unwrap();
        assert!(matches!(
            import_state_checkpoint(dir.path()),
            Err(StateCheckpointImportError::Manifest { .. })
        ));
    }

    fn hopfield_moe_checkpoint() -> StateCheckpoint {
        use gbf_kernel::state_model_ref::synthetic_hopfield_checkpoint;
        let topo = StateTopology {
            d_model: 16,
            d_ff: 32,
            n_blocks: 5,
            state_slots: 16,
            vocab: 48,
            n_experts: 4,
            logit_paging: LogitPaging::SinglePage,
        };
        let base = synthetic_ternary_norm_moe_state_checkpoint(topo, 0x77);
        // Extended champion decay raws (beyond the MT4 240 ceiling).
        let decay: Vec<u16> = (0..topo.state_slots)
            .map(|s| [128u16, 224, 248, 252][s / 4])
            .collect();
        let embedding: Vec<f32> = (0..topo.vocab)
            .flat_map(|id| base.embedding_row_at(id).to_vec())
            .collect();
        let geometry = HopfieldGeometry {
            cache_len: 8,
            key_bits: 32,
            val_dim: 8,
            n_heads: 4,
            lut_units: 32,
        };
        StateCheckpoint::new_moe(
            topo,
            embedding,
            base.state_in.clone(),
            base.state_out.clone(),
            decay,
            base.blocks().to_vec(),
        )
        .expect("extended-decay 5-block MoE")
        .with_hopfield(synthetic_hopfield_checkpoint(
            16,
            geometry,
            2,
            &[2, 4],
            0x77,
        ))
        .expect("hopfield attaches")
    }

    fn rewrite_manifest(dir: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
        let man_path = dir.join("manifest.json");
        let mut man: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).expect("read manifest"))
                .expect("parse manifest");
        edit(&mut man);
        std::fs::write(&man_path, serde_json::to_vec_pretty(&man).unwrap()).unwrap();
    }

    #[test]
    fn imports_hopfield_manifest_round_trip_with_extended_decay_and_sha_checks() {
        let ck = hopfield_moe_checkpoint();
        let dir = tempfile::tempdir().expect("tempdir");
        write_synthetic_ternary_norm_moe_export(dir.path(), &ck).expect("writes export");

        // Without the hopfield block the same export imports with no memory.
        let plain_dir = tempfile::tempdir().expect("tempdir");
        let plain_ck = StateCheckpoint::new_moe(
            ck.topology(),
            (0..ck.topology().vocab)
                .flat_map(|id| ck.embedding_row_at(id).to_vec())
                .collect(),
            ck.state_in.clone(),
            ck.state_out.clone(),
            ck.decay_raw().to_vec(),
            ck.blocks().to_vec(),
        )
        .expect("plain");
        write_synthetic_ternary_norm_moe_export(plain_dir.path(), &plain_ck).expect("writes");
        let plain = import_state_checkpoint(plain_dir.path()).expect("imports plain");
        assert!(plain.checkpoint.hopfield().is_none());

        let bundle = import_state_checkpoint(dir.path()).expect("imports hopfield export");
        assert_eq!(bundle.topology.n_blocks, 5);
        assert_eq!(
            bundle.checkpoint.decay_raw(),
            &[
                128, 128, 128, 128, 224, 224, 224, 224, 248, 248, 248, 248, 252, 252, 252, 252
            ]
        );
        // 3 writer tensors + 4 per reader x 2 readers beyond the plain export.
        assert_eq!(bundle.tensors_verified, plain.tensors_verified + 3 + 8);
        let (want, got) = (
            ck.hopfield().expect("src"),
            bundle.checkpoint.hopfield().expect("imported hopfield"),
        );
        assert_eq!(got.geometry, want.geometry);
        assert_eq!(got.write_after_block, 2);
        assert_eq!(got.read_after_blocks(), vec![2, 4]);
        assert_eq!(got.exp_lut_u8, want.exp_lut_u8);
        assert_eq!(got.w_k, want.w_k);
        for row in 0..want.w_v.rows() {
            assert_eq!(got.w_v.row(row), want.w_v.row(row));
            assert_eq!(got.w_v.scale_raw(row), want.w_v.scale_raw(row));
        }
        for (g, w) in got.readers.iter().zip(&want.readers) {
            assert_eq!(g.after_block, w.after_block);
            assert_eq!(g.w_q, w.w_q);
            assert_eq!(g.score_mult_u8, w.score_mult_u8);
            assert_eq!(g.recency_bias_i8, w.recency_bias_i8);
            for row in 0..w.w_o.rows() {
                assert_eq!(g.w_o.row(row), w.w_o.row(row));
                assert_eq!(g.w_o.scale_raw(row), w.w_o.scale_raw(row));
            }
        }
        // Lowered integer forwards of source and import are identical.
        let a = IntStateLoweredModel::lower(&ck).expect("lower src");
        let b = IntStateLoweredModel::lower(&bundle.checkpoint).expect("lower import");
        let (mut sa, mut sb) = (a.zero_state(), b.zero_state());
        let (mut ra, mut rb) = (
            a.new_hopfield_state().unwrap(),
            b.new_hopfield_state().unwrap(),
        );
        let mut tok = 1usize;
        for _ in 0..12 {
            let ta = a.step(tok, &mut sa, Some(&mut ra));
            let tb = b.step(tok, &mut sb, Some(&mut rb));
            assert_eq!(ta.logits, tb.logits);
            assert_eq!(ta.hopfield, tb.hopfield);
            tok = ta.argmax_full;
        }
        assert_eq!(ra, rb);

        // Tampered hopfield tensor bytes -> ShaMismatch.
        let qpath = dir.path().join("tensors/hopfield_r1_w_q.i8.bin");
        let original = std::fs::read(&qpath).expect("read w_q");
        let mut bad = original.clone();
        bad[0] = if bad[0] == 1 { 0 } else { 1 };
        std::fs::write(&qpath, &bad).expect("tamper");
        assert!(matches!(
            import_state_checkpoint(dir.path()),
            Err(StateCheckpointImportError::ShaMismatch { tensor }) if tensor == "hopfield_r1_w_q"
        ));
        std::fs::write(&qpath, &original).expect("restore");
        assert!(import_state_checkpoint(dir.path()).is_ok());
    }

    #[test]
    fn rejects_corrupt_hopfield_manifests() {
        let ck = hopfield_moe_checkpoint();
        let fresh = || {
            let dir = tempfile::tempdir().expect("tempdir");
            write_synthetic_ternary_norm_moe_export(dir.path(), &ck).expect("writes export");
            dir
        };
        let expect_manifest = |dir: &Path, why: &str| {
            assert!(
                matches!(
                    import_state_checkpoint(dir),
                    Err(StateCheckpointImportError::Manifest { .. })
                ),
                "{why}: expected Manifest error"
            );
        };
        let expect_model = |dir: &Path, why: &str| {
            assert!(
                matches!(
                    import_state_checkpoint(dir),
                    Err(StateCheckpointImportError::Model(_))
                ),
                "{why}: expected Model error"
            );
        };

        let d = fresh();
        rewrite_manifest(d.path(), |m| {
            m["hopfield"]["readers"][0]["score_mult_u8"][1] = 128.into()
        });
        expect_model(d.path(), "score multiplier 128");

        let d = fresh();
        rewrite_manifest(d.path(), |m| {
            m["hopfield"]["read_after_blocks"] = serde_json::json!([2, 3])
        });
        expect_manifest(d.path(), "read_after_blocks disagrees with readers");

        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["retrieval"] = "topk_int".into());
        expect_manifest(d.path(), "unsupported retrieval mode");

        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["include_self"] = false.into());
        expect_manifest(d.path(), "strictly-past retrieval");

        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["bogus"] = 1.into());
        expect_manifest(d.path(), "unknown hopfield key");

        let d = fresh();
        rewrite_manifest(d.path(), |m| {
            let lut = m["hopfield"]["exp_lut_u8"].as_array_mut().unwrap();
            lut.pop();
        });
        expect_manifest(d.path(), "short exp LUT");

        let d = fresh();
        rewrite_manifest(d.path(), |m| {
            for t in m["tensors"].as_array_mut().unwrap() {
                if t["name"] == "hopfield_writer_w_k" {
                    t["shape"] = serde_json::json!([16, 32]);
                }
            }
        });
        expect_manifest(d.path(), "transposed w_k shape");

        let d = fresh();
        rewrite_manifest(d.path(), |m| {
            for t in m["tensors"].as_array_mut().unwrap() {
                if t["name"] == "hopfield_r0_w_o_scale" {
                    t["dtype"] = "f32_le".into();
                }
            }
        });
        expect_manifest(d.path(), "non-u16 scale dtype");

        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["write_after_block"] = 5.into());
        expect_model(d.path(), "write after a missing block");

        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["key_bits"] = 24.into());
        expect_model(d.path(), "per-head key bits not byte aligned");

        // A non-ternary w_k byte with a consistent sha -> Model error.
        let d = fresh();
        let kpath = d.path().join("tensors/hopfield_writer_w_k.i8.bin");
        let mut kb = std::fs::read(&kpath).unwrap();
        kb[3] = 2;
        std::fs::write(&kpath, &kb).unwrap();
        rewrite_manifest(d.path(), |m| {
            for t in m["tensors"].as_array_mut().unwrap() {
                if t["name"] == "hopfield_writer_w_k" {
                    t["sha256"] = sha256(&kb).to_hex().into();
                }
            }
        });
        expect_model(d.path(), "non-ternary w_k");

        // Missing referenced tensor.
        let d = fresh();
        rewrite_manifest(d.path(), |m| m["hopfield"]["writer"]["w_v"] = "nope".into());
        expect_manifest(d.path(), "missing tensor");
    }
}
