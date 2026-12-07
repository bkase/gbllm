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
    BlockFfn, LogitPaging, LowRankRouter, StateCheckpoint, StateMoeRouter, StateTopology,
    TernaryNormRouter,
};

/// Dense recurrent checkpoint schema emitted by the hardened-export bridge.
pub const DENSE_STATE_CHECKPOINT_SCHEMA: &str = "f_s5_state_checkpoint_export.v1";
/// Top-1 MoE recurrent checkpoint schema emitted by the S8 bridge.
pub const MOE_STATE_CHECKPOINT_SCHEMA: &str = "f_s8_moe_state_checkpoint_export.v2";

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

    let manifest = json!({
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
    use gbf_kernel::state_model_ref::synthetic_ternary_norm_moe_state_checkpoint;

    #[test]
    fn imports_committed_dense_state_checkpoint() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let export = root.join("experiments/S5/state-ab/checkpoint-export");
        let bundle = import_state_checkpoint(&export).expect("committed state export imports");
        assert_eq!(bundle.manifest_schema, DENSE_STATE_CHECKPOINT_SCHEMA);
        assert_eq!(bundle.topology.n_experts, 1);
        assert!(bundle.tensors_verified > 0);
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
}
