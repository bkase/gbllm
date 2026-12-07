"""Hardened deployable export for the PyTorch ternary MoE student.

Emits ``gbllm_student_hardened.v1`` (``hardened.safetensors`` + ``manifest.json``):
  * Dense (``n_experts == 1``) and legacy MoE (``router_type == "rank2_fp32"``)
    match ``gbtrain/export.py`` identically so ``gbtrain.bridge.bridge_hardened_export``
    works unchanged.
  * Fast Game Boy MoE (``router_type == "ternary_norm"``) follows the pinned
    Track A / Track B contract:
      - ``topology.router_type = "ternary_norm"``, ``router_rank`` omitted;
      - ``blocks.{b}.router.w_tern`` stored as safetensors ``I8 [E, D]`` in ``{-1, 0, +1}``;
      - ``routers[b] = {"block": b, "dtype": "int8", "tensors": [f"blocks.{b}.router.w_tern"]}``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ._safetensors import load_safetensors_numpy, save_safetensors
from .model import (
    MT4_DECAY_RAWS,
    GBModel,
    ModelConfig,
    TernaryLinear,
    ternarize_hard_i32,
    ternarize_ste,
)

MANIFEST_FORMAT = "gbllm_student_hardened.v1"


def _ternary_projections(model: GBModel) -> list[tuple[str, TernaryLinear]]:
    """``(dotted_name, TernaryLinear)`` in the exact deploy order of ``gbtrain/export.py``."""
    out: list[tuple[str, TernaryLinear]] = []
    out.append(("state_block.state_in", model.state_block.state_in))
    out.append(("state_block.state_out", model.state_block.state_out))
    for bi, blk in enumerate(model.blocks):
        for ei, expert in enumerate(blk.experts):
            out.append((f"blocks.{bi}.experts.{ei}.up", expert.up))
            out.append((f"blocks.{bi}.experts.{ei}.down", expert.down))
    return out


@torch.no_grad()
def harden_projection(proj: TernaryLinear) -> tuple[np.ndarray, np.ndarray]:
    """Materialize a ``TernaryLinear`` into ``(w_tern int8, scale_raw uint16)``."""
    tern = ternarize_ste(proj.weight.detach().float(), proj.threshold.detach().float())
    w_tern = torch.round(tern).to(torch.int8).cpu().numpy()
    raw = (
        torch.clamp(torch.round(proj.scale.detach().float() * 256.0), 0.0, 65535.0)
        .to(torch.int32)
        .cpu()
        .numpy()
        .astype(np.uint16)
    )
    return w_tern, raw


@torch.no_grad()
def export_hardened(
    model: GBModel,
    out_dir: str | Path,
    meta: dict | None = None,
) -> Path:
    """Write the hardened deployable student to ``out_dir``. Returns ``out_dir``."""
    raw_model: GBModel = getattr(model, "_orig_mod", model)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = raw_model.cfg

    tensors: dict[str, np.ndarray] = {}
    emb_np = raw_model.embedding.detach().float().cpu().numpy()
    tensors["embedding"] = emb_np

    projections_manifest: list[dict] = []
    for name, proj in _ternary_projections(raw_model):
        w_tern, raw = harden_projection(proj)
        tensors[f"{name}.w_tern"] = w_tern
        tensors[f"{name}.scale_raw"] = raw
        rows, cols = int(proj.weight.shape[0]), int(proj.weight.shape[1])
        vals = np.unique(w_tern).tolist()
        nnz = int(np.count_nonzero(w_tern))
        projections_manifest.append(
            {
                "name": name,
                "shape": [rows, cols],
                "w_tern_dtype": "int8",
                "w_tern_values": vals,
                "scale_raw_dtype": "uint16",
                "scale_grid": "Q8.8 (scale_raw/256)",
                "density": nnz / max(1, rows * cols),
            }
        )

    router_manifest: list[dict] = []
    if cfg.n_experts > 1:
        for bi, blk in enumerate(raw_model.blocks):
            if cfg.router_type == "rank2_fp32":
                tensors[f"blocks.{bi}.router.input_projection"] = (
                    blk.input_projection.detach().float().cpu().numpy()
                )
                tensors[f"blocks.{bi}.router.input_bias"] = (
                    blk.input_bias.detach().float().cpu().numpy()
                )
                tensors[f"blocks.{bi}.router.expert_projection"] = (
                    blk.expert_projection.detach().float().cpu().numpy()
                )
                tensors[f"blocks.{bi}.router.expert_bias"] = (
                    blk.expert_bias.detach().float().cpu().numpy()
                )
                router_manifest.append(
                    {
                        "block": bi,
                        "rank": int(blk.rank),
                        "dtype": "float32",
                        "tensors": [
                            f"blocks.{bi}.router.input_projection",
                            f"blocks.{bi}.router.input_bias",
                            f"blocks.{bi}.router.expert_projection",
                            f"blocks.{bi}.router.expert_bias",
                        ],
                    }
                )
            elif cfg.router_type == "ternary_norm":
                w_hard = ternarize_hard_i32(
                    blk.router.weight.detach(), blk.router.threshold.detach()
                )
                rw_tern = w_hard.to(torch.int8).cpu().numpy()
                tkey = f"blocks.{bi}.router.w_tern"
                tensors[tkey] = rw_tern
                router_manifest.append(
                    {
                        "block": bi,
                        "dtype": "int8",
                        "tensors": [tkey],
                    }
                )

    save_safetensors(out / "hardened.safetensors", tensors)

    topology: dict = {
        "d_model": cfg.d_model,
        "d_ff": cfg.d_ff,
        "n_blocks": cfg.n_blocks,
        "state_slots": cfg.state_slots,
        "n_experts": cfg.n_experts,
        "vocab": cfg.vocab,
    }
    if cfg.n_experts > 1 and cfg.router_type == "ternary_norm":
        topology["router_type"] = "ternary_norm"
    else:
        topology["router_rank"] = cfg.resolved_rank() if cfg.n_experts > 1 else None

    manifest: dict = {
        "format": MANIFEST_FORMAT,
        "topology": topology,
        "embedding": {
            "name": "embedding",
            "dtype": "float32",
            "shape": list(emb_np.shape),
        },
        "decay_raws": list(MT4_DECAY_RAWS),
        "act_fake_quant": {"range": 8.0, "qmax": 127, "grid": "Int8 symmetric [-8,8]"},
        "ternary_projections": projections_manifest,
        "routers": router_manifest,
    }
    if meta:
        manifest["meta"] = meta
    tmp_man = out / "manifest.json.tmp"
    tmp_man.write_text(json.dumps(manifest, indent=2))
    tmp_man.replace(out / "manifest.json")
    return out


@torch.no_grad()
def load_hardened(
    out_dir: str | Path,
    device: str | torch.device = "cpu",
) -> GBModel:
    """Reload a hardened export into a ``GBModel`` reproducing deployed math bit-for-bit."""
    out = Path(out_dir)
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"unexpected manifest format: {manifest.get('format')}")
    topo = manifest["topology"]
    router_type = topo.get("router_type", "rank2_fp32")
    cfg = ModelConfig(
        d_model=topo["d_model"],
        d_ff=topo["d_ff"],
        n_blocks=topo["n_blocks"],
        state_slots=topo["state_slots"],
        n_experts=topo["n_experts"],
        vocab=topo["vocab"],
        router_rank=topo.get("router_rank"),
        router_type=router_type,
        qat_weights=False,  # expert/state weights already hardened into .weight
        qat_acts=True,  # Int8 activation fake-quant is part of deployed math
    )
    model = GBModel(cfg)
    tensors = load_safetensors_numpy(out / "hardened.safetensors")

    model.embedding.copy_(torch.from_numpy(tensors["embedding"].astype(np.float32)))
    for name, proj in _ternary_projections(model):
        w_tern = tensors[f"{name}.w_tern"].astype(np.float32)
        raw = tensors[f"{name}.scale_raw"].astype(np.float32)
        dequant = w_tern * (raw / 256.0)[:, None]
        proj.weight.copy_(torch.from_numpy(dequant))
        proj.scale.fill_(1.0)
        proj.threshold.zero_()
        proj._qat = False

    if cfg.n_experts > 1:
        for bi, blk in enumerate(model.blocks):
            if router_type == "rank2_fp32":
                blk.input_projection.copy_(
                    torch.from_numpy(
                        tensors[f"blocks.{bi}.router.input_projection"].astype(np.float32)
                    )
                )
                blk.input_bias.copy_(
                    torch.from_numpy(
                        tensors[f"blocks.{bi}.router.input_bias"].astype(np.float32)
                    )
                )
                blk.expert_projection.copy_(
                    torch.from_numpy(
                        tensors[f"blocks.{bi}.router.expert_projection"].astype(np.float32)
                    )
                )
                blk.expert_bias.copy_(
                    torch.from_numpy(
                        tensors[f"blocks.{bi}.router.expert_bias"].astype(np.float32)
                    )
                )
            elif router_type == "ternary_norm":
                rw_tern = tensors[f"blocks.{bi}.router.w_tern"]
                if rw_tern.dtype != np.int8:
                    raise ValueError(
                        f"blocks.{bi}.router.w_tern dtype {rw_tern.dtype} != int8"
                    )
                if not np.all(np.isin(rw_tern, (-1, 0, 1))):
                    raise ValueError(
                        f"blocks.{bi}.router.w_tern contains non-ternary values"
                    )
                blk.router.weight.copy_(torch.from_numpy(rw_tern.astype(np.float32)))
                blk.router.threshold.zero_()
                # Keep router QAT ON so hard top-1 dispatch runs the exact int32 dot
                # product on w_tern in {-1, 0, +1} (since threshold=0 preserves {-1,0,+1}).
                blk.router.set_qat(True)

    return model.to(device)
