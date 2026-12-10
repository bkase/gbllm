"""Track C2 joint training: GBModel + additive binary product-key ROM SDM.

Wraps the dense ``gbtrain_torch.model.GBModel`` trunk (MT4 state -> 6 FFN blocks)
with Codex Astra's ``rom_sdm.RomGlobalSdmBlock`` (32 x 32 = 1,024 product-key ROM
rows, d_k = 128 sign bits of the normalized residual, d_v = 48, rank weights
[4,2,1,1]/8) inserted as an *additive residual* after FFN block ``sdm_after``
(default 2, i.e. between blocks 2 and 3 -- the same mid-stack site as
``vsa_mt4_L2``'s second state layer), and trains everything jointly from scratch
through ``harness.run_experiment`` (distilled Off -> Hard QAT, 3k steps).

Near-zero residual init: the SDM out-projection latent weights are scaled by
``out_init_scale`` (0.1) and re-TWN-calibrated, so both the float path and the
Hard-QAT row scales start at ~0.1x a default ``TernaryLinear``. (A separate
scalar gain would not survive ``calibrate_ternary_scales`` at the QAT flip, and
a Q8.8 row scale is the only hardware-representable gain anyway.)

QAT wiring: ``set_qat(w, a)`` -> trunk ``set_qat`` + ``sdm.set_hard(w and a)``
(int8 sign query, integer Hamming ranking, Int8 value codes, ternary out-proj);
``calibrate_ternary_scales`` -> trunk + ``sdm.out.calibrate``.

  PYTHONPATH=training:experiments/vsa-memory python experiments/vsa-memory/run_sdm_joint.py --verify
  ... run_sdm_joint.py --train [--steps 3000] [--name sdm_c2_joint_3k]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (str(REPO / "training"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gbtrain_torch.model import GBModel, ModelConfig, _disable_autocast, rms_norm_clip  # noqa: E402

from rom_sdm import RomGlobalSdmBlock  # noqa: E402


class SdmJointModel(nn.Module):
    """``GBModel`` with an additive ROM SDM residual after FFN block ``sdm_after``.

    Same contract as ``GBModel`` (tensor state ``[B, S]``; aux = MoE aux + SDM aux).
    """

    def __init__(
        self,
        cfg: ModelConfig,
        sdm_after: int = 2,
        d_k: int = 128,
        d_v: int = 48,
        subkeys: int = 32,
        out_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if not (0 <= sdm_after < cfg.n_blocks):
            raise ValueError(f"sdm_after must be in [0, {cfg.n_blocks})")
        self.trunk = GBModel(cfg)
        self.cfg = cfg
        self.sdm_after = sdm_after
        self.sdm = RomGlobalSdmBlock(cfg.d_model, d_k, d_v, subkeys, hard=bool(cfg.qat_weights and cfg.qat_acts))
        with torch.no_grad():
            self.sdm.out.weight.mul_(out_init_scale)
        self.sdm.out.calibrate()
        self.sdm_meta = dict(sdm_after=sdm_after, d_k=d_k, d_v=d_v, subkeys=subkeys,
                             slots=subkeys * subkeys, out_init_scale=out_init_scale)
        self.last_stats: dict[str, float] = {}

    # --- contract ------------------------------------------------------------
    @property
    def embedding(self) -> nn.Parameter:
        return self.trunk.embedding

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.trunk.set_qat(weights, acts)
        self.sdm.set_hard(bool(weights and acts))

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac: float = 0.7) -> None:
        self.trunk.calibrate_ternary_scales(delta_frac)
        self.sdm.out.calibrate(delta_frac)

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        return self.trunk.init_state(batch, device)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # --- forward ---------------------------------------------------------------
    def forward(self, ids: torch.Tensor, h: torch.Tensor):
        tr = self.trunk
        cfg = self.cfg
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            x, h_next = tr.state_block.forward_sequence(F.embedding(ids.long(), tr.embedding.float()), h.float())
            xf = x.reshape(B * T, cfg.d_model)
            oh, pr, zl = [], [], []
            sdm_aux = torch.zeros((), dtype=torch.float32, device=ids.device)
            for i, blk in enumerate(tr.blocks):
                xf, stats = blk(xf)
                if stats is not None:
                    oh.append(stats["onehot"].sum(0))
                    pr.append(stats["probs"].sum(0))
                    zl.append(stats["zloss"].sum())
                if i == self.sdm_after:
                    x_in = xf
                    xf, sst = self.sdm(xf)
                    sdm_aux = sdm_aux + sst["aux_loss"]
                    with torch.no_grad():
                        d = (xf - x_in).float()
                        self.last_stats["sdm_delta_rms"] = d.pow(2).mean().sqrt()
                        self.last_stats["sdm_resid_rms"] = x_in.float().pow(2).mean().sqrt()
                        if not self.training:  # unique() forces a host sync; skip in train steps
                            self.last_stats["sdm_rows_used"] = torch.unique(sst["slot_ids"]).numel()
            logits = F.linear(rms_norm_clip(xf), tr.embedding.float()).reshape(B, T, cfg.vocab)
            if oh:
                aux = tr._aux_from_totals(torch.stack(oh), torch.stack(pr), torch.stack(zl), B * T)
            else:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            return logits, h_next, aux + sdm_aux


def build(n_experts: int = 1, **kw) -> SdmJointModel:
    cfg = ModelConfig(d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=n_experts, vocab=1024)
    return SdmJointModel(cfg, **kw)


@torch.no_grad()
def _trunk_equivalence_check() -> float:
    """With the SDM out-proj zeroed, the wrapper equals GBModel (same params) exactly."""
    torch.manual_seed(0)
    m = build()
    m.sdm.out.weight.zero_()
    ids = torch.randint(0, 1024, (2, 16))
    a, ha, _ = m(ids, m.init_state(2))
    b, hb, _ = m.trunk(ids, m.trunk.init_state(2))
    return float(max((a - b).abs().max(), (ha - hb).abs().max()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--name", default="sdm_c2_joint_3k")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sdm-after", type=int, default=2)
    ap.add_argument("--out-init-scale", type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-lock", action="store_true")
    args = ap.parse_args(argv)

    import harness

    ok = True
    if args.verify:
        eq = _trunk_equivalence_check()
        print(f"[sdm] zero-out-proj trunk equivalence max diff: {eq:.3e}")
        torch.manual_seed(args.seed)
        m = build(sdm_after=args.sdm_after, out_init_scale=args.out_init_scale)
        for hard in (False, True):
            v = harness.verify_causality_and_parity(m, device="cpu", hard_qat=hard)
            print(f"[sdm] verify hard_qat={hard}: {json.dumps(v)}")
            ok = ok and v["ok"]
        ok = ok and eq == 0.0
        # gradients reach keys, values, out-proj and the trunk in Hard QAT train mode
        m2 = build(sdm_after=args.sdm_after, out_init_scale=args.out_init_scale)
        m2.calibrate_ternary_scales(0.7)
        m2.set_qat(True, True)
        m2.train()
        ids = torch.randint(0, 1024, (4, 32))
        lg, _, aux = m2(ids, m2.init_state(4))
        (F.cross_entropy(lg.reshape(-1, 1024), ids.roll(-1, 1).reshape(-1)) + aux).backward()
        for n in ("sdm.keys", "sdm.values", "sdm.out.weight", "sdm.out.scale", "trunk.embedding"):
            g = dict(m2.named_parameters())[n].grad
            gn = float(g.norm()) if g is not None else 0.0
            print(f"[sdm] hard grad |{n}| = {gn:.3e}")
            ok = ok and gn > 0 and bool(torch.isfinite(g).all())
        print(f"[sdm] stats: { {k: float(v) for k, v in m2.last_stats.items()} }")
        print(f"[sdm] verify {'OK' if ok else 'FAILED'}")
    if args.train:
        torch.manual_seed(args.seed)
        model = build(sdm_after=args.sdm_after, out_init_scale=args.out_init_scale)
        meta = {"kind": "SdmJointModel", "track": "C2", "base": model.cfg.to_dict(), "sdm": model.sdm_meta,
                "rom_bytes_note": "1024 x 48 Int8 values + 2 x 32 x 64-bit half keys ~= 49,664 B (3 banks + 512 B)"}
        print(f"[sdm] {args.name}: params={model.count_parameters():,} meta={model.sdm_meta}", flush=True)
        harness.run_experiment(args.name, model, meta, steps=args.steps, seed=args.seed,
                               use_lock=not args.no_lock, device=args.device)
        print(f"[sdm] {args.name} last stats: { {k: float(v) for k, v in model.last_stats.items()} }", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
