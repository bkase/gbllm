"""Config-driven PyTorch (CUDA/MPS/CPU) fp32 reference model for the Game Boy LLM.

Bit-faithful port of ``training/gbtrain/model.py`` (which mirrors the Rust
reference ``gbf-kernel/src/state_model_ref.rs`` and ``model_ref.rs``).

All computations execute in ``torch.float32`` end-to-end (explicitly guarded
against ambient BF16/FP16 autocast) so fake-quant STE rounding boundaries and
RMS reciprocal-sqrt match the MLX and Rust f32 references.

Module order per token:
  x = E[prev_id]                                     # residual stream, fp32
  (1) LinearState MT4 block: updates recurrent state, residual-adds y
  (2) for b in 0..n_blocks: pre-norm residual FFN block (dense or top-1 MoE)
  (3) final rms_norm_clip -> normed
  (4) tied head logits[v] = normed . E[v]            # E reused, no bias

Activation Int8 fake-quant attaches at EXACTLY four sites (QAT on):
  (1) after rms_norm_clip on the state-block input, before W_in
  (2) on the state out-projection output y, after W_out, before residual add
  (3) after rms_norm_clip on each FFN prenorm, before W_up
  (4) after gelu on the FFN hidden vector, before W_down

Supports two MoE router modes via ``ModelConfig.router_type``:
  * ``"rank2_fp32"``   -- legacy low-rank fp32 router on raw pre-norm residual x
                          (exact parity with ``gbtrain/model.py``).
  * ``"ternary_norm"`` -- fast Game Boy router directly on the block's
                          already-normalized Int8 pre-norm activation
                          ``q_i = round((clip(rms_norm_clip(x), -8, 8) / 8) * 127)``
                          using bias-free, unit-scale ternary weights
                          ``W_r [n_experts, d_model]`` in ``{-1, 0, +1}``,
                          exact int32 dot product for hard top-1 dispatch
                          (strict ``>``, lowest index wins ties), and STE
                          differentiable scores with optional positive training
                          temperature for aux softmax load-balance / z-loss.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- global constants pinned from gbf-kernel/src/model_ref.rs --------------
ACT_RANGE = 8.0
QMAX = 127.0
NORM_EPS = 1.0e-5
_SQRT_2_OVER_PI_F64 = (2.0 / math.sqrt(math.pi)) * (1.0 / math.sqrt(2.0))
SQRT_2_OVER_PI_F32 = float(np.float32(_SQRT_2_OVER_PI_F64))
MT4_RATES = (0.5, 0.75, 0.875, 0.9375)
MT4_DECAY_RAWS = (128, 192, 224, 240)

VALID_ROUTER_TYPES = ("rank2_fp32", "ternary_norm")


# --- quant / norm / activation primitives (exact spec formulas, fp32) ------
def rms_norm_clip(x: torch.Tensor) -> torch.Tensor:
    """rms_norm_clip over the last axis (architectural, always on)."""
    x32 = x.float()
    n = x32.shape[-1]
    sum_sq = torch.sum(x32 * x32, dim=-1, keepdim=True)
    mean_sq = sum_sq / n
    rms = torch.sqrt(mean_sq + NORM_EPS)
    return torch.clamp(x32 / rms, -ACT_RANGE, ACT_RANGE)


def quantize_act_int8(v: torch.Tensor) -> torch.Tensor:
    """Quantize activation tensor onto signed Int8 grid ``[-127, 127]`` (int32).

    Exact formula matching ``act_fake_quant``:
      ``q = clamp(round((clamp(v, -8, 8) / 8) * 127), -127, 127)``.
    """
    clamped = torch.clamp(v.float(), -ACT_RANGE, ACT_RANGE)
    return torch.clamp(torch.round((clamped / ACT_RANGE) * QMAX), -QMAX, QMAX).to(
        torch.int32
    )


def act_fake_quant(v: torch.Tensor) -> torch.Tensor:
    """Int8 signed activation fake-quant on [-8, 8], round-ties-even STE."""
    v32 = v.float()
    clamped = torch.clamp(v32, -ACT_RANGE, ACT_RANGE)
    q = torch.clamp(torch.round((clamped / ACT_RANGE) * QMAX), -QMAX, QMAX)
    quant = (q / QMAX) * ACT_RANGE
    return clamped + (quant - clamped).detach()


def gelu_approx(x: torch.Tensor) -> torch.Tensor:
    """Tanh-approx GELU matching ``gelu_approx_f32`` in ``model_ref.rs``."""
    x32 = x.float()
    inner = x32 + x32 * x32 * x32 * 0.044715
    inner = inner * SQRT_2_OVER_PI_F32
    return (x32 * (torch.tanh(inner) + 1.0)) * 0.5


def ternarize_hard_i32(weight: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Hard ternarization to int32 ``{-1, 0, +1}`` (ties to 0)."""
    w32 = weight.float()
    thr32 = threshold.float()
    return (w32 > thr32).to(torch.int32) - (w32 < -thr32).to(torch.int32)


def ternarize_ste(weight: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Per-row (or scalar) threshold ternarize to {-1, 0, +1} with STE (ties to 0)."""
    w32 = weight.float()
    thr32 = threshold.float()
    tern = (w32 > thr32).to(torch.float32) - (w32 < -thr32).to(torch.float32)
    return w32 + (tern - w32).detach()


def q8_8_ste(scale: torch.Tensor) -> torch.Tensor:
    """Quantize positive scale onto the Q8.8 grid (scale_raw u16 / 256) with STE."""
    s32 = scale.float()
    raw = torch.clamp(torch.round(s32 * 256.0), 0.0, 65535.0)
    quant = raw / 256.0
    return s32 + (quant - s32).detach()


def ternary_norm_int_scores(
    q_i32: torch.Tensor,
    w_hard_i32: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Exact int32 dot product ``score[n, e] = sum_i W_hard[e, i] * q[n, i]``.

    Executes strictly in ``int32`` across CPU, CUDA, and MPS (immune to TF32 or
    floating-point rounding) in bounded memory chunks.
    """
    n_tok = q_i32.shape[0]
    if n_tok == 0:
        return torch.empty(
            (0, w_hard_i32.shape[0]), dtype=torch.int32, device=q_i32.device
        )
    if n_tok <= chunk_size:
        return (q_i32.unsqueeze(1) * w_hard_i32.unsqueeze(0)).sum(
            dim=-1, dtype=torch.int32
        )
    parts = [
        (q_i32[i : i + chunk_size].unsqueeze(1) * w_hard_i32.unsqueeze(0)).sum(
            dim=-1, dtype=torch.int32
        )
        for i in range(0, n_tok, chunk_size)
    ]
    return torch.cat(parts, dim=0)


def build_decay(state_slots: int) -> np.ndarray:
    """MT4 per-slot decay [S], contiguous 4-band layout."""
    if state_slots % 4 != 0:
        raise ValueError(f"state_slots must be divisible by 4, got {state_slots}")
    spr = state_slots // 4
    decay = np.empty(state_slots, dtype=np.float32)
    for s in range(state_slots):
        decay[s] = MT4_RATES[s // spr]
    return decay


# --- config ----------------------------------------------------------------
@dataclass
class ModelConfig:
    d_model: int = 512
    d_ff: int = 1024
    n_blocks: int = 6
    state_slots: int = 512
    n_experts: int = 1  # 1 == dense FFN; >1 == top-1 MoE
    vocab: int = 1024
    router_rank: int | None = None  # None -> clamp(ceil(n_experts/4), 1, 8)
    router_type: str = "rank2_fp32"  # "rank2_fp32" | "ternary_norm"
    # Training-only positive temperature dividing ternary_norm STE scores before
    # aux softmax / z-loss (does not affect hard int32 top-1 dispatch).
    router_temperature: float = 1.0
    # Training-only straight-through unit gate (`1.0 + (log_p_sel - log_p_sel.detach())`):
    # forward value is bit-exact 1.0 (matching Game Boy hardware unit gate), while
    # backward routes task CE/KL gradients into the router weights for specialization.
    router_st_gate: bool = False
    qat_weights: bool = False
    qat_acts: bool = False
    lambda_zrouter: float = 1e-3
    lambda_balance: float = 1e-2

    def __post_init__(self) -> None:
        if self.router_type not in VALID_ROUTER_TYPES:
            raise ValueError(
                f"router_type must be one of {VALID_ROUTER_TYPES}, got {self.router_type!r}"
            )
        if self.router_temperature <= 0.0:
            raise ValueError(
                f"router_temperature must be > 0, got {self.router_temperature}"
            )
        if self.state_slots % 4 != 0:
            raise ValueError(f"state_slots must be divisible by 4, got {self.state_slots}")
        if self.n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self.n_experts}")

    def resolved_rank(self) -> int:
        if self.router_rank is not None:
            return self.router_rank
        return max(1, min(8, math.ceil(self.n_experts / 4)))

    def to_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "n_blocks": self.n_blocks,
            "state_slots": self.state_slots,
            "n_experts": self.n_experts,
            "vocab": self.vocab,
            "router_rank": self.router_rank,
            "router_type": self.router_type,
            "router_temperature": self.router_temperature,
            "router_st_gate": self.router_st_gate,
            "qat_weights": self.qat_weights,
            "qat_acts": self.qat_acts,
            "lambda_zrouter": self.lambda_zrouter,
            "lambda_balance": self.lambda_balance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f: d[f] for f in d if f in cls.__dataclass_fields__}
        return cls(**known)


# --- ternary projection ----------------------------------------------------
class TernaryLinear(nn.Module):
    """Ternary-QAT-capable linear projection: ``out_r = sum_c w_rc * scale_r * x_c``."""

    def __init__(self, rows: int, cols: int, qat: bool = False) -> None:
        super().__init__()
        self.rows = rows
        self.cols = cols
        std = 1.0 / math.sqrt(cols)
        self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.float32) * std)
        self.scale = nn.Parameter(torch.ones(rows, dtype=torch.float32))
        # threshold has zero gradient under STE -> buffer (not decayed by AdamW).
        self.register_buffer("threshold", torch.zeros(rows, 1, dtype=torch.float32))
        self._qat = qat

    def set_qat(self, weights: bool) -> None:
        self._qat = bool(weights)

    @torch.no_grad()
    def calibrate(self, delta_frac: float = 0.7) -> None:
        """TWN-style per-row calibration of ``(threshold, scale)`` from latent weights."""
        absw = self.weight.detach().float().abs()
        row_mean = absw.mean(dim=1, keepdim=True)
        thr = delta_frac * row_mean
        mask = (absw > thr).to(torch.float32)
        nnz = mask.sum(dim=1)
        scale = (absw * mask).sum(dim=1) / torch.clamp(nnz, min=1.0)
        self.threshold.copy_(thr)
        self.scale.copy_(torch.clamp(scale, min=1.0 / 256.0))

    def effective_weight(self) -> torch.Tensor:
        if not self._qat:
            return self.weight.float()
        tern = ternarize_ste(self.weight, self.threshold)
        sc = q8_8_ste(self.scale)
        return tern * sc[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.effective_weight())


class TernaryNormRouter(nn.Module):
    """Bias-free, unit-scale ternary router over the block's Int8 pre-norm activation.

    Matches the Track A / Track B ``ternary_norm`` contract:
      * ``W_hard[e, i] in {-1, 0, +1}``, shape ``[n_experts, d_model]``, zero bias,
        implicit unit scale (1.0), unit expert gate.
      * Hard top-1 dispatch (when QAT weights ON or hardened): exact int32 dot
        ``score_e = sum_i W_hard[e, i] * q_i`` with lowest-index tiebreak (strict ``>``).
      * Differentiable scores for aux softmax load-balance / z-loss use STE
        ``ternarize_ste(weight, threshold)`` over ``normed`` divided by a positive
        training-only ``temperature``.
    """

    def __init__(
        self,
        n_experts: int,
        d_model: int,
        qat: bool = False,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.temperature = float(temperature)
        std = 1.0 / math.sqrt(d_model)
        self.weight = nn.Parameter(
            torch.randn(n_experts, d_model, dtype=torch.float32) * std
        )
        self.register_buffer("threshold", torch.zeros(n_experts, 1, dtype=torch.float32))
        self._qat = qat

    def set_qat(self, weights: bool) -> None:
        self._qat = bool(weights)

    @torch.no_grad()
    def calibrate(self, delta_frac: float = 0.7) -> None:
        """Calibrate per-row ternarization threshold from latent router weights."""
        absw = self.weight.detach().float().abs()
        thr = delta_frac * absw.mean(dim=1, keepdim=True)
        self.threshold.copy_(thr)

    def hard_weight_i32(self) -> torch.Tensor:
        return ternarize_hard_i32(self.weight.detach(), self.threshold.detach())

    def forward(
        self,
        normed: torch.Tensor,
        q_i32: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(probs [N, E], idx [N], onehot [N, E], zloss [N])``."""
        if self._qat:
            w_ste = ternarize_ste(self.weight, self.threshold)
            raw = F.linear(normed, w_ste)
            q = quantize_act_int8(normed) if q_i32 is None else q_i32
            int_scores = ternary_norm_int_scores(q, self.hard_weight_i32())
            idx = torch.argmax(int_scores, dim=-1)  # strict > -> lowest-index tiebreak
        else:
            raw = F.linear(normed, self.weight.float())
            idx = torch.argmax(raw, dim=-1)

        aux_logits = raw / self.temperature
        probs = F.softmax(aux_logits, dim=-1)
        onehot = F.one_hot(idx, num_classes=self.n_experts).to(torch.float32)
        zloss = torch.logsumexp(aux_logits, dim=-1) ** 2
        return probs, idx, onehot, zloss


# --- FFN expert ------------------------------------------------------------
class FFNExpert(nn.Module):
    """Pre-norm residual FFN expert returning only the residual delta."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.up = TernaryLinear(cfg.d_ff, cfg.d_model, qat=cfg.qat_weights)
        self.down = TernaryLinear(cfg.d_model, cfg.d_ff, qat=cfg.qat_weights)
        self._qat_acts = cfg.qat_acts

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.up.set_qat(weights)
        self.down.set_qat(weights)
        self._qat_acts = bool(acts)

    def delta_from_normed(self, normed: torch.Tensor) -> torch.Tensor:
        hidden = self.up(normed)
        hidden = gelu_approx(hidden)
        if self._qat_acts:  # site (4): gelu THEN quant
            hidden = act_fake_quant(hidden)
        return self.down(hidden)

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        normed = rms_norm_clip(x)
        if self._qat_acts:  # site (3)
            normed = act_fake_quant(normed)
        return self.delta_from_normed(normed)


# --- MoE / dense FFN block -------------------------------------------------
class MoEBlock(nn.Module):
    """Dense FFN (n_experts==1) or top-1 MoE over n_experts experts.

    Uses contiguous permutation sparse dispatch (sort tokens by assigned expert,
    split zero-copy views, run each expert once on its contiguous slice, scatter
    back via ``index_copy``) for 1x total FFN compute on GPU.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.router_type = cfg.router_type
        self.router_st_gate = cfg.router_st_gate
        self._qat_acts = cfg.qat_acts
        self.experts = nn.ModuleList([FFNExpert(cfg) for _ in range(cfg.n_experts)])

        if cfg.n_experts > 1:
            if cfg.router_type == "rank2_fp32":
                rank = cfg.resolved_rank()
                self.rank = rank
                self.input_projection = nn.Parameter(
                    torch.randn(rank, cfg.d_model, dtype=torch.float32)
                    * (1.0 / math.sqrt(cfg.d_model))
                )
                self.input_bias = nn.Parameter(torch.zeros(rank, dtype=torch.float32))
                self.expert_projection = nn.Parameter(
                    torch.randn(cfg.n_experts, rank, dtype=torch.float32)
                    * (1.0 / math.sqrt(rank))
                )
                self.expert_bias = nn.Parameter(
                    torch.zeros(cfg.n_experts, dtype=torch.float32)
                )
            elif cfg.router_type == "ternary_norm":
                self.rank = None
                self.router = TernaryNormRouter(
                    cfg.n_experts,
                    cfg.d_model,
                    qat=cfg.qat_weights,
                    temperature=cfg.router_temperature,
                )

    def set_qat(self, weights: bool, acts: bool) -> None:
        self._qat_acts = bool(acts)
        for e in self.experts:
            e.set_qat(weights, acts)
        if self.n_experts > 1 and self.router_type == "ternary_norm":
            self.router.set_qat(weights)

    def _route(
        self,
        xf: torch.Tensor,
        normed: torch.Tensor,
        q_i32: torch.Tensor | None = None,
    ):
        if self.router_type == "rank2_fp32":
            hid = F.linear(xf, self.input_projection.float(), self.input_bias.float())
            raw = F.linear(hid, self.expert_projection.float(), self.expert_bias.float())
            probs = F.softmax(raw, dim=-1)
            idx = torch.argmax(raw, dim=-1)  # lowest-index tiebreak
            onehot = F.one_hot(idx, num_classes=self.n_experts).to(torch.float32)
            zloss = torch.logsumexp(raw, dim=-1) ** 2
            return probs, idx, onehot, zloss
        return self.router(normed, q_i32=q_i32)

    def _apply_st_gate(
        self,
        out: torch.Tensor,
        probs: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        if not self.router_st_gate:
            return out
        p_sel = probs.gather(1, idx.unsqueeze(1)).clamp(min=1e-7)
        log_p_sel = torch.log(p_sel)
        st_gate = 1.0 + (log_p_sel - log_p_sel.detach())
        return out * st_gate

    def forward(self, x: torch.Tensor):
        x32 = x.float()
        if self.n_experts == 1:
            return x32 + self.experts[0].delta(x32), None

        lead = x32.shape[:-1]
        d = x32.shape[-1]
        xf = x32.reshape(-1, d)  # [N, D]
        n_tok = xf.shape[0]

        normed_pre = rms_norm_clip(xf)
        if self._qat_acts:  # site (3)
            normed = act_fake_quant(normed_pre)
            q_i32 = (
                quantize_act_int8(normed_pre)
                if self.router_type == "ternary_norm"
                else None
            )
        else:
            normed = normed_pre
            q_i32 = None

        probs, idx, onehot, zloss = self._route(xf, normed, q_i32=q_i32)
        stats = {"onehot": onehot, "probs": probs, "zloss": zloss}
        if n_tok == 0:
            return x32, stats

        # Contiguous sort -> zero-copy split -> per-expert GEMM -> scatter back.
        order = torch.argsort(idx)
        counts = (
            torch.zeros(self.n_experts, dtype=torch.int64, device=idx.device)
            .scatter_add_(0, idx, torch.ones_like(idx))
            .tolist()
        )
        normed_sorted = normed.index_select(0, order)
        chunks = torch.split(normed_sorted, counts, dim=0)
        out_chunks: list[torch.Tensor] = []
        for e, sub in enumerate(chunks):
            if sub.shape[0] > 0:
                out_chunks.append(self.experts[e].delta_from_normed(sub))
        out_sorted = torch.cat(out_chunks, dim=0)
        out = torch.zeros_like(xf).index_copy(0, order, out_sorted)
        out = self._apply_st_gate(out, probs, idx)
        x_out = (xf + out).reshape(*lead, d)
        return x_out, stats

    def forward_dense(self, x: torch.Tensor):
        """Reference dense-compute-then-select forward (for parity tests)."""
        x32 = x.float()
        if self.n_experts == 1:
            return x32 + self.experts[0].delta(x32), None

        lead = x32.shape[:-1]
        d = x32.shape[-1]
        xf = x32.reshape(-1, d)
        normed_pre = rms_norm_clip(xf)
        if self._qat_acts:
            normed = act_fake_quant(normed_pre)
            q_i32 = (
                quantize_act_int8(normed_pre)
                if self.router_type == "ternary_norm"
                else None
            )
        else:
            normed = normed_pre
            q_i32 = None
        probs, idx, onehot, zloss = self._route(xf, normed, q_i32=q_i32)
        deltas = torch.stack(
            [e.delta_from_normed(normed) for e in self.experts], dim=1
        )  # [N, E, D]
        sel_delta = torch.sum(onehot.unsqueeze(-1) * deltas, dim=1)
        sel_delta = self._apply_st_gate(sel_delta, probs, idx)
        x_out = (xf + sel_delta).reshape(*lead, d)
        stats = {"onehot": onehot, "probs": probs, "zloss": zloss}
        return x_out, stats


# --- LinearState MT4 recurrent block ---------------------------------------
class LinearStateBlock(nn.Module):
    """LinearState MT4 recurrent block with parallel prefix scan for sequences."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.state_in = TernaryLinear(cfg.state_slots, cfg.d_model, qat=cfg.qat_weights)
        self.state_out = TernaryLinear(cfg.d_model, cfg.state_slots, qat=cfg.qat_weights)
        self._qat_acts = cfg.qat_acts
        self.register_buffer(
            "decay",
            torch.from_numpy(build_decay(cfg.state_slots)),
            persistent=False,
        )

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.state_in.set_qat(weights)
        self.state_out.set_qat(weights)
        self._qat_acts = bool(acts)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        x32 = x.float()
        h32 = h.float()
        normed = rms_norm_clip(x32)
        if self._qat_acts:  # site (1)
            normed = act_fake_quant(normed)
        delta = self.state_in(normed)  # [B, S]
        h_next = h32 * self.decay + delta
        y = self.state_out(h_next)  # [B, D]
        if self._qat_acts:  # site (2)
            y = act_fake_quant(y)
        return x32 + y, h_next

    def _scan_parallel(self, delta_all: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Exact associative Hillis-Steele prefix scan for ``h_t = decay*h_{t-1} + delta_t``.

        Runs in ``ceil(log2(T))`` vectorized tensor ops (8 ops for T=256) with
        no divisions and only bounded decay powers ``d^(2^k) in (0, 1)``.
        """
        T = delta_all.shape[1]
        decay = self.decay  # [S]
        first = delta_all[:, :1] + (h * decay).unsqueeze(1)
        H = first if T == 1 else torch.cat([first, delta_all[:, 1:]], dim=1)
        d_pow = decay.view(1, 1, -1)
        step = 1
        while step < T:
            H = torch.cat([H[:, :step], H[:, step:] + d_pow * H[:, :-step]], dim=1)
            d_pow = d_pow * d_pow
            step <<= 1
        return H

    def forward_sequence(self, x_all: torch.Tensor, h: torch.Tensor):
        """Whole-window forward ``[B, T, D], [B, S] -> ([B, T, D], [B, S])``."""
        x32 = x_all.float()
        h32 = h.float()
        T = x32.shape[1]
        if T == 0:
            return x32, h32
        normed = rms_norm_clip(x32)
        if self._qat_acts:  # site (1)
            normed = act_fake_quant(normed)
        delta_all = self.state_in(normed)  # [B, T, S]
        H = self._scan_parallel(delta_all, h32)  # [B, T, S]
        y_all = self.state_out(H)  # [B, T, D]
        if self._qat_acts:  # site (2)
            y_all = act_fake_quant(y_all)
        return x32 + y_all, H[:, -1]

    def forward_sequence_sequential(self, x_all: torch.Tensor, h: torch.Tensor):
        """Sequential reference scan for parity verification."""
        x32 = x_all.float()
        h32 = h.float()
        T = x32.shape[1]
        if T == 0:
            return x32, h32
        normed = rms_norm_clip(x32)
        if self._qat_acts:
            normed = act_fake_quant(normed)
        delta_all = self.state_in(normed)
        hs = []
        ht = h32
        for t in range(T):
            ht = ht * self.decay + delta_all[:, t]
            hs.append(ht)
        H = torch.stack(hs, dim=1)
        y_all = self.state_out(H)
        if self._qat_acts:
            y_all = act_fake_quant(y_all)
        return x32 + y_all, ht


def _disable_autocast(device_type: str):
    """Disable ambient autocast safely across CUDA, CPU, and all MPS PyTorch versions."""
    if device_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    if torch.is_autocast_enabled(device_type) if hasattr(torch, "is_autocast_enabled") else False:
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


# --- full student model ----------------------------------------------------
class GBModel(nn.Module):
    """Exact PyTorch port of ``gbtrain.model.GBModel``."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        std = 1.0 / math.sqrt(cfg.d_model)
        self.embedding = nn.Parameter(
            torch.randn(cfg.vocab, cfg.d_model, dtype=torch.float32) * std
        )
        self.state_block = LinearStateBlock(cfg)
        self.blocks = nn.ModuleList([MoEBlock(cfg) for _ in range(cfg.n_blocks)])

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.state_block.set_qat(weights, acts)
        for blk in self.blocks:
            blk.set_qat(weights, acts)
        self.cfg.qat_weights = bool(weights)
        self.cfg.qat_acts = bool(acts)

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac: float = 0.7) -> None:
        """TWN-calibrate every ternary projection (and ternary router if enabled)."""
        self.state_block.state_in.calibrate(delta_frac)
        self.state_block.state_out.calibrate(delta_frac)
        for blk in self.blocks:
            if blk.n_experts > 1 and blk.router_type == "ternary_norm":
                blk.router.calibrate(delta_frac)
            for expert in blk.experts:
                expert.up.calibrate(delta_frac)
                expert.down.calibrate(delta_frac)

    def init_state(
        self,
        batch: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        dev = self.embedding.device if device is None else torch.device(device)
        return torch.zeros(batch, self.cfg.state_slots, dtype=torch.float32, device=dev)

    def _aux_from_totals(
        self,
        block_onehot: torch.Tensor,
        block_probs: torch.Tensor,
        block_zloss: torch.Tensor,
        tok_count: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        # Hard top-1 assignments are stop-gradient dispatch provenance.
        f = (block_onehot / tok_count).detach()  # [L, E]
        p = block_probs / tok_count  # [L, E]
        balance = cfg.n_experts * torch.sum(f * p)
        zrouter = torch.sum(block_zloss) / tok_count
        return cfg.lambda_balance * balance + cfg.lambda_zrouter * zrouter

    def forward(self, ids: torch.Tensor, h: torch.Tensor):
        """``ids [B, T] long -> (logits [B, T, V], new_h [B, S], aux scalar)``."""
        # Always run student math in fp32 so STE fake-quant boundaries never shift.
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            cfg = self.cfg
            embed_all = F.embedding(ids.long(), self.embedding.float())  # [B, T, D]
            x_all, h_next = self.state_block.forward_sequence(embed_all, h.float())

            xf = x_all.reshape(B * T, cfg.d_model)
            block_onehot: list[torch.Tensor] = []
            block_probs: list[torch.Tensor] = []
            block_zloss: list[torch.Tensor] = []
            for blk in self.blocks:
                xf, stats = blk(xf)
                if stats is not None:
                    block_onehot.append(torch.sum(stats["onehot"], dim=0))
                    block_probs.append(torch.sum(stats["probs"], dim=0))
                    block_zloss.append(torch.sum(stats["zloss"]))

            normed = rms_norm_clip(xf)
            logits = F.linear(normed, self.embedding.float()).reshape(B, T, cfg.vocab)

            if not block_onehot:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            else:
                aux = self._aux_from_totals(
                    torch.stack(block_onehot),
                    torch.stack(block_probs),
                    torch.stack(block_zloss),
                    B * T,
                )
            return logits, h_next, aux

    def _forward_per_token(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        dense_moe: bool = False,
    ):
        """Sequential per-token reference forward for parity verification."""
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            cfg = self.cfg
            block_onehot: list[torch.Tensor | None] = [None] * len(self.blocks)
            block_probs: list[torch.Tensor | None] = [None] * len(self.blocks)
            block_zloss: list[torch.Tensor | None] = [None] * len(self.blocks)
            tok_count = 0
            logits_steps: list[torch.Tensor] = []
            ht = h.float()
            for t in range(T):
                x = F.embedding(ids[:, t].long(), self.embedding.float())
                x, ht = self.state_block(x, ht)
                for bi, blk in enumerate(self.blocks):
                    x, stats = blk.forward_dense(x) if dense_moe else blk(x)
                    if stats is not None:
                        oh = torch.sum(stats["onehot"], dim=0)
                        pr = torch.sum(stats["probs"], dim=0)
                        zl = torch.sum(stats["zloss"])
                        if block_onehot[bi] is None:
                            block_onehot[bi] = oh
                            block_probs[bi] = pr
                            block_zloss[bi] = zl
                        else:
                            block_onehot[bi] = block_onehot[bi] + oh
                            block_probs[bi] = block_probs[bi] + pr
                            block_zloss[bi] = block_zloss[bi] + zl
                normed = rms_norm_clip(x)
                logits_steps.append(F.linear(normed, self.embedding.float()))
                tok_count += B
            logits = torch.stack(logits_steps, dim=1)
            if not block_onehot or block_onehot[0] is None:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            else:
                aux = self._aux_from_totals(
                    torch.stack([t for t in block_onehot if t is not None]),
                    torch.stack([t for t in block_probs if t is not None]),
                    torch.stack([t for t in block_zloss if t is not None]),
                    tok_count,
                )
            return logits, ht, aux

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
