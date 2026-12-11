"""Track A -- VSA state blocks & multi-layer recurrence for the Game Boy student.

All state blocks share the LinearState MT4 skeleton from
``gbtrain_torch.model.LinearStateBlock`` (same ``TernaryLinear`` projections,
same ``rms_norm_clip`` -> Int8 fake-quant site (1) on the input, same Int8
fake-quant site (2) on the out-projection, same 4-band MT4 decay layout from
``build_decay``) and differ only in the write / read rule:

==========  ===============================================================
kind        recurrence (per slot s; ``P`` = per-band cyclic roll by 1 slot)
==========  ===============================================================
``mt4``     ``h_t = d*h_{t-1} + delta_t``;           ``y = W_out h_t``
``a1a``     ``h_t = d*h_{t-1} + k_t*delta_t``;       ``y = W_out (q_t*h_t)``
``a1b``     ``h_t = d*P(h_{t-1}) + delta_t``;        ``y = W_out h_t``
``a1c``     ``h_t = d*P(h_{t-1}) + k_t*delta_t``;    ``y = W_out (q_t*h_t)``
``a2``      ``h_t = a_t*h_{t-1} + k_t*delta_t``,  ``a_t = d*(1 - k_t^2/2)``
``a2p``     A2 with the per-band roll ``P`` (bonus combination)
==========  ===============================================================

* ``k_t, q_t in {-1,+1}`` (A1) are ``sign`` of a ternary projection of the
  already-normalized Int8 input. Sign is scale-invariant, so on the LR35902 the
  key/query projections are unit-scale ternary int dot products followed by a
  sign-bit test; binding ``k*delta`` / unbinding ``q*h`` are conditional
  negates (no multiplies). Gradient: hardtanh STE (``d sign/dz = 1`` on
  ``|z| <= sign_window``).
* ``k_t in {-1,0,+1}`` (A2) thresholds the key pre-activation against a
  per-slot calibrated threshold (running EMA of the ``1 - write_frac`` quantile
  of ``|z|``; a fixed int16 compare on hardware). ``k=0`` preserves the slot
  with ``decay_keep``; ``k=+-1`` overwrites with ``decay_write = decay_keep/2``
  (one extra shift right). ``(a_t, b_t)`` is an affine recurrence, solved by an
  exact Hillis-Steele affine prefix scan.
* The per-band roll ``P`` is a ring-buffer index per band on hardware (zero byte
  copies). Because the MT4 decay is constant within a band, ``P`` commutes with
  the decay, and the roll by ``step`` composes exactly in the scan.

``MultiStateGBModel`` places any number of these blocks at configurable
positions in the FFN stack (``position = p`` => applied before FFN block ``p``;
``p == n_blocks`` => after the last block). Its state is a ``StateTuple`` of
per-layer ``[B, S_i]`` tensors (a ``tuple`` subclass with ``.detach()`` so it
also drops into ``gbtrain_torch.train.train_student`` /
``eval_bits_per_raw_byte`` unchanged).

Model contract (matches ``bench_eval.py``)::

    state = model.init_state(batch, device)
    logits, new_state, aux = model(ids[B, T], state)
    model.set_qat(weights, acts); model.calibrate_ternary_scales(delta_frac)
    model.count_parameters()
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from gbtrain_torch.model import (
    ACT_RANGE,
    MT4_DECAY_RAWS,
    MT4_RATES,
    QMAX,
    ModelConfig,
    MoEBlock,
    TernaryLinear,
    _disable_autocast,
    act_fake_quant,
    build_decay,
    q8_8_ste,
    quantize_act_int8,
    rms_norm_clip,
    ternarize_hard_i32,
)

N_BANDS = 4
# Extended shift-only decay bands (Codex Astra notes, decision 3): 1/2, 7/8, 31/32,
# 63/64 = Q8.8 raws (128, 224, 248, 252); longest linear half-lives 21.83 / 44.01
# tokens (vs 10.74 for MT4) at zero WRAM/SRAM/ROM/cycle cost (``h - (h >> k)``).
EXT_DECAY_RATES = (0.5, 0.875, 0.96875, 0.984375)


def build_band_decay(slots: int, rates: tuple[float, ...] = MT4_RATES) -> torch.Tensor:
    """Per-slot decay ``[S]`` in the contiguous 4-band layout of ``build_decay``.

    ``rates == MT4_RATES`` reproduces ``gbtrain_torch.model.build_decay`` bit-exactly.
    """
    if slots % N_BANDS != 0:
        raise ValueError(f"slots must be divisible by {N_BANDS}, got {slots}")
    if tuple(rates) == tuple(MT4_RATES):
        return torch.from_numpy(build_decay(slots))
    spr = slots // N_BANDS
    return torch.tensor([float(rates[s // spr]) for s in range(slots)], dtype=torch.float32)


STATE_KINDS = ("mt4", "a1a", "a1b", "a1c", "a2", "a2p")
_KIND_FLAGS = {
    #        key          query  permute
    "mt4": (None, False, False),
    "a1a": ("bipolar", True, False),
    "a1b": (None, False, True),
    "a1c": ("bipolar", True, True),
    "a2": ("ternary", False, False),
    "a2p": ("ternary", False, True),
}


# --- STE primitives ----------------------------------------------------------
def _hard_with_grad(hard: torch.Tensor, surrogate: torch.Tensor) -> torch.Tensor:
    """Forward value is bit-exact ``hard``; gradient is that of ``surrogate``."""
    return hard.detach() + (surrogate - surrogate.detach())


def sign_ste(z: torch.Tensor, window: float = 1.0) -> torch.Tensor:
    """``sign(z) in {-1,+1}`` (``z == 0 -> +1``: sign-bit clear) with hardtanh STE.

    Gradient ``1/window`` on ``|z| <= window`` and zero outside, so the STE can
    neither explode (bounded) nor die everywhere (unit slope near the boundary).
    """
    hard = torch.where(z >= 0, 1.0, -1.0).to(z.dtype)
    return _hard_with_grad(hard, torch.clamp(z / window, -1.0, 1.0))


def ternary_act_ste(z: torch.Tensor, thr: torch.Tensor, window_mult: float = 2.0) -> torch.Tensor:
    """``k = (z > thr) - (z < -thr) in {-1,0,+1}`` with a hardtanh STE of half-width
    ``window_mult * thr`` (covers both transitions at ``+-thr``)."""
    hard = (z > thr).to(z.dtype) - (z < -thr).to(z.dtype)
    c = torch.clamp(thr * window_mult, min=1e-6)
    return _hard_with_grad(hard, torch.clamp(z / c, -1.0, 1.0))


def exact_hard_preact(lin: TernaryLinear, normed: torch.Tensor, q_f: torch.Tensor | None) -> torch.Tensor:
    """Key/query pre-activation whose forward value is decided in exact integer units.

    Under Hard QAT (ternary weights + Int8 acts) the LR35902 computes
    ``int_dot = sum_i W_hard[r, i] * q_i`` exactly; a float GEMM of the fake-quant
    values can leave ``+-1e-8`` residue where ``int_dot == 0`` and flip ``sign``
    depending on summation order (full-window vs. T=1 stepping). Integer-valued
    fp32 GEMM is exact here (``|int_dot| <= 127 * d_model < 2^24``), so the
    forward value is ``int_dot * scale_q8.8 * 8/127`` (deterministic, sign- and
    threshold-faithful), with the float STE path as the gradient surrogate.
    """
    z = lin(normed)
    if q_f is None or not lin._qat:
        return z
    w_hard = ternarize_hard_i32(lin.weight.detach(), lin.threshold.detach()).to(torch.float32)
    zi = F.linear(q_f, w_hard)
    sc = q8_8_ste(lin.scale.detach()) * (ACT_RANGE / QMAX)
    return _hard_with_grad(zi * sc, z)


# --- per-band cyclic roll ----------------------------------------------------
class BandRoller:
    """Roll each of the ``N_BANDS`` contiguous MT4 bands cyclically.

    ``roll(x, m)[..., b*spr + j] = x[..., b*spr + (j - shift_b*m) % spr]`` (the
    ``torch.roll`` convention), implemented as one ``index_select`` with a
    cached permutation per ``(m, device)``.
    """

    def __init__(self, slots: int, shifts: tuple[int, ...] = (1, 1, 1, 1)) -> None:
        if slots % N_BANDS != 0:
            raise ValueError(f"slots must be divisible by {N_BANDS}, got {slots}")
        if len(shifts) != N_BANDS:
            raise ValueError(f"need {N_BANDS} band shifts, got {shifts}")
        self.slots = slots
        self.spr = slots // N_BANDS
        self.shifts = tuple(int(s) for s in shifts)
        self._cache: dict[tuple[int, str], torch.Tensor] = {}

    def index(self, m: int, device: torch.device) -> torch.Tensor | None:
        key = (int(m), str(device))
        if key not in self._cache:
            spr = self.spr
            src = []
            for b in range(N_BANDS):
                sh = (self.shifts[b] * m) % spr
                src.extend(b * spr + (j - sh) % spr for j in range(spr))
            idx = torch.tensor(src, dtype=torch.long, device=device)
            ident = all(src[i] == i for i in range(self.slots))
            self._cache[key] = None if ident else idx
        return self._cache[key]

    def roll(self, x: torch.Tensor, m: int) -> torch.Tensor:
        idx = self.index(m, x.device)
        return x if idx is None else x.index_select(-1, idx)


# --- scans -------------------------------------------------------------------
def band_affine_scan(
    b: torch.Tensor,
    h0: torch.Tensor,
    decay: torch.Tensor,
    a: torch.Tensor | None = None,
    roller: BandRoller | None = None,
) -> torch.Tensor:
    """Exact Hillis-Steele prefix scan of ``h_t = A_t * P(h_{t-1}) + b_t``.

    ``b [B,T,S]``, ``h0 [B,S]``, ``decay [S]``; ``A_t = decay`` if ``a is None``
    else ``a[:, t]`` (``[B,T,S]``); ``P`` = ``roller.roll(., 1)`` or identity.
    Runs in ``ceil(log2(T))`` vectorized levels. Composition rule for the
    segment ``(t-step, t]`` after the segment ending at ``t-step``::

        H[t] <- A[t] * P^step(H[t-step]) + H[t]
        A[t] <- A[t] * P^step(A[t-step])

    (for time-invariant per-band decay, ``A = decay^step`` is roll-invariant,
    so only the bounded powers ``d^(2^k)`` are carried.) No divisions.
    """
    T = b.shape[1]

    def P(x: torch.Tensor, m: int) -> torch.Tensor:
        return x if roller is None else roller.roll(x, m)

    a0 = decay if a is None else a[:, 0]
    first = b[:, :1] + (a0 * P(h0, 1)).unsqueeze(1)
    H = first if T == 1 else torch.cat([first, b[:, 1:]], dim=1)
    step = 1
    if a is None:
        d_pow = decay.view(1, 1, -1)
        while step < T:
            H = torch.cat([H[:, :step], H[:, step:] + d_pow * P(H[:, :-step], step)], dim=1)
            d_pow = d_pow * d_pow
            step <<= 1
    else:
        A = a
        while step < T:
            A_hi = A[:, step:]
            H = torch.cat([H[:, :step], H[:, step:] + A_hi * P(H[:, :-step], step)], dim=1)
            if step * 2 < T:  # last level's A is never consumed
                A = torch.cat([A[:, :step], A_hi * P(A[:, :-step], step)], dim=1)
            step <<= 1
    return H


def band_affine_sequential(
    b: torch.Tensor,
    h0: torch.Tensor,
    decay: torch.Tensor,
    a: torch.Tensor | None = None,
    roller: BandRoller | None = None,
) -> torch.Tensor:
    """Sequential ``T=1``-step reference for :func:`band_affine_scan`."""
    h = h0
    hs = []
    for t in range(b.shape[1]):
        at = decay if a is None else a[:, t]
        hp = h if roller is None else roller.roll(h, 1)
        h = at * hp + b[:, t]
        hs.append(h)
    return torch.stack(hs, dim=1)


# --- state block -------------------------------------------------------------
@dataclass
class StateSpec:
    """One recurrent state layer.

    ``position``: applied before FFN block ``position`` (``== n_blocks`` => after
    the last block). ``kind`` in :data:`STATE_KINDS`.
    """

    kind: str = "mt4"
    slots: int = 192
    position: int = 0
    # Read options (A1a/A1c; also A2 when ``select_query``)
    n_read_heads: int = 1  # R query heads: y = W_out [q_1*h, ..., q_R*h (, h)]
    bypass: bool = False  # also feed the unbound h to W_out (residual bypass)
    tie_kq: bool = False  # q_t := k_t (one projection; self-unbinding at t)
    select_query: bool = False  # A2/A2p: bind the read with a bipolar query
    # Key/query sharing: one key/query bit drives ``kq_share`` consecutive slots
    # (inside a band) -> W_k / W_q shrink by that factor.
    kq_share: int = 1
    sign_window: float = 1.0
    # A2 selective write
    write_frac: float = 0.5  # target fraction of slots with k != 0
    thr_momentum: float = 0.05
    ternary_window_mult: float = 2.0
    # A1b/A1c/A2p per-band roll per step (slots); 0 disables a band's roll
    band_shifts: tuple[int, int, int, int] = (1, 1, 1, 1)
    # Per-band keep decay (must be exact Q8.8: rate * 256 integral, in (0, 1)).
    # Default = MT4 (0.5, 0.75, 0.875, 0.9375); see EXT_DECAY_RATES.
    decay_rates: tuple[float, float, float, float] = MT4_RATES

    def __post_init__(self) -> None:
        if self.kind not in STATE_KINDS:
            raise ValueError(f"kind must be one of {STATE_KINDS}, got {self.kind!r}")
        if self.slots % (N_BANDS * self.kq_share) != 0:
            raise ValueError(
                f"slots ({self.slots}) must be divisible by 4*kq_share ({4 * self.kq_share})"
            )
        if self.n_read_heads < 1:
            raise ValueError("n_read_heads must be >= 1")
        if not (0.0 < self.write_frac < 1.0):
            raise ValueError("write_frac must be in (0, 1)")
        if self.tie_kq and self.n_read_heads != 1:
            raise ValueError("tie_kq requires n_read_heads == 1")
        self.band_shifts = tuple(int(s) for s in self.band_shifts)
        self.decay_rates = tuple(float(r) for r in self.decay_rates)
        if len(self.decay_rates) != N_BANDS:
            raise ValueError(f"need {N_BANDS} decay rates, got {self.decay_rates}")
        for r in self.decay_rates:
            raw = r * 256.0
            if not (0.0 < r < 1.0) or raw != round(raw):
                raise ValueError(f"decay rate {r} must be in (0, 1) and exact Q8.8")

    @property
    def decay_raws(self) -> tuple[int, ...]:
        return tuple(int(round(r * 256)) for r in self.decay_rates)

    @property
    def key_type(self) -> str | None:
        return _KIND_FLAGS[self.kind][0]

    @property
    def uses_query(self) -> bool:
        base = _KIND_FLAGS[self.kind][1]
        return base or (self.key_type == "ternary" and self.select_query)

    @property
    def permute(self) -> bool:
        return _KIND_FLAGS[self.kind][2]

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["band_shifts"] = list(self.band_shifts)
        d["decay_rates"] = list(self.decay_rates)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StateSpec":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "band_shifts" in known:
            known["band_shifts"] = tuple(known["band_shifts"])
        if "decay_rates" in known:
            known["decay_rates"] = tuple(known["decay_rates"])
        return cls(**known)


class VSAStateBlock(nn.Module):
    """Generic MT4 / VSA-binding / band-permute / selective state block."""

    def __init__(
        self, d_model: int, spec: StateSpec, qat_weights: bool = False, qat_acts: bool = False
    ) -> None:
        super().__init__()
        self.spec = spec
        S = spec.slots
        self.slots = S
        self.d_model = d_model
        self.state_in = TernaryLinear(S, d_model, qat=qat_weights)
        self.key_type = spec.key_type
        self.uses_query = spec.uses_query
        self.kq_dim = S // spec.kq_share
        if self.key_type is not None:
            self.key = TernaryLinear(self.kq_dim, d_model, qat=qat_weights)
        self.n_heads = spec.n_read_heads if self.uses_query else 0
        if self.uses_query and not spec.tie_kq:
            self.query = TernaryLinear(self.n_heads * self.kq_dim, d_model, qat=qat_weights)
        if self.uses_query and spec.tie_kq and self.key_type != "bipolar":
            raise ValueError("tie_kq only valid with a bipolar key")
        read_cols = S * (self.n_heads if self.uses_query else 1)
        if self.uses_query and spec.bypass:
            read_cols += S
        self.state_out = TernaryLinear(d_model, read_cols, qat=qat_weights)
        self._qat_acts = qat_acts
        self.register_buffer("decay", build_band_decay(S, spec.decay_rates), persistent=False)
        self.roller = BandRoller(S, spec.band_shifts) if spec.permute else None
        if self.key_type == "ternary":
            self.register_buffer("k_thr", torch.zeros(self.kq_dim, dtype=torch.float32))
            self.register_buffer("thr_ready", torch.zeros((), dtype=torch.float32))
        self.last_stats: dict[str, float] = {}

    # --- QAT hooks ---------------------------------------------------------
    def ternary_linears(self) -> list[TernaryLinear]:
        return [m for m in self.modules() if isinstance(m, TernaryLinear)]

    def set_qat(self, weights: bool, acts: bool) -> None:
        for lin in self.ternary_linears():
            if lin._qat != bool(weights) and self.key_type == "ternary" and lin is self.key:
                # key pre-activation distribution shifts at the flip -> re-estimate
                self.thr_ready.zero_()
            lin.set_qat(weights)
        self._qat_acts = bool(acts)

    @torch.no_grad()
    def calibrate(self, delta_frac: float = 0.7) -> None:
        for lin in self.ternary_linears():
            lin.calibrate(delta_frac)

    def init_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.slots, dtype=torch.float32, device=device)

    # --- write / read rules -------------------------------------------------
    def _expand(self, k: torch.Tensor) -> torch.Tensor:
        g = self.spec.kq_share
        return k if g == 1 else k.repeat_interleave(g, dim=-1)

    @torch.no_grad()
    def _update_threshold(self, z: torch.Tensor) -> None:
        az = z.detach().abs().reshape(-1, self.kq_dim)
        n = az.shape[0]
        if n == 0:
            return
        kth = min(n, max(1, int(round((1.0 - self.spec.write_frac) * n))))
        lo = torch.kthvalue(az, kth, dim=0).values
        # midpoint to the next STRICTLY larger sample: repeated tokens give tied |z|
        # values, and a threshold sitting exactly on a sample would make the key
        # decision depend on GEMM-shape rounding (full window vs. T=1 stepping).
        above = torch.where(az > lo, az, torch.full_like(az, float("inf"))).min(dim=0).values
        hi = torch.where(torch.isfinite(above), above, lo * 1.01 + 1e-4)
        q = (0.5 * (lo + hi)).clamp_min(1e-6)
        if float(self.thr_ready) == 0.0:
            self.k_thr.copy_(q)
            self.thr_ready.fill_(1.0)
        else:
            self.k_thr.lerp_(q, self.spec.thr_momentum)

    def _write_terms(self, normed: torch.Tensor, delta: torch.Tensor, q_f=None):
        """Return ``(a [B,T,S] | None, b [B,T,S], aux dict)``."""
        if self.key_type is None:
            return None, delta, {}
        z = exact_hard_preact(self.key, normed, q_f)  # [B,T,Sk]
        if self.key_type == "bipolar":
            k = sign_ste(z, self.spec.sign_window)
            return None, self._expand(k) * delta, {"k": k}
        # ternary selective write. The very first batch (or the first after a QAT
        # flip) seeds the threshold; afterwards THIS forward uses the pre-update
        # estimate and training forwards EMA-update it afterwards, so eval-mode
        # parallel / sequential paths see an identical threshold.
        if not bool(self.thr_ready):
            self._update_threshold(z)
        k = ternary_act_ste(z, self.k_thr.clone(), self.spec.ternary_window_mult)
        if self.training and torch.is_grad_enabled():
            self._update_threshold(z)
        ke = self._expand(k)
        a = self.decay * (1.0 - 0.5 * ke * ke)
        self.last_stats["write_frac"] = (k.detach() != 0).float().mean()
        return a, ke * delta, {"k": k}

    def _queries(self, normed: torch.Tensor, aux: dict, q_f=None) -> list[torch.Tensor]:
        if self.spec.tie_kq:
            return [self._expand(aux["k"])]
        qz = exact_hard_preact(self.query, normed, q_f)  # [B,T,R*Sk]
        q = sign_ste(qz, self.spec.sign_window)
        return [self._expand(c) for c in q.chunk(self.n_heads, dim=-1)]

    def _read(self, normed: torch.Tensor, H: torch.Tensor, aux: dict, q_f=None) -> torch.Tensor:
        if not self.uses_query:
            return H
        parts = [q * H for q in self._queries(normed, aux, q_f)]
        if self.spec.bypass:
            parts.append(H)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    # --- forward ------------------------------------------------------------
    def _run(self, x_all: torch.Tensor, h: torch.Tensor, scan) -> tuple[torch.Tensor, torch.Tensor]:
        x32 = x_all.float()
        h32 = h.float()
        if x32.shape[1] == 0:
            return x32, h32
        normed_pre = rms_norm_clip(x32)
        q_f = None
        if self._qat_acts:  # site (1)
            normed = act_fake_quant(normed_pre)
            if self.key_type is not None:  # exact Int8 codes for the key/query decisions
                q_f = quantize_act_int8(normed_pre).to(torch.float32)
        else:
            normed = normed_pre
        delta = self.state_in(normed)  # [B,T,S]
        a, b, aux = self._write_terms(normed, delta, q_f)
        H = scan(b, h32, self.decay, a, self.roller)
        y = self.state_out(self._read(normed, H, aux, q_f))
        if self._qat_acts:  # site (2)
            y = act_fake_quant(y)
        return x32 + y, H[:, -1]

    def forward_sequence(self, x_all: torch.Tensor, h: torch.Tensor):
        """Parallel-scan forward ``[B,T,D], [B,S] -> ([B,T,D], [B,S])``."""
        return self._run(x_all, h, band_affine_scan)

    def forward_sequence_sequential(self, x_all: torch.Tensor, h: torch.Tensor):
        """Sequential ``T=1`` reference scan (parity verification)."""
        return self._run(x_all, h, band_affine_sequential)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        """Single-token step ``[B,D], [B,S] -> ([B,D], [B,S])``."""
        y, hn = self.forward_sequence(x.unsqueeze(1), h)
        return y[:, 0], hn


# --- multi-layer model -------------------------------------------------------
class StateTuple(tuple):
    """Per-layer recurrent state ``(h_0, h_1, ...)`` with tensor-like ``detach``."""

    def detach(self) -> "StateTuple":
        return StateTuple(h.detach() for h in self)

    def to(self, *args, **kwargs) -> "StateTuple":
        return StateTuple(h.to(*args, **kwargs) for h in self)


@dataclass
class MultiStateConfig:
    """``base`` supplies the FFN/MoE stack geometry; ``base.state_slots`` is unused."""

    base: ModelConfig = field(default_factory=ModelConfig)
    states: tuple[StateSpec, ...] = (StateSpec(),)

    def __post_init__(self) -> None:
        self.states = tuple(
            s if isinstance(s, StateSpec) else StateSpec.from_dict(s) for s in self.states
        )
        for s in self.states:
            if not (0 <= s.position <= self.base.n_blocks):
                raise ValueError(
                    f"state position {s.position} outside [0, {self.base.n_blocks}]"
                )

    # GBModel-cfg-compatible attributes used by gbtrain_torch helpers
    @property
    def d_model(self) -> int:
        return self.base.d_model

    @property
    def vocab(self) -> int:
        return self.base.vocab

    @property
    def n_experts(self) -> int:
        return self.base.n_experts

    @property
    def qat_weights(self) -> bool:
        return self.base.qat_weights

    @property
    def qat_acts(self) -> bool:
        return self.base.qat_acts

    @property
    def total_state_slots(self) -> int:
        return sum(s.slots for s in self.states)

    def to_dict(self) -> dict:
        return {
            "model_type": "vsa_multistate",
            "base": self.base.to_dict(),
            "states": [s.to_dict() for s in self.states],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MultiStateConfig":
        return cls(
            base=ModelConfig.from_dict(d["base"]),
            states=tuple(StateSpec.from_dict(s) for s in d["states"]),
        )


class MultiStateGBModel(nn.Module):
    """GB student with any number of (VSA) state layers interleaved in the FFN stack.

    ``states=(StateSpec('mt4', 192, position=0),)`` reproduces
    ``gbtrain_torch.model.GBModel`` exactly (same module order and quant sites).
    """

    def __init__(self, cfg: MultiStateConfig) -> None:
        super().__init__()
        self.cfg = cfg
        base = cfg.base
        std = 1.0 / math.sqrt(base.d_model)
        self.embedding = nn.Parameter(
            torch.randn(base.vocab, base.d_model, dtype=torch.float32) * std
        )
        self.state_blocks = nn.ModuleList(
            [VSAStateBlock(base.d_model, s, base.qat_weights, base.qat_acts) for s in cfg.states]
        )
        self.blocks = nn.ModuleList([MoEBlock(base) for _ in range(base.n_blocks)])
        # position p -> indices of state layers applied before FFN block p
        self._at: dict[int, list[int]] = {}
        for i, s in enumerate(cfg.states):
            self._at.setdefault(s.position, []).append(i)
        self.scan_mode = "parallel"  # or "sequential" (reference)
        self.last_stats: dict[str, float] = {}

    # --- contract -------------------------------------------------------------
    def set_qat(self, weights: bool, acts: bool) -> None:
        for sb in self.state_blocks:
            sb.set_qat(weights, acts)
        for blk in self.blocks:
            blk.set_qat(weights, acts)
        self.cfg.base.qat_weights = bool(weights)
        self.cfg.base.qat_acts = bool(acts)

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac: float = 0.7) -> None:
        for sb in self.state_blocks:
            sb.calibrate(delta_frac)
        for blk in self.blocks:
            if blk.n_experts > 1 and blk.router_type == "ternary_norm":
                blk.router.calibrate(delta_frac)
            for expert in blk.experts:
                expert.up.calibrate(delta_frac)
                expert.down.calibrate(delta_frac)

    def init_state(self, batch: int, device: torch.device | str | None = None) -> StateTuple:
        dev = self.embedding.device if device is None else torch.device(device)
        return StateTuple(sb.init_state(batch, dev) for sb in self.state_blocks)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # --- forward --------------------------------------------------------------
    def _aux_from_totals(self, onehot, probs, zloss, tok_count) -> torch.Tensor:
        base = self.cfg.base
        f = (onehot / tok_count).detach()  # hard top-1 = stop-gradient provenance
        p = probs / tok_count
        balance = base.n_experts * torch.sum(f * p)
        zrouter = torch.sum(zloss) / tok_count
        return base.lambda_balance * balance + base.lambda_zrouter * zrouter

    def forward(self, ids: torch.Tensor, state):
        """``ids [B,T] -> (logits [B,T,V], StateTuple, aux scalar)``."""
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            base = self.cfg.base
            if state is None:
                state = self.init_state(B, ids.device)
            if len(state) != len(self.state_blocks):
                raise ValueError(
                    f"state has {len(state)} layers, model has {len(self.state_blocks)}"
                )
            x = F.embedding(ids.long(), self.embedding.float())  # [B,T,D]
            new_state = list(state)
            onehots, probs, zls = [], [], []
            for p in range(base.n_blocks + 1):
                for i in self._at.get(p, ()):
                    sb = self.state_blocks[i]
                    fwd = (
                        sb.forward_sequence
                        if self.scan_mode == "parallel"
                        else sb.forward_sequence_sequential
                    )
                    x, new_state[i] = fwd(x, state[i])
                if p < base.n_blocks:
                    x, stats = self.blocks[p](x)
                    if stats is not None:
                        onehots.append(torch.sum(stats["onehot"], dim=0))
                        probs.append(torch.sum(stats["probs"], dim=0))
                        zls.append(torch.sum(stats["zloss"]))
            normed = rms_norm_clip(x)
            logits = F.linear(normed, self.embedding.float())
            if onehots:
                aux = self._aux_from_totals(
                    torch.stack(onehots), torch.stack(probs), torch.stack(zls), B * T
                )
            else:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            for i, sb in enumerate(self.state_blocks):
                for k, v in sb.last_stats.items():
                    self.last_stats[f"state{i}_{k}"] = v
            return logits, StateTuple(new_state), aux

    def _forward_per_token(self, ids: torch.Tensor, state):
        """Sequential ``T=1`` loop over the whole model (parity reference)."""
        outs = []
        st = state
        aux_sum = 0.0
        for t in range(ids.shape[1]):
            lg, st, aux = self.forward(ids[:, t : t + 1], st)
            outs.append(lg)
            aux_sum = aux_sum + aux
        return torch.cat(outs, dim=1), st, aux_sum / max(1, ids.shape[1])


# --- presets -------------------------------------------------------------------
def base_config(
    vocab: int = 1024,
    d_model: int = 192,
    d_ff: int = 384,
    n_blocks: int = 6,
    n_experts: int = 1,
    router_type: str = "ternary_norm",
    **kw,
) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        d_ff=d_ff,
        n_blocks=n_blocks,
        state_slots=192,
        n_experts=n_experts,
        vocab=vocab,
        router_type=router_type,
        **kw,
    )


PRESET_ALIASES = {
    "ext_decay": "mt4+ext",  # MT4 with extended 21.8 / 44.0-token bands
    "a2_ext": "a2+ext",  # A2 ternary selective state with extended bands
}


def preset_states(name: str) -> tuple[StateSpec, ...]:
    """Named Track A layouts. ``<kind>`` = single 192-slot layer before block 0;
    ``<kind>_L2`` = 2x192 at (0, 3); ``<kind>_L2s`` = 2x128 at (0, 3);
    ``<kind>_L3`` = 3x96 at (0, 2, 4). Suffix ``+byp`` adds the residual bypass,
    ``+tie`` ties q to k, ``+h2`` uses two read heads, ``+q`` binds the A2 read,
    ``+ext`` uses :data:`EXT_DECAY_RATES`. Aliases: :data:`PRESET_ALIASES`.
    """
    name = PRESET_ALIASES.get(name, name)
    parts = name.split("+")
    head, opts = parts[0], set(parts[1:])
    layout = "L1"
    if "_" in head:
        kind, layout = head.split("_", 1)
    else:
        kind = head
    if kind not in STATE_KINDS:
        raise ValueError(f"unknown kind {kind!r} in preset {name!r}")
    extra = {}
    if "byp" in opts:
        extra["bypass"] = True
    if "tie" in opts:
        extra["tie_kq"] = True
    if "h2" in opts:
        extra["n_read_heads"] = 2
    if "q" in opts:
        extra["select_query"] = True
    if "ext" in opts:
        extra["decay_rates"] = EXT_DECAY_RATES
    unknown = opts - {"byp", "tie", "h2", "q", "ext"}
    if unknown:
        raise ValueError(f"unknown preset options {unknown}")
    layouts = {
        "L1": ((0, 192),),
        "L2": ((0, 192), (3, 192)),
        "L2s": ((0, 128), (3, 128)),
        "L3": ((0, 96), (2, 96), (4, 96)),
    }
    if layout not in layouts:
        raise ValueError(f"unknown layout {layout!r}; choose from {sorted(layouts)}")
    return tuple(StateSpec(kind=kind, slots=s, position=p, **extra) for p, s in layouts[layout])


def build_model(preset: str, vocab: int = 1024, **base_kw) -> MultiStateGBModel:
    return MultiStateGBModel(
        MultiStateConfig(base=base_config(vocab=vocab, **base_kw), states=preset_states(preset))
    )


__all__ = [
    "EXT_DECAY_RATES",
    "MT4_DECAY_RAWS",
    "PRESET_ALIASES",
    "STATE_KINDS",
    "BandRoller",
    "MultiStateConfig",
    "MultiStateGBModel",
    "StateSpec",
    "StateTuple",
    "VSAStateBlock",
    "band_affine_scan",
    "band_affine_sequential",
    "base_config",
    "build_band_decay",
    "build_model",
    "exact_hard_preact",
    "preset_states",
    "sign_ste",
    "ternary_act_ste",
]
