"""Track B: Game-Boy-native Binary-Key Modern Hopfield SRAM cache for GBLLM.

Hardware target
---------------
The cache lives in the free 4,864 B tail of cartridge SRAM bank 0
(``0xAD00..0xBFFF``). Default geometry::

    cache_len = 64 slots x (key_bits=192 -> 24 B packed key + val_dim=48 Int8 value)
              = 64 x 72 B = 4,608 B  (fits, 256 B spare)

Multi-head variants (``n_heads in {1, 4, 6, 8}``) split the SAME key bits and
value dims across heads, so they need the same SRAM and the same number of XOR +
popcount byte ops per slot (24).

Math contract (per Hopfield layer, per token t)
-----------------------------------------------
  normed   = rms_norm_clip(x_t)                         (Int8 fake-quant under QAT)
  k_t      = sign_ste(W_k @ normed) in {-1,+1}^key_bits
  q_t      = sign_ste(W_q @ normed) in {-1,+1}^key_bits
  v_t      = act_fake_quant(W_v @ normed)               (Int8 grid under QAT)
  s_{t,i,h}= sum_d q_{t,h,d} k_{i,h,d} = d_kh - 2*popcount(q_bits ^ k_bits)
  window   = last ``cache_len`` tokens incl. t (``include_self=True``) or the
             strictly-past ``cache_len`` tokens (``include_self=False``),
             minus uninitialised ring slots.

Retrieval under Hard QAT (exact integer Game Boy contract)
----------------------------------------------------------
  m_h      = clamp(round(beta_h * U / d_kh), 0, 127)          (int, ROM)
  rb[h,a]  = clamp(round(recency_bias[h,a] * U), -128, 127)  (int8 table, ROM)
  z_{t,i,h}= m_h * s_{t,i,h} + rb[h, age_i - off]            (int16 on DMG)
  selection: ``softmax_lut`` -> whole window, ``topk_int`` -> top-K by z
             (ties: most recent / smallest age wins)
  w_i      = EXP_LUT[min(z_max - z_i, 255)]   EXP_LUT[d] = floor(255*exp(-d/U)+0.5)
  r_{t,h,j}= floor((2*sum_i w_i v_{i,h,j} + den) / (2*den)),  den = sum_i w_i
             (round-half-up integer division; r in [-127, 127] -> Int8)
  y_t      = act_fake_quant(W_o @ (r * 8/127));  x_t <- x_t + y_t

``U`` (``lut_units``) is LUT units per nat (default 32 -> the 256-entry LUT spans
8 nats; weights below 1/255 already round to zero at ~6.2 nats).

In training the hard integer forward is combined with a differentiable float
softmax over the same (STE) logits: ``r = hard + (soft - soft.detach())`` -- the
forward value is EXACTLY the integer result (no ``soft + (hard - soft)`` ulp drift).

Float phase: keys are ``hardtanh(z)`` soft keys (or binary when
``always_binary_kq=True``) and retrieval is an ordinary float softmax (or
top-K softmax).

State/BPTT: each KV writer carries ``(k_buf [B,L,key_bits], v_buf [B,L,val_dim],
valid_len [B])``; a chunk of length T is processed on the concatenation
``[buf, seq]`` with a causal age mask, and the carried buffer is the last L
entries. ``HopfieldState.detach()`` mirrors the ``h.detach()`` TBPTT contract of
``gbtrain_torch.train``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gbtrain_torch.model import (
    ACT_RANGE,
    QMAX,
    GBModel,
    ModelConfig,
    TernaryLinear,
    _disable_autocast,
    act_fake_quant,
    quantize_act_int8,
    rms_norm_clip,
    ternarize_hard_i32,
)

VALID_RETRIEVAL = ("softmax_lut", "topk_int")
SRAM_BANK0_FREE_BYTES = 4864  # 0xAD00..0xBFFF
SRAM_BANK_BYTES = 8192
M_MAX = 127
RB_MIN, RB_MAX = -128, 127
_NEG_I64 = -(1 << 60)


# --- LUTs (shared by torch path and the NumPy Game Boy reference) ---------
def build_exp_lut(lut_units: int) -> np.ndarray:
    """256-byte ROM LUT: ``EXP_LUT[d] = floor(255 * exp(-d / U) + 0.5)`` (uint8)."""
    d = np.arange(256, dtype=np.float64)
    return np.floor(255.0 * np.exp(-d / float(lut_units)) + 0.5).astype(np.uint8)


POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# --- config ----------------------------------------------------------------
@dataclass
class HopfieldConfig:
    cache_len: int = 64
    key_bits: int = 192
    val_dim: int = 48
    n_heads: int = 1
    retrieval: str = "softmax_lut"  # "softmax_lut" | "topk_int"
    topk: int = 4
    use_recency_bias: bool = True
    recency_init: str = "zeros"  # "zeros" | "alibi"
    include_self: bool = True
    always_binary_kq: bool = False  # binary keys/queries even in the float phase
    presign_gain: float = 1.0  # z = gain * pre / rms_head(pre); STE window |z|<=1
    beta_init: float | None = None  # None -> 2*sqrt(d_kh)
    lut_units: int = 32  # LUT units per nat
    out_init_scale: float = 1.0  # W_o latent init multiplier
    # Placement. Position p means "after block p" (-1 = after state block / embedding).
    hopfield_after_blocks: tuple[int, ...] = (0,)
    # Shared-KV read-only heads reading the cache written by the FIRST writer.
    shared_kv_read_after_blocks: tuple[int, ...] = ()
    use_state_block: bool = True

    def __post_init__(self) -> None:
        self.hopfield_after_blocks = tuple(int(b) for b in self.hopfield_after_blocks)
        self.shared_kv_read_after_blocks = tuple(
            int(b) for b in self.shared_kv_read_after_blocks
        )
        if self.retrieval not in VALID_RETRIEVAL:
            raise ValueError(f"retrieval must be one of {VALID_RETRIEVAL}")
        if self.key_bits % self.n_heads or self.val_dim % self.n_heads:
            raise ValueError("key_bits and val_dim must be divisible by n_heads")
        if self.d_kh % 8:
            raise ValueError(f"per-head key bits must be byte aligned, got {self.d_kh}")
        if self.cache_len < 1 or self.cache_len > 1024:
            raise ValueError("cache_len must be in [1, 1024]")
        if self.topk < 1:
            raise ValueError("topk must be >= 1")
        if self.lut_units < 1:
            raise ValueError("lut_units must be >= 1")
        if self.recency_init not in ("zeros", "alibi"):
            raise ValueError("recency_init must be 'zeros' or 'alibi'")
        if self.shared_kv_read_after_blocks:
            if not self.hopfield_after_blocks:
                raise ValueError("shared-KV readers need a writer")
            src = self.hopfield_after_blocks[0]
            if any(r < src for r in self.shared_kv_read_after_blocks):
                raise ValueError("shared-KV readers must sit at/after the writer")
        if len(set(self.hopfield_after_blocks)) != len(self.hopfield_after_blocks):
            raise ValueError("duplicate hopfield_after_blocks")

    @property
    def d_kh(self) -> int:
        return self.key_bits // self.n_heads

    @property
    def d_vh(self) -> int:
        return self.val_dim // self.n_heads

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hopfield_after_blocks"] = list(self.hopfield_after_blocks)
        d["shared_kv_read_after_blocks"] = list(self.shared_kv_read_after_blocks)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HopfieldConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def hopfield_budget(hcfg: HopfieldConfig) -> dict:
    """SRAM / ROM / op-count budget of one KV cache (+ per-head ROM tables)."""
    n_writers = len(hcfg.hopfield_after_blocks)
    n_readers = len(hcfg.shared_kv_read_after_blocks)
    slot_bytes = hcfg.key_bits // 8 + hcfg.val_dim
    cache_bytes = hcfg.cache_len * slot_bytes
    sram_total = n_writers * (cache_bytes + 2)  # + ring ptr + valid count
    rom_tables = 256 + 256  # exp LUT + popcount LUT (shared)
    rom_tables += (n_writers + n_readers) * hcfg.n_heads * (
        hcfg.cache_len + 1
    )  # rb int8 [H,L] + m_h
    window = hcfg.topk if hcfg.retrieval == "topk_int" else hcfg.cache_len
    return {
        "slot_bytes": slot_bytes,
        "cache_bytes": cache_bytes,
        "sram_bytes_total": sram_total,
        "fits_bank0_tail": sram_total <= SRAM_BANK0_FREE_BYTES,
        "fits_banks": math.ceil(sram_total / SRAM_BANK_BYTES),
        "rom_table_bytes": rom_tables,
        "xor_popcount_byte_ops_per_read": hcfg.cache_len * hcfg.key_bits // 8,
        "value_accum_slots_per_head": window,
        "reads_per_token": n_writers + n_readers,
    }


# --- binary sign STE -------------------------------------------------------
def sign_ste(z: torch.Tensor, hard: torch.Tensor | None = None) -> torch.Tensor:
    """Forward ``{-1,+1}`` (0 -> +1); backward HardTanh ``[-1, 1]`` gradient.

    ``hard`` optionally overrides the forward sign (exact integer key path).
    """
    soft = torch.clamp(z, -1.0, 1.0)
    if hard is None:
        hard = torch.where(z >= 0, 1.0, -1.0).to(z.dtype)
    return hard + (soft - soft.detach())  # forward == hard bit-exactly


def _round_ste(x: torch.Tensor, lo: float, hi: float) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.clamp(torch.round(x), lo, hi)
    return q + (x - x.detach()), q


# --- cache container -------------------------------------------------------
@dataclass
class HopfieldState:
    """Recurrent state: LinearState ``h`` (optional) + per-writer KV ring caches.

    A dataclass so generic tree helpers (``bench_eval.detach_state``) recurse into it.
    ``caches[pos] = (k_buf [B,L,key_bits], v_buf [B,L,val_dim], valid_len [B] long)``.
    """

    h: torch.Tensor | None
    caches: dict

    def detach(self) -> "HopfieldState":
        h = None if self.h is None else self.h.detach()
        caches = {
            k: (kb.detach(), vb.detach(), vl.detach()) for k, (kb, vb, vl) in self.caches.items()
        }
        return HopfieldState(h, caches)

    def to(self, device) -> "HopfieldState":
        h = None if self.h is None else self.h.to(device)
        caches = {
            k: (kb.to(device), vb.to(device), vl.to(device))
            for k, (kb, vb, vl) in self.caches.items()
        }
        return HopfieldState(h, caches)

    def clone(self) -> "HopfieldState":
        h = None if self.h is None else self.h.clone()
        caches = {k: (kb.clone(), vb.clone(), vl.clone()) for k, (kb, vb, vl) in self.caches.items()}
        return HopfieldState(h, caches)


def empty_cache(batch: int, hcfg: HopfieldConfig, device) -> tuple:
    return (
        torch.zeros(batch, hcfg.cache_len, hcfg.key_bits, dtype=torch.float32, device=device),
        torch.zeros(batch, hcfg.cache_len, hcfg.val_dim, dtype=torch.float32, device=device),
        torch.zeros(batch, dtype=torch.long, device=device),
    )


# --- Hopfield read head (query + output + retrieval params) ----------------
class HopfieldReadHead(nn.Module):
    """Query projection, retrieval (float / exact integer LUT) and output projection."""

    def __init__(self, d_model: int, hcfg: HopfieldConfig, qat_weights: bool, qat_acts: bool):
        super().__init__()
        self.hcfg = hcfg
        H, L = hcfg.n_heads, hcfg.cache_len
        self.W_q = TernaryLinear(hcfg.key_bits, d_model, qat=qat_weights)
        self.W_o = TernaryLinear(d_model, hcfg.val_dim, qat=qat_weights)
        if hcfg.out_init_scale != 1.0:
            with torch.no_grad():
                self.W_o.weight.mul_(hcfg.out_init_scale)
        beta0 = hcfg.beta_init if hcfg.beta_init is not None else 2.0 * math.sqrt(hcfg.d_kh)
        self.log_beta = nn.Parameter(torch.full((H,), math.log(beta0), dtype=torch.float32))
        if hcfg.use_recency_bias:
            rb = torch.zeros(H, L, dtype=torch.float32)
            if hcfg.recency_init == "alibi":
                slopes = torch.tensor(
                    [2.0 ** (-3.0 - 4.0 * h / max(1, H)) for h in range(H)], dtype=torch.float32
                )
                rb = -slopes[:, None] * torch.arange(L, dtype=torch.float32)[None, :]
            self.recency_bias = nn.Parameter(rb)
        else:
            self.recency_bias = None
        self.register_buffer(
            "exp_lut",
            torch.from_numpy(build_exp_lut(hcfg.lut_units).astype(np.int64)),
            persistent=False,
        )
        self._qat_weights = qat_weights
        self._qat_acts = qat_acts

    @property
    def beta(self) -> torch.Tensor:
        return torch.exp(self.log_beta)

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.W_q.set_qat(weights)
        self.W_o.set_qat(weights)
        self._qat_weights = bool(weights)
        self._qat_acts = bool(acts)

    @property
    def hard(self) -> bool:
        return self._qat_weights and self._qat_acts

    @property
    def binary(self) -> bool:
        return self.hcfg.always_binary_kq or self._qat_weights

    # -- integer tables exported to ROM ---------------------------------
    @torch.no_grad()
    def int_tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(m_int [H] int64, rb_int [H, L] int64)`` hardware tables."""
        hc = self.hcfg
        m = torch.clamp(torch.round(self.beta * hc.lut_units / hc.d_kh), 0, M_MAX)
        if self.recency_bias is None:
            rb = torch.zeros(hc.n_heads, hc.cache_len)
        else:
            rb = torch.clamp(torch.round(self.recency_bias * hc.lut_units), RB_MIN, RB_MAX)
        return m.long().cpu().numpy(), rb.long().cpu().numpy()

    def retrieve(
        self,
        q: torch.Tensor,  # [B, T, key_bits]
        k_cat: torch.Tensor,  # [B, P, key_bits], P = L + T
        v_cat: torch.Tensor,  # [B, P, val_dim]
        valid_prev: torch.Tensor,  # [B] long
        debug: dict | None = None,
    ) -> torch.Tensor:
        hc = self.hcfg
        B, T, _ = q.shape
        P = k_cat.shape[1]
        L, H, dk, dv = hc.cache_len, hc.n_heads, hc.d_kh, hc.d_vh
        dev = q.device
        qh = q.reshape(B, T, H, dk)
        kh = k_cat.reshape(B, P, H, dk)
        vh = v_cat.reshape(B, P, H, dv)
        s = torch.einsum("bthd,bphd->bhtp", qh, kh)  # [B,H,T,P]

        # --- causal sliding window by age + uninitialised-slot mask ---------
        t_idx = torch.arange(T, device=dev)[:, None]
        p_idx = torch.arange(P, device=dev)[None, :]
        age = L + t_idx - p_idx  # [T, P]
        off = 0 if hc.include_self else 1
        win = (age >= off) & (age <= L - 1 + off)
        buf_ok = p_idx[None] >= (L - valid_prev.view(B, 1, 1))  # [B,1,P]
        mask = (win[None] & buf_ok).unsqueeze(1)  # [B,1,T,P]
        rb_idx = torch.clamp(age - off, 0, L - 1)

        if not self.hard:
            logits = self.beta.view(1, H, 1, 1) * (s / dk)
            if self.recency_bias is not None:
                logits = logits + self.recency_bias[:, rb_idx].unsqueeze(0)
            sel = mask
            if hc.retrieval == "topk_int":
                sel = mask & self._topk_select(logits.masked_fill(~mask, float("-inf")), mask)
            probs = torch.softmax(logits.masked_fill(~sel, -1e9), dim=-1) * sel
            r = torch.einsum("bhtp,bphd->bthd", probs, vh)
            if debug is not None:
                debug.update(probs=probs.detach(), mask=sel)
            return r.reshape(B, T, hc.val_dim)

        # --- Hard QAT: exact integer LUT retrieval + float softmax STE ----
        U = float(hc.lut_units)
        m_f = self.beta * U / dk
        m_ste, m_int = _round_ste(m_f, 0.0, float(M_MAX))
        s_int = torch.round(s.detach()).long()
        z_int = m_int.long().view(1, H, 1, 1) * s_int
        soft_logits = m_ste.view(1, H, 1, 1) * s
        if self.recency_bias is not None:
            rb_ste, rb_int = _round_ste(self.recency_bias * U, float(RB_MIN), float(RB_MAX))
            z_int = z_int + rb_int.long()[:, rb_idx].unsqueeze(0)
            soft_logits = soft_logits + rb_ste[:, rb_idx].unsqueeze(0)
        soft_logits = soft_logits / U
        z_m = z_int.masked_fill(~mask, _NEG_I64)
        sel = mask
        if hc.retrieval == "topk_int":
            sel = mask & self._topk_select(z_m, mask)
        z_max = z_m.max(dim=-1, keepdim=True).values
        d = torch.clamp(z_max - z_int, 0, 255)
        w = self.exp_lut[d] * sel.long()  # [B,H,T,P] int64
        den = w.sum(dim=-1)  # [B,H,T]
        v_int = torch.round(v_cat.detach() * (QMAX / ACT_RANGE)).reshape(B, P, H, dv)
        # Exact in fp32: |acc| <= 255*127*P < 2**24 for P <= 518.
        acc = torch.round(torch.einsum("bhtp,bphd->bthd", w.float(), v_int.float())).long()
        den_t = den.permute(0, 2, 1).unsqueeze(-1)  # [B,T,H,1]
        r_int = torch.where(
            den_t > 0,
            torch.div(2 * acc + den_t, 2 * den_t.clamp(min=1), rounding_mode="floor"),
            torch.zeros_like(acc),
        )
        hard_r = r_int.float() * (ACT_RANGE / QMAX)
        probs = torch.softmax(soft_logits.masked_fill(~sel, -1e9), dim=-1) * sel
        soft_r = torch.einsum("bhtp,bphd->bthd", probs, vh)
        r = hard_r + (soft_r - soft_r.detach())
        if debug is not None:
            debug.update(
                s_int=s_int, z_int=z_int, w=w, den=den, r_int=r_int, mask=sel, probs=probs.detach()
            )
        return r.reshape(B, T, hc.val_dim)

    def _topk_select(self, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Top-K over the last axis; ties -> most recent (largest position / smallest age)."""
        P = scores.shape[-1]
        k = min(self.hcfg.topk, P)
        flipped = scores.flip(-1)  # newest first so a stable sort keeps newest on ties
        order = torch.sort(flipped, dim=-1, descending=True, stable=True).indices[..., :k]
        sel = torch.zeros(scores.shape, dtype=torch.bool, device=scores.device)
        sel.scatter_(-1, P - 1 - order, True)
        return sel & mask

    def output(self, r: torch.Tensor) -> torch.Tensor:
        y = self.W_o(r)
        if self._qat_acts:
            y = act_fake_quant(y)
        return y


def _norm_inputs(x: torch.Tensor, qat_acts: bool, hard: bool):
    normed_pre = rms_norm_clip(x)
    normed = act_fake_quant(normed_pre) if qat_acts else normed_pre
    q_i32 = quantize_act_int8(normed_pre) if hard else None
    return normed, q_i32


def _binary_project(
    lin: TernaryLinear,
    normed: torch.Tensor,
    q_i32: torch.Tensor | None,
    hcfg: HopfieldConfig,
    binary: bool,
) -> torch.Tensor:
    """Key/query projection -> ``{-1,+1}`` (STE) or soft ``hardtanh`` keys."""
    pre = lin(normed)  # [..., key_bits]
    shp = pre.shape
    ph = pre.reshape(*shp[:-1], hcfg.n_heads, hcfg.d_kh)
    rms = torch.sqrt(torch.mean(ph * ph, dim=-1, keepdim=True) + 1e-6)
    z = (hcfg.presign_gain * ph / rms).reshape(shp)
    if not binary:
        return torch.clamp(z, -1.0, 1.0)
    hard = None
    if q_i32 is not None and lin._qat:
        # Exact integer key bit: sign(sum_i W_tern[r,i] * q_int8[i]) (0 -> +1).
        w_hard = ternarize_hard_i32(lin.weight.detach(), lin.threshold.detach()).float()
        pre_int = F.linear(q_i32.float(), w_hard)  # exact ints in fp32 (|.| < 2**24)
        hard = torch.where(pre_int >= 0, 1.0, -1.0)
    return sign_ste(z, hard)


def _exact_int8_proj(lin: TernaryLinear, q_i32: torch.Tensor) -> torch.Tensor:
    """Hard-QAT projection value on the Int8 grid from an exact integer dot product.

    Hardware rule: ``v_int8 = clamp(round_half_even(dot * scale_raw / 256), -127, 127)``
    with ``dot = sum_i W_tern[r,i] * q_int8[i]`` and ``scale_raw`` the Q8.8 row scale.
    (Equivalent to ``act_fake_quant`` of the float projection up to tie handling, which
    is defined exactly here and computed in float64 -- every operand is exact.)
    """
    w_hard = ternarize_hard_i32(lin.weight.detach(), lin.threshold.detach()).float()
    dot = torch.round(F.linear(q_i32.float(), w_hard)).double()  # exact ints (|.| < 2**24)
    scale_raw = torch.clamp(torch.round(lin.scale.detach().double() * 256.0), 0.0, 65535.0)
    v_int = torch.clamp(torch.round(dot * scale_raw / 256.0), -QMAX, QMAX)
    return v_int.float() * (ACT_RANGE / QMAX)


class BinaryHopfieldMemory(nn.Module):
    """KV writer + its own read head (the primary Hopfield layer)."""

    def __init__(self, d_model: int, hcfg: HopfieldConfig, qat_weights=False, qat_acts=False):
        super().__init__()
        self.hcfg = hcfg
        self.W_k = TernaryLinear(hcfg.key_bits, d_model, qat=qat_weights)
        self.W_v = TernaryLinear(hcfg.val_dim, d_model, qat=qat_weights)
        self.read = HopfieldReadHead(d_model, hcfg, qat_weights, qat_acts)
        self._qat_acts = qat_acts

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.W_k.set_qat(weights)
        self.W_v.set_qat(weights)
        self.read.set_qat(weights, acts)
        self._qat_acts = bool(acts)

    def ternary_linears(self) -> list[TernaryLinear]:
        return [self.W_k, self.W_v, self.read.W_q, self.read.W_o]

    def forward(self, x: torch.Tensor, cache: tuple, debug: dict | None = None):
        """``x [B,T,D]`` -> ``(x + y, new_cache, kv_ctx)``."""
        hc = self.hcfg
        rh = self.read
        x32 = x.float()
        B, T, _ = x32.shape
        k_buf, v_buf, valid = cache
        normed, q_i32 = _norm_inputs(x32, self._qat_acts, rh.hard)
        k = _binary_project(self.W_k, normed, q_i32, hc, rh.binary)
        q = _binary_project(rh.W_q, normed, q_i32, hc, rh.binary)
        v = self.W_v(normed)
        if self._qat_acts:
            v = act_fake_quant(v)
        if rh.hard:
            # Exact hardware value: v_int8 = q8(scale_r * sum_i W_tern[r,i] * q_int8[i] * 8/127),
            # shape-independent (exact int dot), with the float STE path for gradients.
            v = _exact_int8_proj(self.W_v, q_i32) + (v - v.detach())
        k_cat = torch.cat([k_buf.to(k.dtype), k], dim=1)
        v_cat = torch.cat([v_buf.to(v.dtype), v], dim=1)
        r = rh.retrieve(q, k_cat, v_cat, valid, debug)
        y = rh.output(r)
        L = hc.cache_len
        new_cache = (k_cat[:, -L:], v_cat[:, -L:], torch.clamp(valid + T, max=L))
        if debug is not None:
            debug.update(q=q.detach(), k=k.detach(), v=v.detach(), r=r.detach(), q_i32=q_i32)
        return x32 + y, new_cache, (k_cat, v_cat, valid)


class SharedKVReader(nn.Module):
    """Read-only Hopfield head over another layer's KV cache (zero extra SRAM)."""

    def __init__(self, d_model: int, hcfg: HopfieldConfig, qat_weights=False, qat_acts=False):
        super().__init__()
        self.hcfg = hcfg
        self.read = HopfieldReadHead(d_model, hcfg, qat_weights, qat_acts)
        self._qat_acts = qat_acts

    def set_qat(self, weights: bool, acts: bool) -> None:
        self.read.set_qat(weights, acts)
        self._qat_acts = bool(acts)

    def ternary_linears(self) -> list[TernaryLinear]:
        return [self.read.W_q, self.read.W_o]

    def forward(self, x: torch.Tensor, kv_ctx: tuple, debug: dict | None = None):
        rh = self.read
        x32 = x.float()
        k_cat, v_cat, valid = kv_ctx
        normed, q_i32 = _norm_inputs(x32, self._qat_acts, rh.hard)
        q = _binary_project(rh.W_q, normed, q_i32, self.hcfg, rh.binary)
        r = rh.retrieve(q, k_cat, v_cat, valid, debug)
        if debug is not None:
            debug.update(q=q.detach(), r=r.detach(), q_i32=q_i32)
        return x32 + rh.output(r)


# --- full model ------------------------------------------------------------
class HopfieldGBModel(GBModel):
    """``GBModel`` + Binary-Key Hopfield SRAM cache(s) placed after chosen blocks.

    Order per token: embed -> [LinearStateBlock] -> (-1 slot) -> block 0 -> (0 slot)
    -> block 1 -> ... At a slot the writer runs before any shared-KV reader.
    ``forward(ids, state) -> (logits, new_state, aux)`` matches ``GBModel``.
    """

    def __init__(self, cfg: ModelConfig, hcfg: HopfieldConfig) -> None:
        super().__init__(cfg)
        self.hcfg = hcfg
        if not hcfg.use_state_block:
            self.state_block = None
        for p in list(hcfg.hopfield_after_blocks) + list(hcfg.shared_kv_read_after_blocks):
            if p < -1 or p >= cfg.n_blocks:
                raise ValueError(f"placement {p} outside [-1, {cfg.n_blocks - 1}]")
        self.writers = nn.ModuleDict(
            {
                str(p): BinaryHopfieldMemory(cfg.d_model, hcfg, cfg.qat_weights, cfg.qat_acts)
                for p in hcfg.hopfield_after_blocks
            }
        )
        self.readers = nn.ModuleDict(
            {
                str(p): SharedKVReader(cfg.d_model, hcfg, cfg.qat_weights, cfg.qat_acts)
                for p in hcfg.shared_kv_read_after_blocks
            }
        )
        self.kv_source = str(hcfg.hopfield_after_blocks[0]) if hcfg.hopfield_after_blocks else None

    def set_qat(self, weights: bool, acts: bool) -> None:
        if self.state_block is not None:
            self.state_block.set_qat(weights, acts)
        for blk in self.blocks:
            blk.set_qat(weights, acts)
        for m in list(self.writers.values()) + list(self.readers.values()):
            m.set_qat(weights, acts)
        self.cfg.qat_weights = bool(weights)
        self.cfg.qat_acts = bool(acts)

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac: float = 0.7) -> None:
        if self.state_block is not None:
            self.state_block.state_in.calibrate(delta_frac)
            self.state_block.state_out.calibrate(delta_frac)
        for blk in self.blocks:
            if blk.n_experts > 1 and blk.router_type == "ternary_norm":
                blk.router.calibrate(delta_frac)
            for expert in blk.experts:
                expert.up.calibrate(delta_frac)
                expert.down.calibrate(delta_frac)
        for m in list(self.writers.values()) + list(self.readers.values()):
            for lin in m.ternary_linears():
                lin.calibrate(delta_frac)

    def init_state(self, batch: int, device=None) -> HopfieldState:
        dev = self.embedding.device if device is None else torch.device(device)
        h = None
        if self.state_block is not None:
            h = torch.zeros(batch, self.cfg.state_slots, dtype=torch.float32, device=dev)
        caches = {k: empty_cache(batch, self.hcfg, dev) for k in self.writers.keys()}
        return HopfieldState(h, caches)

    def _slot(self, pos: int, x: torch.Tensor, caches_in, caches_out, kv_ctx, debug):
        key = str(pos)
        if key in self.writers:
            dbg = {} if debug is not None else None
            x, caches_out[key], kv_ctx[key] = self.writers[key](x, caches_in[key], dbg)
            if debug is not None:
                debug[f"w{key}"] = dbg
        if key in self.readers:
            dbg = {} if debug is not None else None
            x = self.readers[key](x, kv_ctx[self.kv_source], dbg)
            if debug is not None:
                debug[f"r{key}"] = dbg
        return x

    def forward(self, ids: torch.Tensor, state: HopfieldState | None = None, debug: dict | None = None):
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            cfg = self.cfg
            if state is None:
                state = self.init_state(B, ids.device)
            x = F.embedding(ids.long(), self.embedding.float())  # [B,T,D]
            h_next = None
            if self.state_block is not None:
                x, h_next = self.state_block.forward_sequence(x, state.h.float())
            caches_out: dict = {}
            kv_ctx: dict = {}
            x = self._slot(-1, x, state.caches, caches_out, kv_ctx, debug)
            stats_all = []
            for bi, blk in enumerate(self.blocks):
                xf, stats = blk(x.reshape(B * T, cfg.d_model))
                x = xf.reshape(B, T, cfg.d_model)
                if stats is not None:
                    stats_all.append(stats)
                x = self._slot(bi, x, state.caches, caches_out, kv_ctx, debug)
            normed = rms_norm_clip(x)
            logits = F.linear(normed, self.embedding.float())
            if not stats_all:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            else:
                aux = self._aux_from_totals(
                    torch.stack([s["onehot"].sum(0) for s in stats_all]),
                    torch.stack([s["probs"].sum(0) for s in stats_all]),
                    torch.stack([s["zloss"].sum() for s in stats_all]),
                    B * T,
                )
            return logits, HopfieldState(h_next, caches_out), aux

    def forward_stepwise(self, ids: torch.Tensor, state: HopfieldState | None = None):
        """Reference: T separate ``T=1`` forwards carrying the ring-buffer state."""
        logits = []
        aux = []
        for t in range(ids.shape[1]):
            lg, state, a = self.forward(ids[:, t : t + 1], state)
            logits.append(lg)
            aux.append(a)
        return torch.cat(logits, dim=1), state, torch.stack(aux).mean()


# --- explicit bit-packed NumPy / int32 Game Boy reference -------------------
def pack_bits(signs: np.ndarray) -> np.ndarray:
    """``{-1,+1}^[..., n]`` -> packed uint8 ``[..., n/8]`` (bit=1 for +1, MSB first)."""
    return np.packbits((signs > 0).astype(np.uint8), axis=-1)


def gb_sign_bits(q_int8: np.ndarray, w_tern: np.ndarray) -> np.ndarray:
    """Int8 activations ``[N, D]`` x ternary ``[R, D]`` -> packed sign bits ``[N, R/8]``."""
    pre = q_int8.astype(np.int32) @ w_tern.astype(np.int32).T
    return np.packbits((pre >= 0).astype(np.uint8), axis=-1)


class GBHopfieldRef:
    """Explicit Game Boy ring-buffer reference (bit-packed keys, Int8 values, int math).

    One instance == one lane's SRAM cache. Per token::

        ref.begin(k_bits, v_int8)          # include_self: written to the ring now
        r  = ref.read(q_bits, m, rb)       # writer's own read head
        r2 = ref.read(q2_bits, m2, rb2)    # optional shared-KV reader(s)
        ref.end()                          # strictly-past mode: deferred ring write

    ``read`` returns the Int8 retrieved vector ``[val_dim]`` (int32 array).
    """

    def __init__(self, hcfg: HopfieldConfig):
        self.hc = hcfg
        self.lut = build_exp_lut(hcfg.lut_units).astype(np.int32)
        L = hcfg.cache_len
        self.ring_k = np.zeros((L, hcfg.key_bits // 8), dtype=np.uint8)
        self.ring_v = np.zeros((L, hcfg.val_dim), dtype=np.int8)
        self.ptr = 0  # next slot to write
        self.count = 0  # initialised slots
        self._pending = None

    def _write(self, k_bits: np.ndarray, v_int8: np.ndarray) -> None:
        self.ring_k[self.ptr] = k_bits
        self.ring_v[self.ptr] = v_int8
        self.ptr = (self.ptr + 1) % self.hc.cache_len
        self.count = min(self.count + 1, self.hc.cache_len)

    def begin(self, k_bits: np.ndarray, v_int8: np.ndarray) -> None:
        if self.hc.include_self:
            self._write(k_bits, v_int8)
        else:
            self._pending = (k_bits.copy(), v_int8.copy())

    def end(self) -> None:
        if self._pending is not None:
            self._write(*self._pending)
            self._pending = None

    def read(self, q_bits: np.ndarray, m_int: np.ndarray, rb_int: np.ndarray) -> np.ndarray:
        hc = self.hc
        L, H = hc.cache_len, hc.n_heads
        kb, dv = hc.d_kh // 8, hc.d_vh
        age0 = 0 if hc.include_self else 1
        out = np.zeros(hc.val_dim, dtype=np.int32)
        for h in range(H):
            cands = []  # (z, age, slot)
            for j in range(self.count):  # j-th most recent initialised slot
                slot = (self.ptr - 1 - j) % L
                x = np.bitwise_xor(
                    q_bits[h * kb : (h + 1) * kb], self.ring_k[slot, h * kb : (h + 1) * kb]
                )
                pc = int(POPCOUNT_LUT[x].astype(np.int32).sum())
                s = hc.d_kh - 2 * pc  # == sum(q * k) over the head's +-1 bits
                z = int(m_int[h]) * s
                if hc.use_recency_bias:
                    z += int(rb_int[h, j])  # rb index = age - age0 = j
                cands.append((z, age0 + j, slot))
            if not cands:
                continue
            if hc.retrieval == "topk_int":
                cands.sort(key=lambda c: (-c[0], c[1]))  # highest z, then most recent
                cands = cands[: hc.topk]
            z_max = max(c[0] for c in cands)
            acc = np.zeros(dv, dtype=np.int32)
            den = 0
            for z, _, slot in cands:
                w = int(self.lut[min(z_max - z, 255)])
                den += w
                acc += w * self.ring_v[slot, h * dv : (h + 1) * dv].astype(np.int32)
            if den > 0:
                out[h * dv : (h + 1) * dv] = (2 * acc + den) // (2 * den)
        return out

    def step(self, q_bits, k_bits, v_int8, m_int, rb_int) -> np.ndarray:
        self.begin(k_bits, v_int8)
        r = self.read(q_bits, m_int, rb_int)
        self.end()
        return r


__all__ = [
    "HopfieldConfig",
    "HopfieldState",
    "HopfieldReadHead",
    "BinaryHopfieldMemory",
    "SharedKVReader",
    "HopfieldGBModel",
    "GBHopfieldRef",
    "build_exp_lut",
    "pack_bits",
    "gb_sign_bits",
    "hopfield_budget",
    "sign_ste",
    "empty_cache",
    "POPCOUNT_LUT",
]
