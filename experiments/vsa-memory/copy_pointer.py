"""Writable Story Copy-Pointer Binary-Key Cache at the output head (Codex Astra Idea #4).

Hardware target (stock DMG cartridge, ZERO extra SRAM)
-----------------------------------------------------
The ring lives in the never-touched stock WRAM block ``$D540..$DEFF`` (2,496 B,
``hw_budget.md``). One slot = 128-bit packed binary context key (16 B) + uint16
BPE ``token_id`` (2 B) = 18 B::

    L =  64 ->  1,152 B ring (+19 B metadata) = 1,171 B
    L = 128 ->  2,304 B ring (+19 B metadata) = 2,323 B   (<= 2,496 B)

Metadata: ``prev_k`` (16 B packed key of the previous step), ``has_prev`` /
ring ``ptr`` / ``count`` (1 B each).

Causal contract (per token, input ``tok_t`` -> predict ``tok_{t+1}``)
-------------------------------------------------------------------
  x_t       = pre-head residual (output of the last block)
  normed_t  = rms_norm_clip(x_t)                   (Int8 grid under Hard QAT)
  1. WRITE  if has_prev: ring <- (key = prev_k = k_{t-1}, tok = tok_t)
            (fresh stream: no k_{-1} -> no write, nothing can leak)
  2. QUERY  q_t = sign_ste(W_q @ normed_t),  k_t = sign_ste(W_k @ normed_t)
            (``tied_qk``: W_k = W_q, one 128x192 ternary projection)
            s_{t,i} = q_t . k_{i-1} = 128 - 2*popcount(q_bits ^ key_bits_i)
  3. prev_k <- k_t ; has_prev <- 1

Slot ``i`` holds the transition "context k_{i-1} was followed by token tok_i",
so ``q_t`` matching ``k_{i-1}`` means "my context looks like the context that
preceded tok_i -> tok_i comes next" (a binary induction/copy head).

Retrieval + logit boost
-----------------------
Float phase (soft hardtanh keys, float math)::

    z_i      = beta * s_i / key_bits + rb[age_i]            (window: age 0..L-1)
    sel      = top-K slots by z (ties -> most recent), K = ``topk`` (0 = all)
    p        = softmax([z_sel, s_null])  (null / no-copy sink absorbs mass)
    logits[v] += alpha * sum_{i in sel, tok_i == v} p_i

Hard QAT == exact integer Game Boy contract (U = lut_units per nat)::

    m        = clamp(round(beta * U / key_bits), 0, 127)        (ROM byte)
    rb_int   = clamp(round(rb * U), -128, 127)                  (ROM int8[L])
    zn       = clamp(round(s_null * U), -16383, 16383)          (ROM int16)
    a_q      = clamp(round(alpha * 256), 0, 32767)              (ROM Q8.8 logit units)
    z_i      = m * s_i + rb_int[age_i]                          (int16)
    sel      = integer top-K by z_i, ties -> smallest age
    z_max    = max(max_sel z_i, zn)
    w_i      = EXP_LUT[min(z_max - z_i, 255)],  w_null = EXP_LUT[min(z_max - zn, 255)]
    den      = sum_sel w_i + w_null                             (>= 255)
    d_i      = floor((2 * a_q * w_i + den) / (2 * den))         (Q8.8, round half up)
    SRAM_LOGITS[tok_i] += d_i  for the K selected slots         (K adds, no exp/log on V)

Training uses ``hard + (soft - soft.detach())`` so the forward value is the
exact integer delta (``d_i / 256``) while gradients flow through a float
softmax over the same STE scores into W_q/W_k, beta, rb, s_null and alpha.

State / BPTT: ``CopyCacheState(k_buf [B,L,K], tok_buf [B,L], valid_len [B],
prev_k [B,K], has_prev [B])``; a chunk of length T is processed on
``[buf, new_entries]`` (P = L + T) with an age-window mask, and the carried
buffer is the last L entries.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gbtrain_torch.model import ModelConfig, TernaryLinear, _disable_autocast, rms_norm_clip
from hopfield_mem import (
    POPCOUNT_LUT,
    HopfieldConfig,
    HopfieldGBModel,
    HopfieldState,
    _binary_project,
    _norm_inputs,
    _round_ste,
    build_exp_lut,
)

STOCK_WRAM_FREE_BYTES = 2496  # $D540..$DEFF, never touched by the stock runtime
M_MAX = 127
RB_MIN, RB_MAX = -128, 127
ZN_MAX = 16383
ALPHA_Q_MAX = 32767
_NEG_I64 = -(1 << 60)


# --- config ------------------------------------------------------------------
@dataclass
class CopyPointerConfig:
    cache_len: int = 64
    key_bits: int = 128
    vocab: int = 1024
    topk: int = 8  # 0 -> LUT softmax over the whole window
    tied_qk: bool = False
    use_recency_bias: bool = True
    beta_init: float | None = None  # None -> 2*sqrt(key_bits)
    null_init: float = 3.0  # nats
    scale_init: float = 2.0  # logit units
    lut_units: int = 32
    presign_gain: float = 1.0
    always_binary_kq: bool = False

    def __post_init__(self) -> None:
        if self.key_bits % 8:
            raise ValueError("key_bits must be byte aligned")
        if not 1 <= self.cache_len <= 1024:
            raise ValueError("cache_len must be in [1, 1024]")
        if self.topk < 0:
            raise ValueError("topk must be >= 0")
        if self.vocab > 65536:
            raise ValueError("token ids are stored as uint16")

    def to_dict(self) -> dict:
        return asdict(self)


def copy_pointer_budget(cc: CopyPointerConfig, d_model: int = 192) -> dict:
    """Stock-WRAM / ROM / op-count budget of the copy-pointer cache."""
    kb = cc.key_bits // 8
    slot = kb + 2
    ring = cc.cache_len * slot
    meta = kb + 3  # prev_k + has_prev + ptr + count
    n_proj = 1 if cc.tied_qk else 2
    k_sel = cc.cache_len if cc.topk == 0 else min(cc.topk, cc.cache_len)
    return {
        "slot_bytes": slot,
        "ring_bytes": ring,
        "meta_bytes": meta,
        "wram_bytes_total": ring + meta,
        "stock_wram_free": STOCK_WRAM_FREE_BYTES,
        "fits_stock_wram": ring + meta <= STOCK_WRAM_FREE_BYTES,
        "extra_sram_banks": 0,
        "rom_table_bytes": 256 + 256 + (cc.cache_len if cc.use_recency_bias else 0) + 1 + 2 + 2,
        "rom_proj_bytes_2bit": n_proj * cc.key_bits * d_model // 4,
        "ternary_macs_per_token": n_proj * cc.key_bits * d_model,
        "xor_popcount_byte_ops_per_token": cc.cache_len * kb,
        "lut_lookups_per_token": k_sel + 1,
        "logit_adds_per_token": k_sel,
    }


# --- state -------------------------------------------------------------------
@dataclass
class CopyCacheState:
    k_buf: torch.Tensor  # [B, L, K] float {-1,+1} (soft in float phase)
    tok_buf: torch.Tensor  # [B, L] long
    valid_len: torch.Tensor  # [B] long, valid entries are the newest suffix
    prev_k: torch.Tensor  # [B, K]
    has_prev: torch.Tensor  # [B] bool

    def detach(self) -> "CopyCacheState":
        return CopyCacheState(self.k_buf.detach(), self.tok_buf, self.valid_len, self.prev_k.detach(),
                              self.has_prev)

    def clone(self) -> "CopyCacheState":
        return CopyCacheState(self.k_buf.clone(), self.tok_buf.clone(), self.valid_len.clone(),
                              self.prev_k.clone(), self.has_prev.clone())


@dataclass
class CopyPointerState:
    base: HopfieldState
    copy: CopyCacheState

    def detach(self) -> "CopyPointerState":
        return CopyPointerState(self.base.detach(), self.copy.detach())

    def clone(self) -> "CopyPointerState":
        return CopyPointerState(self.base.clone(), self.copy.clone())


# --- the module ----------------------------------------------------------------
class BinaryCopyPointerCache(nn.Module):
    """Head-level binary-key copy-pointer cache: ``(x_prehead, ids, state) -> (delta_logits, state)``."""

    def __init__(self, d_model: int, cc: CopyPointerConfig, qat_weights: bool = False, qat_acts: bool = False):
        super().__init__()
        self.cc = cc
        K, L = cc.key_bits, cc.cache_len
        self.W_q = TernaryLinear(K, d_model, qat=qat_weights)
        self.W_k = None if cc.tied_qk else TernaryLinear(K, d_model, qat=qat_weights)
        beta0 = cc.beta_init if cc.beta_init is not None else 2.0 * math.sqrt(K)
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta0), dtype=torch.float32))
        self.s_null = nn.Parameter(torch.tensor(float(cc.null_init), dtype=torch.float32))
        self.copy_scale = nn.Parameter(torch.tensor(float(cc.scale_init), dtype=torch.float32))
        self.recency_bias = nn.Parameter(torch.zeros(L, dtype=torch.float32)) if cc.use_recency_bias else None
        self.register_buffer("exp_lut", torch.from_numpy(build_exp_lut(cc.lut_units).astype(np.int64)),
                             persistent=False)
        self._shim = SimpleNamespace(n_heads=1, d_kh=K, presign_gain=cc.presign_gain)
        self._qat_weights = qat_weights
        self._qat_acts = qat_acts
        self.enabled = True  # eval-time ablation switch (delta := 0, state still advances)

    # -- qat ------------------------------------------------------------------
    def ternary_linears(self) -> list[TernaryLinear]:
        return [self.W_q] + ([] if self.W_k is None else [self.W_k])

    def set_qat(self, weights: bool, acts: bool) -> None:
        for lin in self.ternary_linears():
            lin.set_qat(weights)
        self._qat_weights = bool(weights)
        self._qat_acts = bool(acts)

    @property
    def hard(self) -> bool:
        return self._qat_weights and self._qat_acts

    @property
    def binary(self) -> bool:
        return self.cc.always_binary_kq or self._qat_weights

    @property
    def beta(self) -> torch.Tensor:
        return torch.exp(self.log_beta)

    @torch.no_grad()
    def int_tables(self) -> dict:
        """ROM constants of the integer contract."""
        cc = self.cc
        m = int(torch.clamp(torch.round(self.beta * cc.lut_units / cc.key_bits), 0, M_MAX))
        if self.recency_bias is None:
            rb = np.zeros(cc.cache_len, dtype=np.int64)
        else:
            rb = torch.clamp(torch.round(self.recency_bias * cc.lut_units), RB_MIN, RB_MAX).long().cpu().numpy()
        zn = int(torch.clamp(torch.round(self.s_null * cc.lut_units), -ZN_MAX, ZN_MAX))
        a_q = int(torch.clamp(torch.round(self.copy_scale * 256.0), 0, ALPHA_Q_MAX))
        return {"m": m, "rb": rb, "zn": zn, "alpha_q": a_q}

    def init_state(self, batch: int, device) -> CopyCacheState:
        cc = self.cc
        return CopyCacheState(
            k_buf=torch.zeros(batch, cc.cache_len, cc.key_bits, dtype=torch.float32, device=device),
            tok_buf=torch.zeros(batch, cc.cache_len, dtype=torch.long, device=device),
            valid_len=torch.zeros(batch, dtype=torch.long, device=device),
            prev_k=torch.zeros(batch, cc.key_bits, dtype=torch.float32, device=device),
            has_prev=torch.zeros(batch, dtype=torch.bool, device=device),
        )

    # -- selection --------------------------------------------------------------
    @staticmethod
    def _select(z: torch.Tensor, k: int) -> torch.Tensor:
        """Indices of the top-``k`` along the last axis; ties -> largest position (most recent)."""
        P = z.shape[-1]
        if k >= P:
            return torch.arange(P, device=z.device).expand(*z.shape[:-1], P)
        order = torch.sort(z.flip(-1), dim=-1, descending=True, stable=True).indices[..., :k]
        return P - 1 - order

    # -- forward ----------------------------------------------------------------
    def forward(self, x: torch.Tensor, ids: torch.Tensor, state: CopyCacheState, debug: dict | None = None):
        cc = self.cc
        x32 = x.float()
        B, T, _ = x32.shape
        L, K, V, U = cc.cache_len, cc.key_bits, cc.vocab, float(cc.lut_units)
        dev = x32.device
        normed, q_i32 = _norm_inputs(x32, self._qat_acts, self.hard)
        q = _binary_project(self.W_q, normed, q_i32, self._shim, self.binary)
        k = q if self.W_k is None else _binary_project(self.W_k, normed, q_i32, self._shim, self.binary)

        # 1. writes: entry for step t = (k_{t-1}, tok_t); step 0 uses the carried prev_k.
        key_new = torch.cat([state.prev_k[:, None].to(k.dtype), k[:, :-1]], dim=1)  # [B,T,K]
        val_new = torch.cat([state.has_prev[:, None], torch.ones(B, T - 1, dtype=torch.bool, device=dev)], 1)
        k_cat = torch.cat([state.k_buf.to(k.dtype), key_new], dim=1)  # [B,P,K]
        tok_cat = torch.cat([state.tok_buf, ids.long()], dim=1)  # [B,P]
        buf_ok = torch.arange(L, device=dev)[None] >= (L - state.valid_len[:, None])
        valid_cat = torch.cat([buf_ok, val_new], dim=1)  # [B,P]
        P = L + T

        # 2. query vs. the age window [0, L-1] (entry at position L+t has age 0 for step t).
        s = torch.einsum("btk,bpk->btp", q, k_cat)  # [B,T,P]
        age = L + torch.arange(T, device=dev)[:, None] - torch.arange(P, device=dev)[None, :]
        mask = ((age >= 0) & (age <= L - 1))[None] & valid_cat[:, None, :]
        rb_idx = torch.clamp(age, 0, L - 1)
        kk = P if cc.topk == 0 else min(cc.topk, P)

        if not self.hard:
            z = self.beta * (s / K)
            if self.recency_bias is not None:
                z = z + self.recency_bias[rb_idx][None]
            zm = z.masked_fill(~mask, float("-inf"))
            idx = self._select(zm.detach(), kk)
            z_sel = zm.gather(-1, idx)
            zn = self.s_null.view(1, 1, 1).expand(B, T, 1)
            p = torch.softmax(torch.cat([z_sel, zn], dim=-1), dim=-1)[..., :kk]
            contrib = self.copy_scale * p
            if debug is not None:
                debug.update(p=p.detach())
        else:
            m_ste, m_int = _round_ste(self.beta * U / K, 0.0, float(M_MAX))
            s_int = torch.round(s.detach()).long()
            z_int = m_int.long() * s_int
            soft = m_ste * s
            if self.recency_bias is not None:
                rb_ste, rb_int = _round_ste(self.recency_bias * U, float(RB_MIN), float(RB_MAX))
                z_int = z_int + rb_int.long()[rb_idx][None]
                soft = soft + rb_ste[rb_idx][None]
            soft = soft / U
            zn_ste, zn_int = _round_ste(self.s_null * U, -float(ZN_MAX), float(ZN_MAX))
            a_ste, a_int = _round_ste(self.copy_scale * 256.0, 0.0, float(ALPHA_Q_MAX))
            z_m = z_int.masked_fill(~mask, _NEG_I64)
            idx = self._select(z_m, kk)
            z_sel = z_m.gather(-1, idx)
            m_sel = mask.gather(-1, idx)
            zn_i = zn_int.long()
            z_max = torch.clamp(z_sel.max(dim=-1, keepdim=True).values, min=zn_i)
            w = self.exp_lut[torch.clamp(z_max - z_sel, 0, 255)] * m_sel.long()
            w_null = self.exp_lut[torch.clamp(z_max - zn_i, 0, 255)]
            den = w.sum(-1, keepdim=True) + w_null
            d_raw = torch.div(2 * a_int.long() * w + den, 2 * den, rounding_mode="floor")
            hard_c = d_raw.float() / 256.0
            soft_sel = soft.masked_fill(~mask, float("-inf")).gather(-1, idx)
            p = torch.softmax(torch.cat([soft_sel, (zn_ste / U).view(1, 1, 1).expand(B, T, 1)], -1), -1)[..., :kk]
            soft_c = (a_ste / 256.0) * p
            contrib = hard_c + (soft_c - soft_c.detach())
            if debug is not None:
                debug.update(s_int=s_int, z_int=z_int, w=w, w_null=w_null, den=den, d_raw=d_raw, p=p.detach())

        tok_sel = tok_cat[:, None, :].expand(B, T, P).gather(-1, idx)
        delta = torch.zeros(B, T, V, dtype=contrib.dtype, device=dev).scatter_add(-1, tok_sel, contrib)
        if not self.enabled:
            delta = delta * 0.0
        new_state = CopyCacheState(
            k_buf=k_cat[:, -L:],
            tok_buf=tok_cat[:, -L:],
            valid_len=valid_cat[:, -L:].sum(-1),
            prev_k=k[:, -1],
            has_prev=torch.ones(B, dtype=torch.bool, device=dev),
        )
        if debug is not None:
            debug.update(q=q.detach(), k=k.detach(), q_i32=q_i32, idx=idx, tok_sel=tok_sel, mask=mask,
                         delta=delta.detach())
        return delta, new_state


# --- full model -------------------------------------------------------------------
class CopyPointerGBModel(HopfieldGBModel):
    """``GBModel`` (+ optional mid-stack Binary Hopfield) + head-level copy-pointer cache.

    With ``hcfg.hopfield_after_blocks == ()`` the trunk is exactly the dense
    ``GBModel`` (same RNG consumption -> same init as ``baseline_dense_3k``).
    """

    def __init__(self, cfg: ModelConfig, hcfg: HopfieldConfig, cc: CopyPointerConfig) -> None:
        super().__init__(cfg, hcfg)
        if cc.vocab != cfg.vocab:
            raise ValueError("copy-pointer vocab must match the model vocab")
        self.copy_cfg = cc
        self.copy = BinaryCopyPointerCache(cfg.d_model, cc, cfg.qat_weights, cfg.qat_acts)

    def set_qat(self, weights: bool, acts: bool) -> None:
        super().set_qat(weights, acts)
        self.copy.set_qat(weights, acts)

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac: float = 0.7) -> None:
        super().calibrate_ternary_scales(delta_frac)
        for lin in self.copy.ternary_linears():
            lin.calibrate(delta_frac)

    def init_state(self, batch: int, device=None) -> CopyPointerState:
        dev = self.embedding.device if device is None else torch.device(device)
        return CopyPointerState(super().init_state(batch, dev), self.copy.init_state(batch, dev))

    def forward(self, ids: torch.Tensor, state: CopyPointerState | None = None, debug: dict | None = None):
        with _disable_autocast(ids.device.type):
            B, T = ids.shape
            cfg = self.cfg
            if state is None:
                state = self.init_state(B, ids.device)
            bstate = state.base
            x = F.embedding(ids.long(), self.embedding.float())
            h_next = None
            if self.state_block is not None:
                x, h_next = self.state_block.forward_sequence(x, bstate.h.float())
            caches_out: dict = {}
            kv_ctx: dict = {}
            x = self._slot(-1, x, bstate.caches, caches_out, kv_ctx, debug)
            stats_all = []
            for bi, blk in enumerate(self.blocks):
                xf, stats = blk(x.reshape(B * T, cfg.d_model))
                x = xf.reshape(B, T, cfg.d_model)
                if stats is not None:
                    stats_all.append(stats)
                x = self._slot(bi, x, bstate.caches, caches_out, kv_ctx, debug)
            normed = rms_norm_clip(x)
            logits = F.linear(normed, self.embedding.float())
            cdbg = {} if debug is not None else None
            delta, cstate = self.copy(x, ids, state.copy, cdbg)
            if debug is not None:
                debug["copy"] = cdbg
                debug["base_logits"] = logits.detach()
            logits = logits + delta
            if not stats_all:
                aux = torch.zeros((), dtype=torch.float32, device=logits.device)
            else:
                aux = self._aux_from_totals(
                    torch.stack([s["onehot"].sum(0) for s in stats_all]),
                    torch.stack([s["probs"].sum(0) for s in stats_all]),
                    torch.stack([s["zloss"].sum() for s in stats_all]),
                    B * T,
                )
            return logits, CopyPointerState(HopfieldState(h_next, caches_out), cstate), aux


# --- explicit bit-packed NumPy / int Game Boy reference ------------------------------
class GBCopyPointerRef:
    """One lane's WRAM ring: 16 B packed key + uint16 token per slot, integer retrieval.

    ``step(tok_t, q_bits, k_bits, tables) -> int64 delta[V]`` (Q8.8 logit units).
    """

    def __init__(self, cc: CopyPointerConfig):
        self.cc = cc
        self.lut = build_exp_lut(cc.lut_units).astype(np.int64)
        kb = cc.key_bits // 8
        self.ring_k = np.zeros((cc.cache_len, kb), dtype=np.uint8)
        self.ring_tok = np.zeros(cc.cache_len, dtype=np.uint16)
        self.ptr = 0
        self.count = 0
        self.prev_k = np.zeros(kb, dtype=np.uint8)
        self.has_prev = False

    def step(self, tok: int, q_bits: np.ndarray, k_bits: np.ndarray, tables: dict) -> np.ndarray:
        cc = self.cc
        L = cc.cache_len
        if self.has_prev:  # 1. write the completed transition (k_{t-1}, tok_t)
            self.ring_k[self.ptr] = self.prev_k
            self.ring_tok[self.ptr] = tok
            self.ptr = (self.ptr + 1) % L
            self.count = min(self.count + 1, L)
        cands = []  # (z, age, slot)
        for j in range(self.count):  # j = age (0 = newest)
            slot = (self.ptr - 1 - j) % L
            pc = int(POPCOUNT_LUT[np.bitwise_xor(q_bits, self.ring_k[slot])].astype(np.int64).sum())
            z = tables["m"] * (cc.key_bits - 2 * pc) + int(tables["rb"][j])
            cands.append((z, j, slot))
        cands.sort(key=lambda c: (-c[0], c[1]))
        if cc.topk:
            cands = cands[: cc.topk]
        delta = np.zeros(cc.vocab, dtype=np.int64)
        zn = int(tables["zn"])
        z_max = max([zn] + [c[0] for c in cands])
        ws = [int(self.lut[min(z_max - c[0], 255)]) for c in cands]
        den = sum(ws) + int(self.lut[min(z_max - zn, 255)])
        a = int(tables["alpha_q"])
        for (_, _, slot), w in zip(cands, ws):
            delta[int(self.ring_tok[slot])] += (2 * a * w + den) // (2 * den)
        self.prev_k = k_bits.copy()  # 3. remember k_t for the next write
        self.has_prev = True
        return delta


__all__ = [
    "CopyPointerConfig",
    "CopyCacheState",
    "CopyPointerState",
    "BinaryCopyPointerCache",
    "CopyPointerGBModel",
    "GBCopyPointerRef",
    "copy_pointer_budget",
    "STOCK_WRAM_FREE_BYTES",
]
