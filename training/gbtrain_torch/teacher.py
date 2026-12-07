"""Modern causal Transformer teacher for Game Boy LLM distillation.

Architecture:
  * Tied token embedding / LM head over the exact same byte-BPE vocab (1024/2048)
  * Pre-norm RMSNorm (computed in fp32 for BF16 stability)
  * Rotary Position Embeddings (RoPE, pure real arithmetic, torch.compile-friendly)
  * Multi-head (or GQA) Causal Self-Attention via ``F.scaled_dot_product_attention``
    (automatically uses FlashAttention / cuDNN SDPA on NVIDIA Blackwell GPUs)
  * SwiGLU feed-forward network
  * Supports BF16 autocast and ``torch.compile`` on CUDA, plus clean CPU/MPS execution
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._safetensors import load_safetensors_torch, save_safetensors

TEACHER_MODEL_TYPE = "transformer_teacher"


@dataclass
class TeacherConfig:
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int | None = None  # None -> MHA (n_heads)
    d_ff: int = 2048
    vocab: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        kv = self.resolved_kv_heads()
        if self.n_heads % kv != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({kv})"
            )

    def resolved_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "d_ff": self.d_ff,
            "vocab": self.vocab,
            "max_seq_len": self.max_seq_len,
            "rope_theta": self.rope_theta,
            "norm_eps": self.norm_eps,
            "dropout": self.dropout,
            "tie_embeddings": self.tie_embeddings,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TeacherConfig":
        known = {f: d[f] for f in d if f in cls.__dataclass_fields__}
        return cls(**known)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x32 = x.float()
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rms).to(in_dtype) * self.weight.to(in_dtype)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` of shape ``[seq_len, head_dim // 2]`` in fp32."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, head_dim // 2]
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to ``x [B, H, T, D]`` using ``cos, sin [T, D//2]``."""
    in_dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D//2]
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat((out1, out2), dim=-1).to(in_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.resolved_kv_heads()
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_heads < self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(attn)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TransformerTeacher(nn.Module):
    """Causal Transformer teacher exposing ``forward(ids) -> logits [B, T, V]``."""

    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.layers:
            for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.ffn.w_gate, blk.ffn.w_up):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=resid_std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._rope_cos.shape[0] or self._rope_cos.device != device:
            new_len = max(seq_len, self._rope_cos.shape[0])
            cos, sin = build_rope_cache(
                new_len, self.cfg.head_dim, self.cfg.rope_theta, device=device
            )
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos[:seq_len], self._rope_sin[:seq_len]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids [B, T] -> logits [B, T, vocab]``."""
        _, T = ids.shape
        x = self.tok_emb(ids.long())
        cos, sin = self._get_rope(T, x.device)
        for blk in self.layers:
            x = blk(x, cos, sin)
        x = self.norm(x)
        if self.lm_head is None:
            return F.linear(x, self.tok_emb.weight.to(x.dtype))
        return self.lm_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_teacher_checkpoint(
    model: TransformerTeacher,
    out_dir: str | Path,
    step: int = 0,
    meta: dict | None = None,
) -> Path:
    """Save ``TransformerTeacher`` weights (``weights.safetensors``) + ``config.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    save_safetensors(out / "weights.safetensors", state)
    payload: dict = {
        "model_type": TEACHER_MODEL_TYPE,
        "config": raw_model.cfg.to_dict(),
        "step": int(step),
    }
    if meta:
        payload["meta"] = meta
    tmp_cfg = out / "config.json.tmp"
    tmp_cfg.write_text(json.dumps(payload, indent=2))
    tmp_cfg.replace(out / "config.json")
    return out


def load_teacher_checkpoint(
    out_dir: str | Path,
    device: str | torch.device = "cpu",
) -> TransformerTeacher:
    """Load ``TransformerTeacher`` from ``out_dir`` onto ``device``."""
    out = Path(out_dir)
    payload = json.loads((out / "config.json").read_text())
    cfg = TeacherConfig.from_dict(payload["config"])
    model = TransformerTeacher(cfg)
    tensors = load_safetensors_torch(out / "weights.safetensors", device="cpu")
    model.load_state_dict(tensors, strict=True)
    return model.to(device)
