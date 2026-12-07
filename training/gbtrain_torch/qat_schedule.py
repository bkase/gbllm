"""Off->Hard QAT schedule for the ternary MoE student (PyTorch parity port).

Identical semantics to ``gbtrain/qat_schedule.py``:
  * OFF phase   -- first ``warmup_frac`` of steps run full-precision (QAT OFF),
    linear LR warmup -> hold at ``lr_peak``, distill weight held at start.
  * HARD phase  -- remaining steps run Hard QAT (ternary weights + Int8
    activation fake-quant ON simultaneously), cosine LR decay down to
    ``hard_lr_floor_mult * lr_peak``, distill weight linearly ramps start -> end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class QATScheduleConfig:
    total_steps: int
    warmup_frac: float = 0.4
    lr_peak: float = 2e-3
    lr_warmup_steps: int = 200
    hard_lr_floor_mult: float = 0.1
    distill_weight_start: float = 0.5
    distill_weight_end: float = 0.65

    def __post_init__(self) -> None:
        if not (0.0 <= self.warmup_frac <= 1.0):
            raise ValueError(f"warmup_frac must be in [0,1], got {self.warmup_frac}")
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.hard_lr_floor_mult <= 0.0:
            raise ValueError("hard_lr_floor_mult must be > 0")

    @property
    def hard_start_step(self) -> int:
        """First step (0-indexed) at which the Hard QAT hooks are ON."""
        return int(round(self.warmup_frac * self.total_steps))

    def to_dict(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "warmup_frac": self.warmup_frac,
            "lr_peak": self.lr_peak,
            "lr_warmup_steps": self.lr_warmup_steps,
            "hard_lr_floor_mult": self.hard_lr_floor_mult,
            "distill_weight_start": self.distill_weight_start,
            "distill_weight_end": self.distill_weight_end,
            "hard_start_step": self.hard_start_step,
        }


def is_hard(step: int, cfg: QATScheduleConfig) -> bool:
    """True once the Hard QAT phase has begun at ``step``."""
    return step >= cfg.hard_start_step


def qat_flags_at(step: int, cfg: QATScheduleConfig) -> tuple[bool, bool]:
    """``(qat_weights, qat_acts)`` at ``step``."""
    hard = is_hard(step, cfg)
    return hard, hard


def lr_at(step: int, cfg: QATScheduleConfig) -> float:
    """Two-phase LR: linear warmup -> hold (OFF), then cosine decay to floor (HARD)."""
    hard_start = cfg.hard_start_step
    if step < hard_start:
        if cfg.lr_warmup_steps > 0 and step < cfg.lr_warmup_steps:
            return cfg.lr_peak * (step + 1) / cfg.lr_warmup_steps
        return cfg.lr_peak
    floor = cfg.hard_lr_floor_mult * cfg.lr_peak
    hard_len = max(1, cfg.total_steps - hard_start)
    prog = min(1.0, (step - hard_start) / hard_len)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return floor + (cfg.lr_peak - floor) * cos


def distill_weight_at(step: int, cfg: QATScheduleConfig) -> float:
    """Distillation weight: held at start during OFF, then ramps linearly start->end."""
    hard_start = cfg.hard_start_step
    if step < hard_start:
        return cfg.distill_weight_start
    hard_len = max(1, cfg.total_steps - hard_start)
    prog = min(1.0, (step - hard_start) / hard_len)
    return cfg.distill_weight_start + (
        cfg.distill_weight_end - cfg.distill_weight_start
    ) * prog
