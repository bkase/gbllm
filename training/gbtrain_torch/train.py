"""PyTorch CUDA/MPS/CPU training loops for TransformerTeacher and QAT GBModel student.

Features:
  * Truncated-BPTT detached-state loop for ``GBModel`` (exact lane semantics of
    ``gbtrain/train.py``) and causal-window batching for ``TransformerTeacher``.
  * Distillation from either a ``TransformerTeacher`` (BF16 autocast on CUDA,
    no_grad) or a ``GBModel`` teacher:
    ``CE + distill_w * T^2 * KL(teacher/T || student/T) + aux_w * aux``.
  * Off->Hard QAT schedule with TWN calibration at the flip, cosine LR decay,
    gradient clipping, optional EMA, resume-from-checkpoint (``--resume``),
    periodic checkpointing, validation ``bits/raw-byte``, and live prompt samples.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._safetensors import load_safetensors_torch, save_safetensors
from .data import (
    bptt_num_steps,
    iter_bptt_batches,
    iter_causal_batches,
    iter_sequential_windows,
)
from .model import MT4_DECAY_RAWS, GBModel, ModelConfig
from .qat_schedule import QATScheduleConfig
from .qat_schedule import distill_weight_at as sched_distill_weight_at
from .qat_schedule import lr_at as sched_lr_at
from .qat_schedule import qat_flags_at as sched_qat_flags_at
from .teacher import (
    TEACHER_MODEL_TYPE,
    TransformerTeacher,
    load_teacher_checkpoint,
    save_teacher_checkpoint,
)

LN2 = math.log(2.0)


# --- device / seed / optimizer helpers -------------------------------------
def resolve_device(device: str | None = None) -> torch.device:
    """Resolve explicit device or auto-pick CUDA -> MPS -> CPU."""
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cuda_bf16_supported(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def _bf16_autocast(enabled: bool):
    if enabled:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_adamw(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """AdamW with decoupled weight decay on >=2D tensors only (not 1D scales/biases/norms)."""
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device is not None and device.type == "cuda"
    if use_fused:
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


# --- EMA -------------------------------------------------------------------
class ModelEMA:
    """Exponential moving average of float model parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        raw = getattr(model, "_orig_mod", model)
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().float().clone()
            for k, p in raw.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw = getattr(model, "_orig_mod", model)
        d = self.decay
        for k, p in raw.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        raw = getattr(model, "_orig_mod", model)
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for k, p in raw.named_parameters():
                if k in self.shadow:
                    backup[k] = p.detach().clone()
                    p.copy_(self.shadow[k].to(dtype=p.dtype, device=p.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, p in raw.named_parameters():
                    if k in backup:
                        p.copy_(backup[k])

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.decay = float(state["decay"])
        self.shadow = {k: v.to(device=device, dtype=torch.float32) for k, v in state["shadow"].items()}


# --- losses ----------------------------------------------------------------
def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean token cross-entropy in nats. ``logits [B, T, V]``, ``targets [B, T]``."""
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.long().reshape(-1),
    )


def distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """``KL(softmax(teacher/T) || softmax(student/T)) * T^2``, mean over tokens (fp32)."""
    t = float(temperature)
    t_logp = F.log_softmax(teacher_logits.float() / t, dim=-1)
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    tp = t_logp.exp()
    return torch.mean(torch.sum(tp * (t_logp - s_logp), dim=-1)) * (t * t)


# --- config ----------------------------------------------------------------
@dataclass
class TrainConfig:
    seq_len: int = 256
    lanes: int = 32  # batch size (BPTT lanes for student, windows for teacher)
    steps: int = 20000
    lr_peak: float = 3e-3
    lr_min: float = 3e-4
    warmup_steps: int = 400
    weight_decay: float = 0.01
    grad_clip: float | None = 1.0
    grad_accum_steps: int = 1
    aux_weight: float = 1.0
    ternary_calib_delta: float = 0.7
    ema_decay: float = 0.0  # 0.0 = disabled; e.g. 0.999
    eval_every: int = 500
    eval_batches: int = 40
    ckpt_every: int = 2000
    log_every: int = 20
    ckpt_dir: str = "artifacts/ckpt"
    seed: int = 0
    device: str | None = None
    use_bf16: bool = True  # CUDA BF16 autocast for TransformerTeacher ONLY
    use_compile: bool = False  # torch.compile for TransformerTeacher
    # Distillation (student stage)
    distill: bool = False
    distill_temperature: float = 2.0
    distill_weight: float = 1.0
    # Optional live prompt samples during eval
    sample_prompts: tuple[str, ...] = ()
    sample_max_tokens: int = 48
    sample_temperature: float = 0.8
    sample_top_k: int = 40


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to ``lr_peak`` over ``warmup_steps``, then cosine decay to ``lr_min``."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr_peak * (step + 1) / cfg.warmup_steps
    prog = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    prog = min(1.0, max(0.0, prog))
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return cfg.lr_min + (cfg.lr_peak - cfg.lr_min) * cos


# --- checkpoints & resume --------------------------------------------------
def save_checkpoint(
    model: GBModel | TransformerTeacher,
    out_dir: str | Path,
    step: int,
    meta: dict | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    ema: ModelEMA | None = None,
    qat_state: tuple[bool, bool] | None = None,
) -> Path:
    """Save weights + config (safetensors + JSON) and optional ``trainer_state.pt``."""
    raw_model = getattr(model, "_orig_mod", model)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if isinstance(raw_model, TransformerTeacher):
        save_teacher_checkpoint(raw_model, out, step=step, meta=meta)
    else:
        state = {k: v.detach().float().cpu() for k, v in raw_model.state_dict().items()}
        save_safetensors(out / "weights.safetensors", state)
        payload: dict = {
            "model_type": "gb_model",
            "config": raw_model.cfg.to_dict(),
            "step": int(step),
            "decay_raws": list(MT4_DECAY_RAWS),
        }
        if meta:
            payload["meta"] = meta
        tmp_cfg = out / "config.json.tmp"
        tmp_cfg.write_text(json.dumps(payload, indent=2))
        tmp_cfg.replace(out / "config.json")

    if optimizer is not None:
        tstate = {
            "step": int(step),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "qat_state": list(qat_state) if qat_state is not None else None,
            "torch_rng": torch.get_rng_state(),
        }
        tmp_pt = out / "trainer_state.pt.tmp"
        torch.save(tstate, tmp_pt)
        tmp_pt.replace(out / "trainer_state.pt")
    return out


def load_checkpoint(
    out_dir: str | Path,
    device: str | torch.device = "cpu",
) -> GBModel:
    """Load a ``GBModel`` checkpoint (compatible with both MLX and PyTorch saves)."""
    out = Path(out_dir)
    payload = json.loads((out / "config.json").read_text())
    cfg = ModelConfig.from_dict(payload["config"])
    model = GBModel(cfg)
    tensors = load_safetensors_torch(out / "weights.safetensors", device="cpu")
    model.load_state_dict(tensors, strict=True)
    return model.to(device)


def load_any_teacher(
    out_dir: str | Path,
    device: str | torch.device = "cpu",
) -> TransformerTeacher | GBModel:
    """Auto-detect and load either a ``TransformerTeacher`` or a ``GBModel`` teacher."""
    out = Path(out_dir)
    payload = json.loads((out / "config.json").read_text())
    if payload.get("model_type") == TEACHER_MODEL_TYPE or "n_heads" in payload.get("config", {}):
        return load_teacher_checkpoint(out, device=device)
    return load_checkpoint(out, device=device)


# --- eval & prompt sampling ------------------------------------------------
@torch.no_grad()
def eval_bits_per_raw_byte(
    model: GBModel,
    tokens: np.ndarray,
    byte_lens: np.ndarray,
    seq_len: int,
    lanes: int,
    max_batches: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[float, float]:
    """Return ``(bits_per_raw_byte, mean_token_ce_nats)`` for a ``GBModel``."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device if device is None else torch.device(device)
    h = model.init_state(lanes, device=dev)
    blt = torch.from_numpy(np.asarray(byte_lens, dtype=np.float32)).to(dev)

    total_bits = 0.0
    total_bytes = 0.0
    total_ce = 0.0
    total_tok = 0

    for i, (x, y) in enumerate(iter_bptt_batches(tokens, seq_len, lanes)):
        if max_batches is not None and i >= max_batches:
            break
        xb = torch.from_numpy(x).to(dev, non_blocking=True)
        yb = torch.from_numpy(y).to(dev, non_blocking=True)
        logits, h, _ = model(xb, h)
        h = h.detach()
        nats = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            yb.reshape(-1),
            reduction="none",
        )
        total_ce += float(nats.sum().item())
        total_bits += float((nats / LN2).sum().item())
        total_bytes += float(blt[yb.reshape(-1)].sum().item())
        total_tok += int(yb.numel())

    if was_training:
        model.train()
    bpb = total_bits / max(1.0, total_bytes)
    ce = total_ce / max(1, total_tok)
    return bpb, ce


@torch.no_grad()
def eval_teacher_bits_per_raw_byte(
    model: TransformerTeacher,
    tokens: np.ndarray,
    byte_lens: np.ndarray,
    seq_len: int,
    batch_size: int,
    max_batches: int | None = None,
    device: torch.device | str | None = None,
    use_bf16: bool = False,
) -> tuple[float, float]:
    """Return ``(bits_per_raw_byte, mean_token_ce_nats)`` for a ``TransformerTeacher``."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device if device is None else torch.device(device)
    blt = torch.from_numpy(np.asarray(byte_lens, dtype=np.float32)).to(dev)
    amp_bf16 = use_bf16 and cuda_bf16_supported(dev)

    total_bits = 0.0
    total_bytes = 0.0
    total_ce = 0.0
    total_tok = 0

    for i, (x, y) in enumerate(iter_sequential_windows(tokens, seq_len, batch_size)):
        if max_batches is not None and i >= max_batches:
            break
        xb = torch.from_numpy(x).to(dev, non_blocking=True)
        yb = torch.from_numpy(y).to(dev, non_blocking=True)
        with _bf16_autocast(amp_bf16):
            logits = model(xb)
        nats = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            yb.reshape(-1),
            reduction="none",
        )
        total_ce += float(nats.sum().item())
        total_bits += float((nats / LN2).sum().item())
        total_bytes += float(blt[yb.reshape(-1)].sum().item())
        total_tok += int(yb.numel())

    if was_training:
        model.train()
    bpb = total_bits / max(1.0, total_bytes)
    ce = total_ce / max(1, total_tok)
    return bpb, ce


@torch.no_grad()
def sample_prompt(
    model: GBModel | TransformerTeacher,
    bpe,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 0,
    device: torch.device | str | None = None,
    use_bf16: bool = False,
) -> str:
    """Generate a short live continuation from ``prompt`` for eval logging."""
    raw_model = getattr(model, "_orig_mod", model)
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device if device is None else torch.device(device)
    amp_bf16 = isinstance(raw_model, TransformerTeacher) and use_bf16 and cuda_bf16_supported(dev)

    ids = bpe.encode(prompt)
    if not ids:
        ids = [ord(" ")]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _pick_next(last_logits: torch.Tensor) -> int:
        lv = last_logits.detach().float().cpu()
        if temperature <= 0.0:
            return int(torch.argmax(lv).item())
        lv = lv / float(temperature)
        if top_k > 0 and top_k < lv.numel():
            vals, idxs = torch.topk(lv, top_k)
            probs = F.softmax(vals, dim=-1)
            choice = int(torch.multinomial(probs, 1, generator=gen).item())
            return int(idxs[choice].item())
        probs = F.softmax(lv, dim=-1)
        return int(torch.multinomial(probs, 1, generator=gen).item())

    out_ids = list(ids)
    if isinstance(raw_model, GBModel):
        h = raw_model.init_state(1, device=dev)
        prefill = torch.tensor([ids], dtype=torch.long, device=dev)
        logits, h, _ = model(prefill, h)
        nxt = _pick_next(logits[0, -1])
        out_ids.append(nxt)
        for _ in range(max(0, max_new_tokens - 1)):
            step_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            logits, h, _ = model(step_in, h)
            nxt = _pick_next(logits[0, -1])
            out_ids.append(nxt)
    else:
        max_ctx = raw_model.cfg.max_seq_len
        for _ in range(max_new_tokens):
            ctx = out_ids[-max_ctx:]
            inp = torch.tensor([ctx], dtype=torch.long, device=dev)
            with _bf16_autocast(amp_bf16):
                logits = model(inp)
            nxt = _pick_next(logits[0, -1])
            out_ids.append(nxt)

    if was_training:
        model.train()
    return bpe.decode(out_ids)


# --- student training loop (truncated-BPTT + distillation + QAT) -----------
def train_student(
    model: GBModel,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    byte_lens: np.ndarray,
    cfg: TrainConfig,
    teacher: TransformerTeacher | GBModel | None = None,
    qat_schedule: QATScheduleConfig | None = None,
    bpe=None,
    resume_dir: str | Path | None = None,
) -> GBModel:
    """Truncated-BPTT student training with optional distillation and QAT schedule."""
    seed_everything(cfg.seed)
    dev = resolve_device(cfg.device)
    model = model.to(dev)
    model.train()

    teacher_is_transformer = False
    teacher_bf16 = False
    if teacher is not None:
        teacher = teacher.to(dev)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        raw_teacher = getattr(teacher, "_orig_mod", teacher)
        teacher_is_transformer = isinstance(raw_teacher, TransformerTeacher)
        teacher_bf16 = teacher_is_transformer and cfg.use_bf16 and cuda_bf16_supported(dev)

    opt = build_adamw(model, lr=cfg.lr_peak, weight_decay=cfg.weight_decay, device=dev)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    step = 0
    qat_state: tuple[bool, bool] | None = None

    if resume_dir is not None:
        rdir = Path(resume_dir)
        tensors = load_safetensors_torch(rdir / "weights.safetensors", device=dev)
        model.load_state_dict(tensors, strict=True)
        tstate_path = rdir / "trainer_state.pt"
        if tstate_path.exists():
            tstate = torch.load(tstate_path, map_location="cpu", weights_only=False)
            step = int(tstate.get("step", 0))
            if tstate.get("optimizer") is not None:
                opt.load_state_dict(tstate["optimizer"])
            if ema is not None and tstate.get("ema") is not None:
                ema.load_state_dict(tstate["ema"], device=dev)
            if tstate.get("qat_state") is not None:
                qat_state = (bool(tstate["qat_state"][0]), bool(tstate["qat_state"][1]))
                model.set_qat(*qat_state)
        else:
            cfg_json = rdir / "config.json"
            if cfg_json.exists():
                step = int(json.loads(cfg_json.read_text()).get("step", 0))
        print(f"[resume] loaded student state from {rdir} at step {step}", flush=True)

    if qat_schedule is not None and qat_state is None:
        qat_state = sched_qat_flags_at(step, qat_schedule)
        model.set_qat(*qat_state)
        print(
            f"[qat] schedule on: hard_start={qat_schedule.hard_start_step} "
            f"init flags(weights,acts)={qat_state}",
            flush=True,
        )

    h = model.init_state(cfg.lanes, device=dev)
    teacher_h = (
        teacher.init_state(cfg.lanes, device=dev)
        if (teacher is not None and not teacher_is_transformer)
        else None
    )

    n_bptt_steps = bptt_num_steps(int(train_tokens.size), cfg.seq_len, cfg.lanes)
    window_iter = iter_bptt_batches(
        train_tokens, cfg.seq_len, cfg.lanes, start_step=step % max(1, n_bptt_steps)
    )

    t0 = time.time()
    start_step = step
    run_loss = 0.0
    run_ce = 0.0
    run_kl = 0.0
    run_aux = 0.0
    run_n = 0
    best_val_ce = float("inf")

    while step < cfg.steps:
        try:
            x_np, y_np = next(window_iter)
        except StopIteration:
            window_iter = iter_bptt_batches(train_tokens, cfg.seq_len, cfg.lanes)
            h = model.init_state(cfg.lanes, device=dev)
            if teacher is not None and not teacher_is_transformer:
                teacher_h = teacher.init_state(cfg.lanes, device=dev)
            continue

        xb = torch.from_numpy(x_np).to(dev, non_blocking=True)
        yb = torch.from_numpy(y_np).to(dev, non_blocking=True)

        teacher_logits = None
        if teacher is not None:
            with torch.no_grad():
                if teacher_is_transformer:
                    with _bf16_autocast(teacher_bf16):
                        teacher_logits = teacher(xb)
                else:
                    tl, teacher_h, _ = teacher(xb, teacher_h)
                    teacher_h = teacher_h.detach()
                    teacher_logits = tl.detach()

        if qat_schedule is not None:
            new_flags = sched_qat_flags_at(step, qat_schedule)
            if new_flags != qat_state:
                if new_flags[0] and not qat_state[0]:
                    model.calibrate_ternary_scales(cfg.ternary_calib_delta)
                model.set_qat(*new_flags)
                qat_state = new_flags
                print(
                    f"[qat] step {step}: flip flags(weights,acts)={new_flags} "
                    f"(Hard phase begins; ternary TWN-calibrated)",
                    flush=True,
                )
            lr = sched_lr_at(step, qat_schedule)
            distill_w = sched_distill_weight_at(step, qat_schedule)
        else:
            lr = lr_at(step, cfg)
            distill_w = cfg.distill_weight

        set_optimizer_lr(opt, lr)
        opt.zero_grad(set_to_none=True)

        logits, new_h, aux = model(xb, h)
        ce = cross_entropy(logits, yb)
        loss = ce
        kl_val = 0.0
        if teacher_logits is not None and distill_w > 0.0:
            kl = distill_loss(logits, teacher_logits, cfg.distill_temperature)
            loss = loss + distill_w * kl
            kl_val = float(kl.detach().item())
        if cfg.aux_weight > 0.0:
            loss = loss + cfg.aux_weight * aux

        loss.backward()
        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if ema is not None:
            ema.update(model)

        h = new_h.detach()

        run_loss += float(loss.detach().item())
        run_ce += float(ce.detach().item())
        run_kl += kl_val
        run_aux += float(aux.detach().item())
        run_n += 1
        step += 1

        if step % cfg.log_every == 0 or step == cfg.steps:
            dt = max(1e-6, time.time() - t0)
            done = step - start_step
            sps = done / dt
            tps = sps * cfg.lanes * cfg.seq_len
            print(
                f"step {step:6d}  loss {run_loss / run_n:.4f}  ce {run_ce / run_n:.4f}  "
                f"kl {run_kl / run_n:.4f}  aux {run_aux / run_n:.4f}  "
                f"lr {lr:.2e}  {sps:.2f} steps/s  {tps:,.0f} tok/s",
                flush=True,
            )
            run_loss = run_ce = run_kl = run_aux = 0.0
            run_n = 0

        if step % cfg.eval_every == 0 or step == cfg.steps:
            ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with ctx:
                bpb, val_ce = eval_bits_per_raw_byte(
                    model,
                    val_tokens,
                    byte_lens,
                    cfg.seq_len,
                    cfg.lanes,
                    cfg.eval_batches,
                    device=dev,
                )
                print(
                    f"[eval] step {step:6d}  val_ce {val_ce:.4f} nats  "
                    f"bits/raw-byte {bpb:.4f}",
                    flush=True,
                )
                if bpe is not None and cfg.sample_prompts:
                    for pi, p in enumerate(cfg.sample_prompts):
                        txt = sample_prompt(
                            model,
                            bpe,
                            p,
                            max_new_tokens=cfg.sample_max_tokens,
                            temperature=cfg.sample_temperature,
                            top_k=cfg.sample_top_k,
                            seed=cfg.seed + pi,
                            device=dev,
                        )
                        print(f"[sample] {txt!r}", flush=True)
                if val_ce < best_val_ce:
                    best_val_ce = val_ce
                    save_checkpoint(
                        model,
                        Path(cfg.ckpt_dir) / "best",
                        step,
                        meta={"val_ce": val_ce, "bits_per_raw_byte": bpb, "lr": lr},
                    )

        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            save_checkpoint(
                model,
                cfg.ckpt_dir,
                step,
                meta={"lr": lr},
                optimizer=opt,
                ema=ema,
                qat_state=qat_state,
            )
            print(f"[ckpt] wrote {cfg.ckpt_dir} @ step {step}", flush=True)

    return model


# Convenience alias matching gbtrain.train.train
train = train_student


# --- teacher training loop (causal Transformer, BF16 + torch.compile) ------
def train_teacher(
    model: TransformerTeacher,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    byte_lens: np.ndarray,
    cfg: TrainConfig,
    bpe=None,
    resume_dir: str | Path | None = None,
) -> TransformerTeacher:
    """Train a ``TransformerTeacher`` with causal window batching and BF16 autocast."""
    seed_everything(cfg.seed)
    dev = resolve_device(cfg.device)
    model = model.to(dev)
    amp_bf16 = cfg.use_bf16 and cuda_bf16_supported(dev)

    opt = build_adamw(model, lr=cfg.lr_peak, weight_decay=cfg.weight_decay, device=dev)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    step = 0
    if resume_dir is not None:
        rdir = Path(resume_dir)
        tensors = load_safetensors_torch(rdir / "weights.safetensors", device=dev)
        model.load_state_dict(tensors, strict=True)
        tstate_path = rdir / "trainer_state.pt"
        if tstate_path.exists():
            tstate = torch.load(tstate_path, map_location="cpu", weights_only=False)
            step = int(tstate.get("step", 0))
            if tstate.get("optimizer") is not None:
                opt.load_state_dict(tstate["optimizer"])
            if ema is not None and tstate.get("ema") is not None:
                ema.load_state_dict(tstate["ema"], device=dev)
        else:
            cfg_json = rdir / "config.json"
            if cfg_json.exists():
                step = int(json.loads(cfg_json.read_text()).get("step", 0))
        print(f"[resume] loaded teacher state from {rdir} at step {step}", flush=True)

    run_model: nn.Module = model
    if cfg.use_compile and dev.type == "cuda":
        run_model = torch.compile(model)
    run_model.train()

    accum = max(1, int(cfg.grad_accum_steps))
    batch_iter = iter_causal_batches(
        train_tokens,
        cfg.seq_len,
        cfg.lanes,
        seed=cfg.seed,
        start_step=step * accum,
    )

    t0 = time.time()
    start_step = step
    run_loss = 0.0
    run_n = 0
    best_val_ce = float("inf")

    while step < cfg.steps:
        lr = lr_at(step, cfg)
        set_optimizer_lr(opt, lr)
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(accum):
            x_np, y_np = next(batch_iter)
            xb = torch.from_numpy(x_np).to(dev, non_blocking=True)
            yb = torch.from_numpy(y_np).to(dev, non_blocking=True)
            with _bf16_autocast(amp_bf16):
                logits = run_model(xb)
                loss = cross_entropy(logits, yb) / accum
            loss.backward()
            step_loss += float(loss.detach().item())

        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if ema is not None:
            ema.update(model)

        run_loss += step_loss
        run_n += 1
        step += 1

        if step % cfg.log_every == 0 or step == cfg.steps:
            dt = max(1e-6, time.time() - t0)
            done = step - start_step
            sps = done / dt
            tps = sps * cfg.lanes * accum * cfg.seq_len
            print(
                f"step {step:6d}  loss {run_loss / run_n:.4f}  lr {lr:.2e}  "
                f"{sps:.2f} steps/s  {tps:,.0f} tok/s",
                flush=True,
            )
            run_loss = 0.0
            run_n = 0

        if step % cfg.eval_every == 0 or step == cfg.steps:
            ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with ctx:
                bpb, val_ce = eval_teacher_bits_per_raw_byte(
                    model,
                    val_tokens,
                    byte_lens,
                    cfg.seq_len,
                    cfg.lanes,
                    cfg.eval_batches,
                    device=dev,
                    use_bf16=amp_bf16,
                )
                print(
                    f"[eval] step {step:6d}  val_ce {val_ce:.4f} nats  "
                    f"bits/raw-byte {bpb:.4f}",
                    flush=True,
                )
                if bpe is not None and cfg.sample_prompts:
                    for pi, p in enumerate(cfg.sample_prompts):
                        txt = sample_prompt(
                            model,
                            bpe,
                            p,
                            max_new_tokens=cfg.sample_max_tokens,
                            temperature=cfg.sample_temperature,
                            top_k=cfg.sample_top_k,
                            seed=cfg.seed + pi,
                            device=dev,
                            use_bf16=amp_bf16,
                        )
                        print(f"[sample] {txt!r}", flush=True)
                if val_ce < best_val_ce:
                    best_val_ce = val_ce
                    save_checkpoint(
                        model,
                        Path(cfg.ckpt_dir) / "best",
                        step,
                        meta={"val_ce": val_ce, "bits_per_raw_byte": bpb, "lr": lr},
                    )

        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            save_checkpoint(
                model,
                cfg.ckpt_dir,
                step,
                meta={"lr": lr},
                optimizer=opt,
                ema=ema,
            )
            print(f"[ckpt] wrote {cfg.ckpt_dir} @ step {step}", flush=True)

    return model
