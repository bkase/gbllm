"""Cure the Champion's cold-start defect, export it hardened, and bridge it for Rust.

Champion = ``HybridModel(b5_split128, n_experts=27)`` (5 blocks, extended-decay state,
binary-key Hopfield SRAM ring of 128 slots written after block 2, read after blocks 2 and 4).
Its 12k-step training used truncated BPTT that carried state and never reset it, so from a
zero state its first ~32 tokens were poor (fresh_ce 2.100, pos 0-31 3.690).

Step 1 (cure): 4,000 Hard-QAT fine-tuning steps from the 12k checkpoint, distilled from
``teacher_scifi_tx640``. At the start of EVERY step each of the 64 BPTT lanes is
independently reset to the zero state with p=0.15 (recurrent ``h``, Hopfield ``k_buf``,
``v_buf`` and ``valid_len``). Full carried + fresh eval every 500 steps; the kept checkpoint
minimises ``0.5*val_ce + 0.5*fresh_ce`` among evals with ``val_ce <= 1.82``.

Step 2 (export): ``gbllm_student_hardened.v1`` + a ``"hopfield"`` section, reloaded into a
fresh ``HybridModel`` to verify round-trip parity, then bridged with
``gbtrain.bridge.bridge_hardened_export``. Python reference logits and sampled outputs for the
DMG prompts go to ``runs/champion_cured_report.{md,json}``.

Usage (repo root, holds /tmp/gbllm_gpu.lock for the whole run):
  PYTHONPATH=training:experiments/vsa-memory python experiments/vsa-memory/cure_and_export_champion.py
  ... --smoke                  # 20 steps, 4 eval batches, scratch outputs (pipeline check)
  ... --from-ckpt PATH         # skip training: export/bridge/report a saved cured checkpoint
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path, PosixPath

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "training"))

import bench_eval as be  # noqa: E402
from gbtrain.bridge import bridge_hardened_export  # noqa: E402
from gbtrain_torch._safetensors import load_safetensors_numpy, save_safetensors  # noqa: E402
from gbtrain_torch.data import iter_bptt_batches  # noqa: E402
from gbtrain_torch.export import export_hardened  # noqa: E402
from gbtrain_torch.model import TernaryLinear, ternarize_hard_i32  # noqa: E402
from gbtrain_torch.train import build_adamw, distill_loss, seed_everything  # noqa: E402
from hopfield_mem import build_exp_lut  # noqa: E402
from hybrids import HybridModel, HybridState  # noqa: E402
from run_hybrids import PRESETS  # noqa: E402
from vsa_state import EXT_DECAY_RATES  # noqa: E402

RUNS = HERE / "runs"
START_CKPT = RUNS / "hybrid_b5_split128_n_experts-27_s0_12000_ckpt.pt"
EXPORT_DIR = be.ART / "student_scifi_champion_b5_split128_e27"
BRIDGE_DIR = Path("/tmp/gbllm-champion-b5-e27/ckpt")
REPORT_STEM = RUNS / "champion_cured_report"
DESIGN = replace(PRESETS["b5_split128"], n_experts=27)

# Pre-cure numbers of the 12k checkpoint (hybrid_b5_split128_n_experts-27_s0_12000.json /
# wave3b_coldstart.json) and the production flagship, for before/after tables.
BEFORE_REF = {"val_ce": 1.8118355304002762, "fresh_ce": 2.1001365097006786, "pos_0_31": 3.690055795945227,
              "rec16": 2.950831951155742, "rec64": 3.3661377008111626}
FLAGSHIP_FRESH_CE = 1.9807405604224186
TARGETS = {"val_ce": 1.81, "rec16": 3.05, "rec64": 3.45, "fresh_ce": 1.90, "pos_0_31": 2.45}
VAL_CE_GATE = 1.82

FINE_BUCKETS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256))
DMG_PROMPTS = ("Deep in the forest", "The ancient dragon", "The wizard cast", "The robot opened",
               "A spaceship landed", "Dr. Kai found a glowing blue crystal on Mars. When")
ENTITY_PROMPTS = ("Captain Zara piloted the starship Nova toward Mars. Suddenly, Captain",
                  "Dr. Kai hid the blue crystal inside the vault. Later, Dr.",
                  "Commander Rex ordered unit Seven to open the airlock. Unit")
REF_NEW_TOKENS = 24


# --- model I/O ----------------------------------------------------------------
def load_start(dev) -> HybridModel:
    ck = torch.load(START_CKPT, map_location="cpu", weights_only=False)
    if ck["cfg_meta"]["design"] != asdict(DESIGN):
        raise ValueError(f"checkpoint design {ck['cfg_meta']['design']} != {asdict(DESIGN)}")
    m = HybridModel(DESIGN)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.set_qat(True, True)  # trained scales/thresholds are kept: no re-calibration
    return m.to(dev)


def load_cured(path: Path, dev) -> HybridModel:
    # The original cured checkpoint includes a Path in its training metadata.
    with torch.serialization.safe_globals([PosixPath]):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["cfg_meta"]["design"] != asdict(DESIGN):
        raise ValueError("source checkpoint does not match the Champion design")
    m = HybridModel(DESIGN)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.set_qat(True, True)
    return m.to(dev)


def reset_lanes(state: HybridState, mask: torch.Tensor) -> HybridState:
    """Zero the recurrent state and empty the Hopfield ring of every lane where ``mask``."""
    keep = (~mask).float()
    k_buf, v_buf, valid = state.cache
    return HybridState(
        state.h * keep[:, None],
        (k_buf * keep[:, None, None], v_buf * keep[:, None, None], valid * (~mask).long()),
        state.copy,
    )


def lr_at(step: int, steps: int, peak: float, floor: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, steps - warmup)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * min(1.0, frac)))


# --- evaluation -----------------------------------------------------------------
def summarize_lm(lm: dict) -> dict:
    return {"val_ce": lm["val_ce"], "bpb": lm["bpb"], "fresh_ce": lm["fresh_ce"], "fresh_bpb": lm["fresh_bpb"],
            "pos_0_31": lm["pos_ce"]["0_31"], "pos_ce": lm["pos_ce"], "rec16": lm["recall_ce_16_63"],
            "rec64": lm["recall_ce_64_255"], "rare_first_ce": lm["rare_first_ce"],
            "recall_count": lm["recall_count"]}


@torch.no_grad()
def fine_pos_ce(model, dev, max_batches: int, seq_len=256, lanes=64) -> dict:
    """Zero-state CE by fine position bucket on the bench_eval fresh windows."""
    model.eval()
    tot = torch.zeros(seq_len, dtype=torch.float64, device=dev)
    n = 0
    for i, (x, y) in enumerate(iter_bptt_batches(be.load_dataset().val, seq_len, lanes)):
        if i >= max_batches:
            break
        xb, yb = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        lg, _, _ = model(xb, model.init_state(lanes, dev))
        nats = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="none")
        tot += nats.view(lanes, seq_len).sum(0).double()
        n += lanes
    p = (tot / n).cpu()
    return {"mean": float(p.mean()), **{f"{a}_{b - 1}": float(p[a:b].mean()) for a, b in FINE_BUCKETS}}


@torch.no_grad()
def max_logit_diff(a, b, dev, batches=2, seq_len=256, lanes=64) -> float:
    """Max |logit| difference over carried windows (both models from the zero state)."""
    a.eval()
    b.eval()
    sa, sb = a.init_state(lanes, dev), b.init_state(lanes, dev)
    worst = 0.0
    for i, (x, _) in enumerate(iter_bptt_batches(be.load_dataset().val, seq_len, lanes)):
        if i >= batches:
            break
        xb = torch.from_numpy(x).to(dev)
        la, sa, _ = a(xb, sa)
        lb, sb, _ = b(xb, sb)
        delta = float((la - lb).abs().max())
        if not math.isfinite(delta):
            raise RuntimeError(f"nonfinite export logit difference at batch {i}")
        worst = max(worst, delta)
    return worst


@torch.no_grad()
def sample(model, prompt: str, new_tokens: int, seed: int, dev, greedy=False, top_k=be.GEN_TOP_K,
           temperature=be.GEN_TEMPERATURE) -> dict:
    """Zero-state prefill + T=1 decoding; same RNG protocol as ``bench_eval.generate``."""
    model.eval()
    bpe = be.load_bpe()
    ids = bpe.encode(prompt) or [ord(" ")]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    logits, state, _ = model(torch.tensor([ids], dtype=torch.long, device=dev), model.init_state(1, dev))
    prompt_logits = logits[0, -1].float().cpu()
    new_ids = []
    for k in range(new_tokens):
        lv = logits[0, -1].float().cpu()
        if greedy:
            nxt = int(lv.argmax())
        else:
            vals, idxs = torch.topk(lv / float(temperature), top_k)
            nxt = int(idxs[int(torch.multinomial(F.softmax(vals, dim=-1), 1, generator=gen).item())])
        new_ids.append(nxt)
        if k + 1 < new_tokens:
            logits, state, _ = model(torch.tensor([[nxt]], dtype=torch.long, device=dev), state)
    return {"prompt": prompt, "prompt_ids": ids, "new_ids": new_ids, "text": bpe.decode(new_ids),
            "prompt_logits": prompt_logits}


_WORDS: set[str] | None = None


def corpus_words() -> set[str]:
    """Word set of the first 2M training tokens (garble detector vocabulary)."""
    global _WORDS
    if _WORDS is None:
        bpe = be.load_bpe()
        tr = np.asarray(be.load_dataset().train[:2_000_000], dtype=np.int64).tolist()
        _WORDS = set(re.findall(r"[a-z']+", bpe.decode(tr).lower()))
    return _WORDS


def oov_rate(text: str) -> tuple[float, list[str]]:
    ws = re.findall(r"[a-z']+", text.lower())
    bad = [w for w in ws if w not in corpus_words()]
    return len(bad) / max(1, len(ws)), bad


def story_suite(model, dev) -> list[dict]:
    """Zero-state 64-token generations on the 8 bench prompts + 3 entity prompts."""
    out = []
    for i, p in enumerate(list(be.GEN_PROMPTS) + list(ENTITY_PROMPTS)):
        g = sample(model, p, be.GEN_MAX_NEW, be.GEN_SEED + i, dev)
        # first 16 tokens are where the cold-start garble lived
        rate, bad = oov_rate(g["text"])
        head_rate, head_bad = oov_rate(be.load_bpe().decode(g["new_ids"][:16]))
        out.append({"prompt": p, "continuation": g["text"], "oov_rate": rate, "oov_words": bad,
                    "head16_oov_rate": head_rate, "head16_oov_words": head_bad})
    return out


# --- hardened export ------------------------------------------------------------
def tern_i8(lin) -> np.ndarray:
    return ternarize_hard_i32(lin.weight.detach(), lin.threshold.detach()).to(torch.int8).cpu().numpy()


def scale_u16(lin: TernaryLinear) -> np.ndarray:
    raw = torch.clamp(torch.round(lin.scale.detach().float() * 256.0), 0.0, 65535.0)
    return raw.to(torch.int32).cpu().numpy().astype(np.uint16)


def read_heads(model: HybridModel):
    """``[(r_idx, after_block, HopfieldReadHead)]``: writer's own head first, then the shared reader."""
    d = model.design
    return [(0, d.first_read, model.writer.read), (1, d.second_read, model.readers[str(d.second_read)].read)]


@torch.no_grad()
def export_champion(model: HybridModel, out_dir: Path, meta: dict) -> dict:
    model = model.cpu()
    export_hardened(model, out_dir, meta)  # embedding, state block, routers, experts (GBModel part)
    tensors = load_safetensors_numpy(out_dir / "hardened.safetensors")
    hc = model.hcfg
    w = model.writer
    tensors["hopfield.writer.w_k.w_tern"] = tern_i8(w.W_k)
    tensors["hopfield.writer.w_v.w_tern"] = tern_i8(w.W_v)
    tensors["hopfield.writer.w_v.scale_raw"] = scale_u16(w.W_v)
    readers = []
    for r, blk, head in read_heads(model):
        m_int, rb_int = head.int_tables()
        if (rb_int[model.design.n_recency_heads:] != 0).any():
            raise AssertionError("content-head recency rows must be exact zeros")
        base = f"hopfield.readers.{r}"
        tensors[f"{base}.w_q.w_tern"] = tern_i8(head.W_q)
        tensors[f"{base}.w_o.w_tern"] = tern_i8(head.W_o)
        tensors[f"{base}.w_o.scale_raw"] = scale_u16(head.W_o)
        tensors[f"{base}.recency_bias_i8"] = rb_int.astype(np.int8)
        readers.append({"after_block": blk, "w_q": f"{base}.w_q", "w_o": f"{base}.w_o",
                        "score_mult_u8": [int(v) for v in m_int],
                        "recency_bias_i8": f"{base}.recency_bias_i8",
                        "n_recency_heads": model.design.n_recency_heads,
                        "source": "writer.read" if r == 0 else f"readers.{blk}.read"})
    save_safetensors(out_dir / "hardened.safetensors", tensors)

    man = json.loads((out_dir / "manifest.json").read_text())
    man["decay_raws"] = [int(r * 256) for r in EXT_DECAY_RATES]
    man["topology"]["state_kind"] = "linear_state_extended_decay"
    man["hopfield"] = {
        "cache_len": hc.cache_len, "key_bits": hc.key_bits, "val_dim": hc.val_dim, "n_heads": hc.n_heads,
        "lut_units": hc.lut_units, "write_after_block": model.design.first_read,
        "read_after_blocks": [blk for _, blk, _ in read_heads(model)],
        "exp_lut_u8": build_exp_lut(hc.lut_units).astype(int).tolist(),
        "writer": {"w_k": "hopfield.writer.w_k", "w_v": "hopfield.writer.w_v"},
        "readers": readers,
        "retrieval": hc.retrieval, "include_self": hc.include_self,
        "semantics": (
            "After FFN block `write_after_block`: normed = rms_norm_clip(x); q_i = Int8(normed). "
            "key bit k_r = (sum_i W_k[r,i]*q_i >= 0); v_r = clamp(round_half_even(sum_i W_v[r,i]*q_i * "
            "w_v_scale_raw[r] / 256), -127, 127); the (k, v) slot is written to the ring FIRST (include_self), "
            "then reader 0 reads; reader 1 (after block 4) reads the same ring, query from its own residual. "
            "Read per head h (d_kh = key_bits/n_heads): s = d_kh - 2*popcount(q_bits ^ k_bits); "
            "z = score_mult_u8[h]*s + recency_bias_i8[h, age] (age 0 = newest); w = exp_lut_u8[min(z_max - z, 255)]; "
            "r = floor((2*sum w*v + den) / (2*den)), den = sum w (r = 0 if den == 0); "
            "x += Int8fq(W_o @ (r * 8/127)) with W_o row scale w_o_scale_raw/256. "
            "Zero state = h 0 and an empty ring (valid_len 0)."
        ),
    }
    man.setdefault("meta", {})["hopfield_tensor_dtypes"] = {
        "w_tern": "int8 {-1,0,1}", "scale_raw": "uint16 Q8.8", "recency_bias_i8": "int8 LUT units"}
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2))
    tmp.replace(out_dir / "manifest.json")
    return {k: list(v.shape) for k, v in tensors.items() if k.startswith("hopfield")}


@torch.no_grad()
def load_champion_export(out_dir: Path, dev) -> HybridModel:
    """Rebuild a ``HybridModel`` from ``hardened.safetensors`` only (deployed integer tables)."""
    man = json.loads((out_dir / "manifest.json").read_text())
    if man["decay_raws"] != [int(r * 256) for r in EXT_DECAY_RATES]:
        raise ValueError("decay mismatch")
    raw = load_safetensors_numpy(out_dir / "hardened.safetensors")
    t = {k: torch.from_numpy(np.asarray(v).astype(np.float32)) for k, v in raw.items()}
    m = HybridModel(DESIGN)
    m.embedding.copy_(t["embedding"].float())

    def put(lin, prefix, scaled=True):
        lin.weight.copy_(t[f"{prefix}.w_tern"].float())
        lin.threshold.zero_()
        if scaled:
            lin.scale.copy_(t[f"{prefix}.scale_raw"].float() / 256.0)

    put(m.state_block.state_in, "state_block.state_in")
    put(m.state_block.state_out, "state_block.state_out")
    for b, blk in enumerate(m.blocks):
        blk.router.weight.copy_(t[f"blocks.{b}.router.w_tern"].float())
        blk.router.threshold.zero_()
        for e, ex in enumerate(blk.experts):
            put(ex.up, f"blocks.{b}.experts.{e}.up")
            put(ex.down, f"blocks.{b}.experts.{e}.down")
    put(m.writer.W_k, "hopfield.writer.w_k", scaled=False)  # sign only: scale never enters the key bit
    put(m.writer.W_v, "hopfield.writer.w_v")
    hc = m.hcfg
    for (r, blk, head), rd in zip(read_heads(m), man["hopfield"]["readers"]):
        assert rd["after_block"] == blk
        put(head.W_q, f"hopfield.readers.{r}.w_q", scaled=False)
        put(head.W_o, f"hopfield.readers.{r}.w_o")
        mult = torch.tensor(rd["score_mult_u8"], dtype=torch.float64)
        # beta s.t. round(beta*U/d_kh) == mult (a zero multiplier maps to a tiny beta)
        beta = torch.where(mult > 0, mult, torch.full_like(mult, 0.1)) * hc.d_kh / hc.lut_units
        head.log_beta.copy_(torch.log(beta).float())
        rb = t[f"hopfield.readers.{r}.recency_bias_i8"].float() / hc.lut_units
        n_rec = m.design.n_recency_heads
        if (rb[n_rec:] != 0).any():
            raise ValueError("content-head recency rows must be zero")
        head.parametrizations.recency_bias.original.copy_(rb[:n_rec])
        got_m, got_rb = head.int_tables()
        assert got_m.tolist() == rd["score_mult_u8"], (got_m, rd["score_mult_u8"])
        assert (got_rb == raw[f"hopfield.readers.{r}.recency_bias_i8"].astype(np.int64)).all()
    m.set_qat(True, True)
    return m.to(dev).eval()


# --- main -----------------------------------------------------------------------
def contextual_targets(teacher, tokens, previous, reset):
    """Give carried lanes the last cache-length of context, respecting lane resets."""
    if previous is None:
        return teacher(tokens)
    # Group by context length so fresh lanes see neither padding nor prior text.
    groups = []
    for mask, prefix in ((reset, False), (~reset, True)):
        indices = mask.nonzero(as_tuple=True)[0].to(tokens.device)
        if not indices.numel():
            continue
        ids = tokens.index_select(0, indices)
        if prefix:
            ids = torch.cat((previous.index_select(0, indices), ids), dim=1)
        groups.append((indices, teacher(ids)[:, -tokens.size(1):]))
    targets = groups[0][1].new_empty((*tokens.shape, groups[0][1].size(-1)))
    for indices, logits in groups:
        targets.index_copy_(0, indices, logits)
    return targets


def recall_loss(nats, inputs, targets, content):
    """Extra CE per batch/token position, using only within-window repeats.

    The closest previous occurrence determines distance. Give mid-range
    repeats a quarter of the additional weight of distant repeats.
    """
    window = torch.cat((inputs[:, :1], targets), dim=1)
    distance = be._last_occurrence_distance(window)[:, 1:]
    far = (distance >= 64) & (distance <= 255)
    mid = (distance >= 16) & (distance < 64)
    return (nats * content[targets] * (far.float() + 0.25 * mid.float())).mean()


def train(model, dev, a, log, *, teacher_dir=be.TEACHER_DIR, start_window=0,
          teacher_context=0, on_best=None, recall_weight=0.0) -> tuple[dict, list, list]:
    if not math.isfinite(recall_weight) or recall_weight < 0:
        raise ValueError("recall weight must be finite and nonnegative")
    teacher = be.load_teacher(dev, source=teacher_dir)
    if not 0 <= teacher_context <= a.seq_len or teacher_context + a.seq_len > teacher.cfg.max_seq_len:
        raise ValueError("teacher context exceeds the previous window or context capacity")
    previous = None
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    opt = build_adamw(model, lr=a.lr_peak, weight_decay=a.weight_decay, device=dev)
    lanes, seq_len = a.lanes, a.seq_len
    train_tokens = be.load_dataset().train
    if recall_weight:
        # The evaluation mask uses validation frequencies. Keep these out of training.
        counts = np.bincount(train_tokens, minlength=teacher.cfg.vocab)
        content = torch.from_numpy(be.content_mask(counts / counts.sum())).to(dev)
    it = iter_bptt_batches(train_tokens, seq_len, lanes, start_step=start_window)
    state = model.init_state(lanes, dev)
    gen = torch.Generator(device="cpu").manual_seed(a.seed + 1)
    curve, train_log = [], []
    best = {"score": float("inf"), "step": None, "sd": None, "gated": False}

    def evaluate(step):
        t0 = time.time()
        lm = summarize_lm(be.eval_lm(model, max_batches=a.eval_batches, device=dev))
        gated = lm["val_ce"] <= VAL_CE_GATE
        score = 0.5 * lm["val_ce"] + 0.5 * lm["fresh_ce"]
        if recall_weight:
            # Allow at most 0.005 nats mean LM drift for better distant recall.
            if curve:
                baseline = curve[0]
                gated &= (lm["rec64"] < baseline["rec64"]
                          and score <= (baseline["val_ce"] + baseline["fresh_ce"]) / 2 + 0.005)
            score += 0.06 * lm["rec64"] + 0.03 * lm["rec16"]
        rec = {"step": step, **lm, "score": score, "eval_s": time.time() - t0}
        curve.append(rec)
        if not math.isfinite(score):
            raise RuntimeError(f"nonfinite validation score at step {step}")
        # Gated candidates always beat ungated ones. Among equals lowest score wins.
        if step > 0 and ((gated, -score) > (best["gated"], -best["score"])):
            best.update(score=score, step=step, gated=gated,
                        sd={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if on_best is not None and gated and score < curve[0]["score"]:
                on_best(step, best["sd"])
        log(f"[eval@{step}] val_ce {lm['val_ce']:.4f} fresh {lm['fresh_ce']:.4f} pos0-31 {lm['pos_0_31']:.3f} "
            f"rec16 {lm['rec16']:.3f} rec64 {lm['rec64']:.3f} score {score:.4f} "
            f"{'*BEST*' if gated and step and best['step'] == step else ''} ({rec['eval_s']:.0f}s)")
        model.train()

    model.train()
    evaluate(0)
    acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "aux": 0.0, "n": 0, "resets": 0}
    t_seg, train_s, step = time.time(), 0.0, 0
    while step < a.steps:
        try:
            x_np, y_np = next(it)
        except StopIteration:
            it = iter_bptt_batches(train_tokens, seq_len, lanes)
            state = model.init_state(lanes, dev)
            previous = None
            continue
        mask = torch.rand(lanes, generator=gen) < a.reset_prob
        state = reset_lanes(state, mask.to(dev))
        lr = lr_at(step, a.steps, a.lr_peak, a.lr_floor, a.warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb = torch.from_numpy(x_np).to(dev, non_blocking=True)
        yb = torch.from_numpy(y_np).to(dev, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            t_logits = contextual_targets(teacher, xb, previous, mask)
            if teacher_context:
                previous = xb[:, -teacher_context:]
        opt.zero_grad(set_to_none=True)
        logits, new_state, aux = model(xb, state)
        nats = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1),
                               reduction="none").view_as(yb)
        ce = nats.mean()
        kl = distill_loss(logits, t_logits, a.distill_t)
        loss = ce + a.distill_weight * kl + a.aux_weight * aux
        if recall_weight:
            recall = recall_loss(nats, xb, yb, content)
            loss = loss + recall_weight * recall
            acc["recall"] = acc.get("recall", 0.0) + recall.detach()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        state = be.detach_state(new_state)
        step += 1
        for k, v in (("loss", loss), ("ce", ce), ("kl", kl), ("aux", aux)):
            acc[k] += v.detach()
        acc["n"] += 1
        acc["resets"] += int(mask.sum())
        if step % 50 == 0 or step == a.steps:
            n = acc.pop("n")
            resets = acc.pop("resets")
            rec = {"step": step, "lr": lr, **{k: float(v) / n for k, v in acc.items()},
                   "reset_frac": resets / (n * lanes)}
            if not math.isfinite(rec["loss"]):
                raise RuntimeError(f"non-finite loss by step {step}")
            train_log.append(rec)
            el = train_s + time.time() - t_seg
            log(f"step {step} loss {rec['loss']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.4f} aux {rec['aux']:.4f} "
                f"lr {lr:.2e} resets {rec['reset_frac']:.3f} {step / el:.2f} it/s")
            acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "aux": 0.0, "n": 0, "resets": 0}
        if step % a.eval_every == 0 or step == a.steps:
            train_s += time.time() - t_seg
            evaluate(step)
            t_seg = time.time()
    train_s += time.time() - t_seg
    best["train_seconds"] = train_s
    best["steps_per_s"] = a.steps / max(train_s, 1e-6)
    return best, curve, train_log


def reference_outputs(model, dev) -> list[dict]:
    refs = []
    for p in DMG_PROMPTS:
        s = sample(model, p, REF_NEW_TOKENS, be.GEN_SEED, dev)
        g = sample(model, p, REF_NEW_TOKENS, be.GEN_SEED, dev, greedy=True)
        lg = s["prompt_logits"]
        top = torch.topk(lg, 8)
        refs.append({
            "prompt": p, "prompt_ids": s["prompt_ids"],
            "prompt_last_logits_top8": [{"id": int(i), "logit": float(v), "tok": be.load_bpe().decode([int(i)])}
                                        for v, i in zip(top.values, top.indices)],
            "prompt_last_logits": [float(v) for v in lg],
            "prompt_last_logits_sha256": __import__("hashlib").sha256(lg.numpy().astype("<f4").tobytes()).hexdigest(),
            "sampled": {"top_k": be.GEN_TOP_K, "temperature": be.GEN_TEMPERATURE, "seed": f"0x{be.GEN_SEED:X}",
                        "ids": s["new_ids"], "text": s["text"]},
            "greedy": {"ids": g["new_ids"], "text": g["text"]},
        })
    return refs


def write_report(rep: dict, stem: Path) -> None:
    be.write_json(stem.with_suffix(".json"), rep)
    b, f = rep["before"], rep["after"]
    L = ["# Champion E=27 (b5_split128): cold-start cure + hardened export", "",
         f"Generated by `experiments/vsa-memory/cure_and_export_champion.py` ({rep['finished']}).", "",
         "## Cure recipe", "",
         f"- Start: `{rep['start_ckpt']}` (Hard QAT ON, scales/thresholds kept, no recalibration).",
         f"- {rep['hparams']['steps']} Hard-QAT steps, {rep['hparams']['lanes']} lanes x {rep['hparams']['seq_len']} "
         f"tokens, AdamW fused (wd {rep['hparams']['weight_decay']}), LR {rep['hparams']['lr_peak']:.1e} -> "
         f"{rep['hparams']['lr_floor']:.1e} cosine with {rep['hparams']['warmup']}-step linear warmup, clip "
         f"{rep['hparams']['grad_clip']}, distill w={rep['hparams']['distill_weight']} T={rep['hparams']['distill_t']} "
         f"from teacher_scifi_tx640, aux w={rep['hparams']['aux_weight']}.",
         f"- **Stochastic state resets:** every step, each lane independently reset with p={rep['hparams']['reset_prob']} "
         f"(h, k_buf, v_buf, valid_len -> 0). Observed reset fraction {rep['observed_reset_frac']:.4f}.",
         f"- Selection: lowest 0.5*val_ce + 0.5*fresh_ce among evals with val_ce <= {VAL_CE_GATE}; kept step "
         f"**{rep['best_step']}**. Train time {rep['train_seconds'] / 60:.1f} min ({rep['steps_per_s']:.2f} it/s).", "",
         "## Before vs after (40 val windows, Hard QAT)", "",
         "| metric | before (12k ckpt) | after (cured) | target | pass |", "|---|---:|---:|---:|:---:|"]
    for k, lab in (("val_ce", "carried val_ce"), ("fresh_ce", "zero-state fresh_ce"), ("pos_0_31", "fresh pos 0-31"),
                   ("rec16", "recall 16-63"), ("rec64", "recall 64-255")):
        L.append(f"| {lab} | {b[k]:.4f} | **{f[k]:.4f}** | <= {TARGETS[k]} | {'yes' if f[k] <= TARGETS[k] else 'NO'} |")
    L += [f"| bpb | {b['bpb']:.4f} | {f['bpb']:.4f} | | |",
          f"| fresh bpb | {b['fresh_bpb']:.4f} | {f['fresh_bpb']:.4f} | | |",
          f"| rare first-occurrence CE | {b['rare_first_ce']:.3f} | {f['rare_first_ce']:.3f} | | |", "",
          f"Flagship (production E=27) zero-state fresh_ce for reference: {FLAGSHIP_FRESH_CE:.4f}.", "",
          "### Zero-state CE by position", "", "| model | mean | " + " | ".join(
              f"{a}-{bb - 1}" for a, bb in FINE_BUCKETS) + " |", "|---|" + "---:|" * (len(FINE_BUCKETS) + 1)]
    for lab, d in (("before", rep["fine_pos_before"]), ("after", rep["fine_pos_after"])):
        L.append(f"| {lab} | {d['mean']:.3f} | " + " | ".join(f"{d[f'{a}_{bb - 1}']:.3f}" for a, bb in FINE_BUCKETS) + " |")
    L += ["", "### Eval curve", "", "| step | val_ce | fresh_ce | pos0-31 | rec16 | rec64 | score |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for c in rep["curve"]:
        mark = " **(kept)**" if c["step"] == rep["best_step"] else ""
        L.append(f"| {c['step']}{mark} | {c['val_ce']:.4f} | {c['fresh_ce']:.4f} | {c['pos_0_31']:.3f} | "
                 f"{c['rec16']:.3f} | {c['rec64']:.3f} | {c['score']:.4f} |")
    px = rep["export_parity"]
    L += ["", "## Hardened export", "",
          f"- Dir: `{rep['export_dir']}` (`hardened.safetensors` + `manifest.json`, format gbllm_student_hardened.v1, "
          f"decay_raws {rep['decay_raws']}, `hopfield` section).",
          f"- Round-trip (reload from safetensors into a fresh HybridModel, Hard QAT): val_ce {px['val_ce']:.6f} "
          f"(|d| = {px['dval_ce']:.2e}), fresh_ce {px['fresh_ce']:.6f} (|d| = {px['dfresh_ce']:.2e}), max |dlogit| "
          f"over 2 carried windows = {px['max_logit_diff']:.2e}; reference outputs identical: {px['refs_identical']}.",
          f"- Score multipliers m_h: reader0 {rep['hopfield_tables']['r0_score_mult']}, reader1 "
          f"{rep['hopfield_tables']['r1_score_mult']}; recency rows 2-3 all zero: {rep['hopfield_tables']['rb_content_rows_zero']}.",
          f"- Bridge: `{rep['bridge_dir']}` - {rep['bridge']['n_tensors']} tensors "
          f"({rep['bridge']['n_hopfield_tensors']} Hopfield), sha256 verified: {rep['bridge']['sha_ok']}.", "",
          "## Zero-state 64-token stories (top-k 4, T 0.6, seed 0x5EED+i)", "",
          "`oov` = share of words absent from the first 2M training tokens (garble detector); `head16` is the first 16 tokens.", ""]
    for g0, g1 in zip(rep["stories_before"], rep["stories_after"]):
        L += [f"**{g1['prompt']}**", "",
              f"- before (oov {g0['oov_rate']:.2f}, head16 {g0['head16_oov_rate']:.2f}): _{g0['continuation']!r}_",
              f"- **after** (oov {g1['oov_rate']:.2f}, head16 {g1['head16_oov_rate']:.2f}): _{g1['continuation']!r}_", ""]
    L += ["## Python reference outputs for Python/Rust/DMG parity", "",
          f"Zero state, cured hardened export. Sampled: top-k {be.GEN_TOP_K}, T {be.GEN_TEMPERATURE}, torch CPU "
          f"generator seeded 0x{be.GEN_SEED:X} for every prompt, {REF_NEW_TOKENS} new tokens. Greedy = argmax. Full "
          "1024-entry prompt-final logits are in the JSON (`reference[*].prompt_last_logits`).", ""]
    for r in rep["reference"]:
        top = ", ".join(f"{t['id']}:{t['logit']:.4f}" for t in r["prompt_last_logits_top8"][:5])
        L += [f"**{r['prompt']!r}** ids {r['prompt_ids']}", "",
              f"- last-logit top5 (id:logit): {top}; sha256(f32 le) `{r['prompt_last_logits_sha256'][:16]}...`",
              f"- sampled ids {r['sampled']['ids']}", f"  - text: {r['sampled']['text']!r}",
              f"- greedy ids {r['greedy']['ids']}", f"  - text: {r['greedy']['text']!r}", ""]
    stem.with_suffix(".md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lanes", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr-peak", type=float, default=3.0e-4)
    ap.add_argument("--lr-floor", type=float, default=3.0e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--distill-weight", type=float, default=0.65)
    ap.add_argument("--distill-t", type=float, default=2.0)
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--reset-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-dir", type=Path, default=Path("/tmp/champion_cure_smoke"))
    ap.add_argument("--from-ckpt", type=Path)
    a = ap.parse_args()
    export_dir, bridge_dir, stem = EXPORT_DIR, BRIDGE_DIR, REPORT_STEM
    if a.smoke:
        a.steps, a.eval_every, a.eval_batches = 20, 10, 4
        scratch = a.smoke_dir
        export_dir, bridge_dir, stem = scratch / "export", scratch / "bridge", scratch / "report"
    dev = torch.device("cuda")
    t_wall = time.time()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    with be.gpu_lock(True):
        log(f"lock acquired after {time.time() - t_wall:.0f}s")
        seed_everything(a.seed)
        model = load_start(dev)
        start = summarize_lm(be.eval_lm(model, max_batches=a.eval_batches, device=dev))
        log(f"reloaded start: val_ce {start['val_ce']:.6f} fresh {start['fresh_ce']:.6f} pos0-31 {start['pos_0_31']:.4f}")
        if not a.smoke and abs(start["val_ce"] - BEFORE_REF["val_ce"]) > 1e-4:
            raise RuntimeError(f"reloaded val_ce {start['val_ce']} != {BEFORE_REF['val_ce']}")
        fine_before = fine_pos_ce(model, dev, a.eval_batches)
        stories_before = story_suite(model, dev)
        ckpt_path = export_dir / "cured_train_ckpt.pt"
        if a.from_ckpt is None:
            best, curve, train_log = train(model, dev, a, log)
            if best["sd"] is None:
                raise RuntimeError("no checkpoint selected")
            model.load_state_dict(best["sd"])
            export_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best["sd"], "cfg_meta": {"kind": "HybridModel", "design": asdict(DESIGN),
                                                               "cured_from": str(START_CKPT), "best_step": best["step"],
                                                               "hparams": vars(a) | {"from_ckpt": None}}}, ckpt_path)
            log(f"saved {ckpt_path} (step {best['step']})")
            prev_json = None
        else:
            model = load_cured(a.from_ckpt, dev)
            prev_json = json.loads(stem.with_suffix(".json").read_text())
            best = {"step": prev_json["best_step"], "train_seconds": prev_json["train_seconds"],
                    "steps_per_s": prev_json["steps_per_s"]}
            curve, train_log = prev_json["curve"], prev_json["train_log"]
        model.eval()
        after = summarize_lm(be.eval_lm(model, max_batches=a.eval_batches, device=dev))
        fine_after = fine_pos_ce(model, dev, a.eval_batches)
        stories_after = story_suite(model, dev)
        log(f"cured: val_ce {after['val_ce']:.4f} fresh {after['fresh_ce']:.4f} pos0-31 {after['pos_0_31']:.3f} "
            f"rec16 {after['rec16']:.3f} rec64 {after['rec64']:.3f}")
        refs_train = reference_outputs(model, dev)

        meta = {"name": "student_scifi_champion_b5_split128_e27", "kind": "HybridModel", "design": asdict(DESIGN),
                "cured_from": str(START_CKPT), "best_step": best["step"],
                "metrics": {k: after[k] for k in ("val_ce", "fresh_ce", "pos_0_31", "rec16", "rec64", "bpb")}}
        shapes = export_champion(copy.deepcopy(model), export_dir, meta)
        log(f"exported {export_dir}: hopfield tensors {shapes}")
        reloaded = load_champion_export(export_dir, dev)
        rl = summarize_lm(be.eval_lm(reloaded, max_batches=a.eval_batches, device=dev))
        refs = reference_outputs(reloaded, dev)
        same = all(x["sampled"]["ids"] == y["sampled"]["ids"] and x["greedy"]["ids"] == y["greedy"]["ids"]
                   for x, y in zip(refs, refs_train))
        parity = {"val_ce": rl["val_ce"], "fresh_ce": rl["fresh_ce"], "dval_ce": abs(rl["val_ce"] - after["val_ce"]),
                  "dfresh_ce": abs(rl["fresh_ce"] - after["fresh_ce"]), "rec16": rl["rec16"], "rec64": rl["rec64"],
                  "max_logit_diff": max_logit_diff(model, reloaded, dev), "refs_identical": same,
                  "max_prompt_logit_diff": max(max(abs(p - q) for p, q in zip(x["prompt_last_logits"], y["prompt_last_logits"]))
                                               for x, y in zip(refs, refs_train))}
        log(f"export parity: {json.dumps(parity)}")
        if max(parity["dval_ce"], parity["dfresh_ce"]) >= 1e-5:
            raise RuntimeError(f"hardened round-trip drift too large: {parity}")

    # Bridge (pure numpy, no GPU).
    bridge_hardened_export(export_dir, bridge_dir)
    bman = json.loads((bridge_dir / "manifest.json").read_text())
    import hashlib

    sha_ok = all(hashlib.sha256((bridge_dir / t["file"]).read_bytes()).hexdigest() == t["sha256"] for t in bman["tensors"])
    bridge = {"n_tensors": len(bman["tensors"]), "sha_ok": sha_ok,
              "n_hopfield_tensors": sum(t["name"].startswith("hopfield") for t in bman["tensors"]),
              "hopfield": {k: v for k, v in bman["hopfield"].items() if k != "exp_lut_u8"}}
    log(f"bridged -> {bridge_dir}: {bridge['n_tensors']} tensors, sha ok {sha_ok}")
    hman = json.loads((export_dir / "manifest.json").read_text())["hopfield"]
    rb_zero = all((np.asarray(load_safetensors_numpy(export_dir / "hardened.safetensors")[
        f"hopfield.readers.{r}.recency_bias_i8"])[2:] == 0).all() for r in range(2))

    resets = [r["reset_frac"] for r in train_log]
    rep = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "start_ckpt": str(START_CKPT.relative_to(HERE.parents[1])),
        "design": asdict(DESIGN), "hparams": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "start_reload": start, "before": start, "before_reference": BEFORE_REF, "after": after, "targets": TARGETS,
        "pass": {k: after[k] <= v for k, v in TARGETS.items()}, "flagship_fresh_ce": FLAGSHIP_FRESH_CE,
        "fine_pos_before": fine_before, "fine_pos_after": fine_after, "best_step": best["step"],
        "train_seconds": best["train_seconds"], "steps_per_s": best["steps_per_s"],
        "observed_reset_frac": float(np.mean(resets)) if resets else 0.0, "curve": curve, "train_log": train_log,
        "stories_before": stories_before, "stories_after": stories_after,
        "export_dir": str(export_dir), "decay_raws": [int(r * 256) for r in EXT_DECAY_RATES],
        "export_parity": parity, "bridge_dir": str(bridge_dir), "bridge": bridge,
        "hopfield_tables": {"r0_score_mult": hman["readers"][0]["score_mult_u8"],
                            "r1_score_mult": hman["readers"][1]["score_mult_u8"], "rb_content_rows_zero": bool(rb_zero)},
        "reference": refs, "wall_seconds": time.time() - t_wall, "log": lines,
    }
    if prev_json is not None:
        rep["log"] = prev_json.get("log", []) + ["--- re-export from checkpoint ---"] + lines
    write_report(rep, stem)
    print(f"wrote {stem}.md/.json  wall {rep['wall_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
