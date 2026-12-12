"""Generic benchmark suite for the GBLLM VSA & Hopfield Sci-Fi Memory Lab.

Model contract (any ``nn.Module``)::

    state = model.init_state(batch: int, device)          # Tensor | dict | tuple | list | None
    logits, new_state, aux = model(ids[B, T] long, state)  # logits [B, T, V]; aux scalar-ish

``state`` may be any nesting of Tensor / dict / tuple / list / None; the suite
only ever passes it back to the model and ``detach_state``-s it between windows.

The causal ``TransformerTeacher`` is supported through ``TeacherAdapter``,
whose "state" is a rolling token-context buffer (``[B, L]`` long tensor).

Metrics (all CE in nats, natural log):
  * ``val_ce`` / ``bpb``: carried-state truncated-BPTT eval on ``val.npy``
    (lane layout identical to ``gbtrain_torch.data.iter_bptt_batches``,
    seq_len=256, lanes=64, first 40 windows) -- the same number
    ``gbtrain_torch.train.eval_bits_per_raw_byte`` reports.
  * ``fresh_ce`` + ``pos_ce``: the SAME windows, but the state is reset to
    ``init_state`` at the start of every 256-token window, CE bucketed by the
    input position t of the predicting step (predicting window token t+1):
    ``[0,32) [32,64) [64,128) [128,256)``.  This is the in-context memory curve.
  * Long-range entity / rare-word recall (fresh-state windows): target token
    ``w[t+1]`` counts iff it is an "entity/rare" token (word-initial rare
    content word or capitalized name; see
    ``entity_token_mask``) and its MOST RECENT earlier occurrence inside the
    same window is at distance ``d`` (``w[t+1-d] == w[t+1]``).  Buckets
    ``recall_ce_16_63`` (16<=d<=63) and ``recall_ce_64_255`` (64<=d<=255).
    ``rare_first_ce`` is the control: the same token class at its FIRST
    occurrence in the window (nothing to recall).
  * Deterministic story generation suite (top-k=4, T=0.6, seed 0x5EED+i for
    prompt i, 64 new tokens): word-level distinct-2/3, 4-gram repeat rate,
    entity retention on prompts 6-8.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gbtrain_torch.data import Dataset, byte_len_table_from_vocab_json, iter_bptt_batches
from gbtrain_torch.teacher import TransformerTeacher

ART = Path("/home/bkase/gbllm-spark/training/artifacts")
DATASET_DIR = ART / "ds_scifi_1024"
TOKENIZER_JSON = ART / "scifi_bpe_1024.json"
TEACHER_DIR = ART / "teacher_scifi_tx640"
STUDENT_E27_DIR = ART / "student_scifi_moe_d192x27"
STUDENT_E16_DIR = ART / "student_scifi_moe_d192x16"
GPU_LOCK_PATH = "/tmp/gbllm_gpu.lock"

LN2 = math.log(2.0)
POS_BUCKETS: tuple[tuple[int, int], ...] = ((0, 32), (32, 64), (64, 128), (128, 256))
RECALL_BUCKETS: tuple[tuple[int, int], ...] = ((16, 63), (64, 255))

GEN_PROMPTS: tuple[str, ...] = (
    "Deep in the forest",
    "The ancient dragon",
    "The wizard cast",
    "The robot opened",
    "A spaceship landed",
    "Captain Zara boarded the silver starship Nova. She",
    "Dr. Kai found a glowing blue crystal on Mars. When",
    "The android unit Seven warned Commander Rex about",
)
# prompt index (0-based) -> entity words checked case-insensitively in the continuation
GEN_ENTITIES: dict[int, tuple[str, ...]] = {
    5: ("Zara", "Nova"),
    6: ("Kai", "crystal", "Mars"),
    7: ("Seven", "Rex"),
}
GEN_SEED = 0x5EED
GEN_TOP_K = 4
GEN_TEMPERATURE = 0.6
GEN_MAX_NEW = 64


# --- generic state helpers --------------------------------------------------
def detach_state(state: Any) -> Any:
    """Recursively detach every tensor in ``state`` (Tensor/dict/tuple/list/dataclass/None)."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, dict):
        return type(state)((k, detach_state(v)) for k, v in state.items())
    if isinstance(state, tuple) and hasattr(state, "_fields"):  # namedtuple
        return type(state)(*(detach_state(v) for v in state))
    if isinstance(state, (tuple, list)):
        return type(state)(detach_state(v) for v in state)
    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        return dataclasses.replace(
            state, **{f.name: detach_state(getattr(state, f.name)) for f in dataclasses.fields(state)}
        )
    return state


def aux_to_scalar(aux: Any) -> torch.Tensor | float:
    """Collapse ``aux`` (None / float / Tensor / dict with 'loss' or tensors) to a scalar loss."""
    if aux is None:
        return 0.0
    if isinstance(aux, torch.Tensor):
        return aux.float().sum() if aux.ndim > 0 else aux.float()
    if isinstance(aux, dict):
        if "loss" in aux:
            return aux_to_scalar(aux["loss"])
        tot: torch.Tensor | float = 0.0
        for v in aux.values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                tot = tot + (v.float().sum() if v.ndim > 0 else v.float())
        return tot
    if isinstance(aux, (int, float)):
        return float(aux)
    return 0.0


def model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def count_params(model: nn.Module) -> int:
    inner = getattr(model, "teacher", model)
    return int(sum(p.numel() for p in inner.parameters()))


@contextlib.contextmanager
def gpu_lock(enabled: bool = True):
    """Exclusive ``/tmp/gbllm_gpu.lock`` flock so parallel workers serialize on the GB10."""
    if not enabled:
        yield
        return
    import fcntl

    fh = open(GPU_LOCK_PATH, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


# --- Transformer teacher adapter --------------------------------------------
class TeacherAdapter(nn.Module):
    """Wrap ``TransformerTeacher`` into the ``init_state/forward(ids, state)`` contract.

    State is a ``[B, L]`` long tensor of preceding context tokens, truncated to
    the last ``context_tokens`` (0 => each window is evaluated independently,
    which reproduces ``eval_teacher_bits_per_raw_byte``-style windowed eval).
    ``for_generation()`` returns a view that keeps up to ``max_seq_len - 1``
    tokens of context so T=1 stepping is exact autoregressive decoding.
    """

    def __init__(self, teacher: TransformerTeacher, context_tokens: int = 0, use_bf16: bool = True):
        super().__init__()
        self.teacher = teacher
        self.context_tokens = int(context_tokens)
        self.use_bf16 = bool(use_bf16)

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        dev = model_device(self.teacher) if device is None else torch.device(device)
        return torch.zeros(batch, 0, dtype=torch.long, device=dev)

    def for_generation(self) -> "TeacherAdapter":
        return TeacherAdapter(self.teacher, self.teacher.cfg.max_seq_len - 1, self.use_bf16)

    def forward(self, ids: torch.Tensor, state: torch.Tensor | None):
        B, T = ids.shape
        if state is None:
            state = self.init_state(B, ids.device)
        ctx = torch.cat([state.to(ids.device).long(), ids.long()], dim=1)
        max_ctx = self.teacher.cfg.max_seq_len
        if ctx.shape[1] > max_ctx:
            ctx = ctx[:, -max_ctx:]
        bf16 = self.use_bf16 and ids.device.type == "cuda" and torch.cuda.is_bf16_supported()
        cm = torch.amp.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
        with cm:
            logits = self.teacher(ctx)
        logits = logits[:, -T:].float()
        keep = self.context_tokens
        new_state = ctx[:, -keep:] if keep > 0 else ctx[:, :0]
        return logits, new_state, torch.zeros((), device=ids.device)


# --- asset loading ----------------------------------------------------------
@lru_cache(maxsize=1)
def load_dataset() -> Dataset:
    return Dataset.load(DATASET_DIR, mmap=True)


@lru_cache(maxsize=1)
def load_byte_lens() -> np.ndarray:
    return byte_len_table_from_vocab_json(TOKENIZER_JSON)


@lru_cache(maxsize=1)
def load_bpe():
    from gbtrain.tokenizer import BPEModel

    return BPEModel.load(TOKENIZER_JSON)


def load_teacher(device="cuda", *, source=TEACHER_DIR) -> TransformerTeacher:
    from gbtrain_torch.teacher import load_teacher_checkpoint

    t = load_teacher_checkpoint(source, device=device)
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def load_hardened_student(path: str | Path, device="cuda") -> nn.Module:
    """Reload a hardened export (deployed Hard-QAT math, bit-faithful)."""
    from gbtrain_torch.export import load_hardened

    m = load_hardened(path, device=device)
    m.eval()
    return m


# --- entity / rare token class ----------------------------------------------
@lru_cache(maxsize=1)
def unigram_freq() -> np.ndarray:
    ds = load_dataset()
    counts = np.bincount(np.asarray(ds.val, dtype=np.int64), minlength=ds.vocab_size)
    return counts / counts.sum()


_FUNCTION_WORDS = frozenset(
    "the they she but with you what one each together suddenly this that then there their them "
    "his her him and was were are for from have had not all when where who why how its it's "
    "into onto upon after before because while said says some very just like".split()
)


@lru_cache(maxsize=1)
def entity_token_mask() -> np.ndarray:
    return content_mask(unigram_freq())


def content_mask(freq: np.ndarray) -> np.ndarray:
    """Boolean ``[V]``: word-initial content-word tokens that are rare OR capitalized.

    A token qualifies iff its text, with leading whitespace stripped, is >= 3
    ASCII letters, not a function word (``_FUNCTION_WORDS``), and either
    (a) it is word-initial (leading space) with unigram frequency < 1e-3, or
    (b) its first letter is uppercase (names / proper nouns: Mia, Leo, Alice...).
    Mid-word BPE fragments ("ght", "ould") are excluded.
    """
    bpe = load_bpe()
    V = len(freq)
    mask = np.zeros(V, dtype=bool)
    for i in range(V):
        try:
            s = bpe.token_bytes(i).decode("utf-8")
        except UnicodeDecodeError:
            continue
        w = s.lstrip()
        if not (len(w) >= 3 and w.isascii() and w.isalpha()) or w.lower() in _FUNCTION_WORDS:
            continue
        if w[0].isupper() or (s[:1].isspace() and freq[i] < 1e-3):
            mask[i] = True
    return mask


def _last_occurrence_distance(w: torch.Tensor) -> torch.Tensor:
    """``w [B, L]`` -> ``dist [B, L]``: distance to most recent earlier equal token (0 = none)."""
    # Stable sorting groups each token's occurrences in chronological order.
    # Adjacent positions in a group give the nearest match without a [B,L,L]
    # equality matrix or a quadratic int64 position tensor.
    tokens, positions = w.sort(dim=1, stable=True)
    distances = torch.zeros_like(positions)
    same = tokens[:, 1:] == tokens[:, :-1]
    distances[:, 1:] = torch.where(same, positions[:, 1:] - positions[:, :-1], 0)
    return torch.empty_like(distances).scatter_(1, positions, distances)


# --- core eval ----------------------------------------------------------------
@torch.no_grad()
def eval_lm(
    model: nn.Module,
    tokens: np.ndarray | None = None,
    seq_len: int = 256,
    lanes: int = 64,
    max_batches: int = 40,
    device=None,
    fresh: bool = True,
    carried: bool = True,
) -> dict:
    """Carried-state val_ce/bpb + fresh-state position buckets + recall NLL."""
    was_training = model.training
    model.eval()
    dev = model_device(model) if device is None else torch.device(device)
    if tokens is None:
        tokens = load_dataset().val
    blt = torch.from_numpy(load_byte_lens().astype(np.float32)).to(dev)
    ent = torch.from_numpy(entity_token_mask()).to(dev)
    out: dict = {"seq_len": seq_len, "lanes": lanes, "max_batches": max_batches}

    if carried:
        state = model.init_state(lanes, dev)
        tot_ce = tot_bits = tot_bytes = 0.0
        n_tok = 0
        for i, (x, y) in enumerate(iter_bptt_batches(tokens, seq_len, lanes)):
            if i >= max_batches:
                break
            xb = torch.from_numpy(x).to(dev)
            yb = torch.from_numpy(y).to(dev)
            logits, state, _ = model(xb, state)
            state = detach_state(state)
            nats = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="none")
            tot_ce += float(nats.sum())
            tot_bits += float(nats.sum()) / LN2
            tot_bytes += float(blt[yb.reshape(-1)].sum())
            n_tok += yb.numel()
        out["val_ce"] = tot_ce / max(1, n_tok)
        out["bpb"] = tot_bits / max(1.0, tot_bytes)
        out["val_tokens"] = n_tok

    if fresh:
        pos_sum = torch.zeros(seq_len, dtype=torch.float64, device=dev)
        pos_cnt = 0
        rb = {b: [0.0, 0] for b in RECALL_BUCKETS}
        first_sum, first_cnt = 0.0, 0
        fresh_bits = fresh_bytes = 0.0
        for i, (x, y) in enumerate(iter_bptt_batches(tokens, seq_len, lanes)):
            if i >= max_batches:
                break
            xb = torch.from_numpy(x).to(dev)
            yb = torch.from_numpy(y).to(dev)
            state = model.init_state(lanes, dev)
            logits, _, _ = model(xb, state)
            nats = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="none"
            ).view(lanes, seq_len)
            pos_sum += nats.sum(0).double()
            pos_cnt += lanes
            fresh_bits += float(nats.sum()) / LN2
            fresh_bytes += float(blt[yb].sum())
            w = torch.cat([xb[:, :1], yb], dim=1)  # window tokens [B, T+1]
            dist = _last_occurrence_distance(w)[:, 1:]  # distance for target y[t] = w[t+1]
            is_ent = ent[yb]
            for lo, hi in RECALL_BUCKETS:
                m = is_ent & (dist >= lo) & (dist <= hi)
                rb[(lo, hi)][0] += float(nats[m].sum())
                rb[(lo, hi)][1] += int(m.sum())
            m0 = is_ent & (dist == 0)
            first_sum += float(nats[m0].sum())
            first_cnt += int(m0.sum())
        pos_ce = (pos_sum / max(1, pos_cnt)).cpu().numpy()
        out["fresh_ce"] = float(pos_ce.mean())
        out["fresh_bpb"] = fresh_bits / max(1.0, fresh_bytes)
        out["pos_ce"] = {f"{lo}_{hi - 1}": float(pos_ce[lo:hi].mean()) for lo, hi in POS_BUCKETS}
        for (lo, hi), (s, c) in rb.items():
            out[f"recall_ce_{lo}_{hi}"] = s / c if c else float("nan")
            out[f"recall_count_{lo}_{hi}"] = c
        out["recall_count"] = sum(c for _, c in rb.values())
        out["rare_first_ce"] = first_sum / first_cnt if first_cnt else float("nan")
        out["rare_first_count"] = first_cnt
        out["entity_vocab_size"] = int(entity_token_mask().sum())

    if was_training:
        model.train()
    return out


# --- generation suite ---------------------------------------------------------
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(ws: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt: str,
    max_new_tokens: int = GEN_MAX_NEW,
    temperature: float = GEN_TEMPERATURE,
    top_k: int = GEN_TOP_K,
    seed: int = GEN_SEED,
    device=None,
) -> tuple[str, str]:
    """Prefill + T=1 stateful decoding.  Returns ``(full_text, continuation_text)``."""
    bpe = load_bpe()
    gm = model.for_generation() if hasattr(model, "for_generation") else model
    dev = model_device(model) if device is None else torch.device(device)
    ids = bpe.encode(prompt) or [ord(" ")]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    state = gm.init_state(1, dev)
    logits, state, _ = gm(torch.tensor([ids], dtype=torch.long, device=dev), state)
    new_ids: list[int] = []
    for k in range(max_new_tokens):
        lv = logits[0, -1].float().cpu() / float(temperature)
        vals, idxs = torch.topk(lv, top_k)
        choice = int(torch.multinomial(F.softmax(vals, dim=-1), 1, generator=gen).item())
        nxt = int(idxs[choice])
        new_ids.append(nxt)
        if k + 1 < max_new_tokens:
            logits, state, _ = gm(torch.tensor([[nxt]], dtype=torch.long, device=dev), state)
    return bpe.decode(ids + new_ids), bpe.decode(new_ids)


@torch.no_grad()
def generation_suite(model: nn.Module, device=None, prompts=GEN_PROMPTS) -> dict:
    was_training = model.training
    model.eval()
    samples = []
    all2, all3 = [], []
    rep4 = []
    hits = total = prompts_hit = 0
    for i, p in enumerate(prompts):
        full, cont = generate(model, p, seed=GEN_SEED + i, device=device)
        ws = _words(cont)
        g2, g3, g4 = _ngrams(ws, 2), _ngrams(ws, 3), _ngrams(ws, 4)
        all2 += g2
        all3 += g3
        r4 = 1.0 - len(set(g4)) / len(g4) if g4 else 0.0
        rep4.append(r4)
        rec = {"prompt": p, "text": full, "distinct_2": len(set(g2)) / max(1, len(g2)),
               "distinct_3": len(set(g3)) / max(1, len(g3)), "repeat_4gram": r4}
        if i in GEN_ENTITIES:
            low = set(ws)
            found = [e for e in GEN_ENTITIES[i] if e.lower() in low]
            rec["entities"] = list(GEN_ENTITIES[i])
            rec["entity_hits"] = found
            hits += len(found)
            total += len(GEN_ENTITIES[i])
            prompts_hit += int(bool(found))
        samples.append(rec)
    if was_training:
        model.train()
    return {
        "config": {"top_k": GEN_TOP_K, "temperature": GEN_TEMPERATURE, "seed": f"0x{GEN_SEED:X}+i",
                   "max_new_tokens": GEN_MAX_NEW, "ngram_unit": "lowercase words of continuation"},
        "distinct_2": len(set(all2)) / max(1, len(all2)),
        "distinct_3": len(set(all3)) / max(1, len(all3)),
        "repeat_4gram": float(np.mean(rep4)),
        "entity_hits": hits,
        "entity_total": total,
        "entity_prompts_with_hit": prompts_hit,
        "samples": samples,
    }


def full_bench(model: nn.Module, device=None, max_batches: int = 40, gen: bool = True) -> dict:
    res = {"lm": eval_lm(model, max_batches=max_batches, device=device)}
    if gen:
        res["generation"] = generation_suite(model, device=device)
    return res


def summarize(res: dict) -> str:
    lm = res["lm"]
    s = (f"val_ce {lm['val_ce']:.4f}  bpb {lm['bpb']:.4f}  fresh {lm['fresh_ce']:.4f}  "
         f"pos {' '.join(f'{k}:{v:.3f}' for k, v in lm['pos_ce'].items())}  "
         f"recall16-63 {lm['recall_ce_16_63']:.3f} recall64-255 {lm['recall_ce_64_255']:.3f} "
         f"(n={lm['recall_count']}, first {lm['rare_first_ce']:.3f})")
    if "generation" in res:
        g = res["generation"]
        s += (f"  | d2 {g['distinct_2']:.3f} d3 {g['distinct_3']:.3f} rep4 {g['repeat_4gram']:.3f} "
              f"ent {g['entity_hits']}/{g['entity_total']}")
    return s


def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=float))
