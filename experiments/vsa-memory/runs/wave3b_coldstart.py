"""Wave 3B cold-start diagnostic: fine-grained fresh-window position CE and a ROM warm-state snapshot.

Conditions (same 40 val windows as bench_eval fresh eval):
  fresh      : init_state (zero recurrent state, empty Hopfield ring)
  warm_h     : recurrent state h taken after reading a fixed TRAIN-split excerpt (ends at a story break),
               broadcast to every lane; Hopfield ring empty. Deployable as a 192-slot ROM constant.
  warm_full  : h and Hopfield ring both from that excerpt (ring = 128 irrelevant tokens).
Also regenerates the 11 showcase prompts from warm_h for flagship and champion.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import bench_eval as be  # noqa: E402
from gbtrain_torch.data import iter_bptt_batches  # noqa: E402
from hybrids import HybridState  # noqa: E402
from wave3b_showcase import ENTITY_GEN_PROMPTS, load_hybrid  # noqa: E402

BUCKETS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256))


def tmap(f, s):
    if isinstance(s, torch.Tensor):
        return f(s)
    if isinstance(s, HybridState):
        return HybridState(*(tmap(f, v) for v in s))
    if isinstance(s, (tuple, list)):
        return type(s)(tmap(f, v) for v in s)
    return s


def rep(s, n):
    return tmap(lambda t: t.expand(n, *t.shape[1:]).contiguous() if t.dim() else t, s)


@torch.no_grad()
def warm_states(model, dev):
    bpe = be.load_bpe()
    br = bpe.encode("\n\n")
    tr = be.load_dataset().train
    toks = [int(t) for t in tr[:600]]
    # end the excerpt right after a story break so the next token starts a fresh story
    end = max(i for i in range(200, 560) if toks[i : i + len(br)] == br) + len(br)
    ids = torch.tensor([toks[:end]], dtype=torch.long, device=dev)
    _, s, _ = model(ids, model.init_state(1, dev))
    if isinstance(s, HybridState):
        empty = model.init_state(1, dev)
        return {"warm_h": HybridState(s.h, empty.cache, empty.copy), "warm_full": s}, end
    return {"warm_h": s}, end


@torch.no_grad()
def pos_ce(model, state1, dev, seq_len=256, lanes=64, max_batches=40):
    tot = torch.zeros(seq_len, dtype=torch.float64, device=dev)
    n = 0
    for i, (x, y) in enumerate(iter_bptt_batches(be.load_dataset().val, seq_len, lanes)):
        if i >= max_batches:
            break
        xb, yb = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        st = model.init_state(lanes, dev) if state1 is None else rep(state1, lanes)
        lg, _, _ = model(xb, st)
        nats = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="none")
        tot += nats.view(lanes, seq_len).sum(0).double()
        n += lanes
    p = (tot / n).cpu()
    return {"mean": float(p.mean()), **{f"{a}_{b - 1}": float(p[a:b].mean()) for a, b in BUCKETS}}


@torch.no_grad()
def generate_from(model, prompt, state1, seed, dev):
    bpe = be.load_bpe()
    ids = bpe.encode(prompt)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    logits, st, _ = model(torch.tensor([ids], device=dev), state1)
    new = []
    for k in range(be.GEN_MAX_NEW):
        lv = logits[0, -1].float().cpu() / be.GEN_TEMPERATURE
        vals, idx = torch.topk(lv, be.GEN_TOP_K)
        nxt = int(idx[int(torch.multinomial(F.softmax(vals, -1), 1, generator=gen))])
        new.append(nxt)
        if k + 1 < be.GEN_MAX_NEW:
            logits, st, _ = model(torch.tensor([[nxt]], device=dev), st)
    return bpe.decode(new)


def main():
    champ = sys.argv[1]
    extra = sys.argv[2:]
    dev = torch.device("cuda")
    out = {}
    with be.gpu_lock(True):
        cands = [("flagship_e27", lambda: be.load_hardened_student(be.STUDENT_E27_DIR, dev)),
                 ("champion_e27", lambda: load_hybrid(champ, dev)[0])]
        cands += [(n, (lambda n=n: load_hybrid(n, dev)[0])) for n in extra]
        for key, mk in cands:
            m = mk()
            ws, n_ex = warm_states(m, dev)
            rec = {"excerpt_tokens": n_ex, "fresh": pos_ce(m, None, dev)}
            for k, s in ws.items():
                rec[k] = pos_ce(m, s, dev)
            if key in ("flagship_e27", "champion_e27"):
                prompts = list(be.GEN_PROMPTS) + ENTITY_GEN_PROMPTS
                rec["warm_h_generations"] = [
                    {"prompt": p, "continuation": generate_from(m, p, ws["warm_h"], be.GEN_SEED + i, dev)}
                    for i, p in enumerate(prompts)]
            out[key] = rec
            print(key, {k: (round(v["mean"], 4), round(v["0_3"], 3), round(v["8_15"], 3), round(v["16_31"], 3))
                        for k, v in rec.items() if isinstance(v, dict)}, flush=True)
            del m
            torch.cuda.empty_cache()
    be.write_json(HERE / "wave3b_coldstart.json", out)


if __name__ == "__main__":
    main()
