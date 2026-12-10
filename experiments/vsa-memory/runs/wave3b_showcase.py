"""Wave 3B showcase: entity-completion NLL probe + side-by-side generations.

Usage (from repo root):
  PYTHONPATH=training:experiments/vsa-memory python experiments/vsa-memory/runs/wave3b_showcase.py \
      --champion hybrid_b5_split128_n_experts-27_s0_12000 \
      --extra hybrid_b5_split_s0_3000 hybrid_b5_split128_s0_3000

Models are evaluated in deployed Hard-QAT math: the flagship is the hardened export, hybrid checkpoints are
reloaded (state_dict incl. calibrated ternary scales/thresholds) and switched to set_qat(True, True) without
re-calibrating. The teacher runs BF16 autocast with full causal context.

Entity probe: for each (prompt, target) the target word is usually several BPE tokens, so we report the
teacher-forced SUM of NLL over the target's tokens (nats), P(word) = exp(-sum), the NLL of the first
informative token, whether greedy argmax reproduces every target token, and the same quantities for a
control prompt that drops the sentence introducing the entity (recall gain = control - context).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import bench_eval as be  # noqa: E402
from hybrids import HybridConfig, HybridModel  # noqa: E402

FILLER = (" The engines hummed softly as the stars drifted past the windows."
          " The crew ate dinner and told old stories about home.")

# (id, context-intro, cue, target). prompt = intro + cue; control = cue.lstrip().
PROBES = [
    ("zara", "Captain Zara piloted the starship Nova toward Mars.", " Suddenly, Captain", " Zara"),
    ("kai", "Dr. Kai hid the blue crystal inside the vault.", " Later, Dr.", " Kai"),
    ("seven", "Commander Rex ordered unit Seven to open the airlock.", " Unit", " Seven"),
    ("nova", "Captain Zara piloted the starship Nova toward Mars.", " The crew loved the starship", " Nova"),
    ("crystal", "Dr. Kai hid the blue crystal inside the vault.",
     " Later, he opened the vault and took the blue", " crystal"),
    ("mars", "Captain Zara piloted the starship Nova toward Mars.", " After many days, the ship landed on", " Mars"),
    ("zara_far", "Captain Zara piloted the starship Nova toward Mars." + FILLER, " Suddenly, Captain", " Zara"),
    ("kai_far", "Dr. Kai hid the blue crystal inside the vault." + FILLER, " Later, Dr.", " Kai"),
    ("seven_far", "Commander Rex ordered unit Seven to open the airlock." + FILLER, " Unit", " Seven"),
]

ENTITY_GEN_PROMPTS = [
    "Captain Zara piloted the starship Nova toward Mars. Suddenly, Captain",
    "Dr. Kai hid the blue crystal inside the vault. Later, Dr.",
    "Commander Rex ordered unit Seven to open the airlock. Unit",
]
ENTITY_GEN_TARGETS = [("Zara", "Nova", "Mars"), ("Kai", "crystal", "vault"), ("Seven", "Rex", "airlock")]


def load_hybrid(name, dev):
    ck = torch.load(HERE / f"{name}_ckpt.pt", map_location="cpu", weights_only=False)
    design = HybridConfig(**ck["cfg_meta"]["design"])
    m = HybridModel(design)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.set_qat(True, True)
    return m.to(dev).eval(), ck["cfg_meta"]["design"]


@torch.no_grad()
def seq_logits(model, ids, dev):
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    logits, _, _ = model(x, model.init_state(1, dev))
    return F.log_softmax(logits[0].float(), dim=-1)


@torch.no_grad()
def score(model, prompt, target, dev):
    bpe = be.load_bpe()
    p_ids = bpe.encode(prompt)
    t_ids = bpe.encode(target)
    ids = p_ids + t_ids
    lp = seq_logits(model, ids, dev)
    nll, greedy = [], True
    for j, t in enumerate(t_ids):
        row = lp[len(p_ids) - 1 + j]
        nll.append(float(-row[t]))
        greedy &= int(row.argmax()) == t
    # first informative token: skip a bare-space token
    k = 1 if bpe.token_bytes(t_ids[0]) == b" " and len(t_ids) > 1 else 0
    top = lp[len(p_ids) - 1].topk(5)
    return {
        "nll_sum": sum(nll),
        "p_word": math.exp(-sum(nll)),
        "nll_tokens": nll,
        "first_info_nll": nll[k],
        "greedy_exact": bool(greedy),
        "next_top5": [bpe.token_bytes(int(i)).decode("utf-8", "replace") for i in top.indices],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "wave3b_showcase.json"))
    a = ap.parse_args()
    dev = torch.device("cuda")
    bpe = be.load_bpe()
    out = {"probes": [list(p) for p in PROBES], "models": {}}

    def models():
        yield "flagship_e27", be.load_hardened_student(be.STUDENT_E27_DIR, dev), {"path": str(be.STUDENT_E27_DIR)}
        m, d = load_hybrid(a.champion, dev)
        yield "champion_e27", m, {"ckpt": a.champion, "design": d}
        t = be.TeacherAdapter(be.load_teacher(dev), context_tokens=0).for_generation()
        yield "teacher_tx640", t, {"path": str(be.TEACHER_DIR)}
        for name in a.extra:
            m, d = load_hybrid(name, dev)
            yield name, m, {"ckpt": name, "design": d}

    with be.gpu_lock(True):
        for key, model, meta in models():
            rec = {"meta": meta}
            # reload fidelity: carried-state val_ce on the standard 40 windows
            if key != "teacher_tx640":
                rec["reload_val_ce"] = be.eval_lm(model, max_batches=40, device=dev, fresh=False)["val_ce"]
            probes = {}
            for pid, intro, cue, target in PROBES:
                ctx = score(model, intro + cue, target, dev)
                ctl = score(model, cue.lstrip(), target, dev)
                probes[pid] = {"context": ctx, "control": ctl, "recall_gain": ctl["nll_sum"] - ctx["nll_sum"],
                               "prompt_tokens": len(bpe.encode(intro + cue))}
            rec["probes"] = probes
            if key in ("flagship_e27", "champion_e27", "teacher_tx640"):
                gens = []
                prompts = list(be.GEN_PROMPTS) + ENTITY_GEN_PROMPTS
                for i, p in enumerate(prompts):
                    full, cont = be.generate(model, p, seed=be.GEN_SEED + i, device=dev)
                    g = {"prompt": p, "continuation": cont}
                    if i >= len(be.GEN_PROMPTS):
                        tg = ENTITY_GEN_TARGETS[i - len(be.GEN_PROMPTS)]
                        g["first_word"] = (be._words(cont) or [""])[0]
                        g["target_hits"] = [w for w in tg if w.lower() in set(be._words(cont))]
                    gens.append(g)
                rec["generations"] = gens
            out["models"][key] = rec
            print(key, json.dumps({k: v for k, v in rec.items() if k == "reload_val_ce"}),
                  {pid: round(v["context"]["nll_sum"], 3) for pid, v in probes.items()}, flush=True)
            del model
            torch.cuda.empty_cache()
    be.write_json(a.out, out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
