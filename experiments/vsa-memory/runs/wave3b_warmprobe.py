"""Entity probe re-run with the warm_h ROM-snapshot start state (see wave3b_coldstart.py)."""
import json, sys, math, statistics
from pathlib import Path
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import bench_eval as be
from wave3b_showcase import PROBES, load_hybrid
from wave3b_coldstart import warm_states

@torch.no_grad()
def score(m, s1, prompt, target, dev):
    bpe = be.load_bpe(); p = bpe.encode(prompt); t = bpe.encode(target)
    lg, _, _ = m(torch.tensor([p + t], device=dev), s1)
    lp = F.log_softmax(lg[0].float(), -1)
    nll = [float(-lp[len(p) - 1 + j, tok]) for j, tok in enumerate(t)]
    greedy = all(int(lp[len(p) - 1 + j].argmax()) == tok for j, tok in enumerate(t))
    return sum(nll), greedy

dev = torch.device("cuda"); out = {}
with be.gpu_lock(True):
    for key, mk in [("flagship_e27", lambda: be.load_hardened_student(be.STUDENT_E27_DIR, dev)),
                    ("champion_e27", lambda: load_hybrid(sys.argv[1], dev)[0])]:
        m = mk(); s1 = warm_states(m, dev)[0]["warm_h"]; r = {}
        for pid, intro, cue, tgt in PROBES:
            c, g = score(m, s1, intro + cue, tgt, dev); k, _ = score(m, s1, cue.lstrip(), tgt, dev)
            r[pid] = {"ctx": c, "ctl": k, "gain": k - c, "greedy": g}
        out[key] = r
        print(key, {p: (round(v["ctx"], 2), round(v["gain"], 2), int(v["greedy"])) for p, v in r.items()},
              "mean ctx", round(statistics.mean(v["ctx"] for v in r.values()), 2),
              "mean gain", round(statistics.mean(v["gain"] for v in r.values()), 2))
be.write_json(HERE / "wave3b_warmprobe.json", out)
