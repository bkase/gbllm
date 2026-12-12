"""The teacher must see exactly the context that survived each lane reset."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cure_and_export_champion as cure

from cure_and_export_champion import contextual_targets


def test_contextual_targets():
    # A causal cumulative sum makes any leaked history or off-by-one visible.
    def teacher(ids):
        return torch.stack((ids, ids.cumsum(dim=1)), dim=-1)

    current = torch.tensor([[1, 2], [3, 4], [5, 6]])
    previous = torch.tensor([[7], [8], [9]])
    reset = torch.tensor([False, True, False])
    expected = torch.tensor([
        [[1, 8], [2, 10]],
        [[3, 3], [4, 7]],
        [[5, 14], [6, 20]],
    ])
    assert torch.equal(contextual_targets(teacher, current, previous, reset), expected)
    fresh = teacher(current)
    assert torch.equal(contextual_targets(teacher, current, None, reset), fresh)
    assert torch.equal(contextual_targets(teacher, current, previous, reset.fill_(True)), fresh)
    carried = teacher(torch.cat((previous, current), dim=1))[:, 1:]
    assert torch.equal(contextual_targets(teacher, current, previous, reset.fill_(False)), carried)


def test_export_rejects_nonfinite_logits(monkeypatch):
    class Model(torch.nn.Module):
        def init_state(self, lanes, dev):
            return None

        def forward(self, xb, state):
            return torch.full_like(xb, torch.nan, dtype=torch.float), state, None

    monkeypatch.setattr(cure.be, "load_dataset", lambda: SimpleNamespace(val=np.arange(5)))
    with pytest.raises(RuntimeError, match="nonfinite export"):
        cure.max_logit_diff(Model(), Model(), "cpu", lanes=1, seq_len=2)


@pytest.mark.parametrize("weight", [0.0, 0.7])
def test_continuation_wrap_and_improvement_gate(monkeypatch, weight):
    seen, saved = [], []

    class Teacher:
        cfg = SimpleNamespace(max_seq_len=3, vocab=8)

        def __call__(self, ids):
            seen.append(ids[0].tolist())
            return torch.zeros(*ids.shape, 8)

    class Student(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Embedding(8, 8)

        def init_state(self, lanes, dev):
            buf = torch.zeros(lanes, 1, 1)
            return cure.HybridState(torch.zeros(lanes, 1), (buf, buf, torch.zeros(lanes)), None)

        def forward(self, ids, state):
            return self.head(ids), state, torch.tensor(0.0)

    # Start at window 1 of 3. Cross the corpus boundary after the second step.
    monkeypatch.setattr(cure.be, "load_dataset", lambda: SimpleNamespace(train=np.arange(7)))
    monkeypatch.setattr(cure.be, "load_teacher", lambda *a, **kw: Teacher())
    # First candidate is worse, second violates carried CE, third passes.
    losses = iter([(1.7, 1.8, 0), (1.8, 1.8, 0), (1.9, 1.4, 0), (1.6, 1.7, 0)])
    if weight:
        monkeypatch.setattr(cure.be, "content_mask", lambda freq: np.ones_like(freq, dtype=bool))
        # Even better composite scores must fail if recall stagnates or if
        # the mean LM loss drifts by more than 0.005 nats.
        losses = iter([(1.7, 1.8, 3), (1.6, 1.7, 3), (1.72, 1.8, 2), (1.7, 1.8, 2.9)])
    monkeypatch.setattr(cure.be, "eval_lm", lambda *a, **kw: next(losses))
    monkeypatch.setattr(cure, "summarize_lm", lambda ce: dict(
        val_ce=ce[0], fresh_ce=ce[1], rec16=0, rec64=ce[2], pos_0_31=0,
    ))
    args = SimpleNamespace(
        lanes=1, seq_len=2, steps=3, eval_batches=1, eval_every=1, seed=1,
        lr_peak=0.001, lr_floor=0.0001, weight_decay=0.01, grad_clip=1.0,
        warmup=1, reset_prob=0.0, distill_t=2.0, distill_weight=0.25, aux_weight=1.0,
    )
    best, _, _ = cure.train(
        Student(), torch.device("cpu"), args, lambda msg: None,
        start_window=1, teacher_context=1, recall_weight=weight, on_best=lambda step, state: saved.append(step),
    )
    assert seen == [[2, 3], [3, 4, 5], [0, 1]]
    assert saved == [best["step"]] == [3]


def test_recall_weight_uses_nearest_previous_occurrence_and_keeps_batch_mean():
    # Repeats at distances 16, 64, 1 and 175. The adjacent occurrence
    # suppresses the earlier long-distance match. The other lane has no entities.
    ids = torch.zeros((2, 257), dtype=torch.long)
    ids[0, [0, 16, 80, 81, 256]] = 1
    logits = torch.zeros(2, 256, 2, requires_grad=True)
    nats = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), ids[:, 1:], reduction="none"
    )
    raw = cure.recall_loss(nats, ids[:, :-1], ids[:, 1:], torch.tensor([False, True]))
    assert raw.item() == pytest.approx(np.log(2) * 2.25 / 512)
    (0.7 * raw).backward()
    assert logits.grad[0, 79, 1].item() == pytest.approx(-0.7 * 0.5 / 512)
    assert logits.grad[0, 80, 1].item() == 0
    assert logits.grad[1].count_nonzero() == 0


def test_integer_recall_bins_and_lane_boundaries():
    from score_champion import recall_scores

    lane = np.zeros(640, dtype=int)
    lane[[0, 63, 127, 254, 382, 637, 638]] = 1
    scores = [(float(i), i % 2) for i in range(1, len(lane))]
    result = recall_scores([lane, [0, 1]], [scores, [(0.5, 1)]], [False, True])
    assert result["first"] == {"count": 1, "ce": 0.5, "top1": 1}
    assert result["16_63"]["count"] == 1
    assert result["64_127"]["ce"] == (127 + 254) / 2
    assert result["128_255"]["ce"] == (382 + 637) / 2
    assert result["64_255"] == {"count": 4, "ce": 350, "top1": 0.5}


def test_integer_recall_requires_selection_prefix(monkeypatch, capsys):
    import score_champion

    monkeypatch.setattr("sys.argv", ["score_champion", "bridge", "val.npy", "--recall"])
    with pytest.raises(SystemExit) as err:
        score_champion.main()
    assert err.value.code == 2
    assert "--selection-prefix" in capsys.readouterr().err


@pytest.mark.parametrize("weight", [-0.3, float("nan"), float("inf")])
def test_invalid_recall_weights_fail_before_training(weight):
    with pytest.raises(ValueError, match="recall weight"):
        cure.train(None, None, None, None, recall_weight=weight)


@pytest.mark.parametrize("length", [1, 17, 257])
def test_occurrence_distances_match_chronological_scan(length):
    ids = torch.randint(0, 13, (7, length), generator=torch.Generator().manual_seed(83))
    expected = torch.zeros_like(ids)
    for i, row in enumerate(ids.tolist()):
        last = {}
        for j, token in enumerate(row):
            expected[i, j] = j - last.get(token, j)
            last[token] = j
    assert torch.equal(cure.be._last_occurrence_distance(ids), expected)
