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


def test_continuation_wrap_and_improvement_gate(monkeypatch):
    seen, saved = [], []

    class Teacher:
        cfg = SimpleNamespace(max_seq_len=3)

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
    losses = iter([(1.7, 1.8), (1.8, 1.8), (1.9, 1.4), (1.6, 1.7)])
    monkeypatch.setattr(cure.be, "eval_lm", lambda *a, **kw: next(losses))
    monkeypatch.setattr(cure, "summarize_lm", lambda ce: dict(
        val_ce=ce[0], fresh_ce=ce[1], rec16=0, rec64=0, pos_0_31=0,
    ))
    args = SimpleNamespace(
        lanes=1, seq_len=2, steps=3, eval_batches=1, eval_every=1, seed=1,
        lr_peak=0.001, lr_floor=0.0001, weight_decay=0.01, grad_clip=1.0,
        warmup=1, reset_prob=0.0, distill_t=2.0, distill_weight=0.25, aux_weight=1.0,
    )
    best, _, _ = cure.train(
        Student(), torch.device("cpu"), args, lambda msg: None,
        start_window=1, teacher_context=1, on_best=lambda step, state: saved.append(step),
    )
    assert seen == [[2, 3], [3, 4, 5], [0, 1]]
    assert saved == [best["step"]] == [3]
