"""Causal, numerical and layout contracts for the experimental memory paths."""
import hashlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import associative_probe as ap
import learned_recall as lr
from distill_prompt_table import pack_table, quantize


@pytest.mark.parametrize("mode", ["positive", "dense", "binary"])
def test_correction_is_strictly_causal_and_lane_local(mode):
    torch.manual_seed(9)
    q = torch.randn(2, 8, 16)
    logits = torch.randn(2, 8, 32)
    y = torch.randint(32, (2, 8))
    delta = ap.correction(q, logits, y, mode, 4, 6.)
    assert delta[:, 0].count_nonzero() == 0
    q[1] *= -1
    y[1].zero_()
    q[0, 4:] *= -1
    logits[0, 4:] = 3
    y[0, 3:] = 0
    changed = ap.correction(q, logits, y, mode, 4, 6.)
    torch.testing.assert_close(changed[0, :4], delta[0, :4])


def test_binary_delta_subtracts_old_error_and_expires():
    q = torch.ones(1, 3, 4)
    scores = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]])
    y = torch.tensor([[1, 1, 0]])
    delta = ap.correction(q, scores, y, "binary", 1, 6.)
    vote = torch.sigmoid(torch.tensor(0.4 * 6 - 1 / 256))
    torch.testing.assert_close(delta[0, 1], torch.stack((-vote, vote)))
    torch.testing.assert_close(delta[0, 2], torch.zeros(2))


def test_history_observes_only_the_available_suffix():
    torch.manual_seed(21)
    ids = torch.tensor([[2, 4, 1, 2, 4, 3, 4, 1]])
    q = torch.randn(1, 8, 12)
    logits = torch.randn(1, 8, 6)
    candidates = torch.arange(6).expand(1, 8, 6)
    features = lr.history(q, logits, ids, candidates)
    assert all(f[:, 0].count_nonzero() == 0 for f in features)
    # At 2,4 the one previous 2,4 was followed by 1. The next 3 is unseen.
    assert features[6][0, 4, 1] == pytest.approx(np.log(2))
    assert features[6][0, 4, 3] == 0
    for end in (1, 3, 5, 7):
        partial = lr.history(q[:, :end], logits[:, :end], ids[:, :end], candidates[:, :end])
        for before, after in zip(partial, features, strict=True):
            torch.testing.assert_close(before, after[:, :end])


def test_collapsed_softmax_preserves_gradients_including_out_of_set_targets():
    torch.manual_seed(5)
    logits = torch.randn(3, 128)
    values, candidates = logits.topk(32)
    rest = logits.scatter(1, candidates, -torch.inf).logsumexp(1, keepdim=True)
    shift = torch.randn_like(values, requires_grad=True)
    y = torch.stack([candidates[0, 3], candidates[1, 5], logits[2].argmin()])
    full = F.cross_entropy(logits.scatter_add(1, candidates, shift), y)
    grouped = F.cross_entropy(torch.cat((values + shift, rest), 1), torch.tensor([3, 5, 32]))
    torch.testing.assert_close(torch.autograd.grad(full, shift)[0], torch.autograd.grad(grouped, shift)[0])


def test_prompt_table_bit_order_extremes_and_straight_through_gradients():
    k = torch.full((1024, 192), -0.2)
    k[0, [0, 7, 9]] = 0.1
    v = torch.zeros(1024, 48)
    v[0, :2] = torch.tensor([-8.5, 8.5])
    keys, values = quantize(k.requires_grad_(), v.requires_grad_())
    raw = pack_table(keys, values, b"test")
    assert len(raw) == 37 + 72 * 1024
    assert raw[:37] == b"GBKV1" + hashlib.sha256(b"test").digest()
    assert raw[37:39] == bytes([129, 2])
    assert raw[61:63] == bytes([129, 127])
    (keys.sum() + 0.5 * values.sum()).backward()
    assert (k.grad == 1).all() and (v.grad == 0.5).all()
    with pytest.raises(ValueError):
        pack_table(keys, values * torch.nan, b"test")


def test_selection_and_evaluation_boundaries():
    stream = np.arange(64 * 17016, dtype=np.uint16)
    lanes = ap.streams(stream)
    assert lanes.shape == (56, 2049)
    assert np.array_equal(lanes[0], stream[8 * 17016 + 10241:8 * 17016 + 12290])
    with pytest.raises(ValueError):
        ap.streams(stream[:64 * 16384])


def test_parameter_matched_control_has_no_access_to_history():
    x = torch.randn(8, 32, 15)
    local = lr.inputs_for("matched_local", x)
    x[..., lr.LOCAL:] = torch.nan
    assert local.shape == x.shape
    torch.testing.assert_close(local, lr.inputs_for("matched_local", x))


def test_distillation_rejects_swapped_export(tmp_path, monkeypatch):
    import distill_prompt_table as dt

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt/manifest.json").write_bytes(b"expected")
    (tmp_path / "tokenizer").mkdir()
    tokenizer = tmp_path / "tokenizer/gbllm_bpe.v2.json"
    tokenizer.write_bytes(b"tokenizer")
    monkeypatch.setattr(dt.be, "TOKENIZER_JSON", tokenizer)

    def bridge(source, dest):
        dest.mkdir()
        (dest / "manifest.json").write_bytes(b"different")

    monkeypatch.setattr(dt.cure, "bridge_hardened_export", bridge)
    with pytest.raises(ValueError, match="not bridged"):
        dt.verified_manifest(tmp_path)
