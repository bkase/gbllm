"""Fast startup, mixed-context training and paired scoring contracts."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import refine_fast as rf
import score_fast as sf
from hybrids import HybridModel, HybridState


def test_table_round_trip_and_rejections():
    keys = torch.tensor([-1., 1.] * 96).repeat(1024, 1)
    values = ((torch.arange(1024 * 48) % 255 - 127).float() * 8 / 127).reshape(1024, 48)
    raw = rf.pack_table(keys, values, b"manifest")
    assert raw[37] == 0xaa
    decoded = rf.unpack_table(raw, b"manifest", "cpu")
    assert torch.equal(decoded[0], keys)
    # Division on CPU can differ by one ULP from the reciprocal multiply on CUDA.
    assert torch.allclose(decoded[1], values, atol=0., rtol=1.2e-7)
    assert rf.pack_table(*decoded, b"manifest") == raw
    for data, manifest in ((raw[:-1], b"manifest"), (raw, b"other"),
                           (raw[:-1] + bytes([128]), b"manifest")):
        with pytest.raises(ValueError):
            rf.unpack_table(data, manifest, "cpu")


class Trace:
    _append = HybridModel._append
    hcfg = SimpleNamespace(cache_len=3)
    embedding = torch.arange(16.).reshape(16, 1)
    state_block = SimpleNamespace(forward_sequence=lambda x, h: (x, h + x.sum(1)))

    def init_state(self, batch, device):
        cache = torch.zeros(batch, 3, 1)
        return HybridState(torch.zeros(batch, 1), (cache, cache, torch.zeros(batch).long()), None)

    def __call__(self, ids, state=None):
        return ids, state


def test_last_prompt_token_is_processed_once_and_only_prefix_is_cached():
    inputs = torch.tensor([[2, 4, 5, 1, 9], [3, 1, 7, 1, 8]])
    model = Trace()
    table = (model.embedding, -model.embedding)
    suffix, state = rf.fast_forward(model, inputs, 3, table)
    assert torch.equal(suffix, inputs[:, 2:])
    assert state.h.tolist() == [[6], [4]]
    k, v, valid = state.cache
    assert valid.tolist() == [2, 2]
    assert k.squeeze(-1).tolist() == [[0, 2, 4], [0, 3, 1]]
    assert torch.equal(v, -k)
    assert rf.fast_forward(model, inputs, 1, None) == (inputs, None)
    for length in (0, 5):
        with pytest.raises(ValueError):
            rf.fast_forward(model, inputs, length, table)


@pytest.mark.parametrize("length", [1, 3])
def test_objective(length):
    logits = torch.zeros(2, 6, 3, requires_grad=True)
    teacher = torch.arange(36.).reshape_as(logits) * 0.7
    targets = torch.zeros(2, 6, dtype=torch.long)
    inputs = torch.zeros(2, 5 + length, dtype=torch.long)
    aux = torch.tensor(0.2)
    args = (teacher, inputs, targets, torch.zeros(3, dtype=torch.bool), length, aux)
    total, ce, early, kl, repeat = rf.objective(logits, *args)
    kl_ref = F.kl_div((logits / 2).log_softmax(-1), (teacher / 2).softmax(-1),
                       reduction="sum") * 4 / 12
    assert torch.allclose(kl, kl_ref)
    assert torch.allclose(ce, torch.tensor(3.).log()) and early == ce and repeat == 0
    assert torch.allclose(total, ce + 0.45 * kl_ref + aux + (0.35 * early if length > 1 else 0))
    total.backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad != 0).any()
    assert torch.allclose(logits.grad[:, 0], logits.grad[:, -1]) == (length == 1)
    with pytest.raises(ValueError, match="nonfinite"):
        rf.objective(logits * float("nan"), *args)


def test_selection_and_stream_guard():
    data = np.repeat(np.arange(64, dtype=np.uint16), 17016)
    selection = rf.selection_rows(data, "cpu")
    assert selection.shape == (8, 16384) and selection.unique().tolist() == list(range(8, 16))
    with pytest.raises(ValueError):
        rf.selection_rows(data[:200], "cpu")
    baseline = dict(control=dict(all=2.), stream=1.8)
    candidate = dict(control=dict(all=1.), stream=1.81)
    assert not rf.eligible(candidate, baseline)
    candidate["stream"] = 1.804
    assert rf.eligible(candidate, baseline)
    assert rf.opening_positions(torch.tensor([9, 0, 9, 1, 9]), 9, 2).tolist() == [1, 3]


class Bytes:
    def encode(self, text):
        return [255] if text == "\n\n" else list(text.encode())

    def token_bytes(self, token):
        return bytes([token])


def test_prompts_cannot_cross_lanes_or_keyboard_limit():
    lanes = np.zeros((3, 46), dtype=np.uint16)
    lanes[:, 0] = 255
    lanes[0, 1:23] = list(b"a" * 20 + b" b")
    lanes[1, 1:23] = list(b"a" * 21 + b" ")
    lanes[2, 1:4] = list(b"a@ ")
    lanes[2, -2] = 255
    groups = sf.prompt_rows(lanes, Bytes())
    assert list(groups) == [20] and len(groups[20]) == 1
    lane, row = groups[20][0]
    assert lane == 0 and len(row) == 44 and row[20] == 32


def test_paired_lane_weighting_and_mismatch():
    a = np.array([[1., 1., 0.], [3., 6., 3.]])
    ref = np.array([[1., 2., 1.], [3., 9., 2.]])
    result = sf.summary({"all": a}, {"all": ref})["all"]
    assert result == dict(count=4, ce=1.75, top1=0.75, lower_ce_lanes=2, delta_ce_ci95=[-1., -1.])
    with pytest.raises(ValueError, match="mismatched"):
        sf.summary({"all": a}, {"all": ref[::-1]})


def test_real_qat_gradient_through_short_prompt():
    # A real hard-QAT forward must connect both parts of the table and the student.
    torch.manual_seed(7)
    model = HybridModel(rf.cure.DESIGN)
    model.set_qat(True, True)
    rf.freeze_projections(model)
    assert model.embedding.requires_grad
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.endswith(".weight"))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert model.writer.W_v.scale.requires_grad
    assert all(n == "embedding" or n.endswith((".scale", ".log_beta", ".recency_bias.original"))
               for n in trainable)
    assert any(n.endswith(".log_beta") for n in trainable)
    assert any(n.endswith(".recency_bias.original") for n in trainable)
    keys = torch.randn(1024, 192, requires_grad=True)
    values = torch.randn(1024, 48, requires_grad=True)
    rows = torch.randint(1024, (3, 12))
    logits, _, _ = rf.fast_forward(model, rows[:, :-1], 6, rf.quantize(keys, values))
    assert logits.shape == (3, 6, 1024)
    rf.nll(logits, rows[:, 6:]).mean().backward()
    for parameter in (model.embedding, keys, values):
        grad = parameter.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    # Future targets cannot modify the lookup table through their own IDs.
    unused = ~torch.isin(torch.arange(1024), rows[:, :5].contiguous())
    assert not keys.grad[unused].any() and not values.grad[unused].any()


def test_prompt_recall_masks_and_weight():
    x = torch.tensor([[0, 1, 2, 0, 1, 2]])
    y = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([True, False, True, True])
    logits = torch.zeros(1, 4, 4)
    loss, ce, _, _, repeat = rf.objective(logits, logits, x, y, mask, 3, torch.tensor(0.), True)
    # Only 0 occurs in a lookup slot and is content. 2 is processed normally.
    assert torch.allclose(repeat, ce / 4)
    assert torch.allclose(loss, ce * 1.35 + 8 * repeat)


def test_paired_digest_checks_lane_order_boundary_and_ids():
    rows = [(0, [1, 2, 3]), (1, [3, 2, 1])]
    original = sf.sample_hash({2: rows})
    for altered in ({2: rows[::-1]}, {1: rows}, {2: [(1, rows[0][1]), rows[1]]},
                    {2: [(0, [1, 2, 4]), rows[1]]}):
        assert sf.sample_hash(altered) != original


def test_name_scores_use_full_vocab_probabilities():
    from probe_fast_names import name_scores
    logits = torch.tensor([[4., 1., 5.], [0., 8., 1.]])
    scores = name_scores(logits, [0, 1])
    assert scores["best_name"] == 2 and scores["best_token"] == 1
    assert scores["mean_probability"] == pytest.approx(logits.softmax(1).diagonal().mean().item())


def test_distant_weight_only_scales_repeat_contribution():
    row = torch.arange(66)[None] % 67
    row[0, -1] = 0
    logits = torch.zeros(1, 65, 67)
    mask = torch.arange(67) == 0
    args = (logits, logits, row[:, :-1], row[:, 1:], mask, 1, torch.tensor(0.))
    total, ce, _, _, raw = rf.objective(*args, recall_weight=2.5)
    disabled, _, _, _, diagnostic = rf.objective(*args, recall_weight=0.)
    assert torch.allclose(raw, ce / 65)
    assert diagnostic == raw and disabled == ce
    assert torch.allclose(total, ce + 2.5 * raw)


def test_all_windows_stay_within_their_evaluation_slice():
    width = 17016
    data = np.arange(64 * width, dtype=np.int64)
    groups = dict(sf.suite(data, Bytes()))
    for name, start, end in (("fixed_6", 8192, 9216), ("fixed_12", 9216, 10240),
                             ("continuous", width - 2049, width)):
        pairs, = groups[name].values()
        assert set(i for i, _ in pairs) == set(range(48))
        for i, row in pairs:
            offset = (16 + i) * width
            assert offset + start <= row[0] < row[-1] < offset + end


def test_name_probe_requires_one_changed_lookup_slot():
    from probe_fast_names import validate_case
    prompts = ["Hey Mia!", "Hey Leo!"]
    rows = np.array([[0, 1, 3, 4], [0, 2, 3, 4]])
    ids = [1, 2]
    validate_case(prompts, rows, rows[:, :3], ids)
    for bad in ((["x" * 21, "x"], rows, rows[:, :3], ids),
                (prompts, rows, rows[:, :2], ids),
                (prompts, rows, rows[:, :3], ids[::-1]),
                (prompts, rows, rows[::-1, :3], ids),
                (prompts, np.column_stack((rows, ids)), rows[:, :3], ids),
                (prompts, np.pad(rows, ((0, 0), (0, 23))), rows[:, :3], ids)):
        with pytest.raises(ValueError, match="one lookup"):
            validate_case(*bad)


def test_lookup_metric_excludes_final_prompt_id():
    masks = sf.repeat_masks(np.array([[1, 2, 3, 1, 2, 3, 4]]), 3, np.arange(5) != 2)
    assert masks["prompt_content"].tolist() == [[True, False, True, False]]
    assert masks["lookup_content"].tolist() == [[True, False, False, False]]
