"""Run the CPU reference tests with PYTHONPATH=training:experiments/vsa-memory."""

import argparse
import unittest
from pathlib import Path

import numpy as np
import torch

from rom_sdm import RomGlobalSdmBlock, RomLshSdmBlock


def packed(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def oracle(block, x):
    """Scalar address search, exhaustive even for product keys, and Int8 read."""
    norm = x / (np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-5)) ** 0.5
    codes = np.rint(np.clip(norm, -8, 8) / 8 * 127).astype(np.int32)
    bits = block.keys.detach().numpy() >= 0
    banks = [[packed(k) for k in bank] for bank in bits]
    values = np.clip(np.rint(block.values.detach().numpy() * 64), -127, 127).astype(int)
    if isinstance(block, RomLshSdmBlock):
        w = block.hash_weight.detach().numpy()
        t = block.threshold.numpy()
        hash_w = (w > t).astype(int) - (w < -t).astype(int)
    ids, reads = [], []
    for row in codes:
        query = packed(row[: block.d_k] >= 0)
        if isinstance(block, RomLshSdmBlock):
            b = sum(int(v >= 0) << i for i, v in enumerate(hash_w @ row))
            candidates = [
                ((query ^ key).bit_count(), b * len(banks[b]) + i)
                for i, key in enumerate(banks[b])
            ]
        else:
            candidates = [
                (
                    (query ^ (a | (b << (block.d_k // 2)))).bit_count(),
                    i * len(banks[1]) + j,
                )
                for i, a in enumerate(banks[0])
                for j, b in enumerate(banks[1])
            ]
        chosen = [index for _, index in sorted(candidates)[:4]]
        ids.append(chosen)
        a, b, c, d = values[chosen]
        reads.append(((4 * a + 2 * b + c + d + 4) // 8) / 64)
    return np.array(ids), np.array(reads)


class RomMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)
        self.blocks = [RomLshSdmBlock(), RomGlobalSdmBlock()]

    def test_hard_integer_reference(self):
        for block in self.blocks:
            with self.subTest(block=type(block).__name__):
                x = torch.cat((torch.zeros(1, 192), torch.randn(23, 192)))
                for ties in (False, True):
                    if ties:
                        with torch.no_grad():
                            block.keys.fill_(0)
                    ids, reads = oracle(block, x.numpy())
                    for training in (True, False):
                        block.train(training)
                        _, stats = block(x)
                        np.testing.assert_array_equal(stats["slot_ids"], ids)
                        np.testing.assert_array_equal(stats["read"], reads)

    def test_future_invariance(self):
        for block in self.blocks:
            x = torch.randn(3, 12, 192)
            y, _ = block(x)
            x[:, 8:] = torch.randn_like(x[:, 8:])
            changed, _ = block(x)
            torch.testing.assert_close(y[:, :8], changed[:, :8], rtol=0, atol=0)

    def test_task_and_balance_gradients(self):
        for block in self.blocks:
            for hard in (False, True):
                block.set_hard(hard)
                block.zero_grad(set_to_none=True)
                x = torch.randn(128, 192, requires_grad=True)
                y, stats = block(x)
                if isinstance(block, RomLshSdmBlock):
                    (g,) = torch.autograd.grad(
                        stats["aux_loss"], block.hash_weight, retain_graph=True
                    )
                    self.assertTrue(torch.isfinite(g).all() and g.norm() > 0)
                # Task-only gradient checks, including query via residual delta.
                ((y - x) * torch.randn_like(y)).mean().backward()
                for name, p in [("input", x), *block.named_parameters()]:
                    if not hard and name == "out.scale":
                        continue
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(
                        torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
                    )

    @torch.no_grad()
    def test_address_coverage(self):
        x = torch.randn(4096, 192)
        for block in self.blocks:
            _, stats = block(x)
            unique = stats["slot_ids"].unique().numel()
            self.assertGreater(unique, 0.95 * block.values.size(0))
            if isinstance(block, RomLshSdmBlock):
                self.assertEqual(stats["bucket"].unique().numel(), 64)
            print(f"{type(block).__name__}: {unique}/{len(block.values)} rows read")


def replacement_probe(artifacts):
    """Small frozen-trunk pilot. Random windows are sampled once per split."""
    from gbtrain_torch.export import load_hardened
    from gbtrain_torch.model import rms_norm_clip
    from torch.nn import functional as F

    torch.manual_seed(104)
    rng = np.random.default_rng(104)
    student = load_hardened(artifacts / "student_scifi_moe_d192x27", device="cpu")
    student.eval().requires_grad_(False)

    def logits(x):
        return F.linear(rms_norm_clip(x), student.embedding)

    @torch.no_grad()
    def features(split, count):
        tokens = np.load(artifacts / "ds_scifi_1024" / f"{split}.npy", mmap_mode="r")
        starts = rng.integers(0, len(tokens) - 128, size=count)
        windows = torch.tensor(
            np.stack([tokens[i : i + 129] for i in starts]).astype(np.int64)
        )
        inputs, targets = [], []
        for batch in windows.split(4):
            x = F.embedding(batch[:, :-1], student.embedding)
            x, _ = student.state_block.forward_sequence(x, student.init_state(len(x)))
            x = x.flatten(0, 1)
            for block in student.blocks[:-1]:
                x, _ = block(x)
            inputs.append(x)
            targets.append(logits(student.blocks[-1](x)[0]))
        return torch.cat(inputs), torch.cat(targets), windows[:, 1:].reshape(-1)

    train, teacher_scores, train_y = features("train", 64)
    val, base_scores, val_y = features("val", 32)
    print(
        f"intact {F.cross_entropy(base_scores, val_y):.4f}, "
        f"remove {F.cross_entropy(logits(val), val_y):.4f}",
        flush=True,
    )
    for block in [RomLshSdmBlock(), RomGlobalSdmBlock()]:
        optimizer = torch.optim.AdamW(block.parameters(), lr=0.002)
        generator = torch.Generator().manual_seed(2026)
        for _ in range(128):
            ids = torch.randint(len(train), (256,), generator=generator)
            read, stats = block(train[ids])
            predictions = logits(read)
            soft_targets = teacher_scores[ids].softmax(-1)
            ce = F.cross_entropy(predictions, train_y[ids])
            kd = F.cross_entropy(predictions, soft_targets)
            optimizer.zero_grad(set_to_none=True)
            (0.25 * ce + 0.75 * kd + stats["aux_loss"]).backward()
            optimizer.step()
        with torch.no_grad():
            read, stats = block.eval()(val)
            ce = F.cross_entropy(logits(read), val_y)
            print(
                f"{type(block).__name__}: val_ce {ce:.4f}, "
                f"{stats['slot_ids'].unique().numel()}/{len(block.values)} rows",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--test", action="store_true")
    modes.add_argument(
        "--probe", action="store_true", help="fit a final FFN replacement on CPU"
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("/home/bkase/gbllm-spark/training/artifacts"),
    )
    args = parser.parse_args()
    if args.test:
        torch.set_num_threads(1)
        unittest.main(argv=[__file__], verbosity=2)
    else:
        torch.set_num_threads(4)
        replacement_probe(args.artifacts)
