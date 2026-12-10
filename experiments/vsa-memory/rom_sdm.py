"""Read-only SDM residual blocks. Input [..., d_model], output (residual, stats).

The query is the sign of the first d_k normalized channels. The preceding
learned residual layers can change this basis without a dense query projection.
Hard retrieval ranks by Hamming distance, then by ascending ROM address.
The torch path models packed XOR/popcount by an equivalent bipolar dot product.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gbtrain_torch.model import (
    TernaryLinear,
    _disable_autocast,
    quantize_act_int8,
    rms_norm_clip,
    ternarize_ste,
)


def _hard_with_grad(hard, surrogate):
    return hard.detach() + (surrogate - surrogate.detach())


def _sign(x):
    return _hard_with_grad(torch.where(x >= 0, 1.0, -1.0), x.clamp(-1, 1))


def _top4(score):
    # Stable ties preserve input order. Product candidates arrive in score
    # order and are explicitly re-sorted by address before this step.
    return score.argsort(dim=-1, descending=True, stable=True)[..., :4]


class _RomMemory(nn.Module):
    def __init__(self, d_model, d_k, d_v, slots, hard):
        super().__init__()
        if not (0 < d_k <= d_model and d_v > 0):
            raise ValueError("require 0 < d_k <= d_model and d_v > 0")
        self.d_model, self.d_k, self.d_v = d_model, d_k, d_v
        self.values = nn.Parameter(torch.randn(slots, d_v) * 0.25)
        self.out = TernaryLinear(d_model, d_v, qat=hard)
        self.out.calibrate()
        self.hard = hard

    def set_hard(self, hard=True):
        """Call out.calibrate() before switching from FP projection training."""
        self.hard = hard
        self.out.set_qat(hard)

    def forward(self, x):
        with _disable_autocast(x.device.type):
            if x.shape[-1] != self.d_model:
                raise ValueError("wrong residual width")
            rows = x.float().reshape(-1, self.d_model)
            norm = rms_norm_clip(rows)
            if self.hard:
                codes = quantize_act_int8(norm).float()
                # Work in integer units through the sign decision (zero -> +1).
                routes = _hard_with_grad(codes, norm * (127 / 8))
                query = _sign(routes[:, : self.d_k] * (8 / 127))
            else:
                routes = norm
                query = _sign(norm[:, : self.d_k])
            ids, scores, gate, stats = self._lookup(query, routes)
            selected = self.values[ids]
            if self.hard:
                # Rank weights (4,2,1,1)/8. Signed arithmetic shift, nearest
                # ties toward +infinity, also for negative value sums.
                weights = scores.new_tensor([4, 2, 1, 1])
                codes = (selected.detach() * 64).round().clamp(-127, 127)
                hard_read = ((codes * weights[:, None]).sum(1) + 4).div(8).floor() / 64
                read = hard_read
                if self.training:
                    soft = F.softmax(scores / math.sqrt(self.d_k), dim=-1)
                    probs = _hard_with_grad(weights / 8, soft)
                    value_ste = _hard_with_grad(
                        codes / 64, selected.clamp(-127 / 64, 127 / 64)
                    )
                    read = _hard_with_grad(
                        hard_read, (probs[..., None] * value_ste).sum(1)
                    )
            else:
                soft = F.softmax(scores / math.sqrt(self.d_k), dim=-1)
                read = (soft[..., None] * selected).sum(1)
            stats.update(slot_ids=ids.detach(), read=read.detach())
            return (rows + self.out(read) * gate).reshape_as(x), stats


class RomLshSdmBlock(_RomMemory):
    """Hard single-bucket dispatch with a training-only joint hash surrogate."""

    def __init__(
        self, d_model=192, d_k=128, d_v=48, hash_bits=6, keys_per_bucket=32, hard=True
    ):
        if hash_bits not in (6, 7) or keys_per_bucket < 4:
            raise ValueError(
                "require a 6/7-bit router and at least four keys per bucket"
            )
        buckets = 1 << hash_bits
        super().__init__(d_model, d_k, d_v, buckets * keys_per_bucket, hard)
        self.keys = nn.Parameter(torch.randn(buckets, keys_per_bucket, d_k) * 0.5)
        self.hash_weight = nn.Parameter(
            torch.randn(hash_bits, d_model) / math.sqrt(d_model)
        )
        self.register_buffer(
            "threshold", self.hash_weight.detach().abs().mean(1, keepdim=True) * 0.7
        )
        powers = 1 << torch.arange(hash_bits)
        self.register_buffer("powers", powers)
        self.register_buffer(
            "bit_table", (torch.arange(buckets)[:, None] & powers).ne(0).float()
        )

    def _lookup(self, query, routes):
        weight = (
            ternarize_ste(self.hash_weight, self.threshold)
            if self.hard
            else self.hash_weight
        )
        logits = F.linear(routes, weight)
        bucket = (logits.ge(0).long() * self.powers).sum(-1)
        stats = {"bucket": bucket.detach(), "aux_loss": routes.new_zeros(())}
        gate = 1
        if self.training and bucket.numel():
            if self.hard:
                logits = logits * (8 / (127 * math.sqrt(self.d_model)))
            # Independent Bernoulli bits define normalized joint probabilities.
            logp = (
                F.logsigmoid(-logits).sum(-1, keepdim=True) + logits @ self.bit_table.T
            )
            freq = torch.bincount(bucket, minlength=len(self.keys)) / bucket.numel()
            balance = len(freq) * (freq * logp.exp().mean(0)).sum()
            marginal = logits.sigmoid().mean(0).clamp(1e-6, 1 - 1e-6)
            bit_kl = (
                marginal * (2 * marginal).log()
                + (1 - marginal) * (2 * (1 - marginal)).log()
            ).mean()
            stats.update(
                aux_loss=0.01 * balance + 0.01 * bit_kl,
                balance=balance.detach(),
                bit_kl=bit_kl.detach(),
            )
            selected = logp.gather(1, bucket[:, None])
            gate = _hard_with_grad(torch.ones_like(selected), selected)

        # Group by physical bucket. Sign and compare only the keys needed for
        # that bucket, with no token-by-bucket-by-key intermediate.
        order = bucket.argsort()
        counts = torch.bincount(bucket, minlength=len(self.keys)).tolist()
        groups = query[order].split(counts)
        group_scores = [
            group @ _sign(self.keys[i]).T
            for i, group in enumerate(groups)
            if len(group)
        ]
        if group_scores:
            scores = torch.cat(group_scores)
        else:
            scores = query.new_empty((0, self.keys.size(1)))
        scores = scores[order.argsort()]
        local = _top4(scores)
        return (
            bucket[:, None] * self.keys.size(1) + local,
            scores.gather(1, local),
            gate,
            stats,
        )


class RomGlobalSdmBlock(_RomMemory):
    """Two binary half-key dictionaries addressing one row-major value table."""

    def __init__(self, d_model=192, d_k=128, d_v=48, subkeys=32, hard=True):
        if d_k % 2 or subkeys < 4:
            raise ValueError("require even key width and at least four keys per half")
        super().__init__(d_model, d_k, d_v, subkeys * subkeys, hard)
        self.keys = nn.Parameter(torch.randn(2, subkeys, d_k // 2) * 0.5)

    def _lookup(self, query, routes):
        halves = query.chunk(2, dim=1)
        scores = [q @ _sign(keys).T for q, keys in zip(halves, self.keys)]
        left, right = [_top4(s) for s in scores]
        pair = (left[:, :, None] * self.keys.size(1) + right[:, None, :]).flatten(1)
        score = (
            scores[0].gather(1, left)[:, :, None]
            + scores[1].gather(1, right)[:, None, :]
        ).flatten(1)
        order = pair.argsort(dim=1)
        score = score.gather(1, order)
        best = _top4(score)
        return (
            pair.gather(1, order.gather(1, best)),
            score.gather(1, best),
            1,
            {"aux_loss": query.new_zeros(())},
        )
