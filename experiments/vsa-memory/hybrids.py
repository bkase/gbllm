"""Wave 3 training models. Block indices follow Track B (first FFN is 0)."""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from gbtrain_torch.model import (
    GBModel,
    TernaryLinear,
    _disable_autocast,
    act_fake_quant,
    quantize_act_int8,
    rms_norm_clip,
)
from hopfield_mem import (
    BinaryHopfieldMemory,
    HopfieldConfig,
    HopfieldReadHead,
    SharedKVReader,
    _binary_project,
    _exact_int8_proj,
    _norm_inputs,
    empty_cache,
    sign_ste,
)
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from vsa_state import (
    EXT_DECAY_RATES,
    StateSpec,
    VSAStateBlock,
    band_affine_scan,
    base_config,
    build_band_decay,
    exact_hard_preact,
)


@dataclass(frozen=True)
class HybridConfig:
    n_blocks: int = 5
    n_experts: int = 8
    state: str = "extended"
    cache_len: int = 64
    # None disables Hopfield. Context writes use the residual at this read site.
    first_read: int | None = 2
    second_read: int | None | Literal["auto"] = "auto"
    token_kv: bool = False
    direct_reads: bool = False
    n_recency_heads: int = 2
    n_content_heads: int = 2
    use_copy_pointer: bool = False

    def __post_init__(self):
        if self.n_blocks not in (4, 5, 6) or self.n_experts not in (
            1,
            8,
            16,
            24,
            25,
            26,
            27,
        ):
            raise ValueError("unsupported block/expert count")
        if self.second_read == "auto":
            object.__setattr__(
                self,
                "second_read",
                min(4, self.n_blocks - 1) if self.first_read is not None else None,
            )
        if self.direct_reads and not self.token_kv:
            raise ValueError("direct reads require token KV")
        if self.state not in ("mt4", "extended", "a1c", "a2"):
            raise ValueError("unknown state")
        if self.cache_len not in (64, 128):
            raise ValueError("expected a 64- or 128-slot ring")
        if (
            min(self.n_recency_heads, self.n_content_heads) < 0
            or self.n_recency_heads + self.n_content_heads != 4
        ):
            raise ValueError("the two head counts must partition four heads")
        if self.first_read is None:
            if self.second_read is not None or self.token_kv:
                raise ValueError("memory disabled but reader or token writer requested")
        elif not 0 <= self.first_read < self.n_blocks:
            raise ValueError("first read outside stack")
        if (
            self.second_read is not None
            and not self.first_read < self.second_read < self.n_blocks
        ):
            raise ValueError("second read must be later in the stack")


class SplitBias(nn.Module):
    """Train just the recency rows. Both floating and integer readers see zero padding."""

    def __init__(self, rows, total):
        super().__init__()
        self.rows = rows
        self.total = total

    def right_inverse(self, full):
        return full[: self.rows].clone()

    def forward(self, learned):
        return F.pad(learned, (0, 0, 0, self.total - self.rows))


class DirectReader(HopfieldReadHead):
    """Content query from residual signs, Int8 read added to a fixed 48-lane group."""

    def __init__(self, cfg, second):
        super().__init__(192, cfg, False, False)
        del self.W_q, self.W_o
        self.offset = 48 if second else 0

    def set_qat(self, weights, acts):
        self._qat_weights = weights
        self._qat_acts = acts

    def forward(self, x, context):
        raw = x.roll(-self.offset, dims=-1) if self.offset else x
        q = sign_ste(raw) if self.binary else raw.clamp(-1, 1)
        value = self.retrieve(q, *context)
        return x + F.pad(value, (self.offset, 192 - self.offset - 48))


def copy_config():
    from copy_pointer import CopyPointerConfig

    return CopyPointerConfig(cache_len=64, key_bits=128, tied_qk=True, topk=8)


class HybridState(NamedTuple):
    h: torch.Tensor
    cache: tuple
    copy: object | None


class HybridModel(GBModel):
    def __init__(self, design: HybridConfig):
        cfg = base_config(
            n_blocks=design.n_blocks,
            n_experts=design.n_experts,
            router_temperature=8.0,
            router_st_gate=True,
            lambda_balance=0.04,
        )
        super().__init__(cfg)
        self.design = design
        if design.state == "extended":
            self.state_block.decay.copy_(
                build_band_decay(cfg.state_slots, EXT_DECAY_RATES)
            )
        if design.state in ("a1c", "a2"):
            self.state_block = VSAStateBlock(
                cfg.d_model, StateSpec(kind=design.state, write_frac=0.25)
            )
        self.hcfg = HopfieldConfig(
            cache_len=design.cache_len,
            n_heads=4,
            use_recency_bias=bool(design.n_recency_heads),
            hopfield_after_blocks=(
                () if design.first_read is None else (design.first_read,)
            ),
            shared_kv_read_after_blocks=(
                () if design.second_read is None else (design.second_read,)
            ),
        )
        self.writer = None
        self.readers = nn.ModuleDict()
        if design.first_read is not None:
            if design.token_kv:
                self.token_keys = nn.Embedding(cfg.vocab, self.hcfg.key_bits)
                self.token_values = nn.Embedding(cfg.vocab, self.hcfg.val_dim)
                self.readers[str(design.first_read)] = self.make_reader(False)
            else:
                self.writer = BinaryHopfieldMemory(cfg.d_model, self.hcfg)
            if design.second_read is not None:
                self.readers[str(design.second_read)] = self.make_reader(True)
        for layer in self.memory_layers():
            if design.n_recency_heads in (1, 2, 3):
                head = layer if isinstance(layer, DirectReader) else layer.read
                parametrize.register_parametrization(
                    head, "recency_bias", SplitBias(design.n_recency_heads, 4)
                )
        self.pointer = None
        if design.use_copy_pointer:
            from copy_pointer import BinaryCopyPointerCache

            self.pointer = BinaryCopyPointerCache(cfg.d_model, copy_config())
        self._seed_threshold()

    def make_reader(self, second):
        if self.design.direct_reads:
            return DirectReader(self.hcfg, second)
        return SharedKVReader(self.cfg.d_model, self.hcfg)

    def memory_layers(self):
        return ([self.writer] if self.writer is not None else []) + list(
            self.readers.values()
        )

    @torch.no_grad()
    def _seed_threshold(self):
        # A2 otherwise seeds from its first sequence, including future positions.
        if self.design.state == "a2" and not self.state_block.thr_ready.item():
            normed = rms_norm_clip(self.embedding)
            codes = None
            if self.cfg.qat_acts:
                codes = quantize_act_int8(normed).float()
                normed = act_fake_quant(normed)
            self.state_block._update_threshold(
                exact_hard_preact(self.state_block.key, normed, codes)
            )

    def set_qat(self, weights, acts):
        super().set_qat(weights, acts)
        for layer in self.memory_layers():
            layer.set_qat(weights, acts)
        if self.pointer is not None:
            self.pointer.set_qat(weights, acts)
        self._seed_threshold()

    @torch.no_grad()
    def calibrate_ternary_scales(self, delta_frac=0.7):
        for layer in self.modules():
            if isinstance(layer, TernaryLinear):
                layer.calibrate(delta_frac)

    def init_state(self, batch, device=None):
        h = super().init_state(batch, device)
        cache = (
            empty_cache(batch, self.hcfg, h.device)
            if self.design.first_read is not None
            else ()
        )
        copy = (
            self.pointer.init_state(batch, h.device)
            if self.pointer is not None
            else None
        )
        return HybridState(h, cache, copy)

    def _token_cache(self, ids, cache):
        raw = self.token_keys(ids)
        keys = sign_ste(raw) if self.cfg.qat_weights else raw.clamp(-1, 1)
        values = self.token_values(ids)
        if self.cfg.qat_acts:
            values = act_fake_quant(values)
        return self._append(cache, keys, values)

    def _append(self, cache, keys, values):
        old_k, old_v, valid = cache
        k = torch.cat((old_k, keys), 1)
        v = torch.cat((old_v, values), 1)
        length = self.hcfg.cache_len
        return (
            k[:, -length:],
            v[:, -length:],
            (valid + keys.size(1)).clamp_max(length),
        ), (k, v, valid)

    @torch.no_grad()
    def prefill(self, ids, state=None):
        """Return the last prompt logit and carried state. Skip unused prefix reads."""
        if self.training:
            raise RuntimeError("prefill requires eval mode")
        if ids.size(1) == 0:
            raise ValueError("empty prompt")
        if ids.size(1) == 1:
            return self(ids, state)[:2]
        prefix = ids[:, :-1].long()
        if state is None:
            state = self.init_state(ids.size(0), ids.device)
        with _disable_autocast(ids.device.type):
            if self.pointer is not None:
                # Keys depend on pre-head residuals, including both Hopfield reads.
                x, h, cache, _ = self._trunk(prefix, state)
                _, copy = self.pointer(x, prefix, state.copy)
                return self(ids[:, -1:], HybridState(h, cache, copy))[:2]
            x = F.embedding(prefix, self.embedding)
            sb = self.state_block
            cache = state.cache
            if self.writer is None:
                normed, codes = _norm_inputs(
                    x, self.cfg.qat_acts, self.cfg.qat_acts and self.cfg.qat_weights
                )
                delta = sb.state_in(normed)
                if isinstance(sb, VSAStateBlock):
                    a, b, _ = sb._write_terms(
                        normed, delta, codes.float() if codes is not None else None
                    )
                    seq = band_affine_scan(b, state.h, sb.decay, a, sb.roller)
                else:
                    seq = sb._scan_parallel(delta, state.h)
                h = seq[:, -1]
                if self.design.token_kv:
                    cache, _ = self._token_cache(prefix, cache)
            else:
                x, h = sb.forward_sequence(x, state.h)
                for block in self.blocks[: self.design.first_read + 1]:
                    flat, _ = block(x.flatten(0, 1))
                    x = flat.reshape_as(x)
                writer = self.writer
                head = writer.read
                normed, codes = _norm_inputs(x, self.cfg.qat_acts, head.hard)
                k = _binary_project(writer.W_k, normed, codes, self.hcfg, head.binary)
                if head.hard:
                    v = _exact_int8_proj(writer.W_v, codes)
                else:
                    v = writer.W_v(normed)
                    if self.cfg.qat_acts:
                        v = act_fake_quant(v)
                cache, _ = self._append(cache, k, v)
            return self(ids[:, -1:], HybridState(h, cache, None))[:2]

    def _trunk(self, ids, state):
        x, h = self.state_block.forward_sequence(
            F.embedding(ids, self.embedding), state.h
        )
        cache, context = state.cache, None
        if self.design.token_kv:
            cache, context = self._token_cache(ids, cache)
        totals = []
        for index, block in enumerate(self.blocks):
            flat, stats = block(x.flatten(0, 1))
            x = flat.reshape_as(x)
            if stats is not None:
                totals.append(stats)
            if index == self.design.first_read and self.writer is not None:
                x, cache, context = self.writer(x, cache)
            if str(index) in self.readers:
                x = self.readers[str(index)](x, context)
        return x, h, cache, totals

    def forward(self, ids, state=None):
        with _disable_autocast(ids.device.type):
            ids = ids.long()
            if state is None:
                state = self.init_state(ids.size(0), ids.device)
            x, h, cache, totals = self._trunk(ids, state)
            logits = F.linear(rms_norm_clip(x), self.embedding)
            copy = state.copy
            if self.pointer is not None:
                delta, copy = self.pointer(x, ids, copy)
                logits = logits + delta
            aux = logits.new_zeros(())
            if totals:
                aux = self._aux_from_totals(
                    *(
                        torch.stack([s[key].sum(0) for s in totals])
                        for key in ("onehot", "probs", "zloss")
                    ),
                    ids.numel(),
                )
            return logits, HybridState(h, cache, copy), aux
