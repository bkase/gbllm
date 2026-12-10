"""Wave 3 CPU checks, budget listing and opt-in training through the shared harness."""

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import cost_model as cm
from harness import run_experiment, verify_causality_and_parity
from hybrids import HybridConfig, HybridModel, copy_config

split = HybridConfig()
token = replace(split, first_read=0, token_kv=True)
fast = replace(token, direct_reads=True)
max_iq = replace(split, n_blocks=6, cache_len=128)
PRESETS = {
    "b5_control": replace(split, state="mt4", first_read=None, second_read=None),
    "b5_decay": replace(split, first_read=None, second_read=None),
    "b5_recent": replace(split, n_recency_heads=4, n_content_heads=0),
    "b5_content": replace(split, n_recency_heads=0, n_content_heads=4),
    "b5_split": split,
    "b5_split128": replace(split, cache_len=128),
    "b5_a0": replace(split, first_read=0),
    "b5_token": token,
    "b5_fast": fast,
    "b5_fast_copy": replace(fast, use_copy_pointer=True),
    "b5_a1c": replace(fast, state="a1c"),
    "b5_a2": replace(fast, state="a2"),
    "b6_max": max_iq,
    "fast_e16": replace(fast, n_experts=16),
    "fast_e27": replace(fast, n_experts=27),
    "max_e16": replace(max_iq, n_experts=16),
    "max_e26": replace(max_iq, n_experts=26),
}


def budget(c):
    """Compose cost_model kernels for this geometry. Times are estimates at full occupancy."""
    calib = "e27" if c.n_experts >= 25 else "e16"
    m = cm.MEASURED[calib]
    mc = banks = wram = sram = tables = 0
    prefix = m["prefill_intermediate"]
    spare = cm.EMB_ROW_SPARE
    if c.state == "a1c":
        mc, banks, wram, _, _ = cm.a1_vsa_bipolar()
        prefix += 192 * 4 * cm.ROTATE_PER_BYTE + 4 * 30
        spare -= 48
    elif c.state == "a2":
        # vsa_state decays ALL lanes and halves the decay on active lanes.
        # Fold signed delta into state_in. Estimate decode + a 4-byte shift.
        mc = 192 * cm.TRIT_DECODE_PER_SLOT + 48 * 16
        prefix += mc
        spare -= 48

    reads = int(c.first_read is not None) + int(c.second_read is not None)
    if reads:
        sram = c.cache_len * 72
        pages = math.ceil(sram / cm.SRAM_BANK_BYTES)
        write = 72 * cm.COPY_PER_BYTE + 40 + cm.RAMB_SWITCH_ROUNDTRIP
        # A base call charges one write + one complete read, shared input LUT.
        qk = "token_only" if c.direct_reads else "x_proj_shared"
        for r in range(reads):
            deep_writer = r == 0 and not c.token_kv
            cycles, rom, _, _, _ = cm.b_hopfield(
                L=c.cache_len,
                heads=4,
                key_bits=48,
                dv_per_head=12,
                read="softmax",
                qk_source="x_proj_separate" if deep_writer else qk,
                v_source="x_proj" if deep_writer else "precomputed",
                out="direct" if c.direct_reads else "proj",
            )
            if r:
                cycles -= write
            if c.direct_reads:
                # Direct adds 48 lanes, query uses 192 sign tests / packed bits.
                cycles += 192 * 12 - (192 - 48) * cm.I24_ADD_PER_ELEM
            else:
                # Residual changes after each insertion. Build a fresh norm and LUT.
                cycles += cm.FFN_NORM24 + cm.FFN_LUT_UP
            # Buffer int16 scores for z_max, revisit them and then stream values.
            cycles += c.cache_len * 4 * 10 + pages * cm.RAMB_SWITCH_ROUNDTRIP
            mc += cycles
            banks += rom
        if c.token_kv:
            # Reserve whole spill banks; copy row padding plus overflow table.
            banks += math.ceil(max(0, 72 - spare) * 1024 / cm.BANK_BYTES)
            mc += 30  # ROM bank select and restore allowance
            prefix += write + 30
        else:
            block = (
                m["ffn_block_mean"]
                - cm.router_mcycles(cm.m_e(calib))
                + cm.router_mcycles(c.n_experts)
            )
            prefix += (
                m["state_out_matvec"]
                + m["state_out_ep_resid"]
                + (c.first_read + 1) * block
            )
            prefix += cm.FFN_NORM24 + cm.FFN_LUT_UP + 192 * (cm.TMAC_ROW_192 + 10)
            prefix += 48 * (cm.TMAC_ROW_192 + cm.UP_EP_PER_ROW) + write
            if c.state == "a1c":
                prefix += cm.a1_vsa_bipolar()[0] - (
                    192 * 4 * cm.ROTATE_PER_BYTE + 4 * 30
                )
        # Query, 16-bit scores, i24 value accumulators, ring metadata, popcount code.
        # Same scratch for both readers. Lay out whole slots within SRAM banks.
        wram += 24 + 2 * 4 * c.cache_len + 48 * 3 + 16 + 256
        tables = 512 + reads * (4 + c.n_recency_heads * c.cache_len)
        banks += 1  # reserve a switchable bank for memory kernel code
    if c.use_copy_pointer:
        from copy_pointer import copy_pointer_budget

        cc = copy_config()
        ptr = copy_pointer_budget(cc)
        wram += ptr["wram_bytes_total"]
        # Top-8 list fits the time-shared Hopfield score scratch.
        if not reads:
            wram += 80
        tables += ptr["rom_table_bytes"] - (512 if reads else 0)
        banks += (ptr["rom_proj_bytes_2bit"] + 2 * cc.key_bits) / cm.BANK_BYTES
        banks += 0 if reads else 1
        # Reuse the final norm. Build the tied Q/K input LUT and scan one WRAM ring.
        ptr_mc = cm.FFN_LUT_UP + cc.key_bits * (cm.TMAC_ROW_192 + 10)
        ptr_mc += ptr["xor_popcount_byte_ops_per_token"] * cm.XOR_POPCNT_PER_BYTE
        ptr_mc += cc.cache_len * (
            cm.SCORE_OVERHEAD_PER_HEAD + 4 + cc.topk * cm.TOPK_SCAN_PER_ENTRY
        )
        ptr_mc += cc.topk * (
            cm.EXP_BIAS_PER_SCORE + cm.NORMALIZE_DIV + cm.I24_ADD_PER_ELEM
        )
        ptr_mc += ptr["slot_bytes"] * cm.COPY_PER_BYTE + 40
        mc += ptr_mc
        # Full trunk incl. Hopfield reads and pointer lookup. Omit vocabulary head/sampling.
        block = (
            m["ffn_block_mean"]
            - cm.router_mcycles(cm.m_e(calib))
            + cm.router_mcycles(c.n_experts)
        )
        prefix = (
            m["prologue_emb"]
            + m["state_update"]
            + m["state_out_matvec"]
            + m["state_out_ep_resid"]
            + c.n_blocks * block
            + m["final_norm"]
            + mc
        )
    result = cm.evaluate(
        cm.Arch("hybrid", c.n_experts, c.n_blocks, calib, banks, mc), wram, sram
    )
    result.update(
        design=asdict(c),
        calibration=calib,
        rom0_table_bytes=tables,
        fits_rom0=tables <= cm.BANK0_FREE[calib],
        fits_sram32=math.ceil(sram / cm.SRAM_BANK_BYTES) <= 3,
        prefix_mcycles=round(prefix),
        prompt_seconds={
            p: round(((p - 1) * prefix + result["mcycles_per_tok"]) / cm.M_PER_SEC, 3)
            for p in (6, 15)
        },
    )
    return result


def verify_budget(c):
    b = budget(c)
    if not all(
        b[k] for k in ("fits_512_banks", "fits_wram", "fits_sram32", "fits_rom0")
    ):
        raise ValueError(f"Hybrid exceeds DMG budget: {b}")
    assert b["sram_bytes"] == (c.cache_len * 72 if c.first_read is not None else 0)
    return b


def tests():
    torch.set_num_threads(1)
    cm.self_test()
    for c in PRESETS.values():
        verify_budget(c)
    cases = [replace(split, n_blocks=b, n_experts=e) for b in (5, 6) for e in (1, 8)]
    cases += [
        replace(c, n_experts=1)
        for c in (
            fast,
            PRESETS["b5_fast_copy"],
            PRESETS["b5_a1c"],
            PRESETS["b5_a2"],
            token,
            max_iq,
            PRESETS["b5_control"],
        )
    ]
    cases.append(HybridConfig(n_blocks=4, n_experts=1))
    counts = {
        (5, 1): 1_150_392,
        (5, 8): 6_339_192,
        (6, 1): 1_298_424,
        (6, 8): 7_524_984,
    }
    for c in cases:
        torch.manual_seed(0)
        model = HybridModel(c)
        gates = verify_causality_and_parity(model, seq_len=8, device="cpu", atol=1e-4)
        assert gates["hard_qat"] and gates["min_input_effect"] > 0 and gates["ok"], (
            c,
            gates,
        )
        assert max(gates["parity_max_diff"], gates["final_state_max_diff"]) < 1e-4, (
            gates
        )
        count = model.count_parameters()
        if c in cases[:4]:
            assert count == counts[c.n_blocks, c.n_experts]
        model.eval()
        model.calibrate_ternary_scales()
        model.set_qat(True, True)
        with torch.no_grad():
            # Start at a full ring and wrap through a 15-token prompt.
            warm = torch.randint(0, 1024, (2, c.cache_len))
            ids = torch.randint(0, 1024, (2, 15))
            _, carried, _ = model(warm)
            expected, full, _ = model(ids, carried)
            actual, pref = model.prefill(ids, carried)
            torch.testing.assert_close(actual, expected[:, -1:], rtol=0, atol=1e-4)
            if pref.copy is not None:
                for field in vars(pref.copy):
                    torch.testing.assert_close(
                        getattr(pref.copy, field),
                        getattr(full.copy, field),
                        rtol=0,
                        atol=1e-4,
                    )
            for a, b in zip((pref.h, *pref.cache), (full.h, *full.cache)):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-4)
        print(
            c,
            f"params={count:,} logit={gates['parity_max_diff']:.2g} "
            f"state={gates['final_state_max_diff']:.2g} leak={gates['max_future_leak']:.2g}",
        )

    # Nonzero learned tables survive rounding; content rows are structural zeros.
    model = HybridModel(split)
    for layer in model.memory_layers():
        head = layer.read
        with torch.no_grad():
            head.parametrizations.recency_bias.original.fill_(0.5)
        rb = head.int_tables()[1]
        assert (rb[:2] == 16).all() and (rb[2:] == 0).all()
    for c in (split, fast):
        model = HybridModel(c)
        model.calibrate_ternary_scales()
        model.set_qat(True, True)
        logits, _, aux = model(torch.tensor([[2, 3, 2, 6, 1, 2, 3]]))
        (logits.square().mean() + aux).backward()
        for layer in model.memory_layers():
            head = getattr(layer, "read", layer)
            grad = head.parametrizations.recency_bias.original.grad
            assert (
                grad.shape == (2, 64) and grad.isfinite().all() and grad.abs().sum() > 0
            )
    print(f"{len(cases)} Hard-QAT CPU cases and {len(PRESETS)} preset budgets passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--budgets", action="store_true")
    mode.add_argument("--run", nargs="+", choices=PRESETS)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--experts", dest="n_experts", type=int, choices=(1, 8, 16, 24, 25, 26, 27)
    )
    parser.add_argument("--state", choices=("mt4", "extended", "a1c", "a2"))
    parser.add_argument(
        "--copy-pointer", dest="use_copy_pointer", action=argparse.BooleanOptionalAction
    )
    args = parser.parse_args()
    overrides = {
        key: getattr(args, key)
        for key in ("n_experts", "state", "use_copy_pointer")
        if getattr(args, key) is not None
    }
    presets = {name: replace(design, **overrides) for name, design in PRESETS.items()}
    suffix = "".join(f"_{key}-{value}" for key, value in overrides.items())
    if args.test:
        tests()
    elif args.budgets:
        for name, c in presets.items():
            print(name + suffix, json.dumps(budget(c)))
    else:
        for name in args.run:
            c = presets[name]
            torch.manual_seed(args.seed)
            model = HybridModel(c)
            meta = {
                "kind": "HybridModel",
                "design": asdict(c),
                "model": model.cfg.to_dict(),
                "budget": verify_budget(c),
            }
            result = run_experiment(
                f"hybrid_{name}{suffix}_s{args.seed}_{args.steps}",
                model,
                meta,
                steps=args.steps,
                seed=args.seed,
                save_ckpt=True,
            )
            if result["status"] != "ok":
                raise RuntimeError(result.get("error", "training failed"))


if __name__ == "__main__":
    main()
