# Interactive Sci-Fi & Fantasy 27-Expert MoE Cartridge (512 / 512 ROM Banks)

> **Status: verified end-to-end production artifact and debugger acceptance evidence.**

This cartridge packs **100.0% of a stock 8 MiB `MBC5+RAM` original Game Boy cartridge (`512 / 512` ROM banks)** to deliver **both** a **+67% larger, smarter model** (**24.28M parameters**, `27` experts/block × `6` blocks, **`0.8943 bits/raw-byte`**) **and** a **+25.3% tokens/sec speedup** (**`10.611 s/token`** steady on a stock 4.194 MHz DMG, down from `13.298 s/token`).

Powered by [PR #37](https://github.com/bkase/gbllm/pull/37)'s 7 lossless LR35902 optimizations + auto-filling code-generated tied-head tile packer (using whole free banks plus unused router, FFN-LUT, and UI bank tails), the cartridge executes **2 code-generated 32-lane `POP`-stream head tiles** alongside **4 packed Gray-order T-MAC head tiles**, while staying 100% bit-exact against the host `IntStateLoweredModel` reference.

![Game Boy DMG framebuffer after JOYP prompt entry "Deep in the forest" and 24-token generation](framebuffer.png)

## Play it

Local artifacts (built via `gbf-cli compile --profile interactive-subword-dmg`):

```text
artifacts/builds/gbllm-scifi-moe-d192x27-interactive.gb        # 24.28M params, 27 experts, 512/512 banks, 10.61 s/tok (smartest)
artifacts/builds/gbllm-scifi-moe-d192x16-fast-interactive.gb   # 14.50M params, 16 experts, 418/512 banks,  9.52 s/tok (fastest)
```

Cartridge requirements and controls:

- **Cartridge**: 8 MiB `MBC5+RAM` with 8 KiB cartridge SRAM (`512 / 512` ROM banks populated on E=27).
- **Controls**: D-pad moves across the 4×19 ASCII keyboard, **A** types, **B** deletes, **START** tokenizes and generates 24 tokens (`top-k=4`, `T=0.6`, deterministic seed `0x5EED`).
- **ROM SHA-256 (`E=27`)**:

```text
9f5a7187208c6234db987d5796188679f37522e2e9ee97d7cb41619429d946b5
```

- **ROM SHA-256 (`E=16-fast`)**:

```text
d1e1d2903ae5ab5e55d51c92587b32ba1c0cb80cd84f9ead1b7e743501dd7a99
```

## Comparison Across All Generations (Stock 4.194 MHz DMG)

| Metric | Legacy Dense | Broad GK E=16 | Sci-Fi E=16 (old) | Sci-Fi E=16-fast (PR #37) | **Sci-Fi E=27 (512/512 banks)** |
|---|---:|---:|---:|---:|---:|
| Parameters | 1.16M | 14.50M | 14.50M | 14.50M | **24.28M** (`27` experts × `6` blocks) |
| Hard QAT `val_ce` / `bpb` | TinyStories | `2.8966` / `1.6801` | `1.9418` / `0.9087` | `1.9418` / `0.9087` | **`1.9110` nats / `0.8943` bpb** |
| ROM banks used | 393–408 / 512 | 346 / 512 | 346 / 512 | 418 / 512 (6/6 gen head) | **`512 / 512` (100.0%, 2/6 gen head)** |
| Intermediate prefill | 22.145 s/tok | 0.178–0.371 s/tok | 0.179–0.366 s/tok | 0.166–0.352 s/tok | **0.166–0.352 s/tok** |
| Final prompt prefill | 22.145 s | 13.272 s | 13.269 s | 9.500 s | **10.608 s** (`11,123,345` M-cycles) |
| Steady generated token | 21.983 s/tok | 13.295 s/tok | 13.298 s/tok | **`9.516 s/tok`** (+39.7%) | **`10.611 s/tok`** (+25.3% & +67% params) |

## Independent Debugger Acceptance (`gbf-debug`)

Run:

```bash
scripts/review/scifi-moe-e27-acceptance/verify.sh
```

The `gbf-debug` script entered `Deep in the forest` purely through JOYP press/release frames (`133` button presses across `267` idle frames; zero memory pokes). The on-cartridge byte-BPE tokenizer produced:

```text
[68, 101, 449, 298, 261, 806]
```

The cartridge then generated 24 `u16` tokens bit-identical to the host Rust `IntStateLoweredModel` evaluator and rendered:

```text
, a girl named Mia f
ound a strange book.
 The book was dusty
and old, but it show
ed a█
```

Measured DMG timing (`1,048,576` M-cycles/s):

| Phase | M-cycles | Seconds |
|---|---:|---:|
| BPE encode, whole prompt (`18` bytes -> `6` tokens) | 515,237 | 0.491 |
| Intermediate prefill token 0 (first state update) | 368,705 | 0.352 |
| Intermediate prefill tokens 1–4 (`advance_state`) | 173,632 – 174,415 | 0.166 |
| Final prefill token 5 (full forward + logits) | 11,123,345 | 10.608 |
| First sampled token from final prefill logits | 6,922 | 0.007 |
| Steady generated token (23 tokens) | 11,112,026 – 11,147,527 | 10.597 – 10.631 (mean 10.611) |

Full debugger evidence is stored in [`acceptance-result.json`](acceptance-result.json), [`transcript.txt`](transcript.txt), [`framebuffer.pgm`](framebuffer.pgm), and [`framebuffer.png`](framebuffer.png).

### Multi-Prompt Bit-Exact Host-vs-ROM Parity (`verify-interactive-subword`)

All five joypad-typed prompts passed 100% bit-exact BPE ID, `u16` token sequence, and VRAM tile parity against `IntStateLoweredModel` on both cartridges:

| Prompt | BPE IDs | E=27 Steady DMG | E=27 Decoded 24-Token Output |
|---|---|---:|---|
| `"Deep in the forest"` | `[68, 101, 449, 298, 261, 806]` | `10.611s` | `", a girl named Mia found a strange book. The book was dusty and old, but it showed a"` |
| `"The ancient dragon"` | `[284, 427, 800, 360, 993]` | `10.608s` | `". The dragon looked at the dragon, its eyes glowing. \"I am here to help you,\" it said"` |
| `"The wizard cast"` | `[284, 263, 546, 468, 271, 504]` | `10.611s` | `"le.\n\nInside the cave, the walls sparkled with crystals. But the girl felt"` |
| `"The robot opened"` | `[284, 969, 861]` | `10.607s` | `" its mouth and hear with a soft voice. \"I am the Star of Dreams"` |
| `"A spaceship landed"` | `[65, 375, 314, 291, 825, 808, 260]` | `10.609s` | `" on the shoes. \"I am a mess!\" she thought, feeling the warmth of the sun on"` |

## Training & Compilation Pipeline

1. **Corpus & Tokenizer (`ds_scifi_1024` / `scifi_bpe_1024.json`)**:
   - Same 160 MB curated Sci-Fi, Fantasy, Mystery & Adventure corpus (`53,364,526` train / `1,089,038` val tokens, `3.081` chars/token, tokenizer SHA-256 `ab60b5dcbc800b5c91510e6e9dee4388557aacf3f2102c441b4cb19b76d3a520`).
2. **Stronger Transformer Teacher (`teacher_scifi_tx640`)**:
   - `51,459,200` params (`d_model=640, n_layers=10, n_heads=10, d_ff=1792`), `8,000` steps × `batch=64` × `seq_len=256` (`131.1M` tokens, BF16 CUDA) -> **`val_ce = 1.3786 nats`, `0.6455 bits/raw-byte`**.
3. **27-Expert `ternary_norm` MoE Student (`student_scifi_moe_d192x27`)**:
   - `24,283,008` params (`d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=27, router_type=ternary_norm, router_temperature=8.0, --router-st-gate, --lambda-balance 4e-2`), `28,000` steps × `lanes=64` × `seq_len=256` (`458.8M` tokens, Hard QAT from step `9,800`, `139.9 min` on DGX Spark).
   - Final Hard QAT eval: **`val_ce = 1.9110 nats`, `0.8943 bits/raw-byte`**, hardened export round-trip **`|dce| = 0.00e+00`**.
   - Hardened checkpoint SHA-256 (`hardened.safetensors`): `5c6539cc605e9f38761a93c7aafb70cb83309744611f092b15bd7b7072a7e3fb`.
4. **Bridge & Compile**:
   ```bash
   PYTHONPATH=training training/.venv/bin/python -c \
     "from gbtrain.bridge import bridge_hardened_export; \
      bridge_hardened_export('training/artifacts/student_scifi_moe_d192x27', '/tmp/gbllm-scifi-e27/ckpt')"

   cargo run --release -p gbf-cli -- compile \
     --profile interactive-subword-dmg \
     --checkpoint-export /tmp/gbllm-scifi-e27/ckpt \
     --tokenizer training/artifacts/scifi_bpe_1024.json \
     --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED \
     --out artifacts/builds/gbllm-scifi-moe-d192x27-interactive
   ```
