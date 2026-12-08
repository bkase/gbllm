# Interactive Sci-Fi & Fantasy 16-Expert MoE Cartridge

> **Status: verified end-to-end production artifact and debugger acceptance evidence.**

This cartridge pairs our **14.5M-parameter, 16-expert `ternary_norm` MoE** architecture (`TmacPacked` + `SramFull`, `346 / 512` ROM banks, **`13.298s/token`** steady on a stock 4.194 MHz original Game Boy) with a tightly curated **160 MB Sci-Fi, Fantasy, Mystery & Adventure** story corpus (`SimpleStories/SimpleStories` filtered to 34 genre topics via `--preset scifi-fantasy --prose-only`).

Because the refined corpus has **10× tighter vocabulary entropy** (`22,782` unique pre-tokens vs. `231,539` on the broad web corpus) and **24% denser BPE compression** (`3.081` vs. `2.490` chars/token), the hardened ternary student drops nearly a full nat in validation cross-entropy (**`1.9418` nats / `0.9087` bits/raw-byte** vs. `2.8966` nats / `1.6801` bpb) and writes genuinely coherent, in-character Sci-Fi & Fantasy prose live on the Game Boy.

![Game Boy DMG framebuffer after JOYP prompt entry "The ancient dragon" and 24-token generation](framebuffer.png)

## Play it

Local artifact (built via `gbf-cli compile --profile interactive-subword-dmg`):

```text
artifacts/builds/gbllm-scifi-moe-d192x16-interactive.gb
```

Cartridge requirements and controls:

- **Cartridge**: 8 MiB `MBC5+RAM` with 8 KiB cartridge SRAM (`346 / 512` ROM banks used).
- **Controls**: D-pad moves across the 4×19 ASCII keyboard, **A** types, **B** deletes, **START** tokenizes and generates 24 tokens (`top-k=4`, `T=0.6`, deterministic seed `0x5EED`).
- **ROM SHA-256**:

```text
094d7f72bee2e2db149b9dd90f9f59f96763f5e1019d0f46927b31076df666d7
```

## Comparison Across Artifacts (Stock 4.194 MHz DMG)

| Metric | Legacy Dense (TinyStories) | Broad GK 16-Expert MoE | **Sci-Fi & Fantasy 16-Expert MoE** |
|---|---:|---:|---:|
| Parameters | 1,163,904 | 14,500,224 | **14,500,224** (`16` experts/block × `6` blocks) |
| Lowering / Router / Head | V2/V3 / Dense / `SramFull` | `TmacPacked` / `ternary_norm` / `SramFull` | **`TmacPacked` / `ternary_norm` / `SramFull`** |
| Hard QAT `val_ce` / `bpb` | TinyStories baseline | `2.8966` nats / `1.6801` bpb | **`1.9418` nats / `0.9087` bpb** |
| Chars per BPE token (`V=1024`) | ~3.0 | `2.490` | **`3.081`** (+24% DMG chars/sec) |
| ROM banks used | 393–408 / 512 | 346 / 512 | **346 / 512** (5.4 MiB active) |
| Intermediate prompt prefill | 22.145 s/token | 0.178–0.371 s/token | **0.179–0.366 s/token** |
| Final prompt prefill | 22.145 s | 13.272 s | **13.269 s** (`13,913,096` M-cycles) |
| Steady generated token | 21.983 s/token | 13.295 s/token mean | **13.298 s/token mean** (`13.276–13.310 s`) |

## Independent Debugger Acceptance (`gbf-debug`)

Run:

```bash
scripts/review/scifi-moe-acceptance/verify.sh
```

The `gbf-debug` script entered `The ancient dragon` purely through JOYP press/release frames (`129` button presses across `259` idle frames; zero memory pokes). The on-cartridge byte-BPE tokenizer produced:

```text
[284, 427, 800, 360, 993]
```

The cartridge then generated 24 `u16` tokens bit-identical to the host Rust `IntStateLoweredModel` evaluator and rendered:

```text
. "You have awakeene
d my treasure," the
dragon said. "But yo
u must be careful.█
```

Measured DMG timing (`1,048,576` M-cycles/s):

| Phase | M-cycles | Seconds |
|---|---:|---:|
| BPE encode, whole prompt (`18` bytes -> `5` tokens) | 574,352 | 0.548 |
| Intermediate prefill token 0 (first state update) | 383,645 | 0.366 |
| Intermediate prefill tokens 1–3 (`advance_state`) | 187,223 – 188,188 | 0.179 |
| Final prefill token 4 (full forward + logits) | 13,913,096 | 13.269 |
| First sampled token from final prefill logits | 15,314 | 0.015 |
| Steady generated token (23 tokens) | 13,921,011 – 13,956,679 | 13.276 – 13.310 (mean 13.298) |

Full debugger evidence is stored in [`acceptance-result.json`](acceptance-result.json), [`transcript.txt`](transcript.txt), [`framebuffer.pgm`](framebuffer.pgm), and [`framebuffer.png`](framebuffer.png).

### Multi-Prompt Bit-Exact Host-vs-ROM Parity (`verify-interactive-subword`)

All five joypad-typed prompts passed 100% bit-exact BPE ID, `u16` token sequence, and VRAM tile parity against `IntStateLoweredModel`:

| Prompt | BPE IDs | Steady DMG (mean) | Decoded 24-Token Output |
|---|---|---:|---|
| `"The ancient dragon"` | `[284, 427, 800, 360, 993]` | `13.298s` | `". \"You have awakeened my treasure,\" the dragon said. \"But you must be careful."` |
| `"The robot opened"` | `[284, 969, 861]` | `13.292s` | `" up, and the lights flickered. They had a plan to steerve their problem."` |
| `"A spaceship landed"` | `[65, 375, 314, 291, 825, 808, 260]` | `13.297s` | `". \"I am a hero!\" she shouted. The robots looked worried. \"I can't fly"` |
| `"Deep in the forest"` | `[68, 101, 449, 298, 261, 806]` | `13.301s` | `"..\n\nIn the end, the girl learned that true treasure was not what you seek, but what you"` |
| `"Once upon a time"` | `[79, 110, 416, 523, 301, 258, 657]` | `13.294s` | `", in a quiet town. People were busy celebrating the b"` |

## Training & Compilation Pipeline

1. **Corpus (`scifi_text`, 160 MB ASCII-clean Sci-Fi & Fantasy stories)**:
   - `python -m gbcorpus.build_corpus --preset scifi-fantasy --out artifacts/scifi_text --target-mb 160 --prose-only --val-fraction 0.02 --seed 42`
   - `132,006` train stories / `2,707` val stories (0% overlap) across 34 curated Sci-Fi, Fantasy, Mystery & Adventure topics.
2. **Byte-BPE Tokenizer (`scifi_bpe_1024.json`, SHA-256 `ab60b5dcbc800b5c91510e6e9dee4388557aacf3f2102c441b4cb19b76d3a520`)**:
   - `vocab_size=1024`, `merges=768`, `max_token_len=11`, `53,364,526` train / `1,089,038` val tokens (`3.081` chars/token).
3. **Transformer Teacher (`teacher_scifi_tx512`)**:
   - `27.8M` params (`d_model=512, n_layers=8, n_heads=8, d_ff=1536`), `10,000` steps × `batch=64` × `seq_len=256` (`163.8M` tokens, BF16 CUDA @ ~60.5k tok/s, `45.3 min`) -> **`val_ce = 1.3969 nats`, `0.6541 bits/raw-byte`**.
4. **16-Expert `ternary_norm` MoE Student (`student_scifi_moe_d192x16`)**:
   - `14,500,224` params (`d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=16, router_type=ternary_norm, router_temperature=8.0, --router-st-gate`), `24,000` steps × `lanes=64` × `seq_len=256` (`393.2M` tokens, Hard QAT from step `8,400`, CUDA @ ~81–95k tok/s, `80.9 min`).
   - Final Hard QAT eval: **`val_ce = 1.9418 nats`, `0.9087 bits/raw-byte`**, hardened export round-trip **`|dce| = 0.00e+00`**, **16/16 active experts** in all 6 blocks.
   - Hardened checkpoint SHA-256 (`hardened.safetensors`): `a0f7078ba9adacfc19985e5fd960af2ceeee3438b586ef25ec4a2d12bc384d48`.
5. **Bridge & Compile**:
   ```bash
   uv run --project training python -c \
     "from gbtrain.bridge import bridge_hardened_export; \
      bridge_hardened_export('training/artifacts/student_scifi_moe_d192x16', '/tmp/gbllm-scifi-moe-build/ckpt')"

   cargo run --release -p gbf-cli -- compile \
     --profile interactive-subword-dmg \
     --checkpoint-export /tmp/gbllm-scifi-moe-build/ckpt \
     --tokenizer training/artifacts/scifi_bpe_1024.json \
     --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5eed \
     --out artifacts/builds/gbllm-scifi-moe-d192x16-interactive
   ```
