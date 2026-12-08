# Interactive General-Knowledge 16-Expert MoE Cartridge

> **Status: verified end-to-end production artifact and debugger acceptance evidence.**

This artifact upgrades `gbllm` from a 1.16M-parameter dense TinyStories model to a **14.5M-parameter, 16-expert `ternary_norm` MoE general-knowledge model** running on a **stock original Game Boy (DMG, 4.194 MHz, 8 KiB WRAM, stock 8 MiB MBC5+RAM cartridge with 8 KiB SRAM)** — while **cutting steady token latency by 39.4%** (`21.983s` → **`13.295s/token`**) and **cutting intermediate prompt prefill latency by >60×** (`22.145s` → **`0.178s–0.371s/token`**) in **fewer ROM banks** (`346 / 512` vs `393–408 / 512`).

![Game Boy DMG framebuffer after JOYP prompt entry and 24-token generation](framebuffer.png)

## Play it

Local artifact (built via `gbf-cli compile --profile interactive-subword-dmg`):

```text
artifacts/builds/gbllm-gk-moe-d192x16-interactive.gb
```

Cartridge requirements and controls:

- **Cartridge**: 8 MiB `MBC5+RAM` with 8 KiB cartridge SRAM (`346 / 512` ROM banks used).
- **Controls**: D-pad moves across the 4×19 ASCII keyboard, **A** types, **B** deletes, **START** tokenizes and generates 24 tokens (`top-k=4`, `T=0.6`, deterministic seed `0x5EED`).
- **ROM SHA-256**:

```text
b03ada44e3760be423311462b613546edc4db92d7b215186c9e6b2c26ad52e33
```

## Comparison vs. Legacy Dense Baseline

| Metric | Legacy Dense (`gbllm-dense-d192-interactive.gb`) | New 16-Expert MoE (`gbllm-gk-moe-d192x16-interactive.gb`) | Delta |
|---|---:|---:|---:|
| Domain | TinyStories | General Knowledge (`Simple Wikipedia` + `FineWeb-Edu >=4` + `Cosmopedia`) | Encyclopedic |
| Parameters | 1,163,904 | **14,500,224** (`16` experts/block × `6` blocks) | **12.5×** |
| Weight lowering | Generated code (V2/V3) | **`TmacPacked`** (Gray-order 4-trit SRAM/WRAM T-MAC) | 26× density |
| MoE router | None (dense) | **`ternary_norm`** (shared norm24 + LUT, exact int32 dot) | Zero extra norm |
| Head storage | `SramFull` | **`SramFull`** (4×2-bit Gray-order plane T-MAC) | 13 head banks |
| ROM banks used | 393–408 / 512 | **346 / 512** (5.4 MiB active inside 8 MiB MBC5+RAM) | **-47 to -62 banks** |
| Intermediate prompt prefill | 22.145 s/token | **0.178 – 0.371 s/token** (`advance_state` fast prefill) | **60–124× faster** |
| Final prompt prefill | 22.145 s | **13.272 s** (`13,917,140` M-cycles) | **-40.1%** |
| Steady generated token | 21.983 s/token | **13.276 – 13.326 s/token** (mean **13.295 s**) | **-39.4%** |

## Independent Debugger Acceptance (`gbf-debug`)

Run:

```bash
scripts/review/gk-moe-acceptance/verify.sh
```

The `gbf-debug` script entered `Science is the` purely through JOYP press/release frames (`120` button presses across `241` idle frames; zero memory pokes). The on-cartridge byte-BPE tokenizer produced:

```text
[83, 428, 555, 308, 261]
```

The cartridge then generated 24 `u16` tokens bit-identical to the host Rust `IntStateLoweredModel` evaluator and rendered:

```text
 most important part
 of the world. There
 is no living corres
ponding to the s█
```

Measured DMG timing (`1,048,576` M-cycles/s):

| Phase | M-cycles | Seconds |
|---|---:|---:|
| BPE encode, whole prompt (`14` bytes -> `5` tokens) | 392,676 | 0.374 |
| Intermediate prefill token 0 (first state update) | 389,457 | 0.371 |
| Intermediate prefill tokens 1–3 (`advance_state`) | 186,279 – 189,781 | 0.178 – 0.181 |
| Final prefill token 4 (full forward + logits) | 13,917,140 | 13.272 |
| First sampled token from final prefill logits | 12,135 | 0.012 |
| Steady generated token (23 tokens) | 13,920,965 – 13,973,788 | 13.276 – 13.326 (mean 13.295) |

Full debugger evidence is stored in [`acceptance-result.json`](acceptance-result.json), [`transcript.txt`](transcript.txt), [`framebuffer.pgm`](framebuffer.pgm), and [`framebuffer.png`](framebuffer.png).

### Multi-Prompt Bit-Exact Host-vs-ROM Parity (`verify-interactive-subword`)

All four joypad-typed prompts passed 100% bit-exact BPE ID, `u16` token sequence, and VRAM tile parity against `IntStateLoweredModel` via `gbf-bench --bin verify-interactive-subword`:

| Prompt | BPE IDs | Steady DMG (mean) | Decoded 24-Token Output |
|---|---|---:|---|
| `"Science is the"` | `[83, 428, 555, 308, 261]` | `13.295s` | `" most important part of the world. There is no living corresponding to the s"` |
| `"Water is"` | `[87, 529, 308]` | `13.292s` | `" a mediume of the Earth's surface.\n\nAt the end of the"` |
| `"The Solar System"` | `[441, 318, 314, 279, 318, 121, 780]` | `13.294s` | `".\n\nThe Sunday, the Sun, and the Philippines, and the S"` |
| `"Earth is the"` | `[69, 279, 368, 308, 261]` | `13.289s` | `" same as theory of theory of the Saraan Sea, and the Sun of the S"` |

## Training & Compilation Pipeline

Trained end-to-end on NVIDIA GB10 (DGX Spark) using the PyTorch CUDA trainer (`training/gbtrain_torch/`, PR #29 + PR #33) and streaming corpus pipeline (`training/gbcorpus/`, PR #30 + PR #33), then compiled through PR #31 + PR #32's LR35902 `TmacPacked` + `ternary_norm` + `SramFull` backend:

1. **Corpus (`gk_prose_text`, 200 MB ASCII-clean prose)**:
   - `python -m gbcorpus.build_corpus --out artifacts/gk_prose_text --target-mb 200 --wiki-weight 0.50 --fineweb-weight 0.25 --cosmopedia-weight 0.25 --fineweb-min-score 4 --cosmopedia-subsets openstax,khanacademy,stories --prose-only --val-fraction 0.02 --seed 7`
   - `93,647` train docs / `1,982` val docs (0% overlap); rejected `27,716` list/stub docs and `53,792` short Wikipedia stubs.
2. **Byte-BPE Tokenizer (`gk_prose_bpe_1024.json`, SHA-256 `185d42d263804b087f8d6a3ae1aeb334a62d39d2b5f78832599afeae041f0fb2`)**:
   - `vocab_size=1024`, `merges=768`, `max_token_len=10`, `82,448,273` train tokens / `1,771,205` val tokens (`2.490 chars/token`).
3. **Transformer Teacher (`teacher_gk_prose_tx512`)**:
   - `27.8M` params (`d_model=512, n_layers=8, n_heads=8, d_ff=1536`), `10,000` steps × `batch=64` × `seq_len=256` (`163.8M` tokens, BF16 CUDA @ ~60k tok/s, `45.5 min`) -> **`val_ce = 2.1723 nats`, `1.2490 bits/raw-byte`**.
4. **16-Expert `ternary_norm` MoE Student (`student_gk_prose_moe_d192x16`)**:
   - `14,500,224` params (`d_model=192, d_ff=384, n_blocks=6, state_slots=192, n_experts=16, router_type=ternary_norm, router_temperature=8.0, --router-st-gate`), `24,000` steps × `lanes=64` × `seq_len=256` (`393.2M` tokens, Hard QAT from step `8,400`, CUDA @ ~80–93k tok/s, `81.5 min`).
   - Final Hard QAT eval: **`val_ce = 2.8966 nats`, `1.6801 bits/raw-byte`**, hardened export round-trip **`|dce| = 0.00e+00`**, **16/16 active experts** in all 6 blocks.
   - Hardened checkpoint SHA-256 (`hardened.safetensors`): `1202a0332c13cbea52e4132bb4afcb752d88bf36f38f54a116b27224a5228249`.
5. **Bridge & Compile**:
   ```bash
   uv run --project training python -c \
     "from gbtrain.bridge import bridge_hardened_export; \
      bridge_hardened_export('training/artifacts/student_gk_prose_moe_d192x16', '/tmp/gbllm-gk-moe-build/ckpt')"

   cargo run --release -p gbf-cli -- compile \
     --profile interactive-subword-dmg \
     --checkpoint-export /tmp/gbllm-gk-moe-build/ckpt \
     --tokenizer training/artifacts/gk_prose_bpe_1024.json \
     --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5eed \
     --out artifacts/builds/gbllm-gk-moe-d192x16-interactive
   ```
