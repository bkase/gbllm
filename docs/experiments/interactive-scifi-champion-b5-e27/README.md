# Interactive Sci-Fi & Fantasy 5-Block E=27 Split-Head L128 Hopfield Cartridge (506 / 512 ROM Banks)

> **Status: verified end-to-end production-style ROM artifact, deployed integer quality gate, 5-prompt bit-exact host-vs-ROM parity, and JOYP-only `gbf-debug` acceptance evidence.**

This cartridge replaces the 6th FFN block of the previous 27-expert MoE flagship with **Extended Shift-Based Decays** (`[128, 224, 248, 252]` -> half-lives `21.8` & `44.0` tokens) and a **Mid-Stack Split-Head Dual-Read 128-Token Binary-Key Modern Hopfield Cache** (2 recency-biased heads + 2 zero-bias pure-content heads, written after block 2, read at blocks 2 & 4 in 32 KiB MBC5 SRAM banks 1–2).

Compared to the previous 28k-step 6-block E=27 flagship, this 15.5k-step 5-block Champion delivers **both** dramatically higher intelligence (**`-0.140 nats`** carried Hard-QAT CE, **`-0.0625 bpb`** deployed Game Boy integer quality gate, **`-1.444 nats`** mid-range entity recall) **and** **`+8.2%` faster steady generation** (**`9.804 s/token`** mean vs `10.611 s/token` on a stock 4.194 MHz DMG) in **`506 / 512` ROM banks** (all **6/6 generated `POP`-stream head tiles**!).

![Game Boy DMG framebuffer after JOYP prompt entry "Deep in the forest" and 24-token generation](framebuffer.png)

## Play it

Local compiled cartridge (`gbf-cli compile --profile interactive-subword-dmg`):

```text
artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive.gb   # 20.42M params, 5 blk × 27 experts + L128 Hopfield, 506/512 banks, 9.80 s/tok
artifacts/builds/gbllm-scifi-moe-d192x27-interactive.gb                # Previous 6-blk E=27 baseline (rebuilt byte-identical: 9f5a7187...)
```

Cartridge requirements & controls:
- **Cartridge**: 8 MiB `MBC5+RAM` with **32 KiB cartridge SRAM** (`$0149 = $03`, standard MBC5+RAM+BATTERY; SRAM bank 0 runs existing FFN/head scratch, banks 1–2 store the 128-slot power-of-2 strided Hopfield ring).
- **Controls**: D-pad navigates the 4×19 ASCII keyboard, **A** types, **B** deletes, **START** tokenizes and generates 24 tokens (`top-k=4`, `T=0.6`, deterministic seed `0x5EED`).
- **ROM SHA-256**:

```text
f39f0f086ab853e83288269d1dcd79db47114e1aca809721a655dbd2c5f47f02
```

## Head-to-Head Comparison (Stock 4.194 MHz DMG)

| Metric | Previous Flagship E=27 (6-blk MT4) | **Champion E=27 (5-blk + L128 Split-Head Hopfield)** | Delta |
|---|---:|---:|---:|
| Parameters / Train Steps | 24.28M / 28,000 | **20.42M / 15,500** | -16% params / 55% steps |
| Hard QAT carried `val_ce` / `bpb` | `1.9110` / `0.8943` | **`1.7708` / `0.8287`** | **`-0.1402 nats (-7.3% bpb)`** |
| Hard QAT zero-state `fresh_ce` | `1.9807` | **`1.8521`** | **`-0.1286 nats`** |
| Hard QAT entity recall `16–63` / `64–255` | `4.164` / `4.042` | **`2.720` / `3.231`** | **`-1.444` / `-0.811 nats`** |
| **Deployed Game Boy Integer `bpb` (`moe-quality-gate`, 4,096 val tok)** | `0.9752` (`+0.0093` gap, `91.3%` agree) | **`0.9127` (`+0.0111` gap, `90.4%` agree, `0` wraps/clamps)** | **`-0.0625 bpb (-6.4%)`** |
| ROM banks / Generated head tiles | `512 / 512` (`2 / 6` gen) | **`506 / 512` (`6 / 6` gen!)** | 6 spare banks + 4 extra fast tiles |
| Cartridge SRAM | 8 KiB (`$0149=$02`) | 32 KiB (`$0149=$03`) | Standard MBC5 32 KiB RAM |
| Intermediate prompt prefill (blocks 0–2 + Hopfield write) | `0.166–0.352 s/tok` | `4.280–4.463 s/tok` | Contextual KV prefill tradeoff |
| Final prompt prefill (full forward + logits) | `10.608 s` | **`9.673 s`** (`10,143,344` M-cycles) | **`-0.935 s`** |
| **Steady generated token (23 tokens, `"Deep in the forest"`)** | `10.611 s/tok` | **`9.804 s/tok`** (`9.710–9.911 s/tok`) | **`-0.807 s/tok (+8.2% faster)`** |

## Independent Debugger Acceptance (`gbf-debug`)

Run:

```bash
scripts/review/scifi-champion-b5-e27-acceptance/verify.sh
```

Pure JOYP button presses (`133` presses across `267` idle frames, zero memory pokes) entered `"Deep in the forest"`, tokenized on-device to `[68, 101, 449, 298, 261, 806]`, generated 24 `u16` tokens 100% bit-identical to `IntStateLoweredModel`, and rendered:

```text
, a girl named Mia f
ound a strange stone
. The stone was said
 to hold the power t
o grant wishes█
```

Measured DMG timing (`1,048,576` M-cycles/s):

| Phase | M-cycles | Seconds |
|---|---:|---:|
| BPE encode (`18` bytes -> `6` tokens) | 515,237 | 0.491 |
| Intermediate prefill tokens 0–4 (state + blocks 0–2 + Hopfield write) | 4,487,519 – 4,679,673 | 4.280 – 4.463 |
| Final prefill token 5 (full forward + logits) | 10,143,344 | 9.673 |
| First sampled token from final prefill logits | 14,738 | 0.014 |
| Steady generated tokens (23 tokens) | 10,181,627 – 10,392,573 | 9.710 – 9.911 (mean **9.804**) |

### Multi-Prompt Bit-Exact Host-vs-ROM Parity (`verify-interactive-subword`)

All five joypad-typed prompts passed 100% bit-exact BPE ID, `u16` token sequence, and VRAM tile parity against `IntStateLoweredModel`:

| Prompt | Steady Mean DMG | Decoded 24-Token Real-DMG Output |
|---|---:|---|
| `"Deep in the forest"` | `9.804 s` | `", a girl named Mia found a strange stone. The stone was said to hold the power to grant wishes"` |
| `"The ancient dragon"` | `9.795 s` | `" spoke of a great treasure hidden deep within. The dragon listened carefully, feeling the weight"` |
| `"The wizard cast"` | `9.800 s` | `" a spell of magic. The people of the villagers gathered to celebrate their tri"` |
| `"The robot opened"` | `9.773 s` | `" its eyes and smiled. \"Thank you! You have found the power of kindness. You"` |
| `"A spaceship landed"` | `9.814 s` | `". The ship was not just a place of gold but a feeling of joy. They had a plan to take the"` |

## Reproduce Build

```bash
PYTHONPATH=training /home/bkase/gbllm-spark/training/.venv/bin/python -c \
  "from gbtrain.bridge import bridge_hardened_export; \
   bridge_hardened_export('/home/bkase/gbllm-spark/training/artifacts/student_scifi_champion_b5_split128_e27', '/tmp/gbllm-champion-b5-e27/ckpt')"

cargo run --release -p gbf-cli -- compile \
  --profile interactive-subword-dmg \
  --checkpoint-export /tmp/gbllm-champion-b5-e27/ckpt \
  --tokenizer /home/bkase/gbllm-spark/training/artifacts/scifi_bpe_1024.json \
  --tokens 24 --top-k 4 --temperature 0.6 --rng-seed 0x5EED \
  --out artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive
```
