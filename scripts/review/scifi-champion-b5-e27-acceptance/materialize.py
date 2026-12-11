#!/usr/bin/env python3
"""Materialize the gbf-debug JSON envelope into review-friendly evidence + PNG."""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

DMG_PALETTE = (
    (155, 188, 15),
    (139, 172, 15),
    (48, 98, 48),
    (15, 56, 15),
)


def _write_png_rgb(path: Path, width: int, height: int, rgb_rows: list[bytes]) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rgb_rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _write_dmg_png(path: Path, width: int, height: int, indices: list[int], scale: int = 3) -> None:
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray()
        base = y * width
        for x in range(width):
            r, g, b = DMG_PALETTE[min(max(int(indices[base + x]), 0), 3)]
            for _ in range(scale):
                row.extend((r, g, b))
        row_b = bytes(row)
        for _ in range(scale):
            rows.append(row_b)
    _write_png_rgb(path, width * scale, height * scale, rows)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: materialize.py <exec-envelope.json> <output-dir>")

    envelope_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    if envelope.get("command") != "exec":
        raise SystemExit(f"not a successful exec envelope: {envelope.get('command')!r}")

    result = envelope.get("result", {})
    if result.get("schema") != "scifi_champion_b5_e27_interactive_acceptance.v2":
        raise SystemExit(f"unexpected acceptance schema: {result.get('schema')!r}")
    if result.get("passed") is not True:
        raise SystemExit("acceptance result did not pass")

    width = int(result["framebufferWidth"])
    height = int(result["framebufferHeight"])
    indices = [min(max(int(pixel), 0), 3) for pixel in result["framebuffer"]]
    framebuffer = bytes(255 - idx * 85 for idx in indices)
    if len(framebuffer) != width * height:
        raise SystemExit(
            f"framebuffer size mismatch: {len(framebuffer)} != {width} * {height}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "framebuffer.pgm").write_bytes(
        f"P5\n{width} {height}\n255\n".encode("ascii") + framebuffer
    )
    _write_dmg_png(output_dir / "framebuffer.png", width, height, indices, scale=3)
    (output_dir / "transcript.txt").write_text(
        "\n".join(row.rstrip() for row in result["transcriptRows"]).rstrip() + "\n",
        encoding="utf-8",
    )

    summary = {key: value for key, value in result.items() if key != "framebuffer"}
    (output_dir / "acceptance-result.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    m_hz = 1048576.0
    warm = [int(c) for c in result["warmBoundaryMCycles"]]
    gen = [int(c) for c in result["generationBoundaryMCycles"]]
    steady = gen[1:] if len(gen) > 1 else gen
    print("scifi-champion-b5-e27 interactive acceptance PASS")
    print(f"prompt: {result['prompt']!r} -> bpe={result['promptTokenIds']}")
    print(f"generated tokens: {len(result['generatedIds'])}")
    print(f"intermediate prefill: {max(warm[:-1]) / m_hz:.3f}s worst")
    print(f"final prefill: {warm[-1] / m_hz:.3f}s")
    print(
        f"steady generated: min={min(steady) / m_hz:.3f}s "
        f"mean={sum(steady) / len(steady) / m_hz:.3f}s "
        f"max={max(steady) / m_hz:.3f}s"
    )
    print(f"THE END tab: {result['theEndTab']!r}")
    print("story page (prompt + continuation, VRAM BG rows 1..):")
    for row in result["transcriptRows"]:
        if row.strip():
            print(f"  |{row}|")
    print(
        "returned to typing after START: "
        f"{result['returnedToTyping']['frames']} frames"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
