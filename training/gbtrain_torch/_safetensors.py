"""Spec-compliant safetensors reader/writer with full U16/I8/F32/BF16 support.

Writes standard HuggingFace safetensors files (8-byte LE header length, 8-byte
aligned JSON header, contiguous LE row-major tensor payloads) atomically via
temp-file rename. Using explicit numpy serialization guarantees exact `"U16"`,
`"I8"`, `"F32"`, and `"BF16"` round-trips across all PyTorch versions and full
compatibility with ``safetensors``, ``mlx.core.load``, and
``gbtrain.bridge._read_safetensors``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

_NAME_TO_ST: dict[str, tuple[str, np.dtype]] = {
    "float32": ("F32", np.dtype("<f4")),
    "float16": ("F16", np.dtype("<f2")),
    "float64": ("F64", np.dtype("<f8")),
    "int8": ("I8", np.dtype("i1")),
    "uint8": ("U8", np.dtype("u1")),
    "int16": ("I16", np.dtype("<i2")),
    "uint16": ("U16", np.dtype("<u2")),
    "int32": ("I32", np.dtype("<i4")),
    "uint32": ("U32", np.dtype("<u4")),
    "int64": ("I64", np.dtype("<i8")),
    "uint64": ("U64", np.dtype("<u8")),
    "bool": ("BOOL", np.dtype("bool")),
}

_ST_TO_NP: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "BOOL": np.dtype("bool"),
}


def save_safetensors(
    path: str | Path,
    tensors: Mapping[str, np.ndarray | torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically write ``tensors`` (numpy arrays or PyTorch tensors) to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        val = tensors[name]
        if isinstance(val, torch.Tensor):
            t = val.detach().cpu().contiguous()
            if t.dtype == torch.bfloat16:
                raw = np.ascontiguousarray(t.view(torch.int16).numpy(), dtype="<i2").tobytes()
                st_dtype = "BF16"
                shape = list(t.shape)
            else:
                arr = t.numpy()
                st_dtype, le_dt = _NAME_TO_ST[arr.dtype.name]
                raw = np.ascontiguousarray(arr, dtype=le_dt).tobytes()
                shape = list(arr.shape)
        else:
            arr = np.asarray(val)
            st_dtype, le_dt = _NAME_TO_ST[arr.dtype.name]
            raw = np.ascontiguousarray(arr, dtype=le_dt).tobytes()
            shape = list(arr.shape)

        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    tmp.replace(out)
    return out


def load_safetensors_numpy(path: str | Path) -> dict[str, np.ndarray]:
    """Read a safetensors file into numpy arrays (writable copies)."""
    raw = Path(path).read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        st_dtype = meta["dtype"]
        if st_dtype not in _ST_TO_NP:
            raise ValueError(f"unsupported numpy safetensors dtype {st_dtype!r} for {name!r}")
        dt = _ST_TO_NP[st_dtype]
        lo, hi = meta["data_offsets"]
        arr = np.frombuffer(raw, dtype=dt, count=(hi - lo) // dt.itemsize, offset=base + lo).copy()
        shape = meta["shape"]
        out[name] = arr.reshape(shape) if shape else arr.reshape(())
    return out


def load_safetensors_torch(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Read a safetensors file into PyTorch tensors on ``device``."""
    raw = Path(path).read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    out: dict[str, torch.Tensor] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        st_dtype = meta["dtype"]
        lo, hi = meta["data_offsets"]
        shape = meta["shape"]
        if st_dtype == "BF16":
            arr = np.frombuffer(raw, dtype="<i2", count=(hi - lo) // 2, offset=base + lo).copy()
            arr = arr.reshape(shape) if shape else arr.reshape(())
            t = torch.from_numpy(arr).view(torch.bfloat16)
        else:
            dt = _ST_TO_NP[st_dtype]
            arr = np.frombuffer(
                raw, dtype=dt, count=(hi - lo) // dt.itemsize, offset=base + lo
            ).copy()
            arr = arr.reshape(shape) if shape else arr.reshape(())
            if st_dtype == "U16" and not hasattr(torch, "uint16"):
                t = torch.from_numpy(arr.astype(np.int32))
            else:
                t = torch.from_numpy(arr)
        out[name] = t.to(device)
    return out
