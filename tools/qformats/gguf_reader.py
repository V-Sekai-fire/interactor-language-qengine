# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# Ported from V-Sekai-fire/interactor-language-ninfer
# (tools/convert/sources/gguf.py), which descends from the "ninfer-all" fork and
# the upstream NInfer project. Apache-2.0. See the repository NOTICE and
# LICENSES/Apache-2.0.txt.
"""Minimal GGUF v3 reader (no gguf-py dependency) for the Bonsai converter.

Only what the ternary Bonsai converter needs: the key/value header, the tensor
directory, memory-mapped tensor bytes, the direct F32/F16/BF16 words, and the
ternary block rows (decoded via ternary_gguf). Tolerates a truncated data
section so a saved header sample of a large file can be inspected on its own. A
small write_gguf builds test fixtures and probes (not a general exporter).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from qformats import ternary_gguf as _t

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

TYPE_F32 = 0
TYPE_F16 = 1
TYPE_BF16 = 30
TYPE_Q4_0 = 2
TYPE_Q8_0 = 8
TYPE_PQ2_0 = _t.TYPE_PQ2_0
TYPE_PTQ1_0 = _t.TYPE_PTQ1_0

# (elements per block, bytes per block). Extend as more ggml types are needed.
BLOCK_GEOMETRY = {
    TYPE_F32: (1, 4),
    TYPE_F16: (1, 2),
    TYPE_BF16: (1, 2),
    TYPE_Q4_0: (32, 18),  # fp16 scale + 32 * 4-bit
    TYPE_Q8_0: (32, 34),  # fp16 scale + 32 * int8
    TYPE_PQ2_0: (128, 34),
    TYPE_PTQ1_0: (128, 28),
}
TYPE_NAMES = {
    TYPE_F32: "F32", TYPE_F16: "F16", TYPE_BF16: "BF16",
    TYPE_Q4_0: "Q4_0", TYPE_Q8_0: "Q8_0", TYPE_PQ2_0: "PQ2_0", TYPE_PTQ1_0: "PTQ1_0",
}
TERNARY_TYPES = _t.TERNARY_TYPES

_SCALAR_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, str(self.type_id))

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        be, bb = BLOCK_GEOMETRY[self.type_id]
        if self.elements % be:
            raise ValueError(f"{self.name}: {self.elements} elements are not whole blocks")
        return self.elements // be * bb


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        values = struct.unpack_from("<" + fmt, self.data, self.position)
        self.position += size
        return values

    def string(self) -> str:
        (length,) = self.unpack("Q")
        value = self.data[self.position : self.position + length]
        if len(value) != length:
            raise ValueError("GGUF string runs past the header")
        self.position += length
        return value.decode("utf-8")

    def value(self, type_id: int) -> Any:
        if type_id == _TYPE_STRING:
            return self.string()
        if type_id == _TYPE_ARRAY:
            (element_type,) = self.unpack("I")
            (count,) = self.unpack("Q")
            if element_type in _SCALAR_FORMATS:
                return list(self.unpack(_SCALAR_FORMATS[element_type] * count))
            return [self.value(element_type) for _ in range(count)]
        if type_id not in _SCALAR_FORMATS:
            raise ValueError(f"unsupported GGUF value type {type_id}")
        return self.unpack(_SCALAR_FORMATS[type_id])[0]


class GGUFFile:
    """Parse the header of a GGUF v3 file and expose memory-mapped tensor bytes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.file_bytes = self.path.stat().st_size
        with self.path.open("rb") as handle:
            head = handle.read(64 * 1024 * 1024)
        cursor = _Cursor(head)
        if head[:4] != GGUF_MAGIC:
            raise ValueError(f"{self.path}: not a GGUF file")
        cursor.position = 4
        (version,) = cursor.unpack("I")
        if version != GGUF_VERSION:
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        (tensor_count,) = cursor.unpack("Q")
        (kv_count,) = cursor.unpack("Q")
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = cursor.string()
            (type_id,) = cursor.unpack("I")
            kv[key] = cursor.value(type_id)
        tensors: dict[str, TensorInfo] = {}
        for _ in range(tensor_count):
            name = cursor.string()
            (rank,) = cursor.unpack("I")
            dims = cursor.unpack("Q" * rank)
            (type_id,) = cursor.unpack("I")
            (offset,) = cursor.unpack("Q")
            if name in tensors:
                raise ValueError(f"{self.path}: duplicate tensor {name}")
            # GGUF lists the fastest dimension first; our shapes are row-major.
            tensors[name] = TensorInfo(name, tuple(reversed(dims)), type_id, offset)
        self.kv = kv
        self.tensors = tensors
        self.alignment = int(kv.get("general.alignment", DEFAULT_ALIGNMENT))
        self.header_bytes = cursor.position
        self.data_offset = align_up(self.header_bytes, self.alignment)
        self._map = np.memmap(self.path, dtype=np.uint8, mode="r")

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *_exc) -> None:
        self._map = None

    def info(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise KeyError(f"{self.path}: tensor {name} is absent") from error

    def tensor_bytes(self, name: str, byte_begin: int = 0, byte_end: int | None = None) -> np.ndarray:
        info = self.info(name)
        end = info.nbytes if byte_end is None else byte_end
        if not 0 <= byte_begin <= end <= info.nbytes:
            raise ValueError(f"{name}: byte range [{byte_begin},{end}) is outside {info.nbytes}")
        start = self.data_offset + info.offset + byte_begin
        stop = self.data_offset + info.offset + end
        if stop > self.file_bytes:
            raise ValueError(f"{name}: bytes [{byte_begin},{end}) are past the end of the file")
        return self._map[start:stop]

    def _row_bytes(self, info: TensorInfo) -> int:
        if len(info.shape) < 2:
            raise ValueError(f"{info.name}: row access requires rank 2 or more, got {info.shape}")
        columns = info.shape[-1]
        be, bb = BLOCK_GEOMETRY[info.type_id]
        if columns % be:
            raise ValueError(f"{info.name}: {columns} columns are not whole blocks")
        return columns // be * bb

    def read_direct(self, name: str) -> np.ndarray:
        """Return F32/F16/BF16 words as float32 in the tensor's row-major shape."""
        info = self.info(name)
        raw = self.tensor_bytes(name)
        if info.type_id == TYPE_F32:
            values = np.frombuffer(raw, dtype="<f4")
        elif info.type_id == TYPE_F16:
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif info.type_id == TYPE_BF16:
            words = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            values = words.view(np.float32)
        else:
            raise ValueError(f"{name}: {info.type_name} is not a direct format")
        return np.ascontiguousarray(values.reshape(info.shape))

    def read_blocks(self, name: str, row_begin: int = 0, row_end: int | None = None) -> np.ndarray:
        """Rows [row_begin, row_end) of a ggml block matrix as uint8 [rows, row_bytes]."""
        info = self.info(name)
        rows = prod(info.shape[:-1])
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
        row_bytes = self._row_bytes(info)
        raw = self.tensor_bytes(name, row_begin * row_bytes, end * row_bytes)
        return np.asarray(raw).reshape(end - row_begin, row_bytes)

    def read_ternary(self, name: str, row_begin: int = 0, row_end: int | None = None) -> _t.TernaryBlocks:
        """Decode rows [row_begin, row_end) of a PQ2_0 or PTQ1_0 matrix."""
        info = self.info(name)
        if info.type_id not in TERNARY_TYPES:
            raise ValueError(f"{name}: {info.type_name} is not a ternary format")
        rows, columns = info.shape
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
        blocks = self.read_blocks(name, row_begin, end).reshape(end - row_begin, columns // _t.TERNARY_GROUP, -1)
        return _t.decode_blocks(blocks, info.type_id)


def _encode_value(value: Any) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I?", _TYPE_BOOL, value)
    if isinstance(value, int):
        return struct.pack("<Ii", _TYPE_INT32, value)
    if isinstance(value, float):
        return struct.pack("<If", _TYPE_FLOAT32, value)
    if isinstance(value, str):
        b = value.encode("utf-8")
        return struct.pack("<IQ", _TYPE_STRING, len(b)) + b
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("cannot encode an empty GGUF array (element type unknown)")
        if all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_INT32, len(value)) + struct.pack("<" + "i" * len(value), *value)
        if all(isinstance(x, float) for x in value):
            return struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_FLOAT32, len(value)) + struct.pack("<" + "f" * len(value), *value)
        if all(isinstance(x, str) for x in value):
            out = struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_STRING, len(value))
            for x in value:
                xb = x.encode("utf-8")
                out += struct.pack("<Q", len(xb)) + xb
            return out
    raise ValueError(f"cannot encode GGUF value of type {type(value)!r}")


def write_gguf(path: str | Path, kv: dict[str, Any],
               tensors: Sequence[tuple[str, Sequence[int], int, bytes]],
               alignment: int = DEFAULT_ALIGNMENT) -> None:
    """Write a small GGUF v3 file. `tensors` holds (name, row-major shape, type id, raw block bytes)."""
    header = bytearray()
    header += GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))
    for key, value in kv.items():
        kb = key.encode("utf-8")
        header += struct.pack("<Q", len(kb)) + kb + _encode_value(value)
    offset = 0
    offsets: list[int] = []
    for _name, shape, _type_id, raw in tensors:
        offsets.append(offset)
        offset = align_up(offset + len(raw), alignment)
    for (name, shape, type_id, _raw), off in zip(tensors, offsets):
        nb = name.encode("utf-8")
        dims = tuple(reversed(tuple(int(d) for d in shape)))  # store fastest-first
        header += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", type_id, off)
    data_offset = align_up(len(header), alignment)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(b"\x00" * (data_offset - len(header)))
        for (_name, _shape, _type_id, raw), off in zip(tensors, offsets):
            fh.seek(data_offset + off)
            fh.write(bytes(raw))
        total = data_offset + (offsets[-1] + len(tensors[-1][3]) if tensors else 0)
        fh.truncate(align_up(total, alignment))
