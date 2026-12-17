# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# Ported from V-Sekai-fire/interactor-language-ninfer
# (tools/convert/sources/gguf.py), which descends from the "ninfer-all" fork
# and the upstream NInfer project. The PQ2_0 and PTQ1_0 block-decode
# algorithms below are a faithful re-implementation of that Apache-2.0 source.
# See the repository NOTICE and LICENSES/Apache-2.0.txt.
"""Decode Bonsai (qwen35) ternary GGUF weights and pack them into QEngine's
compressed-tensors `ct_pack` INT4 layout.

A ternary block is 128 weights wide with one binary16 scale `d`. Two on-disk
encodings decode to the *same* ternary values:

* ``PQ2_0`` (ggml type 142, 34 bytes/block): `d` then 32 code bytes, two bits
  per weight, element j in byte ``j // 4`` at bits ``2 * (j % 4)``.
* ``PTQ1_0`` (ggml type 143, 28 bytes/block): 24 ``qs`` bytes + 2 ``qh`` bytes
  + `d`, storing five base-3 trits per byte in staged chunks (widths 16 then
  8) plus four trits from ``qh``.

Both decode to values in ``{-1, 0, +1}`` with one float16 scale per 128, so a
PTQ1_0 body and a PQ2_0 body of the same model are numerically identical.

Scaffold mapping (advisor-approved): trits fit INT4 exactly. QEngine's INT4
(`ct_pack`) stores ``q + 2**(bits-1)`` and dequantizes ``(nibble - 8) * scale``,
so a trit t stored as ``t + 8`` (i.e. -1->7, 0->8, +1->9) dequantizes to
``t * scale`` -- the ternary semantics, lossless but for the float16->bfloat16
scale rounding. The real T2 GEMM replaces this scaffold later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ggml type ids and block geometry (block_elements, block_bytes).
TYPE_PQ2_0 = 142
TYPE_PTQ1_0 = 143
TERNARY_TYPES = frozenset((TYPE_PQ2_0, TYPE_PTQ1_0))
TERNARY_GROUP = 128
BLOCK_GEOMETRY = {TYPE_PQ2_0: (128, 34), TYPE_PTQ1_0: (128, 28)}
TYPE_NAME = {TYPE_PQ2_0: "PQ2_0", TYPE_PTQ1_0: "PTQ1_0"}

# PTQ1_0 staging: 24 `qs` bytes consumed in chunks of width 16 then 8 (each byte
# holds five base-3 trits), then 2 `qh` bytes hold four trits each.
_PTQ1_0_STAGES = (32, 16, 8)
_PTQ1_0_QS_BYTES = 24
_PTQ1_0_QH_BYTES = 2
_POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)


@dataclass
class TernaryBlocks:
    """Decoded ternary rows: ``values`` in ``{-1, 0, +1}`` and one scale per 128."""

    values: np.ndarray  # int8 [rows, groups, 128]
    scales: np.ndarray  # float16 [rows, groups]

    @property
    def rows(self) -> int:
        return int(self.values.shape[0])

    @property
    def columns(self) -> int:
        return int(self.values.shape[1]) * TERNARY_GROUP


def _ptq1_0_chunks() -> list[tuple[int, int]]:
    """(byte offset, chunk width) pairs of the staged 5-trit bytes, in decode order."""
    chunks: list[tuple[int, int]] = []
    offset = 0
    for width in _PTQ1_0_STAGES:
        while offset + width <= _PTQ1_0_QS_BYTES:
            chunks.append((offset, width))
            offset += width
    return chunks


def decode_pq2_0(blocks: np.ndarray) -> TernaryBlocks:
    """Decode ``[rows, groups, 34]`` PQ2_0 blocks: binary16 ``d`` then 32 code bytes."""
    if blocks.ndim != 3 or blocks.shape[-1] != 34:
        raise ValueError(f"PQ2_0 blocks must be [rows, groups, 34], got {blocks.shape}")
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    scales = blocks[:, :, :2].copy().view("<f2").reshape(blocks.shape[0], blocks.shape[1])
    packed = blocks[:, :, 2:]
    # element j lives in byte j // 4 at bits 2 * (j % 4)
    codes = np.stack([(packed >> (2 * bit)) & 3 for bit in range(4)], axis=-1)
    codes = codes.reshape(blocks.shape[0], blocks.shape[1], TERNARY_GROUP)
    if codes.max(initial=0) > 2:
        raise ValueError("PQ2_0 block holds code 3 (+2), which is not ternary")
    values = (codes.astype(np.int16) - 1).astype(np.int8)
    return TernaryBlocks(values, np.ascontiguousarray(scales))


def decode_ptq1_0(blocks: np.ndarray) -> TernaryBlocks:
    """Decode ``[rows, groups, 28]`` PTQ1_0 blocks: 24 ``qs``, 2 ``qh``, binary16 ``d``."""
    if blocks.ndim != 3 or blocks.shape[-1] != 28:
        raise ValueError(f"PTQ1_0 blocks must be [rows, groups, 28], got {blocks.shape}")
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    rows, groups = blocks.shape[0], blocks.shape[1]
    qs = blocks[:, :, :_PTQ1_0_QS_BYTES].astype(np.uint16)
    qh = blocks[:, :, _PTQ1_0_QS_BYTES : _PTQ1_0_QS_BYTES + _PTQ1_0_QH_BYTES].astype(np.uint16)
    scales = blocks[:, :, 26:28].copy().view("<f2").reshape(rows, groups)
    parts: list[np.ndarray] = []
    for offset, width in _ptq1_0_chunks():
        chunk = qs[:, :, offset : offset + width]
        for trit in range(5):
            q = (chunk * _POW3[trit]) & 0xFF
            parts.append(((q * 3) >> 8).astype(np.int16))
    for trit in range(4):
        q = (qh * _POW3[trit]) & 0xFF
        parts.append(((q * 3) >> 8).astype(np.int16))
    codes = np.concatenate(parts, axis=-1)
    if codes.shape[-1] != TERNARY_GROUP:
        raise AssertionError("PTQ1_0 decode produced a wrong group width")
    values = (codes - 1).astype(np.int8)
    return TernaryBlocks(values, np.ascontiguousarray(scales))


def decode_blocks(blocks: np.ndarray, type_id: int) -> TernaryBlocks:
    """Decode raw ``[rows, groups, block_bytes]`` blocks of the given ggml ternary type."""
    if type_id == TYPE_PQ2_0:
        return decode_pq2_0(blocks)
    if type_id == TYPE_PTQ1_0:
        return decode_ptq1_0(blocks)
    raise ValueError(f"ggml type {type_id} is not a ternary format")


def reshape_raw(raw: np.ndarray, type_id: int, rows: int, columns: int) -> np.ndarray:
    """View a flat byte buffer of `rows` ternary rows as ``[rows, groups, block_bytes]``."""
    if type_id not in TERNARY_TYPES:
        raise ValueError(f"ggml type {type_id} is not a ternary format")
    if columns % TERNARY_GROUP:
        raise ValueError(f"ternary columns {columns} not a multiple of {TERNARY_GROUP}")
    _, block_bytes = BLOCK_GEOMETRY[type_id]
    groups = columns // TERNARY_GROUP
    buf = np.ascontiguousarray(raw, dtype=np.uint8)
    if buf.size != rows * groups * block_bytes:
        raise ValueError(
            f"{TYPE_NAME[type_id]}: {buf.size} bytes != rows {rows} * groups {groups} "
            f"* {block_bytes}"
        )
    return buf.reshape(rows, groups, block_bytes)


def encode_pq2_0(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack ``{-1,0,+1}`` values ``[rows, groups, 128]`` and binary16 scales into PQ2_0 blocks."""
    values = np.asarray(values, dtype=np.int16)
    if values.ndim != 3 or values.shape[-1] != TERNARY_GROUP:
        raise ValueError("PQ2_0 values must be [rows, groups, 128]")
    if values.min(initial=0) < -1 or values.max(initial=0) > 1:
        raise ValueError("PQ2_0 values must be ternary")
    codes = (values + 1).astype(np.uint8).reshape(*values.shape[:2], TERNARY_GROUP // 4, 4)
    packed = np.zeros(codes.shape[:3], dtype=np.uint8)
    for bit in range(4):
        packed |= codes[..., bit] << (2 * bit)
    scale_bytes = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(*values.shape[:2], 2)
    return np.concatenate([scale_bytes, packed], axis=-1)


def encode_ptq1_0(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack ternary values into PTQ1_0 blocks, following ``quantize_row_ptq1_0_ref``."""
    values = np.asarray(values, dtype=np.int16)
    if values.ndim != 3 or values.shape[-1] != TERNARY_GROUP:
        raise ValueError("PTQ1_0 values must be [rows, groups, 128]")
    if values.min(initial=0) < -1 or values.max(initial=0) > 1:
        raise ValueError("PTQ1_0 values must be ternary")
    xi = (values + 1).astype(np.uint16)
    rows, groups = values.shape[:2]
    qs = np.zeros((rows, groups, _PTQ1_0_QS_BYTES), dtype=np.uint16)
    position = 0
    for offset, width in _ptq1_0_chunks():
        chunk = xi[:, :, position : position + 5 * width]
        q = np.zeros((rows, groups, width), dtype=np.uint16)
        for trit in range(5):
            q = q * 3 + chunk[:, :, trit * width : (trit + 1) * width]
        qs[:, :, offset : offset + width] = (q * 256 + 242) // 243
        position += 5 * width
    tail = xi[:, :, position:]
    qh = np.zeros((rows, groups, _PTQ1_0_QH_BYTES), dtype=np.uint16)
    for trit in range(4):
        qh = qh * 3 + tail[:, :, trit * _PTQ1_0_QH_BYTES : (trit + 1) * _PTQ1_0_QH_BYTES]
    qh = ((qh * 3) * 256 + 242) // 243
    scale_bytes = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(rows, groups, 2)
    return np.concatenate([qs.astype(np.uint8), qh.astype(np.uint8), scale_bytes], axis=-1)


def trits_to_ct_pack_int4(t: TernaryBlocks) -> tuple[np.ndarray, np.ndarray]:
    """TernaryBlocks -> QEngine `ct_pack` INT4 ``(weight_packed int32 [N, K/8],
    weight_scale bfloat16 [N, K/128])``.

    Trits are stored symmetric as ``t + 8`` (QEngine INT4 convention
    ``q + 2**(bits-1)``), so the engine's ``(nibble - 8) * scale`` dequant yields
    ``t * scale``. The INT4 pack is LSB-first along K, matching
    ``qformats.sources.pack_rows``; it is reproduced here so this module needs no
    import from the MIT converter.
    """
    values = np.ascontiguousarray(t.values).reshape(t.rows, t.columns)  # int8 {-1,0,+1}
    if values.min(initial=0) < -1 or values.max(initial=0) > 1:
        raise ValueError("ternary values outside {-1,0,+1}")
    nibbles = (values.astype(np.int16) + 8).astype(np.uint8)  # {7,8,9}
    bits, per = 4, 8
    n, k = nibbles.shape
    if k % per:
        raise ValueError(f"K {k} not a multiple of {per} for INT4 packing")
    v = nibbles.reshape(n, k // per, per).astype(np.uint32)
    words = np.zeros((n, k // per), dtype=np.uint32)
    for j in range(per):
        words |= v[:, :, j] << np.uint32(bits * j)
    weight_packed = words.view(np.int32)
    # bfloat16 (ml_dtypes-free): round-to-nearest-even of the float32 upper 16 bits.
    f32 = t.scales.astype(np.float32).reshape(n, t.columns // TERNARY_GROUP)
    u = f32.view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    weight_scale_bf16_bits = rounded.astype(np.uint16)  # caller stores as bfloat16 bytes
    return weight_packed, weight_scale_bf16_bits
