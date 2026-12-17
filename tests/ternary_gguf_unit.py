# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# Exercises tools/qformats/ternary_gguf.py, which is ported from
# V-Sekai-fire/interactor-language-ninfer (Apache-2.0). See the repository
# NOTICE and LICENSES/Apache-2.0.txt.
"""No-GPU known-answer test for the Bonsai ternary GGUF codec and its INT4
scaffold packing. Run: python3 -I tests/ternary_gguf_unit.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

from qformats import ternary_gguf as tg  # noqa: E402


def _sample_trits(rows: int, groups: int, seed: int = 1) -> np.ndarray:
    """Deterministic ternary values [rows, groups, 128] that use every trit."""
    rng = np.random.default_rng(seed)
    v = rng.integers(-1, 2, size=(rows, groups, tg.TERNARY_GROUP)).astype(np.int8)
    # force each of {-1,0,+1} to appear in the first group of the first row
    v[0, 0, 0:3] = np.array([-1, 0, 1], dtype=np.int8)
    return v


def test_hand_computed_pq2_0_byte() -> None:
    """One externally-computed byte pins the PQ2_0 decode (not self-referential)."""
    # trits [+1, 0, -1, +1] -> codes [2, 1, 0, 2] -> byte = 2 | 1<<2 | 0<<4 | 2<<6 = 134
    trits = np.zeros((1, 1, tg.TERNARY_GROUP), dtype=np.int8)
    trits[0, 0, 0:4] = np.array([1, 0, -1, 1], dtype=np.int8)
    scale = np.ones((1, 1), dtype=np.float16)
    blk = tg.encode_pq2_0(trits, scale)
    assert blk.shape == (1, 1, 34), blk.shape
    assert int(blk[0, 0, 2]) == 134, f"first code byte {int(blk[0, 0, 2])} != 134"
    back = tg.decode_pq2_0(blk)
    assert np.array_equal(back.values[0, 0, 0:4], np.array([1, 0, -1, 1], dtype=np.int8))


def _roundtrip(enc, dec, bytes_per_block: int) -> None:
    rows, groups = 5, 3
    trits = _sample_trits(rows, groups)
    scales = (np.arange(rows * groups).reshape(rows, groups).astype(np.float16) + 0.5)
    blk = enc(trits, scales)
    assert blk.shape == (rows, groups, bytes_per_block), blk.shape
    # also exercise the flat-buffer reshape path
    flat = np.ascontiguousarray(blk, dtype=np.uint8).reshape(-1)
    type_id = tg.TYPE_PQ2_0 if bytes_per_block == 34 else tg.TYPE_PTQ1_0
    viewed = tg.reshape_raw(flat, type_id, rows, groups * tg.TERNARY_GROUP)
    back = dec(viewed)
    assert np.array_equal(back.values, trits), "values round-trip"
    assert np.array_equal(back.scales, scales), "scales round-trip"


def test_pq2_0_roundtrip() -> None:
    _roundtrip(tg.encode_pq2_0, tg.decode_pq2_0, 34)


def test_ptq1_0_roundtrip() -> None:
    _roundtrip(tg.encode_ptq1_0, tg.decode_ptq1_0, 28)


def test_ptq1_0_equals_pq2_0() -> None:
    """The whole point: both encodings decode to identical trits + scales."""
    rows, groups = 7, 4
    trits = _sample_trits(rows, groups, seed=2)
    scales = (np.arange(rows * groups).reshape(rows, groups).astype(np.float16) * 0.25 + 1)
    a = tg.decode_ptq1_0(tg.encode_ptq1_0(trits, scales))
    b = tg.decode_pq2_0(tg.encode_pq2_0(trits, scales))
    assert np.array_equal(a.values, b.values), "PTQ1_0 vs PQ2_0 values differ"
    assert np.array_equal(a.scales, b.scales), "PTQ1_0 vs PQ2_0 scales differ"


def test_int4_scaffold_pack() -> None:
    """Trits -> ct_pack INT4: nibbles == trit+8, and (nibble-8)*scale == trit*scale."""
    rows, groups = 4, 2
    trits = _sample_trits(rows, groups, seed=3)
    scales = (np.arange(rows * groups).reshape(rows, groups).astype(np.float16) + 1.0)
    t = tg.TernaryBlocks(trits, scales)
    packed, scale_bf16_bits = tg.trits_to_ct_pack_int4(t)
    k = groups * tg.TERNARY_GROUP
    assert packed.shape == (rows, k // 8) and packed.dtype == np.int32, packed.shape
    assert scale_bf16_bits.shape == (rows, groups) and scale_bf16_bits.dtype == np.uint16

    # unpack LSB-first int4 nibbles and check they equal trit + 8
    w = packed.view(np.uint32)
    sh = (np.arange(8, dtype=np.uint32) * 4)
    nib = ((w[:, :, None] >> sh) & np.uint32(0xF)).reshape(rows, k).astype(np.int16)
    expect = trits.reshape(rows, k).astype(np.int16) + 8
    assert np.array_equal(nib, expect), "INT4 nibbles != trit + 8"

    # INT4 dequant semantics: (nibble - 8) * scale == trit * scale, exactly for trit in {-1,0,1}
    scale_bf16 = (scale_bf16_bits.astype(np.uint32) << 16).view(np.float32)
    deq = (nib - 8).astype(np.float32) * np.repeat(scale_bf16, tg.TERNARY_GROUP, axis=1)
    ref = trits.reshape(rows, k).astype(np.float32) * np.repeat(scale_bf16, tg.TERNARY_GROUP, axis=1)
    assert np.array_equal(deq, ref), "INT4 dequant != trit * scale"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok   {fn.__name__}")
    print(f"PASS {len(tests)} ternary GGUF known-answer tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
