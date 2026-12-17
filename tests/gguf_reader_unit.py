# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
#
# Exercises tools/qformats/gguf_reader.py, ported from
# V-Sekai-fire/interactor-language-ninfer (Apache-2.0). See the repository
# NOTICE and LICENSES/Apache-2.0.txt.
"""No-GPU known-answer test for the minimal GGUF v3 reader/writer: build a tiny
GGUF in a temp file, read it back, and check KV, shapes, direct words, and a
ternary tensor. Run: python3 -I tests/gguf_reader_unit.py"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

from qformats import gguf_reader as gr  # noqa: E402
from qformats import ternary_gguf as tg  # noqa: E402


def _f32_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def _bf16_bytes(a: np.ndarray) -> bytes:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def build_and_read() -> None:
    rng = np.random.default_rng(7)
    # tensors
    emb = rng.standard_normal((6, 8)).astype(np.float32)            # F32
    norm = rng.standard_normal((8,)).astype(np.float32)             # F32 vector
    bf = rng.standard_normal((4, 8)).astype(np.float32)             # stored BF16
    # expected read-back = reconstruction of the exact (rounded) bytes we store
    _bf_u16 = np.frombuffer(_bf16_bytes(bf), dtype="<u2").copy()
    bf_q = (_bf_u16.astype(np.uint32) << 16).view(np.float32).reshape(bf.shape)
    trits = rng.integers(-1, 2, size=(5, 2, tg.TERNARY_GROUP)).astype(np.int8)
    scales = (np.arange(10).reshape(5, 2).astype(np.float16) + 0.5)
    tern_blocks = tg.encode_ptq1_0(trits, scales)                   # [5,2,28]

    kv = {
        "general.architecture": "qwen35",
        "general.alignment": 32,
        "qwen35.block_count": 64,
        "qwen35.embedding_length": 5120,
        "qwen35.rope.freq_base": 1000000.0,
        "qwen35.feed": [1, 2, 3],
    }
    tensors = [
        ("token_embd.weight", emb.shape, gr.TYPE_F32, _f32_bytes(emb)),
        ("output_norm.weight", norm.shape, gr.TYPE_F32, _f32_bytes(norm)),
        ("blk.0.attn_norm.weight", bf.shape, gr.TYPE_BF16, _bf16_bytes(bf)),
        ("blk.0.ffn_down.weight", (5, 2 * tg.TERNARY_GROUP), gr.TYPE_PTQ1_0,
         np.ascontiguousarray(tern_blocks, dtype=np.uint8).tobytes()),
    ]

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.gguf")
        gr.write_gguf(path, kv, tensors)
        with gr.GGUFFile(path) as g:
            # KV round-trip
            assert g.kv["general.architecture"] == "qwen35", g.kv
            assert g.kv["qwen35.block_count"] == 64
            assert abs(g.kv["qwen35.rope.freq_base"] - 1000000.0) < 1.0
            assert g.kv["qwen35.feed"] == [1, 2, 3]
            assert g.alignment == 32

            # shapes are row-major (reader reverses GGUF's fastest-first dims)
            assert g.info("token_embd.weight").shape == (6, 8), g.info("token_embd.weight").shape
            assert g.info("blk.0.ffn_down.weight").shape == (5, 2 * tg.TERNARY_GROUP)

            # direct words
            assert np.array_equal(g.read_direct("token_embd.weight"), emb), "F32 round-trip"
            assert np.array_equal(g.read_direct("output_norm.weight"), norm), "F32 vec round-trip"
            assert np.array_equal(g.read_direct("blk.0.attn_norm.weight"), bf_q), "BF16 round-trip"

            # ternary tensor decodes back to the original trits + scales
            tern = g.read_ternary("blk.0.ffn_down.weight")
            assert np.array_equal(tern.values, trits), "ternary values round-trip"
            assert np.array_equal(tern.scales, scales), "ternary scales round-trip"

            # a partial row range reads a subset
            sub = g.read_ternary("blk.0.ffn_down.weight", 1, 3)
            assert np.array_equal(sub.values, trits[1:3]), "ternary row-range"


def main() -> int:
    build_and_read()
    print("ok   gguf_reader round-trip (KV, shapes, F32/BF16, ternary, row-range)")
    print("PASS gguf_reader known-answer test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
