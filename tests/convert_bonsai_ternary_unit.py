# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026-present K. S. Ernest (iFire) Lee
"""No-GPU known-answer test for the dedicated ternary Bonsai converter.

Builds a tiny synthetic qwen35-shaped GGUF (one GDN layer, one full-attention
layer), converts it, and pins the VALUES of every convention that a keys/shapes
check would miss: the tiled->grouped permutation, A_log = log(-ssm_a), the two
norm offsets, conv value-channel untiling, the in_proj_qkv split, and the INT4
dequant identity. Run: python3 -I tests/convert_bonsai_ternary_unit.py
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from qformats import ternary_gguf as tg  # noqa: E402
from qformats import gguf_reader as gr  # noqa: E402
import convert_bonsai_ternary as cv  # noqa: E402

# Tiny geometry (every column a multiple of 128 for ternary groups).
H, INTER, VOCAB = 128, 128, 256
HEAD_DIM, ATTN_HEADS, KV_HEADS = 128, 2, 1
QUERY_ROWS = ATTN_HEADS * HEAD_DIM          # 256
KV_ROWS = KV_HEADS * HEAD_DIM               # 128
GHD, KH, VH = 128, 2, 6                     # gdn head dim, key heads, value heads
KD, VD = KH * GHD, VH * GHD                 # 256, 768
CH, TAPS = 2 * KD + VD, 4                   # 1280


def trits_scales(rows: int, cols: int, seed: int):
    g = cols // tg.TERNARY_GROUP
    r = np.arange(rows)[:, None]
    c = np.arange(cols)[None, :]
    trits = (((r + c + seed) % 3) - 1).astype(np.int8).reshape(rows, g, tg.TERNARY_GROUP)
    scales = (0.25 + 0.05 * (np.arange(g)[None, :] + seed)).astype(np.float16)
    scales = np.broadcast_to(scales, (rows, g)).astype(np.float16).copy()
    return trits, scales


def ternary_tensor(name, rows, cols, seed, store):
    trits, scales = trits_scales(rows, cols, seed)
    store[name] = (trits, scales)
    return (name, [rows, cols], tg.TYPE_PTQ1_0, bytes(tg.encode_ptq1_0(trits, scales)))


def f32_tensor(name, values):
    a = np.ascontiguousarray(values, dtype="<f4")
    return (name, list(a.shape), gr.TYPE_F32, a.tobytes())


def build_gguf(path: Path):
    store: dict = {}
    tensors = []
    kv = {
        "general.architecture": "qwen35",
        "qwen35.context_length": 4096,
        "qwen35.rope.freq_base": 1000000.0,
        "qwen35.rope.dimension_count": 32,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "tokenizer.ggml.eos_token_id": 7,
    }
    tensors.append(ternary_tensor("token_embd.weight", VOCAB, H, 1, store))
    tensors.append(ternary_tensor("output.weight", VOCAB, H, 2, store))
    tensors.append(f32_tensor("output_norm.weight", np.full(H, 2.0, np.float32)))

    # Layer 0: GDN.
    tensors.append(f32_tensor("blk.0.attn_norm.weight", np.full(H, 1.25, np.float32)))
    tensors.append(f32_tensor("blk.0.post_attention_norm.weight", np.full(H, 1.0, np.float32)))
    for n, rows, cols, seed in (("ffn_gate", INTER, H, 10), ("ffn_up", INTER, H, 11), ("ffn_down", H, INTER, 12)):
        tensors.append(ternary_tensor(f"blk.0.{n}.weight", rows, cols, seed, store))
    tensors.append(ternary_tensor("blk.0.attn_qkv.weight", CH, H, 20, store))
    tensors.append(ternary_tensor("blk.0.attn_gate.weight", VD, H, 21, store))
    tensors.append(ternary_tensor("blk.0.ssm_out.weight", H, VD, 22, store))
    tensors.append(f32_tensor("blk.0.ssm_alpha.weight", np.tile(np.arange(VH, dtype=np.float32)[:, None], (1, H))))
    tensors.append(f32_tensor("blk.0.ssm_beta.weight", np.tile((10 + np.arange(VH)).astype(np.float32)[:, None], (1, H))))
    # ssm_a[tiled h] = -(h+1) so grouped A_log[g] = log(perm[g] + 1).
    tensors.append(f32_tensor("blk.0.ssm_a", -(np.arange(VH, dtype=np.float32) + 1.0)))
    tensors.append(f32_tensor("blk.0.ssm_dt.bias", (100 + np.arange(VH)).astype(np.float32)))
    # conv row = channel index, broadcast over taps, so untiling is visible.
    tensors.append(f32_tensor("blk.0.ssm_conv1d.weight", np.tile(np.arange(CH, dtype=np.float32)[:, None], (1, TAPS))))
    tensors.append(f32_tensor("blk.0.ssm_norm.weight", np.full(GHD, 1.5, np.float32)))

    # Layer 1: full attention.
    tensors.append(f32_tensor("blk.1.attn_norm.weight", np.full(H, 1.5, np.float32)))
    tensors.append(f32_tensor("blk.1.post_attention_norm.weight", np.full(H, 1.0, np.float32)))
    for n, rows, cols, seed in (("ffn_gate", INTER, H, 30), ("ffn_up", INTER, H, 31), ("ffn_down", H, INTER, 32)):
        tensors.append(ternary_tensor(f"blk.1.{n}.weight", rows, cols, seed, store))
    tensors.append(ternary_tensor("blk.1.attn_q.weight", 2 * QUERY_ROWS, H, 40, store))
    tensors.append(ternary_tensor("blk.1.attn_k.weight", KV_ROWS, H, 41, store))
    tensors.append(ternary_tensor("blk.1.attn_v.weight", KV_ROWS, H, 42, store))
    tensors.append(ternary_tensor("blk.1.attn_output.weight", H, QUERY_ROWS, 43, store))
    tensors.append(f32_tensor("blk.1.attn_q_norm.weight", np.full(HEAD_DIM, 1.5, np.float32)))
    tensors.append(f32_tensor("blk.1.attn_k_norm.weight", np.full(HEAD_DIM, 1.5, np.float32)))

    gr.write_gguf(path, kv, tensors)
    return store


def read_safetensors(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        raw = data[s:e]
        dt = meta["dtype"]
        arr = np.frombuffer(raw, {"F32": "<f4", "I32": "<i4", "BF16": "<u2"}[dt]).reshape(meta["shape"])
        out[name] = (dt, np.ascontiguousarray(arr))
    return out


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def unpack_ct(packed: np.ndarray, k: int) -> np.ndarray:
    """ct_pack int32 [N, K/8] LSB-first nibbles -> trits [N, K]."""
    u = packed.astype(np.uint32)
    n = packed.shape[0]
    nib = np.empty((n, k), np.uint8)
    for j in range(8):
        nib[:, j::8] = ((u >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.uint8)
    return nib.astype(np.int16) - 8


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        store = build_gguf(d / "bonsai.gguf")
        report = cv.convert(gr.GGUFFile(str(d / "bonsai.gguf")), d / "out", mtp_layers=1)
        st = read_safetensors(d / "out" / "model.safetensors")
        cfg = json.loads((d / "out" / "config.json").read_text())

        g = cv.infer_geometry(gr.GGUFFile(str(d / "bonsai.gguf")))
        assert (g.hidden, g.vocabulary, g.layers) == (H, VOCAB, 2), vars(g)
        assert (g.gdn_key_heads, g.gdn_value_heads, g.gdn_head_dim) == (KH, VH, GHD), vars(g)
        assert g.gdn_channels == CH and g.attn_heads == ATTN_HEADS and g.kv_heads == KV_HEADS

        # (a) the tiled->grouped permutation on an index vector.
        perm = cv.tiled_to_grouped_permutation(VH, KH)
        assert np.array_equal(perm, [0, 2, 4, 1, 3, 5]), perm

        # (b) A_log = log(-ssm_a), untiled: grouped head g <- tiled perm[g], ssm_a[t] = -(t+1).
        a_log = st["model.language_model.layers.0.linear_attn.A_log"][1]
        assert np.allclose(a_log, np.log(perm + 1.0), atol=1e-6), a_log
        # dt_bias untiled, verbatim: tiled value (100 + t).
        dt = st["model.language_model.layers.0.linear_attn.dt_bias"][1]
        assert np.allclose(dt, 100 + perm, atol=1e-6), dt

        # (c)/(d) norm offsets: full-attn input norm 1.5 -> 0.5; GDN ssm_norm 1.5 -> 1.5.
        inp = bf16_to_f32(st["model.language_model.layers.1.input_layernorm.weight"][1])
        assert np.allclose(inp, 0.5, atol=1e-2), inp[:4]
        gdn_norm = bf16_to_f32(st["model.language_model.layers.0.linear_attn.norm.weight"][1])
        assert np.allclose(gdn_norm, 1.5, atol=1e-2), gdn_norm[:4]
        final = bf16_to_f32(st["model.language_model.norm.weight"][1])
        assert np.allclose(final, 1.0, atol=1e-2), final[:4]  # 2.0 - 1

        # in_proj_a/b untiled: ssm_alpha[tiled]=t, so grouped row g == perm[g].
        a_proj = bf16_to_f32(st["model.language_model.layers.0.linear_attn.in_proj_a.weight"][1])
        assert np.allclose(a_proj[:, 0], perm, atol=1e-2), a_proj[:, 0]

        # (e) conv1d: q/k channels (<512) unchanged; value channels (>=512) untiled.
        conv = bf16_to_f32(st["model.language_model.layers.0.linear_attn.conv1d.weight"][1])
        assert conv.shape == (CH, TAPS)
        assert np.allclose(conv[:2 * KD, 0], np.arange(2 * KD), atol=1.0), "q/k conv channels stay"
        # value head 0 grouped <- tiled perm[0]=0 at base 512; head 1 grouped <- tiled 2.
        assert np.allclose(conv[2 * KD + 0, 0], 2 * KD + perm[0] * GHD, atol=1.0)
        assert np.allclose(conv[2 * KD + GHD, 0], 2 * KD + perm[1] * GHD, atol=1.0)

        # (f) in_proj_qkv split: [query(2*KD) natural | value(VD) untiled]; dequant matches source.
        qkv = st["model.language_model.layers.0.linear_attn.in_proj_qkv.weight_packed"][1]
        assert qkv.shape == (CH, H // 8), qkv.shape
        got = unpack_ct(qkv, H)
        src_trits = store["blk.0.attn_qkv.weight"][0].reshape(CH, H)
        want = np.empty((CH, H), np.int16)
        want[:2 * KD] = src_trits[:2 * KD]                       # query+key natural
        want[2 * KD:] = src_trits[cv.untile_rows(VD, GHD, 2 * KD, g)]  # value untiled
        assert np.array_equal(got, want), "in_proj_qkv row layout"

        # (g) INT4 dequant identity on mlp.gate: (nibble-8) == trit, exactly.
        gate = st["model.language_model.layers.0.mlp.gate_proj.weight_packed"][1]
        gate_trits = unpack_ct(gate, H)
        assert np.array_equal(gate_trits, store["blk.0.ffn_gate.weight"][0].reshape(INTER, H))
        # scale is bf16(f16 group scale): finite and positive.
        gate_scale = bf16_to_f32(st["model.language_model.layers.0.mlp.gate_proj.weight_scale"][1])
        assert np.all(np.isfinite(gate_scale)) and np.all(gate_scale > 0)

        # embed is dense BF16, not INT4.
        assert "model.language_model.embed_tokens.weight" in {k for k in st}
        assert st["model.language_model.embed_tokens.weight"][0] == "BF16"
        assert "model.language_model.embed_tokens.weight_packed" not in st
        # (h) lm_head is dense BF16 (the load path is gather_bf16, which CHECKs BF16).
        # Bit-exact vs the converter: raw bf16 bits == f32_to_bf16_bits(trits * scales).
        assert st["lm_head.weight"][0] == "BF16"
        trits, scales = store["output.weight"]
        want_bits = cv.f32_to_bf16_bits(
            trits.reshape(VOCAB, H).astype(np.float32)
            * (scales.astype(np.float32).reshape(VOCAB, 1)).repeat(tg.TERNARY_GROUP, axis=1))
        assert np.array_equal(st["lm_head.weight"][1], want_bits), "lm_head bf16 bits differ"
        assert "lm_head.weight_packed" not in st and "lm_head.weight_scale" not in st

        # config.json: the fields config.cpp reads.
        assert cfg["hidden_size"] == H and cfg["num_hidden_layers"] == 2
        assert cfg["num_attention_heads"] == ATTN_HEADS and cfg["num_key_value_heads"] == KV_HEADS
        assert cfg["head_dim"] == HEAD_DIM
        assert cfg["rope_parameters"]["rope_theta"] == 1000000.0
        assert abs(cfg["rope_parameters"]["partial_rotary_factor"] - 32 / HEAD_DIM) < 1e-9
        assert cfg["linear_num_key_heads"] == KH and cfg["linear_num_value_heads"] == VH
        assert cfg["linear_conv_kernel_dim"] == TAPS and cfg["mtp_num_hidden_layers"] == 1
        assert cfg["layer_types"] == ["linear_attention", "full_attention"], cfg["layer_types"]
        assert cfg["eos_token_id"] == 7
        assert report["tensor_count"] == len(st)

    print("ok   convert_bonsai_ternary (permutation, A_log, norms, conv untile, qkv split, INT4 dequant)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
