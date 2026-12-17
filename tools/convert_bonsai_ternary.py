# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026-present K. S. Ernest (iFire) Lee
#
# Dedicated converter: a ternary Bonsai (qwen35) GGUF -> a QEngine safetensors
# checkpoint directory. Specialized to the ternary Bonsai layout; it is not a
# plug-in to QEngine's general target/family machinery.
#
# Re-implemented from the read-only NInfer reference
# (interactor-language-ninfer tools/convert/ternary.py, Apache-2.0,
# NInfer -> ninfer-all -> ninfer). Every GDN / norm / A_log convention here was
# derived against QEngine's OWN loader and kernels, not copied from ninfer's
# runtime form:
#   * A_log  = log(-ssm_a): QEngine load_f32(...,"A_log",...,neg_exp=true) applies
#     -exp at load (src/model.cpp load_f32), so the stored tensor is the PRIMAL
#     A_log. The kernel's decay is exp(A*softplus(dt_bias)) = exp(-exp(A_log)*...).
#   * dt_bias: verbatim (neg_exp=false).
#   * input/post/final/q/k norms = GGUF - 1 (those go through comm/ar_fused
#     RMSNorm, which multiplies by (1 + w)).
#   * linear_attn.norm (GDN gated RMSNorm) = GGUF verbatim (dn_out multiplies by w
#     directly, src/kernels/ops.cuh).
#   * value heads: the GGUF stores them TILED (a plain repeat broadcasts the key
#     heads); QEngine reads value rows contiguously in GROUPED order, so every
#     per-value-head family is untiled (tiled_to_grouped_permutation).
#   * ternary projections -> compressed-tensors INT4 (ct_pack) as-is: the GGUF
#     weights are already Hadamard-rotated. The matching ACTIVATION rotation is a
#     separate runtime step (plan step 3b); until it lands these logits are a
#     scaffold and are NOT comparable to a reference.
#   * token_embd -> dense BF16 (QEngine mmaps the embedding as bf16). It is stored
#     inverse-rotated; its basis is reconciled with the activation rotation in 3b,
#     so the scaffold stores the decoded dense rows and the report flags it.
#
# No GPU and no torch: numpy only. Run the untrusted GGUF under `python3 -I`.

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qformats import ternary_gguf as _t  # noqa: E402
from qformats.gguf_reader import GGUFFile  # noqa: E402


# --------------------------------------------------------------------------- #
# Geometry, derived from tensor shapes so a synthetic tiny model also converts. #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Geometry:
    hidden: int
    intermediate: int
    vocabulary: int
    layers: int
    attn_heads: int
    attn_head_dim: int
    kv_heads: int
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_head_dim: int
    gdn_taps: int

    @property
    def gdn_key_dim(self) -> int:
        return self.gdn_key_heads * self.gdn_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_value_heads * self.gdn_head_dim

    @property
    def gdn_channels(self) -> int:
        return 2 * self.gdn_key_dim + self.gdn_value_dim


def _layer_prefixes(gguf: GGUFFile) -> int:
    layers = -1
    for name in gguf.tensors:
        if name.startswith("blk."):
            layers = max(layers, int(name.split(".")[1]))
    return layers + 1


def full_attention_layer(gguf: GGUFFile, layer: int) -> bool:
    """A layer is full-attention iff it carries attn_q (GDN layers carry attn_qkv)."""
    return f"blk.{layer}.attn_q.weight" in gguf.tensors


def infer_geometry(gguf: GGUFFile) -> Geometry:
    t = gguf.tensors
    hidden = t["token_embd.weight"].shape[1]
    vocabulary = t["token_embd.weight"].shape[0]
    layers = _layer_prefixes(gguf)
    intermediate = t["blk.0.ffn_gate.weight"].shape[0]

    # Find one full-attention and one GDN layer by tensor presence.
    full = next(i for i in range(layers) if full_attention_layer(gguf, i))
    gdn = next(i for i in range(layers) if not full_attention_layer(gguf, i))

    attn_head_dim = t[f"blk.{full}.attn_q_norm.weight"].shape[0]
    attn_heads = (t[f"blk.{full}.attn_q.weight"].shape[0] // 2) // attn_head_dim
    kv_heads = t[f"blk.{full}.attn_k.weight"].shape[0] // attn_head_dim

    gdn_head_dim = t[f"blk.{gdn}.ssm_norm.weight"].shape[0]
    gdn_value_heads = t[f"blk.{gdn}.ssm_a"].shape[0]
    value_dim = t[f"blk.{gdn}.attn_gate.weight"].shape[0]
    channels = t[f"blk.{gdn}.attn_qkv.weight"].shape[0]
    key_dim = (channels - value_dim) // 2
    gdn_key_heads = key_dim // gdn_head_dim
    gdn_taps = t[f"blk.{gdn}.ssm_conv1d.weight"].shape[1]

    if value_dim != gdn_value_heads * gdn_head_dim:
        raise ValueError("GDN value_dim does not factor as value_heads * head_dim")
    return Geometry(
        hidden, intermediate, vocabulary, layers, attn_heads, attn_head_dim,
        kv_heads, gdn_key_heads, gdn_value_heads, gdn_head_dim, gdn_taps,
    )


# --------------------------------------------------------------------------- #
# Value-head untiling (the GGUF stores value heads tiled; QEngine wants grouped) #
# --------------------------------------------------------------------------- #
def tiled_to_grouped_permutation(value_heads: int, key_heads: int) -> np.ndarray:
    """For grouped value head h, the exporter's tiled source position."""
    heads = np.arange(value_heads)
    per_key = value_heads // key_heads
    return (heads % per_key) * key_heads + heads // per_key


def untile_rows(n_rows: int, head_dim: int, base: int, g: Geometry) -> np.ndarray:
    """Source row index that reorders a tiled per-value-head family to grouped order."""
    perm = tiled_to_grouped_permutation(g.gdn_value_heads, g.gdn_key_heads)
    r = np.arange(n_rows)
    return base + perm[r // head_dim] * head_dim + r % head_dim


# --------------------------------------------------------------------------- #
# Scalar transforms                                                            #
# --------------------------------------------------------------------------- #
def f32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even of the float32 upper 16 bits (ml_dtypes-free bf16)."""
    f = np.ascontiguousarray(values, dtype=np.float32)
    u = f.view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> np.uint32(16)
    return rounded.astype(np.uint16)


def norm_weight_bits(values: np.ndarray, offset: bool) -> np.ndarray:
    """A norm weight as bf16 bits: `w - 1` for the (1 + w) kernels, else `w`."""
    f = np.asarray(values, dtype=np.float32)
    return f32_to_bf16_bits(f - 1.0 if offset else f)


def a_log_from_ssm_a(ssm_a: np.ndarray) -> np.ndarray:
    """Primal A_log = log(-ssm_a); ssm_a must be strictly negative (-exp(A_log))."""
    a = np.asarray(ssm_a, dtype=np.float64)
    if not np.all(a < 0):
        raise ValueError("ssm_a must be strictly negative (-exp(A_log))")
    return np.log(-a).astype(np.float32)


# --------------------------------------------------------------------------- #
# Ternary -> compressed-tensors INT4                                           #
# --------------------------------------------------------------------------- #
def _reindex(tb: _t.TernaryBlocks, rows: np.ndarray | None) -> _t.TernaryBlocks:
    if rows is None:
        return tb
    return _t.TernaryBlocks(
        np.ascontiguousarray(tb.values[rows]),
        np.ascontiguousarray(tb.scales[rows]),
    )


def ternary_ct_pack(gguf: GGUFFile, tensor: str, rows: np.ndarray | None = None):
    """Read a ternary tensor, optionally reorder rows, and pack to ct_pack INT4."""
    tb = gguf.read_ternary(tensor)
    return _t.trits_to_ct_pack_int4(_reindex(tb, rows))


def ternary_dense_bf16_bits(gguf: GGUFFile, tensor: str) -> np.ndarray:
    """Decode a ternary tensor to dense BF16 bits, one row chunk at a time."""
    info = gguf.info(tensor)
    rows, cols = info.shape[0], info.shape[1]
    out = np.empty((rows, cols), dtype=np.uint16)
    step = max(1, (1 << 24) // max(cols, 1))  # bound the working set
    for lo in range(0, rows, step):
        hi = min(rows, lo + step)
        tb = gguf.read_ternary(tensor, lo, hi)
        dense = tb.values.reshape(hi - lo, cols).astype(np.float32) * tb.scales.astype(
            np.float32
        ).repeat(_t.TERNARY_GROUP, axis=1)
        out[lo:hi] = f32_to_bf16_bits(dense)
    return out


# --------------------------------------------------------------------------- #
# Minimal safetensors writer (numpy only; no `safetensors` dependency)         #
# --------------------------------------------------------------------------- #
_ST_DTYPE = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32"}


@dataclass
class _Entry:
    dtype: str
    array: np.ndarray  # contiguous little-endian bytes source


class SafeTensorsWriter:
    """Accumulate named arrays and write one .safetensors file."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}

    def add_packed(self, name: str, weight_packed: np.ndarray, weight_scale_bits: np.ndarray) -> None:
        self.add(name + ".weight_packed", "I32", np.ascontiguousarray(weight_packed, dtype="<i4"))
        self.add(name + ".weight_scale", "BF16", np.ascontiguousarray(weight_scale_bits, dtype="<u2"))

    def add_bf16(self, name: str, bits: np.ndarray) -> None:
        self.add(name, "BF16", np.ascontiguousarray(bits, dtype="<u2"))

    def add_f32(self, name: str, values: np.ndarray) -> None:
        self.add(name, "F32", np.ascontiguousarray(values, dtype="<f4"))

    def add(self, name: str, dtype: str, array: np.ndarray) -> None:
        if name in self._entries:
            raise ValueError(f"duplicate tensor {name}")
        self._entries[name] = _Entry(dtype, array)

    def write(self, path: Path) -> int:
        header: dict[str, Any] = {}
        offset = 0
        blobs: list[bytes] = []
        for name in sorted(self._entries):
            e = self._entries[name]
            raw = e.array.tobytes()
            header[name] = {
                "dtype": e.dtype,
                "shape": list(e.array.shape),
                "data_offsets": [offset, offset + len(raw)],
            }
            blobs.append(raw)
            offset += len(raw)
        head = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(head)) % 8
        head += b" " * pad
        with path.open("wb") as handle:
            handle.write(struct.pack("<Q", len(head)))
            handle.write(head)
            for raw in blobs:
                handle.write(raw)
        return len(self._entries)


# --------------------------------------------------------------------------- #
# config.json                                                                  #
# --------------------------------------------------------------------------- #
def _kv(gguf: GGUFFile, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in gguf.kv:
            return gguf.kv[key]
    return default


def build_config(gguf: GGUFFile, g: Geometry, mtp_layers: int) -> tuple[dict[str, Any], list[str]]:
    arch = str(_kv(gguf, "general.architecture", default="qwen35"))
    defaulted: list[str] = []

    def scalar(suffixes: tuple[str, ...], default: Any, label: str) -> Any:
        keys = [f"{arch}.{s}" for s in suffixes] + list(suffixes)
        val = _kv(gguf, *keys, default=None)
        if val is None:
            defaulted.append(label)
            return default
        return val

    rot_dim = int(scalar(("rope.dimension_count",), g.attn_head_dim // 4, "rope.dimension_count"))
    layer_types = [
        "full_attention" if full_attention_layer(gguf, i) else "linear_attention"
        for i in range(g.layers)
    ]
    eos = int(_kv(gguf, "tokenizer.ggml.eos_token_id", default=0))
    image = _kv(gguf, "tokenizer.ggml.image_token_id", f"{arch}.image_token_id")
    config = {
        "architectures": ["Qwen35ForCausalLM"],
        "model_type": arch,
        "hidden_size": g.hidden,
        "intermediate_size": g.intermediate,
        "vocab_size": g.vocabulary,
        "num_hidden_layers": g.layers,
        "num_attention_heads": g.attn_heads,
        "num_key_value_heads": g.kv_heads,
        "head_dim": g.attn_head_dim,
        "rope_parameters": {
            "rope_theta": float(scalar(("rope.freq_base",), 1.0e6, "rope.freq_base")),
            "partial_rotary_factor": rot_dim / g.attn_head_dim,
        },
        "max_position_embeddings": int(scalar(("context_length",), 262144, "context_length")),
        "linear_num_key_heads": g.gdn_key_heads,
        "linear_num_value_heads": g.gdn_value_heads,
        "linear_key_head_dim": g.gdn_head_dim,
        "linear_value_head_dim": g.gdn_head_dim,
        "linear_conv_kernel_dim": g.gdn_taps,
        "rms_norm_eps": float(scalar(("attention.layer_norm_rms_epsilon",), 1.0e-6, "rms_norm_eps")),
        "eos_token_id": eos,
        "mtp_num_hidden_layers": mtp_layers,
        "layer_types": layer_types,
    }
    if image is not None:
        config["image_token_id"] = int(image)
    return config, defaulted


# --------------------------------------------------------------------------- #
# The conversion                                                               #
# --------------------------------------------------------------------------- #
def convert(gguf: GGUFFile, out_dir: Path, mtp_layers: int = 0) -> dict[str, Any]:
    g = infer_geometry(gguf)
    w = SafeTensorsWriter()
    LM = "model.language_model."

    # Top level. embed and lm_head are dense BF16 the qengine way: QEngine mmaps the
    # embedding and quantizes lm_head itself at load (gather_bf16 / quantize_w4_rtn,
    # src/model.cpp lm_head load). lm_head.weight stays in the rotated basis (it consumes
    # the rotated final hidden); token_embd is inverse-rotated and its basis is a 3b item.
    w.add_bf16(LM + "embed_tokens.weight", ternary_dense_bf16_bits(gguf, "token_embd.weight"))
    w.add_bf16("lm_head.weight", ternary_dense_bf16_bits(gguf, "output.weight"))
    w.add_bf16(LM + "norm.weight", norm_weight_bits(gguf.read_direct("output_norm.weight"), offset=True))

    hd, kd = g.gdn_head_dim, g.gdn_key_dim
    for i in range(g.layers):
        blk, lp = f"blk.{i}.", f"{LM}layers.{i}."
        w.add_bf16(lp + "input_layernorm.weight",
                   norm_weight_bits(gguf.read_direct(blk + "attn_norm.weight"), offset=True))
        w.add_bf16(lp + "post_attention_layernorm.weight",
                   norm_weight_bits(gguf.read_direct(blk + "post_attention_norm.weight"), offset=True))
        w.add_packed(lp + "mlp.gate_proj", *ternary_ct_pack(gguf, blk + "ffn_gate.weight"))
        w.add_packed(lp + "mlp.up_proj", *ternary_ct_pack(gguf, blk + "ffn_up.weight"))
        w.add_packed(lp + "mlp.down_proj", *ternary_ct_pack(gguf, blk + "ffn_down.weight"))

        if full_attention_layer(gguf, i):
            sa = lp + "self_attn."
            w.add_packed(sa + "q_proj", *ternary_ct_pack(gguf, blk + "attn_q.weight"))
            w.add_packed(sa + "k_proj", *ternary_ct_pack(gguf, blk + "attn_k.weight"))
            w.add_packed(sa + "v_proj", *ternary_ct_pack(gguf, blk + "attn_v.weight"))
            w.add_packed(sa + "o_proj", *ternary_ct_pack(gguf, blk + "attn_output.weight"))
            w.add_bf16(sa + "q_norm.weight",
                       norm_weight_bits(gguf.read_direct(blk + "attn_q_norm.weight"), offset=True))
            w.add_bf16(sa + "k_norm.weight",
                       norm_weight_bits(gguf.read_direct(blk + "attn_k_norm.weight"), offset=True))
            continue

        la = lp + "linear_attn."
        # in_proj_qkv: [query | key | value-untiled], the exact row layout QEngine slices.
        qkv_rows = np.concatenate([
            np.arange(2 * kd),
            untile_rows(g.gdn_value_dim, hd, 2 * kd, g),
        ])
        w.add_packed(la + "in_proj_qkv", *ternary_ct_pack(gguf, blk + "attn_qkv.weight", qkv_rows))
        w.add_packed(la + "in_proj_z",
                     *ternary_ct_pack(gguf, blk + "attn_gate.weight", untile_rows(g.gdn_value_dim, hd, 0, g)))
        w.add_packed(la + "out_proj", *ternary_ct_pack(gguf, blk + "ssm_out.weight"))

        vperm = untile_rows(g.gdn_value_heads, 1, 0, g)
        w.add_bf16(la + "in_proj_a.weight", f32_to_bf16_bits(gguf.read_direct(blk + "ssm_alpha.weight")[vperm]))
        w.add_bf16(la + "in_proj_b.weight", f32_to_bf16_bits(gguf.read_direct(blk + "ssm_beta.weight")[vperm]))

        # conv1d [channels, taps]: q|k natural, value channels untiled; no transpose.
        taps = gguf.read_direct(blk + "ssm_conv1d.weight")
        conv = np.concatenate([taps[: 2 * kd], taps[untile_rows(g.gdn_value_dim, hd, 2 * kd, g)]])
        w.add_bf16(la + "conv1d.weight", f32_to_bf16_bits(conv))

        w.add_f32(la + "A_log", a_log_from_ssm_a(gguf.read_direct(blk + "ssm_a")[vperm]))
        w.add_f32(la + "dt_bias", np.asarray(gguf.read_direct(blk + "ssm_dt.bias")[vperm], dtype=np.float32))
        w.add_bf16(la + "norm.weight",
                   norm_weight_bits(gguf.read_direct(blk + "ssm_norm.weight"), offset=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    tensor_count = w.write(out_dir / "model.safetensors")
    config, defaulted = build_config(gguf, g, mtp_layers)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    report = {
        "source_architecture": str(_kv(gguf, "general.architecture", default="?")),
        "geometry": vars(g),
        "tensor_count": tensor_count,
        "layer_types": config["layer_types"],
        "config_fields_defaulted": defaulted,
        "pending_3b": ["model.language_model.embed_tokens.weight basis (inverse-rotated); "
                       "ternary projections are Hadamard-rotated and need the activation rotation"],
    }
    (out_dir / "qengine_convert.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Convert a ternary Bonsai (qwen35) GGUF to a QEngine checkpoint.")
    ap.add_argument("gguf", help="path to the PTQ1_0 or PQ2_0 Bonsai GGUF")
    ap.add_argument("out_dir", help="output QEngine checkpoint directory (created)")
    ap.add_argument("--mtp-layers", type=int, default=0, help="mtp_num_hidden_layers for config.json")
    args = ap.parse_args(argv)
    report = convert(GGUFFile(args.gguf), Path(args.out_dir), args.mtp_layers)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
