"""Repack handles the sub-4-bit GGML block quants Unsloth ships for Qwen4-35B-A3B.

The real UD-Q3_K_XL / IQ3_S / IQ3_XXS / Q2_K_XL / IQ2_M / IQ2_XXS shards mix Q4_K,
IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS and IQ2_XXS experts. Repack cuts the outermost
(expert) axis, so each expert is a whole number of rows and the quant block size
(256 values for every K/IQ super-block type) never gets split.
"""

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as Q
from gguf.quants import quant_shape_to_byte_shape

from tierwiseai.profile import Profile
from tierwiseai.repack import _block_type_size, expert_order, repack_gguf

LOW_BIT = [
    Q.Q2_K,
    Q.Q3_K,
    Q.Q4_K,
    Q.IQ1_S,
    Q.IQ1_M,
    Q.IQ2_XXS,
    Q.IQ2_XS,
    Q.IQ2_S,
    Q.IQ3_XXS,
    Q.IQ3_S,
    Q.IQ4_NL,
    Q.IQ4_XS,
]

N_EXPERT, N_EMBD, N_FF = 8, 256, 512


def _blob(logical, qtype, seed):
    shape = quant_shape_to_byte_shape(tuple(logical), qtype)
    flat = np.arange(int(np.prod(shape)), dtype=np.uint64)
    return ((flat * 7 + seed * 31) % 251).astype(np.uint8).reshape(shape)


def _write(path, types):
    gate, up, down = types
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(1)
    writer.add_expert_count(N_EXPERT)
    writer.add_expert_used_count(2)
    writer.add_expert_group_count(1)
    writer.add_embedding_length(N_EMBD)
    blobs = {}
    for seed, (name, qtype, logical) in enumerate(
        [
            ("blk.0.ffn_gate_exps.weight", gate, (N_EXPERT, N_FF, N_EMBD)),
            ("blk.0.ffn_up_exps.weight", up, (N_EXPERT, N_FF, N_EMBD)),
            ("blk.0.ffn_down_exps.weight", down, (N_EXPERT, N_EMBD, N_FF)),
        ],
        start=1,
    ):
        blobs[name] = _blob(logical, qtype, seed)
        writer.add_tensor(name, blobs[name], raw_dtype=qtype)
    router = np.arange(N_EXPERT * N_EMBD, dtype=np.float32).reshape(N_EXPERT, N_EMBD)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", router)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return blobs


@pytest.mark.parametrize("qtype", LOW_BIT, ids=lambda q: q.name)
def test_every_low_bit_type_has_a_256_or_32_value_block(qtype):
    block, type_size = GGML_QUANT_SIZES[qtype]
    assert block in (32, 256)
    assert type_size > 0
    # Both Qwen4 expert row lengths (2048 and 512) are whole blocks.
    assert 2048 % block == 0 and 512 % block == 0


@pytest.mark.parametrize("qtype", LOW_BIT, ids=lambda q: q.name)
def test_repack_splits_each_low_bit_expert_tensor_and_keeps_bytes(tmp_path, qtype):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    blobs = _write(src, (qtype, qtype, qtype))
    counts = [1.0, 50.0, 3.0, 9.0, 2.0, 30.0, 1.0, 4.0]
    report = repack_gguf(src, dst, Profile("q", "t", {0: counts}), hot_coverage=0.7)
    order = report["layers"]["0"]["order"]
    n_hot = report["layers"]["0"]["n_hot"]
    assert order == expert_order(counts)
    assert 0 < n_hot < N_EXPERT

    reader = GGUFReader(str(dst))
    by_name = {str(t.name): t for t in reader.tensors}
    for name in ("gate", "up", "down"):
        full = f"blk.0.ffn_{name}_exps.weight"
        hot, cold = by_name[full], by_name[full + ".cold"]
        assert hot.tensor_type == qtype and cold.tensor_type == qtype
        assert int(hot.shape[-1]) == n_hot
        assert int(cold.shape[-1]) == N_EXPERT - n_hot
        # Row geometry of the non-expert dims is unchanged.
        assert [int(x) for x in hot.shape[:-1]] == [int(x) for x in cold.shape[:-1]]
        merged = np.concatenate(
            [np.ascontiguousarray(hot.data), np.ascontiguousarray(cold.data)], axis=0
        )
        restored = np.empty_like(merged)
        restored[order] = merged
        assert np.array_equal(restored, blobs[full]), f"{qtype.name} {name} bytes changed"
        # block_size * type_size accounting used by the VRAM estimate
        _block, type_size = _block_type_size(hot)
        assert type_size == GGML_QUANT_SIZES[qtype][1]


def test_repack_mixed_unsloth_style_types_and_vram_estimate(tmp_path):
    """gate/up IQ3_XXS with down IQ3_S (UD-Q2_K_XL layout) and a tight VRAM budget."""
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    _write(src, (Q.IQ3_XXS, Q.IQ3_XXS, Q.IQ3_S))
    bytes_per_expert = (
        N_FF * N_EMBD // 256 * GGML_QUANT_SIZES[Q.IQ3_XXS][1] * 2
        + N_EMBD * N_FF // 256 * GGML_QUANT_SIZES[Q.IQ3_S][1]
    )
    counts = [1.0, 50.0, 3.0, 9.0, 2.0, 30.0, 1.0, 4.0]
    router_bytes = N_EXPERT * N_EMBD * 4
    reserve_mib = 1.0
    # Leave room for exactly 3 hot experts after the router and the reserve.
    budget_bytes = router_bytes + 3 * bytes_per_expert + int(reserve_mib * 1024 * 1024) + 16
    report = repack_gguf(
        src,
        dst,
        Profile("q", "t", {0: counts}),
        vram_budget_mib=budget_bytes / (1024 * 1024),
        vram_reserve_mib=reserve_mib,
    )
    assert report["layers"]["0"]["n_hot"] == 3
    assert report["estimated_gpu_mib"] * 1024 * 1024 <= budget_bytes
