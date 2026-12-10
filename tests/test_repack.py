import gc
import tracemalloc

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES
from gguf.quants import quant_shape_to_byte_shape

from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.orchestrate import host_fallback_detected, reseed_body
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_mock
from tierwiseai.profile import Profile, mock_profile
from tierwiseai.repack import (
    RepackError,
    _hot_cold,
    expert_order,
    repack_gguf,
    router_logits,
    unpermute,
    write_cache_seed,
)


def _write_qwen(path, n_expert=4, n_embd=4, n_ff=4):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(1)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(2)
    writer.add_embedding_length(n_embd)
    writer.add_expert_group_count(1)
    rng = np.random.default_rng(0)
    gate = rng.normal(size=(n_expert, n_embd)).astype(np.float32)
    experts = rng.normal(size=(n_expert, n_ff, n_embd)).astype(np.float32)
    bias = np.arange(n_expert, dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", gate)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", experts)
    writer.add_tensor("blk.0.ffn_up_exps.weight", experts + 1)
    writer.add_tensor("blk.0.ffn_down_exps.weight", experts + 2)
    writer.add_tensor("blk.0.exp_probs_b", bias)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return gate


def test_repack_preserves_router_outputs(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    gate = _write_qwen(src)
    counts = [1.0, 50.0, 3.0, 2.0]
    profile = Profile(name="t", source="test", layers={0: counts})
    report = repack_gguf(src, dst, profile, hot_coverage=0.8)
    order = report["layers"]["0"]["order"]
    assert order == expert_order(counts)
    assert report["hot_coverage"] == 0.8
    assert report["n_experts_total"] == 4
    assert report["n_hot_total"] == report["layers"]["0"]["n_hot"]
    assert order[0] == 1  # the hottest expert moves to id 0

    reader = GGUFReader(str(dst))
    names = {str(t.name): np.array(t.data) for t in reader.tensors}
    assert "blk.0.ffn_gate_exps.weight.cold" in names
    hot = names["blk.0.ffn_gate_exps.weight"]
    cold = names["blk.0.ffn_gate_exps.weight.cold"]
    assert hot.shape[0] + cold.shape[0] == 4
    new_gate = names["blk.0.ffn_gate_inp.weight"]
    hidden = np.arange(gate.shape[1], dtype=np.float32)
    original = router_logits(gate, hidden)
    permuted = router_logits(new_gate, hidden)
    assert np.allclose(unpermute(permuted, order), original)
    new_bias = names["blk.0.exp_probs_b"]
    assert np.allclose(unpermute(new_bias, order), np.arange(4, dtype=np.float32))


def test_repack_refuses_grouped_routing(tmp_path):
    path = tmp_path / "grouped.gguf"
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_expert_count(4)
    writer.add_expert_group_count(4)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((4, 2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    try:
        repack_gguf(path, tmp_path / "out.gguf", Profile("g", "t", {0: [1, 2, 3, 4]}))
    except RepackError as exc:
        assert "expert_group_count" in str(exc)
    else:
        raise AssertionError("grouped routing should be refused")


def test_split_plan_anchors_hot_and_cold_patterns():
    model = synthetic_moe(n_layer=1, n_expert=8, expert_bytes=1000, layer_dense_bytes=0, global_dense_bytes=0)
    model.layers[0].n_hot = 2
    model.layers[0].cold_expert_bytes = 750
    plan = build_plan(probe_mock(), model, mock_profile(n_expert=8, n_layer=1), calibration=None)
    command = plan["command"]
    assert r"weight\.cold$" in command
    assert r"weight$" in command


def test_seed_file_and_fallback_marker(tmp_path):
    path = tmp_path / "seed.txt"
    write_cache_seed(Profile("s", "t", {0: [1.0, 9.0, 0.0, 0.0]}), path, hot_coverage=0.8)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# tierwise-moe-cache-seed 1")
    assert "0 1 " in text
    assert reseed_body(str(path)) == {"path": str(path)}
    assert host_fallback_detected("GGML_GPU_HOST_FALLBACK: device 0 allocation of 512.00 MiB")
    assert not host_fallback_detected("cudaMalloc failed")


def _quant_blob(logical, qtype, seed: int) -> np.ndarray:
    shape = quant_shape_to_byte_shape(tuple(logical), qtype)
    flat = np.arange(int(np.prod(shape)), dtype=np.uint64)
    blob = ((flat + seed * 17) % 251).astype(np.uint8)
    return blob.reshape(shape)


def _add_quant(writer, name: str, logical, qtype, seed: int) -> np.ndarray:
    blob = _quant_blob(logical, qtype, seed)
    writer.add_tensor(name, blob, raw_dtype=qtype)
    return blob


def _ggml_dims(tensor) -> list[int]:
    return [int(x) for x in tensor.shape]


def _meta_int(reader, key: str) -> int:
    return int(reader.fields[key].contents())


def _restore_axis0(parts: list[np.ndarray], order: list[int]) -> np.ndarray:
    merged = np.concatenate([np.ascontiguousarray(part) for part in parts], axis=0)
    return unpermute(merged, order)


def test_repack_quantized_tensors_roundtrip_and_match_patch_0003(tmp_path):
    """Q4_K / Q6_K / Q5_K / Q8_0 / Q4_0 / BF16 stay block-aligned and load-shaped.

    Patch 0003 reads ne[2] of blk.N.ffn_{gate,up,down}_exps.weight and the
    matching .weight.cold tensors. Those counts must add up to n_expert, and
    the other GGML dimensions must be unchanged. Router rows and exp_probs_b
    are permuted, not split. Passthrough tensors keep their exact bytes.
    """
    n_expert, n_embd, n_ff, vocab = 8, 256, 512, 32
    counts0 = [4.0, 30.0, 10.0, 40.0, 3.0, 5.0, 2.0, 1.0]
    counts1 = [1.0, 1.0, 1.0, 1.0, 80.0, 1.0, 1.0, 1.0]
    src = tmp_path / "quant.gguf"
    dst = tmp_path / "quant-repacked.gguf"
    writer = GGUFWriter(str(src), "qwen3moe")
    writer.add_block_count(3)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(2)
    writer.add_expert_group_count(1)
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_expert_feed_forward_length(n_ff)
    writer.add_head_count(16)
    writer.add_custom_alignment(64)
    writer.add_array("tokenizer.ggml.tokens", ["<pad>", "hello"])
    writer.add_array("tokenizer.ggml.scores", [0.0, 1.5])

    blobs: dict[str, np.ndarray] = {}
    gate0 = (n_expert, n_ff, n_embd)
    down0 = (n_expert, n_embd, n_ff)
    blobs["blk.0.ffn_gate_exps.weight"] = _add_quant(writer, "blk.0.ffn_gate_exps.weight", gate0, GGMLQuantizationType.Q4_K, 1)
    blobs["blk.0.ffn_up_exps.weight"] = _add_quant(writer, "blk.0.ffn_up_exps.weight", gate0, GGMLQuantizationType.Q6_K, 2)
    blobs["blk.0.ffn_down_exps.weight"] = _add_quant(writer, "blk.0.ffn_down_exps.weight", down0, GGMLQuantizationType.Q5_K, 3)
    router0 = np.arange(n_expert * n_embd, dtype=np.float32).reshape(n_expert, n_embd)
    blobs["blk.0.ffn_gate_inp.weight"] = router0
    writer.add_tensor("blk.0.ffn_gate_inp.weight", router0)
    blobs["blk.0.exp_probs_b"] = _add_quant(writer, "blk.0.exp_probs_b", (n_expert,), GGMLQuantizationType.BF16, 4)
    scale0 = np.arange(n_expert, dtype=np.float32)
    blobs["blk.0.ffn_gate_exps.weight.scale"] = scale0
    writer.add_tensor("blk.0.ffn_gate_exps.weight.scale", scale0)
    blobs["blk.0.ffn_up_exps.weight.scale"] = _add_quant(
        writer, "blk.0.ffn_up_exps.weight.scale", (n_expert, 32), GGMLQuantizationType.Q8_0, 5
    )
    blobs["blk.0.attn_q.weight"] = _add_quant(writer, "blk.0.attn_q.weight", (n_embd, n_embd), GGMLQuantizationType.Q4_0, 6)
    norm0 = np.linspace(-1, 1, n_embd, dtype=np.float16)
    blobs["blk.0.attn_norm.weight"] = norm0
    writer.add_tensor("blk.0.attn_norm.weight", norm0)

    blobs["blk.1.ffn_gate_exps.weight"] = _add_quant(writer, "blk.1.ffn_gate_exps.weight", gate0, GGMLQuantizationType.Q8_0, 7)
    blobs["blk.1.ffn_up_exps.weight"] = _add_quant(writer, "blk.1.ffn_up_exps.weight", gate0, GGMLQuantizationType.Q4_0, 8)
    blobs["blk.1.ffn_down_exps.weight"] = _add_quant(writer, "blk.1.ffn_down_exps.weight", down0, GGMLQuantizationType.Q8_0, 9)
    blobs["blk.1.ffn_gate_inp.weight"] = _add_quant(
        writer, "blk.1.ffn_gate_inp.weight", (n_expert, n_embd), GGMLQuantizationType.Q8_0, 10
    )
    bias1 = np.arange(n_expert, dtype=np.float32) + 0.25
    blobs["blk.1.exp_probs_b"] = bias1
    writer.add_tensor("blk.1.exp_probs_b", bias1)

    blobs["blk.2.ffn_gate_exps.weight"] = _add_quant(writer, "blk.2.ffn_gate_exps.weight", gate0, GGMLQuantizationType.Q4_K, 11)
    router2 = (np.arange(n_expert * n_embd, dtype=np.float32) * 0.5).reshape(n_expert, n_embd)
    blobs["blk.2.ffn_gate_inp.weight"] = router2
    writer.add_tensor("blk.2.ffn_gate_inp.weight", router2)

    blobs["token_embd.weight"] = _add_quant(writer, "token_embd.weight", (vocab, n_embd), GGMLQuantizationType.Q6_K, 12)
    blobs["output.weight"] = _add_quant(writer, "output.weight", (vocab, n_embd), GGMLQuantizationType.Q5_K, 13)
    out_norm = np.arange(n_embd, dtype=np.float32)
    blobs["output_norm.weight"] = out_norm
    writer.add_tensor("output_norm.weight", out_norm)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    profile = Profile("q", "test", {0: counts0, 1: counts1})
    report = repack_gguf(src, dst, profile, hot_coverage=0.75)
    order0 = report["layers"]["0"]["order"]
    order1 = report["layers"]["1"]["order"]
    n_hot0 = report["layers"]["0"]["n_hot"]
    n_hot1 = report["layers"]["1"]["n_hot"]
    assert order0 == expert_order(counts0)
    assert order0 != list(range(n_expert))
    assert n_hot0 == 3
    assert order1[0] == 4
    assert n_hot1 == 1
    assert "2" not in report["layers"]

    reader = GGUFReader(str(dst))
    by_name = {str(t.name): t for t in reader.tensors}
    assert _meta_int(reader, "qwen3moe.expert_count") == n_expert
    assert _meta_int(reader, "qwen3moe.expert_used_count") == 2
    assert _meta_int(reader, "qwen3moe.expert_group_count") == 1
    assert _meta_int(reader, "qwen3moe.embedding_length") == n_embd
    assert _meta_int(reader, "qwen3moe.feed_forward_length") == n_ff
    assert _meta_int(reader, "qwen3moe.expert_feed_forward_length") == n_ff
    assert _meta_int(reader, "qwen3moe.block_count") == 3
    assert _meta_int(reader, "qwen3moe.attention.head_count") == 16
    assert _meta_int(reader, "general.alignment") == 64
    assert _meta_int(reader, "general.tierwise_expert_split") == 1
    assert str(reader.fields["general.architecture"].contents()) == "qwen3moe"
    assert reader.fields["tokenizer.ggml.tokens"].contents() == ["<pad>", "hello"]
    assert reader.fields["tokenizer.ggml.scores"].contents() == pytest.approx([0.0, 1.5])

    expected = {
        "blk.0.ffn_gate_exps.weight": (GGMLQuantizationType.Q4_K, [n_embd, n_ff, n_hot0]),
        "blk.0.ffn_gate_exps.weight.cold": (GGMLQuantizationType.Q4_K, [n_embd, n_ff, n_expert - n_hot0]),
        "blk.0.ffn_up_exps.weight": (GGMLQuantizationType.Q6_K, [n_embd, n_ff, n_hot0]),
        "blk.0.ffn_up_exps.weight.cold": (GGMLQuantizationType.Q6_K, [n_embd, n_ff, n_expert - n_hot0]),
        "blk.0.ffn_down_exps.weight": (GGMLQuantizationType.Q5_K, [n_ff, n_embd, n_hot0]),
        "blk.0.ffn_down_exps.weight.cold": (GGMLQuantizationType.Q5_K, [n_ff, n_embd, n_expert - n_hot0]),
        "blk.1.ffn_gate_exps.weight": (GGMLQuantizationType.Q8_0, [n_embd, n_ff, n_hot1]),
        "blk.1.ffn_gate_exps.weight.cold": (GGMLQuantizationType.Q8_0, [n_embd, n_ff, n_expert - n_hot1]),
        "blk.1.ffn_up_exps.weight": (GGMLQuantizationType.Q4_0, [n_embd, n_ff, n_hot1]),
        "blk.1.ffn_up_exps.weight.cold": (GGMLQuantizationType.Q4_0, [n_embd, n_ff, n_expert - n_hot1]),
        "blk.1.ffn_down_exps.weight": (GGMLQuantizationType.Q8_0, [n_ff, n_embd, n_hot1]),
        "blk.1.ffn_down_exps.weight.cold": (GGMLQuantizationType.Q8_0, [n_ff, n_embd, n_expert - n_hot1]),
    }
    for name, (qtype, dims) in expected.items():
        tensor = by_name[name]
        assert tensor.tensor_type == qtype
        assert _ggml_dims(tensor) == dims
    for prefix in ("blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"):
        hot_ne = _ggml_dims(by_name[prefix + ".weight"])
        cold_ne = _ggml_dims(by_name[prefix + ".weight.cold"])
        assert hot_ne[2] + cold_ne[2] == n_expert
        assert hot_ne[:2] == cold_ne[:2]
    assert _ggml_dims(by_name["blk.0.ffn_gate_exps.weight"])[2] == _ggml_dims(by_name["blk.0.ffn_up_exps.weight"])[2]
    assert _ggml_dims(by_name["blk.0.ffn_gate_exps.weight"])[2] == _ggml_dims(by_name["blk.0.ffn_down_exps.weight"])[2]
    assert _ggml_dims(by_name["blk.0.ffn_gate_exps.weight.cold"])[2] == _ggml_dims(by_name["blk.0.ffn_down_exps.weight.cold"])[2]

    split_pairs = [
        ("blk.0.ffn_gate_exps.weight", order0),
        ("blk.0.ffn_up_exps.weight", order0),
        ("blk.0.ffn_down_exps.weight", order0),
        ("blk.1.ffn_gate_exps.weight", order1),
        ("blk.1.ffn_up_exps.weight", order1),
        ("blk.1.ffn_down_exps.weight", order1),
    ]
    for name, order in split_pairs:
        hot = by_name[name]
        cold = by_name[_cold_name(name)]
        original = blobs[name]
        assert hot.data.shape[-1] == original.shape[-1]
        assert cold.data.shape[-1] == original.shape[-1]
        assert int(hot.n_bytes) + int(cold.n_bytes) == int(original.nbytes)
        restored = _restore_axis0([hot.data, cold.data], order)
        assert restored.shape == original.shape
        assert np.array_equal(restored, original)

    hidden = np.arange(n_embd, dtype=np.float32)
    new_router0 = np.array(by_name["blk.0.ffn_gate_inp.weight"].data)
    assert by_name["blk.0.ffn_gate_inp.weight"].tensor_type == GGMLQuantizationType.F32
    assert _ggml_dims(by_name["blk.0.ffn_gate_inp.weight"]) == [n_embd, n_expert]
    assert np.allclose(unpermute(router_logits(new_router0, hidden), order0), router_logits(router0, hidden))

    new_scale = np.array(by_name["blk.0.ffn_gate_exps.weight.scale"].data)
    assert np.array_equal(unpermute(new_scale, order0), scale0)

    qscale = by_name["blk.0.ffn_up_exps.weight.scale"]
    assert qscale.tensor_type == GGMLQuantizationType.Q8_0
    assert _ggml_dims(qscale) == [32, n_expert]
    assert np.array_equal(_restore_axis0([qscale.data], order0), blobs["blk.0.ffn_up_exps.weight.scale"])

    bias = by_name["blk.0.exp_probs_b"]
    assert bias.tensor_type == GGMLQuantizationType.BF16
    assert _ggml_dims(bias) == [n_expert]
    type_size = GGML_QUANT_SIZES[GGMLQuantizationType.BF16][1]
    restored_bias = unpermute(np.array(bias.data).reshape(n_expert, type_size), order0).reshape(bias.data.shape)
    assert np.array_equal(restored_bias, blobs["blk.0.exp_probs_b"])

    qrouter = by_name["blk.1.ffn_gate_inp.weight"]
    assert qrouter.tensor_type == GGMLQuantizationType.Q8_0
    assert _ggml_dims(qrouter) == [n_embd, n_expert]
    assert np.array_equal(_restore_axis0([qrouter.data], order1), blobs["blk.1.ffn_gate_inp.weight"])
    fbias = np.array(by_name["blk.1.exp_probs_b"].data)
    assert by_name["blk.1.exp_probs_b"].tensor_type == GGMLQuantizationType.F32
    assert np.allclose(unpermute(fbias, order1), bias1)

    passthrough = [
        "blk.0.attn_q.weight",
        "blk.0.attn_norm.weight",
        "blk.2.ffn_gate_exps.weight",
        "blk.2.ffn_gate_inp.weight",
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
    ]
    types = {
        "blk.0.attn_q.weight": GGMLQuantizationType.Q4_0,
        "blk.0.attn_norm.weight": GGMLQuantizationType.F16,
        "blk.2.ffn_gate_exps.weight": GGMLQuantizationType.Q4_K,
        "blk.2.ffn_gate_inp.weight": GGMLQuantizationType.F32,
        "token_embd.weight": GGMLQuantizationType.Q6_K,
        "output.weight": GGMLQuantizationType.Q5_K,
        "output_norm.weight": GGMLQuantizationType.F32,
    }
    for name in passthrough:
        tensor = by_name[name]
        assert tensor.tensor_type == types[name]
        assert np.array_equal(np.ascontiguousarray(tensor.data), blobs[name])
    assert "blk.2.ffn_gate_exps.weight.cold" not in by_name
    assert _ggml_dims(by_name["blk.2.ffn_gate_exps.weight"]) == [n_embd, n_ff, n_expert]
    assert _ggml_dims(by_name["token_embd.weight"]) == [n_embd, vocab]
    assert _ggml_dims(by_name["blk.0.attn_norm.weight"]) == [n_embd]
    assert _ggml_dims(by_name["output_norm.weight"]) == [n_embd]


def _cold_name(name: str) -> str:
    if name.endswith(".weight"):
        return name[: -len(".weight")] + ".weight.cold"
    return name + ".cold"


def test_repack_refuses_expert_axis_that_is_not_the_last_ggml_dim(tmp_path):
    path = tmp_path / "bad-axis.gguf"
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_expert_count(4)
    writer.add_expert_group_count(1)
    # numpy (n_ff, n_expert, n_embd) stores ne[2] = n_embd. Splitting that
    # axis would leave ne[2] unchanged and the Qwen3-MoE patch would abort.
    writer.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((8, 4, 16), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(RepackError, match="last GGML dimension"):
        repack_gguf(path, tmp_path / "out.gguf", Profile("g", "t", {0: [1, 9, 1, 1]}), hot_coverage=0.5)


def test_repack_refuses_to_split_inside_quantization_blocks(tmp_path):
    n_expert = 32
    path = tmp_path / "packed-row.gguf"
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_expert_count(n_expert)
    writer.add_expert_group_count(1)
    # Last numpy axis is ne[0], the Q8_0 row. n_expert lives inside the blocks.
    logical = (64, 64, n_expert)
    blob = _quant_blob(logical, GGMLQuantizationType.Q8_0, 3)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", blob, raw_dtype=GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    counts = [100.0] + [1.0] * (n_expert - 1)
    with pytest.raises(RepackError, match="quantization blocks"):
        repack_gguf(path, tmp_path / "out.gguf", Profile("g", "t", {0: counts}), hot_coverage=0.5)


def test_bf16_expert_axis_repacks_as_whole_elements():
    # Block size 1: the expert axis can be the quantized row, two bytes per value.
    tensor = type("T", (), {})()
    tensor.name = "blk.0.exp_probs_b"
    tensor.tensor_type = GGMLQuantizationType.BF16
    tensor.shape = np.array([4], dtype=np.uint64)
    tensor.data = np.arange(8, dtype=np.uint8)
    tensor.n_bytes = 8
    order = [2, 0, 3, 1]
    hot, cold = _hot_cold(tensor, order, 0, 2)
    merged = np.concatenate([np.ascontiguousarray(hot), np.ascontiguousarray(cold)])
    restored = unpermute(merged.reshape(4, 2), order).reshape(8)
    assert np.array_equal(restored, tensor.data)
    assert hot.nbytes + cold.nbytes == tensor.n_bytes


def test_repack_streams_quantized_payloads(tmp_path, monkeypatch):
    import gguf

    n_expert = 4
    src = tmp_path / "wide.gguf"
    dst = tmp_path / "wide-repacked.gguf"
    writer = GGUFWriter(str(src), "qwen3moe")
    writer.add_expert_count(n_expert)
    writer.add_expert_group_count(1)
    expert = _quant_blob((n_expert, 32, 32), GGMLQuantizationType.Q8_0, 1)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", expert, raw_dtype=GGMLQuantizationType.Q8_0)
    router = np.arange(n_expert * 32, dtype=np.float32).reshape(n_expert, 32)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", router)
    payload = int(expert.nbytes)
    # Several multi-megabyte quantized tensors. Holding a second copy of each
    # would show up in tracemalloc; streaming writes them from the memmap.
    wide = (1024, 4096)
    for index, seed in enumerate((20, 21, 22, 23, 24, 25)):
        blob = np.zeros(quant_shape_to_byte_shape(wide, GGMLQuantizationType.Q8_0), dtype=np.uint8)
        blob[0, 0] = seed
        writer.add_tensor(f"blk.9.attn_q.weight.{index}", blob, raw_dtype=GGMLQuantizationType.Q8_0)
        payload += int(blob.nbytes)
        del blob
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    del writer, expert, router
    gc.collect()

    stored = {"n": 0}

    def forbid_add_tensor(self, *args, **kwargs):
        raise AssertionError("repack kept a tensor payload via GGUFWriter.add_tensor")

    orig_write = gguf.GGUFWriter.write_tensor_data

    def spy_write(self, tensor, *args, **kwargs):
        for shard in self.tensors:
            for info in shard.values():
                if info.tensor is not None:
                    stored["n"] += 1
        return orig_write(self, tensor, *args, **kwargs)

    monkeypatch.setattr(gguf.GGUFWriter, "add_tensor", forbid_add_tensor)
    monkeypatch.setattr(gguf.GGUFWriter, "write_tensor_data", spy_write)

    tracemalloc.start()
    report = repack_gguf(src, dst, Profile("m", "t", {0: [1.0, 50.0, 1.0, 1.0]}), hot_coverage=0.8)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert report["layers"]["0"]["n_hot"] == 1
    assert stored["n"] == 0
    assert peak < payload // 2, f"peak {peak} bytes vs payload {payload}"

    reader = GGUFReader(str(dst))
    names = {str(t.name) for t in reader.tensors}
    assert "blk.0.ffn_gate_exps.weight.cold" in names
    hot = next(t for t in reader.tensors if str(t.name) == "blk.0.ffn_gate_exps.weight")
    cold = next(t for t in reader.tensors if str(t.name) == "blk.0.ffn_gate_exps.weight.cold")
    assert hot.tensor_type == GGMLQuantizationType.Q8_0
    assert _ggml_dims(hot)[2] + _ggml_dims(cold)[2] == n_expert
    passthrough = [t for t in reader.tensors if str(t.name).startswith("blk.9.attn_q.weight.")]
    assert len(passthrough) == 6
    assert all(t.tensor_type == GGMLQuantizationType.Q8_0 for t in passthrough)
