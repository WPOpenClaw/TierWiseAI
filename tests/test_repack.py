import numpy as np
from gguf import GGUFReader, GGUFWriter

from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.orchestrate import host_fallback_detected, reseed_body
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_mock
from tierwiseai.profile import Profile, mock_profile
from tierwiseai.repack import RepackError, expert_order, repack_gguf, router_logits, unpermute, write_cache_seed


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
