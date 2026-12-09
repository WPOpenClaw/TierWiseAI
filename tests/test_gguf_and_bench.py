import json

import numpy as np
from gguf import GGUFWriter

from tierwiseai.bench import report, scenarios, write_report
from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import read_gguf
from tierwiseai.imatrix import profile_from_imatrix
from tierwiseai.probe import probe_mock
from tierwiseai.profile import mock_profile
from tierwiseai.gguf_model import mock_model


def _write_model(path):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(2)
    writer.add_expert_count(4)
    writer.add_expert_used_count(2)
    writer.add_embedding_length(8)
    writer.add_head_count(2)
    writer.add_head_count_kv(1)
    writer.add_uint32(f"{writer.arch}.attention.key_length", 4)
    # numpy (n_expert, ffn, embd) becomes ggml ne[2] == n_expert.
    expert = np.zeros((4, 4, 8), dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_exps", expert)
    writer.add_tensor("blk.0.ffn_up_exps", expert)
    writer.add_tensor("blk.0.ffn_down_exps", expert)
    writer.add_tensor("blk.0.ffn_gate_up_exps", expert)
    writer.add_tensor("blk.0.attn_q", np.zeros((8, 8), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate_inp", np.zeros((4, 8), dtype=np.float32))
    writer.add_tensor("blk.1.ffn_gate_exps", expert)
    writer.add_tensor("token_embd.weight", np.zeros((8, 8), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_imatrix(path):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_string("general.type", "imatrix")
    counts = np.array([1, 10, 2, 0], dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_exps.counts", counts)
    writer.add_tensor("blk.0.ffn_up_exps.counts", counts)
    writer.add_tensor("blk.0.ffn_down_exps.in_sum2", np.zeros((4, 4), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_gguf_reader_splits_expert_and_dense_bytes(tmp_path):
    path = tmp_path / "tiny.gguf"
    _write_model(path)
    model = read_gguf(path)
    assert model.n_expert == 4
    assert model.n_expert_used == 2
    assert model.n_layer == 2
    assert set(model.layers) == {0, 1}
    one = 4 * 4 * 8 * 4  # float32
    assert model.layers[0].expert_bytes == 4 * one
    assert model.layers[1].expert_bytes == one
    assert model.layers[0].dense_bytes > 0
    assert model.global_dense_bytes == 8 * 8 * 4
    assert model.head_dim == 4


def test_truncated_gguf_reports_expected_and_actual_bytes(tmp_path):
    path = tmp_path / "tiny.gguf"
    _write_model(path)
    full = path.read_bytes()
    path.write_bytes(full[: len(full) // 2])
    try:
        read_gguf(path)
    except UserFacingError as exc:
        text = str(exc)
    else:
        raise AssertionError("truncated file was accepted")
    assert "truncated GGUF" in text
    assert f"file has {len(full) // 2}" in text
    assert "expected" in text


def test_imatrix_counts_are_averaged_across_projections(tmp_path):
    path = tmp_path / "imatrix.gguf"
    _write_imatrix(path)
    profile = profile_from_imatrix(path)
    assert profile.layers[0] == [1.0, 10.0, 2.0, 0.0]
    assert profile.estimate is False
    assert 1 not in profile.layers


def test_bench_labels_estimates_and_can_attach_real_bench_json(tmp_path):
    rows = scenarios(probe_mock(), mock_model(), mock_profile(), calibration=None)
    assert [row["name"] for row in rows][:3] == [
        "baseline-frontend-experts-in-ram",
        "contiguous-three-device",
        "tuned-concentration",
    ]
    assert "tuned-vulkan" in [row["name"] for row in rows]
    assert all(row["measured_avg_ts"] is None for row in rows)
    assert all(row["estimate"] is True for row in rows)
    bench = tmp_path / "bench.json"
    bench.write_text(
        json.dumps(
            [
                {"avg_ts": 12.5, "n_prompt": 0, "n_gen": 128},
                {"avg_ts": 20.0, "n_prompt": 0, "n_gen": 128},
            ]
        ),
        encoding="utf-8",
    )
    from tierwiseai.bench import attach_measurements

    attached = attach_measurements(rows, bench)
    assert attached[0]["measured_avg_ts"] == 12.5
    assert attached[2]["measured_avg_ts"] is None
    payload = report(attached, executed=False)
    out = tmp_path / "out.json"
    write_report(out, payload)
    text = (tmp_path / "out.csv").read_text(encoding="utf-8")
    assert "estimated_expert_us_per_token" in text
    assert "measured_avg_ts" in text
    assert "not tokens/s" in payload["note"]
