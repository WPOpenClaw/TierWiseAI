"""VRAM-budget packing, qwen4exp repack, and the Windows bench switch."""

import re
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType
from gguf.quants import quant_shape_to_byte_shape

from tierwiseai.cli import main
from tierwiseai.concentration import hot_expert_count
from tierwiseai.profile import Profile
from tierwiseai.repack import RepackError, repack_gguf
from tierwiseai.units import MIB
from tierwiseai.windows_bench import REPACK_ARCHITECTURES, repack_skip_reason

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "windows" / "bench.ps1"


def _experts(n_expert: int, n_ff: int, n_embd: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_expert, n_ff, n_embd)).astype(np.float32)


def _write(path: Path, arch: str, tensors: dict[str, np.ndarray], *, n_expert: int, extra_kv=None) -> None:
    writer = GGUFWriter(str(path), arch)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(min(2, n_expert))
    writer.add_expert_group_count(1)
    writer.add_block_count(max(1, _layers(tensors)))
    for name, array in tensors.items():
        if isinstance(array, tuple):
            blob, qtype = array
            writer.add_tensor(name, blob, raw_dtype=qtype)
        else:
            writer.add_tensor(name, array)
    for key, value, kind in extra_kv or []:
        getattr(writer, kind)(key, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _layers(tensors: dict) -> int:
    found = []
    for name in tensors:
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            found.append(int(match.group(1)))
    return max(found) + 1 if found else 1


def _meta(reader, key: str):
    field = reader.fields.get(key)
    if field is None:
        return None
    value = field.contents()
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def test_vram_budget_prefers_concentrated_layers_and_skips_lookup(tmp_path: Path):
    """Concentrated layers keep more hits. Diffuse layers stop at one expert.

    The budget is exactly the non-expert bytes, the reserve, the unprofiled
    expert tensor, and five expert slices. A sixth slice does not fit.
    """
    n_expert = 8
    gate = _experts(n_expert, 4, 4, 1)
    up = gate + 1
    down = gate + 2
    per = (gate.nbytes + up.nbytes + down.nbytes) // n_expert
    ple = np.zeros(256 * 1024, dtype=np.float32)  # 1 MiB, must not enter the budget
    ple_proj = np.zeros(8, dtype=np.float32)
    emb = np.zeros(16, dtype=np.float32)
    out = np.zeros(16, dtype=np.float32)
    norm = np.zeros(4, dtype=np.float32)
    attn = np.zeros((4, 4), dtype=np.float32)
    router = np.arange(n_expert * 4, dtype=np.float32).reshape(n_expert, 4)
    unprofiled = _experts(n_expert, 4, 4, 9)
    tensors = {
        "blk.0.ffn_gate_exps.weight": gate,
        "blk.0.ffn_up_exps.weight": up,
        "blk.0.ffn_down_exps.weight": down,
        "blk.0.ffn_gate_inp.weight": router,
        "blk.0.attn_q.weight": attn,
        "blk.0.attn_norm.weight": norm,
        "blk.1.ffn_gate_exps.weight": gate.copy(),
        "blk.1.ffn_up_exps.weight": up.copy(),
        "blk.1.ffn_down_exps.weight": down.copy(),
        "blk.1.ffn_gate_inp.weight": router.copy(),
        "blk.2.ffn_gate_exps.weight": unprofiled,
        "blk.2.ffn_up_exps.weight": unprofiled,
        "blk.2.ffn_down_exps.weight": unprofiled,
        "token_embd.weight": emb,
        "output.weight": out,
        "output_norm.weight": norm.copy(),
        "per_layer_token_embd.weight": ple,
        "blk.0.ple_value.weight": ple_proj,
    }
    src = tmp_path / "budget.gguf"
    dst = tmp_path / "budget-out.gguf"
    _write(src, "qwen3moe", tensors, n_expert=n_expert)
    concentrated = [100.0, 80.0, 60.0, 40.0, 5.0, 4.0, 3.0, 2.0]
    diffuse = [3.0] * n_expert
    profile = Profile("mix", "test", {0: concentrated, 1: diffuse})
    fixed = (
        emb.nbytes
        + out.nbytes
        + norm.nbytes  # output norm
        + norm.nbytes  # attn norm
        + attn.nbytes
        + router.nbytes * 2
        + unprofiled.nbytes * 3
    )
    reserve = MIB
    hot_slices = 5  # one each, plus three more on the concentrated layer
    budget_bytes = fixed + reserve + hot_slices * per
    report = repack_gguf(
        src,
        dst,
        profile,
        hot_coverage=0.99,
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=1,
    )
    assert report["packing"] == "vram-budget"
    assert report["hot_coverage"] is None
    assert report["layers"]["0"]["n_hot"] == 4
    assert report["layers"]["1"]["n_hot"] == 1
    assert report["layers"]["0"]["coverage"] > report["layers"]["1"]["coverage"]
    assert report["layer_n_hot"] == {"0": 4, "1": 1}
    assert report["n_hot_total"] == 5
    assert report["unprofiled_expert_layers"] == [2]
    assert "2" not in report["layers"]
    hot_mass = 100 + 80 + 60 + 40 + 3
    total_mass = sum(concentrated) + sum(diffuse)
    assert report["effective_hot_coverage"] == pytest.approx(hot_mass / total_mass)
    assert report["gpu_bytes"]["lookup_excluded"] == ple.nbytes + ple_proj.nbytes
    assert report["gpu_bytes"]["reserve"] == reserve
    assert report["gpu_bytes"]["total"] == budget_bytes
    assert report["gpu_bytes"]["total"] <= budget_bytes
    assert report["estimated_gpu_mib"] <= budget_bytes / MIB
    assert "per_layer_token_embd.weight" in report["lookup_tensors_excluded"]
    assert "blk.0.ple_value.weight" in report["lookup_tensors_excluded"]
    # Passing a fixed coverage as well does not change the budget pack.
    again = repack_gguf(
        src,
        tmp_path / "again.gguf",
        profile,
        hot_coverage=0.2,
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=1,
    )
    assert again["layers"]["0"]["n_hot"] == 4
    assert again["layers"]["1"]["n_hot"] == 1

    too_small = (fixed + reserve + per) / MIB
    with pytest.raises(RepackError, match="cannot fit one hot expert"):
        repack_gguf(src, tmp_path / "small.gguf", profile, vram_budget_mib=too_small, vram_reserve_mib=1)


def test_vram_budget_ranks_activation_weight_per_byte(tmp_path: Path):
    """A cheaper expert wins the next slot even when its raw weight is lower."""
    n_expert = 4
    expensive = np.zeros((n_expert, 5, 5), dtype=np.float32)  # 400 bytes, 100 per expert
    cheap = np.zeros((n_expert, 5, 1), dtype=np.float32)  # 80 bytes, 20 per expert
    norm = np.zeros(1, dtype=np.float32)
    src = tmp_path / "density.gguf"
    _write(
        src,
        "qwen3moe",
        {
            "blk.0.ffn_gate_exps.weight": expensive,
            "blk.1.ffn_gate_exps.weight": cheap,
            "output_norm.weight": norm,
        },
        n_expert=n_expert,
    )
    profile = Profile("d", "test", {0: [50.0, 10.0, 0.0, 0.0], 1: [8.0, 4.0, 0.0, 0.0]})
    # One expert on each layer, plus exactly one cheap slice (20 bytes, weight 4,
    # 0.2 per byte). The next expensive slice is hotter in raw weight (10) but
    # only 0.1 per byte and costs 100, so it loses and then does not fit.
    budget_bytes = norm.nbytes + 100 + 20 + 20
    report = repack_gguf(
        src,
        tmp_path / "density-out.gguf",
        profile,
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=0,
    )
    assert report["layers"]["0"]["n_hot"] == 1
    assert report["layers"]["1"]["n_hot"] == 2
    assert report["gpu_bytes"]["hot_experts"] == 100 + 40
    assert report["gpu_bytes"]["total"] <= budget_bytes
    assert report["estimated_gpu_mib"] <= budget_bytes / MIB


def test_vram_budget_uses_quantized_block_bytes(tmp_path: Path):
    n_expert = 4
    logical = (n_expert, 32, 32)
    blob = np.arange(int(np.prod(quant_shape_to_byte_shape(logical, GGMLQuantizationType.Q8_0))), dtype=np.uint8)
    blob = blob.reshape(quant_shape_to_byte_shape(logical, GGMLQuantizationType.Q8_0))
    per = blob.nbytes // n_expert
    norm = np.zeros(4, dtype=np.float32)
    src = tmp_path / "q8.gguf"
    _write(
        src,
        "qwen3moe",
        {
            "blk.0.ffn_gate_exps.weight": (blob, GGMLQuantizationType.Q8_0),
            "output_norm.weight": norm,
        },
        n_expert=n_expert,
    )
    counts = [9.0, 3.0, 1.0, 1.0]
    budget_bytes = norm.nbytes + 2 * per
    report = repack_gguf(
        src,
        tmp_path / "q8-out.gguf",
        Profile("q", "test", {0: counts}),
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=0,
    )
    assert per == blob.nbytes // n_expert
    assert report["layers"]["0"]["n_hot"] == 2
    assert report["gpu_bytes"]["hot_experts"] == 2 * per
    assert report["estimated_gpu_mib"] <= budget_bytes / MIB
    reader = GGUFReader(str(tmp_path / "q8-out.gguf"))
    hot = next(t for t in reader.tensors if str(t.name) == "blk.0.ffn_gate_exps.weight")
    cold = next(t for t in reader.tensors if str(t.name) == "blk.0.ffn_gate_exps.weight.cold")
    assert hot.tensor_type == GGMLQuantizationType.Q8_0
    assert int(hot.shape[2]) + int(cold.shape[2]) == n_expert
    assert int(hot.n_bytes) == 2 * per


def test_qwen4exp_256_expert_repack_and_split_metadata(tmp_path: Path):
    n_expert = 256
    gate = _experts(n_expert, 2, 2, 3)
    up = gate + 1
    down = gate + 2
    router = np.zeros((n_expert, 2), dtype=np.float32)
    tensors = {
        "blk.0.ffn_gate_exps.weight": gate,
        "blk.0.ffn_up_exps.weight": up,
        "blk.0.ffn_down_exps.weight": down,
        "blk.0.ffn_gate_inp.weight": router,
        "output_norm.weight": np.zeros(2, dtype=np.float32),
    }
    n_input = len(tensors)
    counts = [1.0] * n_expert
    counts[7] = 1000.0
    profile = Profile("q4", "test", {0: counts})
    expected_hot = hot_expert_count(counts, 0.8)
    assert 1 < expected_hot < n_expert

    standalone_src = tmp_path / "Qwen4-00001-of-00002.gguf"
    _write(
        standalone_src,
        "qwen4exp",
        tensors,
        n_expert=n_expert,
        extra_kv=[
            ("split.no", 0, "add_uint16"),
            ("split.count", 2, "add_uint16"),
            ("split.tensors.count", n_input + 1, "add_int32"),
        ],
    )
    standalone = tmp_path / "repack-qwen4-science.gguf"
    report = repack_gguf(standalone_src, standalone, profile, hot_coverage=0.8)
    assert report["architecture"] == "qwen4exp"
    assert report["n_expert"] == 256
    assert report["layers"]["0"]["n_hot"] == expected_hot
    assert report["n_hot_total"] == expected_hot
    assert "qwen4exp" in REPACK_ARCHITECTURES
    assert repack_skip_reason("qwen4exp", hot_cold=True) is None
    assert report["split"]["kept"] is False
    assert report["split"]["output"] is None
    assert report["split"]["input"]["count"] == 2
    assert report["split"]["other_shard_tensors"] == 1
    assert "per_layer_token_embd" in report["split"]["note"]
    assert "--ple" in report["note"]
    reader = GGUFReader(str(standalone))
    assert str(reader.fields["general.architecture"].contents()) == "qwen4exp"
    assert "split.no" not in reader.fields
    assert "split.count" not in reader.fields
    assert "split.tensors.count" not in reader.fields
    names = {str(t.name): t for t in reader.tensors}
    for stem in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        hot = names[f"blk.0.{stem}.weight"]
        cold = names[f"blk.0.{stem}.weight.cold"]
        assert int(hot.shape[2]) == expected_hot
        assert int(hot.shape[2]) + int(cold.shape[2]) == 256

    # llama-completion discovers "<prefix>-00001-of-00002.gguf" from split.count.
    kept = tmp_path / "kept-00001-of-00002.gguf"
    kept_report = repack_gguf(standalone_src, kept, profile, hot_coverage=0.8)
    assert kept_report["split"]["kept"] is True
    assert kept_report["split"]["output"]["no"] == 0
    assert kept_report["split"]["output"]["count"] == 2
    # Three expert tensors become six, and the PLE shard still holds one tensor.
    assert kept_report["split"]["output"]["tensors_count"] == (n_input + 3) + 1
    kept_reader = GGUFReader(str(kept))
    assert int(_meta(kept_reader, "split.no")) == 0
    assert int(_meta(kept_reader, "split.count")) == 2
    assert int(_meta(kept_reader, "split.tensors.count")) == (n_input + 3) + 1
    assert "per_layer_token_embd.weight" not in {str(t.name) for t in kept_reader.tensors}


def test_repack_cli_rejects_budget_and_coverage_together(capsys):
    code = main(
        [
            "repack",
            "--model",
            "missing.gguf",
            "--profile",
            "missing.json",
            "-o",
            "out.gguf",
            "--hot-coverage",
            "0.5",
            "--vram-budget-mib",
            "6144",
        ]
    )
    assert code == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_bench_ps1_vram_budget_switch_is_powershell_51():
    text = BENCH.read_text(encoding="ascii")
    assert "-RepackVramBudgetMiB" in text
    assert '$RepackVramBudgetMiB = ""' in text
    assert "-RepackHotCoverage" in text
    assert '$RepackHotCoverage = "0.80"' in text
    assert "--vram-budget-mib" in text
    assert "--hot-coverage $covText" in text
    assert "--ple" in text
    assert "qwen4exp" in text
    banned = re.compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    assert banned.search(text) is None
    assert "\x00" not in text
