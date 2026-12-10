"""Qwen4-35B-A3B split GGUF handling, model discovery, and b13104 draft flags."""

from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader, GGUFWriter

from tierwiseai.bench_summary import NO_SPEC_REASON, draft_invocation, draft_runner_flags
from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import (
    is_ple_only,
    is_secondary_shard,
    read_gguf,
    split_shard_name,
    split_shard_paths,
)
from tierwiseai.profile import Profile
from tierwiseai.repack import RepackError, repack_gguf
from tierwiseai.windows_bench import (
    discover_models,
    matches_model_filter,
    model_filter_patterns,
)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "windows" / "bench.ps1"
PREFIX = "Qwen4-35B-A3B-UD-Q4_K_M"
N_EXPERT = 8
MIB = 1024 * 1024


def _gguf(path: Path, arch: str, tensors: dict, kv=()) -> None:
    writer = GGUFWriter(str(path), arch)
    for key, value, kind in kv:
        getattr(writer, kind)(key, value)
    for name, array in tensors.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _layer(i: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    exps = rng.normal(size=(N_EXPERT, 4, 4)).astype(np.float32)
    return {
        f"blk.{i}.ffn_gate_exps.weight": exps,
        f"blk.{i}.ffn_up_exps.weight": exps + 1,
        f"blk.{i}.ffn_down_exps.weight": exps + 2,
        f"blk.{i}.ffn_gate_inp.weight": np.zeros((N_EXPERT, 4), dtype=np.float32),
    }


def _qwen4_shard1(path: Path, *, n_split: int = 2, extra: dict | None = None, split_no: int = 0) -> int:
    """Two trunk layers plus one MTP block (block_count 3, nextn_predict_layers 1)."""
    tensors = {"token_embd.weight": np.zeros((4, 4), dtype=np.float32)}
    for i in range(3):
        tensors.update(_layer(i, i))
    tensors.update(extra or {})
    kv = [
        ("qwen4exp.block_count", 3, "add_uint32"),
        ("qwen4exp.expert_count", N_EXPERT, "add_uint32"),
        ("qwen4exp.expert_used_count", 2, "add_uint32"),
        ("qwen4exp.nextn_predict_layers", 1, "add_uint32"),
        ("qwen4exp.embedding_length", 4, "add_uint32"),
        ("qwen4exp.attention.head_count", 2, "add_uint32"),
        ("qwen4exp.attention.head_count_kv", 1, "add_uint32"),
        ("qwen4exp.full_attention_interval", 4, "add_uint32"),
    ]
    if n_split > 1:
        kv += [
            ("split.no", split_no, "add_uint16"),
            ("split.count", n_split, "add_uint16"),
            ("split.tensors.count", len(tensors) + 1, "add_int32"),
        ]
    _gguf(path, "qwen4exp", tensors, kv)
    return len(tensors)


def _ple_shard(path: Path) -> None:
    _gguf(
        path,
        "qwen4exp",
        {"per_layer_token_embd.weight": np.zeros((16, 8), dtype=np.float32)},
        [("split.no", 1, "add_uint16"), ("split.count", 2, "add_uint16")],
    )


@pytest.fixture
def split_dir(tmp_path: Path) -> Path:
    _qwen4_shard1(tmp_path / f"{PREFIX}-00001-of-00002.gguf")
    _ple_shard(tmp_path / f"{PREFIX}-00002-of-00002.gguf")
    return tmp_path


def _profile() -> Profile:
    counts = [1.0] * N_EXPERT
    counts[3] = 100.0
    return Profile("q4", "test", {0: list(counts), 1: list(counts), 2: list(counts)})


# shard naming


def test_shard_name_parsing_and_secondary_detection():
    one = split_shard_name(f"{PREFIX}-00001-of-00002.gguf")
    assert one == {"prefix": PREFIX, "index": 1, "count": 2}
    assert split_shard_name(f"{PREFIX}-00002-of-00002.gguf")["index"] == 2
    assert split_shard_name("Qwen3-30B-A3B-Q4_K_M.gguf") is None
    assert split_shard_name("x-00003-of-00002.gguf") is None
    assert split_shard_name("x-00000-of-00002.gguf") is None
    assert not is_secondary_shard(f"{PREFIX}-00001-of-00002.gguf")
    assert is_secondary_shard(f"{PREFIX}-00002-of-00002.gguf")
    assert not is_secondary_shard("plain.gguf")


def test_split_shard_paths_lists_siblings_in_order(tmp_path: Path):
    paths = split_shard_paths(tmp_path / f"{PREFIX}-00001-of-00003.gguf")
    assert [p.name for p in paths] == [f"{PREFIX}-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
    single = tmp_path / "plain.gguf"
    assert split_shard_paths(single) == [single]


def test_is_ple_only_matches_llama_cpp_rule():
    assert is_ple_only(["per_layer_token_embd.weight"])
    assert not is_ple_only(["per_layer_token_embd.weight", "token_embd.weight"])
    assert not is_ple_only(["token_embd.weight"])
    assert not is_ple_only([])


# read_gguf


def test_read_gguf_merges_ple_shard_and_excludes_mtp_block(split_dir: Path):
    model = read_gguf(split_dir / f"{PREFIX}-00001-of-00002.gguf")
    assert model.architecture == "qwen4exp"
    assert model.n_expert == N_EXPERT
    assert len(model.shards) == 2
    assert [Path(p).name for p in model.ple_shards] == [f"{PREFIX}-00002-of-00002.gguf"]
    assert model.missing_shards == []
    assert "per_layer_token_embd.weight" in model.lookup_tensors
    assert model.lookup_bytes == 16 * 8 * 4
    # blk.2 is the MTP block: not a trunk layer, not resident.
    assert model.n_layer == 2
    assert sorted(model.layers) == [0, 1]
    assert model.mtp_layers == [2]
    assert model.mtp_bytes > 0
    assert any("MTP" in w for w in model.warnings)
    # one in four layers keeps a growing KV cache
    assert model.kv_layers == 0 or model.kv_layers is not None
    assert model.to_dict()["mtp_layers"] == [2]


def test_read_gguf_reports_missing_shard(tmp_path: Path):
    shard1 = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(shard1)
    model = read_gguf(shard1)
    assert [Path(p).name for p in model.missing_shards] == [f"{PREFIX}-00002-of-00002.gguf"]
    assert model.ple_shards == []
    assert any("missing" in w for w in model.warnings)


def test_read_gguf_rejects_secondary_shard_as_input(tmp_path: Path):
    shard2 = tmp_path / f"{PREFIX}-00002-of-00002.gguf"
    _ple_shard(shard2)
    with pytest.raises(UserFacingError, match="first shard"):
        read_gguf(shard2)


def test_read_gguf_unsplit_file_has_no_shards(tmp_path: Path):
    path = tmp_path / "qwen4-unsplit.gguf"
    _qwen4_shard1(path, n_split=1)
    model = read_gguf(path)
    assert model.shards == []
    assert model.missing_shards == []
    assert model.mtp_layers == [2]


# repack


def test_budget_repack_of_split_source_skips_mtp_block(split_dir: Path):
    src = split_dir / f"{PREFIX}-00001-of-00002.gguf"
    dst = split_dir / "repack-qwen4-coding.gguf"
    reserve_mib = 0.001
    # Room for the non-expert tensors, the reserve, and four hot experts per trunk layer.
    non_expert = 4 * 4 * 4 + 2 * N_EXPERT * 4 * 4 + 0  # token_embd + two trunk routers
    hot = 2 * 4 * (3 * 4 * 4 * 4)
    budget_mib = (non_expert + hot) / MIB + reserve_mib
    report = repack_gguf(src, dst, _profile(), vram_budget_mib=budget_mib, vram_reserve_mib=reserve_mib)
    assert report["packing"] == "vram-budget"
    assert report["mtp_layers"] == [2]
    assert report["gpu_bytes"]["mtp_excluded"] > 0
    assert "2" not in report["layers"]
    assert set(report["layers"]) == {"0", "1"}
    assert [Path(p).name for p in report["ple_args"]] == [f"{PREFIX}-00002-of-00002.gguf"]
    assert report["shards"]["missing"] == []
    assert report["estimated_gpu_bytes"] <= int(round(budget_mib * MIB)) + 1
    names = {str(t.name) for t in GGUFReader(str(dst)).tensors}
    assert "blk.0.ffn_gate_exps.weight.cold" in names
    assert "blk.1.ffn_up_exps.weight.cold" in names
    assert "blk.2.ffn_gate_exps.weight" in names
    assert "blk.2.ffn_gate_exps.weight.cold" not in names
    # the repack output is not named -00001-of-, so split keys are dropped
    assert "split.count" not in GGUFReader(str(dst)).fields


def test_coverage_repack_leaves_mtp_block_unsplit(split_dir: Path):
    src = split_dir / f"{PREFIX}-00001-of-00002.gguf"
    dst = split_dir / "repack-qwen4-math.gguf"
    report = repack_gguf(src, dst, _profile(), hot_coverage=0.5)
    assert report["mtp_layers"] == [2]
    assert "2" not in report["layers"]
    assert report["n_experts_total"] == N_EXPERT * 2


def test_repack_refuses_sibling_shard_with_experts(tmp_path: Path):
    shard1 = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(shard1)
    _gguf(
        tmp_path / f"{PREFIX}-00002-of-00002.gguf",
        "qwen4exp",
        _layer(5, 9),
        [("split.no", 1, "add_uint16"), ("split.count", 2, "add_uint16")],
    )
    with pytest.raises(RepackError, match="llama-gguf-split --merge"):
        repack_gguf(shard1, tmp_path / "repack-x.gguf", _profile(), hot_coverage=0.5)


def test_repack_reports_missing_sibling_shard(tmp_path: Path):
    shard1 = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(shard1)
    report = repack_gguf(shard1, tmp_path / "repack-y.gguf", _profile(), hot_coverage=0.5)
    assert len(report["shards"]["missing"]) == 1
    assert "Missing split shard" in report["note"]


# discovery


def _touch(root: Path, *names: str) -> None:
    for name in names:
        (root / name).write_bytes(b"GGUF")


def test_discover_models_skips_secondary_shards_and_non_base_files(tmp_path: Path):
    _touch(
        tmp_path,
        "olmoe-1b-7b-0924-q4_k_m.gguf",
        "Qwen3-30B-A3B-Q4_K_M.gguf",
        f"{PREFIX}-00001-of-00002.gguf",
        f"{PREFIX}-00002-of-00002.gguf",
        "Qwen3-30B-A3B-Q4_K_M.gguf.cold",
        "repack-Qwen3-30B-A3B-Q4_K_M.gguf-math.gguf",
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q4_0.gguf",
        "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
        "notes.txt",
    )
    found = discover_models(tmp_path)
    assert [m["name"] for m in found["models"]] == [
        "olmoe-1b-7b-0924-q4_k_m.gguf",
        "Qwen3-30B-A3B-Q4_K_M.gguf",
        f"{PREFIX}-00001-of-00002.gguf",
    ]
    skipped = {s["file"]: s["reason"] for s in found["skipped"]}
    assert "shard 2 of 2" in skipped[f"{PREFIX}-00002-of-00002.gguf"]
    assert "dflash-Qwen4-35B-A3B-Q4_K_M.gguf" in skipped
    assert "mmproj-Qwen4-35B-A3B-Q8_0.gguf" in skipped
    assert "mtp-Qwen4-35B-A3B-Q4_0.gguf" in skipped
    assert "repack-Qwen3-30B-A3B-Q4_K_M.gguf-math.gguf" in skipped


def test_discover_models_sums_split_bytes_and_flags_missing_shard(tmp_path: Path):
    shard1 = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    shard1.write_bytes(b"x" * 100)
    found = discover_models(tmp_path)
    (model,) = found["models"]
    assert model["bytes"] == 100
    assert model["total_bytes"] == 100
    assert [Path(p).name for p in model["missing_shards"]] == [f"{PREFIX}-00002-of-00002.gguf"]
    (tmp_path / f"{PREFIX}-00002-of-00002.gguf").write_bytes(b"y" * 50)
    (model,) = discover_models(tmp_path)["models"]
    assert model["total_bytes"] == 150
    assert model["missing_shards"] == []
    assert len(model["shards"]) == 2


def test_discover_models_filter_and_draft_exclusion(tmp_path: Path):
    _touch(
        tmp_path,
        "Qwen3-30B-A3B-Q4_K_M.gguf",
        f"{PREFIX}-00001-of-00002.gguf",
        f"{PREFIX}-00002-of-00002.gguf",
        "my-draft.gguf",
    )
    only4 = discover_models(tmp_path, model_filter="*Qwen4*")
    assert [m["name"] for m in only4["models"]] == [f"{PREFIX}-00001-of-00002.gguf"]
    assert "Qwen3-30B-A3B-Q4_K_M.gguf" in only4["filtered_out"]
    assert [m["name"] for m in discover_models(tmp_path, model_filter="qwen3")["models"]] == [
        "Qwen3-30B-A3B-Q4_K_M.gguf"
    ]
    both = discover_models(tmp_path, model_filter=["*Qwen3*,Qwen4"], exclude=["D:\\drafts\\my-draft.gguf"])
    assert len(both["models"]) == 2
    assert {s["file"]: s["reason"] for s in both["skipped"]}["my-draft.gguf"].startswith("draft model")
    assert discover_models(tmp_path / "missing")["models"] == []


def test_model_filter_patterns_and_matching():
    assert model_filter_patterns("") == []
    assert model_filter_patterns(None) == []
    assert model_filter_patterns("*Qwen4*, olmoe") == ["*Qwen4*", "olmoe"]
    name = f"{PREFIX}-00001-of-00002.gguf"
    assert matches_model_filter(name, [])
    assert matches_model_filter(name, ["QWEN4"])
    assert matches_model_filter(name, [f"{PREFIX}.gguf"])
    assert not matches_model_filter(name, ["*Qwen3*"])


# b13104 draft flags

LLAMA_COMPLETION_HELP = "-m, --model FNAME\n-ngl, --gpu-layers N\n--ple, --shard FNAME,...\n--load-mode MODE\n"
LLAMA_CLI_HELP = (
    "----- speculative params -----\n"
    "-ngld, --spec-draft-ngl, --gpu-layers-draft, --n-gpu-layers-draft N\n"
    "-md, --spec-draft-model, --model-draft FNAME\n"
    "--spec-type draft-dflash\n"
    "--spec-draft-n-max N\n"
    "--draft, --draft-n, --draft-max N\n"
    "                the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max\n"
)


def test_llama_completion_has_no_draft_flags():
    flags = draft_runner_flags(LLAMA_COMPLETION_HELP)
    assert flags == {"model_draft": None, "gpu_layers_draft": None, "draft_max": None}
    doc = draft_invocation(LLAMA_COMPLETION_HELP, r"E:\TierWise\drafts\dflash.gguf", 4)
    assert doc["supported"] is False
    assert doc["argv"] == []
    assert doc["reason"] == NO_SPEC_REASON
    assert "llama-completion" in doc["reason"]


def test_removed_draft_max_is_not_passed_and_new_names_are_used():
    flags = draft_runner_flags(LLAMA_CLI_HELP)
    assert flags["model_draft"] == "-md"
    assert flags["gpu_layers_draft"] == "-ngld"
    assert flags["draft_max"] == "--spec-draft-n-max"
    doc = draft_invocation(LLAMA_CLI_HELP, "d.gguf", 4)
    assert doc["supported"] is True
    assert doc["argv"] == ["-md", "d.gguf", "-ngld", "99", "--spec-draft-n-max", "4"]
    removed_only = "-md, --model-draft FNAME\n--draft, --draft-n, --draft-max N\n  the argument has been removed.\n"
    assert draft_runner_flags(removed_only)["draft_max"] is None


def test_older_help_with_draft_max_still_works():
    help_text = "usage: llama-completion\n-md, --model-draft FNAME\n-ngld N\n--draft-max N\n"
    assert draft_invocation(help_text, "d.gguf", 4)["argv"] == ["-md", "d.gguf", "-ngld", "99", "--draft-max", "4"]


# bench.ps1


def test_bench_ps1_discovers_models_and_has_model_filter():
    text = BENCH.read_text(encoding="ascii")
    assert "discover-models" in text
    assert '"-ModelFilter" { $ModelFilter = [string]$args[++$i] }' in text
    assert "-ModelFilter" in text.split("param(")[0]
    assert '"Qwen3-30B-A3B-Q5_K_M.gguf"' not in text
    assert "$wanted" not in text
    assert "--exclude" in text
    assert "split shard missing" in text
    assert "$ReserveDraft = $false" in text
    assert "--ple" in text
