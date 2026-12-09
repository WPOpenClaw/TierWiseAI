"""Heatmap parsing, packing, and plan attachment.

Trace bodies and scores in this file are synthetic fixtures. They are not
routing measurements and not hardware benchmarks.
"""

import json

import pytest

from tierwiseai.cli import main
from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.heatmap import (
    HeatmapError,
    build_heatmap,
    footprint_from_model,
    format_placement,
    load_heatmap,
    merge_heatmaps,
    parse_tiers,
    place_experts,
    save_heatmap,
    tiers_from_hardware,
    validate_heatmap,
    write_heatmap_seed,
)
from tierwiseai.io_util import dump_json
from tierwiseai.planner import build_plan, demote_coldest
from tierwiseai.probe import probe_mock
from tierwiseai.profile import mock_profile
from tierwiseai.units import GIB, MIB

# Synthetic schema example. These percents are not a measurement, and they
# do not have to sum to 100. build() output does; a hand-written file may not.
EXAMPLE = {
    "physics": {"expert_42": 81.2, "expert_17": 77.4, "expert_91": 74.1},
    "code": {"expert_11": 88.4, "expert_72": 83.5},
}


def test_example_shape_round_trips_sorted_by_score(tmp_path):
    path = tmp_path / "heat.json"
    shuffled = {
        "physics": {"expert_91": 74.1, "expert_42": 81.2, "expert_17": 77.4},
        "code": {"expert_72": 83.5, "expert_11": 88.4},
    }
    save_heatmap(path, shuffled)
    text = path.read_text(encoding="utf-8")
    assert "schema" not in text
    loaded = json.loads(text)
    assert list(loaded) == ["physics", "code"]
    assert list(loaded["physics"]) == ["expert_42", "expert_17", "expert_91"]
    assert list(loaded["code"]) == ["expert_11", "expert_72"]
    assert load_heatmap(path)["physics"]["expert_42"] == 81.2
    per_layer = validate_heatmap({"physics": {"expert_1": 90, "L12.expert_42": 10}})
    assert list(per_layer["physics"]) == ["expert_1", "L12.expert_42"]


def test_validate_rejects_bad_keys_and_percents():
    with pytest.raises(HeatmapError, match="expert key"):
        validate_heatmap({"physics": {"expert42": 10}})
    with pytest.raises(HeatmapError, match="0 to 100"):
        validate_heatmap({"physics": {"expert_1": 100.1}})
    with pytest.raises(HeatmapError, match="0 to 100"):
        validate_heatmap({"physics": {"expert_1": -1}})
    with pytest.raises(HeatmapError, match="number"):
        validate_heatmap({"physics": {"expert_1": True}})
    with pytest.raises(HeatmapError, match="domain"):
        validate_heatmap({"1physics": {"expert_1": 1}})


def test_jsonl_csv_tsv_and_router_text_normalize_to_shares(tmp_path):
    # Synthetic fixtures. Not a llama.cpp log captured from a GPU.
    jsonl = tmp_path / "physics.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                '{"layer": 0, "expert": 42, "weight": 0.7}',
                '{"experts": [42, 17]}',
                '{"layer": 1, "expert": 42, "weight": 0.3}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    flat, stats = build_heatmap([jsonl], "physics")
    assert stats["records"] == 3
    assert flat["physics"]["expert_42"] == 66.6667
    assert flat["physics"]["expert_17"] == 33.3333
    assert sum(flat["physics"].values()) == pytest.approx(100.0, abs=1e-3)

    layered, _stats = build_heatmap([jsonl], "physics", per_layer=True)
    keys = layered["physics"]
    assert keys["L0.expert_42"] == 23.3333
    assert keys["expert_42"] == 33.3333
    assert keys["expert_17"] == 33.3333
    assert keys["L1.expert_42"] == 10.0

    csv_path = tmp_path / "counts.csv"
    csv_path.write_text(
        "layer,expert_id,count\n0,42,3\n1,42,1\n0,17,1\n",
        encoding="utf-8",
    )
    csv_heat, _stats = build_heatmap([csv_path], "physics")
    assert csv_heat["physics"] == {"expert_42": 80.0, "expert_17": 20.0}
    per_csv, _stats = build_heatmap([csv_path], "physics", per_layer=True)
    assert per_csv["physics"]["L0.expert_42"] == 60.0
    assert per_csv["physics"]["L1.expert_42"] == 20.0
    assert per_csv["physics"]["L0.expert_17"] == 20.0

    tsv = tmp_path / "weights.tsv"
    tsv.write_text("expert_id\tweight\n11\t1\n72\t3\n", encoding="utf-8")
    tsv_heat, _stats = build_heatmap([tsv], "code")
    assert list(tsv_heat["code"]) == ["expert_72", "expert_11"]
    assert tsv_heat["code"]["expert_72"] == 75.0
    assert tsv_heat["code"]["expert_11"] == 25.0

    headerless = tmp_path / "rows.csv"
    headerless.write_text("0,11\n0,11\n1,72\n", encoding="utf-8")
    bare, _stats = build_heatmap([headerless], "code")
    assert bare["code"]["expert_11"] == 66.6667
    assert bare["code"]["expert_72"] == 33.3333

    text = tmp_path / "router.txt"
    text.write_text(
        "\n".join(
            [
                "# synthetic llama.cpp router trace fixture — not a real log",
                "llama_moe: layer 12 selected experts: 42, 17",
                "router layer=3 expert=11 weight=0.5",
                "blk.0 expert 7",
                "L4.expert_2",
                "expert_9",
                "this line is not a routing record",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    routed, routed_stats = build_heatmap([text], "physics")
    assert routed_stats["records"] == 5
    assert routed_stats["skipped_lines"] == 1
    assert routed["physics"]["expert_42"] == 18.1818
    assert routed["physics"]["expert_11"] == 9.0909
    assert routed["physics"]["expert_9"] == 18.1818
    per_text, _stats = build_heatmap([text], "physics", per_layer=True)
    assert "L12.expert_42" in per_text["physics"]
    assert "L12.expert_17" in per_text["physics"]
    assert "L3.expert_11" in per_text["physics"]
    assert "L0.expert_7" in per_text["physics"]
    assert "L4.expert_2" in per_text["physics"]
    assert "expert_9" in per_text["physics"]

    array = tmp_path / "events.json"
    array.write_text(
        json.dumps(
            [
                {"layer": 2, "experts": [4, 5], "weights": [0.2, 0.8]},
                {"domain": "code", "expert": 9},
                {"domain": "physics", "expert": 4},
            ]
        ),
        encoding="utf-8",
    )
    picked, stats = build_heatmap([array], "physics")
    assert stats["records"] == 2
    assert picked["physics"]["expert_4"] == 60.0
    assert picked["physics"]["expert_5"] == 40.0
    assert "expert_9" not in picked["physics"]


def test_build_rejects_a_heatmap_file_and_an_empty_trace(tmp_path):
    heat = tmp_path / "heat.json"
    save_heatmap(heat, EXAMPLE)
    with pytest.raises(HeatmapError, match="heatmap JSON"):
        build_heatmap([heat], "physics")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(HeatmapError, match="empty"):
        build_heatmap([empty], "physics")


def test_merge_updates_one_domain_without_dropping_the_other(tmp_path):
    left = {"physics": {"expert_1": 60.0, "expert_2": 40.0}, "code": {"expert_3": 100.0}}
    right = {"physics": {"expert_2": 10.0, "expert_9": 90.0}}
    merged = merge_heatmaps(left, right)
    assert merged["code"] == {"expert_3": 100.0}
    assert merged["physics"]["expert_1"] == 60.0
    assert merged["physics"]["expert_2"] == 10.0
    assert merged["physics"]["expert_9"] == 90.0
    assert list(merged["physics"]) == ["expert_9", "expert_1", "expert_2"]
    replaced = merge_heatmaps(left, {"physics": {"expert_7": 100.0}}, replace=True)
    assert list(replaced["physics"]) == ["expert_7"]
    assert "code" in replaced

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    out = tmp_path / "out.json"
    save_heatmap(a, left)
    save_heatmap(b, right)
    assert main(["heatmap", "merge", str(a), str(b), "-o", str(out)]) == 0
    assert load_heatmap(out)["code"]["expert_3"] == 100.0


def test_place_packs_4080_then_r9700_then_ram_then_nvme():
    # Synthetic scores. One expert is 1 GiB. Each of the first four tiers holds one.
    heatmap = {
        "physics": {
            "expert_1": 50,
            "expert_2": 20,
            "expert_3": 15,
            "expert_4": 10,
            "expert_5": 5,
        }
    }
    tiers = parse_tiers("4080:1,r9700:1,ram:1,nvme:1")
    placed = place_experts(heatmap, "physics", tiers, expert_mib=1024)
    names = [(tier["level"], tier["name"], [item["id"] for item in tier["experts"]]) for tier in placed["tiers"]]
    assert names == [
        (1, "4080", ["expert_1"]),
        (2, "r9700", ["expert_2"]),
        (3, "ram", ["expert_3"]),
        (4, "nvme", ["expert_4"]),
    ]
    assert placed["overflow"][0]["id"] == "expert_5"
    assert placed["tiers"][0]["used_bytes"] == GIB
    assert placed["tiers"][0]["cumulative_activation_pct"] == 50.0
    assert placed["tiers"][1]["cumulative_activation_pct"] == 70.0
    assert placed["tiers"][2]["cumulative_activation_pct"] == 85.0
    assert placed["tiers"][3]["cumulative_activation_pct"] == 95.0
    assert placed["unplaced_activation_pct"] == 5.0
    assert "not a tokens/s result" in placed["note"]
    text = format_placement(placed)
    assert "L1 4080" in text
    assert "L4 nvme" in text
    assert "expert_5" in text


def test_blend_and_oversized_hot_expert_still_leave_l1_for_the_next_fit():
    heatmap = {
        "physics": {"expert_1": 100.0},
        "code": {"expert_2": 100.0},
    }
    tiers = parse_tiers("4080:1,r9700:1")
    blended = place_experts(heatmap, "physics=0.6,code=0.4", tiers, expert_mib=1024)
    assert blended["blend"] == {"physics": 0.6, "code": 0.4}
    assert blended["tiers"][0]["experts"][0]["id"] == "expert_1"
    assert blended["tiers"][0]["experts"][0]["score"] == 60.0
    assert blended["tiers"][1]["experts"][0]["id"] == "expert_2"
    assert blended["tiers"][1]["cumulative_activation_pct"] == 100.0
    same = place_experts(heatmap, "physics=3,code=2", tiers, expert_mib=1024)
    assert same["tiers"][0]["experts"][0]["score"] == 60.0

    def footprint(key: str) -> int:
        return 2 * GIB if key == "expert_1" else GIB

    wide = {"physics": {"expert_1": 90.0, "expert_2": 10.0}}
    packed = place_experts(
        wide,
        "physics",
        parse_tiers("4080:1,r9700:2"),
        expert_bytes_for=footprint,
    )
    by_level = {tier["level"]: [item["id"] for item in tier["experts"]] for tier in packed["tiers"]}
    assert by_level[1] == ["expert_2"]
    assert by_level[2] == ["expert_1"]


def test_spec_table_and_probed_hardware_fill_tier_capacities():
    # memory_gb in the spec table is a published card size, not a measurement.
    tiers = parse_tiers("4080,r9700:64,ram:200,nvme:1000")
    assert tiers[0].name == "4080"
    assert tiers[0].capacity_bytes == 16 * GIB
    assert tiers[0].source == "spec-table"
    assert tiers[1].capacity_bytes == 64 * GIB
    assert tiers[1].source == "cli"
    assert tiers[2].kind == "ram"
    assert tiers[3].kind == "nvme"
    assert parse_tiers("4080:16384MiB")[0].capacity_bytes == 16384 * MIB
    with pytest.raises(HeatmapError, match="ram"):
        parse_tiers("ram")

    hardware = probe_mock()
    probed = tiers_from_hardware(hardware)
    assert [tier.name for tier in probed] == ["4080", "r9700", "ram", "nvme"]
    r9700 = sum(gpu["vram_total_mib"] for gpu in hardware["gpus"] if str(gpu["llama_device"]).startswith("ROCm"))
    assert probed[1].capacity_bytes == r9700 * MIB
    assert probed[0].capacity_bytes == hardware["gpus"][0]["vram_total_mib"] * MIB
    assert probed[2].capacity_bytes == hardware["ram"]["total_bytes"]
    assert probed[3].capacity_bytes == sum(disk["size_bytes"] for disk in hardware["nvme"])

    laptop = {
        "gpus": [
            {
                "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "vram_total_mib": 6144,
                "llama_device": "CUDA0",
            }
        ],
        "ram": {"total_bytes": 32 * GIB},
        "nvme": [],
    }
    assert [tier.name for tier in tiers_from_hardware(laptop)] == ["3060", "ram"]
    mixed = {
        "gpus": [
            {"name": "AMD Radeon AI PRO R9700", "vram_total_mib": 32768, "llama_device": "ROCm0"},
            {"name": "NVIDIA GeForce RTX 4080 SUPER", "vram_total_mib": 16376, "llama_device": "CUDA0"},
            {"name": "NVIDIA GeForce RTX 3090", "vram_total_mib": 24576, "llama_device": "CUDA1"},
        ],
        "ram": {"total_bytes": GIB},
    }
    assert [tier.name for tier in tiers_from_hardware(mixed)] == ["4080", "3090", "r9700", "ram"]


def test_export_seed_orders_hot_experts_and_expands_flat_keys(tmp_path):
    layered = {"physics": {"L1.expert_5": 70.0, "L0.expert_5": 30.0}}
    path = tmp_path / "layered.txt"
    rows = write_heatmap_seed(path, layered, "physics")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# tierwise-moe-cache-seed 1\n")
    assert "# layer expert score\n" in text
    data = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert data == ["1 5 70", "0 5 30"]
    assert rows == 2

    flat = {"code": {"expert_5": 80.0, "expert_1": 20.0}}
    flat_path = tmp_path / "flat.txt"
    write_heatmap_seed(flat_path, flat, "code", n_layers=2, hot_coverage=0.8)
    data = [line for line in flat_path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert data == ["0 5 80", "1 5 80"]
    with pytest.raises(HeatmapError, match="--layers"):
        write_heatmap_seed(tmp_path / "missing.txt", flat, "code")
    mixed = {"physics": {"expert_1": 60.0, "L0.expert_2": 40.0}}
    with pytest.raises(HeatmapError, match="mixes"):
        write_heatmap_seed(tmp_path / "mixed.txt", mixed, "physics", n_layers=2)
    with pytest.raises(HeatmapError, match="0.8"):
        write_heatmap_seed(tmp_path / "bad.txt", flat, "code", n_layers=1, hot_coverage=80)


def test_model_footprint_is_one_expert_not_the_merged_tensor():
    model = synthetic_moe()
    assert footprint_from_model(model, "expert_1") == model.expert_bytes // model.n_expert
    assert footprint_from_model(model, "L3.expert_1") == model.layers[3].expert_bytes // model.n_expert


def test_plan_attachment_keeps_the_single_ot_list_and_is_absent_by_default():
    heatmap = {"physics": {"expert_1": 75.0, "expert_2": 25.0}}
    placed = place_experts(heatmap, "physics", tiers_from_hardware(probe_mock()), expert_mib=1024)
    base = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    attached = build_plan(
        probe_mock(),
        synthetic_moe(),
        mock_profile(),
        calibration=None,
        heatmap_placement=placed,
    )
    with_seed = build_plan(
        probe_mock(),
        synthetic_moe(),
        mock_profile(),
        calibration=None,
        seed_path="seed.txt",
        heatmap_placement=placed,
    )
    assert "heatmap" not in base
    assert "--moe-cache-seed" not in base["argv"]
    assert base["argv"].count("-ot") == 1
    assert attached["argv"].count("-ot") == 1
    assert with_seed["argv"].count("-ot") == 1
    base_ot = base["argv"][base["argv"].index("-ot") + 1]
    assert base_ot == attached["argv"][attached["argv"].index("-ot") + 1]
    assert base_ot == with_seed["argv"][with_seed["argv"].index("-ot") + 1]
    assert "," in base_ot
    assert attached["argv"] == base["argv"]
    assert with_seed["argv"][with_seed["argv"].index("--moe-cache-seed") + 1] == "seed.txt"
    assert attached["human"].startswith(base["human"].rstrip("\n"))
    assert "Expert heatmap" in attached["human"]
    assert attached["heatmap"]["tiers"][0]["name"] == "4080"
    assert "one comma-separated -ot" in attached["human"]
    demoted = demote_coldest(with_seed, "CUDA0")
    assert demoted["argv"].count("-ot") == 1


def test_cli_build_place_seed_and_plan(tmp_path):
    # Synthetic JSONL fixture. Not a captured router trace.
    trace = tmp_path / "physics.jsonl"
    trace.write_text('{"expert": 1, "weight": 3}\n{"experts": [1, 2]}\n', encoding="utf-8")
    code_trace = tmp_path / "code.csv"
    code_trace.write_text("expert_id,count\n11,1\n72,1\n", encoding="utf-8")
    heat = tmp_path / "heat.json"
    assert main(["heatmap", "build", "--domain", "physics", str(trace), "-o", str(heat)]) == 0
    assert main(["heatmap", "build", "--domain", "code", str(code_trace), "--into", str(heat)]) == 0
    loaded = load_heatmap(heat)
    assert set(loaded) == {"physics", "code"}
    # weights 3+1 for expert 1 and 1 for expert 2 → 80% / 20% of activation mass
    assert loaded["physics"]["expert_1"] == 80.0
    assert loaded["physics"]["expert_2"] == 20.0
    assert loaded["code"]["expert_11"] == 50.0
    assert main(["heatmap", "show", str(heat), "--json"]) == 0

    placement_path = tmp_path / "placement.json"
    assert (
        main(
            [
                "heatmap",
                "place",
                "--heatmap",
                str(heat),
                "--domain",
                "physics=0.6,code=0.4",
                "--tiers",
                "4080:1,r9700:1,ram:1,nvme:8",
                "--expert-mib",
                "1024",
                "-o",
                str(placement_path),
            ]
        )
        == 0
    )
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    assert [tier["name"] for tier in placement["tiers"]] == ["4080", "r9700", "ram", "nvme"]
    assert placement["tiers"][0]["experts"]
    assert placement["tiers"][0]["experts"][0]["id"].startswith("expert_")

    seed = tmp_path / "seed.txt"
    assert (
        main(
            [
                "heatmap",
                "export-seed",
                "--heatmap",
                str(heat),
                "--domain",
                "physics",
                "--layers",
                "2",
                "--hot-coverage",
                "0.8",
                "-o",
                str(seed),
            ]
        )
        == 0
    )
    seed_rows = [line for line in seed.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert seed_rows == ["0 1 80", "1 1 80"]

    plan_path = tmp_path / "plan.json"
    bare_path = tmp_path / "bare.json"
    assert main(["plan", "--mock", "-o", str(bare_path)]) == 0
    assert (
        main(
            [
                "plan",
                "--mock",
                "--heatmap",
                str(heat),
                "--domain",
                "physics",
                "--expert-mib",
                "1024",
                "--moe-cache-seed",
                str(seed),
                "-o",
                str(plan_path),
            ]
        )
        == 0
    )
    bare = json.loads(bare_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "heatmap" not in bare
    assert "--moe-cache-seed" not in bare["argv"]
    assert bare["argv"].count("-ot") == 1
    assert plan["argv"].count("-ot") == 1
    assert bare["argv"][bare["argv"].index("-ot") + 1] == plan["argv"][plan["argv"].index("-ot") + 1]
    assert plan["argv"][plan["argv"].index("--moe-cache-seed") + 1] == str(seed)
    assert plan["heatmap"]["tiers"][0]["name"] == "4080"
    assert plan["heatmap"]["tiers"][0]["cumulative_activation_pct"] == 100.0
    assert plan["heatmap"]["heatmap_path"] == str(heat)
    assert main(["plan", "--mock", "--domain", "physics"]) == 2


def test_cli_show_unknown_domain_is_an_error(tmp_path, capsys):
    path = tmp_path / "heat.json"
    save_heatmap(path, EXAMPLE)
    assert main(["heatmap", "show", str(path), "--domain", "missing"]) == 2
    captured = capsys.readouterr()
    assert "missing" in captured.err
