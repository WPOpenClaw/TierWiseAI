import math

from tierwiseai.concentration import gini, hits_per_byte, hot_expert_count, layer_report
from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan, demote_coldest
from tierwiseai.probe import parse_list_devices, probe_mock
from tierwiseai.profile import Profile, mock_profile
from tierwiseai.specs import match_hardware
from tierwiseai.units import MIB

from sim.hardware import FIXTURES, load


def test_top_fraction_is_the_reported_share():
    counts = [1.0] * 32
    report = layer_report(counts, 1000, 32, top_fraction=0.50)
    assert report["top_fraction"] == 0.50
    assert report["top_share"] == pytest_share(counts, 0.50)
    assert report["top20_share"] == report["top_share"]
    assert report["top_share"] != layer_report(counts, 1000, 32)["top_share"]


def pytest_share(counts, fraction):
    k = max(1, math.ceil(fraction * len(counts)))
    return k / len(counts)


def test_hot_count_absorbs_a_binary_rounding_miss():
    counts = [0.7] * 10
    # 8 * 0.7 / sum(counts) is 0.7999999999999999, so a raw >= 0.8 check
    # keeps a ninth expert. The relative slack stops at eight.
    assert hot_expert_count(counts, 0.8) == 8


def test_negative_counts_are_zero():
    assert gini([5, -5, 5, -5]) == gini([5, 0, 5, 0])
    assert hits_per_byte([-4, -6], 10) == 0.0


def test_length_mismatch_is_not_a_hot_set():
    report = layer_report([1.0, 2.0, 3.0], 8000, 8)
    assert report["counts_length_mismatch"] is True
    assert report["class"] == "unknown"
    assert report["n_hot"] == 0
    plan = build_plan(
        probe_mock(),
        synthetic_moe(n_layer=1, n_expert=8, expert_bytes=MIB),
        Profile("bad", "test", {0: [1.0, 2.0]}),
        calibration=None,
    )
    assert plan["layers"][0]["class"] == "unknown"
    assert any("profile has 2 experts" in warning for warning in plan["warnings"])


def test_demote_recomputes_the_cache_unless_the_user_set_it():
    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    demoted = demote_coldest(plan, "CUDA0")
    assert demoted["cache"]["moe_cache_mib"] > plan["cache"]["moe_cache_mib"]
    assert demoted["cache"]["hot_bytes"] > plan["cache"]["hot_bytes"]
    assert demoted["cache"]["leftover_vram_bytes"] > plan["cache"]["leftover_vram_bytes"]
    assert str(demoted["cache"]["moe_cache_mib"]) in demoted["command"]
    pinned = build_plan(
        probe_mock(), synthetic_moe(), mock_profile(), calibration=None, cache_mib=123
    )
    again = demote_coldest(pinned, "CUDA0")
    assert again["cache"]["moe_cache_mib"] == 123
    assert again["cache"]["hot_bytes"] > pinned["cache"]["hot_bytes"]


def test_split_waste_is_the_hot_slice_remainder():
    model = synthetic_moe(n_layer=1, n_expert=32, expert_bytes=26 * MIB, layer_dense_bytes=0, global_dense_bytes=0)
    model.layers[0].n_hot = 26
    model.layers[0].cold_expert_bytes = 6 * MIB
    profile = Profile("flat", "test", {0: [1.0] * 32}, estimate=True)
    plan = build_plan(probe_mock(), model, profile, calibration=None)
    layer = plan["layers"][0]
    assert layer["device"] != "CPU"
    assert layer["vram_waste_bytes"] == 0
    assert layer["hypothetical_whole_vram_waste_bytes"] > 0
    assert 0 in plan["split_layers"]


def test_four_rocm_devices_without_nvidia_keep_rocm0_as_frontend():
    text = "\n".join(
        f"  ROCm{i}: AMD Radeon AI PRO R9700 (32768 MiB, 32768 MiB free) pci=0000:0{i}:00.0"
        for i in range(4)
    )
    parsed = parse_list_devices("Available devices:\n" + text + "\n")
    assert [d["name"] for d in parsed] == ["ROCm0", "ROCm1", "ROCm2", "ROCm3"]
    assert all(d["pci_id"] for d in parsed)
    hardware = load("amd-only-4xr9700")
    hardware["gpus"] = list(reversed(hardware["gpus"]))
    plan = build_plan(
        hardware,
        synthetic_moe(n_layer=1, n_expert=8, expert_bytes=MIB, layer_dense_bytes=0, global_dense_bytes=0),
        Profile("flat", "test", {0: [1.0] * 8}, estimate=True),
        calibration=None,
    )
    names = [d["llama_device"] for d in plan["devices"]]
    assert names == ["ROCm0", "ROCm1", "ROCm2", "ROCm3"]
    assert plan["devices"][0]["role"] == "frontend"
    assert "CUDA" not in plan["command"]


def test_dual_socket_bandwidth_is_per_numa_node():
    hardware = probe_mock()
    hardware["cpu"] = dict(hardware["cpu"])
    hardware["ram"] = dict(hardware["ram"])
    hardware["cpu"]["sockets"] = 2
    hardware["ram"]["sockets"] = 2
    hardware["ram"]["channels_populated"] = 16
    matched = match_hardware(hardware)
    assert matched["ram"]["bandwidth_gbps"] == 204.8
    assert matched["ram"]["aggregate_peak_gbps"] == 409.6
    assert matched["ram"]["bandwidth_scope"] == "per-numa-node"
    hardware["ram"]["memory_policy"] = "interleave"
    interleaved = match_hardware(hardware)
    assert interleaved["ram"]["bandwidth_gbps"] == 204.8 * 1.6
    assert interleaved["ram"]["bandwidth_scope"] == "interleave-estimate"


def test_sim_fixtures_match_the_probe_schema_and_are_not_dmidecode():
    assert set(FIXTURES) == {
        "current-4080-2xr9700",
        "planned-4080-4xr9700",
        "possible-4080-4xr9700-2x3090",
        "amd-only-4xr9700",
    }
    for name in FIXTURES:
        hardware = load(name)
        assert hardware["schema"] == "tierwiseai.hardware.v1"
        assert hardware["simulated"] is True
        assert hardware["ram"]["verified"] is False
        assert "verified_by_dmidecode" not in hardware["ram"]
        assert hardware["ram"]["channels_populated"] == 8
        assert hardware["cpu"]["sockets"] == 1
        assert hardware["ram"]["type"] == "DDR4"
        assert all(gpu["pcie_gen_current"] == 4 for gpu in hardware["gpus"])
        assert all("vram_total_mib" in gpu for gpu in hardware["gpus"])
