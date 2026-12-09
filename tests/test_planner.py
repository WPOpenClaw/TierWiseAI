from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan, demote_coldest, layer_seconds
from tierwiseai.probe import probe_mock
from tierwiseai.profile import mock_profile
from tierwiseai.units import MIB


def _by_layer(plan):
    return {layer["layer"]: layer for layer in plan["layers"]}


def test_mock_plan_keeps_skewed_layers_in_ram_and_packs_spread_layers():
    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    layers = _by_layer(plan)
    assert layers[0]["device"] == "CPU"
    assert layers[1]["device"] == "CPU"
    assert layers[0]["class"] == "skewed"
    assert layers[0]["vram_waste_bytes"] == 0
    assert layers[0]["hypothetical_whole_vram_waste_bytes"] > 0
    assert layers[7]["device"] == "CUDA0"
    assert layers[6]["device"] == "CUDA0"
    assert layers[5]["device"] == "CUDA0"
    assert layers[4]["device"] == "ROCm0"
    assert layers[2]["device"] == "ROCm0"
    assert "ROCm1" not in plan["command"]
    assert "--fit" in plan["argv"] and "off" in plan["argv"]
    assert "--split-mode" in plan["argv"] and "none" in plan["argv"]
    assert "--main-gpu" in plan["argv"]
    assert plan["argv"].count("-ot") == 1
    assert "--moe-cache-mib" not in plan["argv"]
    assert plan["cache"]["suggested_mib"] == 250
    assert plan["cache"]["moe_cache_mib"] == 0
    assert plan["cache"]["cpu_share"] == 0.5
    assert plan["estimate"] is True
    # Uniform layers still report the cold tail that whole-tensor placement occupies.
    assert layers[7]["vram_waste_bytes"] == 6 * (4000 * MIB) // 32
    assert "llama-server" in plan["command"]
    assert "CUDA0,ROCm0" in plan["command"]


def test_at_most_one_ot_flag_on_a_multi_gpu_plan():
    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    assert plan["argv"].count("-ot") == 1
    rules = plan["argv"][plan["argv"].index("-ot") + 1].split(",")
    assert len(rules) >= 2
    assert any(rule.endswith("=CPU") for rule in rules)
    assert any("CUDA0" in rule or "ROCm0" in rule for rule in rules)


def test_small_experts_do_not_cross_to_the_r9700_when_hops_dominate():
    hardware = probe_mock()
    for gpu in hardware["gpus"]:
        if gpu["llama_device"] == "CUDA0":
            gpu["vram_free_mib"] = 0
    model = synthetic_moe(expert_bytes=32 * 50_000, layer_dense_bytes=0, global_dense_bytes=0)
    plan = build_plan(hardware, model, mock_profile(), calibration=None)
    assert {layer["device"] for layer in plan["layers"]} == {"CPU"}
    assert "ROCm0" not in plan["command"]


def test_remote_execute_beats_a_pcie_copy_for_a_large_expert():
    # Published effective bandwidths from the spec table.
    expert = 4000 * MIB
    k = 8
    n = 32
    hop = 20e-6
    remote = layer_seconds(expert, n, k, 640e9 * 0.8, hops=2, hop_s=hop)
    copy = layer_seconds(expert, n, k, 31.507692307692307e9 * 0.8, hops=0, hop_s=hop)
    cpu = layer_seconds(expert, n, k, 204.8e9 * 0.65, hops=0, hop_s=hop)
    assert remote < cpu < copy


def test_demote_moves_the_coldest_layer_back_to_cpu():
    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    demoted = demote_coldest(plan, "CUDA0")
    layers = _by_layer(demoted)
    # CUDA0 held 5, 6, 7. Lowest hits-per-byte among them is layer 5.
    assert layers[5]["device"] == "CPU"
    assert layers[7]["device"] == "CUDA0"
    assert "demoted-after-spill" in layers[5]["reason"]


def test_contiguous_policy_places_early_layers_including_skewed_ones():
    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), policy="contiguous", calibration=None)
    layers = _by_layer(plan)
    assert layers[0]["device"] == "CUDA0"
    assert layers[1]["device"] == "CUDA0"


def test_no_profile_does_not_invent_skew(tmp_path):
    from tierwiseai.profile import empty_profile

    plan = build_plan(probe_mock(), synthetic_moe(), empty_profile(), calibration=None)
    assert all(layer["class"] == "unknown" for layer in plan["layers"])
    assert plan["layers"][0]["device"] == "CUDA0"
