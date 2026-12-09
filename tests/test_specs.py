from tierwiseai.probe import probe_mock
from tierwiseai.specs import load_specs, match_gpu, match_hardware
from tierwiseai.units import pcie_peak_gbps


def test_spec_table_is_versioned_and_sourced():
    specs = load_specs()
    assert specs["version"] == 1
    for entry in specs["gpus"] + specs["memory"] + specs["cpus"] + specs["storage"]:
        assert entry["sources"], entry["id"]
        assert all(src.startswith("http") for src in entry["sources"])
    ids = {g["id"] for g in specs["gpus"]}
    assert {"rtx-4080-super", "radeon-ai-pro-r9700", "rtx-3090", "rtx-5090"} <= ids


def test_matcher_names():
    specs = load_specs()
    hit = match_gpu({"name": "NVIDIA GeForce RTX 4080 SUPER", "vram_total_mib": 16376}, specs)
    assert hit["spec_id"] == "rtx-4080-super"
    miss = match_gpu({"name": "NVIDIA GeForce RTX 4080", "vram_total_mib": 16376}, specs)
    assert miss["matched"] is False
    r9700 = match_gpu({"name": "AMD Radeon AI PRO R9700", "vram_total_mib": 32768}, specs)
    assert r9700["spec_id"] == "radeon-ai-pro-r9700"
    gfx = match_gpu({"name": "AMD Radeon", "gfx": "gfx1201", "vram_total_mib": 32768}, specs)
    assert gfx["spec_id"] == "radeon-ai-pro-r9700"
    small = match_gpu({"name": "AMD Radeon", "gfx": "gfx1201", "vram_total_mib": 16384}, specs)
    assert small["matched"] is False
    ti = match_gpu({"name": "NVIDIA GeForce RTX 3090 Ti", "vram_total_mib": 24576}, specs)
    assert ti["matched"] is False
    plain = match_gpu({"name": "NVIDIA GeForce RTX 3090", "vram_total_mib": 24576}, specs)
    assert plain["spec_id"] == "rtx-3090"


def test_mock_hardware_matches_dram_and_pcie_gen4():
    matched = match_hardware(probe_mock())
    assert matched["ram"]["bandwidth_gbps"] == 204.8
    assert matched["cpu"]["spec_id"] == "epyc-7413"
    by_dev = {g["llama_device"]: g for g in matched["gpus"]}
    assert by_dev["CUDA0"]["bandwidth_gbps"] == 736
    assert by_dev["ROCm0"]["bandwidth_gbps"] == 640
    # Probed link is Gen4 even though the R9700 advertises Gen5.
    assert by_dev["ROCm0"]["link"]["gen"] == 4
    assert by_dev["ROCm0"]["link"]["peak_gbps"] == pcie_peak_gbps(4, 16)


def test_pcie_formula_matches_the_table():
    assert abs(pcie_peak_gbps(4, 16) - 31.507692307692307) < 1e-9
    assert abs(pcie_peak_gbps(5, 16) - 63.01538461538461) < 1e-9
