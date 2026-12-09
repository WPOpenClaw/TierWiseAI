import json

from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan
from tierwiseai.probe import (
    assemble,
    laptop_3060_snapshot,
    merge_windows_volumes,
    nvme_install_target,
    parse_windows_inventory,
    probe_laptop_3060,
)
from tierwiseai.profile import empty_profile
from tierwiseai.specs import load_specs, match_gpu
from tierwiseai.windows_bench import (
    bench_commands,
    detect_patches,
    filter_argv_for_binary,
    parse_llama_timings,
    render_summary,
    stock_argv,
    tuned_argv,
)


def test_windows_inventory_marks_nvme_without_sysfs():
    parsed = parse_windows_inventory(
        {
            "cpu": {"name": "Test CPU", "manufacturer": "Test", "cores": 8, "logical": 16, "sockets": 1},
            "computer": {"total_physical_bytes": 32 * 1024**3},
            "memory": [{"capacity_bytes": 16 * 1024**3, "speed_mts": 3200, "smbios_type": 26}] * 2,
            "disks": [
                {"friendly_name": "Samsung NVMe", "bus_type": 17, "size_bytes": 1000 * 1024**3, "free_bytes": 571 * 1024**3},
                {"friendly_name": "SATA SSD", "bus_type": 11, "media_type": "SSD", "size_bytes": 500 * 1024**3},
            ],
        }
    )
    assert parsed["ram"]["type"] == "DDR4"
    assert parsed["ram"]["total_bytes"] == 32 * 1024**3
    assert parsed["cpu"]["model"] == "Test CPU"
    assert [disk["kind"] for disk in parsed["disks"]] == ["nvme", "sata-ssd"]
    assert parsed["nvme"][0]["free_bytes"] == 571 * 1024**3
    # ConvertTo-Json emits one object, not a one-element list, for a single DIMM.
    one = parse_windows_inventory(
        {
            "cpu": {"name": "One", "cores": 4, "logical": 8, "sockets": 1},
            "memory": {"capacity_bytes": 32 * 1024**3, "speed_mts": 3200, "smbios_type": 34},
            "disks": {"friendly_name": "Only", "bus_type": 17, "size_bytes": 1},
        }
    )
    assert one["ram"]["type"] == "DDR5"
    assert one["ram"]["populated_dimms"] == 1
    assert one["disks"][0]["kind"] == "nvme"
    # Drive letter follows the disk bus. C: is not assumed to be SATA.
    merged = merge_windows_volumes(
        [
            {"device_id": "E:", "friendly_name": "NVMe", "bus_type": 17, "size_bytes": 1000},
            {"device_id": "C:", "friendly_name": "NVMe boot", "bus_type": 17, "size_bytes": 500},
        ],
        [
            {"device_id": "E:", "free_bytes": 571 * 1024**3, "size_bytes": 1000},
            {"device_id": "C:", "free_bytes": 80, "size_bytes": 500},
        ],
    )
    by_name = {disk["name"]: disk for disk in merged}
    assert by_name["E:"]["kind"] == "nvme"
    assert by_name["E:"]["free_bytes"] == 571 * 1024**3
    assert by_name["C:"]["kind"] == "nvme"


def test_laptop_fixture_assembles_on_linux_and_spills_a_large_moe():
    snap = laptop_3060_snapshot()
    hardware = assemble(snap, mock=True)
    assert hardware["gpus"][0]["name"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert hardware["gpus"][0]["vram_total_mib"] == 6144
    assert hardware["gpus"][0]["llama_device"] == "CUDA0"
    assert hardware["ram"]["total_bytes"] == 32 * 1024**3
    assert hardware["disks"][0]["kind"] == "nvme"
    assert hardware["disks"][0]["name"] == "E:"
    assert hardware["disks"][1]["kind"] == "sata-ssd"
    assert nvme_install_target(hardware)["name"] == "E:"
    assert nvme_install_target(hardware)["free_bytes"] == 571 * 1024**3
    hit = match_gpu(hardware["gpus"][0], load_specs())
    assert hit["spec_id"] == "rtx-3060-laptop"
    assert hit["entry"]["bandwidth_gbps"] == 336
    assert not any("sysfs" in warning and "crash" in warning for warning in hardware["warnings"])
    live = probe_laptop_3060()
    assert live["probe"] == "fixture-windows-laptop"
    # 2 GiB expert layers cannot all sit in 6 GiB after margin.
    model = synthetic_moe(
        n_layer=8,
        n_expert=64,
        n_expert_used=8,
        expert_bytes=2 * 1024**3,
        layer_dense_bytes=8 * 1024**2,
        global_dense_bytes=64 * 1024**2,
    )
    plan = build_plan(hardware, model, empty_profile(), calibration=None, n_parallel=1, kv_type="q8_0")
    devices = {layer["device"] for layer in plan["layers"]}
    assert "CPU" in devices
    assert "CUDA0" in plan["command"]


def test_stock_binary_drops_patch_only_flags():
    info = detect_patches("usage: llama-cli --fit --load-mode\n", "Available devices:\n  CUDA0: NVIDIA (6144 MiB, 5800 MiB free)\n")
    assert info["pci_in_list_devices"] is False
    assert info["moe_cache_seed"] is False
    argv, dropped = filter_argv_for_binary(
        [
            "llama-cli",
            "-m",
            "m.gguf",
            "--moe-cache-seed",
            "seed.txt",
            "--load-mode",
            "none",
            "--fit",
            "off",
            "-ot",
            "exps=CPU",
        ],
        "usage --fit -ot",
    )
    assert "--moe-cache-seed" in dropped
    assert "--load-mode" in dropped
    assert "seed.txt" not in argv
    assert "none" not in argv
    assert "--fit" in argv
    kept, still_dropped = filter_argv_for_binary(
        ["llama-cli", "--load-mode", "none", "--moe-cache-mib", "256"],
        "usage: --load-mode --moe-cache-mib",
    )
    assert "--load-mode" in kept
    assert "--moe-cache-mib" in kept
    assert still_dropped == []
    stock = stock_argv(r"E:\TierWise\llama\llama-cli.exe", r"E:\TierWise\models\smoke.gguf", "hello")
    assert stock[0].endswith("llama-cli.exe")
    assert "--fit" in stock and "on" in stock
    built = bench_commands(
        {
            "argv": [
                "llama-server",
                "-m",
                "m.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "-ot",
                "blk.0=CPU",
                "--fit",
                "off",
                "--moe-cache-seed",
                "seed.txt",
            ],
            "layers": [{"time_us": 10.0}, {"time_us": 5.0}],
        },
        r"E:\TierWise\llama\llama-cli.exe",
        prompt_file=r"E:\TierWise\results\physics.txt",
        help_text="usage --fit -ot -m -ngl -c -n -f --device",
    )
    assert built["expert_us_estimate"] == 15.0
    assert "--moe-cache-seed" in built["dropped"]
    assert "--host" not in built["tuned"]
    assert built["tuned"][0].endswith("llama-cli.exe")
    assert "--fit" in built["stock"] and "on" in built["stock"]
    tuned, _dropped = tuned_argv(
        ["llama-server", "-m", "m.gguf", "--host", "127.0.0.1", "--port", "8080", "-ot", "blk.0.ffn_exps=CPU", "--fit", "off"],
        "llama-cli",
        "hello",
        help_text="--fit -ot --host",
    )
    assert tuned[0] == "llama-cli"
    assert "--host" not in tuned
    assert "-ot" in tuned


def test_timings_parser_and_summary_keep_units_apart():
    log = (
        "prompt eval time =     100.00 ms /    10 tokens ( 10.00 ms per token,  100.00 tokens per second)\n"
        "eval time =     200.00 ms /    20 tokens ( 10.00 ms per token,   50.00 tokens per second)\n"
    )
    parsed = parse_llama_timings(log)
    assert parsed["prompt_tokens_per_second"] == 100.0
    assert parsed["gen_tokens_per_second"] == 50.0
    text = render_summary(
        [
            {
                "model": "smoke",
                "prompt_name": "physics",
                "mode": "stock-fit",
                "prompt_tokens_per_second": 100.0,
                "gen_tokens_per_second": 50.0,
                "vram_peak_mib": 4000,
                "host_fallback_seen": False,
                "expert_us_estimate": 1234.5,
            }
        ],
        patches=detect_patches(""),
    )
    assert "tokens/s" in text
    assert "different units" in text
    assert "100.00" in text
    json.dumps({"ok": True})
