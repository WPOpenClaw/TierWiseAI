import json

from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan
from tierwiseai.probe import (
    assemble,
    classify_disk_kind,
    laptop_3060_snapshot,
    merge_windows_volumes,
    nvme_install_target,
    parse_windows_inventory,
    probe_laptop_3060,
    windows_disks_from_cim,
)
from tierwiseai.textio import decode_tool_output, read_json, read_text
from tierwiseai.profile import empty_profile
from tierwiseai.specs import load_specs, match_gpu
from tierwiseai.windows_bench import (
    baseline_moe_argv,
    bench_commands,
    cpu_moe_n,
    detect_patches,
    filter_argv_for_binary,
    format_command,
    is_completed_run,
    main as bench_main,
    median,
    noninteractive_flags,
    parse_llama_timings,
    render_summary,
    select_runner,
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
    assert parsed["load_s"] is None
    assert parsed["compute_s"] is None
    timed = parse_llama_timings(
        "common_perf_print:        load time =   2500.00 ms\n"
        + log
        + "common_perf_print:       total time =   4500.00 ms /   30 tokens\n"
        + "GGML_GPU_HOST_FALLBACK cudaMalloc failed to allocate, out of memory\n"
    )
    assert timed["load_s"] == 2.5
    assert timed["compute_s"] == 4.5
    assert timed["allocation_failed"] is True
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


def test_bus_name_nvme_is_not_labeled_sata_and_joins_e():
    # The laptop reports MediaType SSD for the NVMe disk. The bus name is the signal.
    assert classify_disk_kind({"bus_type": "NVMe", "media_type": "SSD", "friendly_name": "Samsung SSD 980"}) == "nvme"
    assert classify_disk_kind({"bus_type": None, "bus_name": "NVMe", "media_type": "SSD"}) == "nvme"
    assert classify_disk_kind({"bus_type": 11, "bus_name": "SATA", "media_type": "SSD", "friendly_name": "SATA SSD"}) == "sata-ssd"
    disks = windows_disks_from_cim(
        {
            "physical": [
                {
                    "disk_number": 0,
                    "friendly_name": "SATA SSD",
                    "bus_type": 11,
                    "bus_name": "SATA",
                    "media_type": "SSD",
                    "size_bytes": 500,
                },
                {
                    "disk_number": 1,
                    "friendly_name": "Samsung SSD 980",
                    "bus_type": None,
                    "bus_name": "NVMe",
                    "media_type": "SSD",
                    "size_bytes": 1000 * 1024**3,
                },
            ],
            "partitions": [
                {"disk_number": 0, "device_id": "C:"},
                {"disk_number": 1, "device_id": "E:"},
            ],
            "logical": [
                {"device_id": "C:", "free_bytes": 80, "size_bytes": 500},
                {"device_id": "E:", "free_bytes": 571 * 1024**3, "size_bytes": 900},
            ],
        }
    )
    by_name = {disk["name"]: disk for disk in disks}
    assert by_name["E:"]["kind"] == "nvme"
    assert by_name["E:"]["free_bytes"] == 571 * 1024**3
    assert by_name["C:"]["kind"] == "sata-ssd"
    # PowerShell ConvertTo-Json unwraps a one-disk array into one object.
    one = windows_disks_from_cim(
        {
            "physical": {"disk_number": 1, "bus_name": "NVMe", "media_type": "SSD", "friendly_name": "Samsung SSD 980"},
            "partitions": {"disk_number": 1, "device_id": "E:"},
            "logical": {"device_id": "E:", "free_bytes": 10},
        }
    )
    assert one[0]["kind"] == "nvme"
    assert one[0]["name"] == "E:"
    hardware = assemble(
        {
            "platform": "windows",
            "windows_cpu": {"model": "Laptop"},
            "windows_ram": {"total_bytes": 32 * 1024**3},
            "windows_disks": disks,
            "ram_total_bytes": 32 * 1024**3,
        },
        mock=True,
    )
    assert not any("no NVMe" in warning for warning in hardware["warnings"])


def test_utf16_and_bom_tool_output_keeps_flag_names(tmp_path):
    raw = "--load-mode\n--moe-cache-mib\n".encode("utf-16")
    assert raw[:2] == b"\xff\xfe"
    # The old bench path decoded this as UTF-8 with errors='replace' and lost the flags.
    assert "--load-mode" not in raw.decode("utf-8", errors="replace")
    assert "--load-mode" in decode_tool_output(raw)
    assert "--moe-cache-mib" in decode_tool_output(raw)
    help_path = tmp_path / "help.txt"
    help_path.write_bytes(b"\xff\xfe" + "usage --fit -ot --load-mode\n".encode("utf-16-le"))
    list_path = tmp_path / "list.txt"
    list_path.write_bytes("CUDA0: NVIDIA (6144 MiB, 5800 MiB free)\n".encode("utf-16"))
    assert detect_patches(read_text(help_path), read_text(list_path))["load_mode"] is True
    bom_json = tmp_path / "plan.json"
    plan = {
        "argv": [
            "llama-server",
            "-m",
            "m.gguf",
            "--fit",
            "off",
            "--load-mode",
            "none",
            "--moe-cache-seed",
            "seed.txt",
        ],
        "layers": [{"time_us": 3.0}],
    }
    bom_json.write_bytes(b"\xef\xbb\xbf" + json.dumps(plan).encode("utf-8"))
    assert read_json(bom_json)["layers"][0]["time_us"] == 3.0
    out = tmp_path / "cmd.json"
    assert (
        bench_main(
            [
                "commands",
                "--plan",
                str(bom_json),
                "--llama-cli",
                "llama-cli",
                "--help-file",
                str(help_path),
                "--prompt-file",
                "physics.txt",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    built = read_json(out)
    assert "--load-mode" in built["tuned"]
    assert "--moe-cache-seed" in built["dropped"]
    log_path = tmp_path / "log.txt"
    log = (
        "prompt eval time =     100.00 ms /    10 tokens ( 10.00 ms per token,  100.00 tokens per second)\n"
        "eval time =     200.00 ms /    20 tokens ( 10.00 ms per token,   50.00 tokens per second)\n"
    )
    log_path.write_bytes(log.encode("utf-16"))
    parsed_path = tmp_path / "parsed.json"
    assert bench_main(["parse-log", "--log", str(log_path), "--out", str(parsed_path)]) == 0
    parsed = read_json(parsed_path)
    assert parsed["prompt_tokens_per_second"] == 100.0
    assert parsed["gen_tokens_per_second"] == 50.0
    rows_path = tmp_path / "rows.json"
    rows_path.write_bytes(json.dumps([{"model": "m", "mode": "stock", "prompt_name": "physics"}]).encode("utf-16"))
    patches_path = tmp_path / "patches.json"
    patches_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(detect_patches("")).encode("utf-8"))
    md_path = tmp_path / "RESULTS.md"
    json_path = tmp_path / "RESULTS.json"
    assert (
        bench_main(
            [
                "summary",
                "--rows",
                str(rows_path),
                "--patches",
                str(patches_path),
                "--out-md",
                str(md_path),
                "--out-json",
                str(json_path),
            ]
        )
        == 0
    )
    assert "stock" in md_path.read_text(encoding="utf-8")
    assert "wall s" in md_path.read_text(encoding="utf-8")


def test_completion_binary_and_help_flags_and_resume():
    chosen = select_runner(
        [
            r"E:\TierWise\llama\bin\llama-cli.exe",
            r"E:\TierWise\llama\bin\llama-bench.exe",
            r"E:\TierWise\llama\bin\llama-completion.exe",
            r"E:\TierWise\llama\bin\llama-server.exe",
        ]
    )
    assert chosen.endswith("llama-completion.exe")
    assert select_runner([r"C:\llama\llama-cli.exe", r"C:\llama\llama-bench.exe"]).endswith("llama-cli.exe")
    help_text = (
        "usage: llama-completion --fit -ot -f -n\n"
        "-no-cnv, --no-conversation whether to run in conversation mode\n"
        "-st, --single-turn run conversation for a single turn only\n"
    )
    assert noninteractive_flags(help_text) == ["--no-conversation", "--single-turn"]
    assert noninteractive_flags("usage: --fit -ot") == []
    assert noninteractive_flags("usage: -no-cnv\n") == ["-no-cnv"]
    assert "--ignore-eos" not in noninteractive_flags(help_text)
    with_eos = help_text + "--ignore-eos ignore end of stream and continue generating\n"
    assert noninteractive_flags(with_eos) == ["--no-conversation", "--single-turn", "--ignore-eos"]
    built = bench_commands(
        {"argv": ["llama-server", "-m", "m.gguf", "--host", "127.0.0.1", "--port", "8080", "--fit", "off"], "layers": []},
        r"E:\TierWise\llama\bin\llama-completion.exe",
        prompt_file="physics.txt",
        help_text=help_text,
    )
    assert built["stock"][0].endswith("llama-completion.exe")
    assert built["stock"][-2:] == ["--no-conversation", "--single-turn"]
    assert built["tuned"][-2:] == ["--no-conversation", "--single-turn"]
    assert "--ignore-eos" not in built["stock"]
    eos_help = help_text + "--ignore-eos ignore end of stream and continue generating\n"
    eos_built = bench_commands(
        {"argv": ["llama-server", "-m", "m.gguf", "--host", "127.0.0.1", "--port", "8080", "--fit", "off"], "layers": []},
        r"E:\TierWise\llama\bin\llama-completion.exe",
        prompt_file="physics.txt",
        help_text=eos_help,
    )
    assert eos_built["stock"][-3:] == ["--no-conversation", "--single-turn", "--ignore-eos"]
    assert eos_built["baseline-moe"][-3:] == ["--no-conversation", "--single-turn", "--ignore-eos"]
    assert eos_built["tuned"][-3:] == ["--no-conversation", "--single-turn", "--ignore-eos"]
    assert is_completed_run({"status": "ok", "exit_code": 0})
    assert not is_completed_run({"status": "timeout", "exit_code": 1, "wall_s": 600})
    assert is_completed_run({"exit_code": 0, "gen_tokens_per_second": 12.0})
    assert not is_completed_run({"exit_code": 0})
    assert not is_completed_run({"status": "error", "exit_code": 1})


def test_3060_qwen30b_omits_a_tiny_moe_cache_and_uses_one_ot():
    from tierwiseai.profile import empty_profile

    model = synthetic_moe(
        n_layer=48,
        n_expert=128,
        n_expert_used=8,
        expert_bytes=324 * 1024 * 1024,
        layer_dense_bytes=4 * 1024 * 1024,
        global_dense_bytes=64 * 1024 * 1024,
        n_embd=2048,
        n_head=32,
        n_head_kv=4,
        head_dim=128,
        architecture="qwen3moe",
    )
    plan = build_plan(
        probe_laptop_3060(),
        model,
        empty_profile(),
        calibration=None,
        n_ctx=2048,
        n_parallel=1,
    )
    assert plan["argv"].count("-ot") == 1
    assert "--moe-cache-mib" not in plan["argv"]
    assert "--moe-cache-cpu-share" not in plan["argv"]
    assert plan["cache"]["moe_cache_mib"] == 0
    assert plan["cache"]["suggested_mib"] > 0
    assert "--load-mode" in plan["argv"]
    assert plan["argv"][plan["argv"].index("--load-mode") + 1] == "none"
    forced = build_plan(
        probe_laptop_3060(),
        model,
        empty_profile(),
        calibration=None,
        n_ctx=2048,
        n_parallel=1,
        cache_mib=267,
    )
    assert forced["argv"].count("-ot") == 1
    assert forced["cache"]["moe_cache_mib"] == 267
    assert "--moe-cache-mib" in forced["argv"]


def test_baseline_moe_uses_n_cpu_moe_on_b13101_and_reports_the_command():
    layers = [{"layer": i, "expert_bytes": 1000} for i in range(4)]
    # Dense+KV is 200. One expert layer is 1000. Budget 1200 keeps only the last layer on GPU.
    assert cpu_moe_n(layers, dense_bytes=100, kv_bytes=100, vram_bytes=1200) == 3
    assert cpu_moe_n(layers, dense_bytes=100, kv_bytes=100, vram_bytes=10_000) == 0
    assert cpu_moe_n(layers, dense_bytes=5000, kv_bytes=0, vram_bytes=100) == 4
    help_text = "usage: --fit -ot --n-cpu-moe --no-conversation --single-turn"
    argv, method = baseline_moe_argv(
        "llama-completion",
        "model.gguf",
        prompt_file="physics.txt",
        n_predict=512,
        help_text=help_text,
        n_cpu_moe=3,
    )
    assert method == "n-cpu-moe"
    assert argv[argv.index("--n-cpu-moe") + 1] == "3"
    assert "-ngl" in argv and "99" in argv
    assert "--fit" in argv and argv[argv.index("--fit") + 1] == "off"
    fallback, fallback_method = baseline_moe_argv(
        "llama-completion",
        "model.gguf",
        help_text="usage: -ot --override-tensor",
        n_cpu_moe=48,
    )
    assert fallback_method == "ot"
    assert r"\.ffn_.*_exps\.=CPU" in fallback
    built = bench_commands(
        {
            "argv": ["llama-server", "-m", "model.gguf", "--host", "127.0.0.1", "--port", "8080", "--fit", "off"],
            "layers": layers,
            "kv_bytes": 100,
            "model": {"dense_bytes": 100},
        },
        "llama-completion",
        hardware={"gpus": [{"vram_free_mib": 3, "vram_total_mib": 6}]},
        prompt_file="physics.txt",
        help_text=help_text,
        n_predict=512,
    )
    assert "baseline-moe" in built
    assert "--n-cpu-moe" in built["baseline-moe"]
    assert built["commands"]["baseline-moe"] == format_command(built["baseline-moe"])
    assert built["commands"]["stock"].startswith("llama-completion")
    assert median([4.69, 11.82]) == (4.69 + 11.82) / 2
    assert median([1.0, 3.0, 9.0]) == 3.0
    assert median([None, None]) is None


def test_one_gpu_pairing_is_not_a_warning():
    hardware = assemble(laptop_3060_snapshot(), mock=True)
    assert not any("enumeration order" in warning for warning in hardware["warnings"])
    assert not any("enumeration order" in note for note in hardware["info"])
    snap = laptop_3060_snapshot()
    snap["nvidia_smi"] = (
        "name, pci.bus_id, memory.total [MiB], memory.free [MiB], pcie.link.gen.current, pcie.link.width.current\n"
        "NVIDIA GeForce RTX 3060 Laptop GPU, 00000000:01:00.0, 6144 MiB, 5800 MiB, 4, 16\n"
        "NVIDIA GeForce RTX 3060 Laptop GPU, 00000000:02:00.0, 6144 MiB, 5800 MiB, 4, 16\n"
    )
    snap["list_devices"] = (
        "Available devices:\n"
        "  CUDA0: NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB, 5800 MiB free)\n"
        "  CUDA1: NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB, 5800 MiB free)\n"
    )
    two = assemble(snap, mock=True)
    assert any("enumeration order" in note for note in two["info"])
    assert not any("enumeration order" in warning for warning in two["warnings"])
