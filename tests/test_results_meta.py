"""RESULTS.json meta is structured. It does not invent tokens/s."""

import json
from pathlib import Path

from tierwiseai.probe import assemble, laptop_3060_snapshot
from tierwiseai.trace import write_trace
from tierwiseai.windows_bench import (
    build_results,
    main as bench_main,
    parse_llama_version,
    patched_capabilities,
)

GIB = 1024 ** 3


def _rows():
    return [
        {
            "model": "smoke.gguf",
            "prompt_name": "physics",
            "mode": "stock",
            "status": "ok",
            "wall_s": None,
            "prompt_tokens_per_second": None,
            "gen_tokens_per_second": None,
            "vram_peak_mib": None,
            "host_fallback_seen": False,
            "spill_inferred": False,
            "expert_us_estimate": None,
            "exit_code": 0,
        }
    ]


def _hardware():
    hardware = assemble(laptop_3060_snapshot(), mock=True)
    assert hardware["gpus"][0]["vram_total_mib"] == 6144
    return hardware


def test_version_and_patch_flags_come_from_text():
    assert parse_llama_version("version: 13104 (abcdef0)\nbuilt with cl\n") == "13104 (abcdef0)"
    assert parse_llama_version("llama.cpp b13104\n") == "b13104"
    assert parse_llama_version("unknown argument: --version\n") is None
    caps = patched_capabilities(
        "usage --moe-cache-seed FILE\nGGML_GPU_HOST_FALLBACK\nffn_exps.weight.cold\n",
        "CUDA0: NVIDIA (6144 MiB, 5800 MiB free) pci=0000:01:00.0\n",
    )
    assert caps == {
        "pci_listing": True,
        "moe_cache_seed": True,
        "host_fallback": True,
        "hot_cold_tensors": True,
    }
    assert patched_capabilities("usage --fit -ot\n", "CUDA0: NVIDIA\n") == {
        "pci_listing": False,
        "moe_cache_seed": False,
        "host_fallback": False,
        "hot_cold_tensors": False,
    }


def test_missing_heatmap_is_an_explicit_status():
    text, payload = build_results(
        _rows(),
        patches={"note": "stock binary"},
        hardware=_hardware(),
        runner=r"E:\TierWise\llama\llama-completion.exe",
        version_text="version: 13104 (abcdef0)\n",
        help_text="usage --fit\n",
        list_devices="CUDA0: NVIDIA\n",
        repo_commit="AbC1234 extra",
        domains="physics,code",
        generated_at="2026-12-09T00:00:00Z",
    )
    meta = payload["meta"]
    assert meta["generated_at"] == "2026-12-09T00:00:00Z"
    assert meta["repo_commit"] == "abc1234"
    assert meta["llama_runner"].endswith("llama-completion.exe")
    assert meta["llama_version"] == "13104 (abcdef0)"
    assert meta["hardware_fingerprint"] == _hardware()["fingerprint"]
    assert meta["ram_gib"] == 32.0
    assert meta["gpus"][0]["vram_mib"] == 6144
    assert meta["gpus"][0]["llama_device"] == "CUDA0"
    assert meta["prompts"] == ["physics", "code"]
    assert meta["heatmap"] == {
        "status": "not_captured_on_unpatched_binary",
        "domains": ["physics", "code"],
    }
    assert "prompt_tokens_per_second" not in meta
    assert "gen_tokens_per_second" not in meta
    assert payload["domains"]["physics"][0]["gen_tokens_per_second"] is None
    assert payload["domains"]["code"] == []
    assert "markdown" not in payload
    assert "Heatmap: not captured" in text
    assert "stock binary" in text


def test_heatmap_file_adds_tier_summary_without_new_timings(tmp_path: Path):
    heatmap = {
        "physics": {"expert_42": 60, "expert_17": 40},
        "code": {"expert_11": 100},
    }
    path = tmp_path / "heatmap.json"
    path.write_text(json.dumps(heatmap), encoding="utf-8")
    plan = {
        "_model_name": "smoke.gguf",
        "model": {"expert_bytes": 8 * 1024 * 1024, "n_expert": 8, "source": "fixture"},
    }
    text, payload = build_results(
        _rows(),
        patches={"note": "patched"},
        hardware=_hardware(),
        domains="physics,agentic_tools",
        heatmap_path=str(path),
        plans=[plan],
        generated_at="2026-12-09T00:00:00Z",
    )
    heat = payload["meta"]["heatmap"]
    assert heat["status"] == "captured"
    assert heat["source"] == "heatmap"
    assert heat["path"] == str(path)
    physics = heat["domains"]["physics"]
    assert physics["expert_count"] == 2
    assert physics["top_experts"][0] == {"id": "expert_42", "score": 60.0}
    assert physics["top_experts"][1]["id"] == "expert_17"
    placed = physics["placements"][0]
    assert placed["estimate"] is True
    assert placed["model"] == "smoke.gguf"
    assert placed["expert_bytes"] == 1024 * 1024
    assert placed["overflow_count"] == 0
    assert placed["tiers"][0]["level"] == 1
    assert placed["tiers"][0]["name"] == "3060"
    assert placed["tiers"][0]["expert_count"] == 2
    assert placed["tiers"][0]["capacity_bytes"] == 6144 * 1024 * 1024
    assert heat["missing_domains"] == ["agentic_tools"]
    assert "expert_11" in {item["id"] for item in heat["domains"]["code"]["top_experts"]}
    assert "tok/s" not in json.dumps(heat)
    assert physics["hottest"]["id"] == "expert_42"
    assert physics["concentration"]["flat_keys"] == 2
    assert physics["concentration"]["layers_observed"] == 0
    assert physics["top_layers"] == []
    assert "## Expert heatmap" in text
    assert "expert_42" in text
    assert "flat keys" in text
    assert "Heatmap: captured for 2 domains" in text
    assert payload["rows"][0]["gen_tokens_per_second"] is None


def test_router_trace_and_mct1_are_captured(tmp_path: Path):
    trace = tmp_path / "trace-agentic_tools.jsonl"
    trace.write_text(
        "\n".join(
            [
                json.dumps({"layer": 0, "expert": 1}),
                json.dumps({"layer": 0, "expert": 1}),
                json.dumps({"layer": 1, "expert": 2}),
            ]
        )
        + "\n",
        encoding="ascii",
    )
    groups = [
        {
            "device": 0,
            "n_expert": 4,
            "layers": [0],
            "split": 1.0,
            "split_sum": 1.0,
            "host_bytes": 100,
            "dev_host_bytes": 80,
            "alignment": 32,
            "nb2": [40, 40],
        }
    ]
    write_trace(
        tmp_path / "trace-code.mct1",
        n_layer=1,
        n_expert_used=2,
        groups=groups,
        records=[(0, 2, (0, 0)), (0, 2, (0, 1))],
    )
    _text, payload = build_results(
        [],
        patches={},
        domains="physics,code,agentic_tools",
        trace_dir=str(tmp_path),
        generated_at="2026-12-09T00:00:00Z",
    )
    heat = payload["meta"]["heatmap"]
    assert heat["status"] == "captured"
    assert heat["source"] == "router_trace"
    agentic = heat["domains"]["agentic_tools"]
    assert agentic["expert_count"] == 2
    assert agentic["top_experts"][0]["id"] == "expert_1"
    assert agentic["top_experts"][0]["score"] == round(100 * 2 / 3, 4)
    assert agentic["records"] == 3
    code = heat["domains"]["code"]
    assert code["top_experts"][0]["id"] == "expert_0"
    assert code["top_experts"][0]["score"] == 75.0
    assert heat["missing_domains"] == ["physics"]
    assert "placements" not in agentic


def test_summary_command_writes_meta_and_rejects_a_bad_heatmap(tmp_path: Path):
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps(_rows()), encoding="utf-8")
    patches = tmp_path / "patches.json"
    patches.write_text(json.dumps({"note": "n"}), encoding="utf-8")
    md = tmp_path / "RESULTS.md"
    out = tmp_path / "RESULTS.json"
    assert (
        bench_main(
            [
                "summary",
                "--rows",
                str(rows),
                "--patches",
                str(patches),
                "--domains",
                "all",
                "--generated-at",
                "2026-12-09T00:00:00Z",
                "--out-md",
                str(md),
                "--out-json",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["meta"]["prompts"] == [
        "coding",
        "math",
        "science",
        "agentic",
        "reasoning",
        "terminal_sysadmin",
        "writing",
    ]
    catalog = {row["id"]: row for row in payload["meta"]["domain_catalog"]}
    assert catalog["coding"]["aa_category"] == "Coding"
    assert catalog["coding"]["aa_benchmark_family"] == "LiveCodeBench / SciCode"
    assert catalog["coding"]["aa_taxonomy_reference"] is True
    assert catalog["writing"]["aa_taxonomy_reference"] is False
    assert "upstream reference" in payload["meta"]["domain_catalog_note"]
    assert payload["meta"]["heatmap"]["status"] == "not_captured_on_unpatched_binary"
    assert payload["meta"]["heatmap"]["domains"] == payload["meta"]["prompts"]
    assert "wall s" in md.read_text(encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="ascii")
    assert (
        bench_main(
            [
                "summary",
                "--rows",
                str(rows),
                "--patches",
                str(patches),
                "--heatmap",
                str(bad),
                "--out-md",
                str(md),
                "--out-json",
                str(out),
            ]
        )
        == 2
    )
