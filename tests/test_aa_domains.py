"""AA domain catalog, custom prompt folders, and repacked bench rendering."""

import json
from pathlib import Path

import pytest

from tierwiseai.cli import main
from tierwiseai.errors import UserFacingError
from tierwiseai.prompt_packs import (
    LEGACY_PROMPT_PACKS,
    PROMPT_PACKS,
    domain_aa_category,
    list_prompt_packs,
    load_domain_catalog,
    prompt_file,
    public_suite_catalog,
    resolve_prompt_name,
)
from tierwiseai.windows_bench import (
    build_results,
    coverage_ladder,
    main as bench_main,
    mct1_trace_path,
    order_bench_rows,
    repack_fit_failed,
    repack_skip_reason,
)

ROOT = Path(__file__).resolve().parents[1]


def _walk_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key)
            yield from _walk_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_keys(item)


def test_catalog_is_taxonomy_only_and_prompts_share_a_length():
    catalog = load_domain_catalog()
    assert "upstream reference" in catalog["note"]
    assert "no AA scores" in catalog["note"]
    keys = {key.lower() for key in _walk_keys(catalog)}
    assert not any("score" in key or key in {"elo", "rating", "percentile"} for key in keys)
    public = public_suite_catalog()
    assert [row["id"] for row in public] == list(PROMPT_PACKS)
    assert public[0]["aa_category"] == "Coding"
    assert public[0]["aa_benchmark_family"] == "LiveCodeBench / SciCode"
    by_id = {row["id"]: row for row in public}
    assert by_id["math"]["aa_benchmark_family"] == "AIME / MATH-500"
    assert by_id["science"]["aa_benchmark_family"] == "GPQA Diamond"
    assert by_id["agentic"]["aa_benchmark_family"] == "Tau-Bench"
    assert by_id["reasoning"]["aa_category"] == "General Reasoning"
    assert by_id["terminal_sysadmin"]["aa_category"] == "Terminal-Bench"
    assert by_id["writing"]["aa_taxonomy_reference"] is False
    assert by_id["writing"]["aa_benchmark_family"] == ""
    for name in PROMPT_PACKS:
        text = prompt_file(name).read_text(encoding="ascii")
        # The long-context pack's own note treats 4 characters as about one token.
        assert 1000 <= len(text) <= 1400, name
    assert domain_aa_category("coding") == "Coding"
    assert domain_aa_category("physics") == ""
    assert domain_aa_category("schedulers") == "custom"
    assert "physics" in LEGACY_PROMPT_PACKS
    assert prompt_file("physics") is not None
    assert resolve_prompt_name("code").name == "code.txt"


def test_custom_prompt_dir_appends_and_does_not_replace_suite(tmp_path: Path):
    extra = tmp_path / "mine"
    extra.mkdir()
    (extra / "schedulers.txt").write_text("Schedule the queue and explain the wait.\n", encoding="ascii")
    (extra / "coding.txt").write_text("SHOULD NOT OVERRIDE\n", encoding="ascii")
    (extra / "README.txt").write_text("skip me\n", encoding="ascii")
    packs = list_prompt_packs(extra_dirs=[extra], include_shipped_custom=True)
    names = [pack.name for pack in packs]
    assert names[: len(PROMPT_PACKS)] == list(PROMPT_PACKS)
    assert "schedulers" in names
    assert names.count("coding") == 1
    shipped = resolve_prompt_name("coding", extra_dirs=[extra])
    assert "SHOULD NOT OVERRIDE" not in shipped.read_text(encoding="ascii")
    assert resolve_prompt_name("schedulers", extra_dirs=[extra]).name == "schedulers.txt"
    assert main(["prompts", "--prompt-dir", str(extra), "--json"]) == 0


def test_cli_prompt_list_has_no_score_field(capsys, tmp_path: Path):
    extra = tmp_path / "mine"
    extra.mkdir()
    (extra / "schedulers.txt").write_text("Schedule the queue.\n", encoding="ascii")
    assert main(["prompts", "--prompt-dir", str(extra), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "upstream reference" in payload["note"]
    ids = [row["id"] for row in payload["prompts"]]
    assert ids[0] == "coding"
    assert "schedulers" in ids
    assert payload["prompts"][ids.index("schedulers")]["source"] == "custom"
    for row in payload["prompts"]:
        assert "aa_score" not in row
        assert set(row) == {
            "id",
            "path",
            "source",
            "aa_category",
            "aa_benchmark_family",
            "aa_taxonomy_reference",
        }


def test_repack_gate_skips_olmoe_and_steps_coverage(tmp_path: Path, capsys):
    assert repack_skip_reason("olmoe", hot_cold=True).startswith("olmoe does not support Patch 0003")
    assert repack_skip_reason("qwen3moe", hot_cold=True) is None
    assert repack_skip_reason("qwen4exp", hot_cold=True) is None
    assert "hot_cold_tensors" in repack_skip_reason("qwen3moe", hot_cold=False)
    assert "does not support Patch 0003" in repack_skip_reason("qwen2moe", hot_cold=True)
    assert coverage_ladder(0.80) == [0.80, 0.75, 0.70, 0.65]
    assert coverage_ladder(0.70) == [0.70, 0.65]
    stepped = coverage_ladder(0.72)
    assert stepped[0] == pytest.approx(0.72)
    assert stepped[1:] == [0.70, 0.65]
    with pytest.raises(UserFacingError):
        coverage_ladder(1)
    with pytest.raises(UserFacingError):
        coverage_ladder(0)
    assert repack_fit_failed("GGML_GPU_HOST_FALLBACK") is True
    assert repack_fit_failed("cudaMalloc failed to allocate") is True
    assert repack_fit_failed("out of memory") is True
    assert repack_fit_failed("GGML_GPU_HOST_FALLBACK", timed_out=True) is False
    assert repack_fit_failed("load time = 10.00 ms") is False

    help_path = tmp_path / "help.txt"
    list_path = tmp_path / "list.txt"
    help_path.write_text("usage --moe-cache-seed FILE\n", encoding="ascii")
    list_path.write_text("CUDA0: NVIDIA pci=0000:01:00.0\n", encoding="ascii")
    olmoe = tmp_path / "olmoe.json"
    qwen = tmp_path / "qwen.json"
    assert (
        bench_main(
            [
                "repack-gate",
                "--help-file",
                str(help_path),
                "--list-file",
                str(list_path),
                "--architecture",
                "olmoe",
                "--out",
                str(olmoe),
            ]
        )
        == 0
    )
    assert (
        bench_main(
            [
                "repack-gate",
                "--help-file",
                str(help_path),
                "--list-file",
                str(list_path),
                "--architecture",
                "Qwen3MoE",
                "--out",
                str(qwen),
            ]
        )
        == 0
    )
    assert json.loads(olmoe.read_text(encoding="utf-8"))["run"] is False
    assert json.loads(qwen.read_text(encoding="utf-8"))["run"] is True
    ladder = tmp_path / "ladder.json"
    assert bench_main(["coverage-ladder", "--start", "0.80", "--out", str(ladder)]) == 0
    coverages = json.loads(ladder.read_text(encoding="utf-8"))["coverages"]
    assert coverages == pytest.approx([0.80, 0.75, 0.70, 0.65])
    trace = mct1_trace_path(tmp_path, "Qwen3-30B-A3B-Q4_K_M.gguf", "coding")
    assert trace.name == "coding.mct1"
    printed = capsys.readouterr()
    assert (
        bench_main(
            [
                "mct1-path",
                "--capture-root",
                str(tmp_path),
                "--model",
                "Qwen3-30B-A3B-Q4_K_M.gguf",
                "--domain",
                "coding",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == str(trace)
    assert printed.out == ""


def test_results_place_repacked_beside_other_modes_and_label_aa(tmp_path: Path):
    heatmap = {
        "coding": {"expert_1": 80, "expert_2": 20},
        "schedulers": {"expert_3": 100},
    }
    path = tmp_path / "heatmap.json"
    path.write_text(json.dumps(heatmap), encoding="utf-8")

    def row(mode, **extra):
        base = {
            "model": "q.gguf",
            "prompt_name": "coding",
            "mode": mode,
            "status": "ok",
            "wall_s": 10.0,
            "load_s": 2.0,
            "compute_s": 7.0,
            "prompt_tokens_per_second": 100.0,
            "gen_tokens_per_second": 20.0,
            "vram_peak_mib": 5000,
            "host_fallback_seen": False,
            "expert_us_estimate": 4.0,
            "hot_coverage": None,
            "n_hot_total": None,
            "n_experts_total": None,
            "exit_code": 0,
        }
        base.update(extra)
        return base

    rows = [
        row("repacked", wall_s=8.0, load_s=1.5, compute_s=6.0, hot_coverage=0.80, n_hot_total=40, n_experts_total=128),
        row("tuned"),
        row("stock"),
        row("baseline-moe"),
    ]
    text, payload = build_results(
        rows,
        patches={"note": "patched"},
        domains="coding,schedulers",
        heatmap_path=str(path),
        generated_at="2026-12-10T00:00:00Z",
    )
    assert "load (s)" in text
    assert "compute (s)" in text
    assert "repacked (80%)" in text
    assert "AA category" in text
    assert "upstream reference only" in text
    assert "| coding | Coding |" in text
    assert "| schedulers | custom |" in text
    modes = []
    for line in text.splitlines():
        if not line.startswith("| q.gguf"):
            continue
        modes.append([part.strip() for part in line.split("|")][3])
    assert modes == ["stock", "baseline-moe", "tuned", "repacked (80%)"]
    assert [row["mode"] for row in payload["rows"]] == ["stock", "baseline-moe", "tuned", "repacked"]
    repacked = payload["domains"]["coding"][3]
    assert repacked["load_s"] == 1.5
    assert repacked["compute_s"] == 6.0
    assert repacked["hot_coverage"] == 0.80
    assert repacked["n_hot_total"] == 40
    assert repacked["n_experts_total"] == 128
    ordered = order_bench_rows(rows)
    assert [item["mode"] for item in ordered] == ["stock", "baseline-moe", "tuned", "repacked"]
    bench = (ROOT / "scripts" / "windows" / "bench.ps1").read_text(encoding="ascii")
    assert "Clear-RepackedGguf" in bench
    assert "0.80, 0.75, 0.70, 0.65" in bench
    assert '\\.weight\\.cold$=CPU' in bench
