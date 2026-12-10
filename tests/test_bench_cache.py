"""Per-mode bench cache keys, ForceModes, telemetry preservation, and budget labels."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tierwiseai.telemetry import (
    annotate_rows,
    empty_efficiency,
    parse_nvidia_smi,
    summarize_files,
)
from tierwiseai.windows_bench import (
    bench_commands,
    main as bench_main,
    normalize_force_modes,
    render_summary,
    resume_row_reusable,
    stock_argv,
    stock_row_pins_gpu_layers,
)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "windows" / "bench.ps1"


def _done(mode, **extra):
    row = {
        "model": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "prompt_name": "coding",
        "mode": mode,
        "status": "ok",
        "n_predict": 512,
        "repeats": 2,
        "gen_tokens_per_second": 20.0,
        "prompt_tokens_per_second": 80.0,
        "exit_code": 0,
        "hot_coverage": 0.8,
        "samples": [
            {
                "started_local": "2026/12/10 15:00:00.000",
                "ended_local": "2026/12/10 15:00:04.000",
            }
        ],
    }
    row.update(extra)
    return row


def _reusable(row, **kwargs):
    settings = {
        "n_predict": 512,
        "repeats": 2,
        "vram_budget_mib": "",
        "hot_coverage": "0.80",
        "draft_model": "",
        "draft_max": "",
    }
    settings.update(kwargs)
    return resume_row_reusable(row, **settings)


def test_force_modes_normalize_commas_arrays_and_case():
    assert normalize_force_modes(" repacked, repacked-draft ") == ["repacked", "repacked-draft"]
    assert normalize_force_modes(["Repacked", " tuned ", "repacked"]) == ["repacked", "tuned"]
    assert normalize_force_modes(["repacked,repacked-draft", "stock"]) == [
        "repacked",
        "repacked-draft",
        "stock",
    ]
    assert normalize_force_modes(None) == []


NEW_STOCK_ARGV = [
    "llama-completion.exe",
    "-m",
    "Qwen3-30B-A3B-Q4_K_M.gguf",
    "--fit",
    "on",
    "-c",
    "2048",
    "-n",
    "512",
    "-f",
    "coding.txt",
]
OLD_STOCK_ARGV = NEW_STOCK_ARGV[:3] + ["-ngl", "99"] + NEW_STOCK_ARGV[3:]


def test_stable_modes_stay_cached_unless_forced():
    stock = _done("stock", argv=list(NEW_STOCK_ARGV))
    tuned = _done("tuned")
    assert _reusable(stock, force_modes=["repacked", "repacked-draft"])
    assert _reusable(tuned, vram_budget_mib="5400")
    assert not _reusable(stock, force=True)
    assert not _reusable(stock, force_modes="Stock")
    assert not _reusable(tuned, force_modes=["tuned"])
    assert not _reusable(_done("stock", n_predict=32))
    assert not _reusable(_done("stock", status="timeout"))
    assert not _reusable(_done("baseline-moe", status="error", exit_code=1))


def test_repacked_cache_follows_budget_and_coverage():
    legacy = _done("repacked", hot_coverage=0.8)
    assert _reusable(legacy, hot_coverage="0.80")
    assert not _reusable(legacy, vram_budget_mib="5400")
    assert not _reusable(legacy, hot_coverage="0.70")

    budget = _done(
        "repacked",
        hot_coverage=0.87,
        repack_vram_budget_mib=5400,
        repack_hot_coverage=None,
        cache_signature="budget=5400;coverage=;draft=;draft_max=",
    )
    assert _reusable(budget, vram_budget_mib="5400", hot_coverage="0.70")
    assert _reusable(budget, vram_budget_mib="5400.0")
    assert not _reusable(budget, vram_budget_mib="6144")
    assert not _reusable(budget, vram_budget_mib="")
    assert not _reusable(budget, vram_budget_mib="0")

    stepped = _done(
        "repacked",
        hot_coverage=0.75,
        repack_vram_budget_mib=None,
        repack_hot_coverage=0.80,
    )
    assert _reusable(stepped, hot_coverage="0.80")
    assert not _reusable(stepped, hot_coverage="0.70")

    signature_only = _done("repacked")
    del signature_only["hot_coverage"]
    signature_only["cache_signature"] = "budget=5400;coverage=;draft=;draft_max="
    assert _reusable(signature_only, vram_budget_mib=5400)
    assert not _reusable(signature_only, vram_budget_mib="")


def test_repacked_draft_cache_follows_draft_model_and_max():
    row = _done(
        "repacked-draft",
        hot_coverage=0.87,
        repack_vram_budget_mib=5400,
        repack_hot_coverage=None,
        draft_model="draft.gguf",
        draft_max=4,
    )
    assert _reusable(
        row,
        vram_budget_mib="5400",
        draft_model=r"D:\models\Draft.gguf",
        draft_max="4",
    )
    assert not _reusable(
        row,
        vram_budget_mib="5400",
        draft_model=r"D:\models\other.gguf",
        draft_max="4",
    )
    assert not _reusable(
        row,
        vram_budget_mib="5400",
        draft_model="draft.gguf",
        draft_max="8",
    )
    assert not _reusable(row, vram_budget_mib="", hot_coverage="0.80", draft_model="draft.gguf", draft_max=4)

    # Draft settings do not invalidate a plain repacked row.
    packed = _done("repacked", repack_vram_budget_mib=5400, repack_hot_coverage=None, hot_coverage=0.87)
    assert _reusable(packed, vram_budget_mib="5400", draft_model="other.gguf", draft_max="8")

    legacy = _done("repacked-draft", draft_max=4, hot_coverage=0.8)
    assert not _reusable(legacy, draft_model="draft.gguf", draft_max=4, vram_budget_mib="5400")
    # The row already recorded draft_max 4 and no draft model. The same request matches.
    # An omitted draft max does not.
    assert _reusable(legacy, hot_coverage="0.80", draft_model="", draft_max="4")
    assert not _reusable(legacy, hot_coverage="0.80", draft_model="", draft_max="")


def test_budget_label_keeps_coverage_mode_and_names_mib():
    coverage = render_summary(
        [_done("repacked", hot_coverage=0.8)],
        patches={"note": "n"},
    )
    assert "repacked (80%)" in coverage

    budget = render_summary(
        [_done("repacked", hot_coverage=0.87, repack_vram_budget_mib=5400)],
        patches={"note": "n"},
    )
    assert "repacked (5400 MiB, 87%)" in budget

    missing = render_summary(
        [_done("repacked", hot_coverage=None, repack_vram_budget_mib=5400)],
        patches={"note": "n"},
    )
    assert "repacked (5400 MiB)" in missing
    assert "5400 MiB, " not in missing

    drafted = render_summary(
        [
            _done(
                "repacked-draft",
                hot_coverage=0.87,
                repack_vram_budget_mib=5400,
                draft_max=4,
                acceptance_rate=0.625,
            )
        ],
        patches={"note": "n"},
    )
    assert "repacked-draft (5400 MiB, 87%, k=4, accept 0.62)" in drafted


def test_select_cache_keeps_stock_and_drops_stale_repack(tmp_path: Path):
    rows = [
        _done("stock", argv=list(NEW_STOCK_ARGV)),
        _done("repacked", hot_coverage=0.8),
        _done(
            "repacked-draft",
            draft_max=4,
            draft_model="draft.gguf",
            repack_vram_budget_mib=None,
            repack_hot_coverage=0.8,
            hot_coverage=0.8,
        ),
    ]
    rows[0]["efficiency"] = {"samples": 3, "avg_power_w": 90, "peak_temp_c": 70, "tok_per_watt": 0.2}
    rows_path = tmp_path / "rows.json"
    results_path = tmp_path / "RESULTS.json"
    out_path = tmp_path / "cache.json"
    rows_path.write_text(json.dumps([{k: v for k, v in rows[0].items() if k != "efficiency"}]), encoding="utf-8")
    results_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    assert (
        bench_main(
            [
                "select-cache",
                "--rows",
                str(rows_path),
                "--results",
                str(results_path),
                "--out",
                str(out_path),
                "--n-predict",
                "512",
                "--repeat",
                "2",
                "--hot-coverage",
                "0.80",
                "--vram-budget-mib",
                "5400",
                "--force-mode",
                "repacked-draft",
            ]
        )
        == 0
    )
    chosen = json.loads(out_path.read_text(encoding="utf-8"))
    assert [row["mode"] for row in chosen] == ["stock"]
    assert chosen[0]["efficiency"]["avg_power_w"] == 90
    assert chosen[0]["avg_watts"] == 90


def test_skipped_row_keeps_saved_telemetry_when_the_new_log_misses_it(tmp_path: Path):
    cached = _done(
        "tuned",
        efficiency={
            "samples": 4,
            "avg_power_w": 110,
            "peak_temp_c": 72,
            "tok_per_watt": 0.18,
            "joules_per_token": 5.5,
        },
        avg_power_w=110,
        peak_temp_c=72,
        tok_per_watt=0.18,
        joules_per_token=5.5,
    )
    fresh_csv = "2026/12/10 16:00:00.000, 50, 40, 10, 800, 20, 1000\n"
    annotated = annotate_rows([cached], parse_nvidia_smi(fresh_csv))
    assert annotated[0]["efficiency"]["avg_power_w"] == 110
    assert annotated[0]["efficiency"]["peak_temp_c"] == 72
    assert annotated[0]["tok_per_watt"] == 0.18
    assert annotated[0]["j_per_token"] == 5.5

    stripped = _done("tuned")
    results = tmp_path / "RESULTS.json"
    results.write_text(json.dumps({"rows": [cached]}), encoding="utf-8")
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps([stripped]), encoding="utf-8")
    out_path = tmp_path / "out.json"
    meta_path = tmp_path / "telemetry.json"
    csv_path = tmp_path / "gpu-telemetry.csv"
    csv_path.write_text(fresh_csv, encoding="utf-8")
    assert (
        summarize_files(
            rows_path=rows_path,
            out_path=out_path,
            csv_path=csv_path,
            meta_out=meta_path,
            previous_results=results,
        )
        or True
    )
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved[0]["efficiency"]["avg_power_w"] == 110
    assert saved[0]["peak_temp_c"] == 72
    text = render_summary(saved, patches={"note": "n"})
    assert "110.00" in text
    assert "72.00" in text
    assert "0.18" in text

    # A top-level reading survives even when efficiency was wiped to empty.
    lifted = _done("stock", efficiency=empty_efficiency(), avg_watts=42, peak_temp_c=61, tok_per_watt=0.4)
    kept = annotate_rows([lifted], [])
    assert kept[0]["efficiency"]["avg_power_w"] == 42
    assert kept[0]["efficiency"]["tok_per_watt"] == 0.4


def test_fresh_window_overwrites_telemetry_and_does_not_reuse_old_results(tmp_path: Path):
    old = _done(
        "stock",
        efficiency={"samples": 2, "avg_power_w": 80, "peak_temp_c": 60, "tok_per_watt": 0.1, "joules_per_token": 10},
    )
    fresh = _done(
        "stock",
        samples=[
            {"started_local": "2026/12/10 16:00:00.000", "ended_local": "2026/12/10 16:00:02.000"}
        ],
        gen_tokens_per_second=50,
    )
    csv = (
        "2026/12/10 16:00:00.000, 100, 70, [N/A], 1500, 90, 4000\n"
        "2026/12/10 16:00:01.000, 120, 71, [N/A], 1500, 92, 4100\n"
        "2026/12/10 16:00:02.000, 140, 73, [N/A], 1500, 95, 4200\n"
    )
    annotated = annotate_rows([fresh], parse_nvidia_smi(csv))
    assert annotated[0]["efficiency"]["samples"] == 3
    assert annotated[0]["efficiency"]["avg_power_w"] == pytest.approx(120)
    assert annotated[0]["avg_watts"] == pytest.approx(120)

    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps([fresh]), encoding="utf-8")
    previous = tmp_path / "RESULTS.json"
    previous.write_text(json.dumps({"rows": [old]}), encoding="utf-8")
    out_path = tmp_path / "out.json"
    csv_path = tmp_path / "gpu-telemetry.csv"
    csv_path.write_text(csv, encoding="utf-8")
    summarize_files(rows_path=rows_path, out_path=out_path, csv_path=csv_path, previous_results=previous)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved[0]["efficiency"]["avg_power_w"] == pytest.approx(120)
    assert saved[0]["efficiency"]["avg_power_w"] != 80


def test_bench_script_wires_force_modes_cache_and_telemetry():
    text = BENCH.read_text(encoding="ascii")
    helper = (ROOT / "scripts" / "windows" / "bench-cache.ps1").read_text(encoding="ascii")
    assert "[string[]]$ForceModes = @()" in text
    assert "select-cache" in text
    assert "Add-RepackCacheField" in text
    assert "Add-CurrentRepackCache" in text
    assert "repack_vram_budget_mib" in helper
    assert "cache_signature" in helper
    assert "repack_hot_coverage" in helper
    assert "draft_model" in helper
    assert ".settings.json" in text
    assert "--previous-results" in text
    assert "Get-RepackPackSignature" in text
    # A matching sidecar may skip tierwise repack. A mismatch deletes the GGUF first.
    reuse = text.index("pack settings match")
    delete = text.index("Clear-RepackedGguf -Path $tmpGguf -Always", reuse)
    repack = text.index("tierwiseai repack", delete)
    assert delete < repack
    banned = __import__("re").compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    assert banned.search(text) is None


def test_powershell_cache_helpers_and_force_modes_binding():
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("pwsh is not on PATH")
    helper = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(ROOT / "scripts" / "windows" / "test-bench-cache.ps1")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert helper.returncode == 0, helper.stdout + helper.stderr
    assert "Bench cache checks ok" in helper.stdout

    comma = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-File",
            str(BENCH),
            "-DumpForceModes",
            "-ForceModes",
            "repacked, repacked-draft",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert comma.returncode == 0, comma.stdout + comma.stderr
    assert "FORCEMODES=repacked,repacked-draft" in comma.stdout

    array = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-Command",
            "& { & './scripts/windows/bench.ps1' -DumpForceModes -ForceModes repacked,repacked-draft }",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert array.returncode == 0, array.stdout + array.stderr
    assert "FORCEMODES=repacked,repacked-draft" in array.stdout


def test_stock_builder_passes_fit_on_without_ngl():
    stock = stock_argv("llama-completion.exe", "Qwen4.gguf", prompt_file="physics.txt")
    assert "--fit" in stock and stock[stock.index("--fit") + 1] == "on"
    for flag in ("-ngl", "--ngl", "--gpu-layers", "--n-gpu-layers"):
        assert flag not in stock
    built = bench_commands(
        {"argv": ["llama-server", "-m", "Qwen4.gguf", "--fit", "off"], "layers": []},
        "llama-completion.exe",
        prompt_file="physics.txt",
        help_text="usage: llama-completion -m -ngl --gpu-layers --fit -c -n -f --no-conversation --single-turn --ignore-eos",
    )
    assert "--fit" in built["stock"] and built["stock"][built["stock"].index("--fit") + 1] == "on"
    assert "-ngl" not in built["stock"]
    # baseline-moe still pins every layer with -ngl 99 and turns fit off.
    base = built["baseline-moe"]
    assert "-ngl" in base and base[base.index("-ngl") + 1] == "99"


def test_old_stock_rows_with_ngl_are_not_reused():
    assert OLD_STOCK_ARGV.count("-ngl") == 1
    assert not _reusable(_done("stock", argv=list(OLD_STOCK_ARGV)))
    assert not _reusable(_done("stock", argv=["llama-completion.exe", "-m", "m.gguf", "--gpu-layers", "99", "--fit", "on"]))
    assert not _reusable(_done("stock", argv=["llama-completion.exe", "-ngl=99", "--fit", "on"]))
    old_command = "'E:\\TierWise\\llama\\bin\\llama-completion.exe' -m 'm.gguf' -ngl 99 --fit on -c 2048 -n 512"
    assert not _reusable(_done("stock", command=old_command))
    # No recorded argv or command: cannot prove it ran without -ngl.
    assert not _reusable(_done("stock"))
    assert stock_row_pins_gpu_layers(_done("stock")) is None


def test_new_stock_rows_without_ngl_stay_cached():
    assert _reusable(_done("stock", argv=list(NEW_STOCK_ARGV)))
    new_command = "llama-completion.exe -m m.gguf --fit on -c 2048 -n 512 -f coding.txt"
    assert _reusable(_done("stock", command=new_command))
    assert stock_row_pins_gpu_layers(_done("stock", argv=list(NEW_STOCK_ARGV))) is False
    # Still dropped when forced, timed out, or errored.
    assert not _reusable(_done("stock", argv=list(NEW_STOCK_ARGV)), force_modes="stock")
    assert not _reusable(_done("stock", argv=list(NEW_STOCK_ARGV), status="timeout"))
    assert not _reusable(_done("stock", argv=list(NEW_STOCK_ARGV), status="error", exit_code=1))
    # Other modes are unaffected by an -ngl in their argv.
    assert _reusable(_done("baseline-moe", argv=["llama-completion.exe", "-ngl", "99", "--fit", "off"]))
    assert _reusable(_done("tuned", argv=["llama-completion.exe", "-ngl", "99"]))
