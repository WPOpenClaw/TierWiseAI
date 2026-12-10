"""1 Hz GPU telemetry: parsers, window math, and RESULTS.md efficiency columns."""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tierwiseai.cli import main as cli_main
from tierwiseai.telemetry import (
    NVIDIA_SMI_FORMAT,
    NVIDIA_SMI_QUERY,
    annotate_rows,
    empty_efficiency,
    main as telemetry_main,
    parse_amd_smi,
    parse_nvidia_smi,
    parse_telemetry,
    summarize_window,
)
from tierwiseai.windows_bench import build_results, render_summary

ROOT = Path(__file__).resolve().parents[1]

_HEADER = (
    "timestamp, power.draw [W], temperature.gpu, fan.speed [%], clocks.sm [MHz], "
    "utilization.gpu [%], memory.used [MiB]\n"
)
_ROWS = (
    "2026/12/10 15:00:00.000, 100, 60, [N/A], 1500, 80, 1000\n"
    "2026/12/10 15:00:01.000, 120, 62, [N/A], 1600, 90, 1100\n"
    "2026/12/10 15:00:02.000, 110, 61, [Not Supported], 1550, 85, 1050\n"
    "2026/12/10 15:00:03.000, 200, 70, N/A, 1700, 95, 1200\n"
    "2026/12/10 15:00:04.000, 180, 68, , 1650, 92, 1150\n"
    "2026/12/10 15:00:05.000, 10, 40, 50, 500, 5, 100\n"
)


def _bench_rows():
    return [
        {
            "model": "smoke.gguf",
            "prompt_name": "physics",
            "mode": "stock",
            "status": "ok",
            "gen_tokens_per_second": 71,
            "samples": [
                {"repeat": 1, "started_local": "2026/12/10 15:00:00.000", "ended_local": "2026/12/10 15:00:02.000"},
                {"repeat": 2, "started_local": "2026/12/10 15:00:03.000", "ended_local": "2026/12/10 15:00:04.000"},
            ],
        }
    ]


def test_nvidia_smi_csv_with_and_without_header_treats_fan_placeholders_as_missing():
    headed = parse_nvidia_smi(_HEADER + _ROWS)
    plain = parse_nvidia_smi(_ROWS)
    assert len(headed) == len(plain) == 6
    for left, right in zip(headed, plain):
        assert left["power_w"] == right["power_w"]
        assert left["fan_pct"] == right["fan_pct"]
        assert left["vendor"] == "nvidia"
        assert left["gpu_index"] == 0
    assert headed[0]["power_w"] == 100
    assert headed[0]["temp_c"] == 60
    assert headed[0]["fan_pct"] is None
    assert headed[0]["sm_clock_mhz"] == 1500
    assert headed[0]["gpu_util_pct"] == 80
    assert headed[0]["memory_used_mib"] == 1000
    assert plain[2]["fan_pct"] is None
    assert plain[3]["fan_pct"] is None
    assert plain[4]["fan_pct"] is None
    assert plain[5]["fan_pct"] == 50
    assert parse_nvidia_smi(_HEADER + "2026/12/10 15:00:02.000, [Not Supported], N/A, , , [N/A], \n")[0]["power_w"] is None


def test_window_slices_repeats_and_computes_efficiency():
    samples = parse_nvidia_smi(_ROWS)
    rows = annotate_rows(_bench_rows(), samples)
    eff = rows[0]["efficiency"]
    assert eff["samples"] == 5
    assert eff["avg_power_w"] == pytest.approx(142)
    assert eff["peak_power_w"] == pytest.approx(200)
    assert eff["avg_temp_c"] == pytest.approx(64.2)
    assert eff["peak_temp_c"] == pytest.approx(70)
    assert eff["avg_fan_pct"] is None
    assert eff["peak_fan_pct"] is None
    assert eff["avg_sm_clock_mhz"] == pytest.approx(1600)
    assert eff["peak_sm_clock_mhz"] == pytest.approx(1700)
    assert eff["avg_gpu_util_pct"] == pytest.approx(88.4)
    assert eff["tok_per_watt"] == pytest.approx(0.5)
    assert eff["joules_per_token"] == pytest.approx(2)
    gap = summarize_window(samples, "2026/12/10 15:00:05.000", "2026/12/10 15:00:05.000", 71)
    assert gap["samples"] == 1
    assert gap["avg_power_w"] == pytest.approx(10)
    idle = summarize_window(samples, "2026/12/10 15:00:00.000", "2026/12/10 15:00:04.000", 0)
    assert idle["tok_per_watt"] is None
    assert idle["joules_per_token"] is None


def test_iso_window_matches_nvidia_local_clock_across_timezones():
    local = datetime(2026, 12, 10, 15, 0, 1, 500000)
    samples = parse_nvidia_smi(
        "2026/12/10 15:00:01.500, 50, 61, [N/A], 1400, 77, 900\n"
        "2026/12/10 15:00:11.500, 90, 80, [N/A], 1500, 99, 900\n"
    )
    start = (local - timedelta(seconds=1)).astimezone(timezone.utc).isoformat()
    end = (local + timedelta(seconds=1)).astimezone(timezone.utc).isoformat()
    window = summarize_window(samples, start, end, gen_tokens_per_second=25)
    assert window["samples"] == 1
    assert window["avg_power_w"] == pytest.approx(50)
    assert window["tok_per_watt"] == pytest.approx(0.5)
    assert window["joules_per_token"] == pytest.approx(2)
    naive = summarize_window(
        samples,
        "2026-12-10T15:00:01.000",
        "2026-12-10T15:00:02.000",
        25,
    )
    assert naive["samples"] == 1
    assert naive["peak_temp_c"] == pytest.approx(61)


def test_nvidia_burst_sums_power_across_gpus_in_the_same_second():
    text = (
        "2026/12/10 15:00:01.010, 100, 60, [N/A], 1500, 80, 1000\n"
        "2026/12/10 15:00:01.020, 50, 55, [N/A], 1400, 70, 500\n"
        "2026/12/10 15:00:02.010, 110, 61, [N/A], 1510, 81, 1000\n"
        "2026/12/10 15:00:02.020, 55, 56, [N/A], 1410, 71, 500\n"
    )
    samples = parse_nvidia_smi(text)
    assert [sample["gpu_index"] for sample in samples] == [0, 1, 0, 1]
    summary = summarize_window(samples, "2026/12/10 15:00:01.000", "2026/12/10 15:00:02.500", 31.5)
    assert summary["samples"] == 4
    assert summary["avg_power_w"] == pytest.approx(157.5)
    assert summary["peak_power_w"] == pytest.approx(165)
    assert summary["avg_temp_c"] == pytest.approx(58)
    assert summary["peak_temp_c"] == pytest.approx(61)
    assert summary["avg_sm_clock_mhz"] == pytest.approx(1455)
    assert summary["peak_sm_clock_mhz"] == pytest.approx(1510)
    assert summary["tok_per_watt"] == pytest.approx(0.2)
    assert summary["joules_per_token"] == pytest.approx(5)


def test_amd_json_and_rocm_csv_share_the_nvidia_summary():
    local = datetime(2026, 12, 10, 15, 0, 1)
    payload = [
        {
            "timestamp": "2026-12-10T15:00:01.000",
            "gpu": 0,
            "power": {"socket_power": {"value": 180, "unit": "W"}},
            "temperature": {"edge": {"value": 64, "unit": "C"}, "hotspot": {"value": 75, "unit": "C"}},
            "clock": {"gfx": [{"clk": 2100, "min_clk": 500, "max_clk": 2400}]},
            "usage": {"gfx_activity": {"value": 93, "unit": "%"}},
            "fan": {"speed": 900, "max": 3000, "usage": 30},
            "mem_usage": {"used_vram": {"value": 4096, "unit": "MB"}},
        },
        {
            "timestamp": local.astimezone(timezone.utc).isoformat(),
            "gpu": 1,
            "power": {"socket_power": 170},
            "temperature": {"edge": 60},
            "clock": {"gfx_0": {"clk": 2000}, "mem_0": {"clk": 1000}},
            "usage": {"gfx_activity": 80},
            "fan": {"usage": 28},
            "mem_usage": {"used_vram": 2048},
        },
    ]
    samples = parse_amd_smi(json.dumps(payload))
    assert len(samples) == 2
    assert samples[0]["vendor"] == "amd"
    assert samples[0]["power_w"] == pytest.approx(180)
    assert samples[0]["temp_c"] == pytest.approx(64)
    assert samples[0]["sm_clock_mhz"] == pytest.approx(2100)
    assert samples[0]["fan_pct"] == pytest.approx(30)
    assert samples[0]["memory_used_mib"] == pytest.approx(4096)
    assert samples[0]["gpu_util_pct"] == pytest.approx(93)
    assert samples[1]["sm_clock_mhz"] == pytest.approx(2000)
    summary = summarize_window(
        samples,
        (local - timedelta(seconds=1)).astimezone(timezone.utc).isoformat(),
        (local + timedelta(seconds=1)).astimezone(timezone.utc).isoformat(),
        35,
    )
    assert summary["samples"] == 2
    assert summary["avg_power_w"] == pytest.approx(350)
    assert summary["peak_power_w"] == pytest.approx(350)
    assert summary["avg_temp_c"] == pytest.approx(62)
    assert summary["peak_temp_c"] == pytest.approx(64)
    assert summary["avg_fan_pct"] == pytest.approx(29)
    assert summary["peak_fan_pct"] == pytest.approx(30)
    assert summary["tok_per_watt"] == pytest.approx(0.1)
    assert summary["joules_per_token"] == pytest.approx(10)

    csv_text = (
        "device,Timestamp,Temperature (Sensor edge) (C),Average Graphics Package Power (W),"
        "GPU use (%),GPU memory use (%),Fan speed (%),sclk clock speed (MHz)\n"
        "card0,2026/12/10 15:00:01.000,62.0,120.5,88,40,35,1500\n"
        "card1,2026/12/10 15:00:01.000,70,180,[N/A],55,,1450\n"
    )
    parsed = parse_telemetry(csv_text)
    assert [row["gpu_index"] for row in parsed] == [0, 1]
    assert parsed[0]["vendor"] == "amd"
    assert parsed[0]["power_w"] == pytest.approx(120.5)
    assert parsed[0]["memory_used_mib"] is None
    assert parsed[1]["fan_pct"] is None
    assert parsed[1]["gpu_util_pct"] is None
    rolled = summarize_window(parsed, "2026/12/10 15:00:01.000", "2026/12/10 15:00:01.000", 10)
    assert rolled["avg_power_w"] == pytest.approx(300.5)
    assert rolled["peak_temp_c"] == pytest.approx(70)
    assert rolled["avg_fan_pct"] == pytest.approx(35)
    assert rolled["avg_sm_clock_mhz"] == pytest.approx(1475)


def test_amd_jsonl_card_object_parses_flat_rocm_keys():
    line = json.dumps(
        {
            "card0": {
                "Timestamp": "2026/12/10 15:00:01.000",
                "Temperature (Sensor edge) (C)": "65.0",
                "Average Graphics Package Power (W)": "180.5",
                "GPU use (%)": "91",
                "Fan speed (%)": "40",
                "sclk clock speed:": "1200Mhz",
            }
        }
    )
    samples = parse_amd_smi(line + "\n" + line)
    assert len(samples) == 2
    assert samples[0]["gpu_index"] == 0
    assert samples[0]["power_w"] == pytest.approx(180.5)
    assert samples[0]["temp_c"] == pytest.approx(65)
    assert samples[0]["sm_clock_mhz"] == pytest.approx(1200)
    assert samples[0]["fan_pct"] == pytest.approx(40)
    assert samples[0]["gpu_util_pct"] == pytest.approx(91)


def test_powershell_51_single_sample_object_is_still_a_window():
    # ConvertTo-Json unwraps a one-element array into an object.
    row = {
        "gen_tokens_per_second": 50,
        "samples": {
            "repeat": 1,
            "started_local": "2026/12/10 15:00:00.000",
            "ended_local": "2026/12/10 15:00:02.000",
        },
    }
    annotated = annotate_rows([row], parse_nvidia_smi(_ROWS))
    assert annotated[0]["efficiency"]["samples"] == 3
    assert annotated[0]["efficiency"]["avg_power_w"] == pytest.approx(110)
    assert annotated[0]["efficiency"]["tok_per_watt"] == pytest.approx(round(50 / 110, 4))


def test_resumed_row_keeps_efficiency_when_the_new_log_misses_its_window():
    previous = {
        "model": "old.gguf",
        "prompt_name": "code",
        "mode": "tuned",
        "gen_tokens_per_second": 10,
        "samples": [
            {"started_local": "2020/01/01 00:00:00.000", "ended_local": "2020/01/01 00:00:02.000"}
        ],
        "efficiency": {"samples": 3, "avg_power_w": 80, "tok_per_watt": 0.125, "joules_per_token": 8},
    }
    fresh = _bench_rows()[0]
    annotated = annotate_rows([previous, fresh], parse_nvidia_smi(_ROWS))
    assert annotated[0]["efficiency"]["avg_power_w"] == 80
    assert annotated[1]["efficiency"]["samples"] == 5
    assert empty_efficiency()["samples"] == 0
    assert annotate_rows([{"model": "x", "mode": "stock"}], [])[0]["efficiency"]["avg_power_w"] is None


def test_results_markdown_renders_efficiency_or_a_dash():
    measured = render_summary(
        [
            {
                "model": "smoke",
                "prompt_name": "physics",
                "mode": "stock",
                "status": "ok",
                "gen_tokens_per_second": 71,
                "efficiency": {"avg_power_w": 142, "peak_temp_c": 70, "tok_per_watt": 0.5},
            }
        ],
        patches={"note": "n"},
    )
    assert "| Avg W | Peak °C | Tok/W |" in measured
    assert "142.00" in measured
    assert "70.00" in measured
    assert "0.50" in measured
    data = [line for line in measured.splitlines() if line.startswith("| smoke")][0]
    assert "\u2014" not in data

    missing = render_summary(
        [{"model": "smoke", "prompt_name": "physics", "mode": "stock", "status": "ok"}],
        patches={"note": "n"},
    )
    blank = [line for line in missing.splitlines() if line.startswith("| smoke")][0]
    assert blank.count("\u2014") == 3

    top_level = render_summary(
        [
            {
                "model": "smoke",
                "prompt_name": "physics",
                "mode": "tuned",
                "status": "ok",
                "avg_power_w": 10,
                "peak_temp_c": 70,
                "tok_per_watt": 1.5,
            }
        ],
        patches={"note": "n"},
    )
    assert "10.00" in top_level
    assert "1.50" in top_level


def test_summary_command_records_meta_telemetry(tmp_path: Path):
    csv_path = tmp_path / "gpu-telemetry.csv"
    csv_path.write_text(_ROWS, encoding="utf-8")
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps(_bench_rows()), encoding="utf-8")
    out_path = tmp_path / "rows-out.json"
    meta_path = tmp_path / "telemetry.json"
    assert (
        telemetry_main(
            [
                "summarize",
                "--csv",
                str(csv_path),
                "--rows",
                str(rows_path),
                "--out",
                str(out_path),
                "--meta-out",
                str(meta_path),
                "--csv-label",
                str(csv_path),
            ]
        )
        == 0
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta == {"enabled": True, "csv_path": str(csv_path), "sample_count": 6}
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved[0]["efficiency"]["joules_per_token"] == pytest.approx(2)
    assert cli_main(["telemetry", "summarize", "--disabled", "--rows", str(rows_path), "--out", str(out_path), "--meta-out", str(meta_path)]) == 0
    disabled = json.loads(meta_path.read_text(encoding="utf-8"))
    assert disabled["enabled"] is False
    assert disabled["sample_count"] == 0
    assert telemetry_main(["summarize", "--rows", str(rows_path), "--out", str(out_path)]) == 2

    _text, payload = build_results(
        saved,
        patches={"note": "n"},
        telemetry=meta,
        generated_at="2026-12-10T00:00:00Z",
    )
    assert payload["meta"]["telemetry"] == meta
    assert "Avg W" in _text
    assert "142.00" in _text
    off_text, off_payload = build_results([{"model": "m", "prompt_name": "physics", "mode": "stock"}], patches={})
    assert off_payload["meta"]["telemetry"] == {"enabled": False, "csv_path": None, "sample_count": 0}
    assert "\u2014" in off_text


def test_bench_script_starts_one_nvidia_smi_and_always_closes_it():
    text = (ROOT / "scripts" / "windows" / "bench.ps1").read_text(encoding="ascii")
    assert "-NoTelemetry" in text
    assert "gpu-telemetry.csv" in text
    assert "Start-Process" in text
    assert "-RedirectStandardOutput" in text
    assert "-NoNewWindow" in text
    assert NVIDIA_SMI_QUERY in text
    assert NVIDIA_SMI_FORMAT in text
    assert "-l 1" in text
    assert "started_local" in text
    assert "ended_local" in text
    assert "yyyy'/'MM'/'dd HH':'mm':'ss'.'fff" in text
    assert "tierwiseai.telemetry" in text
    assert "--telemetry" in text
    start = text.index("try { # gpu-telemetry")
    final = text.rindex("} finally { # gpu-telemetry")
    assert start < text.index("Start-Process") < final
    assert "Close-GpuTelemetry $telemetryProc" in text[final:]
    banned = re.compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    assert banned.search(text) is None
    for mode in ("stock", "baseline-moe", "tuned", "repacked"):
        assert mode in text
