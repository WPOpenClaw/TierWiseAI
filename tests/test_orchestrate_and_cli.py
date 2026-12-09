import json
import subprocess
import sys

from tierwiseai.calibrate import measure_file_read_gbps, measure_ram_gbps, parse_gbps
from tierwiseai.orchestrate import (
    parse_server_timings,
    spill_reasons,
    supervise_once,
    throughput_collapsed,
)
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_mock
from tierwiseai.gguf_model import mock_model
from tierwiseai.profile import mock_profile


LOG = """
llama_print_timings: prompt eval time =   120.00 ms /    10 tokens (   12.00 ms per token,    83.33 tokens per second)
llama_print_timings:        eval time =  1000.00 ms /   100 tokens (   10.00 ms per token,   100.00 tokens per second)
"""


def test_server_log_and_spill_signals():
    timings = parse_server_timings(LOG)
    assert timings["prompt_tokens_per_s"] == 83.33
    assert timings["eval_tokens_per_s"] == 100.0
    assert throughput_collapsed(100.0, 40.0)
    assert not throughput_collapsed(100.0, 80.0)
    reasons = spill_reasons(
        [{"id": "ROCm0", "llama_device": "ROCm0", "vram_free_mib": 10, "gtt_used_bytes": 0}]
    )
    assert reasons and "ROCm0" in reasons[0]
    gtt = spill_reasons([{"id": "ROCm1", "gtt_used_bytes": 512 * 1024 * 1024, "vram_free_mib": 8000}])
    assert any("GTT" in reason for reason in gtt)


def test_supervise_dry_run_does_not_start_a_server():
    plan = build_plan(probe_mock(), mock_model(), mock_profile(), calibration=None)
    result = supervise_once(plan, dry_run_flag=True)
    assert result["dry_run"] is True
    assert result["started"] is False
    assert "llama-server" in result["command"]


def test_ram_and_file_calibration_smoke(tmp_path):
    gbps = measure_ram_gbps(seconds=0.05, buf_mib=4)
    assert gbps > 0
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"x" * (2 * 1024 * 1024))
    read_gbps, how = measure_file_read_gbps(blob, mib=2)
    assert read_gbps > 0
    assert how in {"o_direct", "buffered"}
    assert parse_gbps("host to device 24.5 GB/s\n") == 24.5


def test_cli_mock_run_prints_command_and_dry_run(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "tierwiseai", "run", "--mock", "--out-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "llama-server" in proc.stdout
    assert "--fit" in proc.stdout and "off" in proc.stdout
    assert "--split-mode" in proc.stdout and "none" in proc.stdout
    command = (tmp_path / "command.txt").read_text(encoding="utf-8")
    assert command.count(" -ot ") == 1
    assert "--moe-cache-mib" not in command
    assert "--load-mode none" in command
    assert "--device" in proc.stdout
    assert "dry-run" in proc.stdout
    assert "estimate" in proc.stdout.lower() or "cost-model" in proc.stdout
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    orch = json.loads((tmp_path / "orchestration.json").read_text(encoding="utf-8"))
    hardware = json.loads((tmp_path / "hardware.json").read_text(encoding="utf-8"))
    assert plan["estimate"] is True
    assert orch["dry_run"] is True and orch["started"] is False
    assert hardware["mock"] is True
    assert (tmp_path / "command.txt").read_text(encoding="utf-8").startswith("llama-server")


def test_cli_version():
    proc = subprocess.run(
        [sys.executable, "-m", "tierwiseai", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "0.3.0a1" in proc.stdout
    assert "alpha" in proc.stdout
