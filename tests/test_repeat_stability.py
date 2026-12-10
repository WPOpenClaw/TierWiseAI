"""Transient Windows CUDA failure detection and repeat-stability plumbing."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tierwiseai import telemetry
from tierwiseai.windows_bench import (
    build_results,
    classify_transient_failure,
    clean_samples,
    domain_results,
    main as wb_main,
    render_summary,
)

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "windows" / "bench.ps1"
RETRY = ROOT / "scripts" / "windows" / "bench-retry.ps1"
RUN_2156 = ROOT / "benchmarks" / "runs" / "2026-12-10_2156_rtx3060-laptop-6gb" / "RESULTS.json"

PDL_TAIL = "\n".join(
    [
        "0.17.282.510 I cmn          init: llama threadpool init, n_threads = 8",
        "D:\\a\\TierWiseAI\\TierWiseAI\\llama.cpp\\ggml\\src\\ggml-cuda\\ggml-cuda.cu:117: CUDA error",
        "0.17.428.775 E CUDA error: shared object initialization failed",
        "0.17.428.791 E   current device: 0, in function ggml_cuda_kernel_can_use_pdl at ggml-cuda.cu:983",
        "0.17.428.792 E   cudaFuncGetAttributes(&attr, kernel)",
    ]
)
HOST_TAIL = "\n".join(
    [
        "0.03.089.030 E ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 4225048576",
        "0.03.089.039 E ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA_Host buffer of size 4225048576",
        "0.04.071.642 E llama_model_load: error loading model: unable to allocate CUDA_Host buffer",
    ]
)


def test_pdl_init_failure_is_transient():
    assert classify_transient_failure(PDL_TAIL, -1073740791) == "cuda_pdl_init_failed"
    assert classify_transient_failure(PDL_TAIL, "-1073740791") == "cuda_pdl_init_failed"
    assert classify_transient_failure(PDL_TAIL, 3221226505) == "cuda_pdl_init_failed"


def test_shared_object_failure_without_pdl_frame_is_transient():
    text = "E CUDA error: shared object initialization failed"
    assert classify_transient_failure(text, -1073740791) == "cuda_shared_object_init_failed"


def test_cuda_host_pinned_allocation_is_transient():
    assert classify_transient_failure(HOST_TAIL, 1) == "cuda_host_pinned_alloc_failed"
    assert classify_transient_failure("unable to allocate CUDA_Host buffer", None) == "cuda_host_pinned_alloc_failed"


def test_abort_code_needs_a_cuda_error_line():
    assert classify_transient_failure("ggml-cuda.cu:117: CUDA error\nboom", -1073740791) == "cuda_abort_0xC0000409"
    # 0xC0000409 is any ggml_abort. Without a CUDA error it is a real crash.
    assert classify_transient_failure("GGML_ASSERT(n_tokens > 0) failed", -1073740791) is None


@pytest.mark.parametrize(
    "text,code",
    [
        ("CUDA0 buffer: cudaMalloc failed: out of memory", 1),
        ("llama_model_load: error loading model: tensor data is not within file bounds", 1),
        ("error: unknown argument --moe-cache-seed", 1),
        ("", 1),
        ("", None),
    ],
)
def test_non_transient_failures_are_not_retried(text, code):
    assert classify_transient_failure(text, code) is None


def test_clean_exit_and_timeout_are_never_transient():
    assert classify_transient_failure(PDL_TAIL, 0) is None
    assert classify_transient_failure(PDL_TAIL, -1073740791, timed_out=True) is None


def test_real_2156_failures_classify_as_transient():
    doc = json.loads(RUN_2156.read_text(encoding="utf-8"))
    reasons = {}
    for row in doc["rows"]:
        if row["mode"] != "repacked":
            continue
        for sample in row["samples"]:
            if sample.get("exit_code") not in (0, None):
                reasons[row["prompt_name"]] = classify_transient_failure(
                    "\n".join(sample.get("stderr_tail") or []), sample["exit_code"]
                )
    assert reasons == {
        "coding": "cuda_host_pinned_alloc_failed",
        "math": "cuda_pdl_init_failed",
        "writing": "cuda_pdl_init_failed",
    }


def test_parse_log_records_transient_reason(tmp_path):
    log = tmp_path / "combined.txt"
    log.write_text(PDL_TAIL, encoding="utf-8")
    out = tmp_path / "parsed.json"
    assert wb_main(["parse-log", "--log", str(log), "--out", str(out), "--exit-code=-1073740791"]) == 0
    assert json.loads(out.read_text())["transient_failure"] == "cuda_pdl_init_failed"
    assert wb_main(["parse-log", "--log", str(log), "--out", str(out)]) == 0
    # No exit code: the text alone still names the PDL failure.
    assert json.loads(out.read_text())["transient_failure"] == "cuda_pdl_init_failed"
    log.write_text("llama_perf_context_print: eval time = 1 ms", encoding="utf-8")
    assert wb_main(["parse-log", "--log", str(log), "--out", str(out), "--exit-code", "0"]) == 0
    assert json.loads(out.read_text())["transient_failure"] is None


def test_classify_failure_command(tmp_path, capsys):
    log = tmp_path / "err.txt"
    log.write_text(HOST_TAIL, encoding="utf-8")
    assert wb_main(["classify-failure", "--log", str(log), "--exit-code", "1"]) == 0
    assert capsys.readouterr().out.strip() == "cuda_host_pinned_alloc_failed"


def test_clean_samples_keeps_exit_zero_only():
    samples = [{"exit_code": 0}, {"exit_code": -1073740791}, {"exit_code": None}, {"exit_code": "0"}]
    assert clean_samples(samples) == [{"exit_code": 0}, {"exit_code": "0"}]


def _row(**extra):
    row = {
        "model": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "prompt_name": "math",
        "mode": "repacked",
        "status": "ok",
        "wall_s": 45.0,
        "gen_tokens_per_second": 28.0,
        "host_fallback_seen": False,
        "exit_code": 0,
        "samples": [],
    }
    row.update(extra)
    return row


def test_retry_fields_reach_domains_and_markdown():
    row = _row(retry_count=1, retry_reasons=["cuda_pdl_init_failed"], retried_attempts=[{"exit_code": -1073740791}])
    domains = domain_results([row], ["math"])
    assert domains["math"][0]["retry_count"] == 1
    assert domains["math"][0]["retry_reasons"] == ["cuda_pdl_init_failed"]
    text = render_summary([row], patches={"note": ""})
    assert "## Transient CUDA retries" in text
    assert "| Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf | math | repacked | ok | 1 | cuda_pdl_init_failed |" in text
    assert "## Transient CUDA retries" not in render_summary([_row()], patches={"note": ""})


def test_build_results_keeps_retried_attempts():
    row = _row(retry_count=1, retry_reasons=["cuda_host_pinned_alloc_failed"], retried_attempts=[{"exit_code": 1, "attempt": 1}])
    _, payload = build_results([row], patches={"note": ""}, domains="math")
    assert payload["rows"][0]["retried_attempts"] == [{"exit_code": 1, "attempt": 1}]


def test_telemetry_windows_skip_crashed_samples():
    row = {
        "samples": [
            {"exit_code": 0, "started_local": "2026/12/10 21:00:00.000", "ended_local": "2026/12/10 21:00:40.000"},
            {"exit_code": -1073740791, "started_local": "2026/12/10 21:00:41.000", "ended_local": "2026/12/10 21:01:30.000"},
        ]
    }
    assert telemetry._row_windows(row) == [("2026/12/10 21:00:00.000", "2026/12/10 21:00:40.000")]
    crashed_only = {"samples": [row["samples"][1]]}
    assert telemetry._row_windows(crashed_only) == [("2026/12/10 21:00:41.000", "2026/12/10 21:01:30.000")]


def test_bench_ps1_wires_settle_and_retry():
    text = BENCH.read_text(encoding="ascii")
    for flag in ("-RepeatDelaySec", "-LightRepeatDelaySec", "-TransientRetries", "-RetryBackoffSec", "-AutoLearn", "-PolicyPath", "-LearnWorkload"):
        assert f'"{flag}"' in text, flag
    assert "$RepeatDelaySec = 5" in text
    assert "$LightRepeatDelaySec = 0" in text
    assert "$TransientRetries = 1" in text
    assert "$RetryBackoffSec = 10" in text
    assert '. (Join-Path $PSScriptRoot "bench-retry.ps1")' in text
    # Every timed llama call goes through the retry wrapper; heatmap capture does not time rows.
    assert text.count("Invoke-LlamaWithRetry -Argv") == 4
    assert text.count("Wait-RepeatSettle $RepeatDelaySec") == 3
    assert "Wait-RepeatSettle $LightRepeatDelaySec" in text
    assert text.count("retry_count") >= 3
    assert "learn ingest $jsonPath --policy-path $PolicyPath" in text
    # The old inline LLAMA_GPU_NO_HOST_FALLBACK blocks moved into the wrapper.
    assert "$env:LLAMA_GPU_NO_HOST_FALLBACK" not in text


def test_retry_helpers_stay_powershell_51():
    banned = re.compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    for path in (BENCH, RETRY, ROOT / "scripts" / "windows" / "test-bench-retry.ps1"):
        text = path.read_text(encoding="ascii")
        assert banned.search(text) is None, path.name


def test_powershell_retry_helpers():
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("pwsh is not on PATH")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(ROOT / "scripts" / "windows" / "test-bench-retry.ps1")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "bench-retry tests passed" in proc.stdout
