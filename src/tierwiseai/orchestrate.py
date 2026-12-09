"""Supervise one llama-server process.

Concurrent clients share that process through its parallel slots and the
OpenAI-compatible API. This module does not start a server per client.

Dry-run is the path the test suite exercises. A real launch needs a
CUDA+HIP llama-server and is untested here.
"""

from __future__ import annotations

import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable

_EVAL = re.compile(
    r"(prompt eval|eval) time =\s+[\d.]+\s+ms\s+/\s+(\d+)\s+tokens\s+"
    r"\(\s*[\d.]+\s+ms per token,\s*([\d.]+)\s+tokens per second\)"
)


def dry_run(plan: dict) -> dict:
    return {
        "schema": "tierwiseai.orchestration.v1",
        "dry_run": True,
        "started": False,
        "command": plan.get("command"),
        "argv": plan.get("argv"),
        "env": plan.get("env") or {},
        "health": {"status": "dry-run", "healthy": True, "checked": False},
        "parallel_slots": plan.get("parallel"),
        "openai_base_url": plan.get("openai_base_url"),
        "note": (
            "Dry run. llama-server was not started. "
            "Live launch, health, and spill restart are untested on real GPUs."
        ),
        "spill_policy": (
            "If free VRAM on a used GPU drops below its margin, or AMD GTT used "
            "exceeds 256 MiB, demote the coldest expert layer on that device to CPU "
            "and restart the server when it is idle."
        ),
    }


def spill_reasons(samples: list[dict], margin_mib: int = 256, gtt_bytes: int = 256 * 1024 * 1024) -> list[str]:
    reasons = []
    for sample in samples:
        name = sample.get("id") or sample.get("llama_device") or "gpu"
        free = sample.get("vram_free_mib")
        if free is not None and free < margin_mib:
            reasons.append(f"{name}: free VRAM {free} MiB is below {margin_mib} MiB")
        gtt = sample.get("gtt_used_bytes") or 0
        if gtt > gtt_bytes:
            reasons.append(f"{name}: GTT used {gtt} bytes, which means weights spilled into host memory")
    return reasons


def throughput_collapsed(previous: float | None, current: float | None, ratio: float = 0.5) -> bool:
    if previous is None or current is None or previous <= 0:
        return False
    return current < previous * ratio


FALLBACK_MARK = "GGML_GPU_HOST_FALLBACK"


def host_fallback_detected(log: str) -> bool:
    """True when the patched llama.cpp build reports a host or GTT allocation."""
    return FALLBACK_MARK in log


def reseed_body(path: str) -> dict:
    return {"path": path}


def parse_server_timings(log: str) -> dict:
    found = {}
    for kind, _tokens, rate in _EVAL.findall(log):
        key = "prompt_tokens_per_s" if kind.startswith("prompt") else "eval_tokens_per_s"
        found[key] = float(rate)
    return found


def check_health(base_url: str, timeout: float = 2.0) -> tuple[bool, str]:
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            return 200 <= resp.status < 300, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def launch(plan: dict, popen: Callable | None = None):
    """Start llama-server. Tests pass a fake ``popen``."""
    opener = popen or subprocess.Popen
    return opener(plan["argv"], env={**_base_env(), **(plan.get("env") or {})})


def _base_env() -> dict:
    import os

    return dict(os.environ)


def supervise_once(plan: dict, *, dry_run_flag: bool = True, samples: list[dict] | None = None) -> dict:
    """One supervision step.

    Dry-run returns the plan's command and does not spawn a process. A live
    step with ``samples`` reports spill reasons and a demoted plan, still
    without hiding that the new plan is untested.
    """
    if dry_run_flag:
        return dry_run(plan)
    reasons = spill_reasons(samples or [])
    result = dry_run(plan)
    result["dry_run"] = False
    result["started"] = False
    result["spill_reasons"] = reasons
    result["note"] = (
        "supervise_once did not launch llama-server. "
        "Pass the process handle from launch() in a deployment that has the binary."
    )
    if reasons:
        from tierwiseai.planner import demote_coldest

        device = (samples or [{}])[0].get("llama_device") or (samples or [{}])[0].get("id")
        if device:
            result["demoted_plan"] = demote_coldest(plan, device)
            result["disposition"] = "restart"
    return result


def wait_until(deadline_s: float, pause_s: float = 0.2) -> None:
    """Test hook. Real supervisors can poll; unit tests should not need this."""
    time.sleep(min(pause_s, max(0.0, deadline_s)))
