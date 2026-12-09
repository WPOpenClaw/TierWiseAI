"""Optional short calibration. Measurements override published peaks.

Mock mode returns a fixture and does not time anything. Live RAM and NVMe
probes are real but small. Host-to-device copies are recorded only when
``nvbandwidth`` or ``rocm-bandwidth-test`` is on PATH and its output contains
a GB/s figure this parser recognizes. Otherwise that quantity is left unset.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

SCHEMA = "tierwiseai.calibration.v1"
_GBPS = re.compile(r"([\d.]+)\s*GB/s", re.IGNORECASE)


def mock_calibration(hardware: dict) -> dict:
    return {
        "schema": SCHEMA,
        "source": "mock",
        "mock": True,
        "measured": False,
        "fingerprint": hardware.get("fingerprint"),
        "ram_triad_gbps": 120.0,
        "host_to_device_gbps": {
            gpu["pci_id"]: 24.0 for gpu in hardware.get("gpus", []) if gpu.get("pci_id")
        },
        "nvme_read_gbps": 7.0,
        "hop_us": None,
        "notes": [
            "Mock calibration fixture, not a measurement. "
            "ram_triad_gbps replaces published DRAM peak times efficiency. "
            "host_to_device_gbps replaces the PCIe effective bandwidth used for "
            "the copy-versus-execute comparison and for the CPU-share suggestion. "
            "It does not replace VRAM bandwidth."
        ],
    }


def measure_ram_gbps(seconds: float = 2.0, buf_mib: int = 256) -> float:
    """STREAM-style triad. The return value is already an achieved GB/s."""
    import numpy as np

    n = max(1, buf_mib * (1024**2) // 8)
    a = np.ones(n, dtype=np.float64)
    b = np.ones(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    scalar = np.float64(1.1)
    start = time.perf_counter()
    iters = 0
    while True:
        c[:] = a + scalar * b
        iters += 1
        if time.perf_counter() - start >= seconds:
            break
    dt = max(time.perf_counter() - start, 1e-9)
    # Each triad reads a and b and writes c.
    return (iters * 3 * n * 8) / dt / 1e9


def measure_file_read_gbps(path: str | Path, mib: int = 64) -> tuple[float, str]:
    """Sequential read. Uses O_DIRECT when the platform accepts it."""
    src = Path(path)
    size = min(src.stat().st_size, mib * 1024 * 1024)
    if size <= 0:
        raise OSError(f"{src} is empty")
    def _read(direct: bool) -> tuple[int, float]:
        flags = os.O_RDONLY | (os.O_DIRECT if direct and hasattr(os, "O_DIRECT") else 0)
        fd = os.open(src, flags)
        try:
            start = time.perf_counter()
            remaining = size
            while remaining:
                # O_DIRECT wants aligned sizes. A misaligned Python buffer raises EINVAL.
                chunk = os.read(fd, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                remaining -= len(chunk)
            return size - remaining, max(time.perf_counter() - start, 1e-9)
        finally:
            os.close(fd)

    direct = False
    try:
        if hasattr(os, "O_DIRECT"):
            read, dt = _read(True)
            direct = True
        else:
            read, dt = _read(False)
    except OSError:
        read, dt = _read(False)
        direct = False
    return read / dt / 1e9, "o_direct" if direct else "buffered"


def probe_copy_tools() -> dict[str, str | None]:
    """Record tool output only. Parsing is deliberately narrow."""
    found = {}
    for tool in ("nvbandwidth", "rocm-bandwidth-test"):
        path = shutil.which(tool)
        found[tool] = path
    return found


def parse_gbps(text: str) -> float | None:
    values = [float(m.group(1)) for m in _GBPS.finditer(text)]
    if not values:
        return None
    return max(values)


def calibrate_live(
    hardware: dict,
    *,
    seconds: float = 3.0,
    nvme_file: str | None = None,
    run=None,
) -> dict:
    notes = [
        "Live calibration. VRAM bandwidth is not measured here; published VRAM peaks still apply."
    ]
    ram = None
    try:
        ram = measure_ram_gbps(seconds=min(seconds, 5.0), buf_mib=128)
    except Exception as exc:
        notes.append(f"RAM triad failed: {exc}")
    nvme = None
    if nvme_file:
        try:
            nvme, how = measure_file_read_gbps(nvme_file)
            notes.append(f"NVMe read used {how} I/O on {nvme_file}.")
        except OSError as exc:
            notes.append(f"NVMe read skipped: {exc}")
    else:
        notes.append("NVMe read skipped: pass --nvme-file to time a sequential read.")

    h2d: dict[str, float] = {}
    runner = run or _run
    tools = probe_copy_tools()
    if tools.get("nvbandwidth"):
        code, out, err = runner(["nvbandwidth", "-t", "host_to_device_memcpy_ce"])
        value = parse_gbps(out + "\n" + err)
        if code == 0 and value:
            for gpu in hardware.get("gpus", []):
                if gpu.get("vendor") == "nvidia" and gpu.get("pci_id"):
                    h2d[gpu["pci_id"]] = value
                    break
            notes.append(
                "nvbandwidth host_to_device figure was applied to the first NVIDIA GPU. "
                "Confirm the tool's own table before trusting it."
            )
        else:
            notes.append("nvbandwidth ran but no GB/s figure was parsed. Host-to-device was left unset.")
    else:
        notes.append("nvbandwidth is not on PATH. CUDA host-to-device bandwidth was not measured.")
    if not tools.get("rocm-bandwidth-test"):
        notes.append("rocm-bandwidth-test is not on PATH. ROCm copy bandwidth was not measured.")
    else:
        notes.append(
            "rocm-bandwidth-test is installed. This alpha does not pick a cell out of its matrix; "
            "ROCm copy bandwidth stays on the published PCIe estimate."
        )
    return {
        "schema": SCHEMA,
        "source": "live",
        "mock": False,
        "measured": ram is not None or nvme is not None or bool(h2d),
        "fingerprint": hardware.get("fingerprint"),
        "ram_triad_gbps": ram,
        "host_to_device_gbps": h2d,
        "nvme_read_gbps": nvme,
        "hop_us": None,
        "notes": notes,
    }


def _run(argv: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


# Empirical llama.cpp flag sweep. The bandwidth helpers above are a different
# measurement. This one times short generations and remembers the winner.
FLAG_SWEEP_SCHEMA = "tierwiseai.flag-sweep.v1"
FLAG_PROFILE_SCHEMA = "tierwiseai.flag-profile.v1"
FLAG_STORE_SCHEMA = "tierwiseai.flag-profiles.v1"

# Used when --dry-run has no --help text yet. Live runs replace this with the
# binary's own --help so unsupported flags are dropped before they are executed.
ASSUMED_RUNNER_HELP = "\n".join(
    [
        "usage: llama-completion",
        "--fit",
        "-ot",
        "--override-tensor",
        "--load-mode",
        "--n-cpu-moe",
        "--moe-cache-mib",
        "--moe-cache-cpu-share",
        "--no-conversation",
        "--single-turn",
        "--ctx-size",
        "-c",
        "-n",
        "-p",
        "-f",
        "-ngl",
        "--cache-type-k",
        "--cache-type-v",
        "--device",
        "--split-mode",
        "--main-gpu",
        "--lazy-mode",
    ]
)

_BENCH_PP = re.compile(r"(?:\|\s*)?pp\d+\s*(?:\|\s*|:\s*)([\d.]+)", re.IGNORECASE)
_BENCH_TG = re.compile(r"(?:\|\s*)?tg\d+\s*(?:\|\s*|:\s*)([\d.]+)", re.IGNORECASE)


def default_profile_store() -> Path:
    """Where measured flag winners are kept.

    ``TIERWISE_PROFILE_STORE`` overrides the path. Otherwise the file is
    ``~/.tierwiseai/profiles.json``.
    """
    override = os.environ.get("TIERWISE_PROFILE_STORE")
    if override:
        return Path(override)
    return Path.home() / ".tierwiseai" / "profiles.json"


def model_label(model) -> str:
    """File name when the model came from a GGUF, otherwise the architecture."""
    path = getattr(model, "path", None)
    if path:
        return Path(str(path)).name
    return str(getattr(model, "architecture", None) or "model")


def profile_key(hardware: dict, model, ctx_size: int) -> dict:
    return {
        "hardware_fingerprint": (hardware or {}).get("fingerprint"),
        "model_name": model_label(model),
        "model_bytes": int(getattr(model, "total_bytes", 0) or 0),
        "ctx_size": int(ctx_size),
    }


def _same_profile_key(entry: dict, key: dict) -> bool:
    try:
        return (
            entry.get("hardware_fingerprint") == key.get("hardware_fingerprint")
            and entry.get("model_name") == key.get("model_name")
            and int(entry.get("model_bytes")) == int(key.get("model_bytes"))
            and int(entry.get("ctx_size")) == int(key.get("ctx_size"))
        )
    except (TypeError, ValueError):
        return False


def empty_profile_store() -> dict:
    return {"schema": FLAG_STORE_SCHEMA, "profiles": []}


def load_profile_store(path: str | Path) -> dict:
    from tierwiseai.io_util import load_json

    src = Path(path)
    if not src.is_file():
        return empty_profile_store()
    data = load_json(src)
    if not isinstance(data, dict):
        from tierwiseai.errors import UserFacingError

        raise UserFacingError(f"profile store is not a JSON object: {src}")
    profiles = data.get("profiles")
    if profiles is None:
        profiles = []
    if not isinstance(profiles, list):
        from tierwiseai.errors import UserFacingError

        raise UserFacingError(f"profile store 'profiles' is not a list: {src}")
    return {"schema": data.get("schema") or FLAG_STORE_SCHEMA, "profiles": profiles}


def save_profile_store(path: str | Path, store: dict) -> None:
    from tierwiseai.io_util import dump_json

    dump_json(path, store)


def upsert_profile(store: dict, entry: dict) -> dict:
    kept = [old for old in (store.get("profiles") or []) if not _same_profile_key(old, entry)]
    kept.append(entry)
    store["schema"] = FLAG_STORE_SCHEMA
    store["profiles"] = kept
    return store


def lookup_profile(store: dict, key: dict) -> dict | None:
    found = None
    for entry in store.get("profiles") or []:
        if isinstance(entry, dict) and _same_profile_key(entry, key):
            found = entry
    return found


def _runner_kind(runner: str) -> str:
    name = Path(str(runner)).name.lower()
    if name.endswith(".exe"):
        name = name[: -len(".exe")]
    if name == "llama-bench":
        return "bench"
    return "completion"


def _without_option(argv: list[str], flag: str) -> list[str]:
    out: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == flag:
            index += 2 if index + 1 < len(argv) else 1
            continue
        out.append(argv[index])
        index += 1
    return out


def _replace_option(argv: list[str], flag: str, value: str) -> list[str]:
    out = _without_option(argv, flag)
    return out + [flag, value]


def _option_value(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    index = argv.index(flag)
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def _server_variant(
    base_argv: list[str],
    *,
    load_mode: str | None,
    kv_type: str | None,
    moe_mib: int | None,
) -> list[str]:
    argv = list(base_argv)
    argv = _without_option(argv, "--load-mode")
    argv = _without_option(argv, "--moe-cache-mib")
    argv = _without_option(argv, "--moe-cache-cpu-share")
    if kv_type:
        argv = _replace_option(argv, "--cache-type-k", kv_type)
        argv = _replace_option(argv, "--cache-type-v", kv_type)
    if load_mode:
        argv = argv + ["--load-mode", load_mode]
    if moe_mib:
        argv = argv + ["--moe-cache-mib", str(int(moe_mib))]
    return argv


def _flags_of(argv: list[str], *, kind: str, n_cpu_moe: int | None = None) -> dict:
    moe = _option_value(argv, "--moe-cache-mib")
    n_cpu = n_cpu_moe
    if n_cpu is None and _option_value(argv, "--n-cpu-moe") is not None:
        try:
            n_cpu = int(_option_value(argv, "--n-cpu-moe") or 0)
        except ValueError:
            n_cpu = None
    return {
        "kind": kind,
        "load_mode": _option_value(argv, "--load-mode"),
        "kv_type": _option_value(argv, "--cache-type-k") or _option_value(argv, "--cache-type-v"),
        "moe_cache_mib": int(moe) if moe and moe.isdigit() else None,
        "n_cpu_moe": n_cpu,
        "ot": _option_value(argv, "-ot") or _option_value(argv, "--override-tensor"),
    }


def _kv_pair_fits(plan: dict, model, ctx_size: int) -> tuple[bool, int, int]:
    """True when both f16 and q8_0 KV fit beside the planned experts."""
    from tierwiseai.gguf_model import kv_bytes

    f16 = int(kv_bytes(model, ctx_size, "f16") or 0)
    q8 = int(kv_bytes(model, ctx_size, "q8_0") or 0)
    if f16 <= 0 or q8 <= 0:
        return False, f16, q8
    if plan.get("kv_type") == "f16":
        return True, f16, q8
    front = next((dev for dev in plan.get("devices") or [] if dev.get("role") == "frontend"), None)
    if front is None:
        return False, f16, q8
    leftover = int(front.get("budget_bytes_after_placement") or 0)
    return max(0, f16 - q8) <= leftover, f16, q8


def _moe_cache_mib(plan: dict, *, test_moe_cache: bool) -> int | None:
    from tierwiseai.units import MIB

    leftover = int((plan.get("cache") or {}).get("leftover_vram_bytes") or 0)
    leftover_mib = leftover // MIB
    suggested = int((plan.get("cache") or {}).get("suggested_mib") or 0)
    if leftover_mib >= 1024:
        mib = suggested if suggested >= 1024 else 1024
        return max(1, min(mib, leftover_mib))
    if not test_moe_cache:
        return None
    mib = suggested if suggested > 0 else 256
    if leftover_mib and mib > leftover_mib:
        mib = leftover_mib
    return mib if mib > 0 else None


def _as_runner_argv(
    server_argv: list[str],
    runner: str,
    *,
    help_text: str,
    n_predict: int,
    prompt: str,
) -> tuple[list[str], list[str]]:
    from tierwiseai.windows_bench import filter_argv_for_binary, noninteractive_flags, tuned_argv

    if _runner_kind(runner) == "bench":
        keep = {
            "-m",
            "-ot",
            "--override-tensor",
            "--fit",
            "-ngl",
            "--load-mode",
            "--moe-cache-mib",
            "--moe-cache-cpu-share",
            "--n-cpu-moe",
            "--cache-type-k",
            "--cache-type-v",
            "--ctx-size",
            "-c",
            "--device",
            "--split-mode",
            "--main-gpu",
            "--lazy-mode",
        }
        argv = [runner]
        index = 1
        while index < len(server_argv):
            token = server_argv[index]
            if token in keep and index + 1 < len(server_argv):
                argv += [token, server_argv[index + 1]]
                index += 2
                continue
            index += 1
        argv += ["-p", str(int(n_predict)), "-n", str(int(n_predict))]
        if help_text:
            argv, dropped = filter_argv_for_binary(argv, help_text)
        else:
            dropped = []
        return argv, dropped

    argv, dropped = tuned_argv(
        server_argv,
        runner,
        prompt=prompt,
        n_predict=n_predict,
        help_text=help_text,
    )
    if help_text:
        for flag in noninteractive_flags(help_text):
            if flag not in argv:
                argv.append(flag)
    return argv, dropped


def build_candidates(
    hardware: dict,
    model,
    *,
    runner: str = "llama-completion",
    ctx_size: int = 2048,
    n_predict: int = 128,
    prompt: str = "The capital of France is",
    include_load_none: bool = False,
    test_moe_cache: bool = False,
    help_text: str | None = None,
    profile=None,
) -> list[dict]:
    """Compact flag matrix for one hardware and model pair.

    The tuned rows share one comma-separated ``-ot``. ``--load-mode none`` is
    included only when RAM headroom allows, or when ``include_load_none`` is set,
    and never when the plan needs ``--lazy-mode on``. KV q8 and f16 are both
    included only when both fit. The MoE cache row needs 1024 MiB of leftover
    VRAM, unless ``test_moe_cache`` forces a probe. ``baseline-n-cpu-moe`` is
    single-GPU only.
    """
    from tierwiseai.planner import build_plan, load_none_headroom
    from tierwiseai.profile import empty_profile
    from tierwiseai.windows_bench import (
        baseline_moe_argv,
        cpu_moe_n,
        noninteractive_flags,
        vram_budget_bytes,
    )

    assumed = help_text is None
    help_text = ASSUMED_RUNNER_HELP if help_text is None else help_text
    routing = profile if profile is not None else empty_profile()
    plan = build_plan(
        hardware,
        model,
        routing,
        calibration=None,
        n_ctx=int(ctx_size),
        n_parallel=1,
        kv_type="auto",
        load_mode="mmap",
        llama_server=runner,
    )
    notes_common: list[str] = []
    if assumed:
        notes_common.append(
            "Runner --help was not supplied. Candidate flags assume a recent llama-completion."
        )
    headroom, headroom_reason = load_none_headroom(hardware, int(model.total_bytes))
    lazy_on = plan.get("lazy_mode") == "on"
    if lazy_on:
        notes_common.append("--lazy-mode on is required, so --load-mode none is not a candidate.")
    elif not headroom and not include_load_none:
        notes_common.append("tuned-load-none omitted: " + headroom_reason)

    both_kv, _f16, _q8 = _kv_pair_fits(plan, model, int(ctx_size))
    cache_mib = _moe_cache_mib(plan, test_moe_cache=test_moe_cache)
    base_kv = plan.get("kv_type") or "q8_0"
    mmap_server = _server_variant(list(plan["argv"]), load_mode="mmap", kv_type=base_kv, moe_mib=None)

    specs: list[tuple[str, list[str], str, int | None, list[str]]] = []

    def add(name: str, server_argv: list[str], kind: str, n_cpu: int | None, notes: list[str]) -> None:
        specs.append((name, server_argv, kind, n_cpu, notes))

    add(
        "tuned-mmap",
        mmap_server,
        "tuned",
        None,
        ["Single -ot list, no MoE cache, --load-mode mmap."] + notes_common,
    )
    if not lazy_on and (headroom or include_load_none):
        why = headroom_reason if headroom else "Included because --include-load-none was set."
        if not headroom:
            why += " RAM headroom does not meet the auto gate."
        add(
            "tuned-load-none",
            _server_variant(mmap_server, load_mode="none", kv_type=base_kv, moe_mib=None),
            "tuned",
            None,
            [why, "Same -ot list as tuned-mmap, with --load-mode none."],
        )

    if both_kv:
        for kv_name, kv_type in (("tuned-kv-q8", "q8_0"), ("tuned-kv-f16", "f16")):
            add(
                kv_name,
                _server_variant(mmap_server, load_mode="mmap", kv_type=kv_type, moe_mib=None),
                "tuned",
                None,
                [f"Both KV types fit. This row uses {kv_type}."] + notes_common,
            )
    if cache_mib:
        why = (
            "Leftover VRAM is at least 1024 MiB."
            if int((plan.get("cache") or {}).get("leftover_vram_bytes") or 0) >= 1024 * 1024 * 1024
            else "Included because --test-moe-cache was set."
        )
        add(
            "tuned-moe-cache",
            _server_variant(mmap_server, load_mode="mmap", kv_type=base_kv, moe_mib=cache_mib),
            "tuned",
            None,
            [why, f"--moe-cache-mib {cache_mib} on the mmap -ot plan."],
        )

    gpus = hardware.get("gpus") or []
    if len(gpus) == 1:
        model_info = plan.get("model") or {}
        n_cpu = cpu_moe_n(
            list(plan.get("layers") or []),
            dense_bytes=int(model_info.get("dense_bytes") or 0),
            kv_bytes=int(plan.get("kv_bytes") or 0),
            vram_bytes=vram_budget_bytes(hardware),
        )
        model_path = _option_value(list(plan["argv"]), "-m") or (getattr(model, "path", None) or "model.gguf")
        baseline, method = baseline_moe_argv(
            runner,
            str(model_path),
            prompt=None if _runner_kind(runner) == "bench" else prompt,
            n_predict=n_predict,
            n_ctx=int(ctx_size),
            help_text=help_text,
            n_cpu_moe=n_cpu,
        )
        if _runner_kind(runner) == "bench":
            # baseline_moe_argv adds -p <text> only when prompt is set. llama-bench
            # wants -p <prompt tokens>. Append the numeric pair if it is missing.
            if "-p" not in baseline:
                baseline += ["-p", str(int(n_predict))]
            if "-n" not in baseline:
                baseline += ["-n", str(int(n_predict))]
        else:
            for flag in noninteractive_flags(help_text):
                if flag not in baseline:
                    baseline.append(flag)
        name = "baseline-n-cpu-moe" if method == "n-cpu-moe" else "baseline-ot"
        add(
            name,
            baseline,
            "baseline",
            n_cpu if method == "n-cpu-moe" else None,
            [
                "Single-GPU community default: -ngl 99 --fit off"
                + (f" --n-cpu-moe {n_cpu}." if method == "n-cpu-moe" else " with an -ot expert fallback."),
            ],
        )

    candidates = []
    for name, server_argv, kind, n_cpu, notes in specs:
        if kind == "baseline":
            argv = list(server_argv)
            dropped: list[str] = []
        else:
            argv, dropped = _as_runner_argv(
                server_argv,
                runner,
                help_text=help_text,
                n_predict=n_predict,
                prompt=prompt,
            )
        if name == "tuned-load-none" and "--load-mode" not in argv:
            continue
        if name == "tuned-moe-cache" and "--moe-cache-mib" not in argv:
            continue
        if name == "baseline-n-cpu-moe" and "--n-cpu-moe" not in argv:
            continue
        # flags describe the measured command. `tierwise plan` replays them on llama-server.
        flags = _flags_of(argv, kind=kind, n_cpu_moe=n_cpu)
        candidates.append(
            {
                "name": name,
                "kind": kind,
                "argv": argv,
                "flags": flags,
                "dropped": dropped,
                "notes": notes,
            }
        )
    return candidates


def parse_runner_metrics(text: str) -> dict:
    """Prompt and generation tok/s from llama-completion logs or llama-bench tables."""
    from tierwiseai.windows_bench import parse_llama_timings

    timings = parse_llama_timings(text or "")
    prompt = timings.get("prompt_tokens_per_second")
    gen = timings.get("gen_tokens_per_second")
    if prompt is None:
        found = _BENCH_PP.findall(text or "")
        if found:
            prompt = float(found[-1])
    if gen is None:
        found = _BENCH_TG.findall(text or "")
        if found:
            gen = float(found[-1])
    if prompt is None or gen is None:
        extra_prompt, extra_gen = _avg_ts_from_json(text or "")
        if prompt is None:
            prompt = extra_prompt
        if gen is None:
            gen = extra_gen
    return {
        "prompt_tokens_per_second": prompt,
        "gen_tokens_per_second": gen,
        "host_fallback_seen": bool(timings.get("host_fallback_seen")),
    }


def _avg_ts_from_json(text: str) -> tuple[float | None, float | None]:
    import json

    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None, None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, None
    rows = payload if isinstance(payload, list) else payload.get("rows") or payload.get("results") or []
    if isinstance(rows, dict):
        rows = [rows]
    prompt = None
    gen = None
    for row in rows:
        if not isinstance(row, dict) or "avg_ts" not in row:
            continue
        n_gen = int(row.get("n_gen") or 0)
        n_prompt = int(row.get("n_prompt") or 0)
        if n_gen > 0 and gen is None:
            gen = float(row["avg_ts"])
        elif n_prompt > 0 and prompt is None:
            prompt = float(row["avg_ts"])
    return prompt, gen


def _decode_pipe(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _invoke_runner(run, argv: list[str], timeout: float) -> tuple[int, str, str, float | None, bool]:
    """Run one candidate. ``run`` returns ``(code, stdout, stderr)`` or a 4-tuple with wall seconds."""
    start = time.perf_counter()
    try:
        result = run(list(argv), timeout)
    except subprocess.TimeoutExpired as exc:
        return 124, _decode_pipe(exc.stdout), _decode_pipe(exc.stderr), time.perf_counter() - start, True
    except OSError as exc:
        return 127, "", str(exc), time.perf_counter() - start, False
    wall = time.perf_counter() - start
    if isinstance(result, dict):
        return (
            int(result.get("exit_code", result.get("code", 1))),
            _decode_pipe(result.get("stdout")),
            _decode_pipe(result.get("stderr")),
            result.get("wall_s", wall),
            bool(result.get("timed_out")),
        )
    if len(result) >= 4:
        code, out, err, reported_wall = result[:4]
        return int(code), _decode_pipe(out), _decode_pipe(err), reported_wall, False
    code, out, err = result[:3]
    return int(code), _decode_pipe(out), _decode_pipe(err), wall, False


def _metric_ok(metrics: dict, optimize: str) -> bool:
    if optimize == "wall":
        return True
    if optimize == "prompt":
        return metrics.get("prompt_tokens_per_second") is not None
    return metrics.get("gen_tokens_per_second") is not None


def execute_candidate(candidate: dict, *, timeout_sec: float, optimize: str, run) -> dict:
    code, out, err, wall, timed_out = _invoke_runner(run, candidate["argv"], timeout_sec)
    metrics = parse_runner_metrics(out + "\n" + err)
    valid = code == 0 and not timed_out and _metric_ok(metrics, optimize) and wall is not None
    row = {
        "name": candidate["name"],
        "kind": candidate.get("kind"),
        "argv": list(candidate["argv"]),
        "flags": dict(candidate.get("flags") or {}),
        "notes": list(candidate.get("notes") or []),
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": None if wall is None else round(float(wall), 4),
        "metrics": metrics,
        "valid": valid,
        "duplicate_of": None,
    }
    if not valid:
        tail = (err or out).strip()
        row["error_tail"] = tail[-400:] if tail else None
    return row


def select_winner(rows: list[dict], optimize: str = "gen") -> dict | None:
    """Highest gen or prompt tok/s, or the lowest wall time. Ties keep the earlier row."""
    best = None
    best_score = None
    for row in rows:
        if not row.get("valid"):
            continue
        metrics = row.get("metrics") or {}
        if optimize == "wall":
            if row.get("wall_s") is None:
                continue
            score = -float(row["wall_s"])
        elif optimize == "prompt":
            value = metrics.get("prompt_tokens_per_second")
            if value is None:
                continue
            score = float(value)
        else:
            value = metrics.get("gen_tokens_per_second")
            if value is None:
                continue
            score = float(value)
        if best is None or score > best_score:
            best = row
            best_score = score
    return best


def _default_subprocess(argv: list[str], timeout: float):
    proc = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _read_runner_help(runner: str, run, timeout: float) -> str:
    try:
        code, out, err, _wall, timed_out = _invoke_runner(run, [runner, "--help"], min(float(timeout), 60.0))
    except (OSError, subprocess.SubprocessError) as exc:
        return f"help-failed: {exc}"
    if timed_out:
        return out + "\n" + err
    return out + "\n" + err if (out or err) else ""


def calibrate_flags(
    hardware: dict,
    model,
    *,
    runner: str = "llama-completion",
    ctx_size: int = 2048,
    n_predict: int = 128,
    timeout_sec: float = 600,
    out: str | Path | None = None,
    dry_run: bool = False,
    include_load_none: bool = False,
    test_moe_cache: bool = False,
    optimize: str = "gen",
    help_text: str | None = None,
    prompt: str = "The capital of France is",
    run=None,
    profile=None,
) -> dict:
    """Build the candidate matrix, optionally run it, and store the winner.

    ``run`` is a test hook: ``run(argv, timeout) -> (code, stdout, stderr)``.
    Stdin is closed on the real subprocess path. A timeout is an invalid row,
    not a winner.
    """
    if optimize not in {"gen", "prompt", "wall"}:
        from tierwiseai.errors import UserFacingError

        raise UserFacingError("--optimize must be gen, prompt, or wall")
    runner_run = run or _default_subprocess
    help_note = None
    if help_text is None and not dry_run:
        help_text = _read_runner_help(runner, runner_run, timeout_sec)
        help_note = "Flags were filtered with the runner's --help text."
    candidates = build_candidates(
        hardware,
        model,
        runner=runner,
        ctx_size=ctx_size,
        n_predict=n_predict,
        prompt=prompt,
        include_load_none=include_load_none,
        test_moe_cache=test_moe_cache,
        help_text=help_text,
        profile=profile,
    )
    key = profile_key(hardware, model, ctx_size)
    payload = {
        "schema": FLAG_SWEEP_SCHEMA,
        "dry_run": bool(dry_run),
        "optimize": optimize,
        "runner": runner,
        "ctx_size": int(ctx_size),
        "n_predict": int(n_predict),
        "timeout_sec": timeout_sec,
        "key": key,
        "candidates": [
            {
                "name": row["name"],
                "kind": row["kind"],
                "argv": row["argv"],
                "flags": row["flags"],
                "notes": row["notes"],
            }
            for row in candidates
        ],
        "winner": None,
        "profile_path": None,
        "notes": [help_note] if help_note else [],
    }
    if dry_run:
        return payload

    results = []
    seen: dict[tuple[str, ...], dict] = {}
    for candidate in candidates:
        signature = tuple(candidate["argv"])
        previous = seen.get(signature)
        if previous is not None:
            row = dict(previous)
            row["name"] = candidate["name"]
            row["flags"] = dict(candidate.get("flags") or {})
            row["notes"] = list(candidate.get("notes") or [])
            row["duplicate_of"] = previous["name"]
            results.append(row)
            continue
        row = execute_candidate(candidate, timeout_sec=timeout_sec, optimize=optimize, run=runner_run)
        seen[signature] = row
        results.append(row)
    payload["results"] = results
    winner = select_winner(results, optimize)
    if winner is None:
        payload["notes"].append("No candidate exited 0 with the requested metric. Nothing was stored.")
        return payload
    payload["winner"] = winner["name"]
    from datetime import datetime, timezone

    entry = {
        "schema": FLAG_PROFILE_SCHEMA,
        **key,
        "winner": winner["name"],
        "optimize": optimize,
        "runner": runner,
        "flags": winner.get("flags") or {},
        "argv": winner.get("argv") or [],
        "metrics": winner.get("metrics") or {},
        "wall_s": winner.get("wall_s"),
        "exit_code": winner.get("exit_code"),
        "candidates": [
            {
                "name": row["name"],
                "argv": row["argv"],
                "flags": row.get("flags"),
                "exit_code": row.get("exit_code"),
                "timed_out": row.get("timed_out"),
                "wall_s": row.get("wall_s"),
                "metrics": row.get("metrics"),
                "valid": row.get("valid"),
                "duplicate_of": row.get("duplicate_of"),
            }
            for row in results
        ],
        "measured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    dest = Path(out) if out else default_profile_store()
    store = load_profile_store(dest)
    save_profile_store(dest, upsert_profile(store, entry))
    payload["profile_path"] = str(dest)
    payload["profile"] = entry
    return payload


def _baseline_server_argv(plan: dict, flags: dict) -> list[str]:
    argv = list(plan.get("argv") or [])
    binary = argv[0] if argv else "llama-server"
    model = _option_value(argv, "-m") or "model.gguf"
    out = [binary, "-m", model, "-ngl", "99", "--fit", "off"]
    if flags.get("n_cpu_moe") is not None:
        out += ["--n-cpu-moe", str(int(flags["n_cpu_moe"]))]
    elif flags.get("ot"):
        out += ["-ot", str(flags["ot"])]
    kv = flags.get("kv_type") or _option_value(argv, "--cache-type-k") or plan.get("kv_type") or "q8_0"
    ctx = _option_value(argv, "--ctx-size") or str(plan.get("ctx") or 4096)
    parallel = _option_value(argv, "--parallel") or str(plan.get("parallel") or 1)
    host = _option_value(argv, "--host") or plan.get("host") or "127.0.0.1"
    port = _option_value(argv, "--port") or str(plan.get("port") or 8080)
    out += [
        "--ctx-size",
        str(ctx),
        "--parallel",
        str(parallel),
        "--cache-type-k",
        str(kv),
        "--cache-type-v",
        str(kv),
        "--host",
        str(host),
        "--port",
        str(port),
    ]
    if flags.get("load_mode"):
        out += ["--load-mode", str(flags["load_mode"])]
    return out


def apply_calibrated_profile(plan: dict, entry: dict) -> dict:
    """Replay a measured winner onto a cost-model plan.

    Tuned winners keep the plan's ``-ot`` list and swap load mode, KV type, and
    the MoE cache. A baseline winner replaces ``-ot`` with ``-ngl 99 --fit off``
    and ``--n-cpu-moe`` when that was the measured command.
    """
    import copy
    import shlex

    updated = copy.deepcopy(plan)
    flags = dict(entry.get("flags") or {})
    if flags.get("kind") == "baseline" or str(entry.get("winner") or "").startswith("baseline"):
        argv = _baseline_server_argv(updated, flags)
    else:
        argv = list(updated.get("argv") or [])
        argv = _server_variant(
            argv,
            load_mode=flags.get("load_mode"),
            kv_type=flags.get("kv_type"),
            moe_mib=flags.get("moe_cache_mib"),
        )
        if flags.get("ot"):
            argv = _replace_option(argv, "-ot", str(flags["ot"]))
    updated["argv"] = argv
    updated["command"] = shlex.join(argv)
    if flags.get("load_mode"):
        updated["load_mode"] = flags["load_mode"]
    elif "--load-mode" not in argv:
        updated["load_mode"] = None
    if flags.get("kv_type"):
        updated["kv_type"] = flags["kv_type"]
    metrics = entry.get("metrics") or {}
    gen = metrics.get("gen_tokens_per_second")
    updated["calibrated_profile"] = {
        "winner": entry.get("winner"),
        "hardware_fingerprint": entry.get("hardware_fingerprint"),
        "model_name": entry.get("model_name"),
        "model_bytes": entry.get("model_bytes"),
        "ctx_size": entry.get("ctx_size"),
        "optimize": entry.get("optimize"),
        "metrics": metrics,
        "flags": flags,
    }
    gen_text = f"{gen} tok/s" if gen is not None else "no gen tok/s"
    note = (
        f"Applied calibrated profile {entry.get('winner')} "
        f"({entry.get('optimize') or 'gen'}, measured gen {gen_text})."
    )
    updated["warnings"] = list(updated.get("warnings") or []) + [note]
    human = str(updated.get("human") or "")
    old = plan.get("command")
    if old and old in human:
        human = human.replace(old, updated["command"], 1)
    updated["human"] = human.rstrip() + "\n" + note + "\n"
    return updated
