"""Compare a stock llama.cpp binary with a TierWiseAI plan.

The PowerShell runner on the laptop calls these helpers. They do not start a
GPU. Stock prebuilt binaries do not include the 0.2.0a1 patches, so unknown
flags are dropped instead of failing the run.
"""

from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from tierwiseai.bench_summary import draft_invocation, draft_mode_label, parse_draft_acceptance
from tierwiseai.heatmap import (
    HeatmapError,
    build_heatmap,
    domain_activation_summary,
    load_heatmap,
    model_slug,
    place_experts,
    tiers_from_hardware,
)
from tierwiseai.imatrix import imatrix_command
from tierwiseai.errors import UserFacingError
from tierwiseai.prompt_packs import (
    DOMAIN_CATALOG_NOTE,
    PROMPT_PACKS,
    domain_aa_category,
    public_suite_catalog,
)
from tierwiseai.telemetry import (
    normalize_telemetry_meta,
    row_window_signature,
    saved_efficiency,
    stamp_efficiency,
)
from tierwiseai.textio import read_json, read_text
from tierwiseai.trace import TraceError, read_trace

# Dedicated heatmap pass. These are not the timed bench settings.
# llama-moe-cache.cpp records a lookup only when the ubatch is at most 32
# (max_batch) and the layer's experts are host-resident with a cache budget.
HEATMAP_N_PREDICT = 16
HEATMAP_CTX = 4096
HEATMAP_UBATCH = 32
HEATMAP_CACHE_MIB = 512
HEATMAP_TRACE_ENV = "LLAMA_MOE_CACHE_TRACE"
_EXPERT_CPU_OT = r"\.ffn_.*_exps\.=CPU"

# Same shape as heatmap._DOMAIN. Trace file stems use it so a bench log is not a domain.
_DOMAIN_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_LLAMA_VERSION = re.compile(r"version:\s*(\d+)\s*\(([0-9a-fA-F]+)\)", re.IGNORECASE)
_LLAMA_BUILD_TAG = re.compile(r"\bb\d{3,}\b")
_COMMIT = re.compile(r"^[0-9a-fA-F]{7,40}$")
_TRACE_PREFIXES = ("trace-", "router-", "mct1-")
_NESTED_TRACE_SUFFIXES = {".jsonl", ".csv", ".tsv", ".txt", ".trace", ".mct1", ".log"}
_TOP_EXPERTS = 8
_DOMAIN_ROW_FIELDS = (
    "model",
    "mode",
    "status",
    "wall_s",
    "load_s",
    "compute_s",
    "prompt_tokens_per_second",
    "gen_tokens_per_second",
    "vram_peak_mib",
    "host_fallback_seen",
    "spill_inferred",
    "expert_us_estimate",
    "hot_coverage",
    "n_hot_total",
    "n_experts_total",
    "exit_code",
    "efficiency",
    "draft_max",
    "drafted",
    "accepted",
    "acceptance_rate",
    "retry_count",
    "retry_reasons",
)
# Patch 0003 loads hot/cold experts for qwen3moe. Patch 0005 does the same
# for qwen4exp. build_moe_ffn already splits separate gate/up/down tensors.
REPACK_ARCHITECTURES = frozenset({"qwen3moe", "qwen4exp"})
# Highest zero-fallback coverage is tried first. bench.ps1 steps down this list.
REPACK_COVERAGE_STEPS = (0.80, 0.75, 0.70, 0.65)
_MODE_ORDER = {"stock": 0, "baseline-moe": 1, "tuned": 2, "repacked": 3, "repacked-draft": 4}

_PROMPT_TPS = re.compile(
    r"prompt eval time =.*?([\d.]+)\s+tokens per second",
    re.IGNORECASE | re.DOTALL,
)
_GEN_TPS = re.compile(
    r"(?<!prompt )eval time =.*?([\d.]+)\s+tokens per second",
    re.IGNORECASE | re.DOTALL,
)
_FALLBACK = re.compile(r"GGML_GPU_HOST_FALLBACK|cudaMalloc failed", re.IGNORECASE)
_LOAD_MS = re.compile(r"load time\s*=\s*([\d.]+)\s*ms", re.IGNORECASE)
_TOTAL_MS = re.compile(r"total time\s*=\s*([\d.]+)\s*ms", re.IGNORECASE)
# A repacked fit attempt steps down only for these allocation failures.
_FIT_FAILURE = re.compile(
    r"GGML_GPU_HOST_FALLBACK|failed to allocate|out of memory|cudaMalloc failed",
    re.IGNORECASE,
)

# Flags llama-cli has had for a long time. Newer and patch-only flags stay
# only when this binary's --help text contains them, so a stock zip does not
# die on --moe-cache-seed or a flag that landed after the release tag.
_KEEP_EVEN_IF_UNLISTED = {
    "-m",
    "-ngl",
    "-c",
    "--ctx-size",
    "-n",
    "-p",
    "-f",
    "--fit",
    "-ot",
    "--override-tensor",
    "--device",
    "--split-mode",
    "--main-gpu",
    "-np",
    "--parallel",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
}


def detect_patches(help_text: str, list_devices: str = "") -> dict:
    """Say which TierWiseAI patch features this binary advertises.

    A stock release zip does not print ``pci=`` and does not accept
    ``--moe-cache-seed``. Absence is not a failed install.
    """
    help_text = help_text or ""
    pci = "pci=" in (list_devices or "")
    seed = "--moe-cache-seed" in help_text
    if pci or seed:
        note = (
            "This binary advertises TierWiseAI 0.2.0a1 features "
            f"(pci= {pci}, --moe-cache-seed {seed}). "
            "GGML_GPU_HOST_FALLBACK is a CUDA log line from the patched build. "
            "Qwen3-MoE hot/cold tensors need this patched loader."
        )
    else:
        note = (
            "This binary does not advertise pci= or --moe-cache-seed. "
            "Official llama.cpp release binaries do not include the TierWiseAI "
            "0.2.0a1 patches. setup.ps1 -LlamaSource auto uses a TierWiseAI patched "
            "Windows zip when one is published. Placement still uses upstream -ot and --fit off."
        )
    return {
        "pci_in_list_devices": pci,
        "moe_cache_seed": seed,
        "load_mode": "--load-mode" in help_text or "-lm " in help_text,
        "moe_cache_mib": "--moe-cache-mib" in help_text,
        "patches_expected": False,
        "note": note,
    }


def filter_argv_for_binary(argv: list[str], help_text: str) -> tuple[list[str], list[str]]:
    """Drop flags the binary's --help does not mention, except the stock set."""
    kept: list[str] = []
    dropped: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        takes_value = token.startswith("-") and index + 1 < len(argv) and not argv[index + 1].startswith("-")
        known = token in _KEEP_EVEN_IF_UNLISTED or (token.startswith("-") and token in help_text)
        if token.startswith("-") and not known:
            dropped.append(token)
            index += 2 if takes_value else 1
            continue
        kept.append(token)
        if takes_value and token.startswith("-"):
            kept.append(argv[index + 1])
            index += 2
        else:
            index += 1
    return kept, dropped


_RUNNER_PREFERENCE = (
    "llama-completion",
    "llama-cli",
    "llama-server",
    "llama-bench",
)


def _runner_stem(path: str) -> str:
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.endswith(".exe"):
        name = name[: -len(".exe")]
    return name


def select_runner(paths: Iterable[str]) -> str | None:
    """Pick a non-interactive binary.

    b13101's Windows zip ships ``llama-completion.exe`` next to ``llama-cli.exe``.
    ``llama-cli`` turns conversation mode on when the GGUF has a chat template
    and then waits on stdin. ``llama-completion`` is the one-shot tool.
    ``llama-bench`` does not run the prompt file, so it is only a last resort.
    """
    ranked: list[tuple[int, str]] = []
    for path in paths:
        stem = _runner_stem(path)
        if stem in _RUNNER_PREFERENCE:
            ranked.append((_RUNNER_PREFERENCE.index(stem), path))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1]


def noninteractive_flags(help_text: str) -> list[str]:
    """Flags this binary's --help actually lists.

    On b13101, ``--no-conversation`` / ``-no-cnv`` is a completion flag.
    ``--single-turn`` / ``-st`` is on both completion and llama-cli.
    ``--ignore-eos`` is added only when this binary's help lists it, so a
    short answer cannot stop the run before ``-n`` tokens.
    A flag that is not in the help text is not added.
    """
    text = help_text or ""
    flags: list[str] = []
    if "--no-conversation" in text:
        flags.append("--no-conversation")
    elif "-no-cnv" in text:
        flags.append("-no-cnv")
    if "--single-turn" in text:
        flags.append("--single-turn")
    elif re.search(r"(?:^|\s)-st(?:\s|,|$)", text):
        flags.append("-st")
    if "--ignore-eos" in text:
        flags.append("--ignore-eos")
    return flags


def run_key(row: dict) -> str:
    return "|".join(
        str(row.get(field) or "")
        for field in ("model", "prompt_name", "mode")
    )


def is_completed_run(row: dict) -> bool:
    """A finished measurement can be skipped. A timeout or a crash cannot."""
    status = str(row.get("status") or "")
    if status == "timeout":
        return False
    if status == "ok":
        return True
    if status in {"error", "skipped"}:
        return False
    exit_code = row.get("exit_code")
    measured = row.get("prompt_tokens_per_second") is not None or row.get("gen_tokens_per_second") is not None
    return exit_code in (0, "0") and measured


def _resume_shape(row: dict, *, n_predict: int, repeats: int) -> bool:
    """Same gate as bench.ps1 ``Test-CompletedRow``.

    ``n_predict`` and ``repeats`` must match this launch. A timeout or an
    error is never reused. ``ok`` is reused once those two knobs match.
    """
    status = row.get("status")
    if status == "timeout" or status == "error":
        return False
    try:
        recorded_n = row.get("n_predict")
        recorded_r = row.get("repeats")
        if recorded_n is None or int(recorded_n) != int(n_predict):
            return False
        if recorded_r is None or int(recorded_r) != int(repeats):
            return False
    except (TypeError, ValueError):
        return False
    if status == "ok":
        return True
    measured = row.get("prompt_tokens_per_second") is not None or row.get("gen_tokens_per_second") is not None
    return row.get("exit_code") in (0, "0") and measured


def normalize_force_modes(values) -> list[str]:
    """Lower-case mode names from a comma string, a list, or both.

    Whitespace is stripped. Empty pieces and duplicates are dropped. Order
    follows the first time each name appears.
    """
    if values is None:
        return []
    parts: list[str] = []
    if isinstance(values, str):
        parts = values.split(",")
    else:
        for item in values:
            if item is None:
                continue
            parts.extend(str(item).split(","))
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        name = part.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def normalize_budget_mib(value) -> int | None:
    """Positive integer MiB. ``0``, blank, and ``None`` mean coverage mode."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"not a VRAM budget: {value!r}") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"not a VRAM budget: {value!r}")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"not a VRAM budget: {value!r}")
    if number <= 0:
        return None
    rounded = int(round(number))
    if abs(number - rounded) > 1e-6:
        raise ValueError(f"VRAM budget must be an integer MiB, got {value!r}")
    return rounded


def normalize_coverage(value) -> float | None:
    """Requested hot coverage. Blank means the row did not record one."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"not a hot coverage: {value!r}") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"not a hot coverage: {value!r}")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"not a hot coverage: {value!r}")
    return number


def normalize_draft_model(value) -> str | None:
    """Basename of a draft GGUF, compared case-insensitively."""
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'")
    if not text:
        return None
    name = text.replace("\\", "/").rstrip("/").split("/")[-1].strip()
    if not name:
        return None
    return name.lower()


def normalize_draft_max(value) -> int | None:
    """Draft token count. Blank is unset. ``0`` is a real value."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"not a draft max: {value!r}") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"not a draft max: {value!r}")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"not a draft max: {value!r}")
    rounded = int(round(number))
    if abs(number - rounded) > 1e-6:
        raise ValueError(f"draft max must be an integer, got {value!r}")
    return rounded


def _signature_map(row: dict) -> dict[str, str] | None:
    sig = row.get("cache_signature")
    if isinstance(sig, dict):
        return {str(key): "" if value is None else str(value).strip() for key, value in sig.items()}
    if isinstance(sig, str) and "=" in sig:
        mapped: dict[str, str] = {}
        for part in sig.split(";"):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            mapped[key.strip()] = value.strip()
        return mapped
    return None


_SIGNATURE_ALIASES = {
    "repack_vram_budget_mib": ("repack_vram_budget_mib", "budget"),
    "repack_hot_coverage": ("repack_hot_coverage", "coverage"),
    "draft_model": ("draft_model", "draft"),
    "draft_max": ("draft_max",),
}


def _explicit_field(row: dict, name: str):
    """``(recorded, value)``. A missing field is not the same as an explicit null."""
    if name in row:
        return True, row.get(name)
    sig = _signature_map(row)
    if sig is None:
        return False, None
    for alias in _SIGNATURE_ALIASES.get(name, (name,)):
        if alias in sig:
            raw = sig[alias]
            return True, None if raw == "" else raw
    return False, None


def _near(left: float | None, right: float | None, eps: float = 1e-4) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return abs(left - right) <= eps


def repack_settings_match(
    row: dict,
    *,
    vram_budget_mib,
    hot_coverage,
    draft_model=None,
    draft_max=None,
    compare_draft: bool = False,
) -> bool:
    """True when this row was packed with the settings this launch requested.

    Budget ``0`` and an omitted budget are the same (coverage mode). Coverage
    is compared only in that mode. A legacy row has no
    ``repack_vram_budget_mib``; requesting a positive budget does not match it.
    ``repacked-draft`` also compares the draft model basename and ``-DraftMax``.
    """
    try:
        requested_budget = normalize_budget_mib(vram_budget_mib)
        requested_coverage = None if requested_budget is not None else normalize_coverage(hot_coverage)
        budget_known, budget_raw = _explicit_field(row, "repack_vram_budget_mib")
        recorded_budget = normalize_budget_mib(budget_raw) if budget_known else None
    except ValueError:
        return False
    if recorded_budget != requested_budget:
        return False
    if requested_budget is None:
        try:
            coverage_known, coverage_raw = _explicit_field(row, "repack_hot_coverage")
            if coverage_known:
                recorded_coverage = normalize_coverage(coverage_raw)
            else:
                recorded_coverage = normalize_coverage(row.get("hot_coverage"))
        except ValueError:
            return False
        if not _near(recorded_coverage, requested_coverage):
            return False
    if not compare_draft:
        return True
    try:
        requested_model = normalize_draft_model(draft_model)
        requested_max = normalize_draft_max(draft_max)
        model_known, model_raw = _explicit_field(row, "draft_model")
        max_known, max_raw = _explicit_field(row, "draft_max")
        recorded_model = normalize_draft_model(model_raw) if model_known else None
        recorded_max = normalize_draft_max(max_raw) if max_known else None
    except ValueError:
        return False
    return recorded_model == requested_model and recorded_max == requested_max


_GPU_LAYER_FLAGS = frozenset({"-ngl", "--ngl", "--gpu-layers", "--n-gpu-layers"})


def _recorded_argv_tokens(row: dict) -> list[str]:
    """The argv a stored row ran, from ``argv`` or, failing that, ``command``."""
    argv = row.get("argv")
    if isinstance(argv, (list, tuple)) and argv:
        return [str(part) for part in argv]
    command = row.get("command")
    if isinstance(command, str) and command.strip():
        import shlex

        try:
            tokens = shlex.split(command, posix=True)
        except ValueError:
            tokens = command.split()
        return [token.strip('\'"') for token in tokens]
    return []


def stock_row_pins_gpu_layers(row: dict) -> bool | None:
    """Whether a stored ``stock`` row passed ``-ngl``.

    ``True``: the recorded argv sets the GPU layer count (the old
    ``-ngl 99 --fit on`` stock command, where ``--fit`` aborts).
    ``False``: the recorded argv leaves ``-ngl`` unset, so ``--fit on`` fits.
    ``None``: the row recorded no argv or command, so it cannot be checked.
    """
    tokens = _recorded_argv_tokens(row)
    if not tokens:
        return None
    for token in tokens:
        if token.split("=", 1)[0] in _GPU_LAYER_FLAGS:
            return True
    return False


def resume_row_reusable(
    row: dict,
    *,
    n_predict: int,
    repeats: int,
    force: bool = False,
    force_modes=None,
    vram_budget_mib=None,
    hot_coverage=None,
    draft_model=None,
    draft_max=None,
) -> bool:
    """Whether bench.ps1 may copy this completed row instead of running it.

    ``baseline-moe`` and ``tuned`` stay reusable unless ``-Force`` or
    ``-ForceModes`` names them. ``stock`` is also redone when its recorded argv
    still passes ``-ngl`` (the old ``-ngl 99 --fit on`` command) or records no
    argv at all. ``repacked`` is redone when the VRAM budget
    or, in coverage mode, the hot coverage differs. ``repacked-draft`` is also
    redone when the draft model or draft max differs.
    """
    if force or not isinstance(row, dict):
        return False
    if not _resume_shape(row, n_predict=n_predict, repeats=repeats):
        return False
    mode = str(row.get("mode") or "").strip().lower()
    if mode in set(normalize_force_modes(force_modes)):
        return False
    if mode == "repacked":
        return repack_settings_match(
            row,
            vram_budget_mib=vram_budget_mib,
            hot_coverage=hot_coverage,
            compare_draft=False,
        )
    if mode == "repacked-draft":
        return repack_settings_match(
            row,
            vram_budget_mib=vram_budget_mib,
            hot_coverage=hot_coverage,
            draft_model=draft_model,
            draft_max=draft_max,
            compare_draft=True,
        )
    if mode == "stock":
        # Stock dropped -ngl 99 so --fit on can auto-fit. A stock row recorded
        # with -ngl, or with no recorded argv, is not the same measurement.
        return stock_row_pins_gpu_layers(row) is False
    return True


def load_bench_rows(path) -> list[dict]:
    """A rows.json list, or the ``rows`` array inside RESULTS.json."""
    if not path:
        return []
    file = Path(path)
    if not file.is_file():
        return []
    payload = read_json(file)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        nested = payload.get("rows")
        if isinstance(nested, list):
            return [row for row in nested if isinstance(row, dict)]
        if "model" in payload or "mode" in payload:
            return [payload]
    return []


_CACHE_COPY_FIELDS = (
    "repack_vram_budget_mib",
    "repack_hot_coverage",
    "draft_model",
    "draft_max",
    "cache_signature",
    "hot_coverage",
)


def merge_cached_sources(primary: list[dict], secondary: list[dict]) -> list[dict]:
    """Prefer ``primary`` (rows.json) and fill telemetry from RESULTS.json.

    Cache fields that only the results file recorded are copied too. A fresh
    row whose sample windows differ does not inherit the old watts.
    """
    order: list[str] = []
    chosen: dict[str, dict] = {}
    for row in primary:
        if not isinstance(row, dict):
            continue
        key = run_key(row)
        if key not in chosen:
            order.append(key)
        chosen[key] = dict(row)
    extra: dict[str, dict] = {}
    for row in secondary:
        if not isinstance(row, dict):
            continue
        extra[run_key(row)] = row
    if not order:
        return [dict(row) for row in extra.values()]
    for key in order:
        current = chosen[key]
        other = extra.get(key)
        if not other:
            continue
        if saved_efficiency(current) is None:
            block = saved_efficiency(other)
            current_windows = row_window_signature(current)
            if block is not None and current_windows and current_windows == row_window_signature(other):
                stamp_efficiency(current, block)
        for field in _CACHE_COPY_FIELDS:
            if field not in current and field in other:
                current[field] = other[field]
    return [chosen[key] for key in order]


def select_cached_rows(
    rows: list[dict],
    *,
    n_predict: int,
    repeats: int,
    force: bool = False,
    force_modes=None,
    vram_budget_mib=None,
    hot_coverage=None,
    draft_model=None,
    draft_max=None,
) -> list[dict]:
    """Completed rows this launch may reuse."""
    if force:
        return []
    kept: list[dict] = []
    for row in rows:
        if resume_row_reusable(
            row,
            n_predict=n_predict,
            repeats=repeats,
            force=False,
            force_modes=force_modes,
            vram_budget_mib=vram_budget_mib,
            hot_coverage=hot_coverage,
            draft_model=draft_model,
            draft_max=draft_max,
        ):
            kept.append(row)
    return kept


def median(values: Iterable[float | int | None]) -> float | None:
    """Median. An even count averages the two middle values (the usual median)."""
    nums = sorted(float(value) for value in values if value is not None)
    if not nums:
        return None
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def format_command(argv: Iterable[str]) -> str:
    import shlex

    return shlex.join(str(part) for part in argv)


def vram_budget_bytes(hardware: dict) -> int:
    """Free VRAM minus the planner margin (at least 1024 MiB, or 8% of total)."""
    gpus = hardware.get("gpus") or []
    if not gpus:
        return 0
    gpu = gpus[0]
    free = int(gpu.get("vram_free_mib") or 0)
    total = int(gpu.get("vram_total_mib") or 0)
    if free <= 0:
        free = total
    margin = max(1024, int(total * 0.08))
    usable = max(0, free - margin)
    return usable * 1024 * 1024


def cpu_moe_n(layers: list[dict], *, dense_bytes: int, kv_bytes: int, vram_bytes: int) -> int:
    """Smallest N whose first N expert layers stay on CPU and the rest fit.

    ``--n-cpu-moe N`` keeps the experts of the first N layers on the CPU.
    Attention and other dense tensors stay on the GPU with ``-ngl 99``.
    N is 0 when every expert layer fits. N is the layer count when even the
    dense tensors and KV do not fit; the experts are all on CPU then.
    """
    ordered = sorted(
        layers,
        key=lambda layer: int(layer.get("layer", layer.get("index", 0))),
    )
    expert = [int(layer.get("expert_bytes") or 0) for layer in ordered]
    count = len(expert)
    suffix = [0] * (count + 1)
    for index in range(count - 1, -1, -1):
        suffix[index] = suffix[index + 1] + expert[index]
    fixed = max(0, int(dense_bytes)) + max(0, int(kv_bytes))
    for n_cpu in range(count + 1):
        if fixed + suffix[n_cpu] <= max(0, int(vram_bytes)):
            return n_cpu
    return count


def baseline_moe_argv(
    llama_cli: str,
    model: str,
    *,
    prompt_file: str | None = None,
    prompt: str | None = None,
    n_predict: int = 512,
    n_ctx: int = 2048,
    help_text: str = "",
    n_cpu_moe: int = 0,
) -> tuple[list[str], str]:
    """Community default: ``-ngl 99`` and experts of the first N layers on CPU.

    b13101 advertises ``--n-cpu-moe``. The ``-ot`` regex is the fallback when
    that flag is absent, and it puts every expert tensor on CPU.
    """
    argv = [llama_cli, "-m", model, "-ngl", "99", "-c", str(n_ctx), "-n", str(n_predict)]
    if "--fit" in (help_text or ""):
        argv += ["--fit", "off"]
    if prompt_file:
        argv += ["-f", prompt_file]
    elif prompt is not None:
        argv += ["-p", prompt]
    text = help_text or ""
    if "--n-cpu-moe" in text:
        argv += ["--n-cpu-moe", str(int(n_cpu_moe))]
        method = "n-cpu-moe"
    elif "-ot" in text or "--override-tensor" in text:
        argv += ["-ot", r"\.ffn_.*_exps\.=CPU"]
        method = "ot"
    else:
        method = "ngl-only"
    return argv, method


def stock_argv(
    llama_cli: str,
    model: str,
    prompt: str | None = None,
    *,
    prompt_file: str | None = None,
    n_predict: int = 32,
    n_ctx: int = 2048,
) -> list[str]:
    # No -ngl on purpose. llama.cpp b13104 --fit only adjusts arguments the user
    # left unset. With -ngl 99 the fitter prints "n_gpu_layers already set by
    # user to 99, abort" and then tries to put every layer on the GPU, which
    # OOMs a 6 GiB card on Qwen4-35B-A3B. Omitting -ngl lets --fit on choose
    # the layer split itself. The default n_gpu_layers is already "auto".
    argv = [
        llama_cli,
        "-m",
        model,
        "--fit",
        "on",
        "-c",
        str(n_ctx),
        "-n",
        str(n_predict),
    ]
    if prompt_file:
        argv += ["-f", prompt_file]
    elif prompt is not None:
        argv += ["-p", prompt]
    return argv


def tuned_argv(
    plan_argv: Iterable[str],
    llama_cli: str,
    prompt: str | None = None,
    *,
    prompt_file: str | None = None,
    n_predict: int = 32,
    help_text: str = "",
) -> tuple[list[str], list[str]]:
    """Reuse the plan's -ot and cache flags on llama-cli instead of llama-server."""
    argv = list(plan_argv)
    if argv:
        argv[0] = llama_cli
    cleaned: list[str] = []
    drop_with_value = {"--host", "--port"}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in drop_with_value:
            index += 2
            continue
        cleaned.append(token)
        index += 1
    cleaned += ["-n", str(n_predict)]
    if prompt_file:
        cleaned += ["-f", prompt_file]
    elif prompt is not None:
        cleaned += ["-p", prompt]
    if help_text:
        cleaned, dropped = filter_argv_for_binary(cleaned, help_text)
    else:
        dropped = []
    return cleaned, dropped


def bench_commands(
    plan: dict,
    llama_cli: str,
    *,
    hardware: dict | None = None,
    prompt_file: str | None = None,
    prompt: str | None = None,
    help_text: str = "",
    n_predict: int = 512,
    n_ctx: int = 2048,
) -> dict:
    """Stock --fit command and the plan command, both filtered for this binary."""
    argv = list(plan.get("argv") or [])
    model = "model.gguf"
    if "-m" in argv:
        model = argv[argv.index("-m") + 1]
    stock = stock_argv(
        llama_cli, model, prompt, prompt_file=prompt_file, n_predict=n_predict, n_ctx=n_ctx
    )
    tuned, dropped = tuned_argv(
        argv,
        llama_cli,
        prompt,
        prompt_file=prompt_file,
        n_predict=n_predict,
        help_text=help_text,
    )
    if help_text:
        stock, stock_dropped = filter_argv_for_binary(stock, help_text)
        dropped = sorted(set(dropped + stock_dropped))
    # Append only after filtering so a boolean flag is not eaten as a value.
    extra = noninteractive_flags(help_text)
    for flag in extra:
        if flag not in stock:
            stock.append(flag)
        if flag not in tuned:
            tuned.append(flag)
    model_info = plan.get("model") or {}
    n_cpu = cpu_moe_n(
        list(plan.get("layers") or []),
        dense_bytes=int(model_info.get("dense_bytes") or 0),
        kv_bytes=int(plan.get("kv_bytes") or 0),
        vram_bytes=vram_budget_bytes(hardware or {}),
    )
    baseline, baseline_method = baseline_moe_argv(
        llama_cli,
        model,
        prompt_file=prompt_file,
        prompt=prompt,
        n_predict=n_predict,
        n_ctx=n_ctx,
        help_text=help_text,
        n_cpu_moe=n_cpu,
    )
    for flag in extra:
        if flag not in baseline:
            baseline.append(flag)
    commands = {
        "stock": format_command(stock),
        "baseline-moe": format_command(baseline),
        "tuned": format_command(tuned),
    }
    return {
        "stock": stock,
        "baseline-moe": baseline,
        "tuned": tuned,
        "commands": commands,
        "n_cpu_moe": n_cpu,
        "baseline_method": baseline_method,
        "dropped": dropped,
        "noninteractive": extra,
        "expert_us_estimate": expert_us_estimate(plan),
        "units_note": (
            "expert_us_estimate is the cost-model sum of per-layer expert-read microseconds. "
            "prompt_tokens_per_second and gen_tokens_per_second come from the llama-cli log. "
            "They are not the same unit and this estimate is not a tok/s prediction."
        ),
    }


def _ms_to_s(match: re.Match[str] | None) -> float | None:
    if match is None:
        return None
    return float(match.group(1)) / 1000.0


def parse_llama_timings(text: str) -> dict:
    body = text or ""
    prompt = _PROMPT_TPS.search(body)
    gen = _GEN_TPS.search(body)
    return {
        "prompt_tokens_per_second": float(prompt.group(1)) if prompt else None,
        "gen_tokens_per_second": float(gen.group(1)) if gen else None,
        "load_s": _ms_to_s(_LOAD_MS.search(body)),
        "compute_s": _ms_to_s(_TOTAL_MS.search(body)),
        "host_fallback_seen": bool(_FALLBACK.search(body)),
        "allocation_failed": bool(_FIT_FAILURE.search(body)),
        "source": "llama-cli log",
        **parse_draft_acceptance(body),
    }


# Windows exit status 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN). ggml_abort()
# ends the process with it, so it is printed signed by PowerShell and unsigned
# by some tools.
WINDOWS_ABORT_EXIT_CODES = frozenset({-1073740791, 3221226505})
# Transient Windows CUDA start-up failures seen on back-to-back repacked loads
# (RTX 3060 Laptop 6 GiB, 32 GiB RAM, Qwen4-35B-A3B, run 2026-12-10_2156).
# Order matters: the first match names the reason.
_TRANSIENT_PATTERNS = (
    ("cuda_pdl_init_failed", re.compile(r"ggml_cuda_kernel_can_use_pdl", re.IGNORECASE)),
    ("cuda_shared_object_init_failed", re.compile(r"shared object initialization failed", re.IGNORECASE)),
    (
        "cuda_host_pinned_alloc_failed",
        re.compile(r"(?:failed|unable) to allocate CUDA_Host buffer", re.IGNORECASE),
    ),
    ("cuda_init_error", re.compile(r"CUDA error:\s*initialization error", re.IGNORECASE)),
)
_CUDA_ERROR = re.compile(r"CUDA error", re.IGNORECASE)


def _exit_int(exit_code) -> int | None:
    if exit_code is None or isinstance(exit_code, bool):
        return None
    try:
        return int(str(exit_code).strip())
    except (TypeError, ValueError):
        return None


def classify_transient_failure(text: str | None, exit_code=None, *, timed_out: bool = False) -> str | None:
    """Name a transient Windows CUDA start-up failure, or return None.

    A transient failure is worth one retry after a pause: CUDA module or PDL
    init failing (``shared object initialization failed`` in
    ``ggml_cuda_kernel_can_use_pdl``), a pinned ``CUDA_Host`` buffer that could
    not be allocated, or exit 0xC0000409 with a ``CUDA error`` line. A clean
    exit, a timeout, a plain VRAM out-of-memory, or 0xC0000409 without any CUDA
    error line is not transient, so it is never retried.
    """
    code = _exit_int(exit_code)
    if timed_out or code == 0:
        return None
    body = text or ""
    for reason, pattern in _TRANSIENT_PATTERNS:
        if pattern.search(body):
            return reason
    if code in WINDOWS_ABORT_EXIT_CODES and _CUDA_ERROR.search(body):
        return "cuda_abort_0xC0000409"
    return None


def clean_samples(samples) -> list[dict]:
    """Samples that exited 0. Retried attempts never reach ``samples``."""
    out = []
    for sample in samples or []:
        if isinstance(sample, dict) and _exit_int(sample.get("exit_code")) == 0:
            out.append(sample)
    return out


def repack_skip_reason(architecture: str | None, *, hot_cold: bool) -> str | None:
    """None means this model can run the repacked bench. A string is why it cannot.

    Patch 0003 splits hot and cold expert tensors for ``qwen3moe``. Patch 0005
    does the same for ``qwen4exp`` (separate gate/up/down tensors; the shared
    ``build_moe_ffn`` split already applies). ``olmoe`` is skipped with an
    explicit reason so that model does not fail.
    """
    if not hot_cold:
        return (
            "patched_capabilities.hot_cold_tensors is false. "
            "Skipping repacked. A stock llama.cpp build cannot load hot/cold expert tensors."
        )
    arch = (architecture or "").strip().lower()
    if arch in REPACK_ARCHITECTURES:
        return None
    if arch == "olmoe":
        return (
            "olmoe does not support Patch 0003 hot/cold expert tensors yet. "
            "Skipping repacked so this model does not fail."
        )
    label = arch or "unknown"
    return (
        f"{label} does not support Patch 0003 hot/cold expert repacking. "
        "Skipping repacked."
    )


def coverage_ladder(start: float = 0.80) -> list[float]:
    """Coverages to try, highest first, so the first fit is the largest that fits.

    The fixed steps are 0.80, 0.75, 0.70, 0.65. A start that is not one of
    those steps is tried first, then the fixed steps below it.
    """
    try:
        value = float(start)
    except (TypeError, ValueError) as exc:
        raise UserFacingError(f"hot coverage must be a number between 0 and 1. Got {start!r}.") from exc
    if value != value or value <= 0.0 or value >= 1.0:
        raise UserFacingError(f"hot coverage must be between 0 and 1 (exclusive). Got {start}.")
    ladder = [step for step in REPACK_COVERAGE_STEPS if step <= value + 1e-9]
    if not any(abs(step - value) < 1e-9 for step in REPACK_COVERAGE_STEPS):
        ladder = [value] + [step for step in ladder if step < value - 1e-9]
    if not ladder:
        ladder = [value]
    return ladder


def repack_fit_failed(text: str, *, timed_out: bool = False) -> bool:
    """True when a repacked load should step down to a smaller hot coverage.

    A timeout is not a VRAM fit failure. Host fallback and allocation errors are.
    """
    if timed_out:
        return False
    return bool(_FIT_FAILURE.search(text or ""))


def mct1_trace_path(capture_root: str | Path, model: str, domain: str) -> Path:
    """Where the heatmap capture pass writes ``<domain>.mct1`` for this model."""
    return Path(capture_root) / model_slug(model) / f"{domain}.mct1"


def order_bench_rows(rows: list[dict]) -> list[dict]:
    """Keep model and prompt order, and put repacked beside the other modes."""
    groups: list[list[dict]] = []
    index: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("model") or ""), str(row.get("prompt_name") or ""))
        slot = index.get(key)
        if slot is None:
            index[key] = len(groups)
            groups.append([row])
        else:
            groups[slot].append(row)
    ordered: list[dict] = []
    for group in groups:
        ordered.extend(
            sorted(group, key=lambda row: _MODE_ORDER.get(str(row.get("mode") or ""), 50))
        )
    return ordered


def _percent_text(coverage) -> str | None:
    try:
        pct = float(coverage) * 100.0
    except (TypeError, ValueError):
        return None
    if pct != pct:
        return None
    if abs(pct - round(pct)) < 1e-6:
        return str(int(round(pct)))
    return f"{pct:.1f}"


def _pack_label(row: dict) -> str | None:
    """Budget and coverage text that sits inside a mode label's parentheses.

    A positive ``repack_vram_budget_mib`` is ``5400 MiB`` plus the fit percent
    when ``hot_coverage`` was recorded. Coverage mode stays ``80%``.
    """
    try:
        budget = normalize_budget_mib(row.get("repack_vram_budget_mib"))
    except ValueError:
        budget = None
    percent = _percent_text(row.get("hot_coverage"))
    if budget is not None:
        if percent is not None:
            return f"{budget} MiB, {percent}%"
        return f"{budget} MiB"
    mode = str(row.get("mode") or "")
    if mode == "repacked" and percent is not None:
        return f"{percent}%"
    return None


def _mode_label(row: dict) -> str:
    mode = str(row.get("mode") or "")
    pack = _pack_label(row)
    if mode == "repacked-draft":
        drafted = draft_mode_label(row) or "repacked-draft"
        if not pack:
            return drafted
        prefix = "repacked-draft ("
        if drafted.startswith(prefix) and drafted.endswith(")"):
            inner = drafted[len(prefix):-1]
            return f"repacked-draft ({pack}, {inner})"
        return f"repacked-draft ({pack})"
    if mode != "repacked":
        return mode
    if pack:
        return f"repacked ({pack})"
    return mode


def expert_us_estimate(plan: dict) -> float | None:
    layers = plan.get("layers") or []
    if not layers:
        return None
    return float(sum(layer.get("time_us") or 0.0 for layer in layers))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_commit(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    token = text.split()[0]
    if _COMMIT.fullmatch(token):
        return token.lower()
    return None


def normalize_runner(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def parse_llama_version(text: str) -> str | None:
    """Pull a llama.cpp version line out of ``--version`` text.

    Recognizes ``version: 13104 (abcdef0)`` and a build tag such as ``b13104``.
    Other text is not stored, so a usage error does not become a version.
    """
    if not text:
        return None
    match = _LLAMA_VERSION.search(text)
    if match:
        return f"{match.group(1)} ({match.group(2)})"
    tag = _LLAMA_BUILD_TAG.search(text)
    if tag:
        return tag.group(0)
    return None


def binary_advertises_patches(help_text: str, list_devices: str = "") -> bool:
    """True when ``--help`` or ``--list-devices`` shows the TierWiseAI series.

    ``0001`` prints ``pci=`` and ``--moe-cache-seed``. The Windows CUDA zip
    applies ``0001`` through ``0004`` together, so either string means this
    is a patched build rather than an official llama.cpp zip.
    """
    text = help_text or ""
    devices = list_devices or ""
    return ("pci=" in devices) or ("pci=" in text) or ("--moe-cache-seed" in text)


def _cuda_devices(list_devices: str) -> bool:
    """True when ``--list-devices`` names a CUDA device, as the Windows zip does."""
    return re.search(r"\bCUDA\d*\b", list_devices or "", re.IGNORECASE) is not None


def _host_fallback_observed(rows: Iterable[dict] | None) -> bool:
    for row in rows or []:
        if isinstance(row, dict) and row.get("host_fallback_seen"):
            return True
    return False


def patched_capabilities(
    help_text: str,
    list_devices: str = "",
    *,
    rows: Iterable[dict] | None = None,
) -> dict[str, bool]:
    """Which TierWiseAI patch features this binary has.

    ``pci=`` and ``--moe-cache-seed`` are the flags the help text and the
    device listing actually print.     ``GGML_GPU_HOST_FALLBACK`` (patch 0002) and Qwen3-MoE hot/cold tensors
    (patch 0003) are compiled into that series, but neither string is in
    ``--help``. Hot/cold is reported for every patched build. Host fallback
    is reported when the help text names it, when a row saw
    ``host_fallback_seen``, or when a patched build's device list names CUDA
    (the Windows zip compiles 0002; the Linux CPU archive does not). A stock
    zip stays false unless a row already recorded ``host_fallback_seen``.
    """
    help_text = help_text or ""
    folded = help_text.lower()
    devices = list_devices or ""
    pci = ("pci=" in devices) or ("pci=" in help_text)
    seed = "--moe-cache-seed" in help_text
    series = pci or seed
    text_fallback = (
        "GGML_GPU_HOST_FALLBACK" in help_text
        or "LLAMA_GPU_NO_HOST_FALLBACK" in help_text
        or "host fallback" in folded
        or "no-host-fallback" in folded
    )
    text_hot = (
        "weight.cold" in folded
        or "hot/cold" in folded
        or "hot-cold" in folded
        or "ffn_exps_cold" in folded
        or "exps.weight.cold" in folded
    )
    return {
        "pci_listing": pci,
        "moe_cache_seed": seed,
        "host_fallback": text_fallback or _host_fallback_observed(rows) or (series and _cuda_devices(devices)),
        "hot_cold_tensors": text_hot or series,
    }


def ram_gib(hardware: dict | None) -> float | None:
    if not hardware:
        return None
    total = (hardware.get("ram") or {}).get("total_bytes")
    if total is None:
        return None
    try:
        value = int(total)
    except (TypeError, ValueError):
        return None
    return round(value / (1024 ** 3), 2)


def gpu_summary(hardware: dict | None) -> list[dict]:
    if not hardware:
        return []
    summary = []
    for gpu in hardware.get("gpus") or []:
        summary.append(
            {
                "name": gpu.get("name"),
                "vendor": gpu.get("vendor"),
                "vram_mib": gpu.get("vram_total_mib"),
                "llama_device": gpu.get("llama_device"),
                "pci_id": gpu.get("pci_id"),
            }
        )
    return summary


def resolve_domain_names(explicit: str | None, rows: list[dict]) -> list[str]:
    """Prompt packs this run asked for. ``all`` is the AA domain suite."""
    text = (explicit or "").strip()
    if text == "all":
        return list(PROMPT_PACKS)
    if text:
        names: list[str] = []
        for part in text.split(","):
            name = part.strip()
            if name and name not in names:
                names.append(name)
        return names
    seen: list[str] = []
    for row in rows:
        name = str(row.get("prompt_name") or "").strip()
        if name and name not in seen:
            seen.append(name)
    return seen


def domain_results(rows: list[dict], domains: list[str]) -> dict[str, list[dict]]:
    """Compact per-domain measurements. Full argv stays on ``rows``."""
    grouped: dict[str, list[dict]] = {name: [] for name in domains}
    for row in rows:
        name = str(row.get("prompt_name") or "unknown")
        grouped.setdefault(name, [])
        grouped[name].append({key: row.get(key) for key in _DOMAIN_ROW_FIELDS})
    return grouped


def model_name_from_plan_path(path: str | Path) -> str:
    name = Path(path).name
    if name.startswith("plan-") and name.endswith(".json"):
        return name[len("plan-") : -len(".json")]
    return Path(path).stem


def expert_footprint_bytes(plan: dict) -> int | None:
    """One expert's bytes from a plan's model block. None when the plan has no size."""
    model = plan.get("model") or {}
    try:
        total = int(model.get("expert_bytes") or 0)
        count = int(model.get("n_expert") or 0)
    except (TypeError, ValueError):
        return None
    if total <= 0 or count <= 0:
        return None
    return total // count


def domain_from_trace_filename(filename: str) -> str | None:
    stem = Path(filename).stem
    folded = stem.lower()
    for prefix in _TRACE_PREFIXES:
        if folded.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    if _DOMAIN_NAME.fullmatch(stem):
        return stem.lower()
    return None


def discover_router_traces(trace_dir: str | Path | None) -> dict[str, list[Path]]:
    """Router traces next to a bench, keyed by domain.

    ``results/traces/<domain>.jsonl`` and ``results/trace-<domain>.*`` count.
    Bench logs (``log-*.txt``) and ``plan-*.json`` do not.
    """
    if not trace_dir:
        return {}
    root = Path(trace_dir)
    if not root.is_dir():
        return {}
    grouped: dict[str, list[Path]] = {}

    def take(path: Path) -> None:
        domain = domain_from_trace_filename(path.name)
        if domain is None:
            return
        grouped.setdefault(domain, []).append(path)

    nested = root / "traces"
    if nested.is_dir():
        for path in sorted(nested.iterdir()):
            if path.is_file() and path.suffix.lower() in _NESTED_TRACE_SUFFIXES:
                take(path)
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        folded = path.name.lower()
        if folded.startswith(_TRACE_PREFIXES) or path.suffix.lower() == ".mct1":
            take(path)
    return grouped


def _is_mct1(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"MCT1"
    except OSError:
        return False


def _mct1_jsonl(paths: Iterable[Path]) -> str:
    lines: list[str] = []
    for path in paths:
        trace = read_trace(path)
        for record in trace.get("records") or []:
            layer = int(record["layer"])
            for expert in record.get("ids") or []:
                lines.append(json.dumps({"layer": layer, "expert": int(expert)}))
    if not lines:
        raise HeatmapError("MCT1 trace has no expert ids")
    return "\n".join(lines) + "\n"


def heatmap_from_trace_files(paths: list[Path], domain: str) -> tuple[dict[str, float], dict]:
    """Build one domain map from router text or an MCT1 file. Scores are shares of that file."""
    mct1 = [path for path in paths if _is_mct1(path)]
    other = [path for path in paths if path not in mct1]
    with tempfile.TemporaryDirectory(prefix="tierwise-mct1-") as tmp:
        build_paths = list(other)
        if mct1:
            dest = Path(tmp) / f"{domain}.jsonl"
            dest.write_text(_mct1_jsonl(mct1), encoding="utf-8")
            build_paths.append(dest)
        if not build_paths:
            raise HeatmapError(f"no router trace for domain {domain}")
        built, stats = build_heatmap(build_paths, domain)
    return built[domain], stats


def compact_placement(placement: dict, plan: dict) -> dict:
    tiers = []
    for tier in placement.get("tiers") or []:
        tiers.append(
            {
                "level": tier.get("level"),
                "name": tier.get("name"),
                "kind": tier.get("kind"),
                "expert_count": len(tier.get("experts") or []),
                "activation_pct": tier.get("activation_pct"),
                "cumulative_activation_pct": tier.get("cumulative_activation_pct"),
                "used_bytes": tier.get("used_bytes"),
                "capacity_bytes": tier.get("capacity_bytes"),
            }
        )
    overflow = placement.get("overflow") or []
    model = plan.get("_model_name") or (plan.get("model") or {}).get("source")
    return {
        "model": model,
        "expert_bytes": placement.get("expert_bytes"),
        "estimate": True,
        "tiers": tiers,
        "overflow_count": len(overflow),
        "unplaced_activation_pct": placement.get("unplaced_activation_pct"),
    }


def summarize_captured_heatmap(
    heatmap: dict,
    *,
    domains: list[str],
    hardware: dict | None,
    plans: list[dict],
    stats: dict[str, dict] | None = None,
) -> dict:
    """Top experts plus tier counts. Expert id lists stay in the heatmap file."""
    stats = stats or {}
    tiers = None
    placement_error = None
    if hardware and plans:
        try:
            tiers = tiers_from_hardware(hardware)
        except HeatmapError as exc:
            placement_error = str(exc)
    out: dict[str, dict] = {}
    for name, experts in heatmap.items():
        top = [{"id": key, "score": score} for key, score in list(experts.items())[:_TOP_EXPERTS]]
        activation = domain_activation_summary(experts)
        entry: dict = {
            "expert_count": len(experts),
            "top_experts": top,
            "hottest": activation["hottest"],
            "top_layers": activation["top_layers"],
            "concentration": {
                "gini": activation["gini"],
                "top_share": activation["top_share"],
                "top_fraction": activation["top_fraction"],
                "layers_observed": activation["layers_observed"],
                "flat_keys": activation["flat_keys"],
                "skewed_layers": activation["skewed_layers"],
                "spread_layers": activation["spread_layers"],
                "empty_layers": activation["empty_layers"],
            },
        }
        info = stats.get(name) or {}
        if info:
            entry["records"] = info.get("records")
            entry["skipped_lines"] = info.get("skipped_lines")
        if placement_error:
            entry["placement_error"] = placement_error
        elif tiers is not None:
            placements = []
            placement_errors: list[str] = []
            for plan in plans:
                footprint = expert_footprint_bytes(plan)
                if not footprint:
                    continue
                try:
                    placed = place_experts(heatmap, name, tiers, expert_bytes=footprint)
                except HeatmapError as exc:
                    placement_errors.append(str(exc))
                    continue
                placements.append(compact_placement(placed, plan))
            if placements:
                entry["placements"] = placements
            elif placement_errors:
                entry["placement_error"] = placement_errors[0]
        out[name] = entry
    missing = [name for name in domains if name not in out]
    return {"status": "captured", "domains": out, "missing_domains": missing}


def heatmap_capture_plan(
    *,
    runner: str,
    model: str,
    prompt_file: str,
    domain: str,
    help_text: str,
    capture_root: str | Path,
    imatrix_exe: str = "",
    imatrix_help: str = "",
    nbytes: int = 0,
    force: bool = False,
) -> dict:
    """Argv for one lightweight per-domain capture. This is not a timed run.

    ``tierwise-llama-b13104-win-cuda-x64.zip`` packages ``llama-completion.exe``,
    ``llama-cli.exe``, and ``llama-server.exe``. It does not package
    ``llama-imatrix.exe``. When that executable is present anyway, it is the
    first attempt: ``--output-format gguf`` writes ``.counts`` for every expert.
    Otherwise ``LLAMA_MOE_CACHE_TRACE`` on the runner writes an MCT1 file.
    The cache only traces layers whose experts are host-resident, so expert
    tensors are pinned to CPU. ``--ubatch-size 32`` matches the cache
    ``max_batch``, which skips larger prompt batches.
    """
    if not _DOMAIN_NAME.fullmatch(domain):
        raise HeatmapError(f"domain {domain!r} is not a usable name")
    slug = model_slug(model)
    root = Path(capture_root)
    fragment = root / slug / f"{domain}.json"
    if fragment.is_file() and not force:
        try:
            loaded = load_heatmap(fragment)
        except HeatmapError:
            loaded = {}
        if domain in loaded:
            return {
                "skip": True,
                "attempts": [],
                "reason": "already captured",
                "domain": domain,
                "model": str(model),
                "bytes": int(nbytes),
                "fragment": str(fragment),
            }
    attempts: list[dict] = []
    imatrix_path = Path(imatrix_exe) if imatrix_exe else None
    if imatrix_path is not None and imatrix_path.is_file():
        output = root / slug / f"{domain}.imatrix.gguf"
        argv = imatrix_command(str(imatrix_path), model, prompt_file, str(output))
        if "--chunks" in (imatrix_help or ""):
            argv += ["--chunks", "4"]
        if imatrix_help:
            argv, _dropped = filter_argv_for_binary(argv, imatrix_help)
        attempts.append(
            {
                "method": "imatrix",
                "argv": argv,
                "env": {},
                "output": str(output),
                "note": (
                    "llama-imatrix --output-format gguf --no-ppl writes per-layer "
                    ".counts tensors for every expert."
                ),
            }
        )
    help_body = help_text or ""
    if "--moe-cache-mib" in help_body:
        output = root / slug / f"{domain}.mct1"
        argv = [
            runner,
            "-m",
            model,
            "-ngl",
            "99",
            "--fit",
            "off",
            "-c",
            str(HEATMAP_CTX),
            "-n",
            str(HEATMAP_N_PREDICT),
            "-f",
            prompt_file,
            "--moe-cache-mib",
            str(HEATMAP_CACHE_MIB),
            "-ot",
            _EXPERT_CPU_OT,
        ]
        if "--ubatch-size" in help_body:
            argv += ["--ubatch-size", str(HEATMAP_UBATCH)]
        elif re.search(r"(?:^|\s)-ub(?:\s|,|$)", help_body):
            argv += ["-ub", str(HEATMAP_UBATCH)]
        for flag in noninteractive_flags(help_body):
            if flag not in argv:
                argv.append(flag)
        argv, _dropped = filter_argv_for_binary(argv, help_body)
        attempts.append(
            {
                "method": "mct1",
                "argv": argv,
                "env": {HEATMAP_TRACE_ENV: str(output)},
                "output": str(output),
                "note": (
                    "LLAMA_MOE_CACHE_TRACE is the MCT1 writer in llama-moe-cache.cpp "
                    "on the shipped llama-completion.exe. "
                    "tierwise-llama-b13104-win-cuda-x64.zip does not include llama-imatrix.exe. "
                    "Expert tensors are pinned to CPU with -ot so the cache can see every expert layer. "
                    "ubatch 32 matches the cache max_batch so prompt tokens are recorded. "
                    "This pass is not a timed benchmark row."
                ),
            }
        )
    reason = ""
    if not attempts:
        reason = (
            "No llama-imatrix.exe and this binary's --help does not list --moe-cache-mib, "
            "so a routing heatmap cannot be captured."
        )
    return {
        "skip": False,
        "attempts": attempts,
        "reason": reason,
        "domain": domain,
        "model": str(model),
        "bytes": int(nbytes),
        "fragment": str(fragment),
    }


def _heatmap_absent(domains: list[str], *, patched: bool) -> dict:
    if patched:
        return {"status": "not_captured", "domains": list(domains)}
    return {"status": "not_captured_on_unpatched_binary", "domains": list(domains)}


def build_heatmap_field(
    *,
    domains: list[str],
    heatmap_path: str | None = None,
    trace_dir: str | None = None,
    hardware: dict | None = None,
    plans: list[dict] | None = None,
    help_text: str = "",
    list_devices: str = "",
) -> dict:
    """Per-domain heatmap summary, or an explicit not-captured marker.

    An explicit heatmap file wins. Otherwise router traces under ``trace_dir``
    are aggregated with ``heatmap.build_heatmap``. With neither, a patched
    binary (``pci=`` or ``--moe-cache-seed``) is ``not_captured``. The
    unpatched status is only for a binary that does not advertise the series.
    """
    plans = list(plans or [])
    if heatmap_path:
        loaded = load_heatmap(heatmap_path)
        summary = summarize_captured_heatmap(
            loaded, domains=domains, hardware=hardware, plans=plans
        )
        summary["source"] = "heatmap"
        summary["path"] = str(heatmap_path)
        return summary
    found = discover_router_traces(trace_dir)
    if not found:
        return _heatmap_absent(
            domains, patched=binary_advertises_patches(help_text, list_devices)
        )
    loaded: dict[str, dict[str, float]] = {}
    errors: dict[str, str] = {}
    stats: dict[str, dict] = {}
    for domain, paths in found.items():
        try:
            experts, info = heatmap_from_trace_files(paths, domain)
        except (HeatmapError, TraceError, OSError, ValueError) as exc:
            errors[domain] = str(exc)
            continue
        loaded[domain] = experts
        stats[domain] = info
    if not loaded:
        return {
            "status": "captured",
            "source": "router_trace",
            "domains": {name: {"error": message} for name, message in errors.items()},
            "missing_domains": [name for name in domains if name not in errors],
        }
    summary = summarize_captured_heatmap(
        loaded, domains=domains, hardware=hardware, plans=plans, stats=stats
    )
    for name, message in errors.items():
        summary["domains"][name] = {"error": message}
    summary["source"] = "router_trace"
    return summary


def _heatmap_markdown(heatmap: dict | None) -> str | None:
    if not heatmap:
        return None
    status = heatmap.get("status")
    if status == "not_captured_on_unpatched_binary":
        return "Heatmap: not captured on this binary. See RESULTS.json meta.heatmap."
    if status == "not_captured":
        return (
            "Heatmap: not captured. This binary can record MoE routing, "
            "but this run has no heatmap file. See RESULTS.json meta.heatmap."
        )
    if status != "captured":
        return None
    domains = heatmap.get("domains")
    count = len(domains) if isinstance(domains, dict) else 0
    noun = "domain" if count == 1 else "domains"
    return (
        f"Heatmap: captured for {count} {noun}. "
        "Tier placement is in RESULTS.json meta.heatmap."
    )


def _heatmap_section(heatmap: dict | None) -> list[str]:
    """Concise per-domain layer and concentration table for RESULTS.md."""
    if not heatmap or heatmap.get("status") != "captured":
        return []
    domains = heatmap.get("domains")
    if not isinstance(domains, dict) or not domains:
        return []
    lines = [
        "## Expert heatmap",
        "",
        "Shares are activation mass within the domain, not tokens/s. "
        "Top layers sum per-layer expert shares. Gini near 1 is concentrated.",
        "",
        "AA category is the public Artificial Analysis capability taxonomy for that prompt. "
        "It is an upstream reference only, not a local quality score and not an AA measurement. "
        "custom means the prompt was loaded from a user folder and has no AA category.",
        "",
        "| domain | AA category | experts | layers | gini | top 20% | skewed | hottest | top layers |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for name, entry in domains.items():
        if not isinstance(entry, dict):
            continue
        category = domain_aa_category(str(name))
        if entry.get("error") and "expert_count" not in entry:
            detail = str(entry.get("error") or "").replace("|", "/")
            lines.append(f"| {name} | {category} |  |  |  |  |  | {detail} |  |")
            continue
        conc = entry.get("concentration") or {}
        hottest = entry.get("hottest") or {}
        if hottest.get("id") is None:
            hot = ""
        else:
            hot = f"{hottest.get('id')} {_cell(hottest.get('score'))}"
        layer_bits = []
        for item in entry.get("top_layers") or []:
            layer_bits.append(f"L{item.get('layer')} {_cell(item.get('score'))}%")
        if layer_bits:
            layers_cell = ", ".join(layer_bits)
        elif conc.get("flat_keys"):
            layers_cell = "flat keys"
        else:
            layers_cell = ""
        lines.append(
            "| {name} | {category} | {experts} | {layers} | {gini} | {share} | {skew} | {hot} | {top} |".format(
                name=name,
                category=category,
                experts=_cell(entry.get("expert_count")),
                layers=_cell(conc.get("layers_observed")),
                gini=_cell(conc.get("gini")),
                share=_cell(conc.get("top_share")),
                skew=_cell(conc.get("skewed_layers")),
                hot=hot,
                top=layers_cell,
            )
        )
    missing = heatmap.get("missing_domains") or []
    if missing:
        lines.append("")
        lines.append("Missing domains: " + ", ".join(str(name) for name in missing) + ".")
    lines.append("")
    return lines


def build_results(
    rows: list[dict],
    *,
    patches: dict,
    notes: list[str] | None = None,
    hardware: dict | None = None,
    runner: str = "",
    version_text: str = "",
    help_text: str = "",
    list_devices: str = "",
    repo_commit: str | None = None,
    domains: str | None = None,
    heatmap_path: str | None = None,
    trace_dir: str | None = None,
    plans: list[dict] | None = None,
    generated_at: str | None = None,
    telemetry: dict | None = None,
) -> tuple[str, dict]:
    """Markdown for a person, and the JSON document for an agent.

    The JSON keeps measurements that were already on ``rows``. It does not
    fill tokens/s. Heatmap scores are copied from a heatmap file or from the
    share of a router trace. Tier bytes are probed capacities or the plan's
    per-expert size, and ``estimate`` stays true.
    """
    rows = order_bench_rows(list(rows))
    domain_names = resolve_domain_names(domains, rows)
    heatmap = build_heatmap_field(
        domains=domain_names,
        heatmap_path=heatmap_path,
        trace_dir=trace_dir,
        hardware=hardware,
        plans=plans,
        help_text=help_text,
        list_devices=list_devices,
    )
    meta = {
        "generated_at": generated_at or utc_now(),
        "repo_commit": normalize_commit(repo_commit),
        "llama_runner": normalize_runner(runner),
        "llama_version": parse_llama_version(version_text),
        "patched_capabilities": patched_capabilities(help_text, list_devices, rows=rows),
        "hardware_fingerprint": (hardware or {}).get("fingerprint") if hardware else None,
        "ram_gib": ram_gib(hardware),
        "gpus": gpu_summary(hardware),
        "prompts": list(domain_names),
        "domain_catalog": public_suite_catalog(),
        "domain_catalog_note": DOMAIN_CATALOG_NOTE,
        "heatmap": heatmap,
        "telemetry": normalize_telemetry_meta(telemetry),
    }
    text = render_summary(rows, patches=patches, notes=notes, heatmap=heatmap)
    payload = {
        "meta": meta,
        "domains": domain_results(rows, domain_names),
        "rows": rows,
        "patches": patches,
    }
    return text, payload


def render_summary(
    rows: list[dict],
    *,
    patches: dict,
    notes: list[str] | None = None,
    heatmap: dict | None = None,
) -> str:
    lines = [
        "# Windows laptop bench (measured by llama-cli on this machine)",
        "",
        "Prompt and generation tokens/s below are parsed from the llama-cli log.",
        "load (s) is llama.cpp load time. compute (s) is llama.cpp total time "
        "(prompt eval plus generation). wall s is the process clock, including load.",
        "The cost-model column is expert-read microseconds per token from TierWiseAI.",
        "Those are different units. A smaller microsecond estimate is not a tok/s prediction.",
        "A repacked row notes the hot-coverage percent that fit with zero host fallback. "
        "A VRAM-budget pack notes that budget in MiB, then the percent when it was recorded.",
        "A repacked-draft row is that same hot/cold GGUF plus a VRAM-resident draft model. "
        "drafted, accepted, and acceptance_rate are copied from the llama-completion log when it prints them. "
        "GPU telemetry uses the same 1 Hz sample windows as repacked.",
        "Avg W, peak temperature, and tok/W are 1 Hz GPU telemetry over that row's sample windows. "
        "An em dash means the logger was off or that window had no reading.",
        "",
        patches.get("note", ""),
        "",
    ]
    heat_line = _heatmap_markdown(heatmap)
    if heat_line:
        lines.append(heat_line)
        lines.append("")
    lines.extend(_heatmap_section(heatmap))
    lines.append(
        "| model | prompt | mode | status | wall s | load (s) | compute (s) | prompt tok/s | gen tok/s | VRAM peak MiB | host-fallback log | expert µs estimate | Avg W | Peak °C | Tok/W |"
    )
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            "| {model} | {prompt_name} | {mode} | {status} | {wall} | {load_s} | {compute_s} | {prompt_tps} | {gen_tps} | {vram} | {fallback} | {estimate} | {avg_w} | {peak_c} | {tok_w} |".format(
                model=row.get("model", ""),
                prompt_name=row.get("prompt_name", ""),
                mode=_mode_label(row),
                status=row.get("status") or "",
                wall=_cell(row.get("wall_s")),
                load_s=_cell(row.get("load_s")),
                compute_s=_cell(row.get("compute_s")),
                prompt_tps=_cell(row.get("prompt_tokens_per_second")),
                gen_tps=_cell(row.get("gen_tokens_per_second")),
                vram=_cell(row.get("vram_peak_mib")),
                fallback="yes" if row.get("host_fallback_seen") else "no",
                estimate=_cell(row.get("expert_us_estimate")),
                avg_w=_efficiency_cell(row, "avg_power_w"),
                peak_c=_efficiency_cell(row, "peak_temp_c"),
                tok_w=_efficiency_cell(row, "tok_per_watt"),
            )
        )
    lines.extend(_retry_section(rows))
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in notes]
    lines.append("")
    return "\n".join(lines)


def _retry_section(rows: list[dict]) -> list[str]:
    """List every row that needed a transient CUDA retry. Nothing is hidden."""
    retried = [row for row in rows if (row.get("retry_count") or 0) > 0]
    if not retried:
        return []
    out = [
        "",
        "## Transient CUDA retries",
        "",
        "These rows hit a transient Windows CUDA start-up failure and were retried once after a pause. "
        "The failed attempts are in retried_attempts[] in RESULTS.json and are excluded from the medians and telemetry.",
        "",
        "| model | prompt | mode | status | retries | reasons |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for row in retried:
        out.append(
            "| {model} | {prompt} | {mode} | {status} | {count} | {reasons} |".format(
                model=row.get("model", ""),
                prompt=row.get("prompt_name", ""),
                mode=row.get("mode", ""),
                status=row.get("status") or "",
                count=row.get("retry_count"),
                reasons=", ".join(str(r) for r in (row.get("retry_reasons") or [])),
            )
        )
    return out


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _efficiency_value(row: dict, key: str):
    block = row.get("efficiency")
    if isinstance(block, dict) and block.get(key) is not None:
        return block.get(key)
    if key == "avg_power_w" and row.get("avg_watts") is not None:
        return row.get("avg_watts")
    if key == "joules_per_token" and row.get("j_per_token") is not None:
        return row.get("j_per_token")
    return row.get(key)


def _efficiency_cell(row: dict, key: str) -> str:
    """Avg W, peak temperature, and tok/W. A dash means the reading is absent."""
    value = _efficiency_value(row, key)
    if value is None or isinstance(value, bool):
        return "\u2014"
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return str(value)


# Files in models\ that are never a base model for -m. A repacked output is
# repack-<model>-<domain>.gguf under results\, but a copy in models\ is skipped too.
_NOT_BASE_PREFIXES = ("repack-", "mmproj-", "mtp-", "dflash-", "eagle3-", "dspark-", "imatrix")
_NOT_BASE_MARKERS = (".cold", ".weight.cold", ".partial", ".tmp", ".part")


def _split_model_label(name: str) -> str:
    from tierwiseai.gguf_model import split_shard_name

    info = split_shard_name(name)
    if info is None:
        return name
    return f"{info['prefix']}.gguf"


def model_filter_patterns(spec) -> list[str]:
    """Comma- or space-separated wildcards. Empty means every model."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        parts: list[str] = []
        for item in spec:
            parts.extend(model_filter_patterns(item))
        return parts
    return [part.strip() for part in re.split(r"[,;]", str(spec)) if part.strip()]


def matches_model_filter(name: str, patterns: list[str]) -> bool:
    """Case-insensitive wildcard match on the file name or the split base name.

    A pattern with no wildcard matches as a substring, so ``Qwen4`` and
    ``*Qwen4*`` both select Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.
    """
    import fnmatch

    if not patterns:
        return True
    names = {name.lower(), _split_model_label(name).lower()}
    for pattern in patterns:
        pat = pattern.lower()
        if not any(ch in pat for ch in "*?["):
            pat = f"*{pat}*"
        if any(fnmatch.fnmatchcase(candidate, pat) for candidate in names):
            return True
    return False


def discover_models(
    models_dir: str | Path,
    *,
    model_filter=None,
    exclude: Iterable[str] = (),
) -> dict:
    """Base GGUFs in ``models_dir`` for bench.ps1, sorted by name.

    A numbered split counts once, through shard 1. Shards 2..N are skipped
    because llama.cpp opens them from shard 1. Repacked outputs, ``.cold``
    files, mmproj/MTP/DFlash sidecars, and ``exclude`` paths (the -DraftModel)
    are skipped with a reason. ``bytes`` is the sum of every present shard.
    """
    from tierwiseai.gguf_model import split_shard_name, split_shard_paths

    root = Path(models_dir)
    patterns = model_filter_patterns(model_filter)
    excluded = {re.split(r"[\\/]", str(item).strip())[-1].lower() for item in exclude if str(item).strip()}
    models: list[dict] = []
    skipped: list[dict] = []
    if not root.is_dir():
        return {"models_dir": str(root), "filter": patterns, "models": [], "skipped": [], "filtered_out": []}
    filtered_out: list[str] = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        name = path.name
        lower = name.lower()
        if not path.is_file() or not lower.endswith(".gguf"):
            continue
        info = split_shard_name(name)
        if info is not None and info["index"] > 1:
            skipped.append({"file": name, "reason": f"split shard {info['index']} of {info['count']}; loaded through shard 1"})
            continue
        if lower in excluded:
            skipped.append({"file": name, "reason": "draft model (-DraftModel)"})
            continue
        if lower.startswith(_NOT_BASE_PREFIXES) or any(marker in lower for marker in _NOT_BASE_MARKERS):
            skipped.append({"file": name, "reason": "not a base model (repacked output, sidecar, or partial file)"})
            continue
        if not matches_model_filter(name, patterns):
            filtered_out.append(name)
            continue
        shards = [path]
        missing: list[str] = []
        if info is not None and info["count"] > 1:
            shards = []
            for shard in split_shard_paths(path):
                if shard.is_file():
                    shards.append(shard)
                else:
                    missing.append(str(shard))
        total = sum(int(shard.stat().st_size) for shard in shards)
        models.append(
            {
                "path": str(path),
                "name": name,
                "label": _split_model_label(name),
                "bytes": int(path.stat().st_size),
                "total_bytes": int(total),
                "shards": [str(shard) for shard in shards],
                "missing_shards": missing,
            }
        )
    return {
        "models_dir": str(root),
        "filter": patterns,
        "models": models,
        "skipped": skipped,
        "filtered_out": filtered_out,
    }


def write_plan(hardware_path: str, model_path: str, out_path: str) -> dict:
    """Build a TierWiseAI plan for the laptop. Empty profile: no invented skew."""
    import json
    from pathlib import Path

    from tierwiseai.gguf_model import read_gguf
    from tierwiseai.planner import build_plan
    from tierwiseai.profile import empty_profile

    hardware = read_json(hardware_path)
    model = read_gguf(model_path)
    plan = build_plan(hardware, model, empty_profile(), calibration=None, n_ctx=2048, n_parallel=1)
    Path(out_path).write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Windows laptop bench helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--hardware", required=True)
    plan.add_argument("--model", required=True)
    plan.add_argument("--out", required=True)
    commands = sub.add_parser("commands")
    commands.add_argument("--plan", required=True)
    commands.add_argument("--llama-cli", required=True)
    commands.add_argument("--hardware")
    commands.add_argument("--prompt-file")
    commands.add_argument("--help-file")
    commands.add_argument("--n-predict", type=int, default=512)
    commands.add_argument("--out", required=True)
    parse_log = sub.add_parser("parse-log")
    parse_log.add_argument("--log", required=True)
    parse_log.add_argument("--out", required=True)
    parse_log.add_argument("--exit-code", default=None, help="process exit code, for transient CUDA failure detection")
    classify = sub.add_parser("classify-failure")
    classify.add_argument("--log", required=True)
    classify.add_argument("--exit-code", default=None)
    choose = sub.add_parser("select-runner")
    choose.add_argument("--list", required=True)
    patches = sub.add_parser("patches")
    patches.add_argument("--help-file", required=True)
    patches.add_argument("--list-file", required=True)
    patches.add_argument("--out", required=True)
    gate = sub.add_parser("repack-gate")
    gate.add_argument("--help-file", required=True)
    gate.add_argument("--list-file", required=True)
    gate.add_argument("--architecture", required=True)
    gate.add_argument("--out", required=True)
    ladder = sub.add_parser("coverage-ladder")
    ladder.add_argument("--start", type=float, default=0.80)
    ladder.add_argument("--out", required=True)
    mct1 = sub.add_parser("mct1-path")
    mct1.add_argument("--capture-root", required=True)
    mct1.add_argument("--model", required=True)
    mct1.add_argument("--domain", required=True)
    discover = sub.add_parser("discover-models")
    discover.add_argument("--models-dir", required=True)
    discover.add_argument("--filter", action="append", default=[])
    discover.add_argument("--exclude", action="append", default=[])
    discover.add_argument("--out", required=True)
    draft = sub.add_parser("draft-invocation")
    draft.add_argument("--help-file", required=True)
    draft.add_argument("--draft-model", required=True)
    draft.add_argument("--draft-max", type=int, required=True)
    draft.add_argument("--gpu-layers", type=int, default=99)
    draft.add_argument("--out", required=True)
    cache = sub.add_parser("select-cache")
    cache.add_argument("--rows", default="")
    cache.add_argument("--results", default="")
    cache.add_argument("--out", required=True)
    cache.add_argument("--n-predict", type=int, required=True)
    cache.add_argument("--repeat", type=int, required=True)
    cache.add_argument("--hot-coverage", default="0.80")
    cache.add_argument("--vram-budget-mib", default="")
    cache.add_argument("--draft-model", default="")
    cache.add_argument("--draft-max", default="")
    cache.add_argument("--force-mode", action="append", default=[])
    cache.add_argument("--force", action="store_true")
    abba = sub.add_parser("abba", help="pair an ABBA or ABBA+BAAB session from saved timings")
    abba.add_argument("--mode", default="abba", choices=("abba", "abba+baab"))
    abba.add_argument("--config-a", required=True)
    abba.add_argument("--config-b", required=True)
    abba.add_argument("--measurements", required=True, help="JSON list of run timings in session order")
    abba.add_argument("--out", required=True)
    abba.add_argument("--power-limit-w", type=float, default=None)
    abba.add_argument("--enforced-power-limit-w", type=float, default=None)
    abba.add_argument(
        "--query-power-limits",
        action="store_true",
        help="fill empty caps from one nvidia-smi / NVML query",
    )
    timings = sub.add_parser("summary")
    timings.add_argument("--rows", required=True)
    timings.add_argument("--patches", required=True)
    timings.add_argument("--notes")
    timings.add_argument("--hardware")
    timings.add_argument("--runner", default="")
    timings.add_argument("--version-file")
    timings.add_argument("--help-file")
    timings.add_argument("--list-file")
    timings.add_argument("--repo-commit", default="")
    timings.add_argument("--domains", default="")
    timings.add_argument("--heatmap")
    timings.add_argument("--trace-dir")
    timings.add_argument("--plan", action="append")
    timings.add_argument("--generated-at", default="")
    timings.add_argument("--telemetry", help="meta.telemetry JSON from tierwiseai.telemetry summarize")
    timings.add_argument("--out-md", required=True)
    timings.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "plan":
        write_plan(args.hardware, args.model, args.out)
        return 0
    if args.cmd == "commands":
        plan = read_json(args.plan)
        help_text = read_text(args.help_file) if args.help_file else ""
        hardware = read_json(args.hardware) if args.hardware else None
        payload = bench_commands(
            plan,
            args.llama_cli,
            hardware=hardware,
            prompt_file=args.prompt_file,
            help_text=help_text,
            n_predict=args.n_predict,
        )
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "parse-log":
        text = read_text(args.log)
        parsed = parse_llama_timings(text)
        parsed["transient_failure"] = classify_transient_failure(text, args.exit_code)
        Path(args.out).write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "classify-failure":
        reason = classify_transient_failure(read_text(args.log), args.exit_code)
        print(reason or "")
        return 0
    if args.cmd == "select-runner":
        paths = [line.strip() for line in read_text(args.list).splitlines() if line.strip()]
        chosen = select_runner(paths)
        if not chosen:
            return 1
        print(chosen)
        return 0
    if args.cmd == "patches":
        info = detect_patches(read_text(args.help_file), read_text(args.list_file))
        Path(args.out).write_text(json.dumps(info, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "repack-gate":
        help_text = read_text(args.help_file)
        devices = read_text(args.list_file)
        caps = patched_capabilities(help_text, devices)
        reason = repack_skip_reason(args.architecture, hot_cold=bool(caps["hot_cold_tensors"]))
        payload = {
            "run": reason is None,
            "reason": reason or "",
            "architecture": (args.architecture or "").strip().lower(),
            "hot_cold_tensors": bool(caps["hot_cold_tensors"]),
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "coverage-ladder":
        try:
            steps = coverage_ladder(args.start)
        except UserFacingError as exc:
            import sys

            print(f"error: {exc}", file=sys.stderr)
            return 2
        Path(args.out).write_text(
            json.dumps({"coverages": steps}, indent=2),
            encoding="utf-8",
        )
        return 0
    if args.cmd == "mct1-path":
        print(mct1_trace_path(args.capture_root, args.model, args.domain))
        return 0
    if args.cmd == "discover-models":
        payload = discover_models(args.models_dir, model_filter=args.filter, exclude=args.exclude)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "draft-invocation":
        try:
            payload = draft_invocation(
                read_text(args.help_file),
                args.draft_model,
                args.draft_max,
                gpu_layers=args.gpu_layers,
            )
        except ValueError as exc:
            import sys

            print(f"error: {exc}", file=sys.stderr)
            return 2
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "select-cache":
        primary = load_bench_rows(args.rows) if args.rows else []
        secondary = load_bench_rows(args.results) if args.results else []
        merged = merge_cached_sources(primary, secondary)
        chosen = select_cached_rows(
            merged,
            n_predict=args.n_predict,
            repeats=args.repeat,
            force=bool(args.force),
            force_modes=args.force_mode,
            vram_budget_mib=args.vram_budget_mib,
            hot_coverage=args.hot_coverage,
            draft_model=args.draft_model,
            draft_max=args.draft_max,
        )
        Path(args.out).write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "abba":
        import sys

        from tierwiseai.bench import run_alternating_session
        from tierwiseai.telemetry import query_nvidia_power_limits

        loaded = read_json(args.measurements)
        if isinstance(loaded, dict):
            loaded = loaded.get("runs") or loaded.get("measurements")
        if not isinstance(loaded, list):
            print("error: --measurements must be a JSON list of run timings", file=sys.stderr)
            return 2
        power_limit_w = args.power_limit_w
        enforced = args.enforced_power_limit_w
        if args.query_power_limits:
            caps = query_nvidia_power_limits()
            if power_limit_w is None:
                power_limit_w = caps.get("power_limit_w")
            if enforced is None:
                enforced = caps.get("enforced_power_limit_w")
        try:
            session = run_alternating_session(
                {"name": args.config_a},
                {"name": args.config_b},
                mode=args.mode,
                measurements=loaded,
                power_limit_w=power_limit_w,
                enforced_power_limit_w=enforced,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        Path(args.out).write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
        return 0
    rows = read_json(args.rows)
    patches_doc = read_json(args.patches)
    notes = read_json(args.notes) if args.notes else None
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(notes, str):
        notes = [notes]
    hardware = read_json(args.hardware) if args.hardware else None
    version_text = read_text(args.version_file) if args.version_file else ""
    help_text = read_text(args.help_file) if args.help_file else ""
    list_devices = read_text(args.list_file) if args.list_file else ""
    telemetry = read_json(args.telemetry) if args.telemetry else None
    plans = []
    for plan_path in args.plan or []:
        plan = read_json(plan_path)
        if isinstance(plan, dict):
            plan = dict(plan)
            plan["_model_name"] = model_name_from_plan_path(plan_path)
            plans.append(plan)
    try:
        text, payload = build_results(
            rows,
            patches=patches_doc,
            notes=notes,
            hardware=hardware,
            runner=args.runner,
            version_text=version_text,
            help_text=help_text,
            list_devices=list_devices,
            repo_commit=args.repo_commit,
            domains=args.domains,
            heatmap_path=args.heatmap,
            trace_dir=args.trace_dir,
            plans=plans,
            generated_at=args.generated_at or None,
            telemetry=telemetry,
        )
    except HeatmapError as exc:
        import sys

        print(f"error: {exc}", file=sys.stderr)
        return 2
    Path(args.out_md).write_text(text, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
