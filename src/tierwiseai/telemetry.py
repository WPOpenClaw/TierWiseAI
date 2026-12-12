"""1 Hz GPU efficiency telemetry.

``nvidia-smi -l 1`` writes local timestamps (``YYYY/MM/DD HH:MM:SS.fff``).
ISO-8601 stamps, with or without a timezone, are accepted too. Window checks
compare both on the machine's local clock, so a UTC ``Z`` stamp and a
naive nvidia-smi stamp for the same moment land in the same window.

Laptop ``fan.speed`` is often ``[N/A]`` or ``[Not Supported]``. Those cells
are missing readings, not zeros. AMD ``amd-smi`` / ``rocm-smi`` rows are
normalized onto the same sample dict so one summary covers an RTX 4080
Super plus R9700s.

Power for more than one GPU in the same second is summed (the rig's draw).
Temperature, fan, SM clock, and utilization are averaged across GPUs for
the mean and the hottest/fastest GPU wins the peak. ``tok_per_watt`` is
``gen_tokens_per_second / avg_power_w``. ``joules_per_token`` is
``avg_power_w / gen_tokens_per_second``. Either ratio is omitted unless
both inputs are greater than zero.

``power.limit`` and ``enforced.power.limit`` are the NVML caps nvidia-smi
reports beside ``power.draw``. A missing column, ``[N/A]``, or a failed
``nvidia-smi`` query leaves those readings empty. It does not invent a cap
and it does not change ``power.draw``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

from tierwiseai.io_util import dump_json
from tierwiseai.textio import read_json, read_text

NVIDIA_SMI_QUERY = (
    "timestamp,power.draw,temperature.gpu,fan.speed,clocks.sm,utilization.gpu,"
    "memory.used,power.limit,enforced.power.limit"
)
NVIDIA_SMI_FORMAT = "csv,noheader,nounits"

# nvidia-smi prints every GPU, then sleeps. Rows closer than this are one tick.
_BURST_GAP_S = 0.5

_NA_TEXT = re.compile(
    r"^\[?\s*(n/?a|not supported|unknown error|insufficient permissions|disabled|none)\s*\]?$",
    re.IGNORECASE,
)
_CARD_KEY = re.compile(r"(?:card|gpu|cuda)\s*:?\s*(\d+)$", re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")

_NVIDIA_FIELDS = (
    "timestamp",
    "power_w",
    "temp_c",
    "fan_pct",
    "sm_clock_mhz",
    "gpu_util_pct",
    "memory_used_mib",
    "power_limit_w",
    "enforced_power_limit_w",
)

# Header text is normalized (units and punctuation stripped) before lookup.
_HEADER_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("timestamp", ("timestamp", "time", "date")),
    (
        "power_w",
        (
            "power.draw",
            "power draw",
            "socket power",
            "socket_power",
            "average graphics package power",
            "graphics package power",
            "gpu power",
            "board power",
        ),
    ),
    (
        "temp_c",
        (
            "temperature.gpu",
            "temperature gpu",
            "temperature",
            "temp",
            "sensor edge",
            "gpu temperature",
            "gpu temp",
        ),
    ),
    ("fan_pct", ("fan.speed", "fan speed", "fan pwm", "fan usage", "fan")),
    (
        "sm_clock_mhz",
        (
            "clocks.sm",
            "clocks sm",
            "sm clock",
            "sclk clock speed",
            "sclk",
            "gfx clock",
            "gfxclk",
            "graphics clock",
        ),
    ),
    (
        "gpu_util_pct",
        (
            "utilization.gpu",
            "utilization gpu",
            "gpu use",
            "gpu utilization",
            "gfx activity",
            "graphics activity",
            "gpu activity",
        ),
    ),
    ("memory_used_mib", ("memory.used", "memory used", "vram used", "used vram", "used_vram")),
    (
        "power_limit_w",
        (
            "power.limit",
            "power limit",
            "power limit w",
            "current power limit",
        ),
    ),
    (
        "enforced_power_limit_w",
        (
            "enforced.power.limit",
            "enforced power limit",
            "enforced power limit w",
        ),
    ),
    ("gpu_index", ("gpu index", "index", "device", "card", "gpu")),
    ("vendor", ("vendor",)),
)

_METRIC_KEYS = (
    "power_w",
    "temp_c",
    "fan_pct",
    "sm_clock_mhz",
    "gpu_util_pct",
    "memory_used_mib",
    "power_limit_w",
    "enforced_power_limit_w",
)


def empty_efficiency() -> dict[str, Any]:
    """A row with no telemetry. Counts are zero and every reading is missing."""
    return {
        "samples": 0,
        "avg_power_w": None,
        "peak_power_w": None,
        "avg_temp_c": None,
        "peak_temp_c": None,
        "avg_fan_pct": None,
        "peak_fan_pct": None,
        "avg_sm_clock_mhz": None,
        "peak_sm_clock_mhz": None,
        "avg_gpu_util_pct": None,
        "tok_per_watt": None,
        "joules_per_token": None,
        "power_limit_w": None,
        "enforced_power_limit_w": None,
    }


# Headline names also stored on the row itself. ``avg_watts`` and
# ``j_per_token`` are aliases for the efficiency keys RESULTS.md reads.
_EFFICIENCY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("avg_power_w", ("avg_watts",)),
    ("peak_power_w", ("peak_watts",)),
    ("avg_temp_c", ()),
    ("peak_temp_c", ()),
    ("avg_fan_pct", ()),
    ("peak_fan_pct", ()),
    ("avg_sm_clock_mhz", ()),
    ("peak_sm_clock_mhz", ()),
    ("avg_gpu_util_pct", ()),
    ("tok_per_watt", ()),
    ("joules_per_token", ("j_per_token",)),
    ("power_limit_w", ()),
    ("enforced_power_limit_w", ()),
)
_STAMP_ON_ROW = ("avg_power_w", "peak_temp_c", "tok_per_watt", "joules_per_token", "peak_power_w")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return False
        return number == number and number not in (float("inf"), float("-inf"))
    return False


def _sample_count(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value) if value > 0 else 0
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return 0
        return int(number) if number > 0 else 0
    return 0


def efficiency_has_reading(block: dict | None) -> bool:
    """True when a telemetry object has a sample count or any real reading."""
    if not isinstance(block, dict):
        return False
    if _sample_count(block.get("samples")) > 0:
        return True
    for canonical, aliases in _EFFICIENCY_ALIASES:
        for name in (canonical, *aliases):
            if _is_finite_number(block.get(name)):
                return True
    return False


def stamp_efficiency(row: dict, block: dict) -> None:
    """Store ``efficiency`` and copy the headline readings onto the row."""
    saved = dict(block)
    row["efficiency"] = saved
    for key in _STAMP_ON_ROW:
        if key in saved:
            row[key] = saved[key]
    if "avg_power_w" in saved:
        row["avg_watts"] = saved["avg_power_w"]
    if "joules_per_token" in saved:
        row["j_per_token"] = saved["joules_per_token"]


def saved_efficiency(row: dict | None) -> dict | None:
    """Readings already stored on a row, or None when this row has none.

    Nested ``efficiency`` wins. Top-level ``avg_power_w`` / ``avg_watts``,
    ``peak_temp_c``, ``tok_per_watt``, and ``joules_per_token`` / ``j_per_token``
    still count when the nested object was dropped.
    """
    if not isinstance(row, dict):
        return None
    block = row.get("efficiency")
    if isinstance(block, dict) and efficiency_has_reading(block):
        return dict(block)
    lifted: dict[str, Any] = {}
    for canonical, aliases in _EFFICIENCY_ALIASES:
        for name in (canonical, *aliases):
            value = row.get(name)
            if _is_finite_number(value):
                lifted[canonical] = float(value)
                break
    if not lifted:
        return None
    merged = empty_efficiency()
    merged.update(lifted)
    count = _sample_count(row.get("telemetry_samples"))
    if count:
        merged["samples"] = count
    return merged


def row_window_signature(row: dict) -> tuple[tuple[str, str], ...]:
    """Local sample windows, so a cached row can be told from a fresh run."""
    return tuple((str(start), str(end)) for start, end in _row_windows(row))


def _bench_row_key(row: dict) -> str:
    return "|".join(str(row.get(field) or "") for field in ("model", "prompt_name", "mode"))


def overlay_saved_telemetry(rows: Iterable[dict], previous_rows: Iterable[dict]) -> list[dict]:
    """Fill missing readings from an older RESULTS.json when the windows match.

    A freshly timed row has new ``started_local`` values, so it does not pick
    up the previous run. A skipped row keeps those clocks and keeps its watts.
    """
    saved_by_key: dict[str, tuple[dict, tuple[tuple[str, str], ...]]] = {}
    for row in previous_rows:
        if not isinstance(row, dict):
            continue
        block = saved_efficiency(row)
        signature = row_window_signature(row)
        if block is None or not signature:
            continue
        saved_by_key[_bench_row_key(row)] = (block, signature)
    merged: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        current = dict(row)
        if saved_efficiency(current) is None:
            found = saved_by_key.get(_bench_row_key(current))
            if found is not None and row_window_signature(current) == found[1]:
                stamp_efficiency(current, found[0])
        merged.append(current)
    return merged


def normalize_telemetry_meta(value: dict | None) -> dict[str, Any]:
    """``meta.telemetry`` shape stored on RESULTS.json."""
    raw = value or {}
    try:
        count = int(raw.get("sample_count") or 0)
    except (TypeError, ValueError):
        count = 0
    path = raw.get("csv_path")
    if path is not None:
        path = str(path).strip() or None
    return {
        "enabled": bool(raw.get("enabled")),
        "csv_path": path,
        "sample_count": max(0, count),
    }


def parse_number(value: Any) -> float | None:
    """A metric cell. ``[N/A]``, ``[Not Supported]``, blanks, and ``N/A`` are missing."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number:
            return None
        return number
    text = str(value).strip().strip('"').strip()
    if not text or _NA_TEXT.match(text):
        return None
    match = _NUMBER.search(text.replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_gpu_index(value: Any) -> int | None:
    """``0``, ``card1``, or ``GPU 2``. A PCI address is not an index."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    text = str(value).strip()
    if not text or _NA_TEXT.match(text):
        return None
    if re.fullmatch(r"\d+", text):
        return int(text)
    match = _CARD_KEY.fullmatch(text)
    if match:
        return int(match.group(1))
    return None


def parse_timestamp(value: Any) -> datetime:
    """Local ``YYYY/MM/DD HH:MM:SS.fff`` or ISO-8601, with or without a zone."""
    if isinstance(value, datetime):
        return value
    text = str(value).strip().strip('"')
    if not text or _NA_TEXT.match(text):
        raise ValueError(f"not a timestamp: {value!r}")
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    if "T" in text or re.search(r"[+-]\d{2}:\d{2}$", text):
        return datetime.fromisoformat(text)
    for fmt in (
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"not a timestamp: {value!r}") from exc


def to_local_naive(moment: datetime) -> datetime:
    """Drop the zone after converting to the machine's local clock.

    Naive values are already local (nvidia-smi). Aware values are shifted
    so a UTC stamp compares equal to the laptop's ``Get-Date`` string.
    """
    if moment.tzinfo is None:
        return moment
    return moment.astimezone().replace(tzinfo=None)


def parse_nvidia_smi(text: str) -> list[dict]:
    """One dict per ``nvidia-smi --query-gpu=... -l 1`` row, header optional."""
    samples = _parse_csv(text, vendor="nvidia", positional=_NVIDIA_FIELDS)
    return _sort_samples(assign_gpu_indices(samples))


def parse_amd_smi(text: str) -> list[dict]:
    """``amd-smi`` JSON or ``rocm-smi`` CSV, on the same keys as NVIDIA rows."""
    body = _strip(text)
    if not body:
        return []
    if body[0] in "{[":
        return _sort_samples(_parse_amd_json(body))
    return _sort_samples(_parse_csv(body, vendor="amd", positional=None))


def parse_telemetry(text: str) -> list[dict]:
    """Pick the NVIDIA CSV parser or the AMD parser from the file contents."""
    body = _strip(text)
    if not body:
        return []
    if body[0] in "{[":
        return parse_amd_smi(body)
    head = body.splitlines()[0].lower()
    if any(token in head for token in ("socket", "sclk", "graphics package", "card0", "gfx activity")):
        return parse_amd_smi(body)
    return parse_nvidia_smi(body)


def assign_gpu_indices(samples: list[dict]) -> list[dict]:
    """Number GPUs when ``nvidia-smi`` omitted an index column.

    A 1 Hz log prints every GPU, then waits. Rows within half a second are
    one tick. A single-GPU log stays index 0, so averages are unchanged.
    """
    if any(sample.get("gpu_index") is not None for sample in samples):
        return samples
    timed = [sample for sample in samples if isinstance(sample.get("timestamp"), datetime)]
    if not timed:
        return samples
    ordered = sorted(timed, key=lambda sample: to_local_naive(sample["timestamp"]))
    bursts: list[list[dict]] = [[ordered[0]]]
    for sample in ordered[1:]:
        gap = (to_local_naive(sample["timestamp"]) - to_local_naive(bursts[-1][-1]["timestamp"])).total_seconds()
        if 0 <= gap < _BURST_GAP_S:
            bursts[-1].append(sample)
        else:
            bursts.append([sample])
    widths = [len(burst) for burst in bursts if len(burst) > 1]
    if not widths:
        for sample in samples:
            if sample.get("gpu_index") is None:
                sample["gpu_index"] = 0
        return samples
    mode, _count = Counter(widths).most_common(1)[0]
    if mode < 2:
        for sample in samples:
            if sample.get("gpu_index") is None:
                sample["gpu_index"] = 0
        return samples
    for burst in bursts:
        for index, sample in enumerate(burst):
            sample["gpu_index"] = index
    return samples


def slice_samples(samples: Iterable[dict], start: Any, end: Any) -> list[dict]:
    """Samples whose timestamp is inside the closed local window ``[start, end]``."""
    start_at = to_local_naive(parse_timestamp(start))
    end_at = to_local_naive(parse_timestamp(end))
    if end_at < start_at:
        return []
    chosen: list[dict] = []
    for sample in samples:
        moment = sample.get("timestamp")
        if not isinstance(moment, datetime):
            continue
        local = to_local_naive(moment)
        if start_at <= local <= end_at:
            chosen.append(sample)
    return chosen


def summarize_samples(samples: Iterable[dict], gen_tokens_per_second: Any = None) -> dict[str, Any]:
    """Averages and peaks. Multi-GPU power is the sum at each second."""
    rows = [sample for sample in samples if isinstance(sample, dict)]
    if not rows:
        return empty_efficiency()
    indices = {sample.get("gpu_index") for sample in rows if sample.get("gpu_index") is not None}
    if len(indices) > 1:
        stats = _summarize_multi(rows)
    else:
        stats = _summarize_one(rows)
    stats["samples"] = len(rows)
    avg_power = stats["avg_power_w"]
    gen = _positive(gen_tokens_per_second)
    if gen is not None and avg_power is not None and avg_power > 0:
        stats["tok_per_watt"] = _round(gen / avg_power)
        stats["joules_per_token"] = _round(avg_power / gen)
    return stats


def summarize_window(
    samples: Iterable[dict],
    start: Any,
    end: Any,
    gen_tokens_per_second: Any = None,
) -> dict[str, Any]:
    """Slice ``[start, end]`` and summarize that window."""
    return summarize_samples(slice_samples(samples, start, end), gen_tokens_per_second)


def annotate_rows(rows: Iterable[dict], samples: Iterable[dict], *, fill_empty: bool = True) -> list[dict]:
    """Attach ``efficiency`` for each row's sample windows.

    A resumed row keeps readings already stored on the row when this CSV has
    no samples inside that row's clocks. A window that does contain samples
    is recomputed and replaces the saved readings.
    """
    library = [sample for sample in samples if isinstance(sample, dict)]
    annotated: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        updated = dict(row)
        chosen = _samples_for_row(updated, library)
        saved = saved_efficiency(updated)
        if not chosen:
            if saved is not None:
                stamp_efficiency(updated, saved)
                annotated.append(updated)
                continue
            if fill_empty:
                updated["efficiency"] = empty_efficiency()
            annotated.append(updated)
            continue
        stamp_efficiency(updated, summarize_samples(chosen, updated.get("gen_tokens_per_second")))
        annotated.append(updated)
    return annotated


def _load_row_list(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        nested = payload.get("rows")
        if isinstance(nested, list):
            return [row for row in nested if isinstance(row, dict)]
        if "model" in payload or "mode" in payload:
            return [payload]
    return []


def summarize_files(
    *,
    rows_path: str | Path,
    out_path: str | Path,
    csv_path: str | Path | None = None,
    meta_out: str | Path | None = None,
    csv_label: str | None = None,
    enabled: bool = True,
    previous_results: str | Path | None = None,
) -> dict[str, Any]:
    """Read bench rows, attach efficiency, and optionally write ``meta.telemetry``.

    ``previous_results`` is an older RESULTS.json. Skipped rows whose clocks
    are absent from the new log keep the readings stored there.
    """
    rows = _load_row_list(read_json(rows_path))
    if previous_results:
        previous_path = Path(previous_results)
        if previous_path.is_file():
            rows = overlay_saved_telemetry(rows, _load_row_list(read_json(previous_path)))
    if not isinstance(rows, list):
        raise ValueError("rows JSON must be a list of bench rows")
    label = (csv_label or (str(csv_path) if csv_path else "")).strip() or None
    if not enabled:
        annotated = annotate_rows(rows, [], fill_empty=True)
        meta = normalize_telemetry_meta({"enabled": False, "csv_path": None, "sample_count": 0})
    else:
        text = ""
        path = Path(csv_path) if csv_path else None
        if path is not None and path.is_file():
            text = read_text(path)
        elif path is not None:
            print(f"warning: telemetry file not found: {path}", file=sys.stderr)
        samples = parse_telemetry(text) if text.strip() else []
        annotated = annotate_rows(rows, samples, fill_empty=True)
        meta = normalize_telemetry_meta(
            {"enabled": True, "csv_path": label, "sample_count": len(samples)}
        )
    dump_json(out_path, annotated)
    if meta_out:
        dump_json(meta_out, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU efficiency telemetry for bench rows")
    sub = parser.add_subparsers(dest="cmd", required=True)
    summary = sub.add_parser("summarize", help="attach efficiency to bench rows from a 1 Hz log")
    summary.add_argument("--csv", help="nvidia-smi or amd-smi telemetry file")
    summary.add_argument("--rows", required=True, help="bench rows JSON")
    summary.add_argument("--out", required=True, help="rows JSON with efficiency attached")
    summary.add_argument("--meta-out", help="write meta.telemetry JSON here")
    summary.add_argument("--csv-label", default="", help="path recorded in meta.telemetry.csv_path")
    summary.add_argument("--disabled", action="store_true", help="record telemetry as off and skip the log")
    summary.add_argument(
        "--previous-results",
        default="",
        help="RESULTS.json whose saved readings are kept when this log misses a row",
    )
    args = parser.parse_args(argv)
    if not args.disabled and not args.csv:
        print("error: --csv is required unless --disabled", file=sys.stderr)
        return 2
    try:
        summarize_files(
            rows_path=args.rows,
            out_path=args.out,
            csv_path=args.csv,
            meta_out=args.meta_out,
            csv_label=args.csv_label,
            enabled=not args.disabled,
            previous_results=args.previous_results or None,
        )
    except (OSError, ValueError, json.JSONDecodeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _strip(text: str | None) -> str:
    return (text or "").lstrip("\ufeff").strip()


def _norm_header(cell: str) -> str:
    text = cell.strip().lower().replace("_", " ")
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _map_headers(headers: list[str]) -> dict[str, int]:
    normalized = [_norm_header(cell) for cell in headers]
    used: set[int] = set()
    mapping: dict[str, int] = {}
    for field, aliases in _HEADER_ALIASES:
        wanted = {_norm_header(alias) for alias in aliases}
        for index, name in enumerate(normalized):
            if index in used or name not in wanted:
                continue
            if field == "memory_used_mib" and "%" in headers[index]:
                continue
            mapping[field] = index
            used.add(index)
            break
    return mapping


def _looks_like_header(cells: list[str]) -> bool:
    if not cells:
        return False
    try:
        parse_timestamp(cells[0])
    except ValueError:
        pass
    else:
        return False
    blob = " ".join(cells).lower()
    return any(token in blob for token in ("time", "power", "temp", "fan", "clock", "util", "device", "gpu", "sclk"))


def _parse_csv(text: str, *, vendor: str, positional: tuple[str, ...] | None) -> list[dict]:
    body = _strip(text)
    if not body:
        return []
    table = [row for row in csv.reader(StringIO(body)) if any(cell.strip() for cell in row)]
    if not table:
        return []
    mapping: dict[str, int] | None = None
    start = 0
    if _looks_like_header(table[0]):
        mapping = _map_headers(table[0])
        start = 1
    samples: list[dict] = []
    for cells in table[start:]:
        sample = _csv_row(cells, mapping=mapping, positional=positional, vendor=vendor)
        if sample is not None:
            samples.append(sample)
    return samples


def _csv_row(
    cells: list[str],
    *,
    mapping: dict[str, int] | None,
    positional: tuple[str, ...] | None,
    vendor: str,
) -> dict | None:
    stripped = [cell.strip() for cell in cells]
    if mapping:
        fields = mapping
    elif positional:
        fields = {name: index for index, name in enumerate(positional) if index < len(stripped)}
    else:
        return None

    def cell(name: str) -> str | None:
        index = fields.get(name)
        if index is None or index >= len(stripped):
            return None
        return stripped[index]

    raw_ts = cell("timestamp")
    moment: datetime | None
    if raw_ts is None:
        moment = None
    else:
        try:
            moment = parse_timestamp(raw_ts)
        except ValueError:
            return None
    if moment is None and not mapping:
        return None
    sample: dict[str, Any] = {
        "timestamp": moment,
        "power_w": parse_number(cell("power_w")),
        "temp_c": parse_number(cell("temp_c")),
        "fan_pct": parse_number(cell("fan_pct")),
        "sm_clock_mhz": parse_number(cell("sm_clock_mhz")),
        "gpu_util_pct": parse_number(cell("gpu_util_pct")),
        "memory_used_mib": parse_number(cell("memory_used_mib")),
        "power_limit_w": parse_number(cell("power_limit_w")),
        "enforced_power_limit_w": parse_number(cell("enforced_power_limit_w")),
        "gpu_index": parse_gpu_index(cell("gpu_index")) if cell("gpu_index") is not None else None,
        "vendor": vendor,
    }
    raw_vendor = cell("vendor")
    if raw_vendor and not _NA_TEXT.match(raw_vendor):
        sample["vendor"] = raw_vendor.lower()
    if sample["timestamp"] is None and all(sample[key] is None for key in _METRIC_KEYS):
        return None
    return sample


def _parse_amd_json(text: str) -> list[dict]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        samples: list[dict] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            samples.extend(_json_samples(item, None))
        return samples
    return _json_samples(data, None)


def _json_samples(data: Any, inherited: datetime | None) -> list[dict]:
    if isinstance(data, list):
        found: list[dict] = []
        for item in data:
            found.extend(_json_samples(item, inherited))
        return found
    if not isinstance(data, dict):
        return []
    timestamp = _json_timestamp(data) or inherited
    children = _gpu_children(data)
    if children is not None:
        found = []
        for index, child in enumerate(children):
            item = dict(child)
            if _json_gpu_index(item) is None:
                item["gpu"] = index
            found.extend(_json_samples(item, timestamp))
        return found
    cards = [(key, value) for key, value in data.items() if isinstance(value, dict) and _CARD_KEY.fullmatch(str(key).strip())]
    if cards and not _looks_like_gpu(data):
        found = []
        for key, child in cards:
            match = _CARD_KEY.fullmatch(str(key).strip())
            item = dict(child)
            if match is not None:
                item.setdefault("gpu", int(match.group(1)))
            found.extend(_json_samples(item, timestamp))
        return found
    if _looks_like_gpu(data):
        sample = _gpu_dict_to_sample(data, timestamp)
        return [sample] if sample else []
    return []


def _gpu_children(data: dict) -> list[dict] | None:
    for key in ("gpus", "gpu_data", "gpu"):
        child = data.get(key)
        if isinstance(child, list) and child and all(isinstance(item, dict) for item in child):
            if any(_looks_like_gpu(item) for item in child):
                return child
    return None


def _looks_like_gpu(node: dict) -> bool:
    for key in node:
        folded = str(key).lower()
        if folded in {
            "power",
            "temperature",
            "temp",
            "fan",
            "clock",
            "usage",
            "socket_power",
            "mem_usage",
            "power.draw",
            "temperature.gpu",
            "fan.speed",
            "clocks.sm",
            "utilization.gpu",
        }:
            return True
        if "power" in folded or "temperature" in folded or "fan speed" in folded or "sclk" in folded:
            return True
    return False


def _json_timestamp(node: dict) -> datetime | None:
    for key, value in node.items():
        if str(key).lower() in {"timestamp", "time", "date"} and isinstance(value, str):
            try:
                return parse_timestamp(value)
            except ValueError:
                return None
    return None


def _json_gpu_index(node: dict) -> int | None:
    for key in ("gpu", "gpu_index", "index", "device", "card"):
        if key not in node:
            continue
        parsed = parse_gpu_index(node[key])
        if parsed is not None:
            return parsed
    return None


def _gpu_dict_to_sample(node: dict, timestamp: datetime | None) -> dict | None:
    moment = _json_timestamp(node) or timestamp
    vendor = "nvidia" if any(key in node for key in ("power.draw", "clocks.sm", "temperature.gpu")) else "amd"
    raw_vendor = node.get("vendor")
    if isinstance(raw_vendor, str) and raw_vendor.strip():
        vendor = raw_vendor.strip().lower()
    sample: dict[str, Any] = {
        "timestamp": moment,
        "power_w": _power_w(node),
        "temp_c": _temp_c(node),
        "fan_pct": _fan_pct(node),
        "sm_clock_mhz": _sm_clock(node),
        "gpu_util_pct": _gpu_util(node),
        "memory_used_mib": _memory_mib(node),
        "power_limit_w": _power_limit_w(node, enforced=False),
        "enforced_power_limit_w": _power_limit_w(node, enforced=True),
        "gpu_index": _json_gpu_index(node),
        "vendor": vendor,
    }
    if sample["timestamp"] is None and all(sample[key] is None for key in _METRIC_KEYS):
        return None
    return sample


def _metric(node: Any) -> float | None:
    if isinstance(node, dict):
        if "clk" in node:
            return _metric(node.get("clk"))
        if "value" in node:
            return _metric(node.get("value"))
        return None
    if isinstance(node, list):
        nums = [number for number in (_metric(item) for item in node) if number is not None]
        if not nums:
            return None
        return max(nums)
    return parse_number(node)


def _dig(node: dict, *keys: str) -> Any:
    current: Any = node
    for key in keys:
        if not isinstance(current, dict):
            return None
        if key in current:
            current = current[key]
            continue
        found = None
        for cand, value in current.items():
            if str(cand).lower() == key.lower():
                found = value
                break
        if found is None:
            return None
        current = found
    return current


def _power_w(node: dict) -> float | None:
    for path in (
        ("power", "socket_power"),
        ("power", "average_socket_power"),
        ("power", "power_draw"),
        ("power", "gpu_power"),
        ("socket_power",),
        ("power.draw",),
        ("power_draw",),
    ):
        metric = _metric(_dig(node, *path))
        if metric is not None:
            return metric
    power = node.get("power")
    if isinstance(power, dict):
        for key, value in power.items():
            folded = str(key).lower()
            if "volt" in folded or "current" in folded or "limit" in folded:
                continue
            if "power" in folded or "socket" in folded or "draw" in folded:
                metric = _metric(value)
                if metric is not None:
                    return metric
    elif (metric := _metric(power)) is not None:
        return metric
    for key, value in node.items():
        folded = str(key).lower()
        if "power" in folded and "volt" not in folded and "limit" not in folded:
            metric = _metric(value)
            if metric is not None:
                return metric
    return None


def _power_limit_w(node: dict, *, enforced: bool) -> float | None:
    """A power cap. ``enforced`` selects ``enforced.power.limit`` over ``power.limit``."""
    sources: list[tuple[Any, Any]] = list(node.items())
    power = node.get("power")
    if isinstance(power, dict):
        sources.extend(power.items())
    for key, value in sources:
        folded = str(key).lower().replace("_", " ").replace(".", " ")
        if "limit" not in folded:
            continue
        if enforced != ("enforced" in folded):
            continue
        metric = _metric(value)
        if metric is not None:
            return metric
    return None


def query_nvidia_power_limits() -> dict[str, float | None]:
    """One nvidia-smi / NVML snapshot of the power caps.

    ``nvidia-smi`` reads these from NVML. A missing binary, a non-zero exit,
    or an ``[N/A]`` cell returns ``None`` for that cap. Draw is not queried
    here and is not invented from the cap.
    """
    empty = {"power_limit_w": None, "enforced_power_limit_w": None}
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=power.limit,enforced.power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return empty
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return empty
    text = "power.limit [W], enforced.power.limit [W]\n" + proc.stdout
    samples = parse_nvidia_smi(text)
    if not samples:
        return empty
    return {
        "power_limit_w": _round(_sum(sample.get("power_limit_w") for sample in samples)),
        "enforced_power_limit_w": _round(_sum(sample.get("enforced_power_limit_w") for sample in samples)),
    }


def _temp_c(node: dict) -> float | None:
    temp = node.get("temperature", node.get("temp"))
    if isinstance(temp, dict):
        for key in ("edge", "gpu", "junction", "hotspot", "sensor"):
            metric = _metric(_dig(temp, key))
            if metric is not None:
                return metric
    elif (metric := _metric(temp)) is not None:
        return metric
    metric = _metric(node.get("temperature.gpu"))
    if metric is not None:
        return metric
    flat = [(str(key), value) for key, value in node.items()]
    for key, value in flat:
        folded = key.lower()
        if "temp" in folded and "edge" in folded:
            metric = _metric(value)
            if metric is not None:
                return metric
    for key, value in flat:
        folded = key.lower()
        if "temp" in folded and "mem" not in folded:
            metric = _metric(value)
            if metric is not None:
                return metric
    return None


def _fan_pct(node: dict) -> float | None:
    metric = _metric(node.get("fan.speed"))
    if metric is not None:
        return metric
    fan = node.get("fan")
    if isinstance(fan, dict):
        for key in ("usage", "pwm", "percent"):
            metric = _metric(fan.get(key))
            if metric is not None:
                return metric
        speed = _metric(fan.get("speed"))
        maximum = _metric(fan.get("max"))
        if speed is not None and maximum is not None and maximum > 0 and speed > 100:
            return speed / maximum * 100.0
        if speed is not None and 0 <= speed <= 100:
            return speed
        return None
    if (metric := _metric(fan)) is not None:
        return metric
    for key, value in node.items():
        if "fan" in str(key).lower():
            metric = _metric(value)
            if metric is not None:
                return metric
    return None


def _sm_clock(node: dict) -> float | None:
    metric = _metric(node.get("clocks.sm"))
    if metric is not None:
        return metric
    clock = node.get("clock")
    if isinstance(clock, dict):
        gfx: list[float] = []
        for key, value in clock.items():
            folded = str(key).lower()
            if folded.startswith("gfx") or folded in {"sclk", "sm", "graphics"}:
                metric = _metric(value)
                if metric is not None:
                    gfx.append(metric)
        if gfx:
            return max(gfx)
    for key, value in node.items():
        folded = str(key).lower()
        if "sclk" in folded or "gfx clock" in folded or "sm clock" in folded:
            metric = _metric(value)
            if metric is not None:
                return metric
    return None


def _gpu_util(node: dict) -> float | None:
    metric = _metric(node.get("utilization.gpu"))
    if metric is not None:
        return metric
    usage = node.get("usage")
    if isinstance(usage, dict):
        for key in ("gfx_activity", "gfx", "gpu"):
            metric = _metric(_dig(usage, key))
            if metric is not None:
                return metric
    elif (metric := _metric(usage)) is not None:
        return metric
    for key, value in node.items():
        folded = str(key).lower()
        if "gpu use" in folded or "utilization" in folded or "gfx activity" in folded or "gfx_activity" in folded:
            metric = _metric(value)
            if metric is not None:
                return metric
    return None


def _memory_mib(node: dict) -> float | None:
    metric = _metric(node.get("memory.used"))
    if metric is not None:
        return metric
    for path in (
        ("mem_usage", "used_vram"),
        ("memory", "used"),
        ("vram", "used"),
        ("mem", "used_vram"),
    ):
        metric = _metric(_dig(node, *path))
        if metric is not None:
            return metric
    mem = node.get("mem_usage")
    if isinstance(mem, dict):
        for key, value in mem.items():
            folded = str(key).lower()
            if "used" in folded and "vram" in folded and "%" not in folded:
                metric = _metric(value)
                if metric is not None:
                    return metric
    return None


def _summarize_one(rows: list[dict]) -> dict[str, Any]:
    result = empty_efficiency()
    result["avg_power_w"] = _round(_mean(sample.get("power_w") for sample in rows))
    result["peak_power_w"] = _round(_peak(sample.get("power_w") for sample in rows))
    result["avg_temp_c"] = _round(_mean(sample.get("temp_c") for sample in rows))
    result["peak_temp_c"] = _round(_peak(sample.get("temp_c") for sample in rows))
    result["avg_fan_pct"] = _round(_mean(sample.get("fan_pct") for sample in rows))
    result["peak_fan_pct"] = _round(_peak(sample.get("fan_pct") for sample in rows))
    result["avg_sm_clock_mhz"] = _round(_mean(sample.get("sm_clock_mhz") for sample in rows))
    result["peak_sm_clock_mhz"] = _round(_peak(sample.get("sm_clock_mhz") for sample in rows))
    result["avg_gpu_util_pct"] = _round(_mean(sample.get("gpu_util_pct") for sample in rows))
    result["power_limit_w"] = _round(_mean(sample.get("power_limit_w") for sample in rows))
    result["enforced_power_limit_w"] = _round(_mean(sample.get("enforced_power_limit_w") for sample in rows))
    return result


def _summarize_multi(rows: list[dict]) -> dict[str, Any]:
    buckets: dict[datetime, list[dict]] = {}
    for sample in rows:
        moment = sample.get("timestamp")
        if not isinstance(moment, datetime):
            continue
        buckets.setdefault(to_local_naive(moment).replace(microsecond=0), []).append(sample)
    if not buckets:
        return _summarize_one(rows)
    power: list[float | None] = []
    temp_avg: list[float | None] = []
    temp_peak: list[float | None] = []
    fan_avg: list[float | None] = []
    fan_peak: list[float | None] = []
    clock_avg: list[float | None] = []
    clock_peak: list[float | None] = []
    util: list[float | None] = []
    limit: list[float | None] = []
    enforced: list[float | None] = []
    for group in buckets.values():
        gpus = _collapse_gpus(group)
        power.append(_sum(item["power_w"] for item in gpus))
        temp_avg.append(_mean(item["temp_c"] for item in gpus))
        temp_peak.append(_peak(item["temp_c"] for item in gpus))
        fan_avg.append(_mean(item["fan_pct"] for item in gpus))
        fan_peak.append(_peak(item["fan_pct"] for item in gpus))
        clock_avg.append(_mean(item["sm_clock_mhz"] for item in gpus))
        clock_peak.append(_peak(item["sm_clock_mhz"] for item in gpus))
        util.append(_mean(item["gpu_util_pct"] for item in gpus))
        limit.append(_sum(item["power_limit_w"] for item in gpus))
        enforced.append(_sum(item["enforced_power_limit_w"] for item in gpus))
    result = empty_efficiency()
    result["avg_power_w"] = _round(_mean(power))
    result["peak_power_w"] = _round(_peak(power))
    result["avg_temp_c"] = _round(_mean(temp_avg))
    result["peak_temp_c"] = _round(_peak(temp_peak))
    result["avg_fan_pct"] = _round(_mean(fan_avg))
    result["peak_fan_pct"] = _round(_peak(fan_peak))
    result["avg_sm_clock_mhz"] = _round(_mean(clock_avg))
    result["peak_sm_clock_mhz"] = _round(_peak(clock_peak))
    result["avg_gpu_util_pct"] = _round(_mean(util))
    result["power_limit_w"] = _round(_mean(limit))
    result["enforced_power_limit_w"] = _round(_mean(enforced))
    return result


def _collapse_gpus(group: list[dict]) -> list[dict]:
    by_gpu: dict[Any, list[dict]] = {}
    for sample in group:
        by_gpu.setdefault(sample.get("gpu_index"), []).append(sample)
    collapsed = []
    for gpu_samples in by_gpu.values():
        collapsed.append(
            {
                "power_w": _mean(sample.get("power_w") for sample in gpu_samples),
                "temp_c": _mean(sample.get("temp_c") for sample in gpu_samples),
                "fan_pct": _mean(sample.get("fan_pct") for sample in gpu_samples),
                "sm_clock_mhz": _mean(sample.get("sm_clock_mhz") for sample in gpu_samples),
                "gpu_util_pct": _mean(sample.get("gpu_util_pct") for sample in gpu_samples),
                "power_limit_w": _mean(sample.get("power_limit_w") for sample in gpu_samples),
                "enforced_power_limit_w": _mean(sample.get("enforced_power_limit_w") for sample in gpu_samples),
            }
        )
    return collapsed


def _samples_for_row(row: dict, samples: list[dict]) -> list[dict]:
    chosen: list[dict] = []
    seen: set[tuple[Any, ...]] = set()
    for start, end in _row_windows(row):
        try:
            window = slice_samples(samples, start, end)
        except ValueError:
            continue
        for sample in window:
            key = (sample.get("timestamp"), sample.get("gpu_index"), sample.get("vendor"))
            if key in seen:
                continue
            seen.add(key)
            chosen.append(sample)
    return chosen


def _row_windows(row: dict) -> list[tuple[Any, Any]]:
    raw = row.get("samples") or []
    if isinstance(raw, dict):
        raw = [raw]
    windows: list[tuple[Any, Any]] = []
    if isinstance(raw, list):
        # A sample that exited non-zero (a crash mid-load) is left out when the
        # row has at least one clean sample, so a crash window does not skew
        # Avg W or tok/W. Retried attempts live in retried_attempts[], not here.
        clean = [s for s in raw if isinstance(s, dict) and _sample_exit_ok(s)]
        if clean:
            raw = clean
        for sample in raw:
            if not isinstance(sample, dict):
                continue
            start = sample.get("started_local") or sample.get("started")
            end = sample.get("ended_local") or sample.get("ended")
            if start and end:
                windows.append((start, end))
    if not windows:
        start = row.get("started_local")
        end = row.get("ended_local")
        if start and end:
            windows.append((start, end))
    return windows


def _sample_exit_ok(sample: dict) -> bool:
    code = sample.get("exit_code")
    if code is None:
        return True
    try:
        return int(str(code).strip()) == 0
    except (TypeError, ValueError):
        return True


def _present(values: Iterable[Any]) -> list[float]:
    nums: list[float] = []
    for value in values:
        number = parse_number(value)
        if number is not None:
            nums.append(number)
    return nums


def _mean(values: Iterable[Any]) -> float | None:
    nums = _present(values)
    if not nums:
        return None
    return sum(nums) / len(nums)


def _peak(values: Iterable[Any]) -> float | None:
    nums = _present(values)
    if not nums:
        return None
    return max(nums)


def _sum(values: Iterable[Any]) -> float | None:
    nums = _present(values)
    if not nums:
        return None
    return sum(nums)


def _positive(value: Any) -> float | None:
    number = parse_number(value)
    if number is None or number <= 0:
        return None
    return number


def _round(value: float | None, places: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), places)


def _sort_samples(samples: list[dict]) -> list[dict]:
    def key(sample: dict) -> tuple:
        moment = sample.get("timestamp")
        if isinstance(moment, datetime):
            return (0, to_local_naive(moment), sample.get("gpu_index") if sample.get("gpu_index") is not None else -1)
        return (1, datetime.min, -1)

    return sorted(samples, key=key)


if __name__ == "__main__":
    raise SystemExit(main())
