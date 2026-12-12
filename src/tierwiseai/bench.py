"""Benchmark harness.

The default path writes the three llama.cpp commands and the cost-model's
expert-time estimates. It does not run llama-bench and it does not invent a
tokens/s result. If a llama-bench JSON file is passed in, measured ``avg_ts``
values are copied through and labeled measured.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tierwiseai.gguf_model import ModelShape
from tierwiseai.io_util import dump_json
from tierwiseai.planner import build_plan
from tierwiseai.profile import Profile

SESSION_OFF = "off"
SESSION_ABBA = "abba"
SESSION_ABBA_BAAB = "abba+baab"
SESSION_MODES = (SESSION_OFF, SESSION_ABBA, SESSION_ABBA_BAAB)


def expert_time_us(plan: dict) -> float:
    return float(sum(layer["time_us"] for layer in plan["layers"]))


def scenarios(hardware: dict, model: ModelShape, profile: Profile, **kwargs) -> list[dict]:
    tuned = build_plan(hardware, model, profile, policy="concentration", **kwargs)
    baseline = build_plan(hardware, model, profile, policy="cpu", **kwargs)
    contiguous = build_plan(hardware, model, profile, policy="contiguous", **kwargs)
    rows = []
    for name, plan, note in (
        (
            "baseline-frontend-experts-in-ram",
            baseline,
            "4080 (or the frontend) holds attention. Every expert tensor is pinned to CPU.",
        ),
        (
            "contiguous-three-device",
            contiguous,
            "Expert layers fill devices in layer order, ignoring concentration. Attention stays on the frontend.",
        ),
        (
            "tuned-concentration",
            tuned,
            "Spread layers go to VRAM by hits per byte. Skewed layers stay in RAM behind the MoE cache.",
        ),
    ):
        rows.append(
            {
                "name": name,
                "note": note,
                "estimate": True,
                "estimated_expert_us_per_token": expert_time_us(plan),
                "measured_avg_ts": None,
                "measured": False,
                "command": plan["command"],
                "argv": plan["argv"],
            }
        )
    if name == "tuned-concentration" and plan.get("rdna_alternate_command"):
        other = "vulkan" if plan.get("rdna_backend") != "vulkan" else "rocm"
        rows.append(
            {
                "name": f"tuned-{other}",
                "note": (
                    "Same tuned plan with RDNA device names rewritten to "
                    f"{other}. Not a measured Vulkan-versus-ROCm result."
                ),
                "estimate": True,
                "estimated_expert_us_per_token": expert_time_us(plan),
                "measured_avg_ts": None,
                "measured": False,
                "command": plan["rdna_alternate_command"],
                "argv": plan["rdna_alternate_argv"],
            }
        )
    return rows


def attach_measurements(rows: list[dict], bench_json: str | Path) -> list[dict]:
    """Copy llama-bench ``avg_ts`` onto rows in order. Does not rescale estimates."""
    data = json.loads(Path(bench_json).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("rows") or data.get("results") or []
    updated = []
    for index, row in enumerate(rows):
        copied = dict(row)
        if index < len(data) and isinstance(data[index], dict) and "avg_ts" in data[index]:
            copied["measured_avg_ts"] = float(data[index]["avg_ts"])
            copied["measured_n_prompt"] = data[index].get("n_prompt")
            copied["measured_n_gen"] = data[index].get("n_gen")
            copied["measured"] = True
        updated.append(copied)
    return updated


def report(rows: list[dict], *, executed: bool = False, session: dict | None = None) -> dict:
    payload = {
        "schema": "tierwiseai.bench.v1",
        "executed": executed,
        "estimate": any(row["estimate"] for row in rows),
        "note": (
            "estimated_expert_us_per_token sums the cost model over expert layers. "
            "It is not tokens/s and it is not a llama-bench result. "
            "measured_avg_ts is filled only from a llama-bench JSON file you supply."
            if not executed
            else "A llama-bench or server run was requested. See measured_avg_ts."
        ),
        "runs": rows,
    }
    if session is not None:
        payload["session"] = session
        payload["note"] = (
            payload["note"]
            + " session is an opt-in ABBA alternation of configs A and B. "
            "Paired deltas are B minus A. Power limits are recorded when the "
            "telemetry log or the measurement supplied them, and are omitted when missing."
        )
    return payload


def session_order(mode: str) -> list[str]:
    """Run labels for an alternating session.

    ``abba`` is A, B, B, A. ``abba+baab`` appends B, A, A, B. The two blocks
    cancel a linear drift when the pairs are averaged.
    """
    key = str(mode or "").strip().lower().replace("_", "+")
    if key in {SESSION_ABBA_BAAB, "abba-baab", "abbabaab"}:
        return ["A", "B", "B", "A", "B", "A", "A", "B"]
    if key == SESSION_ABBA:
        return ["A", "B", "B", "A"]
    raise ValueError(f"session mode must be abba or abba+baab, got {mode!r}")


def _pair_indexes(order: Sequence[str]) -> list[tuple[int, int]]:
    """``(index_a, index_b)`` inside each 4-run block, so each delta is B minus A."""
    if len(order) % 4 != 0:
        raise ValueError("an alternating session is a sequence of 4-run blocks")
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(order), 4):
        block = list(order[start : start + 4])
        if block == ["A", "B", "B", "A"]:
            pairs.append((start + 0, start + 1))
            pairs.append((start + 3, start + 2))
        elif block == ["B", "A", "A", "B"]:
            pairs.append((start + 1, start + 0))
            pairs.append((start + 2, start + 3))
        else:
            raise ValueError(f"unrecognized alternation block {block}")
    return pairs


def _config_name(config: Any, label: str) -> str:
    if isinstance(config, str):
        return config
    if isinstance(config, Mapping):
        return str(config.get("name") or config.get("mode") or label)
    return label


def _public_config(config: Any, label: str) -> dict[str, Any]:
    name = _config_name(config, label)
    if not isinstance(config, Mapping):
        return {"name": name}
    kept = {"name": name}
    for key in ("mode", "command", "note"):
        if config.get(key) not in (None, ""):
            kept[key] = config.get(key)
    return kept


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _metric(row: Mapping[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(row, Mapping):
        return None
    for key in keys:
        number = _finite(row.get(key))
        if number is not None:
            return number
    return None


def _subtract(right: float | None, left: float | None) -> float | None:
    if right is None or left is None:
        return None
    return right - left


def _mean(values: Sequence[float | None]) -> float | None:
    nums = [value for value in values if value is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def run_alternating_session(
    config_a: Any,
    config_b: Any,
    execute: Callable[..., Mapping[str, Any]] | None = None,
    *,
    mode: str = SESSION_ABBA,
    measurements: Sequence[Mapping[str, Any]] | None = None,
    power_limit_w: float | None = None,
    enforced_power_limit_w: float | None = None,
) -> dict[str, Any]:
    """Compare configs A and B in one ABBA (or ABBA+BAAB) session.

    The first time a config runs it is ``cold``. Later runs of that config are
    ``warm``. ``session_state`` is ``cold`` only for the first process in the
    session. Each pair is B minus A on generation speed and latency. Power
    limits are copied from the measurement when it has them, otherwise from
    the session arguments. A missing cap stays null.
    """
    order = session_order(mode)
    if measurements is not None and len(measurements) != len(order):
        raise ValueError(
            f"{mode} needs {len(order)} measurements in run order {order}, got {len(measurements)}"
        )
    canonical = SESSION_ABBA_BAAB if len(order) > 4 else SESSION_ABBA
    seen: set[str] = set()
    runs: list[dict[str, Any]] = []
    session_limit = _finite(power_limit_w)
    session_enforced = _finite(enforced_power_limit_w)
    for index, label in enumerate(order):
        state = "cold" if label not in seen else "warm"
        seen.add(label)
        config = config_a if label == "A" else config_b
        measured: Mapping[str, Any] | None = None
        if execute is not None:
            measured = execute(config, run_index=index, label=label, state=state)
            if not isinstance(measured, Mapping):
                raise TypeError("session runner must return a mapping of timings")
        elif measurements is not None:
            measured = measurements[index]
        limit = _metric(measured, "power_limit_w")
        enforced = _metric(measured, "enforced_power_limit_w")
        if limit is None:
            limit = session_limit
        if enforced is None:
            enforced = session_enforced
        runs.append(
            {
                "run_index": index,
                "order": index + 1,
                "config": label,
                "name": _config_name(config, label),
                "state": state,
                "session_state": "cold" if index == 0 else "warm",
                "gen_tokens_per_second": _metric(
                    measured, "gen_tokens_per_second", "gen_tok_s", "measured_avg_ts"
                ),
                "prompt_tokens_per_second": _metric(
                    measured, "prompt_tokens_per_second", "prompt_tok_s"
                ),
                "latency_s": _metric(measured, "latency_s", "wall_s", "compute_s"),
                "power_limit_w": limit,
                "enforced_power_limit_w": enforced,
            }
        )
    pairs: list[dict[str, Any]] = []
    for index_a, index_b in _pair_indexes(order):
        left = runs[index_a]
        right = runs[index_b]
        pairs.append(
            {
                "a_run": left["order"],
                "b_run": right["order"],
                "a_state": left["state"],
                "b_state": right["state"],
                "gen_tok_s_delta": _subtract(right["gen_tokens_per_second"], left["gen_tokens_per_second"]),
                "latency_s_delta": _subtract(right["latency_s"], left["latency_s"]),
                "prompt_tok_s_delta": _subtract(
                    right["prompt_tokens_per_second"], left["prompt_tokens_per_second"]
                ),
                "a_power_limit_w": left["power_limit_w"],
                "b_power_limit_w": right["power_limit_w"],
                "a_enforced_power_limit_w": left["enforced_power_limit_w"],
                "b_enforced_power_limit_w": right["enforced_power_limit_w"],
            }
        )
    return {
        "schema": "tierwiseai.abba.v1",
        "mode": canonical,
        "order": order,
        "configs": {"A": _public_config(config_a, "A"), "B": _public_config(config_b, "B")},
        "runs": runs,
        "pairs": pairs,
        "deltas": {
            "gen_tok_s_mean": _mean([pair["gen_tok_s_delta"] for pair in pairs]),
            "latency_s_mean": _mean([pair["latency_s_delta"] for pair in pairs]),
            "prompt_tok_s_mean": _mean([pair["prompt_tok_s_delta"] for pair in pairs]),
            "power_limit_w": _mean([run["power_limit_w"] for run in runs]),
            "enforced_power_limit_w": _mean([run["enforced_power_limit_w"] for run in runs]),
        },
        "measured": measurements is not None or execute is not None,
    }


def write_report(path: str | Path, payload: dict) -> None:
    dump_json(path, payload)
    csv_path = Path(path).with_suffix(".csv")
    fields = [
        "name",
        "estimate",
        "estimated_expert_us_per_token",
        "measured",
        "measured_avg_ts",
        "command",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in payload["runs"]:
            writer.writerow(row)
