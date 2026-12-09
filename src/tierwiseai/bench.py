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

from tierwiseai.gguf_model import ModelShape
from tierwiseai.io_util import dump_json
from tierwiseai.planner import build_plan
from tierwiseai.profile import Profile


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


def report(rows: list[dict], *, executed: bool = False) -> dict:
    return {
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
