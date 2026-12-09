"""End-to-end mock and live planning pipeline."""

from __future__ import annotations

from pathlib import Path

from tierwiseai.calibrate import mock_calibration
from tierwiseai.gguf_model import mock_model, read_gguf
from tierwiseai.io_util import dump_json
from tierwiseai.orchestrate import dry_run
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_mock
from tierwiseai.profile import empty_profile, load_profile, mock_profile


def run_mock(out_dir: str | Path, **plan_kwargs) -> dict:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    hardware = probe_mock()
    calibration = mock_calibration(hardware)
    model = mock_model()
    profile = mock_profile()
    plan = build_plan(
        hardware,
        model,
        profile,
        calibration=calibration,
        **plan_kwargs,
    )
    orchestration = dry_run(plan)
    dump_json(dest / "hardware.json", hardware)
    dump_json(dest / "calibration.json", calibration)
    dump_json(dest / "model.json", model.to_dict())
    dump_json(dest / "profile.json", profile.to_dict())
    dump_json(dest / "plan.json", plan)
    dump_json(dest / "orchestration.json", orchestration)
    (dest / "command.txt").write_text(plan["command"] + "\n", encoding="utf-8")
    return {"hardware": hardware, "plan": plan, "orchestration": orchestration, "out_dir": str(dest)}


def run_live_plan(
    out_dir: str | Path,
    hardware: dict,
    model_path: str,
    profile_path: str | None = None,
    calibration: dict | None = None,
    **plan_kwargs,
) -> dict:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    model = read_gguf(model_path)
    profile = load_profile(profile_path) if profile_path else empty_profile()
    plan = build_plan(hardware, model, profile, calibration=calibration, **plan_kwargs)
    orchestration = dry_run(plan)
    dump_json(dest / "hardware.json", hardware)
    dump_json(dest / "model.json", model.to_dict())
    dump_json(dest / "profile.json", profile.to_dict())
    dump_json(dest / "plan.json", plan)
    dump_json(dest / "orchestration.json", orchestration)
    (dest / "command.txt").write_text(plan["command"] + "\n", encoding="utf-8")
    return {"hardware": hardware, "plan": plan, "orchestration": orchestration, "out_dir": str(dest)}
