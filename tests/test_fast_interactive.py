"""Opt-in --fast-interactive preset. Defaults must stay byte-identical."""

import json
from pathlib import Path

import pytest

from tierwiseai.cli import main
from tierwiseai.fast_interactive import apply_fast_interactive, fast_interactive_argv
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_mock

from test_qwen4_split_and_discovery import PREFIX, _ple_shard, _qwen4_shard1
from tierwiseai.gguf_model import read_gguf
from tierwiseai.profile import mock_profile

REPACKED = [
    "llama-server", "-m", "repack-Qwen4-agentic.gguf", "--ple", "ple.gguf",
    "-ngl", "99", "--fit", "off", "--load-mode", "none",
    "-ot", r"\.weight\.cold$=CPU", "-c", "2048", "--parallel", "1",
]


def _plan(argv=None):
    argv = list(argv or REPACKED)
    return {"argv": argv, "command": " ".join(argv), "warnings": [], "model": {"architecture": "qwen4exp"}}


def _ot(argv):
    return argv[argv.index("-ot") + 1]


def test_preset_sets_mmap_mtp2_and_cpu_mtp_experts_in_one_ot():
    out = apply_fast_interactive(_plan(), mtp_blocks=[40])
    argv = out["argv"]
    assert argv[argv.index("--load-mode") + 1] == "mmap"
    assert argv.count("-ot") == 1
    assert _ot(argv) == r"\.weight\.cold$=CPU,blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
    assert argv[argv.index("--spec-draft-n-max") + 1] == "2"
    assert out["fast_interactive"]["repacked_model"] is True
    assert any("33673" in w for w in out["warnings"])
    assert any("did not repeat the same greedy text" in w for w in out["warnings"])


def test_preset_does_not_mutate_input_and_is_idempotent():
    plan = _plan()
    before = json.dumps(plan, sort_keys=True)
    once = apply_fast_interactive(plan, mtp_blocks=[40])
    twice = apply_fast_interactive(once, mtp_blocks=[40])
    assert json.dumps(plan, sort_keys=True) == before
    assert twice["argv"] == once["argv"]


def test_preset_caps_drafts_at_two():
    argv, info = fast_interactive_argv(REPACKED, mtp_blocks=[40], drafts=5)
    assert info["spec_draft_n_max"] == 2
    assert argv[argv.index("--spec-draft-n-max") + 1] == "2"


def test_model_without_mtp_gets_mmap_only():
    out = apply_fast_interactive(_plan(), mtp_blocks=[])
    argv = out["argv"]
    assert argv[argv.index("--load-mode") + 1] == "mmap"
    assert "--spec-type" not in argv and "--spec-draft-n-max" not in argv
    assert _ot(argv) == r"\.weight\.cold$=CPU"


def test_non_repacked_command_is_flagged_unverified():
    argv = ["llama-server", "-m", "m.gguf", "-ngl", "all", "--fit", "off"]
    out = apply_fast_interactive(_plan(argv), mtp_blocks=[40])
    assert any("does not look like" in w for w in out["warnings"])
    assert out["argv"].count("-ot") == 1


def test_build_plan_default_is_unchanged_and_opt_in_applies(tmp_path: Path):
    shard = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(shard)
    _ple_shard(tmp_path / f"{PREFIX}-00002-of-00002.gguf")
    model = read_gguf(shard)
    base = build_plan(probe_mock(), model, mock_profile(), calibration=None)
    same = build_plan(probe_mock(), model, mock_profile(), calibration=None, fast_interactive=False)
    assert base["argv"] == same["argv"]
    assert "fast_interactive" not in base
    assert "--spec-type" not in base["argv"]
    fast = build_plan(probe_mock(), model, mock_profile(), calibration=None, fast_interactive=True)
    assert fast["argv"][fast["argv"].index("--load-mode") + 1] == "mmap"
    assert "--spec-type" in fast["argv"]
    assert "blk\\.2\\.ffn_" in _ot(fast["argv"])  # synthetic file: block_count 3, nextn 1
    assert fast["argv"].count("-ot") == 1


def _write_plan(tmp_path: Path, plan: dict) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def test_serve_default_output_is_unchanged(tmp_path: Path, capsys):
    plan = _plan()
    path = _write_plan(tmp_path, plan)
    assert main(["serve", "--plan", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == plan["command"]
    assert "--fast-interactive" not in out


def test_serve_fast_interactive_prints_preset(tmp_path: Path, capsys):
    path = _write_plan(tmp_path, _plan())
    out_json = tmp_path / "serve.json"
    assert main(["serve", "--plan", str(path), "--fast-interactive", "-o", str(out_json)]) == 0
    captured = capsys.readouterr()
    command = captured.out.splitlines()[0]
    assert "--load-mode mmap" in command
    assert "--spec-type draft-mtp --spec-draft-n-max 2" in command
    assert "blk" in command and "assuming blk.40" in captured.err
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["argv"][doc["argv"].index("--load-mode") + 1] == "mmap"


def test_serve_fast_interactive_reads_mtp_block_from_model(tmp_path: Path, capsys):
    shard = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(shard)
    _ple_shard(tmp_path / f"{PREFIX}-00002-of-00002.gguf")
    path = _write_plan(tmp_path, _plan())
    assert main(["serve", "--plan", str(path), "--fast-interactive", "--model", str(shard)]) == 0
    captured = capsys.readouterr()
    assert "blk" in captured.out and "assuming" not in captured.err
    assert r"blk\.2\." in captured.out


def test_serve_fast_interactive_explicit_block(tmp_path: Path, capsys):
    path = _write_plan(tmp_path, _plan())
    assert main(["serve", "--plan", str(path), "--fast-interactive", "--mtp-block", "40"]) == 0
    captured = capsys.readouterr()
    assert "assuming" not in captured.err
    assert "--spec-draft-n-max 2" in captured.out
