"""CPU-RAM cold experts, draft VRAM reservation, and repacked-draft rows."""

import re
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

from tierwiseai.bench_summary import (
    draft_invocation,
    draft_mode_label,
    parse_draft_acceptance,
)
from tierwiseai.cli import main
from tierwiseai.planner import (
    build_plan,
    estimate_cold_expert_execution,
    format_cold_compute_note,
)
from tierwiseai.profile import Profile
from tierwiseai.repack import (
    DRAFT_KV_SCRATCH_MIB,
    RepackError,
    classify_resident_bytes,
    measure_draft_vram_mib,
    pack_hot_under_budget,
    repack_gguf,
)
from tierwiseai.units import MIB
from tierwiseai.windows_bench import build_results, order_bench_rows, parse_llama_timings

ROOT = Path(__file__).resolve().parents[1]


def _write_qwen(path, n_expert=4, n_embd=4, n_ff=4):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(1)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(2)
    writer.add_embedding_length(n_embd)
    writer.add_expert_group_count(1)
    rng = np.random.default_rng(0)
    gate = rng.normal(size=(n_expert, n_embd)).astype(np.float32)
    experts = rng.normal(size=(n_expert, n_ff, n_embd)).astype(np.float32)
    bias = np.arange(n_expert, dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_inp.weight", gate)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", experts)
    writer.add_tensor("blk.0.ffn_up_exps.weight", experts + 1)
    writer.add_tensor("blk.0.ffn_down_exps.weight", experts + 2)
    writer.add_tensor("blk.0.exp_probs_b", bias)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _budget_for(layout, *, experts_kept: int, draft_bytes: int, reserve_bytes: int = 0) -> float:
    per = next(iter(layout["expert_bytes_by_layer"].values())) // 4
    total = layout["non_expert_gpu_bytes"] + reserve_bytes + draft_bytes + per * experts_kept
    return total / MIB


def test_draft_header_bytes_and_mutual_exclusion(tmp_path, monkeypatch):
    src = tmp_path / "draft.gguf"
    _write_qwen(src)
    import gguf

    def refuse_reader(*_args, **_kwargs):
        raise AssertionError("draft measurement must not construct GGUFReader")

    monkeypatch.setattr(gguf, "GGUFReader", refuse_reader)
    measured = measure_draft_vram_mib(src)
    from tierwiseai.gguf_model import _read_gguf_header

    header = _read_gguf_header(src)
    payload = sum(int(tensor.n_bytes) for tensor in header["tensors"])
    assert measured["payload_bytes"] == payload
    assert measured["kv_scratch_mib"] == DRAFT_KV_SCRATCH_MIB
    assert measured["draft_vram_bytes"] == payload + int(DRAFT_KV_SCRATCH_MIB * MIB)
    assert measured["source"] == "draft.gguf"
    assert measured["draft_vram_mib"] == pytest.approx(measured["draft_vram_bytes"] / MIB)

    with pytest.raises(RepackError, match="mutually exclusive"):
        repack_gguf(
            src,
            tmp_path / "out.gguf",
            Profile("t", "test", {0: [1, 2, 3, 4]}),
            draft_model=src,
            draft_vram_mib=8,
        )
    code = main(
        [
            "repack",
            "--model",
            str(src),
            "--profile",
            str(tmp_path / "missing.json"),
            "-o",
            str(tmp_path / "out.gguf"),
            "--draft-model",
            str(src),
            "--draft-vram-mib",
            "8",
        ]
    )
    assert code == 2


def test_vram_budget_reserves_draft_before_hot_experts(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    _write_qwen(src)
    from tierwiseai.gguf_model import _read_gguf_header

    layout = classify_resident_bytes(_read_gguf_header(src)["tensors"])
    draft_bytes = 4096
    reserve_bytes = next(iter(layout["expert_bytes_by_layer"].values())) // 4
    # Coverage wants every expert. The budget, after the draft and one expert
    # of KV reserve, holds two hot experts and no more.
    budget = _budget_for(layout, experts_kept=2, draft_bytes=draft_bytes, reserve_bytes=reserve_bytes)
    profile = Profile("t", "test", {0: [1.0, 50.0, 3.0, 2.0]})
    report = repack_gguf(
        src,
        dst,
        profile,
        hot_coverage=0.99,
        vram_budget_mib=budget,
        vram_reserve_mib=reserve_bytes / MIB,
        draft_vram_mib=draft_bytes / MIB,
        draft_max=4,
    )
    assert report["layers"]["0"]["n_hot"] == 2
    assert report["layers"]["0"]["order"][0] == 1
    assert report["draft_model"] is None
    assert report["draft_vram_mib"] == pytest.approx(draft_bytes / MIB)
    assert report["cold_compute_tier"] == "cpu_ram"
    assert report["cold_compute_mode"] == "cpu_ram"
    assert report["estimated_cold_expert_bytes"] > 0
    assert 0.0 < report["estimated_hot_fraction"] < 1.0
    assert report["estimated_gpu_bytes"] + draft_bytes <= int(round(budget * MIB))
    assert report["estimated_gpu_mib"] + report["draft_vram_mib"] <= report["vram_budget_mib"] + 1e-9
    assert report["cold_expert_estimate"]["batch_amortized_cold_read_factor"] == pytest.approx(0.25)
    assert report["cold_expert_estimate"]["prefer_cpu_ram"] is True

    named = tmp_path / "named.gguf"
    # A direct MiB value and a header measurement cannot both be set. A real
    # draft file records its basename and still respects the same budget.
    tight = _budget_for(
        layout,
        experts_kept=1,
        draft_bytes=int(measure_draft_vram_mib(src)["draft_vram_bytes"]),
    )
    named_report = repack_gguf(
        src,
        named,
        profile,
        hot_coverage=0.99,
        vram_budget_mib=tight,
        vram_reserve_mib=0,
        draft_model=src,
    )
    assert named_report["draft_model"] == "src.gguf"
    assert named_report["layers"]["0"]["n_hot"] == 1
    assert (
        named_report["estimated_gpu_mib"] + named_report["draft_vram_mib"]
        <= named_report["vram_budget_mib"] + 1e-9
    )


def test_budget_too_small_for_one_hot_expert_is_refused(tmp_path):
    src = tmp_path / "src.gguf"
    _write_qwen(src)
    from tierwiseai.gguf_model import _read_gguf_header

    layout = classify_resident_bytes(_read_gguf_header(src)["tensors"])
    per = next(iter(layout["expert_bytes_by_layer"].values())) // 4
    # One byte short of a legal hot prefix, after the draft reservation.
    budget_bytes = layout["non_expert_gpu_bytes"] + 2048 + per - 1
    with pytest.raises(RepackError, match="cannot fit one hot expert"):
        repack_gguf(
            src,
            tmp_path / "out.gguf",
            Profile("t", "test", {0: [1.0, 9.0, 1.0, 1.0]}),
            vram_budget_mib=budget_bytes / MIB,
            vram_reserve_mib=0,
            draft_vram_mib=2048 / MIB,
        )


def test_pack_hot_under_budget_keeps_a_hottest_prefix():
    layers = [
        {
            "layer": 0,
            "order": [2, 1, 0],
            "scores": [1.0, 4.0, 9.0],
            "n_expert": 3,
            "cap": 3,
            "expert_bytes": 300,
        },
        {
            "layer": 1,
            "order": [0, 1],
            "scores": [8.0, 2.0],
            "n_expert": 2,
            "cap": 2,
            "expert_bytes": 200,
        },
    ]
    # One expert per layer is 100+100. The next byte goes to layer 0 (score 4
    # beats layer 1's score 2). Two extra experts do not fit.
    chosen = pack_hot_under_budget(layers, hot_budget_bytes=300)
    assert chosen == {0: 2, 1: 1}
    with pytest.raises(RepackError, match="legal hot prefix"):
        pack_hot_under_budget(layers, hot_budget_bytes=150)


def test_cpu_cold_batch_amortization_prefers_ram_over_pcie():
    plain = estimate_cold_expert_execution(
        expert_bytes=4000,
        hot_expert_bytes=1000,
        n_expert=8,
        n_expert_used=2,
        draft_max=1,
        dram_bytes_per_s=50e9,
        pcie_bytes_per_s=16e9,
    )
    batched = estimate_cold_expert_execution(
        expert_bytes=4000,
        hot_expert_bytes=1000,
        n_expert=8,
        n_expert_used=2,
        draft_max=4,
        dram_bytes_per_s=50e9,
        pcie_bytes_per_s=16e9,
    )
    assert plain["cold_compute_mode"] == "cpu_ram"
    assert plain["estimated_cold_expert_bytes"] == 3000
    assert plain["estimated_hot_fraction"] == pytest.approx(0.25)
    assert plain["batch_amortized_cold_read_factor"] == 1.0
    assert batched["batch_amortized_cold_read_factor"] == pytest.approx(0.25)
    assert batched["draft_max"] == 4
    assert batched["cpu_ram_us_per_token"] == pytest.approx(plain["cpu_ram_us_per_token"] / 4)
    assert batched["host_fallback_us_per_token"] == pytest.approx(plain["host_fallback_us_per_token"])
    assert plain["prefer_cpu_ram"] is True
    assert plain["cpu_ram_us_per_token"] < plain["host_fallback_us_per_token"]
    note = format_cold_compute_note(plain)
    assert "CPU-side cold-expert execution is preferred" in note
    assert "host-fallback" in note
    assert "Drafting stays off unless you opt in." in note
    off = estimate_cold_expert_execution(
        expert_bytes=100,
        hot_expert_bytes=100,
        n_expert=4,
        draft_max=0,
    )
    assert off["draft_max"] == 1
    assert off["prefer_cpu_ram"] is False


def test_plan_notes_cpu_cold_without_adding_draft_flags():
    from tierwiseai.gguf_model import synthetic_moe
    from tierwiseai.probe import probe_mock
    from tierwiseai.profile import mock_profile

    plan = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    cold = plan["cold_compute"]
    assert cold["cold_compute_mode"] == "cpu_ram"
    assert cold["cold_compute_tier"] == "cpu_ram"
    assert "batch-amortized cold-expert read factor" in plan["human"]
    assert "host-fallback" in plan["human"]
    if cold["prefer_cpu_ram"]:
        assert "CPU-side cold-expert execution is preferred" in plan["human"]
    assert "--model-draft" not in plan["command"]
    assert "--draft-max" not in plan["command"]
    assert "-md" not in plan["argv"]
    opted = build_plan(
        probe_mock(),
        synthetic_moe(),
        mock_profile(),
        calibration=None,
        spec_draft_n_max=2,
    )
    assert opted["cold_compute"]["draft_max"] == 2
    assert opted["cold_compute"]["batch_amortized_cold_read_factor"] == pytest.approx(0.5)
    assert "--spec-draft-n-max" in opted["command"]


def test_bench_summary_repacked_draft_rows_and_acceptance():
    text = (
        "prompt eval time = 100.00 ms / 10 tokens ( 10.00 ms per token, 100.00 tokens per second)\n"
        "eval time = 200.00 ms / 20 tokens ( 10.00 ms per token, 50.00 tokens per second)\n"
        "llama_speculative: drafted 40 tokens, accepted 25 (62.50%)\n"
    )
    parsed = parse_llama_timings(text)
    assert parsed["drafted"] == 40
    assert parsed["accepted"] == 25
    assert parsed["acceptance_rate"] == pytest.approx(0.625)
    assert parsed["gen_tokens_per_second"] == 50.0
    bare = parse_draft_acceptance("n_drafted = 8\nn_accept = 4\nacceptance rate: 50%\n")
    assert bare["drafted"] == 8
    assert bare["accepted"] == 4
    assert bare["acceptance_rate"] == pytest.approx(0.5)
    assert parse_draft_acceptance("no draft stats")["drafted"] is None

    def row(mode, **extra):
        base = {
            "model": "q.gguf",
            "prompt_name": "coding",
            "mode": mode,
            "status": "ok",
            "wall_s": 9.0,
            "load_s": 1.0,
            "compute_s": 7.0,
            "prompt_tokens_per_second": 80.0,
            "gen_tokens_per_second": 20.0,
            "vram_peak_mib": 4000,
            "exit_code": 0,
        }
        base.update(extra)
        return base

    rows = [
        row("repacked-draft", draft_max=4, drafted=40, accepted=25, acceptance_rate=0.625, wall_s=6.0),
        row("repacked", hot_coverage=0.8),
        row("stock"),
    ]
    summary, payload = build_results(
        rows,
        patches={"note": "patched"},
        notes=["repacked-draft runs after repacked."],
        generated_at="2026-12-10T00:00:00Z",
    )
    assert [item["mode"] for item in order_bench_rows(rows)] == ["stock", "repacked", "repacked-draft"]
    assert "repacked-draft (k=4, accept 0.62)" in summary
    assert "repacked-draft row" in summary
    domain = payload["domains"]["coding"]
    draft = next(item for item in domain if item["mode"] == "repacked-draft")
    assert draft["drafted"] == 40
    assert draft["accepted"] == 25
    assert draft["acceptance_rate"] == 0.625
    assert draft["load_s"] == 1.0
    assert draft_mode_label(rows[1]) is None


def test_draft_invocation_uses_only_flags_from_help():
    help_text = "usage: llama-completion\n-md, --model-draft FNAME\n-ngld N\n--draft-max N\n"
    ready = draft_invocation(help_text, r"D:\draft.gguf", 4)
    assert ready["supported"] is True
    assert ready["argv"] == ["-md", r"D:\draft.gguf", "-ngld", "99", "--draft-max", "4"]
    long_only = "usage\n--model-draft FNAME\n--draft-max N\n"
    partial = draft_invocation(long_only, "draft.gguf", 4)
    assert partial["argv"][0] == "--model-draft"
    assert "-ngld" not in partial["argv"]
    assert "--draft-max" in partial["argv"]
    assert "Omitted unsupported draft flags: -ngld." == partial["omitted_note"]
    missing = draft_invocation("usage: llama-completion -m -ngl\n", "draft.gguf", 4)
    assert missing["supported"] is False
    assert missing["argv"] == []
    # -md must not match the tail of a longer flag that merely contains those letters.
    assert draft_invocation("--model-draft FNAME\n", "draft.gguf", 4)["argv"][0] == "--model-draft"


def test_bench_script_wires_draft_mode_with_singular_helpers():
    text = (ROOT / "scripts" / "windows" / "bench.ps1").read_text(encoding="ascii")
    assert "-DraftModel" in text
    assert "-DraftMax" in text
    assert "-RepackVramBudgetMiB" in text
    assert "repacked-draft" in text
    assert "--draft-model" in text
    assert "draft-invocation" in text
    assert "Get-DraftInvocation" in text
    assert "Get-KeptDraftRow" in text
    assert "LLAMA_GPU_NO_HOST_FALLBACK" in text
    banned = re.compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    assert banned.search(text) is None
    names = re.findall(r"^function\s+([A-Za-z]+-[A-Za-z0-9]+)", text, re.M)
    nouns = [name.split("-", 1)[1] for name in names]
    assert "DraftInvocation" in nouns
    assert "KeptDraftRow" in nouns
    for noun in nouns:
        assert not noun.endswith("s"), noun
