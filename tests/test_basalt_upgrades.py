"""Power-limit telemetry, ABBA sessions, leftover-bucket KL, and global expert ranking."""

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

from tierwiseai import logprobs as lp
from tierwiseai import receipt as rc
from tierwiseai.bench import run_alternating_session, session_order
from tierwiseai.cli import main
from tierwiseai.profile import Profile
from tierwiseai.repack import RANKING_GLOBAL, RANKING_PER_LAYER, RepackError, allocate_global_slots, expert_order, repack_gguf
from tierwiseai.telemetry import (
    NVIDIA_SMI_QUERY,
    parse_nvidia_smi,
    query_nvidia_power_limits,
    summarize_window,
)
from tierwiseai.units import MIB
from tierwiseai.windows_bench import main as windows_main


def _ln(prob: float) -> float:
    return math.log(prob)


def _walk(obj):
    assert not isinstance(obj, float)
    if isinstance(obj, dict):
        for value in obj.values():
            _walk(value)
    elif isinstance(obj, list):
        for value in obj:
            _walk(value)


def test_power_limits_parse_and_missing_caps_stay_empty():
    headed = (
        "timestamp, power.draw [W], temperature.gpu, fan.speed [%], clocks.sm [MHz], "
        "utilization.gpu [%], memory.used [MiB], power.limit [W], enforced.power.limit [W]\n"
        "2026/12/10 15:00:00.000, 100, 60, [N/A], 1500, 80, 1000, 115, 90\n"
        "2026/12/10 15:00:01.000, 120, 62, [N/A], 1600, 90, 1100, [N/A], [Not Supported]\n"
    )
    samples = parse_nvidia_smi(headed)
    assert samples[0]["power_w"] == 100
    assert samples[0]["power_limit_w"] == 115
    assert samples[0]["enforced_power_limit_w"] == 90
    assert samples[1]["power_w"] == 120
    assert samples[1]["power_limit_w"] is None
    assert samples[1]["enforced_power_limit_w"] is None
    plain = parse_nvidia_smi(
        "2026/12/10 15:00:00.000, 100, 60, [N/A], 1500, 80, 1000\n"
        "2026/12/10 15:00:01.000, 120, 62, [N/A], 1600, 90, 1100\n"
    )
    assert plain[0]["power_w"] == 100
    assert plain[0]["power_limit_w"] is None
    assert plain[0]["enforced_power_limit_w"] is None
    summary = summarize_window(samples, "2026/12/10 15:00:00.000", "2026/12/10 15:00:00.000", 10)
    assert summary["power_limit_w"] == pytest.approx(115)
    assert summary["enforced_power_limit_w"] == pytest.approx(90)
    assert summary["avg_power_w"] == pytest.approx(100)
    rolled = summarize_window(plain, "2026/12/10 15:00:00.000", "2026/12/10 15:00:01.000", 10)
    assert rolled["avg_power_w"] == pytest.approx(110)
    assert rolled["power_limit_w"] is None
    assert rolled["enforced_power_limit_w"] is None


def test_power_limits_sum_across_gpus_and_nvidia_smi_failure_is_empty(monkeypatch):
    text = (
        "2026/12/10 15:00:01.010, 100, 60, [N/A], 1500, 80, 1000, 80, 70\n"
        "2026/12/10 15:00:01.020, 50, 55, [N/A], 1400, 70, 500, 40, 40\n"
    )
    samples = parse_nvidia_smi(text)
    assert [sample["gpu_index"] for sample in samples] == [0, 1]
    summary = summarize_window(samples, "2026/12/10 15:00:01.000", "2026/12/10 15:00:01.500", 15)
    assert summary["avg_power_w"] == pytest.approx(150)
    assert summary["power_limit_w"] == pytest.approx(120)
    assert summary["enforced_power_limit_w"] == pytest.approx(110)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("tierwiseai.telemetry.subprocess.run", boom)
    assert query_nvidia_power_limits() == {"power_limit_w": None, "enforced_power_limit_w": None}

    class Proc:
        returncode = 0
        stdout = "80, 60\n"

    monkeypatch.setattr("tierwiseai.telemetry.subprocess.run", lambda *_a, **_k: Proc())
    parsed = query_nvidia_power_limits()
    assert parsed["power_limit_w"] == pytest.approx(80)
    assert parsed["enforced_power_limit_w"] == pytest.approx(60)
    assert "power.limit" in NVIDIA_SMI_QUERY and "enforced.power.limit" in NVIDIA_SMI_QUERY


def test_abba_order_states_and_paired_deltas():
    assert session_order("abba") == ["A", "B", "B", "A"]
    assert session_order("abba+baab") == ["A", "B", "B", "A", "B", "A", "A", "B"]
    seen = []

    def execute(config, *, run_index, label, state):
        seen.append((label, state, run_index, config["name"]))
        return {"gen_tokens_per_second": 1, "latency_s": 1}

    planned = run_alternating_session({"name": "stock"}, {"name": "repacked"}, execute, mode="abba")
    assert [item[0] for item in seen] == ["A", "B", "B", "A"]
    assert [item[1] for item in seen] == ["cold", "cold", "warm", "warm"]
    assert planned["runs"][0]["session_state"] == "cold"
    assert planned["runs"][1]["session_state"] == "warm"
    assert planned["schema"] == "tierwiseai.abba.v1"

    measurements = [
        {"gen_tokens_per_second": 10, "latency_s": 5.0, "power_limit_w": 115, "enforced_power_limit_w": 90},
        {"gen_tokens_per_second": 20, "latency_s": 4.0},
        {"gen_tokens_per_second": 22, "latency_s": 3.5, "power_limit_w": 115, "enforced_power_limit_w": 90},
        {"gen_tokens_per_second": 12, "latency_s": 4.5},
    ]
    session = run_alternating_session(
        {"name": "stock"},
        {"name": "repacked"},
        mode="abba",
        measurements=measurements,
        power_limit_w=100,
        enforced_power_limit_w=80,
    )
    assert [run["state"] for run in session["runs"]] == ["cold", "cold", "warm", "warm"]
    assert [(pair["a_run"], pair["b_run"]) for pair in session["pairs"]] == [(1, 2), (4, 3)]
    assert session["pairs"][0]["gen_tok_s_delta"] == pytest.approx(10)
    assert session["pairs"][0]["latency_s_delta"] == pytest.approx(-1)
    assert session["pairs"][1]["gen_tok_s_delta"] == pytest.approx(10)
    assert session["pairs"][1]["latency_s_delta"] == pytest.approx(-1)
    assert session["deltas"]["gen_tok_s_mean"] == pytest.approx(10)
    assert session["deltas"]["latency_s_mean"] == pytest.approx(-1)
    assert session["runs"][0]["power_limit_w"] == pytest.approx(115)
    assert session["runs"][1]["power_limit_w"] == pytest.approx(100)
    assert session["runs"][1]["enforced_power_limit_w"] == pytest.approx(80)
    assert session["deltas"]["power_limit_w"] == pytest.approx((115 + 100 + 115 + 100) / 4)
    again = run_alternating_session(
        {"name": "stock"},
        {"name": "repacked"},
        mode="abba",
        measurements=measurements,
        power_limit_w=100,
        enforced_power_limit_w=80,
    )
    assert again == session
    longer = [
        {"gen_tokens_per_second": index, "latency_s": 8 - index, "wall_s": 9}
        for index in range(8)
    ]
    both = run_alternating_session("stock", "repacked", mode="abba+baab", measurements=longer)
    assert both["order"] == ["A", "B", "B", "A", "B", "A", "A", "B"]
    assert len(both["pairs"]) == 4
    assert [(pair["a_run"], pair["b_run"]) for pair in both["pairs"]] == [(1, 2), (4, 3), (6, 5), (7, 8)]
    with pytest.raises(ValueError, match="4 measurements"):
        run_alternating_session("A", "B", mode="abba", measurements=[{"gen_tokens_per_second": 1}])


def test_bench_cli_writes_the_abba_session(tmp_path: Path):
    out = tmp_path / "bench.json"
    code = main(
        [
            "bench",
            "--mock",
            "--session-mode",
            "abba",
            "--config-a",
            "baseline-frontend-experts-in-ram",
            "--config-b",
            "tuned-concentration",
            "-o",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["session"]["order"] == ["A", "B", "B", "A"]
    assert [run["state"] for run in payload["session"]["runs"]] == ["cold", "cold", "warm", "warm"]
    assert payload["session"]["measured"] is False
    assert payload["session"]["deltas"]["gen_tok_s_mean"] is None


def test_windows_abba_command_records_power_limits(tmp_path: Path):
    measurements = tmp_path / "runs.json"
    measurements.write_text(
        json.dumps(
            [
                {"gen_tokens_per_second": 12.5, "latency_s": 40},
                {"gen_tokens_per_second": 22.0, "latency_s": 28},
                {"gen_tokens_per_second": 21.0, "latency_s": 29},
                {"gen_tokens_per_second": 13.0, "latency_s": 39},
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "abba.json"
    code = windows_main(
        [
            "abba",
            "--mode",
            "abba",
            "--config-a",
            "stock",
            "--config-b",
            "repacked",
            "--measurements",
            str(measurements),
            "--out",
            str(out),
            "--power-limit-w",
            "115",
            "--enforced-power-limit-w",
            "90",
        ]
    )
    assert code == 0
    session = json.loads(out.read_text(encoding="utf-8"))
    assert session["configs"]["A"]["name"] == "stock"
    assert session["configs"]["B"]["name"] == "repacked"
    assert session["runs"][0]["power_limit_w"] == pytest.approx(115)
    assert session["runs"][0]["enforced_power_limit_w"] == pytest.approx(90)
    assert session["deltas"]["gen_tok_s_mean"] == pytest.approx(((22 - 12.5) + (21 - 13)) / 2)


def test_leftover_bucket_keeps_tail_mass_and_falls_back_when_incomplete():
    ref = {"A": _ln(0.40), "B": _ln(0.20)}
    cand = {"A": _ln(0.30), "B": _ln(0.10)}
    expected = 0.40 * math.log(0.40 / 0.30) + 0.20 * math.log(0.20 / 0.10) + 0.40 * math.log(0.40 / 0.60)
    assert lp.kl_leftover_bucket(ref, cand) == pytest.approx(expected)
    scored = lp.score_pair([ref], [cand], ref_support="topk", cand_support="topk", max_kl=2.0, min_top1=0.5, warn_fraction=0.5)
    assert scored["kl_support"] == lp.SUPPORT_LEFTOVER
    assert scored["kl_divergence"] == pytest.approx(expected)

    exclusive_ref = {"A": _ln(0.40), "B": _ln(0.20)}
    exclusive_cand = {"A": _ln(0.30), "C": _ln(0.20)}
    assert lp.kl_intersection(exclusive_ref, exclusive_cand) is None
    bucket = 0.40 * math.log(0.40 / 0.30) + 0.60 * math.log(0.60 / 0.70)
    assert lp.kl_leftover_bucket(exclusive_ref, exclusive_cand) == pytest.approx(bucket)
    assert lp.kl_topk(exclusive_ref, exclusive_cand)[1] == "leftover"

    complete_ref = {"A": _ln(0.7), "B": _ln(0.3)}
    complete_cand = {"A": _ln(0.6), "B": _ln(0.4)}
    assert lp.kl_leftover_bucket(complete_ref, complete_cand) is None
    assert lp.kl_topk(complete_ref, complete_cand)[1] == "intersection"
    over = {"A": _ln(0.9), "B": _ln(0.9)}
    assert lp.kl_leftover_bucket(over, over) is None
    assert lp.kl_leftover_bucket({}, {"A": _ln(0.2)}) is None


def test_prompt_bootstrap_is_deterministic_and_the_receipt_stays_float_free():
    units = [
        {"kl_sum": 0.0, "kl_n": 1, "top1_hits": 1, "top1_n": 1},
        {"kl_sum": 1.0, "kl_n": 1, "top1_hits": 0, "top1_n": 1},
    ]
    first = lp.bootstrap_prompt_bars(units)
    second = lp.bootstrap_prompt_bars(units)
    assert first == second
    assert first["resamples"] == 2000
    assert first["seed"] == lp.BOOTSTRAP_SEED
    assert first["n_prompts"] == 2
    assert first["unit"] == "prompt"
    assert first["kl"]["point"] == pytest.approx(0.5)
    assert first["top1"]["point"] == pytest.approx(0.5)
    assert first["kl"]["se"] > 0
    assert first["kl"]["lo"] < first["kl"]["point"] < first["kl"]["hi"]
    assert first["paired"]["kl"] == first["kl"]
    assert first["paired"]["top1"] == first["top1"]
    one = lp.bootstrap_prompt_bars([{"kl_sum": 0.2, "kl_n": 4, "top1_hits": 3, "top1_n": 4}])
    assert one["kl"]["se"] == 0
    assert one["kl"]["lo"] == pytest.approx(one["kl"]["hi"]) == pytest.approx(0.05)
    tiny = lp.bootstrap_prompt_bars(units, resamples=1, seed=7)
    rng = random.Random(7)
    chosen = [units[rng.randrange(2)] for _ in range(2)]
    expected = sum(item["kl_sum"] for item in chosen) / 2
    assert tiny["kl"]["point"] == pytest.approx(0.5)
    assert tiny["kl"]["lo"] == pytest.approx(expected)
    assert tiny["kl"]["hi"] == pytest.approx(expected)
    assert tiny["kl"]["se"] == 0

    ref_a = {"A": _ln(0.40), "B": _ln(0.20)}
    cand_a = {"A": _ln(0.30), "B": _ln(0.10)}
    ref_b = {"A": _ln(0.50), "B": _ln(0.10)}
    cand_b = {"A": _ln(0.20), "B": _ln(0.20)}
    kwargs = dict(ref_support="topk", cand_support="topk", max_kl=2.0, min_top1=0.5, warn_fraction=0.5, domain_names=["math", "code"])
    scored = lp.score_domains({"math": [ref_a], "code": [ref_b]}, {"math": [cand_a], "code": [cand_b]}, **kwargs)
    again = lp.score_domains({"math": [ref_a], "code": [ref_b]}, {"math": [cand_a], "code": [cand_b]}, **kwargs)
    assert scored["overall"]["kl_support"] == lp.SUPPORT_LEFTOVER
    assert scored["error_bars"] == again["error_bars"]
    assert scored["error_bars"]["n_prompts"] == 2
    assert scored["error_bars"]["kl"]["se"] > 0
    assert "leftover" in scored["semantics"]
    overall = dict(scored["overall"])
    overall["error_bars"] = scored["error_bars"]
    result = {
        "models": [],
        "comparisons": [
            {
                "candidate": "repacked",
                "baseline": "stock",
                "verdict": "pass",
                "overall": overall,
                "domains": [
                    {
                        "domain": "math",
                        "status": "pass",
                        "delta_nll": 0.0,
                        "kl_divergence": scored["domains"]["math"]["kl_divergence"],
                        "kl_divergence_max": scored["domains"]["math"]["kl_divergence_max"],
                        "top1_agreement": scored["domains"]["math"]["top1_agreement"],
                        "kl_status": "ok",
                    }
                ],
            }
        ],
    }
    metrics = rc.quality_gate_metrics(result)
    _walk(metrics)
    assert metrics["bootstrap_resamples"] == 2000
    assert metrics["bootstrap_seed"] == lp.BOOTSTRAP_SEED
    assert metrics["bootstrap_prompts"] == 2
    assert isinstance(metrics["kl_bootstrap_se_e6"], int)
    assert isinstance(metrics["kl_bootstrap_lo_e6"], int)
    assert isinstance(metrics["top1_bootstrap_hi_bps"], int)
    assert metrics["kl_paired_se_e6"] == metrics["kl_bootstrap_se_e6"]
    assert metrics["top1_paired_lo_bps"] == metrics["top1_bootstrap_lo_bps"]
    assert metrics["kl_div_e6"] == rc.e6(overall["kl_divergence"])
    artifacts = {"corpus_sha256": "ab" * 32}
    doc = rc.build_receipt(
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags={"kl_mode": "forced", "max_kl": "0.10"},
        metrics=metrics,
        run_id="tw-bars",
        created_at="2026-12-12T00:00:00Z",
    )
    rc.validate_receipt(doc)
    rc.canonical_bytes(doc)
    legacy = rc.build_receipt(
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags={"max_delta_nll": "0.05"},
        metrics={"passed": True, "quality_gate_passed": True, "status": "pass", "kl_div_e6": 12, "top1_bps": 9800},
        run_id="tw-legacy",
        created_at="2026-12-12T00:00:00Z",
    )
    rc.validate_receipt(legacy)
    assert "kl_bootstrap_se_e6" not in legacy["metrics"]
    poisoned = dict(metrics)
    poisoned["kl_bootstrap_se_e6"] = 0.1
    with pytest.raises(ValueError, match="float"):
        rc.canonical_bytes(poisoned)


def _write_layers(path: Path, tensors: dict[str, np.ndarray], *, n_expert: int, blocks: int) -> None:
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(blocks)
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(2)
    writer.add_embedding_length(4)
    writer.add_expert_group_count(1)
    for name, array in tensors.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_global_ranking_gives_hotter_layers_more_slots_and_is_deterministic():
    hot = [100.0, 90.0, 80.0, 70.0]
    cool = [10.0, 9.0, 8.0, 7.0]
    profile = Profile("mix", "test", {1: cool, 0: hot})
    chosen, orders = allocate_global_slots(profile, 4, 4)
    assert chosen[0] == 3
    assert chosen[1] == 1
    assert chosen[0] > chosen[1]
    assert orders[0][: chosen[0]] == expert_order(hot)[: chosen[0]]
    assert orders[1][: chosen[1]] == expert_order(cool)[:1]
    again, _orders = allocate_global_slots(Profile("mix", "test", {0: hot, 1: cool}), 4, 4)
    assert again == chosen
    scarce, _orders = allocate_global_slots(profile, 4, 1)
    assert scarce == {0: 1, 1: 0}
    tied = Profile("tie", "test", {0: [5.0, 1.0, 0.0, 0.0], 1: [5.0, 1.0, 0.0, 0.0]})
    assert allocate_global_slots(tied, 4, 1)[0] == {0: 1, 1: 0}
    capped, _orders = allocate_global_slots(profile, 4, 100)
    assert capped == {0: 4, 1: 4}
    skewed = [1.0, 50.0, 3.0, 2.0]
    prefix, prefix_orders = allocate_global_slots(Profile("p", "test", {0: skewed}), 4, 2)
    assert prefix[0] == 2
    assert prefix_orders[0][:2] == expert_order(skewed)[:2]


def test_repack_global_mode_changes_slot_counts_and_default_stays_per_layer(tmp_path: Path):
    n_expert = 4
    experts = np.zeros((n_expert, 4, 4), dtype=np.float32)
    router = np.zeros((n_expert, 4), dtype=np.float32)
    src = tmp_path / "two.gguf"
    _write_layers(
        src,
        {
            "blk.0.ffn_gate_exps.weight": experts,
            "blk.0.ffn_up_exps.weight": experts,
            "blk.0.ffn_down_exps.weight": experts,
            "blk.0.ffn_gate_inp.weight": router,
            "blk.1.ffn_gate_exps.weight": experts,
            "blk.1.ffn_up_exps.weight": experts,
            "blk.1.ffn_down_exps.weight": experts,
            "blk.1.ffn_gate_inp.weight": router,
        },
        n_expert=n_expert,
        blocks=2,
    )
    hot = [100.0, 90.0, 80.0, 70.0]
    cool = [10.0, 9.0, 8.0, 7.0]
    profile = Profile("mix", "test", {0: hot, 1: cool})
    per_layer = repack_gguf(src, tmp_path / "per.gguf", profile, hot_coverage=0.5)
    assert per_layer["ranking_mode"] == RANKING_PER_LAYER
    assert per_layer["layer_n_hot"] == {"0": 2, "1": 2}
    global_pack = repack_gguf(
        src, tmp_path / "global.gguf", profile, hot_coverage=0.5, ranking_mode=RANKING_GLOBAL
    )
    assert global_pack["ranking_mode"] == RANKING_GLOBAL
    assert global_pack["layer_n_hot"] == {"0": 3, "1": 1}
    assert global_pack["layers"]["0"]["order"] == expert_order(hot)
    assert global_pack["layers"]["0"]["n_hot"] == 3
    assert global_pack["n_hot_total"] == 4
    repeated = repack_gguf(
        src, tmp_path / "global-again.gguf", profile, hot_coverage=0.5, ranking_mode="global"
    )
    assert repeated["layer_n_hot"] == global_pack["layer_n_hot"]
    with pytest.raises(RepackError, match="ranking mode"):
        repack_gguf(src, tmp_path / "bad.gguf", profile, ranking_mode="nope")


def test_global_vram_budget_prefers_activation_over_weight_per_byte(tmp_path: Path):
    n_expert = 2
    expensive = np.zeros((n_expert, 5, 5), dtype=np.float32)  # 100 bytes per expert
    cheap = np.zeros((n_expert, 5, 1), dtype=np.float32)  # 20 bytes per expert
    norm = np.zeros(1, dtype=np.float32)
    src = tmp_path / "density.gguf"
    _write_layers(
        src,
        {
            "blk.0.ffn_gate_exps.weight": expensive,
            "blk.1.ffn_gate_exps.weight": cheap,
            "output_norm.weight": norm,
        },
        n_expert=n_expert,
        blocks=2,
    )
    profile = Profile("d", "test", {0: [50.0, 10.0], 1: [8.0, 4.0]})
    budget_bytes = norm.nbytes + 100 + 20 + 100
    default = repack_gguf(
        src,
        tmp_path / "per-byte.gguf",
        profile,
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=0,
    )
    ranked = repack_gguf(
        src,
        tmp_path / "activation.gguf",
        profile,
        vram_budget_mib=budget_bytes / MIB,
        vram_reserve_mib=0,
        ranking_mode="global",
    )
    assert default["ranking_mode"] == "per-layer"
    assert default["layer_n_hot"] == {"0": 1, "1": 2}
    assert ranked["ranking_mode"] == "global"
    assert ranked["layer_n_hot"] == {"0": 2, "1": 1}
    assert ranked["layers"]["1"]["order"] == expert_order([8.0, 4.0])
    assert ranked["layers"]["1"]["n_hot"] == 1
    assert ranked["gpu_bytes"]["total"] <= budget_bytes
    assert default["gpu_bytes"]["total"] <= budget_bytes
