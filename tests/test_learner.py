"""Learning mode: ingest RESULTS.json, then turn tuning on or off per domain."""

import copy
import json
from pathlib import Path

import pytest

from tierwiseai import learner
from tierwiseai.cli import main as cli_main
from tierwiseai.errors import UserFacingError

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmarks" / "runs"
RUN_2156 = RUNS / "2026-12-10_2156_rtx3060-laptop-6gb" / "RESULTS.json"


def _sample(pp, tg, load, wall, *, exit_code=0, start="00", fallback=False):
    return {
        "prompt_tokens_per_second": pp if exit_code == 0 else None,
        "gen_tokens_per_second": tg if exit_code == 0 else None,
        "load_s": load if exit_code == 0 else None,
        "wall_s": wall,
        "vram_peak_mib": 5000,
        "exit_code": exit_code,
        "host_fallback_seen": fallback,
        "started_local": f"2026/12/10 21:{start}:00.000",
    }


def _row(mode, pp, tg, load, wall, *, domain="coding", model="Moe-A.gguf", fails=0, fallback=False, retry=0, tag="a", status=None):
    samples = [_sample(pp, tg, load, wall, start=f"{tag}1", fallback=fallback), _sample(pp, tg, load, wall, start=f"{tag}2")]
    for i in range(fails):
        samples[-1 - i] = _sample(pp, tg, load, 4.0, exit_code=-1073740791, start=f"{tag}f{i}")
    row = {
        "model": model,
        "prompt_name": domain,
        "mode": mode,
        "status": status or ("error" if fails else "ok"),
        "prompt_tokens_per_second": pp,
        "gen_tokens_per_second": tg,
        "load_s": load,
        "wall_s": wall,
        "host_fallback_seen": fallback,
        "exit_code": samples[-1]["exit_code"],
        "samples": samples,
        "efficiency": {"avg_power_w": 40.0},
    }
    if retry:
        row["retry_count"] = retry
        row["retry_reasons"] = ["cuda_pdl_init_failed"] * retry
        row["retried_attempts"] = [{"exit_code": -1073740791, "retry_reason": "cuda_pdl_init_failed"}] * retry
    return row


def _doc(rows, *, generated="2026-12-10T22:00:00Z", vram=6144, heatmap=None):
    return {
        "meta": {
            "generated_at": generated,
            "gpus": [{"vram_mib": vram}],
            "heatmap": {"domains": heatmap or {}},
        },
        "rows": rows,
    }


def _store(*docs):
    store = learner.new_store()
    learner.ingest_documents(store, [(f"doc{i}", d) for i, d in enumerate(docs)])
    return store


SKEWED = {"expert_count": 4096, "concentration": {"gini": 0.85, "top_share": 0.92, "layers_observed": 40, "skewed_layers": 40}}
FLAT = {"expert_count": 1024, "concentration": {"gini": 0.50, "top_share": 0.50, "layers_observed": 16, "skewed_layers": 2}}


# ------------------------------------------------------------ names


def test_model_key_strips_path_extension_and_shard():
    assert learner.model_key("E:\\TierWise\\models\\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf") == "Qwen4-35B-A3B-UD-Q4_K_M"
    assert learner.model_key("/m/olmoe-1b-7b-0924-q4_k_m.gguf") == "olmoe-1b-7b-0924-q4_k_m"
    assert learner.model_family("Qwen3-30B-A3B-Q4_K_M.gguf") == "qwen3"


# ------------------------------------------------------------ observed: up-speed / down-speed


def test_repacked_on_when_prompt_gain_outweighs_small_decode_loss():
    store = _store(
        _doc(
            [
                _row("baseline-moe", 70, 30, 4, 29),
                _row("tuned", 72, 29, 4, 29.5),
                _row("repacked", 125, 28.5, 18.7, 41),
            ]
        )
    )
    d = learner.recommend(store, "Moe-A", "coding", workload="interactive")
    assert d["source"] == "observed"
    assert d["tuning"] == "ON" and d["should_tune"] is True
    assert d["recommended_mode"] == "repacked"
    c = d["candidates"]["repacked"]
    assert c["up_speed"] == pytest.approx(125 / 70, abs=1e-3)
    assert c["down_speed"] == pytest.approx(28.5 / 30, abs=1e-3)
    assert c["speedup"] > 1.3
    assert any("ON:" in r for r in c["reasons"])


def test_same_data_turns_tuning_off_for_one_shot_runs():
    """repacked pays ~4.6x load per process. One-shot wall time loses."""
    store = _store(
        _doc(
            [
                _row("baseline-moe", 70, 30, 4, 29),
                _row("tuned", 72, 29, 4, 29.5),
                _row("repacked", 125, 28.5, 18.7, 41),
            ]
        )
    )
    d = learner.recommend(store, "Moe-A", "coding", workload="short_oneshot")
    assert d["tuning"] == "OFF"
    assert d["recommended_mode"] == "baseline-moe"
    assert d["candidates"]["repacked"]["enabled"] is False


def test_decode_slowdown_without_prompt_gain_turns_tuning_off():
    store = _store(
        _doc(
            [
                _row("baseline-moe", 70, 30, 4, 29),
                _row("tuned", 74, 27.5, 4, 31),  # +6% prompt, -8% decode
            ]
        )
    )
    d = learner.recommend(store, "Moe-A", "coding", workload="interactive")
    assert d["tuning"] == "OFF"
    reasons = " ".join(d["candidates"]["tuned"]["reasons"])
    assert "decode is 8% slower" in reasons
    assert "needs >= 1.10x" in reasons


def test_decode_heavy_workload_turns_repacked_off():
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.0, 18.7, 41)]))
    assert learner.recommend(store, "Moe-A", "coding", workload="interactive")["recommended_mode"] == "repacked"
    d = learner.recommend(store, "Moe-A", "coding", workload="decode_heavy")
    assert d["tuning"] == "OFF"


def test_small_clean_gain_within_decode_tolerance_turns_tuned_on():
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("tuned", 80, 29.6, 4, 28)]))
    d = learner.recommend(store, "Moe-A", "coding")
    assert d["recommended_mode"] == "tuned"
    assert d["tuning"] == "ON"


def test_custom_token_mix_overrides_workload():
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.0, 18.7, 41)]))
    d = learner.recommend(store, "Moe-A", "coding", workload="interactive", prompt_tokens=64, gen_tokens=2048)
    assert d["workload"] == "interactive+custom"
    assert d["tuning"] == "OFF"


# ------------------------------------------------------------ penalties


def test_host_fallback_penalizes_score():
    clean = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.5, 18.7, 41)]))
    spilled = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.5, 18.7, 41, fallback=True)]))
    a = learner.recommend(clean, "Moe-A", "coding")["candidates"]["repacked"]
    b = learner.recommend(spilled, "Moe-A", "coding")["candidates"]["repacked"]
    assert b["score"] == pytest.approx(a["score"] * 0.9, abs=2e-3)
    assert any("host fallback" in r for r in b["reasons"])


def test_host_fallback_can_flip_a_marginal_gain_off():
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), _row("tuned", 80, 29.6, 4, 28, fallback=True)]))
    d = learner.recommend(store, "Moe-A", "coding")
    assert d["tuning"] == "OFF"


def test_unstable_mode_is_off_until_rerun():
    """The 2156 pattern: repeat 1 clean, repeat 2 crashed in CUDA init."""
    first = _doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.5, 18.7, 41, fails=1)])
    store = _store(first)
    d = learner.recommend(store, "Moe-A", "coding")
    assert d["tuning"] == "OFF"
    assert "unstable" in " ".join(d["candidates"]["repacked"]["reasons"])
    # A clean re-run with one logged transient retry is enough to turn it on.
    rerun = _doc(
        [_row("repacked", 124, 28.6, 18.6, 41, retry=1, tag="b")],
        generated="2026-12-11T09:00:00Z",
    )
    learner.ingest_documents(store, [("rerun", rerun)])
    d = learner.recommend(store, "Moe-A", "coding")
    assert d["recommended_mode"] == "repacked"
    assert d["candidates"]["repacked"]["retries"] == 1


def test_failed_attempts_never_feed_speeds():
    row = _row("repacked", 125, 28.5, 18.7, 41, fails=1)
    obs = learner.observation_from_row(row, vram_mib=6144, generated_at=None, source="x")
    assert obs["clean_attempts"] == 1 and obs["failed_attempts"] == 1
    assert obs["wall_s"] == 41  # the 4 s crash is not in the median


def test_skipped_repacked_row_is_unavailable():
    skipped = {"model": "Moe-A.gguf", "prompt_name": "coding", "mode": "repacked", "status": "skipped: no zero-fallback coverage fit", "samples": []}
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29), skipped]))
    d = learner.recommend(store, "Moe-A", "coding")
    assert d["tuning"] == "OFF"
    assert "not available" in d["candidates"]["repacked"]["reasons"][0]


# ------------------------------------------------------------ cold start and transfer


def test_cold_start_skewed_heatmap_turns_repacking_on():
    store = learner.new_store()
    d = learner.recommend(store, "Brand-New-MoE", "coding", features={"gini": 0.82, "skewed_layer_ratio": 0.9})
    assert d["source"] == "heatmap_prior"
    assert d["routing"] == "skewed"
    assert d["recommended_mode"] == "repacked"
    assert d["tuning"] == "ON"
    one_shot = learner.recommend(store, "Brand-New-MoE", "coding", workload="short_oneshot", features={"gini": 0.82, "skewed_layer_ratio": 0.9})
    assert one_shot["recommended_mode"] == "tuned"
    decode = learner.recommend(store, "Brand-New-MoE", "coding", workload="decode_heavy", features={"gini": 0.82, "skewed_layer_ratio": 0.9})
    assert decode["tuning"] == "OFF"


def test_cold_start_flat_heatmap_keeps_tuning_off():
    d = learner.recommend(learner.new_store(), "Flat-MoE", "writing", features={"gini": 0.49, "skewed_layer_ratio": 0.12})
    assert d["routing"] == "flat"
    assert d["tuning"] == "OFF"
    assert d["recommended_mode"] == "baseline-moe"


def test_cold_start_mixed_and_unknown():
    mixed = learner.recommend(learner.new_store(), "Mid-MoE", "math", features={"gini": 0.65, "skewed_layer_ratio": 0.4})
    assert mixed["routing"] == "mixed" and mixed["recommended_mode"] == "tuned"
    unknown = learner.recommend(learner.new_store(), "Mid-MoE", "math")
    assert unknown["source"] == "default" and unknown["tuning"] == "OFF" and unknown["confidence"] == "none"


def test_stored_heatmap_drives_cold_start_for_unmeasured_domain():
    doc = _doc([], heatmap={"Moe-A__coding": SKEWED})
    doc["rows"] = []
    store = learner.new_store()
    learner.ingest_documents(store, [("hm", doc)])
    # Rows are needed to attach heatmaps; a heatmap with no rows is not learned.
    assert store["heatmaps"] == {}
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29, domain="math")], heatmap={"Moe-A__math": FLAT}))
    assert store["heatmaps"]["Moe-A|math"]["gini"] == 0.5
    assert store["heatmaps"]["Moe-A|math"]["skewed_layer_ratio"] == pytest.approx(0.125)


def test_transfer_from_other_domains_of_the_same_model():
    store = _store(
        _doc(
            [
                _row("baseline-moe", 70, 30, 4, 29, domain="coding"),
                _row("repacked", 125, 28.5, 18.7, 41, domain="coding"),
                _row("baseline-moe", 70, 30, 4, 29, domain="math", tag="m"),
                _row("repacked", 130, 29.0, 18.7, 41, domain="math", tag="m"),
            ]
        )
    )
    d = learner.recommend(store, "Moe-A", "translation")
    assert d["source"] == "transfer"
    assert d["recommended_mode"] == "repacked"
    assert d["confidence"] == "low"
    assert "pooled 2 other domain(s)" in d["notes"][0]


def test_vram_is_part_of_the_key():
    small = _doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.5, 18.7, 41)], vram=6144)
    big = _doc([_row("baseline-moe", 140, 60, 3, 15, tag="g"), _row("repacked", 150, 52, 12, 30, tag="g")], vram=24576)
    store = _store(small, big)
    assert learner.recommend(store, "Moe-A", "coding", vram_mib=6144)["recommended_mode"] == "repacked"
    assert learner.recommend(store, "Moe-A", "coding", vram_mib=24576)["tuning"] == "OFF"
    near = learner.recommend(store, "Moe-A", "coding", vram_mib=8192)
    assert near["vram_mib"] == 6144 and "nearest" in near["notes"][0]


# ------------------------------------------------------------ store and ingest


def test_ingest_is_idempotent_and_persists(tmp_path):
    path = tmp_path / "policy.json"
    store = learner.load_store(path)
    doc = _doc([_row("baseline-moe", 70, 30, 4, 29), _row("repacked", 125, 28.5, 18.7, 41)])
    first = learner.ingest_documents(store, [("a", doc)])
    second = learner.ingest_documents(store, [("b", copy.deepcopy(doc))])
    assert first["added"] == 2 and second["added"] == 0 and second["updated"] == 2
    learner.save_store(store, path)
    again = learner.load_store(path)
    assert again["schema"] == learner.SCHEMA
    assert len(again["observations"]) == 2
    assert {o["source"] for o in again["observations"].values()} == {"a"}


def test_load_store_rejects_other_json(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"schema": "nope"}))
    with pytest.raises(UserFacingError):
        learner.load_store(bad)


def test_ambiguous_model_query_is_an_error():
    store = _store(_doc([_row("baseline-moe", 70, 30, 4, 29, model="Moe-A.gguf"), _row("baseline-moe", 70, 30, 4, 29, model="Moe-B.gguf", tag="x")]))
    with pytest.raises(UserFacingError):
        learner.recommend(store, "Moe", "coding")


def test_unprefixed_heatmap_is_matched_by_expert_count():
    rows = [
        dict(_row("repacked", 125, 28.5, 18.7, 41, model="Big-MoE.gguf"), n_experts_total=4096),
        _row("baseline-moe", 70, 30, 4, 29, model="Big-MoE.gguf", tag="b"),
    ]
    other = {"expert_count": 6144, "concentration": {"gini": 0.74, "layers_observed": 48, "skewed_layers": 48}}
    store = _store(_doc(rows, heatmap={"coding": other}))
    assert "Big-MoE|coding" not in store["heatmaps"]
    store = _store(_doc(rows, heatmap={"coding": SKEWED}))
    assert store["heatmaps"]["Big-MoE|coding"]["gini"] == 0.85


# ------------------------------------------------------------ real RESULTS.json


@pytest.fixture(scope="module")
def real_store():
    store = learner.new_store()
    learner.ingest_paths(store, [str(RUNS)])
    return store


def test_real_runs_ingest_heatmaps_per_model(real_store):
    hm = real_store["heatmaps"]
    assert hm["Qwen4-35B-A3B-UD-Q4_K_M|coding"]["gini"] == pytest.approx(0.8614)
    assert hm["Qwen3-30B-A3B-Q4_K_M|coding"]["gini"] == pytest.approx(0.7466)
    assert hm["olmoe-1b-7b-0924-q4_k_m|writing"]["gini"] == pytest.approx(0.4855)
    assert learner.routing_class(hm["Qwen4-35B-A3B-UD-Q4_K_M|coding"]) == "skewed"
    assert learner.routing_class(hm["olmoe-1b-7b-0924-q4_k_m|writing"]) == "flat"


def test_real_runs_qwen4_decisions(real_store):
    sysadmin = learner.recommend(real_store, "Qwen4", "terminal_sysadmin", workload="interactive")
    assert sysadmin["recommended_mode"] == "repacked" and sysadmin["tuning"] == "ON"
    assert sysadmin["candidates"]["repacked"]["host_fallback"] is True
    # math repeat 2 crashed in CUDA init on 10 Dec. The clean 7/7 re-run on 11 Dec (0042) is in
    # benchmarks/runs, so repacked is ON again. It still carries the failed attempt in its history.
    math = learner.recommend(real_store, "Qwen4", "math", workload="interactive")
    assert math["candidates"]["repacked"]["enabled"] is True
    assert math["candidates"]["repacked"]["failed_attempts"] == 1
    # One-shot: repacked's ~18.7 s load loses to baseline-moe's ~4 s.
    one_shot = learner.recommend(real_store, "Qwen4", "agentic", workload="short_oneshot")
    assert one_shot["recommended_mode"] != "repacked"


def test_real_runs_olmoe_stays_off(real_store):
    for decision in learner.status(real_store, model="olmoe"):
        assert decision["tuning"] == "OFF"


def test_real_runs_qwen3_repacked_on_for_long_context(real_store):
    decisions = learner.status(real_store, model="Qwen3", workload="long_context")
    assert decisions and all(d["recommended_mode"] == "repacked" for d in decisions)


# ------------------------------------------------------------ CLI


def test_cli_ingest_recommend_status(tmp_path, capsys):
    policy = tmp_path / "learned_policy.json"
    assert cli_main(["learn", "ingest", str(RUN_2156), "--policy-path", str(policy)]) == 0
    out = capsys.readouterr().out
    assert "28 new row(s)" in out and policy.exists()
    assert cli_main(["learn", "ingest", str(RUN_2156), "--policy-path", str(policy), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["added"] == 0 and summary["updated"] == 28

    assert cli_main(["learn", "recommend", "--model", "Qwen4", "--domain", "agentic", "--policy-path", str(policy)]) == 0
    text = capsys.readouterr().out
    assert "tuning    ON  ->  repacked" in text
    assert "up-speed" in text and "down-speed" in text

    assert cli_main(
        ["learn", "recommend", "--model", "Qwen4", "--domain", "agentic", "--workload", "short_oneshot", "--policy-path", str(policy), "--json"]
    ) == 0
    decision = json.loads(capsys.readouterr().out)
    assert decision["should_tune"] is False

    assert cli_main(["learn", "status", "--policy-path", str(policy)]) == 0
    table = capsys.readouterr().out
    assert "| Qwen4-35B-A3B-UD-Q4_K_M | agentic | 6144 | interactive | ON | repacked |" in table
    assert "keys have tuning ON" in table


def test_cli_cold_start_flags(tmp_path, capsys):
    policy = tmp_path / "empty.json"
    assert cli_main(["learn", "status", "--policy-path", str(policy)]) == 0
    assert "empty" in capsys.readouterr().out
    assert cli_main(
        ["learn", "recommend", "--model", "New", "--domain", "coding", "--gini", "0.5", "--skewed-ratio", "0.1", "--policy-path", str(policy), "--json"]
    ) == 0
    decision = json.loads(capsys.readouterr().out)
    assert decision["source"] == "heatmap_prior" and decision["tuning"] == "OFF"


def test_cli_policy_path_env(tmp_path, monkeypatch, capsys):
    policy = tmp_path / "env-policy.json"
    monkeypatch.setenv("TIERWISE_POLICY_PATH", str(policy))
    assert cli_main(["learn", "ingest", str(RUN_2156)]) == 0
    assert policy.exists()
    capsys.readouterr()


def test_cli_missing_file_is_a_clean_error(tmp_path, capsys):
    assert cli_main(["learn", "ingest", str(tmp_path / "nope.json"), "--policy-path", str(tmp_path / "p.json")]) == 2
    assert "not found" in capsys.readouterr().err
