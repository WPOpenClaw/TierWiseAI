"""Empirical flag sweep, profile store, and plan replay."""

import json
import subprocess
import sys

from gguf import GGUFWriter

from tierwiseai.calibrate import (
    apply_calibrated_profile,
    build_candidates,
    calibrate_flags,
    load_profile_store,
    lookup_profile,
    parse_runner_metrics,
    profile_key,
    select_winner,
)
from tierwiseai.cli import main
from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.io_util import dump_json
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_laptop_3060, probe_mock
from tierwiseai.profile import empty_profile
from tierwiseai.units import GIB, MIB

HELP = """
usage: llama-completion --fit -ot --override-tensor --load-mode --n-cpu-moe
--moe-cache-mib --no-conversation --single-turn --ctx-size -ngl
--cache-type-k --cache-type-v --lazy-mode
"""


def _small():
    return synthetic_moe(
        n_layer=2,
        n_expert=4,
        n_expert_used=2,
        expert_bytes=1 * MIB,
        layer_dense_bytes=1 * MIB,
        global_dense_bytes=1 * MIB,
        n_embd=128,
        n_head=4,
        n_head_kv=2,
        head_dim=32,
    )


def _by_name(rows):
    return {row["name"]: row for row in rows}


def _log(prompt, gen):
    return (
        "llama_print_timings: prompt eval time =   10.00 ms /    10 tokens "
        f"(    1.00 ms per token,    {prompt:.2f} tokens per second)\n"
        "llama_print_timings:        eval time =  100.00 ms /   100 tokens "
        f"(    1.00 ms per token,   {gen:.2f} tokens per second)\n"
    )


def _score_run(argv, timeout):
    del timeout
    if "--help" in argv:
        return 0, HELP, ""
    gen = 10.0
    wall = 5.0
    prompt = 100.0
    if "--moe-cache-mib" in argv:
        gen, wall = 30.0, 4.0
    elif "--n-cpu-moe" in argv:
        gen, wall = 20.0, 3.0
    elif "--load-mode" in argv and argv[argv.index("--load-mode") + 1] == "none":
        gen, wall = 8.0, 9.0
    elif "--cache-type-k" in argv and argv[argv.index("--cache-type-k") + 1] == "f16":
        gen, wall = 12.0, 6.0
    return 0, _log(prompt, gen), "", wall


def test_laptop_matrix_lists_the_safe_variants_and_one_ot():
    rows = build_candidates(
        probe_laptop_3060(),
        _small(),
        runner="llama-completion",
        ctx_size=2048,
        n_predict=32,
        help_text=HELP,
    )
    names = [row["name"] for row in rows]
    assert names[0] == "tuned-mmap"
    for required in (
        "tuned-mmap",
        "tuned-load-none",
        "tuned-kv-q8",
        "tuned-kv-f16",
        "tuned-moe-cache",
        "baseline-n-cpu-moe",
    ):
        assert required in names
    tuned = _by_name(rows)["tuned-mmap"]
    assert tuned["argv"].count("-ot") == 1
    assert "--moe-cache-mib" not in tuned["argv"]
    assert tuned["argv"][tuned["argv"].index("--load-mode") + 1] == "mmap"
    assert "--no-conversation" in tuned["argv"]
    assert "--single-turn" in tuned["argv"]
    assert "," in tuned["argv"][tuned["argv"].index("-ot") + 1] or tuned["argv"].count("-ot") == 1
    cache = _by_name(rows)["tuned-moe-cache"]
    assert int(cache["argv"][cache["argv"].index("--moe-cache-mib") + 1]) >= 1024
    baseline = _by_name(rows)["baseline-n-cpu-moe"]
    assert baseline["argv"][baseline["argv"].index("-ngl") + 1] == "99"
    assert baseline["argv"][baseline["argv"].index("--fit") + 1] == "off"
    assert "--n-cpu-moe" in baseline["argv"]


def test_18gb_model_on_32gb_omits_load_none_unless_forced_and_lazy_never_includes_it():
    big = synthetic_moe(
        n_layer=1,
        n_expert=4,
        expert_bytes=int(18.6 * GIB),
        layer_dense_bytes=0,
        global_dense_bytes=0,
    )
    plain = build_candidates(probe_laptop_3060(), big, help_text=HELP, ctx_size=512, n_predict=16)
    assert "tuned-load-none" not in _by_name(plain)
    forced = build_candidates(
        probe_laptop_3060(),
        big,
        help_text=HELP,
        ctx_size=512,
        n_predict=16,
        include_load_none=True,
    )
    assert "tuned-load-none" in _by_name(forced)
    none = _by_name(forced)["tuned-load-none"]
    assert none["argv"][none["argv"].index("--load-mode") + 1] == "none"

    lazy = synthetic_moe(
        n_layer=1,
        expert_bytes=1 * MIB,
        layer_dense_bytes=0,
        global_dense_bytes=0,
        architecture="qwen4exp",
        lookup_bytes=200 * GIB,
        lookup_tensors=["per_layer_token_embd.weight"],
    )
    rows = build_candidates(
        probe_mock(),
        lazy,
        help_text=HELP,
        include_load_none=True,
        ctx_size=512,
        n_predict=8,
    )
    assert "tuned-load-none" not in _by_name(rows)
    assert all("--load-mode none" not in " ".join(row["argv"]) for row in rows)
    assert any("--lazy-mode" in row["argv"] and row["argv"][row["argv"].index("--lazy-mode") + 1] == "on" for row in rows)


def test_baseline_n_cpu_moe_is_single_gpu_only_and_help_can_drop_flags():
    multi = build_candidates(probe_mock(), _small(), help_text=HELP, ctx_size=512, n_predict=8)
    assert "baseline-n-cpu-moe" not in _by_name(multi)
    assert "baseline-ot" not in _by_name(multi)
    bare = build_candidates(
        probe_laptop_3060(),
        _small(),
        help_text="usage: -ot --fit -ngl",
        ctx_size=512,
        n_predict=8,
    )
    names = _by_name(bare)
    assert "tuned-load-none" not in names
    assert "tuned-moe-cache" not in names
    assert "baseline-n-cpu-moe" not in names
    assert "baseline-ot" in names


def test_dry_run_prints_the_matrix_without_calling_the_runner(tmp_path):
    calls = []

    def explode(argv, timeout):
        calls.append(argv)
        raise AssertionError("dry-run executed a candidate")

    payload = calibrate_flags(
        probe_laptop_3060(),
        _small(),
        runner="llama-completion",
        ctx_size=2048,
        dry_run=True,
        out=tmp_path / "profiles.json",
        help_text=HELP,
        run=explode,
    )
    assert payload["dry_run"] is True
    assert calls == []
    assert payload["winner"] is None
    assert not (tmp_path / "profiles.json").exists()
    assert any(row["name"] == "tuned-mmap" for row in payload["candidates"])


def test_mocked_runner_picks_the_fastest_gen_and_stores_the_profile(tmp_path):
    hardware = probe_laptop_3060()
    model = _small()
    model.path = "Qwen3-30B-A3B-Q4_K_M.gguf"
    dest = tmp_path / "profiles.json"
    payload = calibrate_flags(
        hardware,
        model,
        runner="llama-completion",
        ctx_size=2048,
        n_predict=32,
        timeout_sec=5,
        out=dest,
        optimize="gen",
        help_text=HELP,
        run=_score_run,
    )
    assert payload["winner"] == "tuned-moe-cache"
    store = load_profile_store(dest)
    key = profile_key(hardware, model, 2048)
    entry = lookup_profile(store, key)
    assert entry is not None
    assert entry["winner"] == "tuned-moe-cache"
    assert entry["metrics"]["gen_tokens_per_second"] == 30.0
    assert entry["model_name"] == "Qwen3-30B-A3B-Q4_K_M.gguf"
    assert entry["model_bytes"] == model.total_bytes
    assert entry["hardware_fingerprint"] == hardware["fingerprint"]
    assert lookup_profile(store, profile_key(hardware, model, 4096)) is None

    plan = build_plan(hardware, model, empty_profile(), calibration=None, n_ctx=2048, n_parallel=1)
    assert "--moe-cache-mib" not in plan["argv"]
    applied = apply_calibrated_profile(plan, entry)
    assert "--moe-cache-mib" in applied["argv"]
    assert applied["calibrated_profile"]["winner"] == "tuned-moe-cache"
    assert any("Applied calibrated profile" in warning for warning in applied["warnings"])
    missed = build_plan(hardware, model, empty_profile(), calibration=None, n_ctx=4096, n_parallel=1)
    assert lookup_profile(store, profile_key(hardware, model, missed["ctx"])) is None


def test_optimize_wall_and_invalid_rows_do_not_win(tmp_path):
    rows = [
        {"name": "slow", "valid": True, "wall_s": 9.0, "metrics": {"gen_tokens_per_second": 50.0, "prompt_tokens_per_second": 1.0}},
        {"name": "fast-wall", "valid": True, "wall_s": 2.0, "metrics": {"gen_tokens_per_second": 10.0, "prompt_tokens_per_second": 3.0}},
        {"name": "dead", "valid": False, "wall_s": 0.1, "metrics": {"gen_tokens_per_second": 999.0}},
    ]
    assert select_winner(rows, "gen")["name"] == "slow"
    assert select_winner(rows, "wall")["name"] == "fast-wall"
    assert select_winner(rows, "prompt")["name"] == "fast-wall"
    assert select_winner([], "gen") is None

    def flaky(argv, timeout):
        del timeout
        if "--moe-cache-mib" in argv:
            raise subprocess.TimeoutExpired(argv, 1)
        if "--n-cpu-moe" in argv:
            return 1, "", "boom"
        return _score_run(argv, 1)

    payload = calibrate_flags(
        probe_laptop_3060(),
        _small(),
        ctx_size=1024,
        n_predict=8,
        help_text=HELP,
        out=tmp_path / "profiles.json",
        run=flaky,
        optimize="gen",
    )
    by_name = _by_name(payload["results"])
    winner = by_name[payload["winner"]]
    # Auto KV is f16 when it fits, so tuned-mmap and tuned-kv-f16 are the same argv.
    # The timed-out cache and the crashed baseline must not beat that row.
    assert winner["metrics"]["gen_tokens_per_second"] == 12.0
    assert winner["argv"][winner["argv"].index("--cache-type-k") + 1] == "f16"
    assert by_name["tuned-moe-cache"]["timed_out"] is True
    assert by_name["tuned-moe-cache"]["valid"] is False
    assert by_name["baseline-n-cpu-moe"]["valid"] is False


def test_bench_table_and_json_metrics_parse():
    text = "| pp128 | 80.5 ± 0.1 |\n| tg128 | 21.25 ± 0.2 |\n"
    parsed = parse_runner_metrics(text)
    assert parsed["prompt_tokens_per_second"] == 80.5
    assert parsed["gen_tokens_per_second"] == 21.25
    blob = json.dumps(
        [
            {"n_prompt": 128, "n_gen": 0, "avg_ts": 77.0},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 19.5},
        ]
    )
    parsed = parse_runner_metrics(blob)
    assert parsed["prompt_tokens_per_second"] == 77.0
    assert parsed["gen_tokens_per_second"] == 19.5


def _write_tiny_gguf(path):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(1)
    writer.add_expert_count(4)
    writer.add_expert_used_count(2)
    writer.add_embedding_length(32)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_uint32(f"{writer.arch}.attention.key_length", 8)
    import numpy as np

    expert = np.zeros((4, 8, 32), dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_exps", expert)
    writer.add_tensor("blk.0.ffn_up_exps", expert)
    writer.add_tensor("blk.0.ffn_down_exps", expert)
    writer.add_tensor("blk.0.attn_q", np.zeros((32, 32), dtype=np.float32))
    writer.add_tensor("token_embd.weight", np.zeros((32, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_cli_dry_run_and_plan_replays_or_bypasses_the_store(tmp_path):
    hardware = probe_laptop_3060()
    hw = tmp_path / "hardware.json"
    dump_json(hw, hardware)
    model_path = tmp_path / "tiny.gguf"
    _write_tiny_gguf(model_path)
    help_path = tmp_path / "help.txt"
    help_path.write_text(HELP, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tierwiseai",
            "calibrate",
            "--hardware",
            str(hw),
            "--model",
            str(model_path),
            "--runner",
            "llama-completion",
            "--ctx-size",
            "2048",
            "--n-predict",
            "16",
            "--dry-run",
            "--help-file",
            str(help_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "tuned-mmap" in proc.stdout
    assert "baseline-n-cpu-moe" in proc.stdout
    matrix = json.loads(proc.stdout[: proc.stdout.rfind("}") + 1])
    assert matrix["dry_run"] is True

    store = tmp_path / "profiles.json"
    payload = calibrate_flags(
        hardware,
        __import__("tierwiseai.gguf_model", fromlist=["read_gguf"]).read_gguf(model_path),
        runner="llama-completion",
        ctx_size=2048,
        n_predict=16,
        help_text=HELP,
        out=store,
        run=_score_run,
    )
    assert payload["winner"] == "tuned-moe-cache"

    def _plan(out_name, extra):
        out = tmp_path / out_name
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tierwiseai",
                "plan",
                "--hardware",
                str(hw),
                "--model",
                str(model_path),
                "--ctx",
                "2048",
                "--parallel",
                "1",
                "-o",
                str(out),
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        body = json.loads(out.read_text(encoding="utf-8")) if proc.returncode == 0 and out.is_file() else {}
        return proc, body

    used, used_plan = _plan("used.json", ["--use-calibrated", str(store)])
    assert used.returncode == 0, used.stderr
    assert "--moe-cache-mib" in used_plan["argv"]
    assert int(used_plan["argv"][used_plan["argv"].index("--moe-cache-mib") + 1]) > 0
    assert used_plan["calibrated_profile"]["winner"] == "tuned-moe-cache"
    assert "Applied calibrated profile tuned-moe-cache" in used.stdout
    skipped, skipped_plan = _plan("skipped.json", ["--use-calibrated", str(store), "--no-calibrated"])
    assert skipped.returncode == 0, skipped.stderr
    assert "--moe-cache-mib" not in skipped_plan["argv"]
    assert skipped_plan["calibrated_profile"] is None
    assert "bypassed" in skipped.stdout
    other, other_plan = _plan("other.json", ["--ctx", "1024", "--use-calibrated", str(store)])
    assert other.returncode == 0, other.stderr
    assert other_plan["ctx"] == 1024
    assert "No calibrated profile matched" in other.stdout
    assert "--moe-cache-mib" not in other_plan["argv"]
    missing, _missing_plan = _plan("missing.json", ["--use-calibrated", str(tmp_path / "missing.json")])
    assert missing.returncode == 2
    assert "not found" in missing.stderr
    bandwidth = subprocess.run(
        [sys.executable, "-m", "tierwiseai", "calibrate", "--mock", "-o", str(tmp_path / "bandwidth.json")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bandwidth.returncode == 0, bandwidth.stderr
    saved = json.loads((tmp_path / "bandwidth.json").read_text(encoding="utf-8"))
    assert saved["source"] == "mock"
    assert main(["calibrate", "--model", str(model_path), "--dry-run"]) == 2


def test_llama_bench_candidate_uses_numeric_prompt_tokens():
    rows = build_candidates(
        probe_laptop_3060(),
        _small(),
        runner="llama-bench",
        help_text=HELP + "\nllama-bench -p n_prompt -n n_gen\n",
        ctx_size=256,
        n_predict=32,
    )
    tuned = _by_name(rows)["tuned-mmap"]
    assert tuned["argv"][0] == "llama-bench"
    assert tuned["argv"][tuned["argv"].index("-p") + 1] == "32"
    assert "The capital of France is" not in tuned["argv"]
