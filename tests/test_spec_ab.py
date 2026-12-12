"""tierwise spec-ab: command shapes and an end-to-end run against a fake llama-server."""

import json
import sys
import textwrap
from pathlib import Path

import pytest

from tierwiseai import spec_ab
from tierwiseai.cli import main

from test_qwen4_split_and_discovery import PREFIX, _ple_shard, _qwen4_shard1  # noqa: F401

FAKE_SERVER = textwrap.dedent(
    """
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    argv = sys.argv[1:]
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default
    port = int(opt("--port"))
    n_draft = int(opt("--spec-draft-n-max", "0")) if opt("--spec-type") == "draft-mtp" else 0
    if "--fake-crash-mtp" in argv and n_draft:
        sys.stderr.write("GGML_ASSERT(ctx_dft) failed\\n")
        sys.exit(3)
    time.sleep(0.2 if opt("--load-mode") == "mmap" else 0.6)
    TEXT = "same greedy text" if "--fake-diverge" not in argv or not n_draft else "same greedy tXt"
    HITS = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def _send(self, doc):
            body = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            self._send({"status": "ok"})
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            assert req["temperature"] == 0.0 and req["top_k"] == 1 and req["cache_prompt"] is False
            gen = 30.0 * (1.5 if n_draft == 2 else 1.05 if n_draft == 1 else 1.0)
            HITS["n"] += 1
            content = TEXT
            if "--fake-unstable" in argv and n_draft and HITS["n"] > 1:
                content = TEXT + "-" + str(HITS["n"])
            t = {"prompt_n": 100, "prompt_per_second": 120.0, "predicted_n": req["n_predict"],
                 "predicted_per_second": gen}
            if n_draft:
                t["draft_n"] = 100
                t["draft_n_accepted"] = 60 if n_draft == 2 else 40
            self._send({"content": content, "tokens_predicted": req["n_predict"], "timings": t})

    HTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


@pytest.fixture
def fake_runner(tmp_path: Path) -> list[str]:
    script = tmp_path / "fake_llama_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    return [sys.executable, str(script)]


def _opt(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_control_argv_is_the_repacked_bench_shape_without_spec_flags():
    argv = spec_ab.build_server_argv("llama-server", "r.gguf", ple="p2.gguf", port=9)
    assert argv[:5] == ["llama-server", "-m", "r.gguf", "--ple", "p2.gguf"]
    assert _opt(argv, "--load-mode") == "none"
    assert _opt(argv, "-ot") == r"\.weight\.cold$=CPU"
    assert _opt(argv, "-ngl") == "99" and _opt(argv, "--fit") == "off"
    assert "--spec-type" not in argv and "--spec-draft-n-max" not in argv


def test_mtp_variant_adds_one_merged_ot_and_spec_flags():
    argv = spec_ab.build_server_argv("llama-server", "r.gguf", draft_n=2, mtp_blocks=[40], port=9)
    assert argv.count("-ot") == 1
    rules = _opt(argv, "-ot").split(",")
    assert rules[0] == r"\.weight\.cold$=CPU"
    assert rules[1] == r"blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"
    assert _opt(argv, "--spec-type") == "draft-mtp"
    assert _opt(argv, "--spec-draft-n-max") == "2"
    on_gpu = spec_ab.build_server_argv("llama-server", "r.gguf", draft_n=1, mtp_blocks=[40], mtp_experts="gpu")
    assert _opt(on_gpu, "-ot") == r"\.weight\.cold$=CPU"


def test_bad_load_mode_and_mtp_experts_are_rejected():
    with pytest.raises(ValueError):
        spec_ab.build_server_argv("s", "m", load_mode="nommap")
    with pytest.raises(ValueError):
        spec_ab.build_server_argv("s", "m", mtp_experts="disk")


def test_plan_caps_drafts_at_two_drops_zero_and_warns():
    warnings: list[str] = []
    variants = spec_ab.plan_variants(
        "s", "m", ple=None, load_modes=["none", "mmap"], draft_ns=[0, 1, 5], mtp_blocks=[40],
        mtp_experts="cpu", ctx=2048, host="127.0.0.1", port=9, extra=[], warnings=warnings,
    )
    assert [v.name for v in variants] == ["repacked[none]", "repacked[mmap]", "repacked-mtp1[none]", "repacked-mtp2[none]"]
    assert any("33673" in w for w in warnings)
    no_blocks: list[str] = []
    spec_ab.plan_variants(
        "s", "m", ple=None, load_modes=["none"], draft_ns=[2], mtp_blocks=[], mtp_experts="cpu",
        ctx=2048, host="h", port=9, extra=[], warnings=no_blocks,
    )
    assert any("No NextN/MTP block" in w for w in no_blocks)


def test_detect_mtp_blocks_reads_the_header(tmp_path: Path):
    path = tmp_path / f"{PREFIX}-00001-of-00002.gguf"
    _qwen4_shard1(path)
    _ple_shard(tmp_path / f"{PREFIX}-00002-of-00002.gguf")
    assert spec_ab.detect_mtp_blocks(path) == [2]


def test_cli_dry_run_prints_quoted_commands_and_starts_nothing(tmp_path: Path, capsys):
    prompt = tmp_path / "p.txt"
    prompt.write_text("hi", encoding="utf-8")
    rc = main(["spec-ab", "--model", "r.gguf", "--prompt-file", str(prompt), "--mtp-block", "40",
               "--draft-n", "2", "--load-mode", "none,mmap", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "# repacked[none]" in out and "# repacked[mmap]" in out and "# repacked-mtp2[none]" in out
    assert "'" + r"\.weight\.cold$=CPU,blk\.40" in out  # -ot is single-quoted for PowerShell
    assert out.count("--spec-type draft-mtp") == 1


def test_cli_rejects_bad_numbers(tmp_path: Path):
    prompt = tmp_path / "p.txt"
    prompt.write_text("hi", encoding="utf-8")
    # main() turns UserFacingError into exit code 2 and an "error:" line on stderr.
    assert main(["spec-ab", "--model", "m", "--prompt-file", str(prompt), "--draft-n", "two", "--dry-run"]) == 2
    assert main(["spec-ab", "--model", "m", "--prompt-file", str(prompt), "--repeats", "0", "--dry-run"]) == 2


def _run(fake_runner, tmp_path, extra=(), load_modes=("none",), draft_ns=(1, 2)):
    port = spec_ab.free_port()
    variants = spec_ab.plan_variants(
        fake_runner, "r.gguf", ple=None, load_modes=list(load_modes), draft_ns=list(draft_ns),
        mtp_blocks=[40], mtp_experts="cpu", ctx=2048, host="127.0.0.1", port=port, extra=list(extra),
    )
    return spec_ab.run_ab(
        variants, prompt="hello", n_predict=32, repeats=2, warmup=True, port=port, host="127.0.0.1",
        ready_timeout_s=30.0, log_dir=tmp_path / "logs",
    )


def test_end_to_end_speedup_acceptance_and_verdicts(fake_runner, tmp_path):
    result = _run(fake_runner, tmp_path, load_modes=("none", "mmap"))
    by = {e["variant"]: e for e in result["summary"]["variants"]}
    assert set(by) == {"repacked[none]", "repacked[mmap]", "repacked-mtp1[none]", "repacked-mtp2[none]"}
    assert all(e["status"] == "ok" for e in by.values())
    assert by["repacked[none]"]["decode_speedup"] == 1.0
    assert by["repacked-mtp2[none]"]["decode_speedup"] == pytest.approx(1.5)
    assert by["repacked-mtp2[none]"]["acceptance_rate"] == pytest.approx(0.6)
    assert by["repacked-mtp2[none]"]["text_matches_control"] is True
    assert by["repacked[mmap]"]["ready_s"] < by["repacked[none]"]["ready_s"]
    verdicts = " ".join(result["summary"]["verdicts"])
    assert "repacked-mtp2[none]: decode x1.5 vs control (worth keeping" in verdicts
    assert "repacked-mtp1[none]: decode x1.05 vs control (not worth the complexity" in verdicts
    json.dumps(result)  # serialisable for -o


def test_divergent_text_is_flagged(fake_runner, tmp_path):
    result = _run(fake_runner, tmp_path, extra=["--fake-diverge"], draft_ns=(2,))
    mtp = result["summary"]["variants"][1]
    assert mtp["text_matches_control"] is False and mtp["first_divergence_char"] == 13


def test_crashing_mtp_variant_is_reported_not_raised(fake_runner, tmp_path):
    result = _run(fake_runner, tmp_path, extra=["--fake-crash-mtp"], draft_ns=(2,))
    control, mtp = result["rows"]
    assert control["status"] == "ok"
    assert mtp["status"] == "failed" and mtp["exit_code"] == 3
    assert any("GGML_ASSERT" in line for line in mtp["log_tail"])
    assert result["summary"]["verdicts"] == []
    assert spec_ab.exit_code(result) == 3


def test_unstable_repeats_fail_only_when_the_gate_is_required(fake_runner, tmp_path):
    result = _run(fake_runner, tmp_path, extra=["--fake-unstable"], draft_ns=(2,), load_modes=("none",))
    mtp = result["rows"][1]
    assert mtp["text_stable"] is False
    result["stability"] = spec_ab.evaluate_stability(result["rows"], require=False)
    assert result["stability"]["passed"] is True
    assert spec_ab.exit_code(result) == 0
    result["stability"] = spec_ab.evaluate_stability(result["rows"], require=True)
    assert result["stability"]["unstable_variants"] == ["repacked-mtp2[none]"]
    assert spec_ab.exit_code(result) == 1
    skipped = spec_ab.evaluate_stability(result["rows"], domain="writing", required_domains=["math", "coding"])
    assert skipped["required"] is False and skipped["passed"] is True
    required = spec_ab.evaluate_stability(result["rows"], domain="math", required_domains=["math", "coding"])
    assert required["required"] is True and required["passed"] is False


def test_cli_stability_exit_codes_and_hash_only_receipt(fake_runner, tmp_path):
    script = tmp_path / "llama-server"
    script.write_text("#!" + sys.executable + "\n" + FAKE_SERVER, encoding="utf-8")
    script.chmod(script.stat().st_mode | 0o755)
    prompt = tmp_path / "prompt.txt"
    sentinel = "ZW_PROMPT_SENTINEL_9f3a_do_not_leak"
    prompt.write_text(sentinel + "\n", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    out = tmp_path / "spec.json"
    code = main([
        "spec-ab", "--runner", str(script), "--model", str(tmp_path / "missing.gguf"),
        "--prompt-file", str(prompt), "--mtp-block", "40", "--draft-n", "2",
        "--load-mode", "none", "--n-predict", "8", "--repeats", "2",
        "--server-arg=--fake-unstable", "--require-text-stable",
        "--domain", "math", "-o", str(out), "--receipt", str(receipt),
        "--ready-timeout", "30",
    ])
    assert code == 1
    body = receipt.read_text(encoding="utf-8")
    assert sentinel not in body
    assert "same greedy text" not in body
    doc = json.loads(body)
    assert doc["metrics"]["spec_ab_passed"] is False
    assert doc["metrics"]["text_stable"] is False
    assert isinstance(doc["metrics"]["variants"][1]["gen_tok_per_s_x100"], int)
    cap = main([
        "spec-ab", "--runner", str(script), "--model", "m.gguf", "--prompt-file", str(prompt),
        "--require-stable-domains", "math", "--dry-run",
    ])
    assert cap == 2
