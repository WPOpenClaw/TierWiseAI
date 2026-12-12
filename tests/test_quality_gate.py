"""tierwise quality-gate: parsing, verdicts, corpus, and a full run against a fake llama-perplexity."""

import hashlib
import json
import math
import os
import runpy
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from tierwiseai import quality_gate as qg
from tierwiseai.cli import main
from tierwiseai.errors import UserFacingError
from tierwiseai.io_util import command_argv, shebang_interpreter

ROOT = Path(__file__).resolve().parents[1]

# Stands in for llama-perplexity b13104. Chunk NLL is a hash of (text, chunk) in [1, 2); the model
# name adds a fixed loss ("good" +0.01, "bad" +0.12 on math and +0.03 elsewhere, "crash" exits 3)
# plus a small per-chunk wobble so paired standard errors are not zero.
FAKE_PERPLEXITY = textwrap.dedent(
    """
    import hashlib, math, sys
    argv = sys.argv[1:]
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default
    model, path = opt("-m"), opt("-f")
    ctx = int(opt("-c", "512"))
    out_type = int(opt("--ppl-output-type", "0"))
    cap = int(opt("--chunks", "-1"))
    if "dims" in (model or ""):
        sys.stderr.write(
            "check_tensor_dims: tensor 'blk.0.ffn_down_exps.weight' has wrong shape; "
            "expected 512, 2048, 256, got 512, 2048, 27, 1\\n"
        )
        sys.exit(1)
    if "crash" in model:
        sys.stderr.write("llama_model_load: error loading model\\n")
        sys.exit(3)
    text = open(path, encoding="utf-8").read()
    n_tokens = len(text) // 4
    n_chunk = n_tokens // ctx
    if cap > 0:
        n_chunk = min(n_chunk, cap)
    if n_chunk < 2:
        sys.stderr.write("perplexity: you need at least %d tokens\\n" % (2 * ctx))
        sys.exit(1)
    scored = ctx - 1 - ctx // 2
    is_math = "Problem" in text
    extra = 0.0
    if "good" in model:
        extra = 0.01
    if "bad" in model:
        extra = 0.12 if is_math else 0.03
    def h(*parts):
        d = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
        return int.from_bytes(d[:4], "little") / 2**32
    print("perplexity: calculating perplexity over %d chunks, n_ctx=%d, batch_size=%d, n_seq=1" % (n_chunk, ctx, ctx))
    total = 0.0
    sq = 0.0
    for k in range(n_chunk):
        nll = 1.0 + h(text, k) + (extra + 0.01 * (h(model, k) - 0.5) if extra else 0.0)
        total += nll
        sq += nll * nll
        mean = total / (k + 1)
        se = math.sqrt(max(sq / (k + 1) - mean * mean, 1e-12) / max(k, 1))
        if out_type == 1:
            print("%8d  %.4f  %4f  %4f" % (k * ctx, math.exp(mean), mean, se))
        else:
            sys.stdout.write("[%d]%.4f," % (k + 1, math.exp(mean)))
    print()
    mean = total / n_chunk
    print("Final estimate: PPL = %.4f +/- %.5f" % (math.exp(mean), 0.01))
    """
)


@pytest.fixture
def fake_runner(tmp_path):
    script = tmp_path / "llama-perplexity"
    script.write_text("#!" + sys.executable + "\n" + FAKE_PERPLEXITY, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


# ----------------------------------------------------------------------------- parsing


def test_parse_type1_rows_recover_per_chunk_nll():
    nll = [1.50, 1.70, 1.40, 1.80]
    rows = ["perplexity: calculating perplexity over 4 chunks, n_ctx=512, batch_size=512, n_seq=1"]
    total = 0.0
    for k, v in enumerate(nll):
        total += v
        mean = total / (k + 1)
        rows.append("%8d  %.4f  %4f  %4f" % (k * 512, math.exp(mean), mean, 0.05))
    rows.append("Final estimate: PPL = %.4f +/- 0.01234" % math.exp(total / 4))
    got = qg.parse_perplexity_output("\n".join(rows))
    assert got["n_chunks"] == 4
    assert got["chunk_nll"] == pytest.approx(nll, abs=1e-5)
    assert got["mean_nll"] == pytest.approx(sum(nll) / 4, abs=1e-6)
    assert got["ppl"] == pytest.approx(math.exp(sum(nll) / 4), abs=1e-3)
    assert got["ppl_se"] == pytest.approx(0.01234)
    assert got["has_final"] is True


def test_parse_type0_rows_use_the_log_of_the_running_ppl():
    text = "[1]4.4817,[2]4.0552,[3]4.2000,\nFinal estimate: PPL = 4.2000 +/- 0.1\n"
    got = qg.parse_perplexity_output(text)
    assert got["n_chunks"] == 3
    assert got["mean_nll"] == pytest.approx(math.log(4.2), abs=1e-4)
    assert sum(got["chunk_nll"]) == pytest.approx(3 * math.log(4.2), abs=1e-3)


def test_parse_output_without_final_estimate_is_not_complete():
    got = qg.parse_perplexity_output("perplexity: calculating perplexity over 3 chunks, n_ctx=512\n")
    assert got["has_final"] is False and got["chunk_nll"] == []


# ----------------------------------------------------------------------------- command


def test_perplexity_argv_flags_match_b13104_options():
    argv = qg.build_perplexity_argv(
        "llama-perplexity", "m.gguf", "t.txt", ple=["p1.gguf", "p2.gguf"], ctx=1024, batch=256, chunks=8, load_mode="mmap"
    )
    assert argv[:3] == ["llama-perplexity", "-m", "m.gguf"]
    assert argv.count("--ple") == 2 and "p2.gguf" in argv
    for flag, value in (("-f", "t.txt"), ("-c", "1024"), ("-b", "256"), ("--ppl-output-type", "1"), ("--chunks", "8"),
                        ("--fit", "on"), ("--load-mode", "mmap")):
        assert argv[argv.index(flag) + 1] == value
    assert "--no-warmup" in argv
    assert "-ngl" not in argv  # --fit only adjusts arguments the user left unset (see REPRODUCIBILITY.md)


def test_offload_modes_and_validation():
    cpu = qg.build_perplexity_argv("r", "m", "f", offload="cpu-moe")
    assert cpu[cpu.index("-ngl") + 1] == "99" and cpu[cpu.index("--n-cpu-moe") + 1] == "99" and "--fit" not in cpu
    none = qg.build_perplexity_argv("r", "m", "f", offload="none", chunks=0)
    assert "--fit" not in none and "-ngl" not in none and "--chunks" not in none
    with pytest.raises(ValueError):
        qg.build_perplexity_argv("r", "m", "f", offload="gpu")
    with pytest.raises(ValueError):
        qg.build_perplexity_argv("r", "m", "f", ctx=8)


def test_powershell_quoting_uses_call_operator_for_paths_with_spaces():
    line = qg.ps_command([r"E:\Tier Wise\llama-ppl\llama-perplexity.exe", "-m", r"E:\models\a b.gguf", "-c", "512"])
    assert line.startswith("& 'E:\\Tier Wise\\llama-ppl\\llama-perplexity.exe' -m 'E:\\models\\a b.gguf' -c 512")
    plain = qg.ps_command([r"E:\llama-ppl\llama-perplexity.exe", "-c", "512"])
    assert plain.startswith(r"E:\llama-ppl\llama-perplexity.exe -c 512")


@pytest.mark.parametrize("name", ["llama-server.exe", r"E:\x\llama-completion.exe", "/usr/bin/llama-cli", "llama-bench"])
def test_wrong_runners_are_refused_with_the_reason(name):
    with pytest.raises(UserFacingError, match="cannot score a fixed text"):
        qg.check_runner(name)


def test_windows_shebang_runner_is_started_with_its_interpreter(tmp_path):
    script = tmp_path / "llama-perplexity"
    script.write_text("#!" + sys.executable + "\nprint('ok')\n", encoding="utf-8")
    assert shebang_interpreter(str(script)) == sys.executable
    argv = command_argv([str(script), "-m", "base.gguf"])
    if os.name == "nt":
        assert argv[:2] == [sys.executable, str(script)]
        assert argv[2:] == ["-m", "base.gguf"]
    else:
        assert argv == [str(script), "-m", "base.gguf"]
    assert command_argv(["llama-perplexity.exe", "-m", "a.gguf"]) == ["llama-perplexity.exe", "-m", "a.gguf"]


def test_missing_runner_points_at_the_docs(tmp_path):
    with pytest.raises(UserFacingError, match="PHASE2_SPRINT2"):
        qg.check_runner_exists(str(tmp_path / "nope" / "llama-perplexity.exe"))


# ----------------------------------------------------------------------------- verdicts and compare


@pytest.mark.parametrize(
    "delta, expected",
    [(-0.2, "pass"), (0.0, "pass"), (0.025, "pass"), (0.0251, "warn"), (0.05, "warn"), (0.0501, "fail"), (float("nan"), "fail"), (None, "fail")],
)
def test_verdict_thresholds(delta, expected):
    assert qg.verdict(delta, max_delta=0.05, warn_fraction=0.5) == expected


def _model(label, per_domain):
    domains = {}
    for name, chunks in per_domain.items():
        mean = sum(chunks) / len(chunks)
        domains[name] = {
            "status": "ok", "chunk_nll": chunks, "n_chunks": len(chunks), "mean_nll": mean,
            "ppl": math.exp(mean), "tokens_scored": 255 * len(chunks),
        }
    return {"label": label, "domains": domains}


def test_compare_reports_paired_delta_ppl_change_and_worst_domain():
    base = _model("q4", {"math": [1.0, 1.2, 1.1, 1.3], "writing": [2.0, 2.1, 1.9, 2.0]})
    cand = _model("q2", {"math": [1.10, 1.30, 1.20, 1.40], "writing": [2.01, 2.10, 1.91, 2.01]})
    cmp = qg.compare(base, cand, max_delta_nll=0.05)
    by = {r["domain"]: r for r in cmp["domains"]}
    assert by["math"]["delta_nll"] == pytest.approx(0.1, abs=1e-9)
    assert by["math"]["status"] == "fail"
    assert by["math"]["ppl_change_pct"] == pytest.approx((math.exp(0.1) - 1) * 100, abs=1e-6)
    assert by["writing"]["status"] == "pass"
    assert cmp["worst_domain"] == "math"
    assert by["writing"]["delta_nll"] == pytest.approx(0.0075, abs=1e-9)
    assert cmp["overall"]["delta_nll"] == pytest.approx((0.4 + 0.03) / 8, abs=1e-9)
    assert cmp["verdict"] == "fail"  # 0.05375 nats overall is above 0.05
    text = qg.format_comparison(cmp)
    assert "OVERALL" in text and "largest loss: math" in text and "VERDICT q2: FAIL" in text


def test_overall_pass_is_downgraded_when_one_domain_fails():
    base = _model("a", {"math": [1.0] * 4, "writing": [2.0] * 40})
    cand = _model("b", {"math": [1.2] * 4, "writing": [2.0] * 40})
    cmp = qg.compare(base, cand, max_delta_nll=0.05)
    assert cmp["overall"]["delta_nll"] < 0.05
    assert cmp["verdict"] == "warn"
    assert any("math" in n for n in cmp["notes"])


def test_compare_fails_a_domain_that_did_not_finish():
    base = _model("a", {"math": [1.0, 1.1]})
    cand = {"label": "b", "domains": {"math": {"status": "failed"}}}
    cmp = qg.compare(base, cand)
    assert cmp["verdict"] == "fail" and cmp["domains"][0]["status"] == "fail"


def test_wide_standard_error_is_flagged_noisy():
    base = _model("a", {"x": [1.0, 1.0, 1.0]})
    cand = _model("b", {"x": [0.8, 1.3, 1.0]})
    cmp = qg.compare(base, cand, max_delta_nll=0.05)
    assert cmp["domains"][0]["noisy"] is True
    assert any("standard error" in n for n in cmp["notes"])


# ----------------------------------------------------------------------------- corpus


@pytest.mark.parametrize("domain", qg.DOMAINS)
def test_builtin_corpus_is_big_enough_and_plain_utf8(domain):
    text = qg.corpus_text(domain)
    assert 8000 <= len(text) <= 14000
    assert "\r" not in text and text.endswith("\n")
    # At least two 512-token windows (llama-perplexity refuses less) at ~3 chars per token.
    assert len(text) > 2 * 512 * 3


def test_builtin_corpus_matches_the_generator():
    script = ROOT / "scripts" / "make_quality_corpus.py"
    if not script.exists() or not (ROOT / "docs" / "WHITEPAPER.md").exists():
        pytest.skip("repository checkout needed")
    ns = runpy.run_path(str(script))
    for domain, build in ns["BUILDERS"].items():
        assert build() == qg.corpus_text(domain), f"{domain} drifted; run scripts/make_quality_corpus.py"


def test_math_corpus_answers_are_computed_not_invented():
    text = qg.corpus_text("math")
    import re

    checked = 0
    for a, b, c, answer in re.findall(r"Compute (\d+) \* (\d+) - (\d+) \* \1\.\n.*?\nAnswer: (-?\d+)", text):
        assert int(a) * (int(b) - int(c)) == int(answer)
        checked += 1
    assert checked >= 3


def test_domain_parsing_and_eval_files(tmp_path):
    assert qg.parse_domains(None) == list(qg.DOMAINS)
    assert qg.parse_domains("math,coding,math") == ["math", "coding"]
    with pytest.raises(UserFacingError):
        qg.parse_domains("math,poetry")
    wiki = tmp_path / "wiki.test.raw"
    wiki.write_text("hello world " * 500, encoding="utf-8")
    sets = qg.build_eval_sets(["math"], [wiki, wiki])
    assert [s.name for s in sets] == ["math", "wiki.test", "wiki.test-2"]
    assert qg.build_eval_sets([], [wiki], builtin=False)[0].source == str(wiki)
    with pytest.raises(UserFacingError):
        qg.build_eval_sets([], [], builtin=False)
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(UserFacingError):
        qg.build_eval_sets([], [empty], builtin=False)


def test_fingerprint_changes_with_text_ctx_and_chunks():
    a = qg.build_eval_sets(["math"])
    b = qg.build_eval_sets(["math", "coding"])
    fp = qg.corpus_fingerprint(a, ctx=512, chunks=0)
    assert fp == qg.corpus_fingerprint(a, ctx=512, chunks=0)
    assert fp != qg.corpus_fingerprint(a, ctx=1024, chunks=0)
    assert fp != qg.corpus_fingerprint(a, ctx=512, chunks=4)
    assert fp != qg.corpus_fingerprint(b, ctx=512, chunks=0)


# ----------------------------------------------------------------------------- end to end


def _run(fake_runner, tmp_path, *extra, capsys=None):
    out = tmp_path / "qg.json"
    argv = [
        "quality-gate", "--runner", fake_runner, "--work-dir", str(tmp_path / "work"), "-o", str(out),
        "--domains", "coding,math,writing", "--timeout", "60", *extra,
    ]
    code = main(argv)
    return code, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_cli_end_to_end_pass_and_fail_with_per_domain_breakdown(fake_runner, tmp_path, capsys):
    code, doc = _run(
        fake_runner, tmp_path,
        "--baseline", "base.gguf", "--candidate", "good.gguf", "--candidate", "bad.gguf",
        "--ple", "ple.gguf", "--max-delta-nll", "0.05",
    )
    out = capsys.readouterr().out
    assert code == 1  # bad.gguf fails
    assert doc["schema"] == qg.SCHEMA and doc["baseline"] == "base"
    good, bad = doc["comparisons"]
    assert good["verdict"] in ("pass", "warn") and good["overall"]["delta_nll"] == pytest.approx(0.01, abs=0.01)
    assert bad["verdict"] == "fail"
    by = {r["domain"]: r for r in bad["domains"]}
    assert bad["worst_domain"] == "math"
    assert by["math"]["delta_nll"] == pytest.approx(0.12, abs=0.01) and by["math"]["status"] == "fail"
    assert by["coding"]["delta_nll"] == pytest.approx(0.03, abs=0.01) and by["coding"]["status"] == "warn"
    assert by["math"]["delta_nll_se"] is not None
    assert doc["models"][0]["domains"]["math"]["argv"].count("--ple") == 1
    assert "VERDICT bad: FAIL" in out and "VERDICT good:" in out and "OVERALL" in out
    assert len(doc["eval_sets"]) == 3 and doc["settings"]["scored_tokens_per_chunk"] == 255


def test_cli_reference_json_reuses_the_baseline_and_rejects_other_settings(fake_runner, tmp_path, capsys):
    code, doc = _run(fake_runner, tmp_path, "--baseline", "base.gguf")
    assert code == 0 and doc["comparisons"] == [] and doc["models"][0]["overall"]["status"] == "ok"
    ref = tmp_path / "base-only.json"
    ref.write_text(json.dumps(doc), encoding="utf-8")
    out = tmp_path / "again.json"
    code = main([
        "quality-gate", "--runner", fake_runner, "--work-dir", str(tmp_path / "w2"), "-o", str(out),
        "--domains", "coding,math,writing", "--reference-json", str(ref), "--candidate", "good.gguf",
    ])
    again = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and again["baseline"] == "base" and len(again["comparisons"]) == 1
    # Baseline came from the file: only the candidate was run.
    assert not any("base" in p.name for p in (tmp_path / "w2").glob("*.log"))
    capsys.readouterr()
    code = main([
        "quality-gate", "--runner", fake_runner, "--work-dir", str(tmp_path / "w3"), "--domains", "math",
        "--reference-json", str(ref), "--candidate", "good.gguf",
    ])
    assert code == 2 and "different corpus" in capsys.readouterr().err


def test_cli_failed_runs_are_reported_and_exit_nonzero(fake_runner, tmp_path, capsys):
    code, doc = _run(fake_runner, tmp_path, "--baseline", "base.gguf", "--candidate", "crash.gguf")
    err = capsys.readouterr().err
    assert code == 3
    cand = doc["models"][1]
    assert cand["overall"]["status"] == "failed"
    assert cand["domains"]["math"]["status"] == "failed" and cand["domains"]["math"]["exit_code"] == 3
    assert "llama-perplexity failed on" in err
    assert doc["comparisons"][0]["verdict"] == "fail"


def test_cli_chunk_cap_limits_scored_tokens(fake_runner, tmp_path):
    code, doc = _run(fake_runner, tmp_path, "--baseline", "base.gguf", "--chunks", "2")
    assert code == 0
    for d in doc["models"][0]["domains"].values():
        assert d["n_chunks"] == 2 and d["tokens_scored"] == 2 * 255


def test_cli_needs_exactly_one_baseline_source(tmp_path, capsys):
    assert main(["quality-gate", "--candidate", "x.gguf"]) == 2
    assert "exactly one" in capsys.readouterr().err
    assert main(["quality-gate", "--runner", "llama-server.exe", "--baseline", "a.gguf"]) == 2
    assert "cannot score a fixed text" in capsys.readouterr().err


def test_cli_dry_run_prints_powershell_commands_and_runs_nothing(tmp_path, capsys):
    (tmp_path / "wiki.test.raw").write_text("some text " * 300, encoding="utf-8")
    code = main([
        "quality-gate", "--runner", r"E:\TierWise\llama-ppl\llama-perplexity.exe", "--dry-run",
        "--baseline", r"E:\TierWise\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "--candidate", r"E:\TierWise\models\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        "--ple", r"E:\TierWise\models\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "--domains", "math", "--eval-file", str(tmp_path / "wiki.test.raw"),
        "--work-dir", str(tmp_path / "w"),
    ])
    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    commands = [l for l in lines if not l.startswith("#")]
    assert len(commands) == 4  # 2 models x (math + wiki.test)
    assert all(c.startswith(r"E:\TierWise\llama-ppl\llama-perplexity.exe -m ") for c in commands)
    assert all("--ple" in c and "--ppl-output-type 1" in c for c in commands)
    assert lines[0] == "# UD-Q4_K_M / math" and "# UD-Q2_K_XL / wiki.test" in lines
    assert not (tmp_path / "w").exists()


def test_label_for_strips_shard_suffix_and_model_prefix():
    assert qg.label_for(r"E:\m\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf") == "UD-Q2_K_XL"
    assert qg.label_for("/x/some-model.gguf") == "some-model"


FAKE_KL_SERVER = textwrap.dedent(
    """
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    argv = sys.argv[1:]
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default
    port = int(opt("--port"))
    shift = "shift" in (opt("-m") or "")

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
            raw = self.rfile.read(n)
            doc = json.loads(raw.decode() or "{}")
            path = self.path.split("?", 1)[0]
            if path.endswith("/tokenize"):
                pieces = ["The", " capital", " of", " France", " is", " Paris"]
                self._send({"tokens": [{"id": i, "piece": p} for i, p in enumerate(pieces)]})
                return
            n_predict = int(doc.get("n_predict") or doc.get("max_tokens") or 1)
            top = {"B": -0.2, "A": -1.2, "C": -2.0} if shift else {"A": -0.1, "B": -2.0, "C": -3.0}
            rows = []
            for _ in range(max(n_predict, 0)):
                rows.append({
                    "token": "B" if shift else "A",
                    "logprob": -0.2 if shift else -0.1,
                    "top_logprobs": [{"token": tok, "logprob": lp} for tok, lp in top.items()],
                })
            if path.endswith("/v1/completions"):
                self._send({"choices": [{"logprobs": {"content": rows}}]})
            else:
                self._send({"completion_probabilities": rows})

    HTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


def test_cli_kl_and_top1_fail_the_gate_and_the_receipt_has_no_floats(fake_runner, tmp_path):
    kl = tmp_path / "llama-kl-server"
    kl.write_text("#!" + sys.executable + "\n" + FAKE_KL_SERVER, encoding="utf-8")
    kl.chmod(kl.stat().st_mode | stat.S_IXUSR)
    receipt = tmp_path / "receipt.json"
    code, doc = _run(
        fake_runner,
        tmp_path,
        "--baseline",
        "base.gguf",
        "--candidate",
        "shift.gguf",
        "--domains",
        "math",
        "--kl-runner",
        str(kl),
        "--kl-ready-timeout",
        "30",
        "--receipt",
        str(receipt),
        "--max-kl",
        "0.10",
        "--min-top1",
        "0.90",
    )
    assert code == 1
    cmp = doc["comparisons"][0]
    assert cmp["domains"][0]["delta_nll"] == pytest.approx(0.0, abs=1e-9)
    assert cmp["domains"][0]["nll_status"] == "pass"
    assert cmp["overall"]["top1_agreement"] == 0.0
    assert cmp["overall"]["kl_divergence"] > 0
    assert cmp["overall"]["kl_support"] == "topk_intersection_renormalized"
    assert cmp["kl_mode"] == "forced"
    assert cmp["verdict"] == "fail"
    assert "not the full-vocabulary KL" in cmp["kl_semantics"]
    assert "not greedy-prefix" in cmp["kl_semantics"]
    report = qg.format_comparison(cmp)
    assert "KL mode: forced" in report
    assert "Not greedy-prefix" in report
    body = receipt.read_text(encoding="utf-8")
    assert qg.corpus_text("math") not in body
    loaded = json.loads(body)
    from test_receipt import _assert_gate_receipt

    _assert_gate_receipt(loaded)
    assert loaded["stage"] == "quality_gate"
    assert loaded["metrics"]["quality_gate_passed"] is False
    assert isinstance(loaded["metrics"]["kl_div_e6"], int) and loaded["metrics"]["kl_div_e6"] > 0
    assert loaded["metrics"]["top1_bps"] == 0
    assert loaded["metrics"]["kl_mode"] == "forced"
    assert isinstance(loaded["metrics"]["kl_positions"], int) and loaded["metrics"]["kl_positions"] > 0
    assert "greedy-prefix" not in body
    assert loaded["metrics"]["candidates"][0]["domains"][0]["domain"] == "math"


def test_cli_empty_logprobs_are_a_runtime_failure_not_a_zero_kl(fake_runner, tmp_path, capsys):
    dead = tmp_path / "dead-server"
    dead.write_text("#!" + sys.executable + "\nimport sys\nsys.exit(3)\n", encoding="utf-8")
    dead.chmod(dead.stat().st_mode | stat.S_IXUSR)
    code, doc = _run(
        fake_runner,
        tmp_path,
        "--baseline",
        "base.gguf",
        "--candidate",
        "good.gguf",
        "--domains",
        "math",
        "--kl-runner",
        str(dead),
        "--kl-ready-timeout",
        "5",
    )
    err = capsys.readouterr().err
    assert code == 3
    assert doc["kl_runtime_error"] is True
    assert doc["comparisons"][0]["overall"]["kl_divergence"] is None
    assert doc["comparisons"][0]["kl_mode"] == "forced"
    assert "not scored" in err or "did not become ready" in err or "exited" in err
    assert "not a KL of 0" in qg.format_comparison(doc["comparisons"][0])


def test_repacked_tensor_dims_names_the_patched_binary(fake_runner, tmp_path, capsys):
    code, doc = _run(fake_runner, tmp_path, "--baseline", "base.gguf", "--candidate", "dims.gguf", "--domains", "math")
    err = capsys.readouterr().err
    assert code == 3
    message = qg.explain_runner_failure(
        "check_tensor_dims: tensor 'blk.0.ffn_down_exps.weight' has wrong shape; "
        "expected 512, 2048, 256, got 512, 2048, 27, 1"
    )
    assert message is not None
    assert "blk.0.ffn_down_exps.weight" in message
    assert "patched" in message and "llama-perplexity" in message
    assert qg.explain_runner_failure("llama_model_load: error loading model") is None
    assert "check_tensor_dims" in err
    assert "patched" in err
    assert doc["models"][1]["domains"]["math"]["error"] == message or "check_tensor_dims" in doc["models"][1]["domains"]["math"]["error"]


def test_per_side_runner_args_stay_on_their_side(tmp_path, capsys):
    code = main([
        "quality-gate",
        "--dry-run",
        "--runner",
        r"E:\ppl\llama-perplexity.exe",
        "--candidate-runner",
        r"E:\patched\llama-perplexity.exe",
        "--baseline",
        r"E:\m\stock.gguf",
        "--candidate",
        r"E:\m\repack.gguf",
        "--offload",
        "none",
        "--domains",
        "math",
        "--baseline-extra",
        "--fit",
        "--baseline-extra",
        "on",
        "--candidate-extra",
        "-ngl",
        "--candidate-extra",
        "99",
        "--candidate-extra",
        "--fit",
        "--candidate-extra",
        "off",
        "--candidate-extra",
        "-ot",
        "--candidate-extra",
        r"\.weight\.cold$=CPU",
        "--kl-runner",
        r"E:\llama\llama-server.exe",
        "--kl-baseline-arg",
        "--fit",
        "--kl-baseline-arg",
        "on",
        "--kl-candidate-arg",
        "-ngl",
        "--kl-candidate-arg",
        "99",
        "--kl-candidate-arg",
        "--fit",
        "--kl-candidate-arg",
        "off",
        "--kl-candidate-arg",
        "-ot",
        "--kl-candidate-arg",
        r"\.weight\.cold$=CPU",
        "--work-dir",
        str(tmp_path / "w"),
    ])
    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    commands = [line for line in lines if not line.startswith("#")]
    assert commands[0].startswith(r"E:\ppl\llama-perplexity.exe")
    assert "--fit on" in commands[0] and "-ngl" not in commands[0]
    assert commands[1].startswith(r"E:\patched\llama-perplexity.exe")
    assert "-ngl 99" in commands[1] and "--fit off" in commands[1]
    assert r"\.weight\.cold$=CPU" in commands[1]
    kl = [line for line in lines if line.startswith("# ") and "llama-server" in line]
    assert len(kl) == 2
    assert "--fit on" in kl[0] and "weight" not in kl[0]
    assert "-ngl 99" in kl[1] and r"\.weight\.cold$=CPU" in kl[1]
    assert any("mode=forced" in line for line in lines)
    assert not (tmp_path / "w").exists()


def test_greedy_prefix_is_labeled_and_not_stored_as_forced(fake_runner, tmp_path):
    kl = tmp_path / "llama-kl-server"
    kl.write_text("#!" + sys.executable + "\n" + FAKE_KL_SERVER, encoding="utf-8")
    kl.chmod(kl.stat().st_mode | stat.S_IXUSR)
    receipt = tmp_path / "receipt.json"
    code, doc = _run(
        fake_runner,
        tmp_path,
        "--baseline",
        "base.gguf",
        "--candidate",
        "shift.gguf",
        "--domains",
        "math",
        "--kl-runner",
        str(kl),
        "--kl-mode",
        "greedy-prefix",
        "--kl-max-positions",
        "4",
        "--kl-ready-timeout",
        "30",
        "--receipt",
        str(receipt),
    )
    assert code == 1
    cmp = doc["comparisons"][0]
    assert cmp["kl_mode"] == "greedy-prefix"
    assert cmp["overall"]["kl_positions"] == 4
    assert "not teacher-forced" in cmp["kl_semantics"]
    assert "KL mode: greedy-prefix" in qg.format_comparison(cmp)
    body = receipt.read_text(encoding="utf-8")
    loaded = json.loads(body)
    from test_receipt import _assert_gate_receipt

    _assert_gate_receipt(loaded)
    assert loaded["metrics"]["kl_mode"] == "greedy-prefix"
    assert loaded["metrics"]["kl_positions"] == 4
    assert "teacher-forced" not in body
    assert qg.corpus_text("math") not in body
