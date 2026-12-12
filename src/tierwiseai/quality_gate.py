"""tierwise quality-gate: did a smaller quant lose intelligence?

Why llama-perplexity and not llama-server
-----------------------------------------
Delta NLL needs teacher forcing: score fixed text token by token. llama.cpp b13104
llama-server `/completion` reports `n_probs`/`completion_probabilities` for *generated*
tokens only (tools/server/README.md). `echo` does not fill prompt logprobs, and
`n_predict: 0` returns an empty list. `llama-perplexity` scores the text in one
pass and prints a running mean NLL per chunk (`--ppl-output-type 1`), which is what this
module parses. `--ple` is a common option (LLAMA_EXAMPLE_COMMON in common/arg.cpp), so the
Qwen4 PLE shard is passed to llama-perplexity exactly as it is to llama-server.

The Windows setup scripts install only llama-cli, llama-server and llama-completion.
Official b13104 `llama-perplexity.exe` loads a stock GGUF. A repacked file splits
each expert tensor into a hot prefix and a `.weight.cold` tail, and an unpatched
binary stops in `check_tensor_dims`. The patched workflow builds `llama-perplexity`
with the other tools. The published `llama-patched-b13104` archives do not include
that binary yet. Repack keeps the publisher's quantized bytes (no re-quantization).
It does not make logits bit-identical: hot/cold summation order moves them by about
as much as moving stock experts between GPU and CPU.

Method
------
Each domain is scored in its own llama-perplexity run over a built-in text (or `--eval-file`).
llama-perplexity scores the second half of every `--ctx` window, so each chunk contributes the
same number of tokens. The running mean NLL after chunk k gives chunk k's own mean NLL by
differencing, and that makes paired baseline/candidate chunk differences available for a
standard error on delta NLL. The corpus is small by design, so read delta NLL together with its
standard error. WikiText-2 through `--eval-file` is the usual reference text.

KL and top-1 agreement are a second, opt-in pass. llama-perplexity does not
print the next-token distribution. ``--kl-runner`` asks llama-server for top-k
logprobs. ``--kl-mode forced`` teacher-forces corpus prefixes (``n_predict`` 1).
``--kl-mode greedy-prefix`` scores each model's own greedy continuation. The
report and the receipt name the mode. ``--kl-logits`` reads a saved
distribution file and is labeled ``logits-file`` unless the file sets ``mode``.
The approximation is recorded as ``kl_support`` (see ``tierwiseai.logprobs``).
A missing distribution is ``kl_status: unavailable``, not a KL of 0. Without
either flag the KL fields are null and the delta-NLL verdict is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

from tierwiseai.errors import UserFacingError
from tierwiseai.exit_codes import EXIT_GATE, EXIT_OK, EXIT_RUNTIME
from tierwiseai.io_util import command_argv

SCHEMA = "tierwise.quality_gate/1"
DOMAINS = ("coding", "math", "reasoning", "writing", "agentic")
DEFAULT_MAX_DELTA_NLL = 0.05
DEFAULT_WARN_FRACTION = 0.5
# Policy constants for the opt-in KL pass, not a published measurement.
DEFAULT_MAX_KL = 0.10
DEFAULT_MIN_TOP1 = 0.90
OFFLOAD_MODES = ("fit", "cpu-moe", "none")
# Runners that cannot score a fixed text. Named in the error so the fix is obvious.
_WRONG_RUNNERS = ("server", "completion", "llama-cli", "bench")

PASS, WARN, FAIL = "pass", "warn", "fail"
_RANK = {PASS: 0, WARN: 1, FAIL: 2}


# --------------------------------------------------------------------------- corpus


def corpus_text(domain: str) -> str:
    """Built-in text for one domain (src/tierwiseai/data/qg_corpus_<domain>.txt)."""
    if domain not in DOMAINS:
        raise UserFacingError(f"unknown built-in domain {domain!r}; use one of {', '.join(DOMAINS)}")
    try:
        path = resources.files("tierwiseai").joinpath("data", f"qg_corpus_{domain}.txt")
        return path.read_text(encoding="utf-8")
    except (OSError, FileNotFoundError) as exc:
        raise UserFacingError(f"built-in corpus file for {domain} is missing: {exc}") from exc


def parse_domains(text: str | Sequence[str] | None) -> list[str]:
    if text is None:
        return list(DOMAINS)
    parts = [p.strip() for p in (text.split(",") if isinstance(text, str) else text) if str(p).strip()]
    for part in parts:
        if part not in DOMAINS:
            raise UserFacingError(f"unknown domain {part!r}; use {', '.join(DOMAINS)}")
    seen: list[str] = []
    for part in parts:
        if part not in seen:
            seen.append(part)
    return seen


@dataclass
class EvalSet:
    """One scored text. `name` is the domain label in every table."""

    name: str
    text: str
    source: str  # "builtin" or the --eval-file path

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def build_eval_sets(domains: Sequence[str], eval_files: Sequence[str | Path] = (), *, builtin: bool = True) -> list[EvalSet]:
    sets: list[EvalSet] = []
    if builtin:
        for domain in domains:
            sets.append(EvalSet(domain, corpus_text(domain), "builtin"))
    used = {s.name for s in sets}
    for item in eval_files:
        path = Path(item)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise UserFacingError(f"cannot read --eval-file {path}: {exc}") from exc
        if not text.strip():
            raise UserFacingError(f"--eval-file {path} is empty")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem) or "custom"
        base, n = name, 2
        while name in used:
            name, n = f"{base}-{n}", n + 1
        used.add(name)
        sets.append(EvalSet(name, text, str(path)))
    if not sets:
        raise UserFacingError("nothing to score: pass at least one --domains value or --eval-file")
    return sets


def corpus_fingerprint(sets: Sequence[EvalSet], *, ctx: int, chunks: int) -> str:
    """Two results are comparable only when this matches (same text, window, chunk cap)."""
    h = hashlib.sha256()
    h.update(f"ctx={ctx};chunks={chunks};".encode())
    for s in sets:
        h.update(f"{s.name}:{s.sha256};".encode())
    return h.hexdigest()


def write_eval_files(sets: Sequence[EvalSet], work_dir: Path) -> dict[str, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for s in sets:
        path = work_dir / f"qg-{s.name}.txt"
        path.write_text(s.text, encoding="utf-8", newline="\n")
        out[s.name] = path
    return out


# --------------------------------------------------------------------------- command


def build_perplexity_argv(
    runner: str | Sequence[str],
    model: str,
    eval_file: str | Path,
    *,
    ple: str | Sequence[str] | None = None,
    ctx: int = 512,
    batch: int = 512,
    chunks: int = 0,
    offload: str = "fit",
    load_mode: str | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """llama-perplexity b13104 command. Every flag below is in common/arg.cpp for that example.

    -m, -f, -c, -b, -ngl, --fit, --n-cpu-moe, --ple, --load-mode, --no-warmup and --chunks are
    registered for LLAMA_EXAMPLE_PERPLEXITY (or for every example); --ppl-output-type is
    perplexity only.
    """
    if offload not in OFFLOAD_MODES:
        raise ValueError(f"unknown --offload {offload!r}; use one of {', '.join(OFFLOAD_MODES)}")
    if ctx < 64 or batch < 1:
        raise ValueError("--ctx must be at least 64 and --batch at least 1")
    argv: list[str] = [runner] if isinstance(runner, str) else list(runner)
    argv += ["-m", str(model)]
    for shard in ([ple] if isinstance(ple, str) else list(ple or [])):
        argv += ["--ple", str(shard)]
    argv += ["-f", str(eval_file), "-c", str(ctx), "-b", str(batch), "--ppl-output-type", "1", "--no-warmup"]
    if chunks and chunks > 0:
        argv += ["--chunks", str(int(chunks))]
    if offload == "fit":
        # Same shape as the bench "stock" row: no -ngl, so --fit may choose the split.
        argv += ["--fit", "on"]
    elif offload == "cpu-moe":
        argv += ["-ngl", "99", "--n-cpu-moe", "99"]
    if load_mode:
        argv += ["--load-mode", load_mode]
    argv += list(extra)
    return argv


def ps_quote(arg: str) -> str:
    if arg and all(c.isalnum() or c in "-_./:\\=+," for c in arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def ps_command(argv: Sequence[str]) -> str:
    """PowerShell 5.1 line. A quoted program path needs the call operator."""
    quoted = [ps_quote(a) for a in argv]
    if quoted and quoted[0] != argv[0]:
        quoted[0] = "& " + quoted[0]
    return " ".join(quoted)


def check_runner(runner: str | Sequence[str]) -> None:
    exe = runner if isinstance(runner, str) else (runner[-1] if runner else "")
    base = os.path.basename(str(exe).replace("\\", "/")).lower()
    if any(word in base for word in _WRONG_RUNNERS):
        raise UserFacingError(
            f"--runner {exe} cannot score a fixed text. llama-server /completion returns probabilities "
            "for generated tokens only, with no prompt logprobs, and llama-completion and llama-cli do "
            "not print a perplexity. Use llama-perplexity (see docs/PHASE2_SPRINT2.md for the Windows unpack)."
        )


def check_runner_exists(runner: str | Sequence[str]) -> None:
    if not isinstance(runner, str):
        return
    if os.path.isfile(runner) or shutil.which(runner):
        return
    raise UserFacingError(
        f"llama-perplexity was not found as {runner!r}. The TierWise Windows setup installs only llama-cli, "
        "llama-server and llama-completion. Unpack the official b13104 zip beside it and pass "
        "--runner <dir>\\llama-perplexity.exe (steps in docs/PHASE2_SPRINT2.md)."
    )


# --------------------------------------------------------------------------- parsing

_TENSOR_DIMS = re.compile(
    r"check_tensor_dims:\s*tensor '([^']+)' has wrong shape;\s*expected ([0-9, ]+),\s*got ([0-9, ]+)"
)
_FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)")
_ROW_T1 = re.compile(r"^\s*(\d+)\s+([0-9]+\.[0-9]+)\s+(-?[0-9]+\.[0-9]+)\s+([0-9]+\.[0-9]+|nan|inf)\s*$", re.M)
_ROW_T0 = re.compile(r"\[(\d+)\]\s*([0-9]+\.[0-9]+)\s*,")
_CHUNKS = re.compile(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+)")


def parse_perplexity_output(text: str, *, ctx: int | None = None) -> dict[str, Any]:
    """Pull cumulative NLL per chunk out of llama-perplexity output (stdout and stderr merged).

    `--ppl-output-type 1` rows are `<token offset>  <ppl>  <mean nll>  <se>`. Type 0 rows
    (`[k]ppl,`) carry only a rounded PPL, so the NLL is its log. Both give the same differenced
    per-chunk NLL; type 1 has more digits.
    """
    final = None
    for m in _FINAL.finditer(text):
        final = (float(m.group(1)), float(m.group(2)))
    header = None
    for m in _CHUNKS.finditer(text):
        header = (int(m.group(1)), int(m.group(2)))
    n_ctx = ctx if ctx else (header[1] if header else None)
    cum: list[float] = []
    cum_se: list[float | None] = []
    rows = _ROW_T1.findall(text)
    if rows and n_ctx:
        by_index: dict[int, tuple[float, float | None]] = {}
        for offset, _ppl, nll, se in rows:
            try:
                se_v: float | None = float(se)
            except ValueError:
                se_v = None
            by_index[int(offset) // int(n_ctx)] = (float(nll), se_v)
        for k in sorted(by_index):
            cum.append(by_index[k][0])
            cum_se.append(by_index[k][1])
    else:
        t0 = _ROW_T0.findall(text)
        seen: dict[int, float] = {}
        for idx, ppl in t0:
            seen[int(idx)] = math.log(float(ppl)) if float(ppl) > 0 else float("nan")
        for k in sorted(seen):
            cum.append(seen[k])
            cum_se.append(None)
    chunk_nll: list[float] = []
    prev_total = 0.0
    for k, mean in enumerate(cum, start=1):
        total = mean * k
        chunk_nll.append(total - prev_total)
        prev_total = total
    return {
        "ppl": final[0] if final else None,
        "ppl_se": final[1] if final else None,
        "mean_nll": cum[-1] if cum else (math.log(final[0]) if final and final[0] > 0 else None),
        "n_chunks": len(cum) or (header[0] if header else 0),
        "chunk_nll": chunk_nll,
        "nll_se": cum_se[-1] if cum_se else None,
        "has_final": final is not None,
    }


def tail_lines(text: str, n: int = 25) -> list[str]:
    return text.splitlines()[-n:]


def explain_runner_failure(text: str) -> str | None:
    """Actionable message when an unpatched llama-perplexity rejects a repacked GGUF."""
    match = _TENSOR_DIMS.search(text or "")
    if not match:
        return None
    name, expected, got = match.group(1), match.group(2).strip(), match.group(3).strip()
    return (
        f"check_tensor_dims: tensor {name!r} has wrong shape; expected {expected}, got {got}. "
        "A repacked GGUF keeps the hot experts in the original tensor and the tail in "
        f"{name}.cold, so the expert count is no longer the stock count. "
        "Official llama.cpp b13104 llama-perplexity cannot load that shape. "
        "Use a llama-perplexity built by .github/workflows/build-patched-llama.yml "
        "(the patched loader accepts .weight.cold). "
        "The published llama-patched-b13104 archives do not include llama-perplexity yet."
    )


# --------------------------------------------------------------------------- running


@dataclass
class ModelSpec:
    label: str
    path: str
    ple: list[str] = field(default_factory=list)
    runner: str | None = None
    extra: list[str] = field(default_factory=list)


def label_for(path: str) -> str:
    name = os.path.basename(str(path).replace("\\", "/"))
    name = re.sub(r"-0000\d-of-0000\d", "", name)
    name = re.sub(r"\.gguf$", "", name, flags=re.I)
    return re.sub(r"^Qwen4-35B-A3B-", "", name) or name


def run_one(
    argv: Sequence[str],
    *,
    log_path: Path,
    timeout_s: float,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    full_env = dict(os.environ)
    full_env.setdefault("LLAMA_GPU_NO_HOST_FALLBACK", "1")
    full_env.update(env or {})
    t0 = time.monotonic()
    row: dict[str, Any] = {"argv": list(argv), "log": str(log_path)}
    try:
        proc = subprocess.run(
            command_argv(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=full_env,
            timeout=timeout_s,
            check=False,
        )
        output = proc.stdout.decode("utf-8", "replace")
        row["exit_code"] = proc.returncode
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
        row["status"] = "timeout"
        row["seconds"] = round(time.monotonic() - t0, 2)
        log_path.write_text(output, encoding="utf-8", errors="replace")
        row["log_tail"] = tail_lines(output)
        return row
    except OSError as exc:
        row["status"] = "failed"
        row["error"] = str(exc)[:300]
        row["seconds"] = round(time.monotonic() - t0, 2)
        return row
    row["seconds"] = round(time.monotonic() - t0, 2)
    log_path.write_text(output, encoding="utf-8", errors="replace")
    parsed = parse_perplexity_output(output)
    if row["exit_code"] != 0 or not parsed["has_final"] or not parsed["chunk_nll"]:
        row["status"] = "failed"
        row["log_tail"] = tail_lines(output)
        explained = explain_runner_failure(output)
        if explained:
            row["error"] = explained
        return row
    row["status"] = "ok"
    row.update(parsed)
    return row


def _domain_entry(row: dict[str, Any], scored_per_chunk: int) -> dict[str, Any]:
    if row.get("status") != "ok":
        return {k: row.get(k) for k in ("status", "exit_code", "error", "seconds", "log_tail", "log")}
    chunk_nll = [float(x) for x in row["chunk_nll"]]
    mean = statistics.fmean(chunk_nll)
    se = statistics.stdev(chunk_nll) / math.sqrt(len(chunk_nll)) if len(chunk_nll) > 1 else None
    return {
        "status": "ok",
        "n_chunks": len(chunk_nll),
        "tokens_scored": len(chunk_nll) * scored_per_chunk,
        "mean_nll": mean,
        "ppl": math.exp(mean),
        "chunk_nll_se": se,
        "token_nll_se": row.get("nll_se"),
        "reported_ppl": row.get("ppl"),
        "reported_ppl_se": row.get("ppl_se"),
        "chunk_nll": chunk_nll,
        "seconds": row.get("seconds"),
        "log": row.get("log"),
    }


def summarize_model(domains: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ok = {k: v for k, v in domains.items() if v.get("status") == "ok"}
    if not ok:
        return {"status": "failed"}
    chunks = [x for v in ok.values() for x in v["chunk_nll"]]
    mean = statistics.fmean(chunks)
    return {
        "status": "ok" if len(ok) == len(domains) else "partial",
        "mean_nll": mean,
        "ppl": math.exp(mean),
        "n_chunks": len(chunks),
        "tokens_scored": sum(v["tokens_scored"] for v in ok.values()),
        "chunk_nll_se": statistics.stdev(chunks) / math.sqrt(len(chunks)) if len(chunks) > 1 else None,
    }


def score_model(
    spec: ModelSpec,
    sets: Sequence[EvalSet],
    files: dict[str, Path],
    *,
    runner: str | Sequence[str],
    ctx: int,
    batch: int,
    chunks: int,
    offload: str,
    load_mode: str | None,
    extra: Sequence[str],
    work_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    domains: dict[str, dict[str, Any]] = {}
    scored_per_chunk = ctx - 1 - ctx // 2
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.label)
    model_runner = spec.runner or runner
    model_extra = [*extra, *spec.extra]
    for s in sets:
        argv = build_perplexity_argv(
            model_runner, spec.path, files[s.name], ple=spec.ple, ctx=ctx, batch=batch, chunks=chunks,
            offload=offload, load_mode=load_mode, extra=model_extra,
        )
        row = run_one(argv, log_path=work_dir / f"{safe}-{s.name}.log", timeout_s=timeout_s)
        domains[s.name] = _domain_entry(row, scored_per_chunk)
        domains[s.name]["argv"] = argv
    return {"label": spec.label, "path": spec.path, "ple": spec.ple, "domains": domains, "overall": summarize_model(domains)}


# --------------------------------------------------------------------------- compare


def verdict(delta: float | None, *, max_delta: float, warn_fraction: float) -> str:
    """fail above max_delta, warn above warn_fraction * max_delta, otherwise pass (better is a pass)."""
    if delta is None or math.isnan(delta):
        return FAIL
    if delta > max_delta:
        return FAIL
    if delta > max_delta * warn_fraction:
        return WARN
    return PASS


def _paired(base: Sequence[float], cand: Sequence[float]) -> tuple[float, float | None]:
    diffs = [c - b for b, c in zip(base, cand)]
    mean = statistics.fmean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return mean, se


def _kl_blank() -> dict[str, Any]:
    return {
        "kl_divergence": None,
        "kl_divergence_max": None,
        "top1_agreement": None,
        "kl_status": "not_measured",
        "kl_support": None,
        "kl_positions": 0,
        "kl_infinite": False,
        "kl_verdict": None,
        "kl_position_methods": [],
        "kl_leftover_positions": 0,
        "kl_closed_positions": 0,
        "kl_intersection_positions": 0,
    }


def _worse(left: str, right: str) -> str:
    return left if _RANK.get(left, 2) >= _RANK.get(right, 2) else right


def _copy_kl(target: dict[str, Any], metrics: Mapping[str, Any]) -> None:
    for key in (
        "kl_divergence",
        "kl_divergence_max",
        "top1_agreement",
        "kl_status",
        "kl_support",
        "kl_positions",
        "kl_infinite",
        "kl_verdict",
        "kl_position_methods",
        "kl_leftover_positions",
        "kl_closed_positions",
        "kl_intersection_positions",
    ):
        target[key] = metrics.get(key)


def attach_kl_comparison(
    cmp: dict[str, Any],
    logprobs: dict[str, Any] | None,
    *,
    max_kl: float = DEFAULT_MAX_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    warn_fraction: float = DEFAULT_WARN_FRACTION,
) -> bool:
    """Add KL fields to one comparison. Returns True when a requested score is missing.

    ``logprobs`` is None when the pass was not requested. Otherwise it carries
    ``baseline`` and ``candidate`` maps of domain to position distributions
    (token string to natural log probability), plus ``ref_support`` and
    ``cand_support`` (``full`` or ``topk``).
    """
    rows: list[dict[str, Any]] = cmp["domains"]
    overall: dict[str, Any] = cmp["overall"]
    if logprobs is None:
        for row in rows + [overall]:
            row.update(_kl_blank())
        cmp["kl_semantics"] = None
        cmp["error_bars"] = None
        return False
    from tierwiseai.logprobs import score_domains

    names = [row["domain"] for row in rows]
    scored = score_domains(
        logprobs.get("baseline") or {},
        logprobs.get("candidate") or {},
        ref_support=str(logprobs.get("ref_support") or "topk"),
        cand_support=str(logprobs.get("cand_support") or "topk"),
        max_kl=max_kl,
        min_top1=min_top1,
        warn_fraction=warn_fraction,
        domain_names=names,
    )
    notes: list[str] = cmp.setdefault("notes", [])
    for row in rows:
        metrics = scored["domains"].get(row["domain"]) or _kl_blank()
        _copy_kl(row, metrics)
        if "delta_nll" in row and metrics.get("kl_verdict") in (PASS, WARN, FAIL):
            row["nll_status"] = row["status"]
            row["status"] = _worse(row["nll_status"], metrics["kl_verdict"])
        if metrics.get("length_mismatch"):
            notes.append(
                f"{row['domain']}: reference and candidate logprob sequences differ in length; "
                "the shared prefix is paired"
            )
    _copy_kl(overall, scored["overall"])
    bars = scored.get("error_bars")
    cmp["error_bars"] = bars
    overall["error_bars"] = bars
    if "delta_nll" in overall and scored["overall"].get("kl_verdict") in (PASS, WARN, FAIL):
        overall["nll_status"] = overall["status"]
        overall["status"] = _worse(overall["nll_status"], scored["overall"]["kl_verdict"])
    failing = [row["domain"] for row in rows if row.get("status") == FAIL]
    if failing and overall.get("status") == PASS:
        overall["status"] = WARN
        note = "overall is inside the limit, but these domains are not: " + ", ".join(failing)
        if note not in notes:
            notes.append(note)
    cmp["verdict"] = overall.get("status", FAIL)
    cmp["worst_status"] = (
        max((row.get("status", FAIL) for row in rows + [overall]), key=lambda item: _RANK.get(item, 2))
        if rows
        else FAIL
    )
    cmp["kl_semantics"] = scored["semantics"] if scored["overall"].get("kl_status") == "ok" else None
    cmp["max_kl"] = max_kl
    cmp["min_top1"] = min_top1
    return bool(scored["runtime_error"])


def compare(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_delta_nll: float = DEFAULT_MAX_DELTA_NLL,
    warn_fraction: float = DEFAULT_WARN_FRACTION,
    logprobs: dict[str, Any] | None = None,
    max_kl: float = DEFAULT_MAX_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
) -> dict[str, Any]:
    """delta NLL = candidate - baseline, in nats per token. Positive means the candidate is worse."""
    rows: list[dict[str, Any]] = []
    all_base: list[float] = []
    all_cand: list[float] = []
    notes: list[str] = []
    for name, b in baseline["domains"].items():
        c = candidate["domains"].get(name)
        row: dict[str, Any] = {"domain": name}
        if not c or b.get("status") != "ok" or c.get("status") != "ok":
            row.update(status=FAIL, reason="the baseline or candidate run for this domain did not finish")
            rows.append(row)
            continue
        n = min(len(b["chunk_nll"]), len(c["chunk_nll"]))
        if len(b["chunk_nll"]) != len(c["chunk_nll"]):
            notes.append(
                f"{name}: baseline has {len(b['chunk_nll'])} chunks and candidate has {len(c['chunk_nll'])}; "
                f"the first {n} are paired. A different tokenizer or chunk cap changes this."
            )
        delta, se = _paired(b["chunk_nll"][:n], c["chunk_nll"][:n])
        all_base += b["chunk_nll"][:n]
        all_cand += c["chunk_nll"][:n]
        status = verdict(delta, max_delta=max_delta_nll, warn_fraction=warn_fraction)
        noisy = se is not None and 1.96 * se > max_delta_nll
        row.update(
            baseline_nll=b["mean_nll"],
            candidate_nll=c["mean_nll"],
            delta_nll=delta,
            delta_nll_se=se,
            baseline_ppl=b["ppl"],
            candidate_ppl=c["ppl"],
            ppl_change_pct=(math.exp(c["mean_nll"] - b["mean_nll"]) - 1.0) * 100.0,
            tokens_scored=min(b["tokens_scored"], c["tokens_scored"]),
            status=status,
            noisy=noisy,
        )
        rows.append(row)
    overall: dict[str, Any] = {}
    if all_base:
        delta, se = _paired(all_base, all_cand)
        status = verdict(delta, max_delta=max_delta_nll, warn_fraction=warn_fraction)
        b_mean, c_mean = statistics.fmean(all_base), statistics.fmean(all_cand)
        failing = [r["domain"] for r in rows if r.get("status") == FAIL]
        if failing and status == PASS:
            status = WARN
            notes.append("overall delta NLL is inside the limit, but these domains are not: " + ", ".join(failing))
        overall = {
            "baseline_nll": b_mean,
            "candidate_nll": c_mean,
            "delta_nll": delta,
            "delta_nll_se": se,
            "baseline_ppl": math.exp(b_mean),
            "candidate_ppl": math.exp(c_mean),
            "ppl_change_pct": (math.exp(c_mean - b_mean) - 1.0) * 100.0,
            "status": status,
            "noisy": se is not None and 1.96 * se > max_delta_nll,
        }
    else:
        overall = {"status": FAIL, "reason": "no domain finished for both models"}
    scored = [r for r in rows if "delta_nll" in r]
    worst = max(scored, key=lambda r: r["delta_nll"])["domain"] if scored else None
    if overall.get("noisy"):
        notes.append(
            "the standard error on delta NLL is wide for this corpus size; use --eval-file with WikiText-2 "
            "or raise --chunks before trusting a small delta"
        )
    worst_status = max((r.get("status", FAIL) for r in rows + [overall]), key=lambda s: _RANK.get(s, 2)) if rows else FAIL
    result = {
        "baseline": baseline["label"],
        "candidate": candidate["label"],
        "max_delta_nll": max_delta_nll,
        "warn_fraction": warn_fraction,
        "overall": overall,
        "domains": rows,
        "worst_domain": worst,
        "verdict": overall.get("status", FAIL),
        "worst_status": worst_status,
        "notes": notes,
    }
    attach_kl_comparison(result, logprobs, max_kl=max_kl, min_top1=min_top1, warn_fraction=warn_fraction)
    return result


def _fmt(v: float | None, spec: str = ".4f") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def format_comparison(cmp: dict[str, Any]) -> str:
    lines = [
        f"{cmp['candidate']} vs {cmp['baseline']}  (delta NLL = candidate - baseline, nats/token; "
        f"fail > {cmp['max_delta_nll']}, warn > {cmp['max_delta_nll'] * cmp['warn_fraction']:.4g})",
        "domain       base NLL   cand NLL    d NLL (+/- se)   PPL %    tokens  verdict",
    ]
    for r in cmp["domains"] + [dict(cmp["overall"], domain="OVERALL")]:
        if "delta_nll" not in r:
            lines.append(f"{r['domain']:<12} {'-':>9} {'-':>10} {'-':>17} {'-':>8} {'-':>8}  {r.get('status', FAIL).upper()}  {r.get('reason', '')}")
            continue
        se = r.get("delta_nll_se")
        delta = f"{r['delta_nll']:+.4f}" + (f" +/- {se:.4f}" if se is not None else "")
        lines.append(
            f"{r['domain']:<12} {r['baseline_nll']:>9.4f} {r['candidate_nll']:>10.4f} {delta:>17} "
            f"{r['ppl_change_pct']:>+7.2f}% {r.get('tokens_scored', '-'):>8}  {r['status'].upper()}"
            + ("  (noisy)" if r.get("noisy") else "")
        )
    if cmp.get("worst_domain"):
        lines.append(f"largest loss: {cmp['worst_domain']}")
    lines += [f"note: {n}" for n in cmp.get("notes", [])]
    lines.extend(_format_kl_lines(cmp))
    lines.append(f"VERDICT {cmp['candidate']}: {str(cmp['verdict']).upper()}")
    return "\n".join(lines)


def _format_position_support(overall: Mapping[str, Any]) -> str | None:
    """One line of per-position support counts. Omitted for full-vocab KL."""
    support = overall.get("kl_support")
    if support not in {"topk_leftover_bucket", "topk_intersection_renormalized"}:
        return None
    leftover_n = overall.get("kl_leftover_positions")
    closed_n = overall.get("kl_closed_positions")
    intersection_n = overall.get("kl_intersection_positions")
    counts = (leftover_n, closed_n, intersection_n)
    if not all(isinstance(count, int) and not isinstance(count, bool) for count in counts):
        return None
    note = ""
    if support == "topk_leftover_bucket" and intersection_n:
        note = " (intersection positions are not in the leftover mean)"
    return (
        f"KL positions: {leftover_n} leftover, {closed_n} closed-head residual, "
        f"{intersection_n} intersection{note}"
    )


def _kl_mode_line(mode: str | None) -> str | None:
    labels = {
        "forced": "KL mode: forced (teacher-forced corpus prefixes, n_predict 1). Not greedy-prefix.",
        "greedy-prefix": "KL mode: greedy-prefix (each model's own temperature-0 continuation). Not teacher-forced corpus KL.",
        "logits-file": "KL mode: logits-file (tierwise.kl_logits/1). Not a llama-server forced or greedy-prefix pass.",
    }
    return labels.get(str(mode or ""))


def _format_kl_lines(cmp: dict[str, Any]) -> list[str]:
    overall = cmp.get("overall") or {}
    status = overall.get("kl_status") or "not_measured"
    mode_line = _kl_mode_line(cmp.get("kl_mode") or overall.get("kl_mode"))
    if status == "not_measured":
        return [
            "KL: not measured (delta NLL only). "
            "Pass --kl-runner or --kl-logits to score KL and top-1 agreement. "
            "--kl-mode forced teacher-forces corpus prefixes. "
            "--kl-mode greedy-prefix scores each model's own continuation."
        ]
    if status != "ok":
        lines = [line for line in (mode_line,) if line]
        lines.append(f"KL: {status}. No distribution was scored, so this is not a KL of 0.")
        return lines
    lines = []
    if mode_line:
        lines.append(mode_line)
    lines += [
        f"KL support: {overall.get('kl_support')}  "
        f"(fail mean KL > {cmp.get('max_kl', DEFAULT_MAX_KL)}, "
        f"fail top-1 < {cmp.get('min_top1', DEFAULT_MIN_TOP1)})",
    ]
    position_line = _format_position_support(overall)
    if position_line:
        lines.append(position_line)
    lines.append("domain       KL mean    KL max     top-1")
    for row in list(cmp.get("domains") or []) + [dict(overall, domain="OVERALL")]:
        lines.append(
            f"{str(row.get('domain')):<12} {_fmt(row.get('kl_divergence')):>9} "
            f"{_fmt(row.get('kl_divergence_max')):>9} {_fmt(row.get('top1_agreement'), '.3f'):>9}"
        )
    if overall.get("kl_infinite"):
        lines.append("KL is infinite on at least one token (the candidate put no mass where the reference had some).")
    bars = cmp.get("error_bars") or overall.get("error_bars")
    if isinstance(bars, dict) and bars.get("n_prompts"):
        kl_bar = bars.get("kl") or {}
        top_bar = bars.get("top1") or {}
        lines.append(
            "Prompt bootstrap ({resamples} resamples, seed {seed}, {n} prompts, paired A/B): "
            "KL {kl} [{kl_lo}, {kl_hi}] se {kl_se}; top-1 {top} [{top_lo}, {top_hi}] se {top_se}".format(
                resamples=bars.get("resamples"),
                seed=bars.get("seed"),
                n=bars.get("n_prompts"),
                kl=_fmt(kl_bar.get("point")),
                kl_lo=_fmt(kl_bar.get("lo")),
                kl_hi=_fmt(kl_bar.get("hi")),
                kl_se=_fmt(kl_bar.get("se")),
                top=_fmt(top_bar.get("point"), ".3f"),
                top_lo=_fmt(top_bar.get("lo"), ".3f"),
                top_hi=_fmt(top_bar.get("hi"), ".3f"),
                top_se=_fmt(top_bar.get("se"), ".3f"),
            )
        )
    if cmp.get("kl_semantics"):
        lines.append(str(cmp["kl_semantics"]))
    return lines


# --------------------------------------------------------------------------- reference files


def load_reference(path: str | Path) -> dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UserFacingError(f"cannot read --reference-json {path}: {exc}") from exc
    if doc.get("schema") != SCHEMA:
        raise UserFacingError(f"--reference-json {path} is not a tierwise quality-gate result (schema {SCHEMA})")
    models = doc.get("models") or []
    base = doc.get("baseline") or (models[0]["label"] if models else None)
    for model in models:
        if model.get("label") == base:
            return {"model": model, "fingerprint": doc.get("corpus_fingerprint"), "doc": doc}
    raise UserFacingError(f"--reference-json {path} has no baseline model")


def run_gate(
    *,
    runner: str | Sequence[str],
    baseline: ModelSpec | None,
    candidates: Sequence[ModelSpec],
    sets: Sequence[EvalSet],
    reference: dict[str, Any] | None = None,
    ctx: int = 512,
    batch: int = 512,
    chunks: int = 0,
    offload: str = "fit",
    load_mode: str | None = None,
    extra: Sequence[str] = (),
    max_delta_nll: float = DEFAULT_MAX_DELTA_NLL,
    warn_fraction: float = DEFAULT_WARN_FRACTION,
    max_kl: float = DEFAULT_MAX_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    work_dir: Path | None = None,
    timeout_s: float = 3600.0,
    on_progress=None,
) -> dict[str, Any]:
    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="tierwise-quality-gate-"))
    files = write_eval_files(sets, work_dir)
    fingerprint = corpus_fingerprint(sets, ctx=ctx, chunks=chunks)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "corpus_fingerprint": fingerprint,
        "settings": {
            "ctx": ctx, "batch": batch, "chunks": chunks, "offload": offload, "load_mode": load_mode,
            "scored_tokens_per_chunk": ctx - 1 - ctx // 2, "max_delta_nll": max_delta_nll, "warn_fraction": warn_fraction,
            "max_kl": max_kl, "min_top1": min_top1,
        },
        "eval_sets": [{"name": s.name, "source": s.source, "chars": len(s.text), "sha256": s.sha256} for s in sets],
        "models": [],
        "comparisons": [],
    }
    kw: dict[str, Any] = dict(
        runner=runner, ctx=ctx, batch=batch, chunks=chunks, offload=offload, load_mode=load_mode,
        extra=extra, work_dir=work_dir, timeout_s=timeout_s,
    )
    if reference is not None:
        if reference.get("fingerprint") != fingerprint:
            raise UserFacingError(
                "--reference-json was scored on a different corpus, --ctx or --chunks "
                f"(reference {str(reference.get('fingerprint'))[:12]}, this run {fingerprint[:12]}). "
                "Re-run the baseline with the same settings."
            )
        base_result = reference["model"]
    else:
        assert baseline is not None
        base_result = score_model(baseline, sets, files, **kw)
    result["baseline"] = base_result["label"]
    result["models"].append(base_result)
    if on_progress:
        on_progress(result)
    for spec in candidates:
        cand = score_model(spec, sets, files, **kw)
        result["models"].append(cand)
        result["comparisons"].append(
            compare(base_result, cand, max_delta_nll=max_delta_nll, warn_fraction=warn_fraction)
        )
        if on_progress:
            on_progress(result)
    return result


def dry_run_lines(
    runner: str | Sequence[str],
    models: Sequence[ModelSpec],
    sets: Sequence[EvalSet],
    work_dir: Path,
    **kwargs: Any,
) -> list[str]:
    lines: list[str] = []
    shared_extra = list(kwargs.get("extra") or ())
    for spec in models:
        call = dict(kwargs)
        call["extra"] = shared_extra + list(spec.extra)
        model_runner = spec.runner or runner
        for s in sets:
            argv = build_perplexity_argv(model_runner, spec.path, work_dir / f"qg-{s.name}.txt", ple=spec.ple, **call)
            lines += [f"# {spec.label} / {s.name}", ps_command(argv)]
    return lines


def exit_code(result: dict[str, Any]) -> int:
    """0 pass (warn included), 1 gate fail, 3 runner or logprobs failure.

    A requested KL pass that returns no distribution is 3. It is not a KL of 0
    and it is not a delta-NLL pass.
    """
    if result.get("kl_runtime_error"):
        return EXIT_RUNTIME
    for model in result.get("models", []):
        domains = model.get("domains") or {}
        for domain in domains.values():
            if domain.get("status") not in ("ok", None):
                return EXIT_RUNTIME
        overall = model.get("overall") or {}
        if domains and overall.get("status") not in ("ok", "partial", None):
            return EXIT_RUNTIME
    for cmp in result.get("comparisons", []):
        if cmp.get("verdict") == FAIL:
            return EXIT_GATE
    return EXIT_OK


def apply_kl(
    result: dict[str, Any],
    kl_by_label: Mapping[str, Mapping[str, Any]],
    *,
    max_kl: float = DEFAULT_MAX_KL,
    min_top1: float = DEFAULT_MIN_TOP1,
    warn_fraction: float = DEFAULT_WARN_FRACTION,
    kl_mode: str | None = None,
) -> None:
    """Score KL for comparisons already produced by ``run_gate``.

    ``kl_mode`` is ``forced``, ``greedy-prefix``, or ``logits-file``. It is
    written on the comparison so those measurements are not interchangeable.
    """
    runtime = False
    base_label = result.get("baseline")
    for cmp in result.get("comparisons") or []:
        base = kl_by_label.get(base_label) or {}
        cand = kl_by_label.get(cmp.get("candidate")) or {}
        if base.get("status") == "failed" or cand.get("status") == "failed" or not base or not cand:
            runtime = True
        logprobs = {
            "baseline": {
                name: row.get("positions") or []
                for name, row in (base.get("domains") or {}).items()
                if row.get("status") == "ok"
            },
            "candidate": {
                name: row.get("positions") or []
                for name, row in (cand.get("domains") or {}).items()
                if row.get("status") == "ok"
            },
            "ref_support": _pack_support(base),
            "cand_support": _pack_support(cand),
        }
        if attach_kl_comparison(
            cmp, logprobs, max_kl=max_kl, min_top1=min_top1, warn_fraction=warn_fraction
        ):
            runtime = True
        mode = kl_mode or base.get("kl_mode") or cand.get("kl_mode")
        if mode:
            from tierwiseai.logprobs import MODE_NOTES

            cmp["kl_mode"] = mode
            cmp["overall"]["kl_mode"] = mode
            for row in cmp.get("domains") or []:
                row["kl_mode"] = mode
            note = MODE_NOTES.get(str(mode))
            if note:
                support = cmp.get("kl_semantics")
                cmp["kl_semantics"] = f"{note} {support}" if support else note
    result["kl_runtime_error"] = runtime
    settings = result.get("settings")
    if isinstance(settings, dict):
        settings["max_kl"] = max_kl
        settings["min_top1"] = min_top1
        if kl_mode:
            settings["kl_mode"] = kl_mode


def _pack_support(pack: Mapping[str, Any]) -> str:
    supports = {str(row.get("support") or "topk") for row in (pack.get("domains") or {}).values()}
    if supports == {"full"}:
        return "full"
    return "topk"
