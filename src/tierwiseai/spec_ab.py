"""Opt-in A/B harness: repacked GGUF on llama-server, with and without MTP drafting.

Why a server and not llama-completion
-------------------------------------
llama.cpp b13104 registers `--spec-type` and `--spec-draft-n-max` only for the
speculative, server and cli examples (common/arg.cpp). `llama-completion` is not in that
list, and tools/completion/completion.cpp has no speculative code, so the one-shot
bench runner cannot draft. `llama-server` can: MTP runs on the weights of the loaded
model (shares_model = !has_draft in common/common.cpp), and the loader keeps the
NextN block when the spec type is draft-mtp (load_mtp).

This module never touches bench.ps1 or the default `repacked` argv. It starts a
llama-server per variant, sends one greedy /completion request set, reads the
server's own `timings` block, and prints a comparison. Nothing here runs unless
the user calls `tierwise spec-ab`.

Each variant also records `ready_s`: seconds from process start to /health ok. That is
the persistent-server load cost, and with `--load-mode none,mmap` it A/Bs the
repacked cold-load question on the same machine.
"""

from __future__ import annotations

import json
import os
import re
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from tierwiseai.exit_codes import EXIT_GATE, EXIT_OK, EXIT_RUNTIME
from tierwiseai.io_util import command_argv
from tierwiseai.planner import MTP_DRAFT_CAP, clamp_spec_drafts

# Same cold rule the bench uses for repacked GGUFs (scripts/windows/bench.ps1 Get-RepackArgv).
COLD_RULE = r"\.weight\.cold$=CPU"
# llama.cpp loads the NextN block only when draft-mtp is requested. repack does not charge
# it to the VRAM budget, so by default its experts are kept on the CPU to stay inside it.
MTP_EXPERT_RULE = r"blk\.{block}\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"
# Worth keeping only if decode is clearly faster (project rule: ignore 1-2 % wins).
WORTH_IT_DECODE_SPEEDUP = 1.15
LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")


@dataclass
class Variant:
    name: str
    load_mode: str
    draft_n: int = 0
    argv: list[str] = field(default_factory=list)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_int_list(text: str | Sequence[int] | None) -> list[int]:
    if text is None:
        return []
    if isinstance(text, str):
        parts = [p.strip() for p in text.split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(p) for p in text]


def detect_mtp_blocks(model: str | Path) -> list[int]:
    """NextN block indexes from the GGUF header. Empty when the file has none."""
    from tierwiseai.gguf_model import read_gguf

    info = read_gguf(str(model))
    return [int(i) for i in getattr(info, "mtp_layers", [])]


def build_server_argv(
    runner: str | Sequence[str],
    model: str,
    *,
    ple: str | None = None,
    load_mode: str = "none",
    draft_n: int = 0,
    mtp_blocks: Sequence[int] = (),
    mtp_experts: str = "cpu",
    ctx: int = 2048,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: Sequence[str] = (),
) -> list[str]:
    """Repacked llama-server command. `draft_n` 0 is the control (no spec flags)."""
    if load_mode not in LOAD_MODES:
        raise ValueError(f"unknown --load-mode {load_mode!r}; use one of {', '.join(LOAD_MODES)}")
    if mtp_experts not in {"cpu", "gpu"}:
        raise ValueError("--mtp-experts must be cpu or gpu")
    argv: list[str] = [runner] if isinstance(runner, str) else list(runner)
    argv += ["-m", str(model)]
    if ple:
        argv += ["--ple", str(ple)]
    rules = [COLD_RULE]
    if draft_n > 0 and mtp_experts == "cpu":
        for block in mtp_blocks:
            rules.append(MTP_EXPERT_RULE.format(block=int(block)))
    argv += [
        "-ngl",
        "99",
        "--fit",
        "off",
        "--load-mode",
        load_mode,
        # One comma-separated -ot: b13101+ keeps only the last repeated -ot.
        "-ot",
        ",".join(rules),
        "-c",
        str(ctx),
        "--parallel",
        "1",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if draft_n > 0:
        argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(int(draft_n))]
    argv += list(extra)
    return argv


def plan_variants(
    runner: str | Sequence[str],
    model: str,
    *,
    ple: str | None,
    load_modes: Sequence[str],
    draft_ns: Sequence[int],
    mtp_blocks: Sequence[int],
    mtp_experts: str,
    ctx: int,
    host: str,
    port: int,
    extra: Sequence[str],
    warnings: list[str] | None = None,
) -> list[Variant]:
    """Control first, then one variant per draft count. MTP variants use the first load mode."""
    warnings = warnings if warnings is not None else []
    drafts: list[int] = []
    for n in draft_ns:
        clamped = clamp_spec_drafts(n, warnings)
        if clamped and clamped > 0 and clamped not in drafts:
            drafts.append(clamped)
    if drafts and not mtp_blocks:
        warnings.append(
            "No NextN/MTP block was found in the model header. draft-mtp will fail to create "
            "its context. Pass --mtp-block if the header is unreadable."
        )
    variants: list[Variant] = []
    common: dict[str, Any] = dict(
        ple=ple, mtp_blocks=mtp_blocks, mtp_experts=mtp_experts, ctx=ctx, host=host, port=port, extra=extra
    )
    for lm in load_modes:
        variants.append(
            Variant(
                f"repacked[{lm}]",
                lm,
                0,
                build_server_argv(runner, model, load_mode=lm, draft_n=0, **common),
            )
        )
    for n in drafts:
        lm = load_modes[0]
        variants.append(
            Variant(
                f"repacked-mtp{n}[{lm}]",
                lm,
                n,
                build_server_argv(runner, model, load_mode=lm, draft_n=n, **common),
            )
        )
    return variants


def _http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
    return json.loads(body) if body.strip() else {}


def _wait_ready(proc: subprocess.Popen, base: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            doc = _http_json(base + "/health", timeout=2.0)
            if str(doc.get("status", "ok")).lower() == "ok":
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.25)
    return False


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=20)


def _tail(path: Path, lines: int = 25) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def _timings(doc: dict) -> dict:
    t = doc.get("timings") or {}
    drafted = t.get("draft_n")
    accepted = t.get("draft_n_accepted")
    rate = None
    if drafted:
        rate = round(float(accepted or 0) / float(drafted), 4)
    return {
        "prompt_tokens": t.get("prompt_n"),
        "prompt_tok_s": t.get("prompt_per_second"),
        "gen_tokens": t.get("predicted_n", doc.get("tokens_predicted")),
        "gen_tok_s": t.get("predicted_per_second"),
        "drafted": drafted,
        "accepted": accepted,
        "acceptance_rate": rate,
    }


def run_variant(
    variant: Variant,
    *,
    prompt: str,
    n_predict: int,
    repeats: int,
    warmup: bool = True,
    port: int,
    host: str = "127.0.0.1",
    ready_timeout_s: float = 300.0,
    request_timeout_s: float = 900.0,
    env: dict[str, str] | None = None,
    log_dir: Path | None = None,
) -> dict:
    base = f"http://{host}:{port}"
    log_dir = log_dir or Path(tempfile.mkdtemp(prefix="tierwise-spec-ab-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", variant.name)
    log_path = log_dir / f"{safe}.log"
    row: dict[str, Any] = {
        "variant": variant.name,
        "load_mode": variant.load_mode,
        "draft_n": variant.draft_n,
        "argv": variant.argv,
        "log": str(log_path),
        "status": "ok",
    }
    full_env = dict(os.environ)
    full_env.setdefault("LLAMA_GPU_NO_HOST_FALLBACK", "1")
    full_env.update(env or {})
    t0 = time.monotonic()
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(command_argv(variant.argv), stdout=log, stderr=subprocess.STDOUT, env=full_env)
        try:
            if not _wait_ready(proc, base, ready_timeout_s):
                row["status"] = "failed" if proc.poll() is not None else "timeout"
                row["exit_code"] = proc.poll()
                row["log_tail"] = _tail(log_path)
                return row
            row["ready_s"] = round(time.monotonic() - t0, 2)
            body = {
                "prompt": prompt,
                "n_predict": int(n_predict),
                "temperature": 0.0,
                "top_k": 1,
                "seed": 1,
                "cache_prompt": False,
                "ignore_eos": True,
                "stream": False,
            }
            try:
                if warmup:
                    _http_json(base + "/completion", {**body, "n_predict": 16}, request_timeout_s)
                samples = []
                texts = []
                for _ in range(max(1, repeats)):
                    doc = _http_json(base + "/completion", body, request_timeout_s)
                    samples.append(_timings(doc))
                    texts.append(str(doc.get("content", "")))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                row["status"] = "request_failed" if proc.poll() is None else "crashed"
                row["error"] = str(exc)[:300]
                row["exit_code"] = proc.poll()
                row["log_tail"] = _tail(log_path)
                return row
            row["samples"] = samples
            row["text"] = texts[0]
            row["text_stable"] = all(t == texts[0] for t in texts)
            return row
        finally:
            _stop(proc)


def _median(values: list[float | None]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    return round(statistics.median(nums), 3) if nums else None


def first_divergence(a: str, b: str) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def summarize(rows: list[dict], *, threshold: float = WORTH_IT_DECODE_SPEEDUP) -> dict:
    """Per-variant medians plus decode speedup against the first ok row (the control)."""
    out: list[dict] = []
    control: dict | None = None
    for row in rows:
        entry: dict[str, Any] = {k: row.get(k) for k in ("variant", "load_mode", "draft_n", "status")}
        entry["ready_s"] = row.get("ready_s")
        entry["text_stable"] = row.get("text_stable") if isinstance(row.get("text_stable"), bool) else None
        samples = row.get("samples") or []
        entry["prompt_tok_s"] = _median([s.get("prompt_tok_s") for s in samples])
        entry["gen_tok_s"] = _median([s.get("gen_tok_s") for s in samples])
        entry["acceptance_rate"] = _median([s.get("acceptance_rate") for s in samples])
        if row.get("status") != "ok":
            entry["log_tail"] = row.get("log_tail")
            entry["error"] = row.get("error")
        if control is None and row.get("status") == "ok":
            control = row
            entry["decode_speedup"] = 1.0
            entry["text_matches_control"] = True
        elif control is not None and row.get("status") == "ok" and row.get("draft_n", 0) > 0:
            base_gen = _median([s.get("gen_tok_s") for s in control.get("samples") or []])
            if base_gen and entry["gen_tok_s"]:
                entry["decode_speedup"] = round(entry["gen_tok_s"] / base_gen, 3)
            div = first_divergence(str(control.get("text", "")), str(row.get("text", "")))
            entry["text_matches_control"] = div is None
            entry["first_divergence_char"] = div
        out.append(entry)
    verdicts = []
    for e in out:
        if e.get("draft_n", 0) > 0 and e.get("status") == "ok":
            sp = e.get("decode_speedup")
            ok = sp is not None and sp >= threshold
            verdicts.append(
                f"{e['variant']}: decode x{sp} vs control "
                f"({'worth keeping' if ok else 'not worth the complexity'}; needs >= x{threshold})."
            )
    return {"variants": out, "verdicts": verdicts, "threshold": threshold, "mtp_draft_cap": MTP_DRAFT_CAP}


def format_summary(summary: dict) -> str:
    lines = [
        "variant                     status   ready s  prompt t/s  gen t/s  speedup  accept  same text",
    ]
    for e in summary["variants"]:
        lines.append(
            "{:<27} {:<8} {:>7} {:>11} {:>8} {:>8} {:>7} {:>9}".format(
                str(e.get("variant")),
                str(e.get("status")),
                "-" if e.get("ready_s") is None else e["ready_s"],
                "-" if e.get("prompt_tok_s") is None else e["prompt_tok_s"],
                "-" if e.get("gen_tok_s") is None else e["gen_tok_s"],
                "-" if e.get("decode_speedup") is None else e["decode_speedup"],
                "-" if e.get("acceptance_rate") is None else e["acceptance_rate"],
                "-" if e.get("text_matches_control") is None else str(e["text_matches_control"]),
            )
        )
    lines += summary.get("verdicts", [])
    for entry in summary["variants"]:
        if entry.get("draft_n", 0) > 0 and entry.get("text_stable") is not None:
            lines.append(f"{entry['variant']}: text_stable {str(entry['text_stable']).lower()}")
    return "\n".join(lines)


def evaluate_stability(
    rows: Sequence[dict],
    *,
    require: bool = False,
    domain: str | None = None,
    required_domains: Sequence[str] = (),
) -> dict[str, Any]:
    """MTP repeat stability. Off unless ``require`` or this ``domain`` is listed.

    ``text_stable`` is false when greedy repeats of one MTP variant disagree.
    The default leaves the process exit code alone (the historical behaviour)
    and still records the flag. ``--require-text-stable`` fails the gate.
    ``--require-stable-domains math,coding`` fails it only when ``--domain``
    is one of those names. A listed domain with no ``--domain`` is a CLI error
    raised by the caller, not a silent pass.
    """
    required = [item for item in required_domains if item]
    applies = bool(require) or (bool(domain) and domain in required)
    unstable = [
        str(row.get("variant"))
        for row in rows
        if int(row.get("draft_n") or 0) > 0 and row.get("status") == "ok" and row.get("text_stable") is False
    ]
    return {
        "required": applies,
        "domain": domain,
        "required_domains": list(required),
        "unstable_variants": unstable,
        "passed": not (applies and unstable),
    }


def exit_code(result: dict) -> int:
    """0 pass, 1 required MTP stability failed, 3 a variant did not finish."""
    rows = result.get("rows") or []
    if any(row.get("status") != "ok" for row in rows):
        return EXIT_RUNTIME
    stability = result.get("stability") or {}
    if stability.get("required") and not stability.get("passed", True):
        return EXIT_GATE
    return EXIT_OK


def run_ab(
    variants: list[Variant],
    *,
    prompt: str,
    n_predict: int,
    repeats: int,
    warmup: bool,
    port: int,
    host: str,
    ready_timeout_s: float,
    log_dir: Path | None = None,
) -> dict:
    rows = []
    for variant in variants:
        rows.append(
            run_variant(
                variant,
                prompt=prompt,
                n_predict=n_predict,
                repeats=repeats,
                warmup=warmup,
                port=port,
                host=host,
                ready_timeout_s=ready_timeout_s,
                log_dir=log_dir,
            )
        )
    return {"rows": rows, "summary": summarize(rows)}
