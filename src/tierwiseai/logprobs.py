"""Forced-token KL divergence and top-1 agreement from next-token logprobs.

Perplexity scores the forced token's own negative log probability. KL needs the
next-token distribution. llama-perplexity does not print that distribution.
This module reads it from llama-server and never invents the missing tail of
the vocabulary.

Two supports are reported, and only the first is full-vocabulary KL:

- ``full_vocab``. Every position is flagged ``support: full`` and the
  probabilities on that position sum to 1 within 0.01. KL is
  ``sum_i p_i * ln(p_i / q_i)`` with the reference as ``p`` and the candidate
  as ``q``. A positive ``p`` and a zero ``q`` is infinite KL (``kl_infinite``),
  not a large finite stand-in.

- ``topk_intersection_renormalized``. llama-server ``/v1/completions``
  (``echo: true``, ``logprobs: k``, ``max_tokens: 0``) and ``/completion``
  (``n_probs``, ``completion_probabilities``) return the top-k tokens only.
  A top-k list that happens to sum to 1 is still top-k: the server may have
  renormalized the head. For each position, KL is computed after renormalizing
  both sides onto the tokens that appear in both responses. Tokens present on
  only one side are dropped. That number is not the full-vocabulary KL.
  ``top1_agreement`` does not use the intersection. It compares each side's own
  highest-logprob token (ties break toward the lexicographically smaller token
  string).

Positions are paired by index. A length mismatch scores the shared prefix and
is recorded. Log probabilities are natural logs. A response value in ``(0, 1]``
is treated as a probability and converted with ``ln``. A value ``<= 0`` is
already a log probability.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from tierwiseai.errors import UserFacingError
from tierwiseai.io_util import command_argv

PASS, WARN, FAIL = "pass", "warn", "fail"

SUPPORT_FULL = "full_vocab"
SUPPORT_TOPK = "topk_intersection_renormalized"
_MASS_TOLERANCE = 0.01

TOPK_SEMANTICS = (
    "topk_intersection_renormalized: each per-token KL renormalizes the reference "
    "and the candidate onto the tokens both responses gave a logprob for, then takes "
    "KL(reference || candidate). Tokens present on only one side are dropped. This is "
    "not the full-vocabulary KL. top-1 agreement compares each side's own highest-logprob "
    "token before that intersection. Log probabilities are natural logs."
)
FULL_SEMANTICS = (
    "full_vocab: each per-token KL is sum_i p_i * ln(p_i / q_i) on a distribution that "
    "sums to 1. p is the reference and q is the candidate. A positive p and a zero q is "
    "infinite KL. top-1 agreement compares the highest-probability tokens."
)


def top1_token(dist: Mapping[str, float]) -> str | None:
    if not dist:
        return None
    return min(dist.items(), key=lambda item: (-float(item[1]), item[0]))[0]


def _probs_from_logprobs(dist: Mapping[str, float], keys: Sequence[str]) -> list[float]:
    lns = [float(dist[key]) for key in keys]
    peak = max(lns)
    weights = [math.exp(value - peak) for value in lns]
    total = sum(weights)
    if total <= 0:
        raise ValueError("distribution has no mass")
    return [weight / total for weight in weights]


def kl_full(ref: Mapping[str, float], cand: Mapping[str, float]) -> float | str | None:
    """Full-vocab KL, ``\"downgrade\"`` when the mass is not 1, or None when empty.

    ``math.inf`` means the candidate put zero mass on a token the reference uses.
    """
    keys = sorted(set(ref) | set(cand))
    if not keys:
        return None
    p_mass = sum(math.exp(float(ref[key])) for key in ref)
    q_mass = sum(math.exp(float(cand[key])) for key in cand)
    if p_mass <= 0 or q_mass <= 0:
        return None
    if abs(p_mass - 1.0) > _MASS_TOLERANCE or abs(q_mass - 1.0) > _MASS_TOLERANCE:
        return "downgrade"
    kl = 0.0
    for key in keys:
        p_i = math.exp(float(ref[key])) if key in ref else 0.0
        q_i = math.exp(float(cand[key])) if key in cand else 0.0
        if p_i == 0.0:
            continue
        if q_i == 0.0:
            return math.inf
        kl += p_i * math.log(p_i / q_i)
    return kl


def kl_intersection(ref: Mapping[str, float], cand: Mapping[str, float]) -> float | None:
    """Renormalized KL on the shared token set. None when fewer than two tokens overlap."""
    keys = sorted(set(ref) & set(cand))
    if len(keys) < 2:
        return None
    try:
        p = _probs_from_logprobs(ref, keys)
        q = _probs_from_logprobs(cand, keys)
    except ValueError:
        return None
    kl = 0.0
    for p_i, q_i in zip(p, q):
        if p_i == 0.0:
            continue
        kl += p_i * math.log(p_i / q_i)
    return kl


def score_pair(
    ref_positions: Sequence[Mapping[str, float]],
    cand_positions: Sequence[Mapping[str, float]],
    *,
    ref_support: str = "topk",
    cand_support: str = "topk",
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
) -> dict[str, Any]:
    """Mean and max per-token KL, plus top-1 agreement, for one paired sequence."""
    paired = min(len(ref_positions), len(cand_positions))
    want_full = ref_support == "full" and cand_support == "full"
    used_full = want_full
    kls: list[float] = []
    infinite = False
    agreements = 0
    comparable = 0
    for index in range(paired):
        ref = ref_positions[index]
        cand = cand_positions[index]
        left = top1_token(ref)
        right = top1_token(cand)
        if left is not None and right is not None:
            comparable += 1
            agreements += int(left == right)
        if not used_full:
            value = kl_intersection(ref, cand)
            if value is not None:
                kls.append(value)
            continue
        full = kl_full(ref, cand)
        if full == "downgrade":
            used_full = False
            kls.clear()
            infinite = False
            continue
        if full is None:
            continue
        if isinstance(full, float) and math.isinf(full):
            infinite = True
            continue
        kls.append(float(full))
    if want_full and not used_full:
        # A later position failed the full-vocab mass check. Recompute every
        # position with the top-k intersection rule so the mean is one method.
        kls = []
        infinite = False
        for index in range(paired):
            value = kl_intersection(ref_positions[index], cand_positions[index])
            if value is not None:
                kls.append(value)
    agreement = (agreements / comparable) if comparable else None
    if infinite:
        mean = None
        maximum = None
        status = "ok"
    elif kls:
        mean = sum(kls) / len(kls)
        maximum = max(kls)
        status = "ok"
    elif agreement is not None:
        mean = None
        maximum = None
        status = "ok"
    else:
        mean = None
        maximum = None
        status = "unavailable"
    support = SUPPORT_FULL if used_full and status == "ok" and (kls or infinite) else SUPPORT_TOPK
    if status != "ok":
        support_out = None
        kl_result = None
    else:
        support_out = support
        kl_result = kl_gate(
            mean,
            agreement,
            infinite=infinite,
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
        ) if (kls or infinite or agreement is not None) else None
        if kl_result is None:
            status = "unavailable"
            support_out = None
    return {
        "kl_divergence": mean,
        "kl_divergence_max": maximum,
        "top1_agreement": agreement,
        "kl_status": status,
        "kl_support": support_out,
        "kl_positions": len(kls),
        "kl_paired": paired,
        "kl_infinite": infinite,
        "kl_verdict": kl_result,
        "length_mismatch": len(ref_positions) != len(cand_positions),
    }


def kl_gate(
    mean: float | None,
    agreement: float | None,
    *,
    infinite: bool,
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
) -> str:
    """Fail above ``max_kl`` or below ``min_top1``. Warn above half of ``max_kl`` (the shared warn fraction) or below the midpoint from ``min_top1`` to 1."""
    if infinite:
        return FAIL
    fail = False
    warn = False
    if mean is not None:
        if mean > max_kl:
            fail = True
        elif mean > max_kl * warn_fraction:
            warn = True
    if agreement is not None:
        warn_at = (1.0 + min_top1) / 2.0
        if agreement < min_top1:
            fail = True
        elif agreement < warn_at:
            warn = True
    if fail:
        return FAIL
    if warn:
        return WARN
    return PASS


def score_domains(
    ref_domains: Mapping[str, Sequence[Mapping[str, float]]],
    cand_domains: Mapping[str, Sequence[Mapping[str, float]]],
    *,
    ref_support: str,
    cand_support: str,
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
    domain_names: Sequence[str],
) -> dict[str, Any]:
    """Per-domain scores plus an overall score on the concatenated positions."""
    per: dict[str, dict[str, Any]] = {}
    ref_all: list[Mapping[str, float]] = []
    cand_all: list[Mapping[str, float]] = []
    runtime = False
    saw_full = True
    saw_any = False
    for name in domain_names:
        ref = list(ref_domains.get(name) or [])
        cand = list(cand_domains.get(name) or [])
        if name not in ref_domains or name not in cand_domains:
            per[name] = _empty("unavailable")
            runtime = True
            saw_full = False
            continue
        row = score_pair(
            ref,
            cand,
            ref_support=ref_support,
            cand_support=cand_support,
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
        )
        per[name] = row
        if row["kl_status"] != "ok":
            runtime = True
            saw_full = False
            continue
        saw_any = True
        if row["kl_support"] != SUPPORT_FULL:
            saw_full = False
        n = row["kl_paired"]
        ref_all.extend(ref[:n])
        cand_all.extend(cand[:n])
    if not saw_any:
        overall = _empty("unavailable")
        runtime = True
    else:
        overall = score_pair(
            ref_all,
            cand_all,
            ref_support="full" if saw_full else "topk",
            cand_support="full" if saw_full else "topk",
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
        )
        if not saw_full:
            overall["kl_support"] = SUPPORT_TOPK
    return {
        "domains": per,
        "overall": overall,
        "runtime_error": runtime,
        "semantics": FULL_SEMANTICS if overall.get("kl_support") == SUPPORT_FULL else TOPK_SEMANTICS,
    }


def _empty(status: str) -> dict[str, Any]:
    return {
        "kl_divergence": None,
        "kl_divergence_max": None,
        "top1_agreement": None,
        "kl_status": status,
        "kl_support": None,
        "kl_positions": 0,
        "kl_paired": 0,
        "kl_infinite": False,
        "kl_verdict": None,
        "length_mismatch": False,
    }


# --------------------------------------------------------------------------- response parsing


def as_logprob(value: Any) -> float | None:
    """Natural log. Probabilities in (0, 1] are converted. Non-numeric values are skipped."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    if 0.0 < number <= 1.0:
        return math.log(number)
    return number


def _token_name(item: Mapping[str, Any]) -> str:
    for key in ("tok_str", "token", "text", "content"):
        if item.get(key) not in (None, ""):
            return str(item[key])
    if item.get("id") is not None:
        return str(item["id"])
    return ""


def parse_logprob_response(doc: Mapping[str, Any]) -> tuple[str, list[dict[str, float]]]:
    """Return ``(support, positions)``. HTTP responses are always top-k.

    A logits document may set ``support`` to ``full``. A top-k payload is never
    promoted to full vocab, even when the returned head sums to 1.
    """
    if not isinstance(doc, Mapping):
        return "topk", []
    declared = str(doc.get("support") or "")
    positions = _parse_v1(doc)
    if not positions:
        positions = _parse_completion_probabilities(doc)
    if not positions:
        positions = _parse_token_list(doc.get("positions"))
    support = "full" if declared == "full" and positions else "topk"
    if declared != "full":
        support = "topk"
    return support, positions


def _parse_v1(doc: Mapping[str, Any]) -> list[dict[str, float]]:
    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return []
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, Mapping):
        return []
    tops = logprobs.get("top_logprobs") or []
    tokens = logprobs.get("tokens") or []
    chosen = logprobs.get("token_logprobs") or []
    if not isinstance(tops, list):
        return []
    positions: list[dict[str, float]] = []
    for index, top in enumerate(tops):
        dist: dict[str, float] = {}
        if isinstance(top, Mapping):
            for token, value in top.items():
                ln = as_logprob(value)
                if ln is not None and str(token):
                    dist[str(token)] = ln
        if index < len(tokens) and index < len(chosen):
            ln = as_logprob(chosen[index])
            name = str(tokens[index]) if tokens[index] is not None else ""
            if ln is not None and name:
                dist.setdefault(name, ln)
        if dist:
            positions.append(dist)
    return positions


def _parse_completion_probabilities(doc: Mapping[str, Any]) -> list[dict[str, float]]:
    rows = doc.get("completion_probabilities")
    if not isinstance(rows, list):
        return []
    positions: list[dict[str, float]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        dist: dict[str, float] = {}
        probs = row.get("probs")
        if isinstance(probs, list):
            for item in probs:
                if not isinstance(item, Mapping):
                    continue
                ln = as_logprob(item.get("logprob", item.get("prob")))
                name = _token_name(item)
                if ln is not None and name:
                    dist[name] = ln
        nested = row.get("top_logprobs")
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, Mapping):
                    continue
                ln = as_logprob(item.get("logprob", item.get("prob")))
                name = _token_name(item)
                if ln is not None and name:
                    dist[name] = ln
        content = row.get("content") or row.get("token")
        chosen = as_logprob(row.get("logprob"))
        if chosen is not None and content:
            dist.setdefault(str(content), chosen)
        if dist:
            positions.append(dist)
    return positions


def _parse_token_list(raw: Any) -> list[dict[str, float]]:
    """``positions`` in a ``tierwise.kl_logits/1`` file: a list of token/logprob lists."""
    if not isinstance(raw, list):
        return []
    positions: list[dict[str, float]] = []
    for row in raw:
        dist: dict[str, float] = {}
        if isinstance(row, Mapping) and "logprob" not in row and "token" not in row:
            for token, value in row.items():
                ln = as_logprob(value)
                if ln is not None:
                    dist[str(token)] = ln
        elif isinstance(row, list):
            for item in row:
                if not isinstance(item, Mapping):
                    continue
                ln = as_logprob(item.get("logprob", item.get("prob")))
                name = str(item.get("token") or item.get("tok_str") or item.get("id") or "")
                if ln is not None and name:
                    dist[name] = ln
        if dist:
            positions.append(dist)
    return positions


def load_kl_logits(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load ``tierwise.kl_logits/1``.

    ``models.<label>.<domain>`` is a list of positions. ``support`` is ``full``
    or ``topk`` (the default). The file may contain floats; they are not copied
    into a receipt.
    """
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UserFacingError(f"cannot read --kl-logits {path}: {exc}") from exc
    if doc.get("schema") != "tierwise.kl_logits/1":
        raise UserFacingError(f"--kl-logits {path} is not a tierwise.kl_logits/1 file")
    support = "full" if doc.get("support") == "full" else "topk"
    models = doc.get("models")
    if not isinstance(models, Mapping):
        raise UserFacingError(f"--kl-logits {path} has no models object")
    out: dict[str, dict[str, Any]] = {}
    for label, domains in models.items():
        if not isinstance(domains, Mapping):
            raise UserFacingError(f"--kl-logits model {label!r} is not an object of domains")
        parsed: dict[str, Any] = {"support": support, "domains": {}}
        for name, positions in domains.items():
            _support, rows = parse_logprob_response({"support": support, "positions": positions})
            if not rows:
                raise UserFacingError(f"--kl-logits {label}/{name} has no positions")
            parsed["domains"][str(name)] = {"support": _support, "positions": rows, "status": "ok"}
        out[str(label)] = parsed
    return out


def request_body(text: str, *, topk: int, endpoint: str) -> tuple[str, dict[str, Any]]:
    """The forced-token request. ``max_tokens`` / ``n_predict`` stay 0 so the server is asked for prompt tokens, not a new sample."""
    if topk < 1:
        raise UserFacingError("--kl-topk must be at least 1")
    if endpoint == "v1":
        return "/v1/completions", {
            "model": "tierwise",
            "prompt": text,
            "max_tokens": 0,
            "echo": True,
            "logprobs": int(topk),
            "temperature": 0,
        }
    if endpoint == "completion":
        return "/completion", {
            "prompt": text,
            "n_predict": 0,
            "n_probs": int(topk),
            "temperature": 0.0,
            "echo": True,
        }
    raise UserFacingError("--kl-endpoint must be v1 or completion")


def build_kl_server_argv(
    runner: str | Sequence[str],
    model: str,
    *,
    ple: Sequence[str] = (),
    ctx: int = 512,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: Sequence[str] = (),
) -> list[str]:
    argv: list[str] = [runner] if isinstance(runner, str) else list(runner)
    argv += ["-m", str(model)]
    for shard in ple:
        argv += ["--ple", str(shard)]
    argv += ["-c", str(ctx), "--host", host, "--port", str(port)]
    argv += list(extra)
    return argv


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
    return json.loads(body) if body.strip() else {}


def collect_from_server(
    runner: str | Sequence[str],
    model: str,
    domains: Sequence[tuple[str, str]],
    *,
    ple: Sequence[str] = (),
    ctx: int = 512,
    host: str = "127.0.0.1",
    port: int | None = None,
    endpoint: str = "v1",
    topk: int = 10,
    extra: Sequence[str] = (),
    ready_timeout_s: float = 300.0,
    request_timeout_s: float = 900.0,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Start llama-server, request forced-token logprobs for each domain text, stop the server.

    ``domains`` is ``(name, text)``. The text is sent to the server and is not
    returned. An empty logprob list is ``unavailable``, not a zero KL.
    """
    from tierwiseai.spec_ab import _stop, _wait_ready, free_port

    port = int(port or free_port())
    argv = build_kl_server_argv(runner, model, ple=ple, ctx=ctx, host=host, port=port, extra=extra)
    log_dir = log_dir or Path(tempfile.mkdtemp(prefix="tierwise-kl-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "kl-server.log"
    base = f"http://{host}:{port}"
    out: dict[str, Any] = {"status": "ok", "support": "topk", "domains": {}, "log": str(log_path), "argv": argv}
    env = dict(os.environ)
    env.setdefault("LLAMA_GPU_NO_HOST_FALLBACK", "1")
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command_argv(argv), stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            if not _wait_ready(proc, base, ready_timeout_s):
                out["status"] = "failed"
                out["error"] = "llama-server did not become ready" if proc.poll() is None else f"llama-server exited {proc.poll()}"
                return out
            for name, text in domains:
                path, body = request_body(text, topk=topk, endpoint=endpoint)
                try:
                    doc = _post_json(base + path, body, request_timeout_s)
                except (urllib.error.URLError, OSError, ValueError) as exc:
                    out["domains"][name] = {"status": "failed", "positions": [], "support": "topk", "error": str(exc)[:300]}
                    out["status"] = "failed"
                    continue
                support, positions = parse_logprob_response(doc)
                if not positions:
                    out["domains"][name] = {
                        "status": "unavailable",
                        "positions": [],
                        "support": "topk",
                        "error": (
                            f"{endpoint} returned no prompt logprobs. "
                            "b13104 /completion probabilities are for generated tokens; "
                            "this pass asks /v1/completions for echoed prompt logprobs "
                            "(echo true, max_tokens 0) and does not invent a distribution."
                        ),
                    }
                    out["status"] = "failed"
                    continue
                out["domains"][name] = {"status": "ok", "positions": positions, "support": support}
            return out
        finally:
            _stop(proc)
            # Let the port go to TIME_WAIT before the next model binds it.
            time.sleep(0.05)
