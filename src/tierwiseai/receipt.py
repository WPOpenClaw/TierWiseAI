"""Hash-only JSON receipts for solace-compliance GateContext.

``schema_version`` is ``tierwise.receipt.v1``. The document is the facts object
``chain append`` and ``GateContext`` read. ``canonical_bytes`` rejects Python
floats so the SHA-256 of the canonical JSON does not depend on how a platform
prints a binary float.

Allowed values are ``str | int | bool | None | list | dict`` (no floats, nesting
at most 32). SHA-256 digests are 64 lowercase hex characters. Keys named
``prompt``, ``response``, ``message``, ``messages``, ``completion``,
``reasoning``, ``chain_of_thought``, ``llm_output``, ``narrative``,
``assistant``, ``system``, ``user_text``, or ``justification_prose`` are
rejected anywhere in the tree. Callers must not put raw prompt text or
generated completions in any string value either; ``write_receipt`` refuses a
document that contains a sensitive string of 12 or more characters.

Model files of 15–22 GiB can use ``--receipt-hash fast``. That digest is
SHA-256 of a size plus head plus tail sample (``tierwise.file_fingerprint.v1``),
not SHA-256 of every byte. The artifact key is then
``*_fingerprint_sha256`` and ``hash_methods`` says so. ``--receipt-hash sha256``
(the default) streams the whole file. Runner binaries, corpora, and profiles
are always full SHA-256; they are not multi-gigabyte GGUFs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from tierwiseai import __version__

SCHEMA_VERSION = "tierwise.receipt.v1"
REVIEW_STATUS = "working-draft"
PURPOSE = "model_optimisation_verification"
DEFAULT_DESTINATION = "ezai_local_inference"
STAGES = ("profile", "repack", "quality_gate", "spec_ab", "bench")

FORBIDDEN_KEYS = frozenset(
    {
        "prompt",
        "response",
        "message",
        "messages",
        "completion",
        "reasoning",
        "chain_of_thought",
        "llm_output",
        "narrative",
        "assistant",
        "system",
        "user_text",
        "justification_prose",
    }
)
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED = (
    "schema_version",
    "review_status",
    "stage",
    "run_id",
    "scope",
    "purpose",
    "destination",
    "data_classes",
    "oversight_required",
    "evidence_refs",
    "artifacts",
    "flags",
    "metrics",
)
_SECRET = ("password", "secret", "token", "api_key", "authorization", "credential")
_CHUNK = 1024 * 1024
FINGERPRINT_SAMPLE = 4 * 1024 * 1024
FINGERPRINT_METHOD = "tierwise.file_fingerprint.v1"
MOCK_MODEL_METHOD = "tierwise.mock_model.v1"
CORPUS_FINGERPRINT_METHOD = "tierwise.corpus_fingerprint.v1"
MAX_DEPTH = 32


class ReceiptError(ValueError):
    """The receipt would not survive canonical_bytes or GateContext."""


def canonical_decimal(value: float) -> str:
    """Decimal string for a flag. Not a JSON number, so it is not a float."""
    if math.isnan(value) or math.isinf(value):
        raise ReceiptError("non-finite values cannot be stored in a receipt")
    text = format(float(value), ".12f").rstrip("0").rstrip(".")
    if text in {"", "-0", "-"}:
        return "0"
    return text


def e6(value: float | None) -> int | None:
    """Fixed-point nats, perplexity, or a fraction, times 1_000_000."""
    return _scale(value, 1_000_000)


def e3(value: float | None) -> int | None:
    """Fixed-point times 1_000. A speedup of 1.5 is 1500."""
    return _scale(value, 1_000)


def bps(value: float | None) -> int | None:
    """Fraction times 10_000. 1.0 is 10000."""
    return _scale(value, 10_000)


def x100(value: float | None) -> int | None:
    """Times 100. Tokens/s of 35.53 is 3553. Microseconds use the same scale."""
    return _scale(value, 100)


def _scale(value: float | None, factor: int) -> int | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return int(round(number * factor))


def canonical_bytes(obj: Any) -> bytes:
    """UTF-8 canonical JSON. Raises ``ReceiptError`` (a ``ValueError``) on a float.

    Object keys are sorted. There is no insignificant whitespace. A bool is not
    treated as an int. This is the byte string a compliance chain hashes.
    """
    _reject_floats(obj, "$")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _reject_floats(obj: Any, where: str) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, float):
        raise ReceiptError(f"receipt JSON must not contain floats ({where})")
    if isinstance(obj, int):
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise ReceiptError(f"receipt keys must be strings ({where})")
            _reject_floats(value, f"{where}.{key}")
        return
    if isinstance(obj, list):
        for index, value in enumerate(obj):
            _reject_floats(value, f"{where}[{index}]")
        return
    raise ReceiptError(f"illegal receipt value type {type(obj).__name__} at {where}")


def validate_receipt(receipt: Mapping[str, Any]) -> None:
    """Structural checks for GateContext, on top of the float ban."""
    if not isinstance(receipt, dict):
        raise ReceiptError("receipt must be a JSON object")
    _walk(receipt, 1, top=True)
    missing = [key for key in _REQUIRED if key not in receipt]
    if missing:
        raise ReceiptError("receipt is missing " + ", ".join(missing))
    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise ReceiptError(f"schema_version must be {SCHEMA_VERSION}")
    if receipt.get("review_status") != REVIEW_STATUS:
        raise ReceiptError(f"review_status must be {REVIEW_STATUS}")
    stage = receipt.get("stage")
    if stage not in STAGES:
        raise ReceiptError(f"stage must be one of {', '.join(STAGES)}")
    if receipt.get("scope") != f"tierwise.{stage}":
        raise ReceiptError("scope must be tierwise.<stage>")
    if receipt.get("purpose") != PURPOSE:
        raise ReceiptError(f"purpose must be {PURPOSE}")
    if not isinstance(receipt.get("run_id"), str) or not receipt["run_id"]:
        raise ReceiptError("run_id must be a non-empty string")
    if not isinstance(receipt.get("destination"), str) or not receipt["destination"]:
        raise ReceiptError("destination must be a non-empty string")
    if receipt.get("oversight_required") is not False:
        raise ReceiptError("oversight_required must be false")
    classes = receipt.get("data_classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes):
        raise ReceiptError("data_classes must be a non-empty list of strings")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ReceiptError("artifacts must be a non-empty object of SHA-256 digests")
    for key, value in artifacts.items():
        if not isinstance(value, str) or not _SHA.fullmatch(value):
            raise ReceiptError(f"artifacts.{key} must be 64 lowercase hex characters")
    refs = receipt.get("evidence_refs")
    if not isinstance(refs, list) or not refs:
        raise ReceiptError("evidence_refs must be a non-empty list of SHA-256 digests")
    for item in refs:
        if not isinstance(item, str) or not _SHA.fullmatch(item):
            raise ReceiptError("evidence_refs entries must be 64 lowercase hex characters")
    if set(refs) != set(artifacts.values()):
        raise ReceiptError("evidence_refs must be the digests stored in artifacts")
    if not isinstance(receipt.get("flags"), dict):
        raise ReceiptError("flags must be an object")
    if not isinstance(receipt.get("metrics"), dict):
        raise ReceiptError("metrics must be an object")
    passed = receipt["metrics"].get("passed")
    if not isinstance(passed, bool):
        raise ReceiptError("metrics.passed must be a bool")


def _walk(obj: Any, depth: int, *, top: bool) -> None:
    if depth > MAX_DEPTH:
        raise ReceiptError(f"receipt nesting exceeds {MAX_DEPTH}")
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, float):
        raise ReceiptError("receipt JSON must not contain floats")
    if isinstance(obj, int):
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str) or not _KEY.fullmatch(key):
                raise ReceiptError(f"illegal receipt key {key!r}")
            if key in FORBIDDEN_KEYS:
                raise ReceiptError(f"forbidden receipt key {key!r}")
            if top and not _KEY.fullmatch(key):
                raise ReceiptError(f"illegal top-level key {key!r}")
            _walk(value, depth + 1, top=False)
        return
    if isinstance(obj, list):
        for value in obj:
            _walk(value, depth + 1, top=False)
        return
    raise ReceiptError(f"illegal receipt value type {type(obj).__name__}")


def _new_run_id(stage: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"tw-{stage}-{stamp}-{uuid.uuid4().hex[:8]}"


def build_receipt(
    *,
    stage: str,
    command: str,
    data_classes: Sequence[str],
    artifacts: Mapping[str, str],
    flags: Mapping[str, Any],
    metrics: Mapping[str, Any],
    destination: str = DEFAULT_DESTINATION,
    run_id: str | None = None,
    created_at: str | None = None,
    hash_methods: Mapping[str, str] | None = None,
    file_bytes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble a receipt. Digests in ``artifacts`` become ``evidence_refs``."""
    if stage not in STAGES:
        raise ReceiptError(f"unknown stage {stage!r}")
    digest_map = {str(key): str(value) for key, value in artifacts.items()}
    if not digest_map:
        raise ReceiptError("artifacts must contain at least one SHA-256 digest")
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "review_status": REVIEW_STATUS,
        "stage": stage,
        "run_id": run_id or _new_run_id(stage),
        "scope": f"tierwise.{stage}",
        "purpose": PURPOSE,
        "destination": destination or DEFAULT_DESTINATION,
        "data_classes": list(data_classes),
        "oversight_required": False,
        "evidence_refs": sorted(set(digest_map.values())),
        "artifacts": digest_map,
        "flags": dict(flags),
        "metrics": dict(metrics),
        "command": command,
        "tierwise_version": __version__,
        "created_at": created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if hash_methods:
        receipt["hash_methods"] = {str(k): str(v) for k, v in hash_methods.items()}
    if file_bytes:
        receipt["file_bytes"] = {str(k): int(v) for k, v in file_bytes.items()}
    validate_receipt(receipt)
    canonical_bytes(receipt)
    return receipt


def write_receipt(path: str | Path, receipt: Mapping[str, Any], *, sensitive: Sequence[str] = ()) -> None:
    """Pretty-print a validated receipt. Refuses raw prompt or completion text."""
    validate_receipt(receipt)
    canonical_bytes(receipt)
    text = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    for secret in sensitive:
        if isinstance(secret, str) and len(secret) >= 12 and secret in text:
            raise ReceiptError("receipt contains raw input or output text")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")


def add_receipt_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--receipt",
        type=Path,
        help=(
            "write a float-free tierwise.receipt.v1 JSON file for solace-compliance. "
            "The file has hashes and fixed-point metrics only, never prompt text or completions."
        ),
    )
    parser.add_argument(
        "--receipt-destination",
        default=DEFAULT_DESTINATION,
        help=f"receipt destination (default {DEFAULT_DESTINATION})",
    )
    parser.add_argument(
        "--receipt-hash",
        choices=("sha256", "fast"),
        default="sha256",
        help=(
            "sha256 streams each model file. fast writes SHA-256 of size plus the first and last "
            f"{FINGERPRINT_SAMPLE // (1024 * 1024)} MiB (tierwise.file_fingerprint.v1) and is the "
            "practical choice for a 15-22 GiB GGUF. Binaries, corpora, and profiles stay full SHA-256."
        ),
    )
    parser.add_argument("--receipt-run-id", default=None, help="receipt run_id (default: a unique id)")


def public_flags(args: argparse.Namespace, *, drop: Sequence[str] = ()) -> dict[str, Any]:
    """Non-secret CLI flags. Floats become decimal strings. Paths become strings."""
    hidden = {
        "func",
        "receipt",
        "receipt_destination",
        "receipt_hash",
        "receipt_run_id",
        *drop,
    }
    out: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key in hidden or key.startswith("_"):
            continue
        if any(part in key.lower() for part in _SECRET):
            out[key] = "redacted"
            continue
        out[key] = _flag_value(value)
    return out


def _flag_value(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, float):
        return canonical_decimal(value)
    if isinstance(value, int):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_flag_value(item) for item in value]
    if isinstance(value, str):
        return value
    return str(value)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_file(path: str | Path, *, sample: int = FINGERPRINT_SAMPLE) -> str:
    """SHA-256 of a preamble, the file size, the head, and the tail.

    This is not the SHA-256 of the file. A GGUF smaller than ``sample`` still
    differs from ``sha256_file`` because of the preamble.
    """
    file = Path(path)
    size = file.stat().st_size
    if sample < 1:
        raise ReceiptError("fingerprint sample must be at least 1 byte")
    digest = hashlib.sha256()
    digest.update(b"tierwise.file_fingerprint.v1\n")
    digest.update(f"{size}\n".encode("ascii"))
    with file.open("rb") as handle:
        digest.update(handle.read(sample))
        if size > sample:
            handle.seek(max(size - sample, sample))
            digest.update(handle.read(sample))
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_binary(runner: str | Sequence[str] | None) -> Path | None:
    if runner is None:
        return None
    if not isinstance(runner, str):
        if runner and Path(runner[-1]).is_file():
            return Path(runner[-1])
        return None
    if os.path.isfile(runner):
        return Path(runner)
    found = shutil.which(runner)
    return Path(found) if found else None


def hash_binary(runner: str | Sequence[str] | None) -> tuple[str, int] | None:
    path = resolve_binary(runner)
    if path is None or not path.is_file():
        return None
    return sha256_file(path), path.stat().st_size


def hash_model_file(path: str | Path | None, method: str) -> tuple[str, str, int] | None:
    """Return ``(digest, method_name, size)`` for a model file, or None if it is missing."""
    if path is None:
        return None
    file = Path(path)
    if not file.is_file():
        return None
    if method == "fast":
        return fingerprint_file(file), FINGERPRINT_METHOD, file.stat().st_size
    if method != "sha256":
        raise ReceiptError(f"unknown receipt hash method {method!r}")
    return sha256_file(file), "sha256", file.stat().st_size


def model_artifact_key(role: str, method: str) -> str:
    if method == "fast":
        return f"{role}_fingerprint_sha256"
    return f"{role}_sha256"


def put_artifact(
    artifacts: dict[str, str],
    methods: dict[str, str],
    sizes: dict[str, int],
    role: str,
    digest: str,
    method_name: str,
    size: int | None = None,
) -> None:
    key = role if role.endswith("_sha256") else model_artifact_key(role, "fast" if method_name == FINGERPRINT_METHOD else "sha256")
    if not key.endswith("_sha256"):
        key = f"{role}_sha256"
    base = key
    n = 2
    while key in artifacts:
        key = f"{base}_{n}"
        n += 1
    if not _SHA.fullmatch(digest):
        raise ReceiptError(f"{key} is not a SHA-256 digest")
    artifacts[key] = digest
    methods[key] = method_name
    if size is not None:
        sizes[role if not role.endswith("_sha256") else role[: -len("_sha256")]] = int(size)


def mock_model_digest(model: Any) -> str:
    """SHA-256 of a synthetic model identity. Not a GGUF hash and not a measurement."""
    payload = (
        "tierwise.mock_model.v1\n"
        f"{getattr(model, 'architecture', '')}\n"
        f"{int(getattr(model, 'n_layer', 0))}\n"
        f"{int(getattr(model, 'n_expert', 0))}\n"
        f"{int(getattr(model, 'n_expert_used', 0))}\n"
    )
    return sha256_bytes(payload.encode("utf-8"))


def emit_receipt(args: argparse.Namespace, **kwargs: Any) -> None:
    """Write ``--receipt`` when the flag is set. ``sensitive`` is not stored."""
    path = getattr(args, "receipt", None)
    if not path:
        return
    sensitive = kwargs.pop("sensitive", ())
    receipt = build_receipt(
        destination=getattr(args, "receipt_destination", None) or DEFAULT_DESTINATION,
        run_id=getattr(args, "receipt_run_id", None) or None,
        **kwargs,
    )
    try:
        write_receipt(path, receipt, sensitive=sensitive)
    except ReceiptError as exc:
        from tierwiseai.errors import UserFacingError

        raise UserFacingError(f"could not write --receipt {path}: {exc}") from exc
    print(f"wrote receipt {path}")


def quality_gate_metrics(result: Mapping[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    """Fixed-point summary. No corpus text and no per-token strings."""
    if dry_run:
        return {"passed": True, "quality_gate_passed": True, "status": "dry_run", "dry_run": True}
    from tierwiseai.exit_codes import EXIT_GATE, EXIT_RUNTIME
    from tierwiseai.quality_gate import exit_code

    code = exit_code(dict(result))
    comparisons = []
    for cmp in result.get("comparisons") or []:
        overall = cmp.get("overall") or {}
        domains = []
        for row in cmp.get("domains") or []:
            domains.append(_qg_domain(row))
        comparisons.append(
            {
                "label": str(cmp.get("candidate") or ""),
                "baseline": str(cmp.get("baseline") or ""),
                "passed": cmp.get("verdict") != "fail" and code != EXIT_RUNTIME,
                "status": str(cmp.get("verdict") or "fail"),
                "delta_nll_e6": e6(overall.get("delta_nll")),
                "delta_nll_se_e6": e6(overall.get("delta_nll_se")),
                "baseline_ppl_e6": e6(overall.get("baseline_ppl")),
                "candidate_ppl_e6": e6(overall.get("candidate_ppl")),
                "ppl_change_pct_e3": e3(overall.get("ppl_change_pct")),
                "kl_div_e6": e6(overall.get("kl_divergence")),
                "kl_div_max_e6": e6(overall.get("kl_divergence_max")),
                "top1_bps": bps(overall.get("top1_agreement")),
                "kl_support": _optional_str(overall.get("kl_support")),
                "kl_status": _optional_str(overall.get("kl_status")),
                "kl_mode": _kl_mode(overall.get("kl_mode")),
                "kl_positions": _kl_positions(overall),
                "kl_infinite": bool(overall.get("kl_infinite")),
                "domains": domains,
                **_kl_support_counts(overall),
                **_qg_error_bars(overall),
            }
        )
    if code == EXIT_RUNTIME:
        status = "runtime_error"
        passed = False
    elif code == EXIT_GATE:
        status = "fail"
        passed = False
    elif not comparisons:
        status = "scored"
        passed = True
    else:
        verdicts = [str(c.get("verdict") or "") for c in result.get("comparisons") or []]
        status = "warn" if "warn" in verdicts else "pass"
        passed = True
    headline = next((item for item in comparisons if not item["passed"]), comparisons[0] if comparisons else {})
    return {
        "passed": passed,
        "quality_gate_passed": passed,
        "status": status,
        "delta_nll_e6": headline.get("delta_nll_e6"),
        "kl_div_e6": headline.get("kl_div_e6"),
        "kl_div_max_e6": headline.get("kl_div_max_e6"),
        "top1_bps": headline.get("top1_bps"),
        "kl_support": headline.get("kl_support"),
        "kl_mode": headline.get("kl_mode"),
        "kl_positions": headline.get("kl_positions"),
        **_headline_support_counts(headline),
        "kl_bootstrap_se_e6": headline.get("kl_bootstrap_se_e6"),
        "kl_bootstrap_lo_e6": headline.get("kl_bootstrap_lo_e6"),
        "kl_bootstrap_hi_e6": headline.get("kl_bootstrap_hi_e6"),
        "top1_bootstrap_se_bps": headline.get("top1_bootstrap_se_bps"),
        "top1_bootstrap_lo_bps": headline.get("top1_bootstrap_lo_bps"),
        "top1_bootstrap_hi_bps": headline.get("top1_bootstrap_hi_bps"),
        "kl_paired_se_e6": headline.get("kl_paired_se_e6"),
        "kl_paired_lo_e6": headline.get("kl_paired_lo_e6"),
        "kl_paired_hi_e6": headline.get("kl_paired_hi_e6"),
        "top1_paired_se_bps": headline.get("top1_paired_se_bps"),
        "top1_paired_lo_bps": headline.get("top1_paired_lo_bps"),
        "top1_paired_hi_bps": headline.get("top1_paired_hi_bps"),
        "bootstrap_resamples": headline.get("bootstrap_resamples"),
        "bootstrap_seed": headline.get("bootstrap_seed"),
        "bootstrap_prompts": headline.get("bootstrap_prompts"),
        "candidates": comparisons,
    }


def _bar_int(block: Mapping[str, Any] | None, key: str, scale) -> int | None:
    if not isinstance(block, Mapping):
        return None
    return scale(block.get(key))


def _count_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _qg_error_bars(overall: Mapping[str, Any]) -> dict[str, Any]:
    """Fixed-point prompt bootstrap and paired A/B bars. No floats.

    The paired bars are the same resamples as the prompt bars: each draw
    keeps the reference and the candidate on the same prompt.
    """
    bars = overall.get("error_bars")
    if not isinstance(bars, Mapping):
        return {}
    kl = bars.get("kl") if isinstance(bars.get("kl"), Mapping) else {}
    top = bars.get("top1") if isinstance(bars.get("top1"), Mapping) else {}
    paired = bars.get("paired") if isinstance(bars.get("paired"), Mapping) else {}
    paired_kl = paired.get("kl") if isinstance(paired.get("kl"), Mapping) else kl
    paired_top = paired.get("top1") if isinstance(paired.get("top1"), Mapping) else top
    return {
        "bootstrap_resamples": _count_int(bars.get("resamples")),
        "bootstrap_seed": _count_int(bars.get("seed")),
        "bootstrap_prompts": _count_int(bars.get("n_prompts")),
        "kl_bootstrap_se_e6": _bar_int(kl, "se", e6),
        "kl_bootstrap_lo_e6": _bar_int(kl, "lo", e6),
        "kl_bootstrap_hi_e6": _bar_int(kl, "hi", e6),
        "top1_bootstrap_se_bps": _bar_int(top, "se", bps),
        "top1_bootstrap_lo_bps": _bar_int(top, "lo", bps),
        "top1_bootstrap_hi_bps": _bar_int(top, "hi", bps),
        "kl_paired_se_e6": _bar_int(paired_kl, "se", e6),
        "kl_paired_lo_e6": _bar_int(paired_kl, "lo", e6),
        "kl_paired_hi_e6": _bar_int(paired_kl, "hi", e6),
        "top1_paired_se_bps": _bar_int(paired_top, "se", bps),
        "top1_paired_lo_bps": _bar_int(paired_top, "lo", bps),
        "top1_paired_hi_bps": _bar_int(paired_top, "hi", bps),
    }


def _headline_support_counts(headline: Mapping[str, Any]) -> dict[str, int]:
    """Copy measured support counts. Omit nulls so a delta-NLL-only receipt stays the same shape."""
    out: dict[str, int] = {}
    for key in ("kl_leftover_positions", "kl_closed_positions", "kl_intersection_positions"):
        value = headline.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            out[key] = value
    return out


def _kl_support_counts(row: Mapping[str, Any]) -> dict[str, int]:
    """Integer per-position support counts. Absent when KL was not measured.

    Older receipts omit these keys. ``kl_closed_positions`` counts confident
    heads scored on the reported probabilities because another position in the
    run had an observable tail. ``kl_intersection_positions`` counts the
    intersection fallback. None of these values is a float.
    """
    status = row.get("kl_status")
    if status in {None, "not_measured"}:
        return {}
    out: dict[str, int] = {}
    for key in ("kl_leftover_positions", "kl_closed_positions", "kl_intersection_positions"):
        value = _count_int(row.get(key))
        if value is not None:
            out[key] = value
    return out


def _qg_domain(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "domain": str(row.get("domain") or ""),
        "status": str(row.get("status") or "fail"),
        "passed": row.get("status") not in {"fail", None} and "delta_nll" in row,
        "delta_nll_e6": e6(row.get("delta_nll")),
        "kl_div_e6": e6(row.get("kl_divergence")),
        "kl_div_max_e6": e6(row.get("kl_divergence_max")),
        "top1_bps": bps(row.get("top1_agreement")),
        "kl_status": _optional_str(row.get("kl_status")),
        **_kl_support_counts(row),
    }


def spec_ab_metrics(result: Mapping[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {"passed": True, "spec_ab_passed": True, "status": "dry_run", "dry_run": True, "text_stable": True}
    variants = []
    stable_flags: list[bool] = []
    for entry in (result.get("summary") or {}).get("variants") or []:
        draft_n = int(entry.get("draft_n") or 0)
        text_stable = entry.get("text_stable") if isinstance(entry.get("text_stable"), bool) else None
        matches = entry.get("text_matches_control") if isinstance(entry.get("text_matches_control"), bool) else None
        item: dict[str, Any] = {
            "name": str(entry.get("variant") or ""),
            "draft_n": draft_n,
            "status": str(entry.get("status") or "unknown"),
            "text_stable": text_stable,
            "text_matches_control": matches,
            "gen_tok_per_s_x100": x100(entry.get("gen_tok_s")),
            "prompt_tok_per_s_x100": x100(entry.get("prompt_tok_s")),
            "acceptance_bps": bps(entry.get("acceptance_rate")),
            "decode_speedup_e3": e3(entry.get("decode_speedup")),
            "ready_s_x100": x100(entry.get("ready_s")),
        }
        variants.append(item)
        if draft_n > 0 and isinstance(text_stable, bool):
            stable_flags.append(text_stable)
    stability = result.get("stability") or {}
    required = bool(stability.get("required"))
    runtime = any(item["status"] != "ok" for item in variants)
    gate_fail = required and not bool(stability.get("passed", True))
    if runtime:
        status, passed = "runtime_error", False
    elif gate_fail:
        status, passed = "fail", False
    else:
        status, passed = "pass", True
    return {
        "passed": passed,
        "spec_ab_passed": passed,
        "status": status,
        "stability_required": required,
        "text_stable": all(stable_flags) if stable_flags else True,
        "variants": variants,
    }


def bench_metrics(rows: Sequence[Mapping[str, Any]], session: Mapping[str, Any] | None = None) -> dict[str, Any]:
    encoded = []
    for row in rows:
        item: dict[str, Any] = {
            "name": str(row.get("name") or ""),
            "estimate": bool(row.get("estimate")),
            "measured": bool(row.get("measured")),
            "estimated_expert_us_x100": x100(row.get("estimated_expert_us_per_token")),
        }
        if row.get("measured_avg_ts") is not None:
            item["measured_tok_per_s_x100"] = x100(row.get("measured_avg_ts"))
        encoded.append(item)
    metrics: dict[str, Any] = {"passed": True, "bench_passed": True, "status": "ok", "rows": encoded}
    if isinstance(session, Mapping) and session.get("mode"):
        deltas = session.get("deltas") if isinstance(session.get("deltas"), Mapping) else {}
        metrics["abba_mode"] = str(session.get("mode"))
        metrics["abba_gen_tok_s_delta_x100"] = x100(deltas.get("gen_tok_s_mean"))
        metrics["abba_latency_s_delta_x100"] = x100(deltas.get("latency_s_mean"))
        metrics["power_limit_w_x100"] = x100(deltas.get("power_limit_w"))
        metrics["enforced_power_limit_w_x100"] = x100(deltas.get("enforced_power_limit_w"))
    return metrics


def repack_metrics(report: Mapping[str, Any]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "passed": True,
        "repack_passed": True,
        "status": "ok",
        "architecture": str(report.get("architecture") or ""),
        "packing": str(report.get("packing") or ""),
    }
    if report.get("n_expert") is not None:
        metrics["n_expert"] = int(report["n_expert"])
    if report.get("n_hot_total") is not None:
        metrics["n_hot_total"] = int(report["n_hot_total"])
    if report.get("n_experts_total") is not None:
        metrics["n_experts_total"] = int(report["n_experts_total"])
    if report.get("hot_coverage") is not None:
        metrics["hot_coverage_e6"] = e6(report.get("hot_coverage"))
    if report.get("effective_hot_coverage") is not None:
        metrics["effective_hot_coverage_e6"] = e6(report.get("effective_hot_coverage"))
    if report.get("estimated_gpu_mib") is not None:
        metrics["estimated_gpu_mib_e6"] = e6(report.get("estimated_gpu_mib"))
    if report.get("ranking_mode"):
        metrics["ranking_mode"] = str(report["ranking_mode"])
    return metrics


def profile_metrics(*, status: str, written: bool, name: str, n_layers: int | None) -> dict[str, Any]:
    passed = status not in {"runtime_error", "fail"}
    return {
        "passed": passed,
        "profile_passed": passed,
        "status": status,
        "written": written,
        "name": name,
        "n_layers": n_layers,
    }


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _kl_mode(value: Any) -> str | None:
    """Short enum. Prose stays in the quality-gate report, not the receipt."""
    if value in {"forced", "greedy-prefix", "logits-file"}:
        return value
    return None


def _kl_positions(overall: Mapping[str, Any]) -> int | None:
    status = overall.get("kl_status")
    if status in {None, "not_measured"}:
        return None
    value = overall.get("kl_positions")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
