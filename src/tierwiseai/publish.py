"""Copy a finished local bench into ``benchmarks/runs`` and refresh the index.

The Windows script ``scripts/windows/publish-results.ps1`` calls
``python -m tierwiseai.publish``. ``tierwise publish-results`` is the same
helper. Nothing here talks to git: the script creates the branch, commits,
and opens the pull request.

Weights, raw traces, credential files, and anything over 10 MB stay on the
machine that ran the bench.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from tierwiseai.errors import UserFacingError
from tierwiseai.textio import read_json

MAX_PUBLISH_BYTES = 10 * 1024 * 1024

_CREDENTIAL_NAMES = {
    "credentials",
    "credentials.json",
    "credentials.yml",
    "credentials.yaml",
    "secrets.json",
    "secrets.yml",
    "secrets.yaml",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "token.json",
    "auth.json",
    ".netrc",
    ".npmrc",
    ".pypirc",
}
_CREDENTIAL_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".kdbx"}
_DROP_TOKENS = {
    "nvidia",
    "geforce",
    "amd",
    "radeon",
    "intel",
    "arc",
    "graphics",
    "gpu",
    "vga",
    "card",
    "video",
    "adapter",
    "corporation",
    "corp",
    "inc",
    "series",
}
_README_HEADER = """# Benchmark runs

Opt-in copies of local bench artifacts. Publish with `python -m tierwiseai.publish` or `scripts/windows/publish-results.ps1`.

`RESULTS.json`, `RESULTS.md`, `gpu-telemetry.csv`, `profile-*.json`, `heatmap.json`, and per-domain `heatmap-*.json` are copied. `.gguf` weights, `.mct1` and `.bin` traces, `.env`, credential files, and anything over 10 MB are not.

| Run ID | Date | GPU | Models | Domains | Results |
| --- | --- | --- | --- | --- | --- |
"""
_RUN_STAMP = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2})_(?P<hhmm>\d{4})_.+")


class PublishError(UserFacingError):
    """The results directory cannot be published as requested."""


@dataclass(frozen=True)
class GpuFact:
    name: str
    vram_mib: int | None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    stamp: str
    date_label: str
    gpu: str
    models: str
    domains: str
    has_md: bool
    has_json: bool


@dataclass(frozen=True)
class PublishResult:
    run_id: str
    dest: Path
    copied: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    readme: str
    dry_run: bool


def rejection_reason(path: Path, *, size: int | None = None) -> str | None:
    """Why this path must never be copied, or ``None`` when it is allowed.

    Suffix checks win over the size check so a large ``.gguf`` is reported as
    a weight file. ``size`` overrides ``stat`` so tests can check the boundary
    without allocating a 10 MB file.
    """
    name = path.name.lower()
    suffixes = {suffix.lower() for suffix in Path(name).suffixes}
    for suffix in (".gguf", ".bin", ".mct1"):
        if name.endswith(suffix) or suffix in suffixes:
            return suffix[1:]
    if _is_env_file(name):
        return "env"
    if _is_credential_name(name):
        return "credential"
    actual = size
    if actual is None:
        try:
            actual = path.stat().st_size
        except OSError:
            return "unreadable"
    if actual > MAX_PUBLISH_BYTES:
        return "too-large"
    return None


def gpu_slug(name: str, vram_mib: int | None = None) -> str:
    """``NVIDIA GeForce RTX 3060 Laptop GPU`` and 6144 MiB -> ``rtx3060-laptop-6gb``."""
    raw_tokens = re.findall(r"[a-z0-9]+", (name or "").lower().replace("_", "-"))
    laptop = "laptop" in raw_tokens
    tokens = [token for token in raw_tokens if token not in _DROP_TOKENS and token != "laptop"]
    merged: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        nxt = tokens[index + 1] if index + 1 < len(tokens) else ""
        if token.isalpha() and nxt.isdigit() and token not in {"gb", "gib", "mb", "mib"}:
            merged.append(token + nxt)
            index += 2
            continue
        merged.append(token)
        index += 1
    cleaned: list[str] = []
    named_mib: int | None = None
    index = 0
    while index < len(merged):
        token = merged[index]
        nxt = merged[index + 1] if index + 1 < len(merged) else ""
        mib_token = re.fullmatch(r"(\d+)mib", token)
        gb_token = re.fullmatch(r"(\d+)(?:gb|gib)", token)
        if mib_token:
            named_mib = int(mib_token.group(1))
            index += 1
            continue
        if gb_token:
            named_mib = int(gb_token.group(1)) * 1024
            index += 1
            continue
        if token.isdigit() and nxt in {"gb", "gib"}:
            named_mib = int(token) * 1024
            index += 2
            continue
        if token.isdigit() and nxt == "mib":
            named_mib = int(token)
            index += 2
            continue
        if token not in {"gb", "gib", "mb", "mib"}:
            cleaned.append(token)
        index += 1
    if laptop:
        cleaned.append("laptop")
    vram = vram_mib if vram_mib and vram_mib > 0 else named_mib
    if vram and vram > 0:
        gb = max(1, int(round(vram / 1024)))
        token = f"{gb}gb"
        if token not in cleaned:
            cleaned.append(token)
    slug = "-".join(cleaned)
    slug = re.sub(r"[^a-z0-9-]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug or "unknown-gpu"


def run_gpu_slug(meta: dict) -> str:
    facts = gpu_facts(meta)
    if not facts:
        return "unknown-gpu"
    parts: list[str] = []
    for fact in facts:
        slug = gpu_slug(fact.name, fact.vram_mib)
        if slug not in parts:
            parts.append(slug)
    joined = "+".join(parts)
    joined = re.sub(r"[^a-z0-9.+-]+", "-", joined).strip("-.")
    return joined or "unknown-gpu"


def gpu_facts(meta: dict) -> list[GpuFact]:
    """``meta.gpu`` when it is set, otherwise every entry in ``meta.gpus``."""
    if not isinstance(meta, dict):
        return []
    gpu = meta.get("gpu")
    if isinstance(gpu, str) and gpu.strip():
        return [GpuFact(gpu.strip(), _vram_for_named(meta, gpu))]
    if isinstance(gpu, dict):
        fact = _fact_from_mapping(gpu)
        if fact is not None:
            return [fact]
    facts: list[GpuFact] = []
    gpus = meta.get("gpus")
    if isinstance(gpus, list):
        for item in gpus:
            if isinstance(item, str) and item.strip():
                facts.append(GpuFact(item.strip(), _vram_from_name(item)))
            elif isinstance(item, dict):
                fact = _fact_from_mapping(item)
                if fact is not None:
                    facts.append(fact)
    return facts


def gpu_label(meta: dict) -> str:
    facts = gpu_facts(meta)
    if not facts:
        return "unknown"
    labels: list[str] = []
    for fact in facts:
        name = fact.name or "GPU"
        if fact.vram_mib and fact.vram_mib > 0:
            gb = max(1, int(round(fact.vram_mib / 1024)))
            labels.append(f"{name} ({gb} GB)")
        else:
            labels.append(name)
    return ", ".join(labels)


def run_folder_name(payload: dict, *, now: datetime | None = None) -> str:
    meta = _meta(payload)
    stamp, _label = stamp_from_meta(meta, now=now)
    return f"{stamp}_{run_gpu_slug(meta)}"


def stamp_from_meta(meta: dict, *, now: datetime | None = None) -> tuple[str, str]:
    moment = _parse_generated_at(meta.get("generated_at") if isinstance(meta, dict) else None)
    if moment is None:
        moment = _coerce_now(now)
    folder = moment.strftime("%Y-%m-%d_%H%M")
    label = moment.strftime("%Y-%m-%d %H:%M UTC")
    return folder, label


def parse_now(text: str) -> datetime:
    moment = _parse_generated_at(text)
    if moment is None:
        raise PublishError(f"could not parse UTC timestamp {text!r}")
    return moment


def model_names(payload: dict) -> list[str]:
    seen: list[str] = []
    for row in _rows(payload):
        raw = str(row.get("model") or "").strip()
        if not raw:
            continue
        name = Path(raw.replace("\\", "/")).name
        if name and name not in seen:
            seen.append(name)
    return seen


def domain_names(payload: dict) -> list[str]:
    prompts = _meta(payload).get("prompts")
    if isinstance(prompts, list):
        names = [str(item).strip() for item in prompts if str(item).strip()]
        if names:
            return names
    if isinstance(prompts, str) and prompts.strip() and prompts.strip().lower() != "all":
        return [part.strip() for part in prompts.split(",") if part.strip()]
    seen: list[str] = []
    for row in _rows(payload):
        name = str(row.get("prompt_name") or "").strip()
        if name and name not in seen:
            seen.append(name)
    if seen:
        return seen
    domains = payload.get("domains") if isinstance(payload, dict) else None
    if isinstance(domains, dict):
        return [str(name) for name in domains if str(name).strip()]
    return []


def render_runs_index(records: list[RunRecord]) -> str:
    ordered = sorted(records, key=lambda item: (item.stamp, item.run_id), reverse=True)
    lines = [_README_HEADER.rstrip("\n")]
    for record in ordered:
        lines.append(_markdown_row(record))
    if not ordered:
        lines.append("")
        lines.append("No runs published yet.")
    lines.append("")
    return "\n".join(lines)


def publish_run(
    results_dir: str | Path,
    repo_dir: str | Path,
    *,
    dry_run: bool = False,
    now: datetime | None = None,
    run_id: str | None = None,
) -> PublishResult:
    """Stage one run folder and rewrite ``benchmarks/runs/README.md``.

    ``dry_run`` reports the file list and the index text without creating
    directories. A second call with the same results replaces that run's row
    instead of appending a duplicate.
    """
    root = Path(results_dir).expanduser()
    repo = Path(repo_dir).expanduser()
    if not root.is_dir():
        raise PublishError(f"results directory not found: {root}")
    results_json = _find_named(root, "RESULTS.json")
    if results_json is None:
        raise PublishError(f"RESULTS.json not found in {root}")
    blocked = rejection_reason(results_json)
    if blocked:
        raise PublishError(f"RESULTS.json is not publishable ({blocked})")
    try:
        payload = read_json(results_json)
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise PublishError(f"RESULTS.json could not be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise PublishError("RESULTS.json must be a JSON object")
    computed_id = run_folder_name(payload, now=now)
    run_id = (run_id or computed_id).strip()
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[a-z0-9][a-z0-9.+-]*", run_id):
        raise PublishError(f"refusing run id {run_id!r}")
    selected, skipped = select_artifacts(root)
    names = [name for _src, name in selected]
    if not any(name.lower() == "results.json" for name in names):
        raise PublishError("RESULTS.json was excluded from the publish set")
    runs_dir = repo / "benchmarks" / "runs"
    dest = runs_dir / run_id
    copied_names = set(names)
    preview = _merge_record(runs_dir, _record_from_payload(run_id, payload, copied_names))
    readme = render_runs_index(preview)
    if dry_run:
        return PublishResult(run_id, dest, tuple(names), tuple(skipped), readme, True)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        for source, name in selected:
            target = dest / name
            if not _safe_child(dest, target):
                raise PublishError(f"refusing to write outside the run folder: {name}")
            target.write_bytes(source.read_bytes())
        _remove_stale_artifacts(dest, copied_names)
        written = _records_from_disk(runs_dir)
        readme = render_runs_index(written)
        _write_text(runs_dir / "README.md", readme)
    except PublishError:
        raise
    except OSError as exc:
        raise PublishError(str(exc)) from exc
    return PublishResult(run_id, dest, tuple(names), tuple(skipped), readme, False)


def select_artifacts(results_dir: Path) -> tuple[list[tuple[Path, str]], list[tuple[str, str]]]:
    """Allowlisted files that pass the safety filter, plus rejected allowlist hits."""
    root = Path(results_dir)
    chosen: list[Path] = []
    skipped: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for path in _iter_files(root):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        rel = path.relative_to(root).as_posix()
        if not _is_candidate(path, root):
            if path.parent == root:
                reason = rejection_reason(path)
                if reason:
                    skipped.append((rel, reason))
            continue
        reason = rejection_reason(path)
        if reason:
            skipped.append((rel, reason))
            continue
        chosen.append(path)
    chosen.sort(key=lambda item: item.relative_to(root).as_posix())
    return _assign_names(root, chosen), skipped


def emit_result(result: PublishResult) -> None:
    verb = "would copy" if result.dry_run else "copied"
    for name in result.copied:
        print(f"{verb} {name}", file=sys.stderr)
    for name, reason in result.skipped:
        print(f"skipped {name} ({reason})", file=sys.stderr)
    action = "would write" if result.dry_run else "wrote"
    print(f"{action} {result.dest}", file=sys.stderr)
    print(f"RUN_ID={result.run_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tierwiseai.publish",
        description="Copy publishable bench artifacts into benchmarks/runs and refresh the index.",
    )
    parser.add_argument("--results", type=Path, required=True, help="directory that contains RESULTS.json")
    parser.add_argument("--repo", type=Path, required=True, help="checkout that receives benchmarks/runs")
    parser.add_argument("--dry-run", action="store_true", help="print the run id and files without writing")
    parser.add_argument(
        "--now",
        default="",
        help="UTC timestamp used when RESULTS.json has no meta.generated_at",
    )
    parser.add_argument(
        "--run-id",
        default="",
        help="folder name to reuse from a dry-run, instead of computing one again",
    )
    args = parser.parse_args(argv)
    try:
        now = parse_now(args.now) if args.now else None
        result = publish_run(
            args.results,
            args.repo,
            dry_run=args.dry_run,
            now=now,
            run_id=args.run_id or None,
        )
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    emit_result(result)
    return 0


def _is_candidate(path: Path, root: Path) -> bool:
    if not path.is_file():
        return False
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    if ".git" in rel.parts:
        return False
    name = path.name.lower()
    if name in {"results.json", "results.md", "gpu-telemetry.csv", "heatmap.json", "heatmap-summary.json"}:
        return True
    if name.startswith("profile-") and name.endswith(".json"):
        return True
    if name.startswith("heatmap-") and name.endswith(".json") and not name.startswith("heatmap-plan-"):
        return True
    if name.startswith("heatmap-summary-") and name.endswith(".json"):
        return True
    return False


_CANONICAL_NAMES = {
    "results.json": "RESULTS.json",
    "results.md": "RESULTS.md",
    "gpu-telemetry.csv": "gpu-telemetry.csv",
    "heatmap.json": "heatmap.json",
    "heatmap-summary.json": "heatmap-summary.json",
}


def _assign_names(root: Path, paths: list[Path]) -> list[tuple[Path, str]]:
    used: dict[str, Path] = {}
    assigned: list[tuple[Path, str]] = []
    for path in paths:
        rel = path.relative_to(root)
        name = _CANONICAL_NAMES.get(rel.name.lower(), rel.name)
        if name not in used:
            used[name] = path
            assigned.append((path, name))
            continue
        flat = "__".join(rel.parts)
        assigned.append((path, flat))
    return assigned


def _iter_files(root: Path):
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def _find_named(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    wanted = name.lower()
    for child in root.iterdir():
        if child.is_file() and child.name.lower() == wanted:
            return child
    return None


def _remove_stale_artifacts(dest: Path, keep: set[str]) -> None:
    for path in dest.iterdir():
        if not path.is_file() or path.name in keep:
            continue
        if _is_managed_filename(path.name):
            path.unlink()


def _is_managed_filename(name: str) -> bool:
    lowered = name.lower()
    if lowered in {"results.json", "results.md", "gpu-telemetry.csv", "heatmap.json", "heatmap-summary.json"}:
        return True
    if lowered.startswith("profile-") and lowered.endswith(".json"):
        return True
    if lowered.startswith("heatmap-") and lowered.endswith(".json"):
        return True
    return False


def _records_from_disk(runs_dir: Path) -> list[RunRecord]:
    if not runs_dir.is_dir():
        return []
    records: list[RunRecord] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        results_json = _find_named(child, "RESULTS.json")
        if results_json is None:
            # A hand-packaged run folder (RESULTS.md plus its own JSON files, no
            # RESULTS.json) can describe its index row in INDEX.json.
            index_json = _find_named(child, INDEX_FILE)
            if index_json is not None:
                records.append(_record_from_index(child, index_json))
            continue
        try:
            payload = read_json(results_json)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise PublishError(f"{results_json} could not be read: {exc}") from exc
        if not isinstance(payload, dict):
            raise PublishError(f"{results_json} must be a JSON object")
        names = {path.name for path in child.iterdir() if path.is_file()}
        records.append(_record_from_payload(child.name, payload, names))
    return records


def _merge_record(runs_dir: Path, fresh: RunRecord) -> list[RunRecord]:
    existing = [record for record in _records_from_disk(runs_dir) if record.run_id != fresh.run_id]
    existing.append(fresh)
    return existing


INDEX_FILE = "INDEX.json"


def _record_from_index(run_dir: Path, index_json: Path) -> RunRecord:
    """Build an index row from a run folder's own INDEX.json.

    Required keys: ``date_label``, ``gpu``, ``models``, ``domains``. Optional
    ``stamp`` sets the newest-first sort key and defaults to the run id.
    """
    try:
        payload = read_json(index_json)
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise PublishError(f"{index_json} could not be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise PublishError(f"{index_json} must be a JSON object")
    fields: dict[str, str] = {}
    for key in ("date_label", "gpu", "models", "domains"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise PublishError(f"{index_json} needs a non-empty string {key!r}")
        fields[key] = value
    stamp = payload.get("stamp", run_dir.name)
    if not isinstance(stamp, str) or not stamp:
        raise PublishError(f"{index_json} stamp must be a non-empty string")
    names = {path.name.lower() for path in run_dir.iterdir() if path.is_file()}
    return RunRecord(
        run_id=run_dir.name,
        stamp=stamp,
        date_label=fields["date_label"],
        gpu=fields["gpu"],
        models=fields["models"],
        domains=fields["domains"],
        has_md="results.md" in names,
        has_json="results.json" in names,
    )


def _record_from_payload(run_id: str, payload: dict, names: set[str]) -> RunRecord:
    stamp, date_label = _stamp_from_run_id(run_id)
    if stamp is None:
        stamp, date_label = stamp_from_meta(_meta(payload), now=None)
    models = ", ".join(model_names(payload))
    domains = ", ".join(domain_names(payload))
    has_md = any(name.lower() == "results.md" for name in names)
    has_json = any(name.lower() == "results.json" for name in names)
    return RunRecord(
        run_id=run_id,
        stamp=stamp,
        date_label=date_label,
        gpu=gpu_label(_meta(payload)),
        models=models,
        domains=domains,
        has_md=has_md,
        has_json=has_json,
    )


def _markdown_row(record: RunRecord) -> str:
    link = f"[`{record.run_id}`]({record.run_id}/)"
    parts: list[str] = []
    if record.has_md:
        parts.append(f"[RESULTS.md]({record.run_id}/RESULTS.md)")
    if record.has_json:
        parts.append(f"[RESULTS.json]({record.run_id}/RESULTS.json)")
    results = ", ".join(parts) if parts else "-"
    cells = [link, record.date_label, record.gpu, record.models, record.domains, results]
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _cell(value: str) -> str:
    text = value.replace("\r", " ").replace("\n", " ").replace("|", "/")
    return text if text.strip() else "-"


def _stamp_from_run_id(run_id: str) -> tuple[str, str] | None:
    match = _RUN_STAMP.fullmatch(run_id)
    if not match:
        return None
    day = match.group("day")
    hhmm = match.group("hhmm")
    return f"{day}_{hhmm}", f"{day} {hhmm[:2]}:{hhmm[2:]} UTC"


def _meta(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {}
    meta = payload.get("meta")
    if isinstance(meta, dict):
        return meta
    return payload


def _rows(payload: dict) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    rows = payload.get("rows")
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _parse_generated_at(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    parsed_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(parsed_text)
    except ValueError:
        match = re.search(r"(\d{4})-(\d{2})-(\d{2})[T\s_](\d{2}):?(\d{2})", text)
        if not match:
            return None
        try:
            return datetime(*(int(part) for part in match.groups()), tzinfo=timezone.utc)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _coerce_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _fact_from_mapping(item: dict) -> GpuFact | None:
    name = str(item.get("name") or item.get("model") or item.get("device") or "").strip()
    vram = _vram_mib_from_mapping(item)
    if not name and vram is None:
        return None
    return GpuFact(name, vram)


def _vram_for_named(meta: dict, name: str) -> int | None:
    named = _vram_from_name(name)
    if named:
        return named
    direct = _vram_mib_from_mapping(meta)
    if direct:
        return direct
    gpus = meta.get("gpus")
    if isinstance(gpus, list):
        for item in gpus:
            if isinstance(item, dict):
                found = _vram_mib_from_mapping(item)
                if found:
                    return found
    return None


def _vram_mib_from_mapping(item: dict) -> int | None:
    for key in ("vram_mib", "vram_total_mib", "memory_mib"):
        parsed = _as_int(item.get(key))
        if parsed and parsed > 0:
            return parsed
    for key in ("vram_gb", "memory_gb"):
        try:
            value = float(item.get(key))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return int(round(value * 1024))
    return None


def _vram_from_name(name: str) -> int | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(gb|gib|mib|mb)\b", name.lower())
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit in {"gb", "gib"}:
        return int(round(value * 1024))
    if unit == "mib":
        return int(round(value))
    if unit == "mb":
        return int(round(value * 1000 / 1024))
    return None


def _as_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_env_file(name: str) -> bool:
    return name == ".env" or name.startswith(".env.") or name.endswith(".env")


def _is_credential_name(name: str) -> bool:
    if name in _CREDENTIAL_NAMES:
        return True
    suffix = Path(name).suffix.lower()
    if suffix in _CREDENTIAL_SUFFIXES:
        return True
    if "credential" in name or "password" in name:
        return True
    return name.startswith("secret")


def _safe_child(parent: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
