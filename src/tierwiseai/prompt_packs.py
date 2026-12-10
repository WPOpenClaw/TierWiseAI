"""Named prompt packs and the Artificial Analysis domain catalog.

``aa_category`` and ``aa_benchmark_family`` are labels for the public
Artificial Analysis capability taxonomy. They are an upstream reference
only. This module does not store or invent AA scores.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tierwiseai.errors import UserFacingError

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_CATALOG_CACHE: dict | None = None

DOMAIN_CATALOG_NOTE = (
    "aa_category and aa_benchmark_family name the public Artificial Analysis "
    "capability taxonomy. They are an upstream reference only, not a local "
    "quality score and not an AA measurement."
)


@dataclass(frozen=True)
class PromptPack:
    name: str
    path: Path
    source: str


def prompts_dir() -> Path:
    return Path(__file__).resolve().parent / "prompts"


def custom_prompts_dir() -> Path:
    return prompts_dir() / "custom"


def catalog_path() -> Path:
    return prompts_dir() / "domains.json"


def load_domain_catalog() -> dict:
    """Read ``domains.json``. The file has taxonomy labels and no AA scores."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = json.loads(catalog_path().read_text(encoding="utf-8"))
    return _CATALOG_CACHE


def _records(role: str | None = None) -> list[dict]:
    rows = list(load_domain_catalog().get("domains") or [])
    if role is None:
        return rows
    return [row for row in rows if row.get("role") == role]


def _ids(role: str) -> tuple[str, ...]:
    return tuple(str(row["id"]) for row in _records(role))


# Built-in suite going forward. ``all`` in the Windows bench uses this order.
PROMPT_PACKS: tuple[str, ...] = _ids("suite")
LEGACY_PROMPT_PACKS: tuple[str, ...] = _ids("legacy")


def _by_id() -> dict[str, dict]:
    return {str(row["id"]): row for row in _records()}


def domain_record(name: str) -> dict | None:
    return _by_id().get(name)


def domain_aa_category(name: str) -> str:
    """AA category label for a suite id. Legacy packs are blank. Other ids are custom."""
    rec = domain_record(name)
    if rec is None:
        return "custom"
    if rec.get("role") != "suite":
        return ""
    return str(rec.get("aa_category") or "")


def public_suite_catalog() -> list[dict]:
    """Suite rows safe to copy into RESULTS.json. No score fields."""
    rows = []
    for rec in _records("suite"):
        rows.append(
            {
                "id": rec["id"],
                "aa_category": rec.get("aa_category") or "",
                "aa_benchmark_family": rec.get("aa_benchmark_family") or "",
                "aa_taxonomy_reference": bool(rec.get("aa_taxonomy_reference")),
                "description": rec.get("description") or "",
            }
        )
    return rows


def prompt_file(name: str) -> Path | None:
    """Return a shipped suite or legacy pack file. Custom folders are not searched."""
    if name not in _by_id():
        return None
    path = prompts_dir() / f"{name}.txt"
    if path.is_file():
        return path
    return None


def _custom_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.txt")):
        if not path.is_file():
            continue
        if not _NAME.fullmatch(path.stem):
            continue
        found.append(path)
    return found


def list_prompt_packs(
    extra_dirs: Iterable[str | Path] | None = None,
    *,
    include_shipped_custom: bool = True,
    include_legacy: bool = False,
) -> list[PromptPack]:
    """AA suite, then ``prompts/custom``, then each extra directory.

    A custom file whose stem matches a shipped pack does not replace it.
    """
    packs: list[PromptPack] = []
    seen: set[str] = set()
    names = list(PROMPT_PACKS)
    if include_legacy:
        names.extend(LEGACY_PROMPT_PACKS)
    for name in names:
        path = prompt_file(name)
        if path is None:
            continue
        source = "suite" if name in PROMPT_PACKS else "legacy"
        packs.append(PromptPack(name, path, source))
        seen.add(name)
    directories: list[Path] = []
    if include_shipped_custom:
        directories.append(custom_prompts_dir())
    for extra in extra_dirs or []:
        directories.append(Path(extra))
    for directory in directories:
        for path in _custom_files(directory):
            if path.stem in seen:
                continue
            packs.append(PromptPack(path.stem, path.resolve(), "custom"))
            seen.add(path.stem)
    return packs


def _search_custom(name: str, extra_dirs: Iterable[str | Path] | None) -> Path | None:
    directories = [custom_prompts_dir()]
    for extra in extra_dirs or []:
        directories.append(Path(extra))
    for directory in directories:
        path = directory / f"{name}.txt"
        if path.is_file() and _NAME.fullmatch(name):
            return path.resolve()
    return None


def resolve_prompt_name(name: str, extra_dirs: Iterable[str | Path] | None = None) -> Path:
    """Resolve a pack name, a custom-folder stem, or a path to an existing file."""
    packed = prompt_file(name)
    if packed is not None:
        return packed
    custom = _search_custom(name, extra_dirs)
    if custom is not None:
        return custom
    path = Path(name)
    if path.is_file():
        return path
    known = ", ".join(PROMPT_PACKS)
    legacy = ", ".join(LEGACY_PROMPT_PACKS)
    raise UserFacingError(
        f"prompt set not found: {name}. Known packs: {known}. Legacy packs: {legacy}"
    )
