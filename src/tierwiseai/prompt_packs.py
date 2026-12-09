"""Named prompt packs shipped under ``prompts/``.

The files are original prompts for domain routing. They are not a benchmark
corpus and they do not contain measured tokens/s.
"""

from __future__ import annotations

from pathlib import Path

from tierwiseai.errors import UserFacingError

PROMPT_PACKS: tuple[str, ...] = (
    "physics",
    "code",
    "agentic_tools",
    "sysadmin_devops",
    "long_context_rag",
    "writing_general",
)


def prompts_dir() -> Path:
    return Path(__file__).resolve().parent / "prompts"


def prompt_file(name: str) -> Path | None:
    """Return the pack file when ``name`` is a shipped pack and the file exists."""
    if name not in PROMPT_PACKS:
        return None
    path = prompts_dir() / f"{name}.txt"
    if path.is_file():
        return path
    return None


def resolve_prompt_name(name: str) -> Path:
    """Resolve a pack name or a path to an existing prompt file."""
    packed = prompt_file(name)
    if packed is not None:
        return packed
    path = Path(name)
    if path.is_file():
        return path
    known = ", ".join(PROMPT_PACKS)
    raise UserFacingError(f"prompt set not found: {name}. Known packs: {known}")
