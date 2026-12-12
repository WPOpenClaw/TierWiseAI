from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence


def dump_json(path: str | Path, obj: Any) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def package_data(name: str) -> Path:
    return Path(__file__).resolve().parent / "data" / name


def package_text(name: str) -> str:
    return package_data(name).read_text(encoding="utf-8")


def shebang_interpreter(path: str) -> str | None:
    """Interpreter from a ``#!`` first line, or None when the file is not a script."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            first = handle.readline(256)
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    interp = first[2:].strip()
    return interp or None


def command_argv(argv: Sequence[str]) -> list[str]:
    """Argv for ``subprocess``. Windows cannot CreateProcess a shebang script.

    ``llama-perplexity.exe`` and ``llama-server.exe`` are returned unchanged.
    A text file whose first line is ``#!<interpreter>`` is run as
    ``[interpreter, script, *args]`` on Windows only. POSIX keeps the script
    path so the kernel honors the shebang.
    """
    args = [str(part) for part in argv]
    if os.name != "nt" or not args:
        return args
    exe = args[0]
    if exe.lower().endswith(".exe"):
        return args
    interp = shebang_interpreter(exe)
    if not interp:
        return args
    return [interp, exe, *args[1:]]
