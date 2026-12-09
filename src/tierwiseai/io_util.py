from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
