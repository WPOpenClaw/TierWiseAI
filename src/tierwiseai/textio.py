"""Read tool output that Windows PowerShell 5.1 may have encoded.

``>`` and ``*>`` in Windows PowerShell 5.1 write UTF-16LE with a BOM
(byte 0xFF). ``Out-File -Encoding utf8`` writes UTF-8 with a BOM.
Decoding those bytes as UTF-8 with ``errors='replace'`` keeps the file
readable and drops every flag name. Callers that consume nvidia-smi,
llama-cli, or JSON written from PowerShell use this reader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def decode_tool_output(data: bytes | str) -> str:
    """Decode a tool's stdout or a redirected file. BOM and UTF-16 are explicit."""
    if isinstance(data, str):
        return data.lstrip("\ufeff")
    if not data:
        return ""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16").lstrip("\ufeff")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig")
    if _looks_like_utf16_le(data):
        return data.decode("utf-16-le").lstrip("\ufeff")
    if _looks_like_utf16_be(data):
        return data.decode("utf-16-be").lstrip("\ufeff")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # cmd.exe redirection uses the console code page. Western Windows is cp1252.
        return data.decode("cp1252", errors="replace")


def read_text(path: str | Path) -> str:
    return decode_tool_output(Path(path).read_bytes())


def read_json(path: str | Path) -> Any:
    """JSON from Python or from PowerShell 5.1 ``Out-File -Encoding utf8`` / UTF-16."""
    return json.loads(read_text(path))


def _looks_like_utf16_le(data: bytes) -> bool:
    return _utf16_zero_ratio(data, odd=True)


def _looks_like_utf16_be(data: bytes) -> bool:
    return _utf16_zero_ratio(data, odd=False)


def _utf16_zero_ratio(data: bytes, *, odd: bool) -> bool:
    sample = data[:240]
    if len(sample) < 8 or len(sample) % 2:
        sample = sample[: len(sample) - (len(sample) % 2)]
    if len(sample) < 8:
        return False
    zeros = 0
    others = 0
    pairs = len(sample) // 2
    for index in range(pairs):
        hi = sample[index * 2 + (0 if odd else 1)]
        lo = sample[index * 2 + (1 if odd else 0)]
        if hi == 0 and lo != 0:
            zeros += 1
        else:
            others += 1
    return zeros >= 4 and zeros / pairs >= 0.6 and others / pairs <= 0.4
