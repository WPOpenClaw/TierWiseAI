"""Parse scripts/windows/*.ps1 with PowerShell's language parser."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "windows" / "check-syntax.ps1"
MODELS = ROOT / "scripts" / "windows" / "models.json"

# Hugging Face LFS sizes checked 9 Dec 2026. The laptop's Q4 file was 11154197400.
EXPECTED_BYTES = {
    "olmoe-1b-7b-0924-q4_k_m.gguf": 4213511776,
    "Qwen3-30B-A3B-Q4_K_M.gguf": 18556685824,
    "Qwen3-30B-A3B-Q5_K_M.gguf": 21725580800,
}


def test_windows_powershell_stays_compatible_with_5_1():
    """Reject operators Windows PowerShell 5.1 cannot parse.

    ``pwsh`` on Ubuntu runs the language parser when it is installed.
    This check still runs in that absence: no null-coalescing, no pipeline
    chain operators, and no ternary.
    """
    root = ROOT / "scripts" / "windows"
    banned = re.compile(r"\?\?|(?<![\w.])&&(?![\w.])|(?<![\w.])\|\|(?![\w.])|\?\:")
    for path in sorted(root.glob("*.ps1")):
        text = path.read_text(encoding="ascii")
        assert banned.search(text) is None, path.name
        assert "\x00" not in text


def test_windows_powershell_scripts_parse():
    # Ubuntu CI does not install PowerShell. windows-latest runs this file
    # under both Windows PowerShell 5.1 and pwsh.
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("pwsh is not on PATH")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(CHECK)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PARSE update.ps1 ok" in proc.stdout
    assert "PARSE setup.ps1 ok" in proc.stdout
    assert "PARSE bench.ps1 ok" in proc.stdout
    assert "PARSE bench-cache.ps1 ok" in proc.stdout
    assert "PARSE test-bench-cache.ps1 ok" in proc.stdout
    assert "Parse errors: 0" in proc.stdout
    assert "PARSE fetch-models.ps1 ok" in proc.stdout
    assert "PARSE calibrate.ps1 ok" in proc.stdout
    assert "PARSE prompts.ps1 ok" in proc.stdout
    assert "PARSE test-prompts.ps1 ok" in proc.stdout
    select = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(ROOT / "scripts" / "windows" / "test-prompts.ps1")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert select.returncode == 0, select.stdout + select.stderr
    assert "Prompt selection checks ok" in select.stdout


def test_model_catalog_has_olmoe_q4_and_q5_lengths():
    rows = json.loads(MODELS.read_text(encoding="utf-8"))
    by_file = {row["file"]: row for row in rows}
    assert set(by_file) == set(EXPECTED_BYTES)
    for name, size in EXPECTED_BYTES.items():
        assert by_file[name]["bytes"] == size
        assert len(by_file[name]["sha256"]) == 64
    assert by_file["Qwen3-30B-A3B-Q5_K_M.gguf"]["optional"] is True
    assert by_file["olmoe-1b-7b-0924-q4_k_m.gguf"]["optional"] is False
    text = (ROOT / "scripts" / "windows" / "fetch-models.ps1").read_text(encoding="ascii")
    assert "curl.exe -L -C - --retry 5" in text
    calibrate = (ROOT / "scripts" / "windows" / "calibrate.ps1").read_text(encoding="ascii")
    assert "E:\\TierWise" in calibrate
    assert "tierwiseai" in calibrate and "calibrate" in calibrate
    assert "--dry-run" in calibrate
    assert "profiles.json" in calibrate
