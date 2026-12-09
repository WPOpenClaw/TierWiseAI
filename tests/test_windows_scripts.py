"""Parse scripts/windows/*.ps1 with PowerShell's language parser."""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "windows" / "check-syntax.ps1"


def test_windows_powershell_scripts_parse():
    pwsh = shutil.which("pwsh")
    assert pwsh, "pwsh is required to parse scripts/windows"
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
    assert "Parse errors: 0" in proc.stdout
