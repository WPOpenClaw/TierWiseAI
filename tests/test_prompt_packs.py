"""Shipped prompt packs stay deterministic and resolvable by name."""

import re
from pathlib import Path

import pytest

from tierwiseai.cli import _resolve_prompts
from tierwiseai.errors import UserFacingError
from tierwiseai.prompt_packs import PROMPT_PACKS, prompt_file, prompts_dir, resolve_prompt_name

ROOT = Path(__file__).resolve().parents[1]
PS_CATALOG = ROOT / "scripts" / "windows" / "prompts.ps1"


def test_six_packs_exist_and_are_ascii():
    assert PROMPT_PACKS == (
        "coding",
        "math",
        "science",
        "agentic",
        "reasoning",
        "terminal_sysadmin",
        "writing",
    )
    for name in PROMPT_PACKS:
        path = prompt_file(name)
        assert path is not None
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("ascii")
        assert text.endswith("\n")
        assert text.strip()
        assert resolve_prompt_name(name) == path
        assert _resolve_prompts(name) == path


def test_new_packs_cover_the_four_domains():
    agentic = prompt_file("agentic_tools").read_text(encoding="ascii")
    assert "JSON" in agentic
    assert "additionalProperties" in agentic
    assert "$step1.path" in agentic
    admin = prompt_file("sysadmin_devops").read_text(encoding="ascii")
    for token in ("Bash", "PowerShell", "YAML", "SQL", "PCIe", "ROCm", "CUDA"):
        assert token in admin
    writing = prompt_file("writing_general").read_text(encoding="ascii")
    assert "Rewrite" in writing
    assert "paragraph" in writing
    long_text = prompt_file("long_context_rag").read_text(encoding="ascii")
    short = max(
        len(prompt_file(name).read_text(encoding="ascii"))
        for name in PROMPT_PACKS
        if name != "long_context_rag"
    )
    # --ctx-size 2048 and -n 512 leave about 1536 tokens for the prompt.
    # This pack stays in the 4600-5200 character band (about 1150-1300 tokens)
    # and remains substantially longer than the other five packs.
    assert 4600 <= len(long_text) <= 5200
    assert len(long_text) > short * 2
    assert long_text.count("\n") > 40
    for fact in ("TW-RAG-0041", "0000:41:00.0", "exit 17", "req-1003", "hermes.tools.v3", "48000"):
        assert long_text.count(fact) >= 2
    assert "Q9. What is the exit code of req-1007?" in long_text
    assert "never sent" in long_text


def test_unknown_pack_names_the_known_set(tmp_path: Path):
    with pytest.raises(UserFacingError, match="agentic_tools"):
        resolve_prompt_name("not-a-pack")
    custom = tmp_path / "notes.txt"
    custom.write_text("hello\n", encoding="ascii")
    assert resolve_prompt_name(str(custom)) == custom
    assert prompts_dir().name == "prompts"


def test_powershell_catalog_matches_python_packs():
    text = PS_CATALOG.read_text(encoding="ascii")
    match = re.search(r"TierwisePromptNames = @\((.*?)\)", text, re.S)
    assert match
    names = re.findall(r'"([A-Za-z0-9_-]+)"', match.group(1))
    assert tuple(names) == PROMPT_PACKS
    bench = (ROOT / "scripts" / "windows" / "bench.ps1").read_text(encoding="ascii")
    assert '-Prompts' in bench
    assert '$PromptSpec = "physics,code"' in bench
    assert "-Domains" in bench
    assert "-CustomPromptsDir" in bench
    assert "-SkipRepack" in bench
    assert "-KeepRepacked" in bench
    assert "-RepackHotCoverage" in bench
    assert '$RepackHotCoverage = "0.80"' in bench
    assert "-RepackVramBudgetMiB" in bench
    assert '$RepackVramBudgetMiB = ""' in bench
    assert "--vram-budget-mib" in bench
    assert "LLAMA_GPU_NO_HOST_FALLBACK" in bench
    assert "coverage-ladder" in bench
    assert "repack-gate" in bench
    assert "profile task" in bench
    assert "-Heatmap" in bench
    assert "-SkipHeatmap" in bench
    assert "heatmap capture-plan" in bench or "capture-plan" in bench
    assert "LLAMA_MOE_CACHE_TRACE" in bench
    assert "prompts.ps1" in bench
    assert "Resolve-TierwisePromptSet" in bench
    assert "function Get-StderrTail" in bench
    assert "stderr_tail" in bench
    assert "--ignore-eos" in bench
