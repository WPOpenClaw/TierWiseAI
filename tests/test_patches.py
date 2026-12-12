import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "patches" / "llama.cpp"
UPSTREAM_COMMIT = "60caf033b86575d49e4f8455c4f793d60fab9217"
UPSTREAM_TAG = "b13104"


def upstream_fields() -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in (PATCHES / "UPSTREAM_REF").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        fields[key.strip()] = value.strip()
    return fields


def test_pin_and_series_exist():
    fields = upstream_fields()
    assert fields["commit"] == UPSTREAM_COMMIT
    assert fields["tag"] == UPSTREAM_TAG
    assert re.fullmatch(r"[0-9a-f]{40}", fields["commit"])
    assert not (PATCHES / "PIN").exists()
    names = sorted(p.name for p in PATCHES.glob("*.patch"))
    assert names == [
        "0001-list-devices-pci-and-moe-cache-seed-flag.patch",
        "0002-fail-loud-on-gpu-host-or-gtt-fallback.patch",
        "0003-qwen3moe-hot-cold-expert-tensors.patch",
        "0004-moe-cache-seed-and-runtime-reseed.patch",
        "0005-qwen4exp-hot-cold-expert-tensors.patch",
        "0006-cuda-sparse-fa-q4_0-kv.patch",
    ]
    qwen4 = (PATCHES / "0005-qwen4exp-hot-cold-expert-tensors.patch").read_text(encoding="utf-8")
    assert "src/models/qwen4exp.cpp" in qwen4
    assert "ffn_gate_exps_cold" in qwen4
    assert "ffn_up_exps_cold" in qwen4
    assert "ffn_down_exps_cold" in qwen4
    assert 'gguf_find_tensor(ml.metadata, gate_name.c_str())' in qwen4
    assert "weight.cold" in qwen4
    for name in names:
        body = (PATCHES / name).read_text(encoding="utf-8")
        if name.startswith("0006"):
            continue
        assert "ggml/src/ggml-cuda/convert.cu" not in body
    q4 = (PATCHES / "0006-cuda-sparse-fa-q4_0-kv.patch").read_text(encoding="utf-8")
    assert "ggml/src/ggml-cuda/convert.cu" in q4
    assert "dequantize_block_q4_0_f16_rows_cuda" in q4
    assert "GGML_TYPE_Q4_0" in q4
    assert "https://github.com/ggml-org/llama.cpp/pull/34075" in q4
    assert "73603f530580e52bc651b1909aa7aacb468ed002" in q4
    assert "@nvmmonkey" in q4
    assert "License: MIT" in q4
    # b13104 is 36 lines above the old hunk locations in llama-moe-cache.cpp.
    seed = (PATCHES / "0004-moe-cache-seed-and-runtime-reseed.patch").read_text(encoding="utf-8")
    assert "@@ -867,6 +869,24 @@ struct moe_cache_pins {" in seed
    assert '+#include "llama.h"' in seed
    assert "+LLAMA_API bool llama_moe_cache_request_reseed(const char * path);" in seed
    assert "+LLAMA_API bool llama_moe_cache_request_reseed(const char * path) {" in seed
    windows_build = (ROOT / "scripts" / "ci" / "build-windows-cuda.cmd").read_text(encoding="utf-8")
    assert "setlocal" not in windows_build
    assert 'if /I "%~1"=="build" goto build' in windows_build
    assert "cmake configure failed" in windows_build
    assert "cmake --build failed" in windows_build
    apply_script = (ROOT / "scripts" / "apply_llama_patches.sh").read_text(encoding="utf-8")
    assert "UPSTREAM_REF" in apply_script
    assert "offset|fuzz|rejected" in apply_script
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.cmd text eol=crlf" in attrs
    workflow = (ROOT / ".github" / "workflows" / "build-patched-llama.yml").read_text(encoding="utf-8")
    assert 'throw "cmake configure failed with exit $LASTEXITCODE"' in workflow
    assert 'throw "cmake --build failed with exit $LASTEXITCODE"' in workflow
    assert "workflow_dispatch" in workflow
    assert "publish_release" in workflow
    assert "release_tag" in workflow
    assert "llama-patched-*" in workflow
    assert "tierwise-llama-" in workflow
    assert "llama-perplexity" in workflow
    linux_build = (ROOT / "scripts" / "ci" / "build-linux-cpu.sh").read_text(encoding="utf-8")
    assert "llama-perplexity" in linux_build
    assert "llama-perplexity" in windows_build
    assert "win-cuda-x64" in workflow
    assert "linux-x64" in workflow
    assert "SHA256SUMS.txt" in workflow
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "verify-llama-patches.sh" in ci


def test_windows_scripts_prefer_patched_llama_zip():
    setup = (ROOT / "scripts" / "windows" / "setup.ps1").read_text(encoding="ascii")
    update = (ROOT / "scripts" / "windows" / "update.ps1").read_text(encoding="ascii")
    helper = (ROOT / "scripts" / "windows" / "llama-bin.ps1").read_text(encoding="ascii")
    assert '$LlamaSource = "auto"' in setup
    assert '$LlamaSource = "auto"' in update
    assert "-LlamaSource" in setup
    assert "-LlamaSource" in update
    assert "tierwise-llama-*-win-cuda-x64.zip" in helper
    assert "no TierWiseAI patched Windows asset published yet" in helper
    assert "official ggml-org release" in helper
    assert "WPOpenClaw/TierWiseAI" in helper


def test_patches_apply_on_a_clean_pinned_tree():
    src = os.environ.get("TIERWISE_LLAMA_CPP")
    if not src:
        return
    tree = Path(src)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
    pin = upstream_fields()["commit"]
    assert head == pin
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=tree, text=True)
    assert dirty == ""
    script = ROOT / "scripts" / "apply_llama_patches.sh"
    subprocess.check_call(["sh", str(script), str(tree), "--check"])
