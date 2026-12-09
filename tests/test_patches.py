import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "patches" / "llama.cpp"


def test_pin_and_series_exist():
    pin = (PATCHES / "PIN").read_text(encoding="utf-8").strip()
    assert pin == "279ba5e94eafd82b0ef120dcfae8ba09af4ddc12"
    names = sorted(p.name for p in PATCHES.glob("*.patch"))
    assert names == [
        "0001-list-devices-pci-and-moe-cache-seed-flag.patch",
        "0002-fail-loud-on-gpu-host-or-gtt-fallback.patch",
        "0003-qwen3moe-hot-cold-expert-tensors.patch",
        "0004-moe-cache-seed-and-runtime-reseed.patch",
    ]


def test_patches_apply_on_a_clean_pinned_tree():
    src = os.environ.get("TIERWISE_LLAMA_CPP")
    if not src:
        return
    tree = Path(src)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
    pin = (PATCHES / "PIN").read_text(encoding="utf-8").strip()
    assert head == pin
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=tree, text=True)
    assert dirty == ""
    for patch in sorted(PATCHES.glob("*.patch")):
        subprocess.check_call(["git", "apply", "--check", str(patch)], cwd=tree)
