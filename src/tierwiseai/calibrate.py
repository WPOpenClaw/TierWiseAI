"""Optional short calibration. Measurements override published peaks.

Mock mode returns a fixture and does not time anything. Live RAM and NVMe
probes are real but small. Host-to-device copies are recorded only when
``nvbandwidth`` or ``rocm-bandwidth-test`` is on PATH and its output contains
a GB/s figure this parser recognizes. Otherwise that quantity is left unset.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

SCHEMA = "tierwiseai.calibration.v1"
_GBPS = re.compile(r"([\d.]+)\s*GB/s", re.IGNORECASE)


def mock_calibration(hardware: dict) -> dict:
    return {
        "schema": SCHEMA,
        "source": "mock",
        "mock": True,
        "measured": False,
        "fingerprint": hardware.get("fingerprint"),
        "ram_triad_gbps": 120.0,
        "host_to_device_gbps": {
            gpu["pci_id"]: 24.0 for gpu in hardware.get("gpus", []) if gpu.get("pci_id")
        },
        "nvme_read_gbps": 7.0,
        "hop_us": None,
        "notes": [
            "Mock calibration fixture, not a measurement. "
            "ram_triad_gbps replaces published DRAM peak times efficiency. "
            "host_to_device_gbps replaces the PCIe effective bandwidth used for "
            "the copy-versus-execute comparison and for the CPU-share suggestion. "
            "It does not replace VRAM bandwidth."
        ],
    }


def measure_ram_gbps(seconds: float = 2.0, buf_mib: int = 256) -> float:
    """STREAM-style triad. The return value is already an achieved GB/s."""
    import numpy as np

    n = max(1, buf_mib * (1024**2) // 8)
    a = np.ones(n, dtype=np.float64)
    b = np.ones(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    scalar = np.float64(1.1)
    start = time.perf_counter()
    iters = 0
    while True:
        c[:] = a + scalar * b
        iters += 1
        if time.perf_counter() - start >= seconds:
            break
    dt = max(time.perf_counter() - start, 1e-9)
    # Each triad reads a and b and writes c.
    return (iters * 3 * n * 8) / dt / 1e9


def measure_file_read_gbps(path: str | Path, mib: int = 64) -> tuple[float, str]:
    """Sequential read. Uses O_DIRECT when the platform accepts it."""
    src = Path(path)
    size = min(src.stat().st_size, mib * 1024 * 1024)
    if size <= 0:
        raise OSError(f"{src} is empty")
    def _read(direct: bool) -> tuple[int, float]:
        flags = os.O_RDONLY | (os.O_DIRECT if direct and hasattr(os, "O_DIRECT") else 0)
        fd = os.open(src, flags)
        try:
            start = time.perf_counter()
            remaining = size
            while remaining:
                # O_DIRECT wants aligned sizes. A misaligned Python buffer raises EINVAL.
                chunk = os.read(fd, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                remaining -= len(chunk)
            return size - remaining, max(time.perf_counter() - start, 1e-9)
        finally:
            os.close(fd)

    direct = False
    try:
        if hasattr(os, "O_DIRECT"):
            read, dt = _read(True)
            direct = True
        else:
            read, dt = _read(False)
    except OSError:
        read, dt = _read(False)
        direct = False
    return read / dt / 1e9, "o_direct" if direct else "buffered"


def probe_copy_tools() -> dict[str, str | None]:
    """Record tool output only. Parsing is deliberately narrow."""
    found = {}
    for tool in ("nvbandwidth", "rocm-bandwidth-test"):
        path = shutil.which(tool)
        found[tool] = path
    return found


def parse_gbps(text: str) -> float | None:
    values = [float(m.group(1)) for m in _GBPS.finditer(text)]
    if not values:
        return None
    return max(values)


def calibrate_live(
    hardware: dict,
    *,
    seconds: float = 3.0,
    nvme_file: str | None = None,
    run=None,
) -> dict:
    notes = [
        "Live calibration. VRAM bandwidth is not measured here; published VRAM peaks still apply."
    ]
    ram = None
    try:
        ram = measure_ram_gbps(seconds=min(seconds, 5.0), buf_mib=128)
    except Exception as exc:
        notes.append(f"RAM triad failed: {exc}")
    nvme = None
    if nvme_file:
        try:
            nvme, how = measure_file_read_gbps(nvme_file)
            notes.append(f"NVMe read used {how} I/O on {nvme_file}.")
        except OSError as exc:
            notes.append(f"NVMe read skipped: {exc}")
    else:
        notes.append("NVMe read skipped: pass --nvme-file to time a sequential read.")

    h2d: dict[str, float] = {}
    runner = run or _run
    tools = probe_copy_tools()
    if tools.get("nvbandwidth"):
        code, out, err = runner(["nvbandwidth", "-t", "host_to_device_memcpy_ce"])
        value = parse_gbps(out + "\n" + err)
        if code == 0 and value:
            for gpu in hardware.get("gpus", []):
                if gpu.get("vendor") == "nvidia" and gpu.get("pci_id"):
                    h2d[gpu["pci_id"]] = value
                    break
            notes.append(
                "nvbandwidth host_to_device figure was applied to the first NVIDIA GPU. "
                "Confirm the tool's own table before trusting it."
            )
        else:
            notes.append("nvbandwidth ran but no GB/s figure was parsed. Host-to-device was left unset.")
    else:
        notes.append("nvbandwidth is not on PATH. CUDA host-to-device bandwidth was not measured.")
    if not tools.get("rocm-bandwidth-test"):
        notes.append("rocm-bandwidth-test is not on PATH. ROCm copy bandwidth was not measured.")
    else:
        notes.append(
            "rocm-bandwidth-test is installed. This alpha does not pick a cell out of its matrix; "
            "ROCm copy bandwidth stays on the published PCIe estimate."
        )
    return {
        "schema": SCHEMA,
        "source": "live",
        "mock": False,
        "measured": ram is not None or nvme is not None or bool(h2d),
        "fingerprint": hardware.get("fingerprint"),
        "ram_triad_gbps": ram,
        "host_to_device_gbps": h2d,
        "nvme_read_gbps": nvme,
        "hop_us": None,
        "notes": notes,
    }


def _run(argv: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr
