"""Byte and bandwidth units.

Vendor memory bandwidth is advertised in decimal GB/s (1e9 bytes per second).
VRAM sizes reported by nvidia-smi and llama.cpp are MiB (1024**2 bytes).
"""

from __future__ import annotations

MIB = 1024 * 1024
GIB = 1024 * MIB

# PCIe generation -> raw GT/s per lane.
PCIE_GTPS = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0}


def pcie_peak_gbps(gen: int, lanes: int) -> float:
    """One-direction PCIe payload peak: GT/s * lanes * 128/130 / 8."""
    gtps = PCIE_GTPS[gen]
    return gtps * lanes * (128.0 / 130.0) / 8.0


def margin_mib(total_mib: int, floor_mib: int, percent: int) -> int:
    """Safety margin: the larger of a fixed floor and ``percent`` of total."""
    return max(int(floor_mib), (int(total_mib) * int(percent)) // 100)
