"""Single-socket EPYC 7413 fixtures for the cost-model comparison.

The machine is one EPYC 7413 on an ASRock Rack ROMED8-2T: 8-channel
DDR4-3200, 256 GiB. Every GPU link is PCIe 4.0 because Milan is a Gen4 CPU.
The R9700 advertises Gen5; on this board it trains at Gen4.

``verified`` is false. These are not dmidecode reads.
"""

from __future__ import annotations

import json
from pathlib import Path

GIB = 1024**3
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

# ASRock Rack ROMED8-2T manual, section 1.2:
# https://download.asrock.com/Manual/ROMED8-2T.pdf
# Seven PCIe 4.0 x16 slots (PCIE1–PCIE7). PCIE2 shares lanes with M.2 /
# OCuLink / mini-SAS when the PE8_SEL / PE16_SEL jumpers say so.
# The manual does not publish how many double-width cards fit side by side.
BOARD_NOTE = (
    "ASRock Rack ROMED8-2T (manual, https://download.asrock.com/Manual/ROMED8-2T.pdf) "
    "has seven PCIe 4.0 x16 slots from the CPU. PCIE2 can drop to x8 or be disabled "
    "in favour of M.2 and OCuLink. EPYC exposes 128 lanes; ServeTheHome's review of "
    "this board counts 112 of them on those seven slots. The manual does not state "
    "dual-slot clearance, so a 7-card list is an electrical slot count, not a claim "
    "that seven double-width cards fit without risers."
)

CPU = {
    "model": "AMD EPYC 7413 24-Core Processor",
    "vendor_id": "AuthenticAMD",
    "sockets": 1,
    "numa_nodes": 1,
    "cores_per_socket": 24,
    "threads_per_core": 2,
    "cpus": 48,
    "avx2": True,
    "avx512": False,
    "amx": False,
}

RAM = {
    "total_bytes": 256 * GIB,
    "type": "DDR4",
    "speed_mts": 3200,
    "configured_speed_mts": 3200,
    "channels_populated": 8,
    "populated_dimms": 8,
    "sockets": 1,
    "verified": False,
    "source": "simulated",
    "memory_policy": "local",
}


def _gpu(name: str, device: str, pci: str, vendor: str, total: int, free: int | None = None) -> dict:
    return {
        "vendor": vendor,
        "name": name,
        "pci_id": pci,
        "vram_total_mib": total,
        "vram_free_mib": total if free is None else free,
        "llama_device": device,
        "pcie_gen_current": 4,
        "pcie_width_current": 16,
        "source": "simulated",
    }


def _r9700(index: int, pci: str) -> dict:
    return _gpu("AMD Radeon AI PRO R9700", f"ROCm{index}", pci, "amd", 32768)


def _4080() -> dict:
    # Same totals as the checked-in mock probe, so the current rig is comparable.
    return _gpu("NVIDIA GeForce RTX 4080 SUPER", "CUDA0", "0000:01:00.0", "nvidia", 16376, 16000)


def _3090(index: int, pci: str) -> dict:
    return _gpu("NVIDIA GeForce RTX 3090", f"CUDA{index}", pci, "nvidia", 24576, 24000)


def _machine(name: str, gpus: list[dict], note: str) -> dict:
    return {
        "schema": "tierwiseai.hardware.v1",
        "probe": "simulated",
        "mock": False,
        "simulated": True,
        "warnings": [],
        "gpus": gpus,
        "ram": dict(RAM),
        "cpu": dict(CPU),
        "nvme": [],
        "llama_devices": [
            {
                "name": gpu["llama_device"],
                "description": gpu["name"],
                "vram_total_mib": gpu["vram_total_mib"],
                "vram_free_mib": gpu["vram_free_mib"],
                "pci_id": gpu["pci_id"],
            }
            for gpu in gpus
        ],
        "notes": [
            note,
            BOARD_NOTE,
            "Cost-model fixture. Not a live probe. ram.verified is false.",
        ],
        "fixture": name,
    }


FIXTURES = {
    "current-4080-2xr9700": lambda: _machine(
        "current-4080-2xr9700",
        [_4080(), _r9700(0, "0000:41:00.0"), _r9700(1, "0000:c1:00.0")],
        "Current rig: RTX 4080 Super + 2x Radeon AI PRO R9700.",
    ),
    "planned-4080-4xr9700": lambda: _machine(
        "planned-4080-4xr9700",
        [
            _4080(),
            _r9700(0, "0000:41:00.0"),
            _r9700(1, "0000:61:00.0"),
            _r9700(2, "0000:81:00.0"),
            _r9700(3, "0000:a1:00.0"),
        ],
        "Planned: RTX 4080 Super + 4x Radeon AI PRO R9700.",
    ),
    "possible-4080-4xr9700-2x3090": lambda: _machine(
        "possible-4080-4xr9700-2x3090",
        [
            _4080(),
            _3090(1, "0000:21:00.0"),
            _3090(2, "0000:22:00.0"),
            _r9700(0, "0000:41:00.0"),
            _r9700(1, "0000:61:00.0"),
            _r9700(2, "0000:81:00.0"),
            _r9700(3, "0000:a1:00.0"),
        ],
        "Possible: RTX 4080 Super + 2x RTX 3090 + 4x Radeon AI PRO R9700.",
    ),
    "amd-only-4xr9700": lambda: _machine(
        "amd-only-4xr9700",
        [
            _r9700(0, "0000:41:00.0"),
            _r9700(1, "0000:61:00.0"),
            _r9700(2, "0000:81:00.0"),
            _r9700(3, "0000:a1:00.0"),
        ],
        "AMD only: 4x Radeon AI PRO R9700, no NVIDIA card.",
    ),
}


def load(name: str) -> dict:
    return FIXTURES[name]()


def write_fixtures(directory: Path | None = None) -> None:
    dest = directory or FIXTURE_DIR
    dest.mkdir(parents=True, exist_ok=True)
    for name in FIXTURES:
        (dest / f"{name}.json").write_text(json.dumps(load(name), indent=2) + "\n", encoding="utf-8")
