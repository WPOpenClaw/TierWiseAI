"""Hardware probe.

Live collection degrades when a tool is missing or dmidecode is not root.
``--mock`` replays packaged command output through the same parsers.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from tierwiseai.io_util import package_text
from tierwiseai.textio import decode_tool_output
from tierwiseai.units import GIB

SCHEMA = "tierwiseai.hardware.v1"

_LIST_DEV = re.compile(
    r"^\s*(\S+):\s*(.*?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)(?:\s+pci=(\S+))?\s*$"
)
_SPEED = re.compile(r"([\d.]+)\s*GT/s", re.IGNORECASE)
_CHANNEL = re.compile(r"CHANNEL\s+([A-Z0-9]+)", re.IGNORECASE)
_SIZE = re.compile(r"([\d.]+)\s*(GB|MB|TB)", re.IGNORECASE)

_GTPS_TO_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}


def normalize_pci(bdf: str | None) -> str | None:
    if not bdf:
        return None
    text = bdf.strip().lower()
    parts = text.split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def gen_from_speed(text: str | None) -> int | None:
    if not text:
        return None
    match = _SPEED.search(text)
    if not match:
        try:
            return int(text)
        except ValueError:
            return None
    gtps = float(match.group(1))
    for raw, gen in _GTPS_TO_GEN.items():
        if abs(raw - gtps) < 0.2:
            return gen
    return None


def parse_nvidia_smi_csv(text: str) -> list[dict]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    gpus = []
    for line in lines[1:]:
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 6:
            continue
        name, pci, total, free, gen, width = cols[:6]
        gpus.append(
            {
                "vendor": "nvidia",
                "name": name,
                "pci_id": normalize_pci(pci),
                "pci_id_raw": pci,
                "vram_total_mib": _mib(total),
                "vram_free_mib": _mib(free),
                "pcie_gen_current": _int_or_none(gen),
                "pcie_width_current": _int_or_none(width),
                "source": "nvidia-smi",
            }
        )
    return gpus


def parse_list_devices(text: str) -> list[dict]:
    found = []
    for line in text.splitlines():
        match = _LIST_DEV.match(line)
        if not match:
            continue
        pci = match.group(5)
        found.append(
            {
                "name": match.group(1),
                "description": match.group(2).strip(),
                "vram_total_mib": int(match.group(3)),
                "vram_free_mib": int(match.group(4)),
                "pci_id": None if pci in (None, "-", "") else normalize_pci(pci),
            }
        )
    return found


def parse_amd_smi_json(text: str) -> list[dict]:
    """Best-effort reader for ``amd-smi static --json``.

    ROCm revisions nest ASIC, bus, and VRAM under different keys. Each object
    in ``gpu_data`` (or the top-level list) is flattened so sibling fields meet.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        for key in ("gpu_data", "gpus", "gpu"):
            if isinstance(data.get(key), list):
                nodes = data[key]
                break
        else:
            nodes = [data]
    elif isinstance(data, list):
        nodes = data
    else:
        return []

    found: list[dict] = []
    for node in nodes:
        info: dict[str, Any] = {}

        def walk(item: Any) -> None:
            if isinstance(item, list):
                for child in item:
                    walk(child)
                return
            if not isinstance(item, dict):
                return
            if isinstance(item.get("market_name"), str):
                info["name"] = item["market_name"]
            if isinstance(item.get("target_graphics_version"), str):
                info["gfx"] = item["target_graphics_version"]
            if isinstance(item.get("bdf"), str):
                info["pci_id"] = normalize_pci(item["bdf"])
            for key, value in item.items():
                lkey = key.lower()
                if lkey in {"current_pcie_speed", "max_pcie_speed"} and isinstance(value, str):
                    field = "pcie_gen_current" if "current" in lkey else "pcie_gen_max"
                    info[field] = gen_from_speed(value)
                if lkey in {"current_pcie_width", "max_pcie_width"} and isinstance(value, int):
                    field = "pcie_width_current" if "current" in lkey else "pcie_width_max"
                    info[field] = value
            size = _vram_mb(item.get("size"))
            used = _vram_mb(item.get("used"))
            if size is not None and "vram" in "".join(item.keys()).lower() or _looks_like_vram(item):
                if size is not None:
                    info["vram_total_mib"] = size
                if used is not None:
                    info["vram_used_mib"] = used
            for value in item.values():
                if isinstance(value, (dict, list)):
                    walk(value)

        walk(node)
        if not (info.get("pci_id") and info.get("name") and info.get("vram_total_mib")):
            continue
        free = info["vram_total_mib"] - info.get("vram_used_mib", 0)
        record = {
            "vendor": "amd",
            "name": info["name"],
            "pci_id": info["pci_id"],
            "vram_total_mib": info["vram_total_mib"],
            "vram_free_mib": max(0, free),
            "gfx": info.get("gfx"),
            "pcie_gen_current": info.get("pcie_gen_current"),
            "pcie_width_current": info.get("pcie_width_current"),
            "pcie_gen_max": info.get("pcie_gen_max"),
            "pcie_width_max": info.get("pcie_width_max"),
            "source": "amd-smi",
        }
        if not any(g["pci_id"] == record["pci_id"] for g in found):
            found.append(record)
    return found


def parse_dmidecode_memory(text: str) -> dict:
    if not text or "Permission denied" in text and "Memory Device" not in text:
        return {
            "verified": False,
            "source": "dmidecode",
            "error": "dmidecode failed or is not permitted",
            "populated_dimms": 0,
            "channels_populated": None,
            "type": None,
            "speed_mts": None,
            "configured_speed_mts": None,
        }
    blocks = re.split(r"\n(?=Handle )", text)
    dimms = []
    for block in blocks:
        if "Memory Device" not in block:
            continue
        fields = _dmi_fields(block)
        size = fields.get("Size", "")
        if not size or "No Module Installed" in size or size.lower() == "unknown":
            continue
        nbytes = _dmi_size_bytes(size)
        if nbytes is None:
            continue
        bank = fields.get("Bank Locator", "")
        channel = None
        match = _CHANNEL.search(bank)
        if match:
            channel = match.group(1).upper()
        dimms.append(
            {
                "size_bytes": nbytes,
                "locator": fields.get("Locator"),
                "bank": bank,
                "channel": channel,
                "type": _clean_type(fields.get("Type")),
                "speed_mts": _mts(fields.get("Speed")),
                "configured_speed_mts": _mts(fields.get("Configured Memory Speed")),
                "rank": fields.get("Rank"),
            }
        )
    types = {d["type"] for d in dimms if d["type"]}
    speeds = {d["speed_mts"] for d in dimms if d["speed_mts"]}
    configured = {d["configured_speed_mts"] for d in dimms if d["configured_speed_mts"]}
    channels = {d["channel"] for d in dimms if d["channel"]}
    return {
        "verified": bool(dimms),
        "source": "dmidecode",
        "populated_dimms": len(dimms),
        "channels_populated": len(channels) if channels else None,
        "type": next(iter(types)) if len(types) == 1 else None,
        "speed_mts": next(iter(speeds)) if len(speeds) == 1 else None,
        "configured_speed_mts": next(iter(configured)) if len(configured) == 1 else None,
        "dimm_bytes_total": sum(d["size_bytes"] for d in dimms),
        "dimms": dimms,
        "error": None if dimms else "no populated DIMMs parsed",
    }


def parse_lscpu(text: str) -> dict:
    fields: dict[str, str] = {}
    flags = ""
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key == "Flags":
            flags = value
        else:
            fields[key] = value
    flag_set = set(flags.split())
    return {
        "model": fields.get("Model name"),
        "vendor_id": fields.get("Vendor ID"),
        "cpus": _int_or_none(fields.get("CPU(s)")),
        "threads_per_core": _int_or_none(fields.get("Thread(s) per core")),
        "cores_per_socket": _int_or_none(fields.get("Core(s) per socket")),
        "sockets": _int_or_none(fields.get("Socket(s)")),
        "numa_nodes": _int_or_none(fields.get("NUMA node(s)")),
        "avx2": "avx2" in flag_set,
        "avx512": any(f.startswith("avx512") for f in flag_set),
        "amx": any(f.startswith("amx") for f in flag_set),
        "flags_present": bool(flag_set),
    }


def parse_sysfs_pcie(files: dict[str, str]) -> dict[str, dict]:
    """Map normalized PCI id to current/max gen and width."""
    found: dict[str, dict] = {}
    for path, content in files.items():
        match = re.search(r"/sys/bus/pci/devices/([^/]+)/(current|max)_link_(speed|width)", path)
        if not match:
            continue
        pci = normalize_pci(match.group(1))
        if not pci:
            continue
        slot = found.setdefault(pci, {})
        kind, what = match.group(2), match.group(3)
        if what == "speed":
            slot[f"pcie_gen_{kind}"] = gen_from_speed(content.strip())
        else:
            slot[f"pcie_width_{kind}"] = _int_or_none(content.strip())
    return found


def parse_sysfs_gpus(files: dict[str, str]) -> list[dict]:
    """AMD/NVIDIA VRAM files under ``/sys/class/drm/cardN/device/``."""
    cards: dict[str, dict] = {}
    for path, content in files.items():
        match = re.search(r"/sys/class/drm/(card\d+)/device/([^/]+)$", path)
        if not match:
            continue
        card, leaf = match.group(1), match.group(2)
        info = cards.setdefault(card, {"card": card})
        if leaf == "vendor":
            info["vendor_id"] = content.strip().lower()
        elif leaf == "mem_info_vram_total":
            info["vram_total_bytes"] = _int_or_none(content)
        elif leaf == "mem_info_vram_used":
            info["vram_used_bytes"] = _int_or_none(content)
        elif leaf == "mem_info_gtt_used":
            info["gtt_used_bytes"] = _int_or_none(content)
        elif leaf in {"product_name", "product"}:
            info["name"] = content.strip()
    id_map = {}
    for path, content in files.items():
        if path.startswith("pci-id:"):
            id_map[path.split(":", 1)[1]] = normalize_pci(content)
    gpus = []
    for card, info in cards.items():
        if "vram_total_bytes" not in info and "gtt_used_bytes" not in info:
            continue
        vendor_id = info.get("vendor_id", "")
        if vendor_id in {"0x1002", "1002"}:
            vendor = "amd"
        elif vendor_id in {"0x10de", "10de"}:
            vendor = "nvidia"
        else:
            continue
        total_b = info.get("vram_total_bytes")
        used_b = int(info.get("vram_used_bytes") or 0)
        gpus.append(
            {
                "vendor": vendor,
                "name": info.get("name") or f"{vendor.upper()} {card}",
                "pci_id": id_map.get(card),
                "vram_total_mib": None if total_b is None else int(total_b) // (1024 * 1024),
                "vram_free_mib": None
                if total_b is None
                else max(0, (int(total_b) - used_b) // (1024 * 1024)),
                "gtt_used_bytes": info.get("gtt_used_bytes"),
                "source": "sysfs",
                "card": card,
            }
        )
    return gpus


def parse_nvme(entries: list[dict]) -> list[dict]:
    out = []
    for entry in entries:
        out.append(
            {
                "name": entry.get("name"),
                "model": entry.get("model"),
                "size_bytes": entry.get("size_bytes"),
                "link_speed": entry.get("link_speed"),
                "link_width": entry.get("link_width"),
                "pcie_gen": gen_from_speed(entry.get("link_speed")),
            }
        )
    return out


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    return []


def _drive_letter(value: Any) -> str:
    text = str(value or "").strip().upper()
    if len(text) == 1 and text.isalpha():
        return text + ":"
    if len(text) >= 2 and text[1] == ":":
        return text[:2]
    return text


def classify_disk_kind(disk: dict) -> str:
    """NVMe from StorageBusType 17 or the name NVMe. SSD alone is not NVMe.

    ``[int]$_.BusType`` throws in Windows PowerShell when the value's string
    form is ``NVMe`` rather than a number, and that used to abort disk
    collection. A string bus name is enough.
    """
    raw = disk.get("bus_type")
    number = None
    named = str(disk.get("bus_name") or disk.get("interface") or "").strip()
    if isinstance(raw, str) and not raw.strip().lstrip("-").isdigit():
        named = named or raw.strip()
    else:
        number = _int_or_none(raw)
    label = named.lower()
    text = " ".join(
        str(disk.get(key) or "")
        for key in ("friendly_name", "model", "media_type", "interface")
    ).lower()
    if number == 17 or label == "nvme" or "nvme" in label or "nvme" in text:
        return "nvme"
    if number == 11 or label == "sata" or "sata" in label or "ssd" in text or "solid" in text:
        return "sata-ssd"
    return "other"


def windows_disks_from_cim(payload: dict) -> list[dict]:
    """Join Get-PhysicalDisk bus type to Get-Partition drive letters.

    Physical-disk bus type wins over a partition row. Free space comes from
    Win32_LogicalDisk. A physical NVMe with no letter is still recorded, so
    a missing partition map does not erase the disk.
    """
    physical = _as_list(payload.get("physical") or payload.get("disks"))
    partitions = _as_list(payload.get("partitions") if "partitions" in payload else payload.get("volumes"))
    logical = _as_list(payload.get("logical"))
    by_number: dict[int, dict] = {}
    for disk in physical:
        number = _int_or_none(disk.get("disk_number"))
        if number is None:
            number = _int_or_none(disk.get("device_id")) if ":" not in str(disk.get("device_id") or "") else None
        if number is not None:
            by_number[number] = disk
    free_by_letter = {}
    for item in logical:
        letter = _drive_letter(item.get("device_id") or item.get("drive_letter"))
        if letter:
            free_by_letter[letter] = item
    disks: list[dict] = []
    seen_letters: set[str] = set()
    seen_numbers: set[int] = set()

    def _row(src: dict, *, letter: str, number: int | None) -> dict:
        kind = classify_disk_kind(src)
        extra = free_by_letter.get(letter) or {}
        size = _int_or_none(src.get("size_bytes"))
        if not size:
            size = _int_or_none(extra.get("size_bytes"))
        return {
            "name": letter or src.get("friendly_name") or src.get("model") or (None if number is None else f"disk{number}"),
            "model": src.get("friendly_name") or src.get("model") or letter or None,
            "kind": kind,
            "size_bytes": size,
            "free_bytes": _int_or_none(extra.get("free_bytes")),
            "disk_number": number,
            "bus_type": src.get("bus_type"),
            "bus_name": src.get("bus_name"),
            "source": "windows-cim",
        }

    for part in partitions:
        number = _int_or_none(part.get("disk_number"))
        phys = by_number.get(number) if number is not None else None
        src = dict(phys or {})
        for key, value in part.items():
            if value is not None and src.get(key) in (None, ""):
                src[key] = value
        if phys and classify_disk_kind(phys) == "nvme":
            src["bus_type"] = phys.get("bus_type")
            src["bus_name"] = phys.get("bus_name") or src.get("bus_name")
            if phys.get("friendly_name"):
                src["friendly_name"] = phys.get("friendly_name")
            if phys.get("media_type"):
                src["media_type"] = phys.get("media_type")
        letter = _drive_letter(part.get("device_id") or part.get("drive_letter"))
        disks.append(_row(src, letter=letter, number=number))
        if letter:
            seen_letters.add(letter)
        if number is not None:
            seen_numbers.add(number)
    for number, phys in by_number.items():
        if number in seen_numbers:
            continue
        letter = _drive_letter(phys.get("device_id") or phys.get("drive_letter"))
        if letter in seen_letters:
            continue
        disks.append(_row(phys, letter=letter, number=number))
        if letter:
            seen_letters.add(letter)
    for disk in physical:
        number = _int_or_none(disk.get("disk_number"))
        if number is not None:
            continue
        letter = _drive_letter(disk.get("device_id") or disk.get("drive_letter"))
        if letter and letter in seen_letters:
            continue
        disks.append(_row(disk, letter=letter, number=None))
        if letter:
            seen_letters.add(letter)
    for letter, item in free_by_letter.items():
        if letter in seen_letters:
            continue
        disks.append(
            {
                "name": letter,
                "model": letter,
                "kind": "other",
                "size_bytes": _int_or_none(item.get("size_bytes")),
                "free_bytes": _int_or_none(item.get("free_bytes")),
                "disk_number": None,
                "bus_type": None,
                "bus_name": None,
                "source": "windows-cim",
            }
        )
    return disks


def parse_windows_inventory(payload: dict) -> dict:
    """Turn a CIM/PowerShell snapshot into CPU, RAM, and disk records.

    ``payload`` is plain data so tests do not need Windows. BusType 17 is
    NVMe and 11 is SATA in ``MSFT_PhysicalDisk``. MediaType text is only a
    fallback. This does not read sysfs.
    """
    cpu_in = payload.get("cpu") or {}
    cpu = {
        "model": cpu_in.get("name") or cpu_in.get("model"),
        "vendor_id": cpu_in.get("manufacturer"),
        "sockets": _int_or_none(cpu_in.get("sockets")) or 1,
        "cores_per_socket": _int_or_none(cpu_in.get("cores")),
        "cpus": _int_or_none(cpu_in.get("logical")),
        "source": "windows-cim",
    }
    sticks = payload.get("memory") or []
    if isinstance(sticks, dict):
        sticks = [sticks]
    speeds = []
    total = 0
    mem_type = None
    type_names = {26: "DDR4", 34: "DDR5", 24: "DDR3"}
    for stick in sticks:
        cap = _int_or_none(stick.get("capacity_bytes"))
        if cap:
            total += cap
        speed = _int_or_none(stick.get("speed_mts"))
        if speed:
            speeds.append(speed)
        code = _int_or_none(stick.get("smbios_type"))
        if mem_type is None and code in type_names:
            mem_type = type_names[code]
    ram = {
        "total_bytes": total or _int_or_none((payload.get("computer") or {}).get("total_physical_bytes")),
        "type": mem_type,
        "speed_mts": min(speeds) if speeds else None,
        "configured_speed_mts": min(speeds) if speeds else None,
        "populated_dimms": len(sticks) or None,
        "channels_populated": None,
        "verified": bool(sticks),
        "source": "windows-cim",
    }
    disks = []
    raw_disks = payload.get("disks") or []
    if isinstance(raw_disks, dict):
        raw_disks = [raw_disks]
    for disk in raw_disks:
        kind = classify_disk_kind(disk)
        disks.append(
            {
                "name": disk.get("device_id") or disk.get("friendly_name") or disk.get("model"),
                "model": disk.get("friendly_name") or disk.get("model"),
                "kind": kind,
                "size_bytes": _int_or_none(disk.get("size_bytes")),
                "free_bytes": _int_or_none(disk.get("free_bytes")),
                "source": "windows-cim",
            }
        )
    return {"cpu": cpu, "ram": ram, "disks": disks, "nvme": [d for d in disks if d["kind"] == "nvme"]}


def merge_windows_volumes(volumes: list | dict | None, logical: list | dict | None) -> list[dict]:
    """Join drive letters to bus type, then attach free space from logical disks.

    A drive letter is not a bus. ``C:`` stays NVMe when the partition's disk
    reports BusType 17. Letters with no bus type stay ``other``.
    """
    if isinstance(volumes, dict):
        volumes = [volumes]
    if isinstance(logical, dict):
        logical = [logical]
    parsed = parse_windows_inventory({"disks": volumes or []})
    by_letter = {}
    for item in logical or []:
        letter = str(item.get("device_id") or "").upper()
        if letter:
            by_letter[letter] = item
    disks = []
    seen = set()
    for disk in parsed["disks"]:
        letter = str(disk.get("name") or "").upper()
        extra = by_letter.get(letter) or {}
        if extra.get("free_bytes") is not None:
            disk["free_bytes"] = _int_or_none(extra.get("free_bytes"))
        if not disk.get("size_bytes") and extra.get("size_bytes"):
            disk["size_bytes"] = _int_or_none(extra.get("size_bytes"))
        disks.append(disk)
        if letter:
            seen.add(letter)
    for letter, item in by_letter.items():
        if letter in seen:
            continue
        disks.append(
            {
                "name": letter,
                "model": letter,
                "kind": "other",
                "size_bytes": _int_or_none(item.get("size_bytes")),
                "free_bytes": _int_or_none(item.get("free_bytes")),
                "source": "windows-cim",
            }
        )
    return disks


def nvme_install_target(hardware: dict) -> dict | None:
    """Pick the NVMe disk with the most free space. That is the install drive."""
    candidates = [disk for disk in hardware.get("disks") or [] if disk.get("kind") == "nvme"]
    if not candidates:
        candidates = list(hardware.get("nvme") or [])
    if not candidates:
        return None
    return max(candidates, key=lambda disk: int(disk.get("free_bytes") or 0))


def laptop_3060_snapshot() -> dict:
    """Fixture for a Windows laptop: RTX 3060 Laptop GPU, 32 GiB RAM, NVMe E: and SATA C:.

    6 GiB is the assumed VRAM until ``nvidia-smi`` on the machine replaces it.
    571 GiB free on E: is the owner's stated free space, stored as GiB.
    """
    gib = 1024**3
    return {
        "platform": "windows",
        "nvidia_smi": (
            "name, pci.bus_id, memory.total [MiB], memory.free [MiB], pcie.link.gen.current, pcie.link.width.current\n"
            "NVIDIA GeForce RTX 3060 Laptop GPU, 00000000:01:00.0, 6144 MiB, 5800 MiB, 4, 16\n"
        ),
        "ram_total_bytes": 32 * gib,
        "windows_cpu": {
            "model": "Laptop CPU (fixture, not a live CIM read)",
            "sockets": 1,
            "cores": 8,
            "logical": 16,
        },
        "windows_ram": {
            "total_bytes": 32 * gib,
            "type": "DDR4",
            "speed_mts": 3200,
            "configured_speed_mts": 3200,
            "populated_dimms": 2,
            "channels_populated": None,
            "verified": False,
            "source": "fixture",
        },
        "windows_disks": [
            {
                "name": "E:",
                "model": "NVMe (owner-stated)",
                "kind": "nvme",
                "size_bytes": 1000 * gib,
                "free_bytes": 571 * gib,
                "source": "fixture",
            },
            {
                "name": "C:",
                "model": "SATA SSD (owner-stated)",
                "kind": "sata-ssd",
                "size_bytes": 500 * gib,
                "free_bytes": 80 * gib,
                "source": "fixture",
            },
        ],
        "list_devices": "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB, 5800 MiB free)\n",
        "notes": [
            "Windows laptop fixture. VRAM is an assumption of 6144 MiB until nvidia-smi runs. "
            "Stock llama.cpp builds do not print pci=."
        ],
    }


def assemble(snapshot: dict, *, mock: bool) -> dict:
    warnings: list[str] = []
    gpus: list[dict] = []
    if snapshot.get("nvidia_smi"):
        gpus.extend(parse_nvidia_smi_csv(snapshot["nvidia_smi"]))
    elif snapshot.get("nvidia_smi_error"):
        warnings.append(f"nvidia-smi unavailable: {snapshot['nvidia_smi_error']}")
    if snapshot.get("amd_smi_json"):
        for gpu in parse_amd_smi_json(snapshot["amd_smi_json"]):
            if not any(g.get("pci_id") == gpu["pci_id"] for g in gpus):
                gpus.append(gpu)
    elif snapshot.get("amd_smi_error"):
        warnings.append(f"amd-smi unavailable: {snapshot['amd_smi_error']}")

    sysfs = snapshot.get("sysfs") or {}
    for gpu in parse_sysfs_gpus(sysfs):
        if gpu.get("pci_id") and any(g.get("pci_id") == gpu["pci_id"] for g in gpus):
            for existing in gpus:
                if existing.get("pci_id") != gpu["pci_id"]:
                    continue
                if gpu.get("gtt_used_bytes") is not None:
                    existing["gtt_used_bytes"] = gpu["gtt_used_bytes"]
                if existing.get("vram_total_mib") is None and gpu.get("vram_total_mib") is not None:
                    existing["vram_total_mib"] = gpu["vram_total_mib"]
                    existing["vram_free_mib"] = gpu["vram_free_mib"]
            continue
        if gpu.get("vram_total_mib") is None:
            continue
        gpus.append(gpu)
    pcie = parse_sysfs_pcie(sysfs)
    for gpu in gpus:
        extra = pcie.get(gpu.get("pci_id") or "")
        if not extra:
            continue
        for key, value in extra.items():
            if value is not None and gpu.get(key) is None:
                gpu[key] = value

    llama = parse_list_devices(snapshot.get("list_devices") or "")
    if snapshot.get("list_devices_error"):
        warnings.append(f"llama-server --list-devices unavailable: {snapshot['list_devices_error']}")
    info: list[str] = []
    _attach_llama(gpus, llama, warnings, info)

    total_bytes = snapshot.get("ram_total_bytes")
    disks: list[dict] = []
    if snapshot.get("platform") == "windows":
        cpu = dict(snapshot.get("windows_cpu") or {})
        cpu.setdefault("source", "windows-cim")
        ram = dict(snapshot.get("windows_ram") or {})
        ram["total_bytes"] = total_bytes if total_bytes is not None else ram.get("total_bytes")
        ram.setdefault("source", "windows-cim")
        ram.setdefault("verified", False)
        disks = list(snapshot.get("windows_disks") or [])
        nvme = [disk for disk in disks if disk.get("kind") == "nvme"]
        if not cpu.get("model"):
            warnings.append("Windows CIM did not report a CPU model")
        for err in snapshot.get("windows_cim_errors") or []:
            warnings.append(f"Windows disk query: {err}")
        if not nvme:
            warnings.append("no NVMe device recorded")
    else:
        ram_dmi = parse_dmidecode_memory(snapshot.get("dmidecode") or "")
        if snapshot.get("dmidecode_error") and not ram_dmi.get("verified"):
            ram_dmi["error"] = snapshot["dmidecode_error"]
            ram_dmi["verified"] = False
            warnings.append(
                "dmidecode did not return DIMM data. RAM type and channel count are unverified. "
                "Re-run as root to fill them in."
            )
        elif not ram_dmi.get("verified"):
            warnings.append(ram_dmi.get("error") or "RAM SPD data is unverified")
        ram = {
            "total_bytes": total_bytes if total_bytes is not None else ram_dmi.get("dimm_bytes_total"),
            "type": ram_dmi.get("type"),
            "speed_mts": ram_dmi.get("configured_speed_mts") or ram_dmi.get("speed_mts"),
            "rated_speed_mts": ram_dmi.get("speed_mts"),
            "configured_speed_mts": ram_dmi.get("configured_speed_mts"),
            "populated_dimms": ram_dmi.get("populated_dimms"),
            "channels_populated": ram_dmi.get("channels_populated"),
            "verified": bool(ram_dmi.get("verified")),
            "source": ram_dmi.get("source"),
        }
        cpu = parse_lscpu(snapshot.get("lscpu") or "")
        if not cpu.get("model"):
            warnings.append("lscpu did not report a CPU model")
        nvme = parse_nvme(snapshot.get("nvme") or [])
        if not nvme:
            warnings.append("no NVMe device recorded")

    hardware = {
        "schema": SCHEMA,
        "probe": "mock" if mock else "live",
        "mock": mock,
        "warnings": warnings,
        "info": info,
        "gpus": gpus,
        "ram": ram,
        "cpu": cpu,
        "nvme": nvme,
        "disks": disks,
        "llama_devices": llama,
        "notes": [
            "Patched llama-server --list-devices appends pci=<bus id>. "
            "That id is joined to nvidia-smi, amd-smi, or sysfs. "
            "Lines without pci= still fall back to vendor enumeration order."
        ],
    }
    hardware["fingerprint"] = fingerprint(hardware)
    return hardware


def fingerprint(hardware: dict) -> str:
    key = {
        "gpus": [
            (g.get("pci_id"), g.get("name"), g.get("vram_total_mib"))
            for g in hardware.get("gpus", [])
        ],
        "cpu": (hardware.get("cpu") or {}).get("model"),
        "ram": (hardware.get("ram") or {}).get("total_bytes"),
        "ram_type": (hardware.get("ram") or {}).get("type"),
        "channels": (hardware.get("ram") or {}).get("channels_populated"),
        "nvme": [(n.get("name"), n.get("size_bytes")) for n in hardware.get("nvme", [])],
    }
    raw = json.dumps(key, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def mock_snapshot() -> dict:
    return {
        "nvidia_smi": package_text("mock_nvidia_smi.csv"),
        "amd_smi_json": package_text("mock_amd_smi.json"),
        "list_devices": package_text("mock_list_devices.txt"),
        "dmidecode": package_text("mock_dmidecode.txt"),
        "lscpu": package_text("mock_lscpu.txt"),
        "ram_total_bytes": 8 * 32 * GIB,
        "sysfs": _mock_sysfs(),
        "nvme": [
            {
                "name": "nvme0n1",
                "model": "Mock NVMe (fixture)",
                "size_bytes": 2 * 1000**4,
                "link_speed": "16.0 GT/s",
                "link_width": 4,
            },
            {
                "name": "nvme1n1",
                "model": "Mock NVMe (fixture)",
                "size_bytes": 2 * 1000**4,
                "link_speed": "16.0 GT/s",
                "link_width": 4,
            },
        ],
    }


def probe_mock() -> dict:
    hardware = assemble(mock_snapshot(), mock=True)
    hardware["warnings"].insert(
        0,
        "Mock fixture of the Phase 1 target machine (RTX 4080 Super, 2x R9700, "
        "EPYC 7413, 8x DDR4-3200, two NVMe). Not a live probe.",
    )
    return hardware


def _nvidia_smi_bin() -> str | None:
    candidates = [
        shutil.which("nvidia-smi"),
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return shutil.which("nvidia-smi")


def _windows_live_snapshot(runner: Callable[..., tuple[int, str, str]]) -> dict:
    """Collect a Windows laptop without sysfs, dmidecode, or lscpu."""
    snap: dict[str, Any] = {
        "platform": "windows",
        "ram_total_bytes": _ram_bytes(),
        "sysfs": {},
        "nvme": [],
    }
    smi = _nvidia_smi_bin()
    if smi is None:
        snap["nvidia_smi_error"] = (
            "nvidia-smi was not found. Install the NVIDIA driver, then open a new "
            "PowerShell window. TierWiseAI does not install the driver."
        )
    else:
        code, out, err = runner(
            [
                smi,
                "--query-gpu=name,pci.bus_id,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv",
            ]
        )
        if code == 0 and out.strip():
            snap["nvidia_smi"] = out
        else:
            snap["nvidia_smi_error"] = err or "nvidia-smi failed"
    script = r"""
$ErrorActionPreference = 'Continue'
try {
  $utf8 = New-Object System.Text.UTF8Encoding $false
  [Console]::OutputEncoding = $utf8
  $OutputEncoding = $utf8
} catch {}
function Convert-Bus($value) {
  $name = ''
  if ($null -ne $value) { $name = [string]$value }
  $num = $null
  if ($name -match '^\d+$') { $num = [int]$name }
  else { try { $num = [int]$value } catch { $num = $null } }
  [pscustomobject]@{ bus_type = $num; bus_name = $name }
}
$errors = @()
$cpu = $null
$mem = @()
$cs = $null
try { $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 } catch { $errors += ('Win32_Processor: ' + $_.Exception.Message) }
try {
  $mem = @(Get-CimInstance Win32_PhysicalMemory | ForEach-Object {
    [pscustomobject]@{ capacity_bytes = [int64]$_.Capacity; speed_mts = $_.Speed; smbios_type = $_.SMBIOSMemoryType }
  })
} catch { $errors += ('Win32_PhysicalMemory: ' + $_.Exception.Message) }
try { $cs = Get-CimInstance Win32_ComputerSystem } catch { $errors += ('Win32_ComputerSystem: ' + $_.Exception.Message) }
$physical = @()
try {
  $disks = @(Get-Disk -ErrorAction Stop)
  foreach ($disk in $disks) {
    $pd = $null
    try { $pd = $disk | Get-PhysicalDisk -ErrorAction Stop | Select-Object -First 1 } catch {}
    $busValue = $disk.BusType
    $media = [string]$disk.MediaType
    $friendly = [string]$disk.FriendlyName
    if ($pd) {
      if ($null -ne $pd.BusType) { $busValue = $pd.BusType }
      if ($pd.FriendlyName) { $friendly = [string]$pd.FriendlyName }
      if ($pd.MediaType) { $media = [string]$pd.MediaType }
    }
    $bus = Convert-Bus $busValue
    $physical += [pscustomobject]@{
      disk_number = [int]$disk.Number
      friendly_name = $friendly
      media_type = $media
      bus_type = $bus.bus_type
      bus_name = $bus.bus_name
      size_bytes = [int64]$disk.Size
    }
  }
} catch { $errors += ('Get-Disk: ' + $_.Exception.Message) }
if (-not $physical) {
  try {
    foreach ($pd in @(Get-PhysicalDisk -ErrorAction Stop)) {
      $bus = Convert-Bus $pd.BusType
      $num = $null
      try { $num = [int]$pd.DeviceId } catch { $num = $null }
      $physical += [pscustomobject]@{
        disk_number = $num
        friendly_name = [string]$pd.FriendlyName
        media_type = [string]$pd.MediaType
        bus_type = $bus.bus_type
        bus_name = $bus.bus_name
        size_bytes = [int64]$pd.Size
      }
    }
  } catch { $errors += ('Get-PhysicalDisk: ' + $_.Exception.Message) }
}
$partitions = @()
try {
  foreach ($part in @(Get-Partition -ErrorAction Stop)) {
    $letter = $part.DriveLetter
    if (-not $letter -or $letter -eq 0) { continue }
    $partitions += [pscustomobject]@{
      disk_number = [int]$part.DiskNumber
      device_id = ('{0}:' -f $letter)
      size_bytes = [int64]$part.Size
    }
  }
} catch { $errors += ('Get-Partition: ' + $_.Exception.Message) }
if (-not $partitions) {
  try {
    foreach ($link in @(Get-CimInstance Win32_LogicalDiskToPartition -ErrorAction Stop)) {
      $ant = [string]$link.Antecedent
      $dep = [string]$link.Dependent
      $diskNum = $null
      $letter = $null
      if ($ant -match 'Disk #(\d+)') { $diskNum = [int]$Matches[1] }
      if ($dep -match 'DeviceID=.([A-Z]):') { $letter = $Matches[1] + ':' }
      if ($null -ne $diskNum -and $letter) {
        $partitions += [pscustomobject]@{ disk_number = $diskNum; device_id = $letter; size_bytes = $null }
      }
    }
  } catch { $errors += ('Win32_LogicalDiskToPartition: ' + $_.Exception.Message) }
}
$logical = @()
try {
  $logical = @(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object {
    [pscustomobject]@{ device_id = $_.DeviceID; free_bytes = [int64]$_.FreeSpace; size_bytes = [int64]$_.Size }
  })
} catch { $errors += ('Win32_LogicalDisk: ' + $_.Exception.Message) }
$cpuName = $null; $cpuVendor = $null; $cpuCores = $null; $cpuLogical = $null
if ($cpu) {
  $cpuName = $cpu.Name; $cpuVendor = $cpu.Manufacturer; $cpuCores = $cpu.NumberOfCores; $cpuLogical = $cpu.NumberOfLogicalProcessors
}
$sockets = $null; $ramBytes = $null
if ($cs) { $sockets = $cs.NumberOfProcessors; $ramBytes = [int64]$cs.TotalPhysicalMemory }
[pscustomobject]@{
  cpu = [pscustomobject]@{ name = $cpuName; manufacturer = $cpuVendor; cores = $cpuCores; logical = $cpuLogical; sockets = $sockets }
  memory = $mem
  computer = [pscustomobject]@{ total_physical_bytes = $ramBytes }
  physical = $physical
  partitions = $partitions
  logical = $logical
  errors = $errors
} | ConvertTo-Json -Depth 6 -Compress
"""
    code, out, err = runner(["powershell", "-NoProfile", "-Command", script])
    start = out.find("{")
    end = out.rfind("}")
    if code == 0 and start >= 0 and end > start:
        try:
            payload = json.loads(out[start : end + 1])
        except json.JSONDecodeError:
            payload = None
        if payload is None:
            snap["windows_cpu"] = {"model": None, "source": "windows-cim"}
            snap["windows_ram"] = {"source": "windows-cim", "verified": False}
            snap["windows_disks"] = []
            snap["windows_cim_errors"] = ["PowerShell inventory was not JSON"]
        else:
            parsed = parse_windows_inventory(payload)
            snap["windows_cpu"] = parsed["cpu"]
            snap["windows_ram"] = parsed["ram"]
            snap["windows_disks"] = windows_disks_from_cim(payload)
            errors = payload.get("errors") or []
            if isinstance(errors, str):
                errors = [errors]
            snap["windows_cim_errors"] = [str(item) for item in errors if item]
            if parsed["ram"].get("total_bytes"):
                snap["ram_total_bytes"] = parsed["ram"]["total_bytes"]
    else:
        snap["windows_cpu"] = {"model": None, "source": "windows-cim"}
        snap["windows_ram"] = {"source": "windows-cim", "verified": False}
        snap["windows_disks"] = []
    llama = shutil.which("llama-server")
    if llama:
        code, out, err = runner([llama, "--list-devices"])
        if code == 0:
            snap["list_devices"] = out
        else:
            snap["list_devices_error"] = err or "llama-server --list-devices failed"
    else:
        snap["list_devices_error"] = "llama-server not on PATH"
    return snap


def probe_laptop_3060() -> dict:
    """Assemble the Windows laptop fixture. Not a live probe."""
    hardware = assemble(laptop_3060_snapshot(), mock=True)
    hardware["probe"] = "fixture-windows-laptop"
    return hardware


def probe_live(run: Callable[..., subprocess.CompletedProcess] | None = None) -> dict:
    runner = run or _run
    if sys.platform == "win32":
        return assemble(_windows_live_snapshot(runner), mock=False)
    snap: dict[str, Any] = {
        "ram_total_bytes": _ram_bytes(),
        "sysfs": _read_sysfs(),
        "nvme": _read_nvme(),
    }
    code, out, err = runner(
        [
            "nvidia-smi",
            "--query-gpu=name,pci.bus_id,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv",
        ]
    )
    if code == 0:
        snap["nvidia_smi"] = out
    else:
        text = _try_pynvml()
        if text:
            snap["nvidia_smi"] = text
        else:
            snap["nvidia_smi_error"] = err or "nvidia-smi failed"

    if shutil.which("amd-smi"):
        code, out, err = runner(["amd-smi", "static", "--json"])
        if code == 0 and out.strip().startswith(("{", "[")):
            snap["amd_smi_json"] = out
        else:
            code2, out2, err2 = runner(["amd-smi", "static", "--asic", "--vram", "--bus"])
            if code2 == 0 and out2.strip().startswith(("{", "[")):
                snap["amd_smi_json"] = out2
            else:
                snap["amd_smi_error"] = err2 or err or "amd-smi failed"
    else:
        snap["amd_smi_error"] = "amd-smi not on PATH; using sysfs if present"

    llama = shutil.which("llama-server")
    if llama:
        code, out, err = runner([llama, "--list-devices"])
        if code == 0:
            snap["list_devices"] = out
        else:
            snap["list_devices_error"] = err or "llama-server --list-devices failed"
    else:
        snap["list_devices_error"] = "llama-server not on PATH"

    code, out, err = runner(["dmidecode", "-t", "memory"])
    if code == 0:
        snap["dmidecode"] = out
    else:
        snap["dmidecode_error"] = err or "dmidecode failed"

    code, out, err = runner(["lscpu"])
    snap["lscpu"] = out if code == 0 else ""
    return assemble(snap, mock=False)


def _attach_llama(gpus: list[dict], llama: list[dict], warnings: list[str], info: list[str] | None = None) -> None:
    if info is None:
        info = []
    by_pci = {g.get("pci_id"): g for g in gpus if g.get("pci_id")}
    paired = 0
    for dev in llama:
        pci = dev.get("pci_id")
        gpu = by_pci.get(pci) if pci else None
        if gpu is None or gpu.get("llama_device"):
            continue
        gpu["llama_device"] = dev["name"]
        gpu["llama_device_source"] = "list-devices-pci"
        gpu["llama_description"] = dev["description"]
        paired += 1
    if paired:
        warnings.append(
            f"Paired {paired} llama.cpp device name(s) by PCI id from --list-devices."
        )
    if not llama:
        ni = ai = 0
        for gpu in gpus:
            if gpu.get("vendor") == "nvidia":
                gpu["llama_device"] = f"CUDA{ni}"
                ni += 1
            elif gpu.get("vendor") == "amd":
                gpu["llama_device"] = f"ROCm{ai}"
                ai += 1
            else:
                gpu["llama_device"] = None
            gpu["llama_device_source"] = "synthesized"
        if gpus:
            warnings.append(
                "llama-server --list-devices output was absent. "
                "CUDA*/ROCm* names are synthesized in vendor order and must be checked on the machine."
            )
        return
    claimed = {g.get("llama_device") for g in gpus if g.get("llama_device")}
    nvidia = [g for g in gpus if g.get("vendor") == "nvidia" and not g.get("llama_device")]
    amd = [g for g in gpus if g.get("vendor") == "amd" and not g.get("llama_device")]
    cuda = [d for d in llama if d["name"].startswith("CUDA") and d["name"] not in claimed]
    rocm = [d for d in llama if (d["name"].startswith("ROCm") or d["name"].startswith("HIP")) and d["name"] not in claimed]
    vulkan = [d for d in llama if d["name"].startswith("Vulkan") and d["name"] not in claimed]
    if not rocm and vulkan:
        rocm = vulkan
    for gpu, dev in zip(nvidia, cuda):
        gpu["llama_device"] = dev["name"]
        gpu["llama_device_source"] = "list-devices-order"
        gpu["llama_description"] = dev["description"]
        if gpu.get("vram_free_mib") is None:
            gpu["vram_free_mib"] = dev["vram_free_mib"]
    for gpu, dev in zip(amd, rocm):
        gpu["llama_device"] = dev["name"]
        gpu["llama_device_source"] = "list-devices-order"
        gpu["llama_description"] = dev["description"]
        if gpu.get("vram_free_mib") is None:
            gpu["vram_free_mib"] = dev["vram_free_mib"]
    if len(cuda) != len(nvidia) or len(rocm) != len(amd):
        warnings.append(
            "GPU count from vendor tools does not match llama-server --list-devices. "
            "Pairing is by vendor order and may be wrong."
        )
    elif len(nvidia) > 1 or len(amd) > 1:
        info.append(
            "llama.cpp device names were paired with GPUs in vendor enumeration order. "
            "--list-devices does not print PCI ids."
        )


def _mock_sysfs() -> dict[str, str]:
    files = {}
    links = {
        "0000:01:00.0": ("16.0 GT/s", "16", "16.0 GT/s", "16"),
        "0000:41:00.0": ("16.0 GT/s", "16", "32.0 GT/s", "16"),
        "0000:c1:00.0": ("16.0 GT/s", "16", "32.0 GT/s", "16"),
    }
    for pci, (cur_s, cur_w, max_s, max_w) in links.items():
        base = f"/sys/bus/pci/devices/{pci}"
        files[f"{base}/current_link_speed"] = cur_s
        files[f"{base}/current_link_width"] = cur_w
        files[f"{base}/max_link_speed"] = max_s
        files[f"{base}/max_link_width"] = max_w
    for card, pci in (("card1", "0000:41:00.0"), ("card2", "0000:c1:00.0")):
        base = f"/sys/class/drm/{card}/device"
        files[f"{base}/vendor"] = "0x1002"
        files[f"{base}/mem_info_gtt_used"] = "0"
        files[f"pci-id:{card}"] = pci
    return files


def _run(argv: list[str]) -> tuple[int, str, str]:
    if shutil.which(argv[0]) is None and not Path(argv[0]).exists():
        return 127, "", f"{argv[0]} not found"
    try:
        proc = subprocess.run(argv, check=False, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return proc.returncode, decode_tool_output(proc.stdout), decode_tool_output(proc.stderr)


def _ram_bytes() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().total)


def _try_pynvml() -> str | None:
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The pynvml package is deprecated")
            import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        rows = [
            "name, pci.bus_id, memory.total [MiB], memory.free [MiB], pcie.link.gen.current, pcie.link.width.current"
        ]
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            pci = pynvml.nvmlDeviceGetPciInfo(handle).busId
            if isinstance(pci, bytes):
                pci = pci.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                gen = pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle)
                width = pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle)
            except Exception:
                gen, width = "", ""
            total = int(mem.total) // (1024 * 1024)
            free = int(mem.free) // (1024 * 1024)
            rows.append(f"{name}, {pci}, {total} MiB, {free} MiB, {gen}, {width}")
        return "\n".join(rows) + "\n"
    except Exception:
        return None


def _read_sysfs() -> dict[str, str]:
    files: dict[str, str] = {}
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card[0-9]*")):
            dev = card / "device"
            if not dev.exists():
                continue
            for leaf in (
                "vendor",
                "device",
                "mem_info_vram_total",
                "mem_info_vram_used",
                "mem_info_gtt_used",
                "product_name",
            ):
                path = dev / leaf
                try:
                    files[str(path)] = path.read_text().strip()
                except OSError:
                    continue
            try:
                files[f"pci-id:{card.name}"] = dev.resolve().name
            except OSError:
                pass
    pci_root = Path("/sys/bus/pci/devices")
    if pci_root.is_dir():
        for dev in pci_root.iterdir():
            for leaf in (
                "current_link_speed",
                "current_link_width",
                "max_link_speed",
                "max_link_width",
            ):
                path = dev / leaf
                try:
                    files[str(path)] = path.read_text().strip()
                except OSError:
                    continue
    return files


def _read_nvme() -> list[dict]:
    root = Path("/sys/class/nvme")
    if not root.is_dir():
        return []
    found = []
    for ctrl in sorted(root.glob("nvme[0-9]*")):
        try:
            pci = (ctrl / "device").resolve()
            speed = (pci / "current_link_speed").read_text().strip()
            width = int((pci / "current_link_width").read_text().strip())
        except (OSError, ValueError):
            speed, width = None, None
        size = None
        model = None
        for ns in Path("/sys/class/block").glob(ctrl.name + "n*"):
            try:
                blocks = int((ns / "size").read_text().strip())
                size = blocks * 512
            except (OSError, ValueError):
                continue
            try:
                model = (ns / "device/model").read_text().strip()
            except OSError:
                model = None
            found.append(
                {
                    "name": ns.name,
                    "model": model,
                    "size_bytes": size,
                    "link_speed": speed,
                    "link_width": width,
                }
            )
            break
    return found


def _mib(text: str) -> int | None:
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def _int_or_none(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        return int(str(text).strip(), 0)
    except ValueError:
        return None


def _dmi_fields(block: str) -> dict[str, str]:
    fields = {}
    for line in block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def _dmi_size_bytes(size: str) -> int | None:
    match = _SIZE.search(size)
    if not match:
        return None
    number = float(match.group(1))
    unit = match.group(2).upper()
    scale = {"MB": 1024**2, "GB": 1024**3, "TB": 1024**4}[unit]
    return int(number * scale)


def _mts(text: str | None) -> int | None:
    if not text or text.lower() == "unknown":
        return None
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def _clean_type(text: str | None) -> str | None:
    if not text or text.lower() == "unknown":
        return None
    return text.split()[0].upper() if text.upper().startswith("DDR") else text


def _looks_like_vram(node: dict) -> bool:
    keys = {k.lower() for k in node}
    return "size" in keys or "type" in keys and "bit_width" in keys or "vram" in keys


def _vram_mb(value: Any) -> int | None:
    if isinstance(value, dict) and "value" in value:
        return int(value["value"])
    if isinstance(value, (int, float)):
        return int(value)
    return None
