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
from pathlib import Path
from typing import Any, Callable

from tierwiseai.io_util import package_text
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
    _attach_llama(gpus, llama, warnings)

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
    total_bytes = snapshot.get("ram_total_bytes")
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
        "gpus": gpus,
        "ram": ram,
        "cpu": cpu,
        "nvme": nvme,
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


def probe_live(run: Callable[..., subprocess.CompletedProcess] | None = None) -> dict:
    runner = run or _run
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


def _attach_llama(gpus: list[dict], llama: list[dict], warnings: list[str]) -> None:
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
    else:
        warnings.append(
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
        proc = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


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
