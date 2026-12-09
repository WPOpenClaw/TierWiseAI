"""Published spec table and the matcher from a probe to those entries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tierwiseai.io_util import package_data
from tierwiseai.units import pcie_peak_gbps

SCHEMA = "tierwiseai.specs.v1"


def load_specs(path: str | Path | None = None) -> dict[str, Any]:
    src = Path(path) if path else package_data("specs.yaml")
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "version" not in data:
        raise ValueError(f"{src} is not a versioned spec table")
    return data


def _norm(text: str) -> str:
    out = []
    for ch in text.lower():
        out.append(ch if ch.isalnum() else " ")
    return " ".join("".join(out).split())


def match_gpu(gpu: dict, specs: dict) -> dict:
    name = _norm(gpu.get("name") or "")
    gfx = (gpu.get("gfx") or "").lower()
    mem_gb = None
    if gpu.get("vram_total_mib"):
        mem_gb = gpu["vram_total_mib"] / 1024.0
    for entry in specs.get("gpus", []):
        excluded = any(_norm(x) in name for x in entry.get("match_exclude", []))
        if excluded:
            continue
        name_hit = any(_norm(tok) in name and _norm(tok) != "" for tok in entry.get("match", []))
        gfx_hit = False
        if gfx and gfx in [g.lower() for g in entry.get("match_gfx", [])]:
            need = entry.get("gfx_requires_memory_gb_at_least")
            gfx_hit = need is None or (mem_gb is not None and mem_gb >= float(need))
        if name_hit or gfx_hit:
            return {
                "matched": True,
                "spec_id": entry["id"],
                "by": "name" if name_hit else "gfx+memory",
                "entry": entry,
            }
    return {
        "matched": False,
        "spec_id": None,
        "by": None,
        "entry": None,
        "warning": f"No spec-table entry for GPU {gpu.get('name')!r}.",
    }


# Used only when ram.memory_policy is "interleave". Remote Infinity Fabric
# bandwidth is lower than local DRAM. 0.60 is an estimate, not a measurement
# on the ROMED8-2T. AMD publishes 204.8 GB/s per EPYC 7413 socket, and a
# dual-socket STREAM peak of 409.6 GB/s requires threads on both sockets.
# https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7413.html
# https://orfeo-doc.areasciencepark.it/examples/STREAM/
REMOTE_NUMA_BANDWIDTH_FRACTION = 0.60


def _socket_count(ram: dict, cpu: dict | None) -> int:
    for source in (ram, cpu or {}):
        sockets = source.get("sockets") if source else None
        if sockets:
            return max(1, int(sockets))
    return 1


def _memory_entry(entry: dict, *, sockets: int, channels: int, policy: str) -> dict:
    """Bandwidth one llama.cpp process should use.

    AMD's per-socket figure is the local NUMA node. Linux first-touch keeps a
    single process on one node, so two sockets are not 2x. ``interleave`` adds
    each extra node at ``REMOTE_NUMA_BANDWIDTH_FRACTION`` of its peak.
    """
    local = float(entry["bandwidth_gbps"])
    out = dict(entry)
    out["aggregate_peak_gbps"] = local * max(1, sockets) if channels != entry.get("channels") or sockets > 1 else local
    if sockets > 1 and int(entry.get("channels") or 0) * sockets == channels:
        out["aggregate_peak_gbps"] = local * sockets
    if policy == "interleave" and sockets > 1:
        out["bandwidth_gbps"] = local * (1.0 + (sockets - 1) * REMOTE_NUMA_BANDWIDTH_FRACTION)
        out["bandwidth_scope"] = "interleave-estimate"
        out["estimate"] = True
    elif sockets > 1:
        out["bandwidth_gbps"] = local
        out["bandwidth_scope"] = "per-numa-node"
    else:
        out["bandwidth_scope"] = "per-numa-node" if sockets == 1 else "machine"
        out["aggregate_peak_gbps"] = local
    return out


def match_memory(ram: dict, specs: dict, cpu: dict | None = None) -> dict:
    if not ram or not ram.get("type") or not ram.get("speed_mts") or not ram.get("channels_populated"):
        return {
            "matched": False,
            "spec_id": None,
            "entry": None,
            "warning": "RAM type, speed, or channel count is unverified, so no published bandwidth was applied.",
        }
    sockets = _socket_count(ram, cpu)
    channels = int(ram["channels_populated"])
    policy = str(ram.get("memory_policy") or "local")
    per_socket = channels // sockets if sockets > 1 and channels % sockets == 0 else channels
    named = None
    for entry in specs.get("memory", []):
        if (
            entry["type"].upper() == str(ram["type"]).upper()
            and int(entry["speed_mts"]) == int(ram["speed_mts"])
            and int(entry["channels"]) == per_socket
        ):
            named = entry
            break
    if named is not None:
        shaped = _memory_entry(named, sockets=sockets, channels=channels, policy=policy)
        warning = None
        if sockets > 1:
            warning = (
                f"{sockets} sockets, {channels} channels. The planner uses "
                f"{shaped['bandwidth_gbps']:.1f} GB/s ({shaped['bandwidth_scope']}), "
                f"not the {shaped.get('aggregate_peak_gbps')} GB/s aggregate. "
                "One llama.cpp process does not span two NUMA nodes at full local bandwidth. "
                "AMD publishes per-socket bandwidth (EPYC 7413: 204.8 GB/s). "
                "The aggregate is that peak times the sockets, and only a STREAM run on both sockets reaches it."
            )
        return {"matched": True, "spec_id": named["id"], "entry": shaped, "warning": warning}
    computed_channels = per_socket if sockets > 1 else channels
    computed = computed_channels * ram["speed_mts"] * 8 / 1000.0
    entry = _memory_entry(
        {
            "id": "computed-dram",
            "bandwidth_gbps": computed,
            "channels": computed_channels,
            "formula": "channels * MT/s * 8 bytes",
            "estimate": sockets > 1 or policy == "interleave",
            "notes": "Computed from the probed DIMM configuration. Not a named table row.",
        },
        sockets=sockets,
        channels=channels,
        policy=policy,
    )
    return {
        "matched": False,
        "spec_id": None,
        "entry": entry,
        "warning": (
            "DRAM configuration is not a named table row; bandwidth is the computed per-socket peak."
            if sockets > 1
            else "DRAM configuration is not a named table row; bandwidth is the computed peak."
        ),
    }


def match_cpu(cpu: dict, specs: dict) -> dict:
    model = _norm(cpu.get("model") or "")
    for entry in specs.get("cpus", []):
        if any(_norm(tok) in model for tok in entry.get("match", [])):
            return {"matched": True, "spec_id": entry["id"], "entry": entry}
    return {"matched": False, "spec_id": None, "entry": None}


def effective_link_gbps(gpu: dict, entry: dict | None, specs: dict) -> dict:
    """Prefer the probed current link. Fall back to the card's advertised link."""
    eff = float(specs["efficiency"]["pcie"])
    gen = gpu.get("pcie_gen_current")
    lanes = gpu.get("pcie_width_current")
    source = "probed-link"
    if not gen or not lanes:
        if entry:
            gen = entry.get("pcie_gen")
            lanes = entry.get("pcie_lanes")
            source = "spec-advertised-link"
        else:
            return {
                "peak_gbps": None,
                "effective_gbps": None,
                "source": "unknown",
                "estimate": True,
            }
    peak = pcie_peak_gbps(int(gen), int(lanes))
    return {
        "gen": int(gen),
        "lanes": int(lanes),
        "peak_gbps": peak,
        "effective_gbps": peak * eff,
        "source": source,
        "efficiency": eff,
        "estimate": True,
        "note": "PCIe effective bandwidth is peak times the spec-table efficiency. It is an estimate until host-to-device calibration replaces it.",
    }


def match_hardware(hardware: dict, specs: dict | None = None) -> dict:
    specs = specs or load_specs()
    warnings: list[str] = []
    gpus = []
    for gpu in hardware.get("gpus", []):
        found = match_gpu(gpu, specs)
        if found.get("warning"):
            warnings.append(found["warning"])
        link = effective_link_gbps(gpu, found.get("entry"), specs)
        gpus.append(
            {
                "pci_id": gpu.get("pci_id"),
                "name": gpu.get("name"),
                "llama_device": gpu.get("llama_device"),
                "vendor": gpu.get("vendor"),
                "match": {k: v for k, v in found.items() if k != "entry"},
                "bandwidth_gbps": None if not found.get("entry") else found["entry"].get("bandwidth_gbps"),
                "link": link,
            }
        )
    ram = match_memory(hardware.get("ram") or {}, specs, hardware.get("cpu") or {})
    if ram.get("warning"):
        warnings.append(ram["warning"])
    cpu = match_cpu(hardware.get("cpu") or {}, specs)
    storage = specs.get("storage", [])
    return {
        "schema": SCHEMA,
        "spec_version": specs["version"],
        "spec_updated": specs.get("updated"),
        "efficiency": specs["efficiency"],
        "hop_us": specs["hop_us"],
        "hop_notes": specs["hop_notes"],
        "gpus": gpus,
        "ram": {k: v for k, v in ram.items() if k != "entry"}
        | {
            "bandwidth_gbps": None if not ram.get("entry") else ram["entry"].get("bandwidth_gbps"),
            "aggregate_peak_gbps": None if not ram.get("entry") else ram["entry"].get("aggregate_peak_gbps"),
            "bandwidth_scope": None if not ram.get("entry") else ram["entry"].get("bandwidth_scope"),
        },
        "ram_entry_id": None if not ram.get("entry") else ram["entry"].get("id"),
        "cpu": cpu,
        "storage_estimates": storage,
        "warnings": warnings,
        "estimate": True,
    }
