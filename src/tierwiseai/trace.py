"""Reader and writer for llama.cpp ``LLAMA_MOE_CACHE_TRACE`` files.

The on-disk format is little-endian ``MCT1``, as written by
``write_trace_header`` / ``write_trace`` in ``src/llama-moe-cache.cpp`` and
parsed by ``scripts/moe-cache-tune.py``. Checked against llama.cpp
``279ba5e94eafd82b0ef120dcfae8ba09af4ddc12``.

The trace records slot lookups only for layers whose experts are in the MoE
cache (host-resident experts, cache enabled). It does not observe experts
that were placed entirely on a GPU with ``-ot``.
"""

from __future__ import annotations

import struct
from pathlib import Path


class TraceError(ValueError):
    pass


def write_trace(
    path: str | Path,
    n_layer: int,
    n_expert_used: int,
    groups: list[dict],
    records: list[tuple[int, int, tuple[int, ...] | list[int]]],
) -> None:
    """Write a minimal MCT1 file. ``groups`` follow the llama.cpp header layout.

    Each group dict needs: device, n_expert, layers, split, split_sum,
    host_bytes, dev_host_bytes, alignment, nb2 (list of per-tensor expert bytes).
    Each record is ``(layer, experts_per_token, ids)``.
    """
    buf = bytearray()
    buf += b"MCT1"
    buf += struct.pack("<3I", n_layer, n_expert_used, len(groups))
    for g in groups:
        layers = list(g["layers"])
        nb2 = list(g["nb2"])
        buf += struct.pack("<3I", int(g["device"]), int(g["n_expert"]), len(layers))
        buf += struct.pack("<" + "I" * len(layers), *[int(x) for x in layers])
        buf += struct.pack("<2d", float(g["split"]), float(g["split_sum"]))
        buf += struct.pack(
            "<3Q",
            int(g["host_bytes"]),
            int(g["dev_host_bytes"]),
            int(g["alignment"]),
        )
        buf += struct.pack("<I", len(nb2))
        if nb2:
            buf += struct.pack("<" + "Q" * len(nb2), *[int(x) for x in nb2])
    for il, n_used, ids in records:
        ids = list(ids)
        buf += struct.pack("<3i", int(il), int(n_used), len(ids))
        if ids:
            buf += struct.pack("<" + "i" * len(ids), *[int(x) for x in ids])
    Path(path).write_bytes(buf)


def read_trace(path: str | Path) -> dict:
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:4] != b"MCT1":
        raise TraceError(f"{path}: not an MCT1 MoE cache trace")
    pos = 4

    def take(fmt: str):
        nonlocal pos
        size = struct.calcsize("<" + fmt)
        if pos + size > len(data):
            raise TraceError(f"{path}: truncated MCT1 header at offset {pos}")
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += size
        return values

    n_layer, n_expert_used, n_group = take("3I")
    groups = []
    for _ in range(n_group):
        device, n_expert, n_layers = take("3I")
        layers = list(take(f"{n_layers}I")) if n_layers else []
        split, split_sum = take("2d")
        host_bytes, dev_host_bytes, alignment = take("3Q")
        (n_tensors,) = take("I")
        nb2 = list(take(f"{n_tensors}Q")) if n_tensors else []
        groups.append(
            {
                "device": device,
                "n_expert": n_expert,
                "layers": layers,
                "split": split,
                "split_sum": split_sum,
                "host_bytes": host_bytes,
                "dev_host_bytes": dev_host_bytes,
                "alignment": alignment,
                "nb2": nb2,
                "expert_bytes": int(sum(nb2)),
            }
        )

    records = []
    while pos < len(data):
        if pos + 12 > len(data):
            raise TraceError(f"{path}: truncated MCT1 record at offset {pos}")
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0 or pos + 4 * n_ids > len(data):
            raise TraceError(f"{path}: truncated MCT1 id list at offset {pos}")
        ids = struct.unpack_from(f"<{n_ids}i", data, pos) if n_ids else ()
        pos += 4 * n_ids
        records.append({"layer": il, "experts_per_token": n_used, "ids": list(ids)})

    return {
        "n_layer": n_layer,
        "n_expert_used": n_expert_used,
        "groups": groups,
        "records": records,
        "covers": "only layers whose experts are in the MoE cache",
    }


def counts_from_trace(trace: dict) -> dict[int, list[float]]:
    """Selection counts per traced layer. Untraced layers are omitted."""
    n_expert = 0
    traced: set[int] = set()
    for g in trace["groups"]:
        n_expert = max(n_expert, int(g["n_expert"]))
        traced.update(int(i) for i in g["layers"])
    if n_expert <= 0:
        raise TraceError("MCT1 trace has no expert count")
    counts = {il: [0.0] * n_expert for il in sorted(traced)}
    for rec in trace["records"]:
        il = int(rec["layer"])
        if il not in counts:
            counts[il] = [0.0] * n_expert
        for expert in rec["ids"]:
            if 0 <= int(expert) < n_expert:
                counts[il][int(expert)] += 1.0
    return counts
