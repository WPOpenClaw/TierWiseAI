"""Hot-first expert repack of a GGUF MoE.

The permutation is the same idea as expert-parallel load balancers that
reorder experts and the matching router rows together (DeepSeek EPLB,
Apache-2.0). This file does not copy that code. Experts are ordered
hottest-first and then split into two tensors so llama.cpp can place them
with ``-ot`` on different devices:

- ``blk.N.ffn_*_exps.weight`` keeps the hot prefix
- ``blk.N.ffn_*_exps.weight.cold`` keeps the rest

Router rows (``ffn_gate_inp``), ``exp_probs_b``, and per-expert scale tensors
are permuted the same way and are not split. The router still emits one id
space: ids ``< n_hot`` hit the hot tensor and the rest hit the cold tensor.
The patched Qwen3-MoE graph does that split. Grouped routing
(``n_expert_groups > 1``) is refused, because a flat permutation breaks
expert groups.

An optional ``vram_budget_mib`` reserves non-expert GPU weights, a KV
scratch margin, and a draft model (measured from the draft GGUF header, or
passed as ``draft_vram_mib``) before the hottest experts are packed. Cold
tails stay in CPU RAM. The default, with no budget, is still the coverage
split and does not add a runtime hook.

Quantized payloads (``Q4_K``, ``Q6_K``, ``Q5_K``, ``Q8_0``, ``Q4_0``,
``BF16``, and the other GGML block types) stay in their on-disk blocks.
``GGUFReader`` exposes those as ``uint8`` arrays: ``tensor.shape`` is the
GGML dimension order ``(ne[0], ne[1], ...)`` and ``tensor.data.shape`` is the
reversed numpy shape with the last axis converted to bytes per row. The
writer receives that byte array and ``raw_dtype`` so it can restore the
logical shape. Experts are reordered on the last GGML dimension (numpy axis
0), which is a whole number of quantization blocks. Each output tensor is
written with ``write_tensor_data`` after the header, so a multi-gigabyte
GGUF is not copied into RAM all at once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tierwiseai.concentration import hot_expert_count
from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import _EXPERT, is_expert_tensor, is_lookup_tensor, layer_of
from tierwiseai.planner import estimate_cold_expert_execution
from tierwiseai.profile import Profile
from tierwiseai.units import MIB

# KV cache and graph scratch for a draft GGUF that stays resident beside the
# target. The tensor payload is measured from the header. This margin is not
# a llama.cpp graph dump.
DRAFT_KV_SCRATCH_MIB = 64.0
_DRAFT_EXCLUSIVE = (
    "--draft-model and --draft-vram-mib are mutually exclusive. "
    "Pass --draft-model to measure tensor bytes from the GGUF header, "
    "or --draft-vram-mib to reserve a fixed size."
)

_COLD_SUFFIX = ".weight.cold"
_ROUTER = re.compile(r"^blk\.(\d+)\.ffn_gate_inp(?:\.weight)?$")
_PROBS = re.compile(r"^blk\.(\d+)\.(?:exp_probs_b|ffn_exp_probs_b)(?:\.weight)?$")


class RepackError(UserFacingError):
    pass


def write_cache_seed(profile: Profile, path: str | Path, *, hot_coverage: float = 0.80) -> None:
    """Write ``layer expert score`` lines for ``--moe-cache-seed``.

    Scores are the profile's hit counts for the hot set. This file is for a
    model whose experts are still one tensor in host memory. A repacked split
    uses different expert indices.
    """
    lines = [
        "# tierwise-moe-cache-seed 1",
        "# layer expert score",
    ]
    for layer, counts in sorted(profile.layers.items()):
        order = expert_order(counts)
        n_hot = hot_expert_count(counts, hot_coverage)
        if n_hot <= 0:
            n_hot = min(1, len(order))
        for expert in order[:n_hot]:
            score = max(float(counts[expert]), 1.0)
            lines.append(f"{layer} {expert} {score:.6g}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mib_to_bytes(mib: float) -> int:
    return int(round(float(mib) * MIB))


def measure_draft_vram_mib(path: str | Path) -> dict:
    """Tensor payload from the GGUF header, plus ``DRAFT_KV_SCRATCH_MIB``.

    Payloads are not mapped. ``GGUFReader`` is not used.
    """
    from tierwiseai.gguf_model import _read_gguf_header

    src = Path(path)
    header = _read_gguf_header(src)
    payload = sum(int(tensor.n_bytes) for tensor in header["tensors"])
    margin = _mib_to_bytes(DRAFT_KV_SCRATCH_MIB)
    total = payload + margin
    return {
        "payload_bytes": int(payload),
        "kv_scratch_bytes": int(margin),
        "kv_scratch_mib": float(DRAFT_KV_SCRATCH_MIB),
        "draft_vram_bytes": int(total),
        "draft_vram_mib": total / MIB,
        "source": src.name,
    }


def _skipped_stat_tensor(name: str) -> bool:
    return name.endswith(".counts") or name.endswith(".in_sum2") or name.endswith(".in_sum")


def classify_resident_bytes(tensors) -> dict:
    """Split a GGUF tensor list into GPU non-experts and per-layer expert bytes.

    ``.weight.cold`` tails and lookup tables stay off the GPU sum. ``tensors``
    only needs ``name`` and ``n_bytes``; the payload is not read.
    """
    non_expert = 0
    by_layer: dict[int, int] = {}
    for tensor in tensors:
        name = str(tensor.name)
        nbytes = int(tensor.n_bytes)
        if _skipped_stat_tensor(name) or name.endswith(".cold") or is_lookup_tensor(name):
            continue
        if is_expert_tensor(name):
            layer = layer_of(name)
            if layer is None:
                continue
            by_layer[layer] = by_layer.get(layer, 0) + nbytes
            continue
        non_expert += nbytes
    return {
        "non_expert_gpu_bytes": int(non_expert),
        "expert_bytes_by_layer": by_layer,
    }


def pack_hot_under_budget(layers: list[dict], *, hot_budget_bytes: int) -> dict[int, int]:
    """Hottest-first prefixes that fit in ``hot_budget_bytes``.

    Each layer starts with its single hottest expert, which is the smallest
    legal hot tensor (llama.cpp rejects an empty hot prefix). Further experts
    are added one at a time, always the hottest not-yet-taken expert that still
    fits, and never past ``cap``. ``n_hot == n_expert`` means the layer stays
    one tensor.
    """
    if hot_budget_bytes < 0:
        raise RepackError("hot-expert budget is negative")
    prepared: list[dict] = []
    for layer in layers:
        n_expert = int(layer["n_expert"])
        expert_bytes = int(layer["expert_bytes"])
        if n_expert <= 0 or expert_bytes % n_expert != 0:
            raise RepackError(
                f"layer {layer['layer']} expert bytes {expert_bytes} are not divisible "
                f"by n_expert={n_expert}"
            )
        prepared.append(
            {
                "layer": int(layer["layer"]),
                "order": list(layer["order"]),
                "scores": layer["scores"],
                "n_expert": n_expert,
                "cap": int(layer["cap"]),
                "per": expert_bytes // n_expert,
            }
        )
    minimum = sum(item["per"] for item in prepared)
    if minimum > hot_budget_bytes:
        raise RepackError(
            f"VRAM budget leaves {hot_budget_bytes} bytes for hot experts after "
            "non-expert weights, the KV reserve, and the draft model. "
            f"A legal hot prefix needs at least one expert on each split layer "
            f"({minimum} bytes). Refusing to repack because that would require "
            "GPU host fallback."
        )
    chosen = {item["layer"]: 1 for item in prepared}
    remaining = hot_budget_bytes - minimum
    while True:
        best_key = None
        best = None
        for item in prepared:
            taken = chosen[item["layer"]]
            cap = min(int(item["cap"]), int(item["n_expert"]))
            if taken >= cap or taken >= item["n_expert"]:
                continue
            per = int(item["per"])
            if per > remaining:
                continue
            expert_id = item["order"][taken]
            score = float(item["scores"][expert_id])
            key = (score, -per, -item["layer"])
            if best_key is None or key > best_key:
                best_key = key
                best = item
        if best is None:
            break
        chosen[best["layer"]] += 1
        remaining -= int(best["per"])
    return chosen


def _expert_split_bytes(plans: dict[int, dict], expert_bytes_by_layer: dict[int, int], n_expert: int) -> tuple[int, int]:
    """GPU expert bytes, then CPU-RAM ``.weight.cold`` bytes."""
    hot = 0
    cold = 0
    for layer, nbytes in expert_bytes_by_layer.items():
        nbytes = int(nbytes)
        plan = plans.get(int(layer))
        if plan is None or n_expert <= 0 or nbytes % n_expert != 0:
            hot += nbytes
            continue
        per = nbytes // n_expert
        n_hot = int(plan["n_hot"])
        hot += per * n_hot
        cold += per * (n_expert - n_hot)
    return hot, cold


def _apply_vram_budget(
    profile: Profile,
    *,
    n_expert: int,
    hot_coverage: float,
    expert_bytes_by_layer: dict[int, int],
    non_expert_gpu_bytes: int,
    vram_budget_mib: float,
    vram_reserve_mib: float,
    draft_vram_bytes: int,
) -> tuple[dict[int, dict], int, dict]:
    """Reserve fixed GPU bytes, then pack the hottest experts into what remains."""
    if float(vram_budget_mib) <= 0:
        raise RepackError("--vram-budget-mib must be positive.")
    if float(vram_reserve_mib) < 0:
        raise RepackError("--vram-reserve-mib cannot be negative.")
    budget_bytes = _mib_to_bytes(vram_budget_mib)
    reserve_bytes = _mib_to_bytes(vram_reserve_mib)
    fixed = int(non_expert_gpu_bytes) + reserve_bytes + int(draft_vram_bytes)
    pre = 0
    pack_inputs: list[dict] = []
    for layer, nbytes in sorted(expert_bytes_by_layer.items()):
        counts = profile.layers.get(int(layer))
        if counts is None:
            pre += int(nbytes)
            continue
        cap = hot_expert_count(counts, hot_coverage)
        if cap <= 0:
            pre += int(nbytes)
            continue
        if cap > n_expert:
            cap = n_expert
        pack_inputs.append(
            {
                "layer": int(layer),
                "order": expert_order(counts),
                "scores": counts,
                "n_expert": n_expert,
                "cap": cap,
                "expert_bytes": int(nbytes),
            }
        )
    hot_budget = budget_bytes - fixed - pre
    if hot_budget < 0:
        raise RepackError(
            f"VRAM budget is {float(vram_budget_mib):g} MiB ({budget_bytes} bytes), but "
            f"non-expert GPU weights ({int(non_expert_gpu_bytes)} bytes), the KV reserve "
            f"({reserve_bytes} bytes), the draft model ({int(draft_vram_bytes)} bytes), and "
            f"expert tensors that stay whole ({pre} bytes) already use {fixed + pre} bytes. "
            "No room is left for a hot-expert prefix without GPU host fallback."
        )
    chosen = pack_hot_under_budget(pack_inputs, hot_budget_bytes=hot_budget) if pack_inputs else {}
    plans: dict[int, dict] = {}
    n_hot_total = 0
    gpu_expert = pre
    for item in pack_inputs:
        layer = item["layer"]
        n_hot = int(chosen[layer])
        per = int(item["expert_bytes"]) // n_expert
        gpu_expert += per * n_hot
        if n_hot >= n_expert:
            n_hot_total += n_expert
            continue
        if n_hot <= 0:
            continue
        n_hot_total += n_hot
        plans[layer] = {"order": list(item["order"]), "n_hot": n_hot}
    estimated_gpu_bytes = int(non_expert_gpu_bytes) + reserve_bytes + gpu_expert
    if estimated_gpu_bytes + int(draft_vram_bytes) > budget_bytes:
        raise RepackError(
            "internal: hot-expert packing exceeded the VRAM budget "
            f"({estimated_gpu_bytes + int(draft_vram_bytes)} > {budget_bytes})"
        )
    accounting = {
        "vram_budget_mib": budget_bytes / MIB,
        "vram_reserve_mib": reserve_bytes / MIB,
        "non_expert_gpu_bytes": int(non_expert_gpu_bytes),
        "estimated_gpu_bytes": int(estimated_gpu_bytes),
        "estimated_gpu_mib": estimated_gpu_bytes / MIB,
        "draft_vram_bytes": int(draft_vram_bytes),
        "draft_vram_mib": int(draft_vram_bytes) / MIB,
    }
    return plans, n_hot_total, accounting


def expert_order(counts: list[float]) -> list[int]:
    """New index -> old index, hottest first."""
    return sorted(range(len(counts)), key=lambda i: (-float(counts[i]), i))


def router_logits(gate: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """``gate`` is ``(n_expert, n_embd)`` and ``hidden`` is ``(n_embd,)``."""
    return gate @ hidden


def unpermute(values: np.ndarray, order: list[int]) -> np.ndarray:
    """Map values stored in new-index order back to old expert ids."""
    out = np.empty_like(values)
    out[np.asarray(order, dtype=np.int64)] = values
    return out


@dataclass
class _Piece:
    name: str
    tensor: object
    kind: str
    order: list[int] | None
    axis: int | None
    n_hot: int | None
    data_shape: tuple[int, ...]
    nbytes: int


def _resolve_draft(
    draft_model: str | Path | None,
    draft_vram_mib: float | None,
) -> tuple[float, int, str | None]:
    """Return ``(draft_vram_mib, draft_vram_bytes, basename or None)``."""
    if draft_model is not None and draft_vram_mib is not None:
        raise RepackError(_DRAFT_EXCLUSIVE)
    if draft_model is not None:
        try:
            measured = measure_draft_vram_mib(draft_model)
        except UserFacingError as exc:
            raise RepackError(str(exc)) from exc
        return float(measured["draft_vram_mib"]), int(measured["draft_vram_bytes"]), str(measured["source"])
    if draft_vram_mib is not None:
        if float(draft_vram_mib) < 0:
            raise RepackError("--draft-vram-mib cannot be negative.")
        draft_bytes = _mib_to_bytes(draft_vram_mib)
        return draft_bytes / MIB, draft_bytes, None
    return 0.0, 0, None


def repack_gguf(
    src: str | Path,
    dst: str | Path,
    profile: Profile,
    *,
    hot_coverage: float = 0.80,
    architecture: str | None = None,
    vram_budget_mib: float | None = None,
    vram_reserve_mib: float = 0.0,
    draft_model: str | Path | None = None,
    draft_vram_mib: float | None = None,
    draft_max: int = 1,
) -> dict:
    """Permute experts hot-first and split hot and cold tensors.

    ``--vram-budget-mib`` is opt-in. When it is set, non-expert GPU weights,
    ``vram_reserve_mib``, and the draft reservation are subtracted before any
    hot expert is packed, so the repacked hot set plus the draft model fit
    with no host fallback. Omitting the budget keeps the coverage split and
    does not change the bytes that are written.
    """
    resolved_draft_mib, draft_bytes, draft_name = _resolve_draft(draft_model, draft_vram_mib)
    try:
        from gguf import GGUFReader, GGUFWriter
        from gguf.constants import GGUFValueType
    except ImportError as exc:
        raise RepackError("The gguf package is required to repack a model.") from exc

    reader = GGUFReader(str(src))
    arch = architecture or _arch(reader)
    n_groups = _scalar(reader, f"{arch}.expert_group_count")
    if n_groups is not None and int(n_groups) > 1:
        raise RepackError(
            f"{arch}.expert_group_count is {int(n_groups)}. "
            "Hot-first permutation would break group-limited routing. Refusing to repack."
        )
    n_expert = _scalar(reader, f"{arch}.expert_count")
    if n_expert is None:
        raise RepackError(f"{arch}.expert_count is missing")
    n_expert = int(n_expert)

    plans: dict[int, dict] = {}
    n_hot_total = 0
    considered = 0
    for layer, counts in profile.layers.items():
        if len(counts) != n_expert:
            raise RepackError(
                f"layer {layer} profile has {len(counts)} experts, the model has {n_expert}"
            )
        considered += 1
        order = expert_order(counts)
        n_hot = hot_expert_count(counts, hot_coverage)
        if n_hot <= 0 or n_hot >= n_expert:
            if n_hot >= n_expert:
                n_hot_total += n_expert
            continue
        n_hot_total += int(n_hot)
        plans[int(layer)] = {"order": order, "n_hot": n_hot}

    layout = classify_resident_bytes(reader.tensors)
    accounting = None
    if vram_budget_mib is not None:
        plans, n_hot_total, accounting = _apply_vram_budget(
            profile,
            n_expert=n_expert,
            hot_coverage=hot_coverage,
            expert_bytes_by_layer=layout["expert_bytes_by_layer"],
            non_expert_gpu_bytes=layout["non_expert_gpu_bytes"],
            vram_budget_mib=float(vram_budget_mib),
            vram_reserve_mib=float(vram_reserve_mib),
            draft_vram_bytes=draft_bytes,
        )

    if not plans:
        raise RepackError("No layer has a hot set smaller than n_expert. Nothing to split.")

    writer = GGUFWriter(str(dst), arch)
    try:
        # Pad tensor data the same way the source located it. The copied
        # general.alignment key is what llama.cpp will use to find bytes.
        writer.data_alignment = int(reader.alignment)
        _copy_metadata(reader, writer, arch, GGUFValueType)
        writer.add_uint32("general.tierwise_expert_split", 1)

        pieces = _plan_pieces(reader, plans, n_expert)
        for piece in pieces:
            _declare(writer, piece)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        _write_pieces(writer, pieces)
    finally:
        writer.close()
    hot_bytes, cold_bytes = _expert_split_bytes(plans, layout["expert_bytes_by_layer"], n_expert)
    used = _scalar(reader, f"{arch}.expert_used_count")
    try:
        n_used = int(used) if used is not None else 1
    except (TypeError, ValueError):
        n_used = 1
    estimate = estimate_cold_expert_execution(
        expert_bytes=hot_bytes + cold_bytes,
        hot_expert_bytes=hot_bytes,
        n_expert=n_expert,
        n_expert_used=max(1, n_used),
        draft_max=draft_max,
    )
    if accounting is None:
        reserve_bytes = _mib_to_bytes(vram_reserve_mib) if vram_reserve_mib else 0
        estimated_gpu_bytes = int(layout["non_expert_gpu_bytes"]) + reserve_bytes + hot_bytes
        accounting = {
            "vram_budget_mib": None,
            "vram_reserve_mib": reserve_bytes / MIB,
            "non_expert_gpu_bytes": int(layout["non_expert_gpu_bytes"]),
            "estimated_gpu_bytes": int(estimated_gpu_bytes),
            "estimated_gpu_mib": estimated_gpu_bytes / MIB,
            "draft_vram_bytes": int(draft_bytes),
            "draft_vram_mib": float(resolved_draft_mib),
        }
    return {
        "schema": "tierwiseai.repack.v1",
        "source": str(src),
        "dest": str(dst),
        "architecture": arch,
        "n_expert": n_expert,
        "hot_coverage": float(hot_coverage),
        "n_hot_total": int(n_hot_total),
        "n_experts_total": int(n_expert * considered),
        "layers": {str(i): {"n_hot": p["n_hot"], "order": p["order"]} for i, p in sorted(plans.items())},
        "draft_vram_mib": float(accounting["draft_vram_mib"]),
        "draft_model": draft_name,
        "cold_compute_tier": "cpu_ram",
        "cold_compute_mode": estimate["cold_compute_mode"],
        "estimated_cold_expert_bytes": estimate["estimated_cold_expert_bytes"],
        "estimated_hot_fraction": estimate["estimated_hot_fraction"],
        "estimated_gpu_mib": accounting["estimated_gpu_mib"],
        "estimated_gpu_bytes": accounting["estimated_gpu_bytes"],
        "non_expert_gpu_bytes": accounting["non_expert_gpu_bytes"],
        "vram_budget_mib": accounting["vram_budget_mib"],
        "vram_reserve_mib": accounting["vram_reserve_mib"],
        "cold_expert_estimate": estimate,
        "note": (
            "Hot experts occupy the low ids after this permutation. "
            "Router rows were permuted with them. This is not a measured speedup. "
            "Cold experts are cold_compute_tier cpu_ram: they stay in system RAM "
            "and are not staged through GPU host fallback."
        ),
    }


def _plan_pieces(reader, plans: dict[int, dict], n_expert: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    replaced: set[str] = set()
    companions_done: set[str] = set()
    for tensor in reader.tensors:
        name = str(tensor.name)
        layer = _expert_layer(name)
        if layer is None or layer not in plans or name in replaced:
            continue
        plan = plans[layer]
        order = plan["order"]
        n_hot = plan["n_hot"]
        axis = _require_axis(tensor, n_expert, name, split=True)
        pieces.append(_sized_piece(name, tensor, "hot", order, axis, n_hot, n_expert))
        pieces.append(_sized_piece(_cold_name(name), tensor, "cold", order, axis, n_hot, n_expert))
        replaced.add(name)
        for extra in _companions(reader, name, n_expert):
            extra_name = str(extra.name)
            if extra_name in companions_done:
                continue
            extra_axis = _require_axis(extra, n_expert, extra_name, split=False)
            pieces.append(_sized_piece(extra_name, extra, "permute", order, extra_axis, None, n_expert))
            companions_done.add(extra_name)
            replaced.add(extra_name)

    for tensor in reader.tensors:
        name = str(tensor.name)
        if name in replaced:
            continue
        pieces.append(_sized_piece(name, tensor, "copy", None, None, None, n_expert))
    return pieces


def _sized_piece(name, tensor, kind, order, axis, n_hot, n_expert) -> _Piece:
    shape = [int(x) for x in tensor.data.shape]
    nbytes = int(tensor.n_bytes)
    if kind in ("hot", "cold"):
        n_keep = int(n_hot) if kind == "hot" else n_expert - int(n_hot)
        if _byte_row_axis(tensor, axis):
            _block, type_size = _block_type_size(tensor)
            shape[-1] = n_keep * type_size
        else:
            shape[axis] = n_keep
        nbytes = _bytes_for_experts(nbytes, n_expert, n_keep, name)
    data_shape = tuple(shape)
    _check_nbytes(name, data_shape, tensor.data.dtype, nbytes)
    return _Piece(name, tensor, kind, order, axis, n_hot, data_shape, nbytes)


def _declare(writer, piece: _Piece) -> None:
    try:
        # data_shape is the numpy shape of the bytes we will write. For a
        # uint8 quantized payload the last axis is bytes per row;
        # add_tensor_info converts that back to elements and stores GGML order.
        writer.add_tensor_info(
            piece.name,
            piece.data_shape,
            piece.tensor.data.dtype,
            piece.nbytes,
            raw_dtype=piece.tensor.tensor_type,
        )
    except ValueError as exc:
        raise RepackError(str(exc)) from exc


def _write_pieces(writer, pieces: list[_Piece]) -> None:
    index = 0
    while index < len(pieces):
        piece = pieces[index]
        if piece.kind == "hot":
            nxt = pieces[index + 1]
            if nxt.kind != "cold" or nxt.tensor is not piece.tensor:
                raise RepackError(f"internal: {piece.name} was not paired with its cold tensor")
            hot, cold = _hot_cold(piece.tensor, piece.order, piece.axis, piece.n_hot)
            _emit(writer, piece, hot)
            _emit(writer, nxt, cold)
            del hot, cold
            index += 2
            continue
        if piece.kind == "permute":
            data = _take_along(piece.tensor, piece.tensor.data, piece.order, piece.axis)
            _emit(writer, piece, data)
            del data
            index += 1
            continue
        _emit(writer, piece, piece.tensor.data)
        index += 1


def _emit(writer, piece: _Piece, array: np.ndarray) -> None:
    array = np.ascontiguousarray(array)
    if tuple(int(x) for x in array.shape) != piece.data_shape or int(array.nbytes) != piece.nbytes:
        raise RepackError(
            f"{piece.name} repack produced shape {tuple(int(x) for x in array.shape)} "
            f"({array.nbytes} bytes); the tensor header reserved {piece.data_shape} "
            f"({piece.nbytes} bytes)"
        )
    writer.write_tensor_data(array)


def _hot_cold(tensor, order: list[int], axis: int, n_hot: int):
    perm = _take_along(tensor, tensor.data, order, axis)
    if axis == 0 and int(perm.shape[0]) == len(order):
        return perm[:n_hot], perm[n_hot:]
    hot = _take_along(tensor, perm, range(n_hot), axis)
    cold = _take_along(tensor, perm, range(n_hot, len(order)), axis)
    return hot, cold


def _take_along(tensor, data: np.ndarray, indices, axis: int) -> np.ndarray:
    indices = np.asarray(list(indices), dtype=np.intp)
    if not data.flags.c_contiguous:
        data = np.ascontiguousarray(data)
    logical = _logical_shape(tensor)
    if _byte_row_axis(tensor, axis):
        _block, type_size = _block_type_size(tensor)
        if int(data.shape[-1]) != int(logical[-1]) * type_size:
            raise RepackError(
                f"{tensor.name} byte shape {tuple(int(x) for x in data.shape)} does not match "
                f"{tensor.tensor_type.name} logical shape {logical}"
            )
        view = np.reshape(data, (*data.shape[:-1], int(logical[-1]), type_size))
        taken = np.take(view, indices, axis=view.ndim - 2)
        flat = np.reshape(taken, (*data.shape[:-1], int(indices.size) * type_size))
        return np.ascontiguousarray(flat)
    return np.ascontiguousarray(np.take(data, indices, axis=axis))


def _expert_layer(name: str) -> int | None:
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    match = _EXPERT.match(base)
    if not match:
        return None
    return int(match.group(1))


def _cold_name(name: str) -> str:
    if name.endswith(".weight"):
        return name[: -len(".weight")] + _COLD_SUFFIX
    return name + ".cold"


def _companions(reader, expert_name: str, n_expert: int) -> list:
    layer = layer_of(expert_name) if expert_name.startswith("blk.") else _expert_layer(expert_name)
    found = []
    for tensor in reader.tensors:
        name = str(tensor.name)
        if name == expert_name:
            continue
        routed = _ROUTER.match(name) or _PROBS.match(name)
        same_layer = routed and int(routed.group(1)) == layer
        scale = name.startswith(expert_name + ".") and not name.endswith(".cold")
        if not same_layer and not scale:
            continue
        if _expert_axis(tensor, n_expert) is None:
            if routed:
                raise RepackError(f"{name} is permuted with the experts but has no axis of length {n_expert}")
            continue
        found.append(tensor)
    return found


def _logical_shape(tensor) -> tuple[int, ...]:
    """Numpy order. ``tensor.shape`` from ``GGUFReader`` is GGML order."""
    return tuple(int(x) for x in tensor.shape[::-1])


def _is_byte_payload(tensor) -> bool:
    return tensor.data.dtype == np.uint8


def _block_type_size(tensor) -> tuple[int, int]:
    from gguf.constants import GGML_QUANT_SIZES

    try:
        block, type_size = GGML_QUANT_SIZES[tensor.tensor_type]
    except KeyError as exc:
        raise RepackError(f"Unknown GGML type {tensor.tensor_type!r} for {tensor.name}") from exc
    return int(block), int(type_size)


def _byte_row_axis(tensor, axis: int) -> bool:
    """True when ``axis`` is the quantized row and each element is its own byte group.

    ``Q4_K`` and the other block quants pack that row. ``BF16`` does not
    (block size 1), so the row can be reordered as ``type_size``-byte elements.
    """
    if not _is_byte_payload(tensor):
        return False
    logical = _logical_shape(tensor)
    if not logical or axis != len(logical) - 1:
        return False
    if int(tensor.data.shape[axis]) == logical[axis]:
        return False
    block, _type_size = _block_type_size(tensor)
    if block != 1:
        raise RepackError(
            f"{tensor.name} keeps n_expert on the {tensor.tensor_type.name} row "
            f"(block size {block}). Those values share quantization blocks and cannot be reordered."
        )
    return True


def _expert_axis(tensor, n_expert: int) -> int | None:
    logical = _logical_shape(tensor)
    axes = [i for i, size in enumerate(logical) if size == n_expert]
    if not axes:
        return None
    if _is_byte_payload(tensor):
        block, _type_size = _block_type_size(tensor)
        last = len(logical) - 1
        if block != 1 and last in axes:
            usable = [i for i in axes if i != last]
            if not usable:
                raise RepackError(
                    f"{tensor.name} keeps n_expert on the {tensor.tensor_type.name} row "
                    f"(block size {block}). Those values share quantization blocks and cannot be reordered."
                )
            axes = usable
    return axes[0]


def _require_axis(tensor, n_expert: int, name: str, *, split: bool) -> int:
    axis = _expert_axis(tensor, n_expert)
    if axis is None:
        raise RepackError(f"{name} has no axis of length {n_expert}")
    if split and axis != 0:
        raise RepackError(
            f"{name} has n_expert on numpy axis {axis}. "
            "The hot/cold split must cut the last GGML dimension so ne[2] stays the expert count."
        )
    return axis


def _bytes_for_experts(n_bytes: int, n_expert: int, n_keep: int, name: str) -> int:
    if n_expert <= 0 or n_bytes % n_expert != 0:
        raise RepackError(
            f"{name} is {n_bytes} bytes, which is not divisible by n_expert={n_expert}. "
            "The expert axis is not a whole number of GGML blocks."
        )
    return (n_bytes // n_expert) * n_keep


def _check_nbytes(name: str, shape: tuple[int, ...], dtype, nbytes: int) -> None:
    expect = int(np.dtype(dtype).itemsize)
    for dim in shape:
        expect *= int(dim)
    if expect != int(nbytes):
        raise RepackError(
            f"{name} shape {shape} is {expect} bytes for dtype {dtype}, header says {nbytes}"
        )


def _arch(reader) -> str:
    field = reader.fields.get("general.architecture")
    if field is None:
        raise RepackError("general.architecture is missing")
    return str(field.contents())


def _scalar(reader, key: str):
    field = reader.fields.get(key)
    if field is None:
        return None
    value = field.contents()
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _copy_metadata(reader, writer, arch: str, value_type) -> None:
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        vtype = field.types[0]
        value = field.contents()
        if vtype == value_type.ARRAY:
            writer.add_key_value(key, value, vtype, field.types[-1])
        else:
            writer.add_key_value(key, value, vtype)
    # arch is used by the writer constructor; kept for the caller.
    del arch
