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
from tierwiseai.gguf_model import _EXPERT, layer_of
from tierwiseai.profile import Profile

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


def repack_gguf(
    src: str | Path,
    dst: str | Path,
    profile: Profile,
    *,
    hot_coverage: float = 0.80,
    architecture: str | None = None,
) -> dict:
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
        "note": (
            "Hot experts occupy the low ids after this permutation. "
            "Router rows were permuted with them. This is not a measured speedup."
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
