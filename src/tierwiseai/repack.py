"""Hot-first expert repack of a GGUF MoE.

The permutation is the same idea as expert-parallel load balancers that
reorder experts and the matching router rows together (DeepSeek EPLB,
Apache-2.0). This file does not copy that code. Experts are ordered
hottest-first and then split into two tensors so llama.cpp can place them
with ``-ot`` on different devices:

- ``blk.N.ffn_*_exps.weight`` keeps the hot prefix
- ``blk.N.ffn_*_exps.weight.cold`` keeps the rest

Router rows (``ffn_gate_inp``), ``exp_probs_b``, and any other tensor on that
layer with an axis of length ``n_expert`` are permuted the same way and are
not split. The router still emits one id space: ids ``< n_hot`` hit the hot
tensor and the rest hit the cold tensor. The patched Qwen3-MoE graph does
that split. Grouped routing (``n_expert_groups > 1``) is refused, because a
flat permutation breaks expert groups.
"""

from __future__ import annotations

import re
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
    for layer, counts in profile.layers.items():
        if len(counts) != n_expert:
            raise RepackError(
                f"layer {layer} profile has {len(counts)} experts, the model has {n_expert}"
            )
        order = expert_order(counts)
        n_hot = hot_expert_count(counts, hot_coverage)
        if n_hot <= 0 or n_hot >= n_expert:
            continue
        plans[int(layer)] = {"order": order, "n_hot": n_hot}

    if not plans:
        raise RepackError("No layer has a hot set smaller than n_expert. Nothing to split.")

    writer = GGUFWriter(str(dst), arch)
    _copy_metadata(reader, writer, arch, GGUFValueType)
    writer.add_uint32("general.tierwise_expert_split", 1)

    replaced: set[str] = set()
    companions_done: set[str] = set()
    for tensor in reader.tensors:
        name = str(tensor.name)
        layer = _expert_layer(name)
        if layer is None or layer not in plans:
            continue
        plan = plans[layer]
        order = plan["order"]
        n_hot = plan["n_hot"]
        data = np.array(tensor.data)
        axis = _require_axis(data, n_expert, name)
        perm = np.take(data, order, axis=axis)
        hot = np.take(perm, range(n_hot), axis=axis)
        cold = np.take(perm, range(n_hot, n_expert), axis=axis)
        _add(writer, name, hot)
        _add(writer, _cold_name(name), cold)
        replaced.add(name)
        for extra in _companions(reader, name, n_expert):
            extra_name = str(extra.name)
            if extra_name in companions_done:
                continue
            extra_data = np.array(extra.data)
            extra_axis = _require_axis(extra_data, n_expert, extra_name)
            _add(writer, extra_name, np.take(extra_data, order, axis=extra_axis))
            companions_done.add(extra_name)
            replaced.add(extra_name)

    for tensor in reader.tensors:
        name = str(tensor.name)
        if name in replaced:
            continue
        _add(writer, name, np.array(tensor.data))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "schema": "tierwiseai.repack.v1",
        "source": str(src),
        "dest": str(dst),
        "architecture": arch,
        "n_expert": n_expert,
        "layers": {str(i): {"n_hot": p["n_hot"], "order": p["order"]} for i, p in sorted(plans.items())},
        "note": (
            "Hot experts occupy the low ids after this permutation. "
            "Router rows were permuted with them. This is not a measured speedup."
        ),
    }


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
            continue
        found.append(tensor)
    return found


def _expert_axis(tensor, n_expert: int) -> int | None:
    data = np.array(tensor.data)
    for axis, size in enumerate(data.shape):
        if int(size) == n_expert:
            return axis
    return None


def _require_axis(data: np.ndarray, n_expert: int, name: str) -> int:
    for axis, size in enumerate(data.shape):
        if int(size) == n_expert:
            return axis
    raise RepackError(f"{name} has no axis of length {n_expert}")


def _add(writer, name: str, data: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(data))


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
