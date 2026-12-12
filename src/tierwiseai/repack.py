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

``--vram-budget-mib`` ignores a fixed coverage and packs experts globally.
Non-expert GPU tensors (embeddings, attention, norms, the output head,
routers, shared experts) plus ``--vram-reserve-mib`` (default 768 MiB for
the KV cache and CUDA graph scratch) are subtracted first. Lookup tables
(``per_layer_token_embd``, ``blk.N.ple_*``, ``blk.N.engram_*``) stay off
that budget. Each ``(layer, expert)`` is then ranked by activation weight
per byte and the hottest slices that still fit are kept, with at least one
hot expert on every profiled layer when the budget can hold that.

``--ranking-mode per-layer`` (the default) keeps that behavior: a coverage
fraction is applied independently on each layer, and a VRAM budget still
ranks by activation weight per byte. ``--ranking-mode global`` ranks
``(layer, expert)`` pairs by the profile's activation counts. A coverage
fraction is then a share of every expert slot, and a VRAM budget spends
bytes on the hottest pairs instead of the best weight-per-byte. Hotter
layers receive more slots. Each layer stays a hottest-first prefix, never
more than ``n_expert`` slots, and at least one slot when the budget can
hold one expert on every profiled layer.
A draft model (``--draft-model`` or ``--draft-vram-mib``) is reserved in
that same step, before any hot expert is packed, and is not counted inside
``estimated_gpu_mib``. Cold tails stay in CPU RAM.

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

_COLD_SUFFIX = ".weight.cold"
_ROUTER = re.compile(r"^blk\.(\d+)\.ffn_gate_inp(?:\.weight)?$")
_PROBS = re.compile(r"^blk\.(\d+)\.(?:exp_probs_b|ffn_exp_probs_b)(?:\.weight)?$")
# KV cache plus CUDA graph / scratch. Counted inside --vram-budget-mib.
DEFAULT_VRAM_RESERVE_MIB = 768
# KV cache and graph scratch for a draft GGUF that stays resident beside the
# target. The tensor payload is measured from the header. This margin is not
# a llama.cpp graph dump.
DRAFT_KV_SCRATCH_MIB = 64.0
_DRAFT_EXCLUSIVE = (
    "--draft-model and --draft-vram-mib are mutually exclusive. "
    "Pass --draft-model to measure tensor bytes from the GGUF header, "
    "or --draft-vram-mib to reserve a fixed size."
)
_SPLIT_NO = "split.no"
_SPLIT_COUNT = "split.count"
_SPLIT_TENSORS = "split.tensors.count"
_SPLIT_KEYS = frozenset({_SPLIT_NO, _SPLIT_COUNT, _SPLIT_TENSORS})
_PLE_NOTE = (
    "per_layer_token_embd and blk.N.ple_* are lookup tables and are not counted "
    "in the VRAM budget. A standalone repack drops split.no, split.count, and "
    "split.tensors.count so llama-completion does not search for a sibling shard "
    "beside the new filename. Pass that shard with --ple (alias --shard). "
    "A destination named <prefix>-00001-of-000NN.gguf keeps split.no=0, split.count, "
    "and an updated split.tensors.count so numbered shard discovery still works."
)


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


RANKING_PER_LAYER = "per-layer"
RANKING_GLOBAL = "global"
RANKING_MODES = (RANKING_PER_LAYER, RANKING_GLOBAL)


def allocate_global_slots(
    profile: Profile,
    n_expert: int,
    slot_budget: int,
    *,
    layers: list[int] | None = None,
) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Rank ``(layer, expert)`` pairs by activation and assign VRAM slots.

    The next slot goes to the hottest expert that is still inside its layer's
    hottest-first prefix and under ``n_expert``. When ``slot_budget`` can pay
    for one expert on every listed layer, that minimum is reserved first so a
    cold layer is not starved, then the remaining slots follow the global
    ranking. Equal activation breaks ties toward the lower layer index, then
    the lower expert id. The result is deterministic.
    """
    if n_expert < 1:
        raise RepackError("n_expert must be at least 1")
    chosen_layers = [int(layer) for layer in (layers if layers is not None else sorted(profile.layers))]
    orders: dict[int, list[int]] = {}
    for layer in chosen_layers:
        counts = profile.layers.get(layer)
        if counts is None:
            raise RepackError(f"layer {layer} is not in the profile")
        if len(counts) != n_expert:
            raise RepackError(
                f"layer {layer} profile has {len(counts)} experts, the model has {n_expert}"
            )
        orders[layer] = expert_order(counts)
    try:
        remaining = int(slot_budget)
    except (TypeError, ValueError) as exc:
        raise RepackError(f"slot budget must be an integer, got {slot_budget!r}") from exc
    if remaining < 0:
        remaining = 0
    chosen = {layer: 0 for layer in chosen_layers}
    if chosen_layers and remaining >= len(chosen_layers):
        for layer in chosen_layers:
            chosen[layer] = 1
        remaining -= len(chosen_layers)
    while remaining > 0:
        best_layer = None
        best_key = None
        for layer in chosen_layers:
            n_hot = chosen[layer]
            if n_hot >= n_expert:
                continue
            expert_id = orders[layer][n_hot]
            weight = max(0.0, float(profile.layers[layer][expert_id]))
            key = (weight, -layer, -int(expert_id))
            if best_key is None or key > best_key:
                best_key = key
                best_layer = layer
        if best_layer is None:
            break
        chosen[best_layer] += 1
        remaining -= 1
    return chosen, orders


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


def _mib_to_bytes(value: float, label: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RepackError(f"{label} must be a number of MiB. Got {value!r}.") from exc
    if number != number or number < 0.0:
        raise RepackError(f"{label} must be a non-negative number of MiB. Got {value!r}.")
    return int(round(number * MIB))


def _is_cold_tensor(name: str) -> bool:
    """A previous hot/cold split. ``-ot`` keeps ``.weight.cold`` off the GPU."""
    return name.endswith(".cold")


def measure_draft_vram_mib(path: str | Path) -> dict:
    """Tensor payload from the GGUF header, plus ``DRAFT_KV_SCRATCH_MIB``.

    Payloads are not mapped. ``GGUFReader`` is not used.
    """
    from tierwiseai.gguf_model import _read_gguf_header

    src = Path(path)
    header = _read_gguf_header(src)
    payload = sum(int(tensor.n_bytes) for tensor in header["tensors"])
    margin = _mib_to_bytes(DRAFT_KV_SCRATCH_MIB, "draft KV scratch")
    total = payload + margin
    return {
        "payload_bytes": int(payload),
        "kv_scratch_bytes": int(margin),
        "kv_scratch_mib": float(DRAFT_KV_SCRATCH_MIB),
        "draft_vram_bytes": int(total),
        "draft_vram_mib": total / MIB,
        "source": src.name,
    }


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
        draft_bytes = _mib_to_bytes(draft_vram_mib, "draft vram")
        return draft_bytes / MIB, draft_bytes, None
    return 0.0, 0, None


def _skipped_stat_tensor(name: str) -> bool:
    return name.endswith(".counts") or name.endswith(".in_sum2") or name.endswith(".in_sum")


def classify_resident_bytes(tensors) -> dict:
    """Split a tensor list into GPU non-experts and per-layer expert bytes.

    ``.weight.cold`` tails and lookup tables stay off the GPU sum. ``tensors``
    only need ``name`` and ``n_bytes``.
    """
    non_expert = 0
    by_layer: dict[int, int] = {}
    for tensor in tensors:
        name = str(tensor.name)
        nbytes = int(tensor.n_bytes)
        if _skipped_stat_tensor(name) or _is_cold_tensor(name) or is_lookup_tensor(name):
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

    Each layer starts with its single hottest expert. Further experts are the
    hottest not-yet-taken expert that still fits, never past ``cap``.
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


def _layer_hot_coverage(counts: list[float], n_hot: int) -> tuple[float, float]:
    """Return ``(coverage, activation_mass)`` for the hottest ``n_hot`` experts."""
    xs = [max(0.0, float(c)) for c in counts]
    total = sum(xs)
    n = len(xs)
    kept = max(0, min(int(n_hot), n))
    if n == 0:
        return 0.0, 0.0
    if total <= 0.0:
        return kept / n, 0.0
    order = expert_order(xs)
    hot = sum(xs[i] for i in order[:kept])
    return hot / total, total


def _effective_hot_coverage(profile: Profile, n_hot_by_layer: dict[int, int]) -> float:
    """Activation-weighted mean of per-layer hot coverage.

    Layers with no hits fall back to an unweighted mean of expert fractions.
    """
    numerator = 0.0
    denominator = 0.0
    fractions: list[float] = []
    for layer, n_hot in n_hot_by_layer.items():
        fraction, mass = _layer_hot_coverage(profile.layers[layer], n_hot)
        fractions.append(fraction)
        numerator += fraction * mass
        denominator += mass
    if denominator > 0.0:
        return numerator / denominator
    if not fractions:
        return 0.0
    return sum(fractions) / len(fractions)


def _check_profile_width(profile: Profile, n_expert: int) -> int:
    for layer, counts in profile.layers.items():
        if len(counts) != n_expert:
            raise RepackError(
                f"layer {layer} profile has {len(counts)} experts, the model has {n_expert}"
            )
    return len(profile.layers)


def _plans_from_coverage(
    profile: Profile, n_expert: int, hot_coverage: float, skip_layers: frozenset[int] = frozenset()
) -> tuple[dict[int, dict], dict[int, int], int, int]:
    plans: dict[int, dict] = {}
    n_hot_by_layer: dict[int, int] = {}
    n_hot_total = 0
    considered = _check_profile_width(profile, n_expert)
    for layer, counts in profile.layers.items():
        if int(layer) in skip_layers:
            considered -= 1
            continue
        order = expert_order(counts)
        n_hot = hot_expert_count(counts, hot_coverage)
        n_hot_by_layer[int(layer)] = int(n_hot)
        if n_hot <= 0 or n_hot >= n_expert:
            if n_hot >= n_expert:
                n_hot_total += n_expert
            continue
        n_hot_total += int(n_hot)
        plans[int(layer)] = {"order": order, "n_hot": int(n_hot)}
    return plans, n_hot_by_layer, n_hot_total, considered


def _plans_from_slots(
    chosen: dict[int, int],
    orders: dict[int, list[int]],
    n_expert: int,
    considered: int,
) -> tuple[dict[int, dict], dict[int, int], int, int]:
    """Turn a slot map into the repacker's hottest-first plans.

    ``n_hot`` of 0 is recorded and not split. ``n_hot`` of ``n_expert`` stays
    one tensor. Anything between is a hot prefix plus a cold tail.
    """
    plans: dict[int, dict] = {}
    n_hot_by_layer: dict[int, int] = {}
    n_hot_total = 0
    for layer, n_hot in sorted(chosen.items()):
        kept = int(n_hot)
        n_hot_by_layer[int(layer)] = kept
        if kept <= 0 or kept >= n_expert:
            if kept >= n_expert:
                n_hot_total += n_expert
            continue
        n_hot_total += kept
        plans[int(layer)] = {"order": list(orders[layer]), "n_hot": kept}
    return plans, n_hot_by_layer, n_hot_total, considered


def _plans_from_global_fraction(
    profile: Profile, n_expert: int, hot_coverage: float, skip_layers: frozenset[int] = frozenset()
) -> tuple[dict[int, dict], dict[int, int], int, int]:
    """Give hotter layers more of a fixed fraction of all expert slots."""
    considered = _check_profile_width(profile, n_expert)
    active = [int(layer) for layer in sorted(profile.layers) if int(layer) not in skip_layers]
    considered -= sum(1 for layer in profile.layers if int(layer) in skip_layers)
    try:
        fraction = float(hot_coverage)
    except (TypeError, ValueError) as exc:
        raise RepackError(f"hot coverage must be a fraction in (0, 1], got {hot_coverage!r}") from exc
    if not 0.0 < fraction <= 1.0:
        raise RepackError("hot coverage must be in (0, 1] when ranking-mode is global, for example 0.25")
    total_slots = n_expert * len(active)
    slots = int(round(fraction * total_slots))
    slots = max(0, min(total_slots, slots))
    chosen, orders = allocate_global_slots(profile, n_expert, slots, layers=active)
    return _plans_from_slots(chosen, orders, n_expert, considered)


def _mtp_layers(reader, arch: str) -> frozenset[int]:
    """NextN / MTP block indexes. llama-completion loads them with TENSOR_SKIP.

    Qwen4-35B-A3B has block_count 41 and nextn_predict_layers 1, so blk.40 is
    the MTP block. Its experts are never resident in a normal run, so they
    must not take VRAM budget or count as unprofiled fixed GPU bytes.
    """
    blocks = _scalar(reader, f"{arch}.block_count")
    nextn = _scalar(reader, f"{arch}.nextn_predict_layers")
    try:
        blocks = int(blocks) if blocks is not None else 0
        nextn = int(nextn) if nextn is not None else 0
    except (TypeError, ValueError):
        return frozenset()
    if blocks <= 0 or nextn <= 0 or nextn >= blocks:
        return frozenset()
    return frozenset(range(blocks - nextn, blocks))


def _expert_costs(reader, n_expert: int, skip_layers: frozenset[int] = frozenset()) -> dict[int, int]:
    """Exact on-disk bytes of one expert slice (gate + up + down, and gate_up)."""
    totals: dict[int, int] = {}
    for tensor in reader.tensors:
        name = str(tensor.name)
        if is_lookup_tensor(name) or _is_cold_tensor(name):
            continue
        layer = _expert_layer(name)
        if layer is None or layer in skip_layers:
            continue
        nbytes = int(tensor.n_bytes)
        if n_expert <= 0 or nbytes % n_expert != 0:
            raise RepackError(
                f"{name} is {nbytes} bytes, which is not divisible by n_expert={n_expert}. "
                "The expert axis is not a whole number of GGML blocks."
            )
        totals[layer] = totals.get(layer, 0) + nbytes
    return {layer: total // n_expert for layer, total in totals.items()}


def _plans_from_budget(
    reader,
    profile: Profile,
    n_expert: int,
    budget_bytes: int,
    reserve_bytes: int,
    draft_bytes: int = 0,
    skip_layers: frozenset[int] = frozenset(),
    rank_by: str = "weight_per_byte",
) -> tuple[dict[int, dict], dict[int, int], int, int, list[int]]:
    """Globally greedy hot set that never exceeds ``budget_bytes``.

    One hottest expert is reserved on every profiled layer when that set fits.
    Further experts are taken in ``rank_by`` order. ``weight_per_byte`` is the
    default packer. ``activation`` ranks the next ``(layer, expert)`` by the
    profile count so a hotter layer wins the next slot when both slices fit.
    Within a layer the chosen ids are a hottest-first prefix.
    """
    considered = _check_profile_width(profile, n_expert)
    per_expert = _expert_costs(reader, n_expert, skip_layers)
    packable: dict[int, dict] = {}
    unprofiled: list[int] = []
    for layer, per in per_expert.items():
        counts = profile.layers.get(layer)
        if counts is None:
            unprofiled.append(int(layer))
            continue
        packable[int(layer)] = {
            "per": int(per),
            "counts": counts,
            "order": expert_order(counts),
        }

    # Charge the budget the same way the GPU estimate does, before picking experts.
    # Unprofiled expert tensors stay whole on the GPU, so they are fixed cost.
    fixed = _estimate_gpu_bytes(reader, {}, n_expert, reserve_bytes, skip_layers)
    # ``hot_experts`` here is every expert tensor, because nothing is split yet.
    # Subtract the packable layers; those bytes are what the greedy loop spends.
    packable_bytes = sum(info["per"] * n_expert for info in packable.values())
    fixed_without_packable = fixed["total"] - packable_bytes + int(draft_bytes)
    if fixed_without_packable < 0:
        raise RepackError("internal: expert bytes were not part of the GPU estimate.")
    if fixed_without_packable > budget_bytes:
        draft_clause = " plus the draft model" if int(draft_bytes) > 0 else ""
        raise RepackError(
            "VRAM budget is "
            f"{budget_bytes / MIB:.3f} MiB but non-expert GPU tensors, expert layers "
            "missing from the profile, the KV/CUDA reserve"
            f"{draft_clause} already use "
            f"{fixed_without_packable / MIB:.3f} MiB. Lookup tables such as "
            "per_layer_token_embd are not included."
        )
    remaining = budget_bytes - fixed_without_packable

    chosen = {layer: n_expert if info["per"] <= 0 else 0 for layer, info in packable.items()}
    paid = {layer: info for layer, info in packable.items() if info["per"] > 0}
    one_cost = sum(info["per"] for info in paid.values())
    if paid and one_cost <= remaining:
        for layer, info in paid.items():
            chosen[layer] = 1
            remaining -= info["per"]

    def _rank(layer: int) -> tuple | None:
        info = packable[layer]
        n_hot = chosen[layer]
        if n_hot >= n_expert or info["per"] > remaining:
            return None
        expert_id = info["order"][n_hot]
        weight = max(0.0, float(info["counts"][expert_id]))
        per = info["per"]
        if rank_by == "activation":
            score = weight
        else:
            score = weight / float(per) if per > 0 else float("inf")
        return (score, weight, -layer, -int(expert_id))

    while True:
        best_layer = None
        best_key = None
        for layer in packable:
            key = _rank(layer)
            if key is None:
                continue
            if best_key is None or key > best_key:
                best_key = key
                best_layer = layer
        if best_layer is None:
            break
        chosen[best_layer] += 1
        remaining -= packable[best_layer]["per"]

    plans: dict[int, dict] = {}
    n_hot_by_layer: dict[int, int] = {}
    n_hot_total = 0
    for layer, info in packable.items():
        n_hot = int(chosen[layer])
        if n_hot <= 0:
            draft_clause = " and the draft model" if int(draft_bytes) > 0 else ""
            raise RepackError(
                f"VRAM budget cannot fit one hot expert on layer {layer} "
                f"({info['per']} bytes) after non-expert GPU tensors and the reserve"
                f"{draft_clause}. "
                "Lookup tables are not included. Refusing to exceed the budget."
            )
        n_hot_by_layer[layer] = n_hot
        n_hot_total += n_hot
        if n_hot >= n_expert:
            continue
        plans[layer] = {"order": info["order"], "n_hot": n_hot}
    return plans, n_hot_by_layer, n_hot_total, considered, unprofiled


def _estimate_gpu_bytes(
    reader,
    plans: dict[int, dict],
    n_expert: int,
    reserve_bytes: int,
    skip_layers: frozenset[int] = frozenset(),
) -> dict:
    """GPU-resident bytes: non-lookup tensors, with split layers charged for the hot slice.

    Tensors of ``skip_layers`` (the NextN/MTP block) are not loaded and are excluded.
    """
    non_expert = 0
    hot_experts = 0
    lookup = 0
    lookup_names: list[str] = []
    cold = 0
    mtp = 0
    for tensor in reader.tensors:
        name = str(tensor.name)
        nbytes = int(tensor.n_bytes)
        if skip_layers and layer_of(name) in skip_layers:
            mtp += nbytes
            continue
        if is_lookup_tensor(name):
            lookup += nbytes
            lookup_names.append(name)
            continue
        if _is_cold_tensor(name):
            cold += nbytes
            continue
        layer = _expert_layer(name)
        if layer is not None and layer in plans:
            hot_experts += _bytes_for_experts(nbytes, n_expert, int(plans[layer]["n_hot"]), name)
            continue
        if layer is not None:
            hot_experts += nbytes
            continue
        non_expert += nbytes
    total = non_expert + hot_experts + int(reserve_bytes)
    return {
        "non_expert": int(non_expert),
        "hot_experts": int(hot_experts),
        "lookup_excluded": int(lookup),
        "cold_excluded": int(cold),
        "mtp_excluded": int(mtp),
        "reserve": int(reserve_bytes),
        "total": int(total),
        "lookup_names": lookup_names,
    }


def _read_split(reader) -> dict | None:
    if not any(reader.fields.get(key) is not None for key in _SPLIT_KEYS):
        return None

    def _as_int(key: str) -> int | None:
        value = _scalar(reader, key)
        if value is None:
            return None
        return int(value)

    return {
        "no": _as_int(_SPLIT_NO),
        "count": _as_int(_SPLIT_COUNT),
        "tensors_count": _as_int(_SPLIT_TENSORS),
    }


def _sibling_shards(src: str | Path, reader) -> dict:
    """Numbered siblings of a split source and what they hold.

    The repack rewrites shard 1 only. That is correct when every sibling is
    PLE-only (llama.cpp ``is_ple_only``: just per_layer_token_embd), which is
    how unsloth ships Qwen4-35B-A3B UD quants (shard 2 is the 11 GB PLE table).
    A sibling that holds expert tensors would leave those layers unsplit and
    their bytes unaccounted, so the repack refuses it.
    """
    from tierwiseai.gguf_model import _read_gguf_header, is_ple_only, split_shard_paths

    out = {"count": 1, "ple_shards": [], "other_shards": [], "missing": []}
    info = _read_split(reader)
    count = int(info["count"]) if info and info.get("count") else 1
    out["count"] = count
    if count <= 1:
        return out
    paths = split_shard_paths(src)
    if len(paths) != count:
        return out
    for sibling in paths[1:]:
        if not sibling.is_file():
            out["missing"].append(str(sibling))
            continue
        header = _read_gguf_header(sibling)
        names = [str(t.name) for t in header["tensors"]]
        if is_ple_only(names):
            out["ple_shards"].append(str(sibling))
            continue
        experts = [name for name in names if _expert_layer(name) is not None]
        if experts:
            raise RepackError(
                f"{sibling.name} holds {len(experts)} expert tensor(s) (first: {experts[0]}). "
                "tierwise repack rewrites shard 1 only. Merge the split first with "
                "llama-gguf-split --merge, then repack the merged file."
            )
        out["other_shards"].append(str(sibling))
    return out


def _split_suffix(split_no: int, split_count: int) -> str:
    # llama.cpp: "<prefix>-%05d-of-%05d.gguf" with the file number 1-based.
    return f"-{int(split_no) + 1:05d}-of-{int(split_count):05d}.gguf"


def _decide_split(reader, dst: str | Path, n_output_tensors: int) -> dict:
    """Keep numbered split metadata only when the output name is still shard 1.

    llama-completion treats ``split.count > 1`` as a request to open
    ``<prefix>-00001-of-000NN.gguf`` siblings. A repacked file with any other
    name (the bench writes ``repack-<model>-<domain>.gguf``) must drop those
    keys or the load fails before ``--ple`` can supply the PLE shard.
    """
    info = _read_split(reader)
    if info is None:
        return {
            "input": None,
            "output": None,
            "kept": False,
            "other_shard_tensors": 0,
            "note": "",
        }
    n_input = len(reader.tensors)
    declared = info["tensors_count"]
    other = max(0, declared - n_input) if declared is not None else 0
    count = info["count"]
    output = None
    kept = False
    name = Path(dst).name
    if count is not None and int(count) > 1 and info["no"] == 0 and name.endswith(_split_suffix(0, int(count))):
        kept = True
        output = {
            "no": 0,
            "count": int(count),
            "tensors_count": other + int(n_output_tensors),
        }
    note = _PLE_NOTE
    if kept and declared is None:
        note += " The source omitted split.tensors.count, so other shards were counted as 0."
    return {
        "input": {
            "no": info["no"],
            "count": info["count"],
            "tensors_count": info["tensors_count"],
        },
        "output": output,
        "kept": kept,
        "other_shard_tensors": int(other),
        "note": note,
    }


def _write_split(writer, decision: dict) -> None:
    output = decision.get("output")
    if not output:
        return
    writer.add_uint16(_SPLIT_NO, int(output["no"]))
    writer.add_uint16(_SPLIT_COUNT, int(output["count"]))
    writer.add_int32(_SPLIT_TENSORS, int(output["tensors_count"]))


def repack_gguf(
    src: str | Path,
    dst: str | Path,
    profile: Profile,
    *,
    hot_coverage: float = 0.80,
    architecture: str | None = None,
    vram_budget_mib: float | None = None,
    vram_reserve_mib: float = DEFAULT_VRAM_RESERVE_MIB,
    draft_model: str | Path | None = None,
    draft_vram_mib: float | None = None,
    draft_max: int = 1,
    ranking_mode: str = RANKING_PER_LAYER,
) -> dict:
    """Permute experts hot-first and split each expert tensor into hot and cold.

    ``vram_budget_mib``, when set, overrides ``hot_coverage``. The CLI rejects
    passing both flags; this function lets the budget win so a caller that
    still has the coverage default packs to the budget. A draft reservation is
    subtracted with the non-expert weights and the KV reserve before hot
    experts are packed.

    ``ranking_mode`` ``per-layer`` is the default. ``global`` ranks
    ``(layer, expert)`` pairs by activation count. Under a coverage fraction
    that fraction is a share of all expert slots. Under a VRAM budget the
    same ranking replaces weight-per-byte, and the byte cap and the one-expert
    minimum still apply.
    """
    if ranking_mode not in RANKING_MODES:
        raise RepackError(
            f"ranking mode must be {RANKING_PER_LAYER} or {RANKING_GLOBAL}, got {ranking_mode!r}"
        )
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
    mtp_layers = _mtp_layers(reader, arch)
    shards = _sibling_shards(src, reader)

    reserve_bytes = _mib_to_bytes(vram_reserve_mib, "vram reserve")
    packing = "hot-coverage"
    budget_bytes = None
    unprofiled: list[int] = []
    if vram_budget_mib is not None:
        packing = "vram-budget"
        budget_bytes = _mib_to_bytes(vram_budget_mib, "vram budget")
        if budget_bytes <= 0:
            raise RepackError("vram budget must be greater than 0 MiB.")
        if reserve_bytes >= budget_bytes:
            raise RepackError(
                f"vram reserve ({float(vram_reserve_mib):.3f} MiB) leaves no room inside "
                f"the {float(vram_budget_mib):.3f} MiB budget."
            )
        if reserve_bytes + draft_bytes >= budget_bytes:
            raise RepackError(
                f"vram reserve ({float(vram_reserve_mib):.3f} MiB) plus the draft model "
                f"({draft_bytes / MIB:.3f} MiB) leave no room inside "
                f"the {float(vram_budget_mib):.3f} MiB budget."
            )
        plans, n_hot_by_layer, n_hot_total, considered, unprofiled = _plans_from_budget(
            reader,
            profile,
            n_expert,
            budget_bytes,
            reserve_bytes,
            draft_bytes,
            mtp_layers,
            rank_by="activation" if ranking_mode == RANKING_GLOBAL else "weight_per_byte",
        )
    elif ranking_mode == RANKING_GLOBAL:
        plans, n_hot_by_layer, n_hot_total, considered = _plans_from_global_fraction(
            profile, n_expert, hot_coverage, mtp_layers
        )
    else:
        plans, n_hot_by_layer, n_hot_total, considered = _plans_from_coverage(
            profile, n_expert, hot_coverage, mtp_layers
        )

    if not plans:
        if packing == "vram-budget":
            raise RepackError("VRAM budget fits every expert. Nothing to split.")
        raise RepackError("No layer has a hot set smaller than n_expert. Nothing to split.")

    pieces = _plan_pieces(reader, plans, n_expert)
    split = _decide_split(reader, dst, len(pieces))
    gpu = _estimate_gpu_bytes(reader, plans, n_expert, reserve_bytes, mtp_layers)
    if budget_bytes is not None and gpu["total"] + draft_bytes > budget_bytes:
        raise RepackError(
            "internal: packing used "
            f"{gpu['total'] + draft_bytes} bytes, over the {budget_bytes}-byte VRAM budget."
        )

    writer = GGUFWriter(str(dst), arch)
    try:
        # Pad tensor data the same way the source located it. The copied
        # general.alignment key is what llama.cpp will use to find bytes.
        writer.data_alignment = int(reader.alignment)
        _copy_metadata(reader, writer, arch, GGUFValueType, drop=_SPLIT_KEYS)
        _write_split(writer, split)
        writer.add_uint32("general.tierwise_expert_split", 1)

        for piece in pieces:
            _declare(writer, piece)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        _write_pieces(writer, pieces)
    finally:
        writer.close()

    layers_out = {}
    for index, plan in sorted(plans.items()):
        coverage, _mass = _layer_hot_coverage(profile.layers[index], plan["n_hot"])
        layers_out[str(index)] = {
            "n_hot": plan["n_hot"],
            "order": list(plan["order"]),
            "coverage": float(coverage),
        }
    note = (
        "Hot experts occupy the low ids after this permutation. "
        "Router rows were permuted with them. This is not a measured speedup. "
        "estimated_gpu_mib is non-expert GPU tensors plus hot expert bytes plus the "
        "KV and CUDA reserve. Lookup tables such as per_layer_token_embd are excluded. "
        "Cold experts are cold_compute_tier cpu_ram: they stay in system RAM and are "
        "not staged through GPU host fallback. A draft reservation is outside "
        "estimated_gpu_mib, so estimated_gpu_mib + draft_vram_mib stays within the budget."
    )
    if split["input"] is not None and split["note"]:
        note = f"{note} {split['note']}"
    if mtp_layers:
        note = (
            f"{note} NextN/MTP block(s) {sorted(int(i) for i in mtp_layers)} are copied unsplit and are "
            "not charged to the VRAM budget, because llama-completion skips them unless an MTP draft is loaded."
        )
    if shards["missing"]:
        note = f"{note} Missing split shard(s): {', '.join(shards['missing'])}."
    split_out = None
    if split["input"] is not None:
        split_out = {
            "input": split["input"],
            "output": split["output"],
            "kept": bool(split["kept"]),
            "other_shard_tensors": int(split["other_shard_tensors"]),
            "note": split["note"],
        }
    per_expert = _expert_costs(reader, n_expert, mtp_layers)
    total_expert = sum(int(per) * n_expert for per in per_expert.values())
    hot_expert_bytes = int(gpu["hot_experts"])
    cold_expert_bytes = max(0, total_expert - hot_expert_bytes)
    used = _scalar(reader, f"{arch}.expert_used_count")
    try:
        n_used = int(used) if used is not None else 1
    except (TypeError, ValueError):
        n_used = 1
    cold_estimate = estimate_cold_expert_execution(
        expert_bytes=hot_expert_bytes + cold_expert_bytes,
        hot_expert_bytes=hot_expert_bytes,
        n_expert=n_expert,
        n_expert_used=max(1, n_used),
        draft_max=draft_max,
    )
    return {
        "schema": "tierwiseai.repack.v1",
        "source": str(src),
        "dest": str(dst),
        "architecture": arch,
        "n_expert": n_expert,
        "packing": packing,
        "ranking_mode": ranking_mode,
        "hot_coverage": None if packing == "vram-budget" else float(hot_coverage),
        "vram_budget_mib": None if vram_budget_mib is None else float(vram_budget_mib),
        "vram_reserve_mib": float(vram_reserve_mib),
        "effective_hot_coverage": float(_effective_hot_coverage(profile, n_hot_by_layer)),
        "estimated_gpu_mib": gpu["total"] / MIB,
        "gpu_bytes": {
            "non_expert": gpu["non_expert"],
            "hot_experts": gpu["hot_experts"],
            "lookup_excluded": gpu["lookup_excluded"],
            "cold_excluded": gpu["cold_excluded"],
            "mtp_excluded": gpu["mtp_excluded"],
            "reserve": gpu["reserve"],
            "total": gpu["total"],
        },
        "lookup_tensors_excluded": list(gpu["lookup_names"]),
        "n_hot_total": int(n_hot_total),
        "n_experts_total": int(n_expert * considered),
        "layers": layers_out,
        "layer_n_hot": {str(i): int(n) for i, n in sorted(n_hot_by_layer.items())},
        "unprofiled_expert_layers": [int(i) for i in sorted(unprofiled)],
        "split": split_out,
        "shards": shards,
        "ple_args": list(shards["ple_shards"]),
        "mtp_layers": sorted(int(i) for i in mtp_layers),
        "draft_vram_mib": float(resolved_draft_mib),
        "draft_model": draft_name,
        "cold_compute_tier": "cpu_ram",
        "cold_compute_mode": cold_estimate["cold_compute_mode"],
        "estimated_cold_expert_bytes": cold_estimate["estimated_cold_expert_bytes"],
        "estimated_hot_fraction": cold_estimate["estimated_hot_fraction"],
        "estimated_gpu_bytes": int(gpu["total"]),
        "non_expert_gpu_bytes": int(gpu["non_expert"]),
        "cold_expert_estimate": cold_estimate,
        "note": note,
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


def _copy_metadata(reader, writer, arch: str, value_type, *, drop: frozenset[str] | set[str] | None = None) -> None:
    skipped = drop or set()
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in skipped:
            continue
        vtype = field.types[0]
        value = field.contents()
        if vtype == value_type.ARRAY:
            writer.add_key_value(key, value, vtype, field.types[-1])
        else:
            writer.add_key_value(key, value, vtype)
    # arch is used by the writer constructor; kept for the caller.
    del arch
