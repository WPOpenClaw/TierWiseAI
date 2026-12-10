"""Per-domain MoE expert activation heatmaps and tier packing.

The heatmap file is a JSON object of domains. Each domain maps an expert id
to an activation percent in ``[0, 100]``:

    {"physics": {"expert_42": 81.2, "expert_17": 77.4}}

``expert_<id>`` is the flat key. ``L<layer>.expert_<id>`` is the per-layer
key, used when a trace names a layer and the caller asks for per-layer keys.
Saving sorts each domain by score, highest first.

``build`` turns JSONL, CSV/TSV, and llama.cpp-style router lines into one
domain whose percents are that expert's share of observed activation mass
(they sum to about 100). A hand-written file may instead store independent
rates, such as "selected on 81.2% of tokens", and does not have to sum to 100.
``place`` treats the numbers as relative mass either way.

Packing walks experts from hottest to coldest and puts each one in the first
tier that still has room: L1, then L2, then the rest. The usual chain is
``4080 -> R9700 -> RAM -> NVMe``. This does not rewrite ``-ot``. llama-server
still receives one comma-separated ``-ot`` list of whole expert tensors.

Nothing here is a tokens/s measurement. Tier sizes are the budgets you pass,
published spec-table ``memory_gb`` values, or probed capacities.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from tierwiseai.concentration import classify_layer, gini, top_share
from tierwiseai.errors import UserFacingError
from tierwiseai.io_util import dump_json
from tierwiseai.specs import load_specs, match_gpu
from tierwiseai.textio import read_text
from tierwiseai.units import GIB, MIB

_EXPERT_KEY = re.compile(r"^(?:L(\d+)\.)?expert_(\d+)$")
_DOMAIN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_TIER_TOKEN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_+-]*)(?::(.+))?$")
_SIZE = re.compile(r"^(\d+(?:\.\d+)?)(KiB|MiB|GiB|TiB)?$", re.IGNORECASE)
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")

_LKEY = re.compile(r"\bL(\d+)\.expert_(\d+)\b", re.IGNORECASE)
_ETOK = re.compile(r"\bexpert_(\d+)\b", re.IGNORECASE)
_ELIST = re.compile(
    r"\bexperts\s*[:=]\s*\[?\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]?",
    re.IGNORECASE,
)
_ESINGLE = re.compile(r"\bexpert(?:_id)?\s*[=:# ]\s*(\d+)\b", re.IGNORECASE)
_WEIGHT = re.compile(r"\b(?:weight|prob|score)\s*[=:]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_LAYER_WORD = re.compile(r"\b(?:layer|il)\s*[=:]?\s*(\d+)\b", re.IGNORECASE)
_BLK = re.compile(r"\bblk\.(\d+)\b", re.IGNORECASE)

_LAYER_COLUMNS = {"layer", "il", "blk", "block"}
_EXPERT_COLUMNS = {"expert", "expert_id", "expertid", "id"}
_WEIGHT_COLUMNS = {"count", "weight", "score", "prob", "n", "freq", "hits"}

# Short CLI names for spec-table GPUs. memory_gb from that row is a published
# card size, used only when a tier omits an explicit capacity.
_SPEC_BY_SLUG = {
    "4080": "rtx-4080-super",
    "4080s": "rtx-4080-super",
    "4080super": "rtx-4080-super",
    "rtx4080": "rtx-4080-super",
    "rtx4080super": "rtx-4080-super",
    "r9700": "radeon-ai-pro-r9700",
    "3060": "rtx-3060-laptop",
    "3090": "rtx-3090",
    "5090": "rtx-5090",
}
_SLUG_BY_SPEC = {
    "rtx-4080-super": "4080",
    "radeon-ai-pro-r9700": "r9700",
    "rtx-3060-laptop": "3060",
    "rtx-3090": "3090",
    "rtx-5090": "5090",
}
# Lower rank is earlier in L1 -> L2 -> ... Hardware-derived tiers use this
# order, then RAM, then NVMe. Unknown GPUs keep probe order among themselves.
_RANK = {
    "4080": 0,
    "4080s": 0,
    "4080super": 0,
    "rtx4080": 0,
    "rtx4080super": 0,
    "5090": 1,
    "3090": 2,
    "3060": 3,
    "r9700": 4,
    "ram": 20,
    "cpu": 20,
    "dram": 20,
    "nvme": 30,
    "disk": 30,
    "ssd": 30,
}
_UNITS = {"kib": 1024, "mib": MIB, "gib": GIB, "tib": 1024 * GIB}

PLACEMENT_NOTE = (
    "Expert packing uses heatmap activation mass and the capacities below. "
    "It does not change llama-server -ot placement. The plan still emits one "
    "comma-separated -ot list of whole expert tensors. Capacities are requested "
    "budgets, spec-table memory sizes, or probed totals. They are not a tokens/s result."
)


class HeatmapError(UserFacingError):
    """A heatmap file, trace, or tier list the CLI should print and exit on."""


@dataclass(frozen=True)
class Tier:
    name: str
    capacity_bytes: int
    kind: str
    source: str


@dataclass(frozen=True)
class Observation:
    experts: tuple[tuple[int | None, int, float], ...]
    domain: str | None = None


def parse_expert_key(key: str) -> tuple[int | None, int]:
    """Return ``(layer, expert_id)``. ``layer`` is None for a flat key."""
    match = _EXPERT_KEY.fullmatch(str(key).strip())
    if not match:
        raise HeatmapError(
            f"expert key {key!r} is not expert_<id> or L<layer>.expert_<id>"
        )
    layer = int(match.group(1)) if match.group(1) is not None else None
    return layer, int(match.group(2))


def expert_key(layer: int | None, expert_id: int) -> str:
    if expert_id < 0:
        raise HeatmapError(f"expert id {expert_id} is negative")
    if layer is None:
        return f"expert_{expert_id}"
    if layer < 0:
        raise HeatmapError(f"layer {layer} is negative")
    return f"L{layer}.expert_{expert_id}"


def sort_experts(experts: dict[str, float]) -> dict[str, float]:
    """Highest activation first. Equal scores break ties by key."""
    ordered = sorted(experts.items(), key=lambda item: (-float(item[1]), item[0]))
    return {key: float(score) for key, score in ordered}


def validate_heatmap(data: object) -> dict[str, dict[str, float]]:
    """Return a sorted copy of a ``{domain: {expert_key: percent}}`` document."""
    if not isinstance(data, dict) or not data:
        raise HeatmapError(
            "a heatmap is a JSON object of domains, each mapping expert_<id> to a percent"
        )
    out: dict[str, dict[str, float]] = {}
    for domain, experts in data.items():
        name = str(domain)
        if not _DOMAIN.fullmatch(name):
            raise HeatmapError(
                f"domain {name!r} must start with a letter and use only letters, digits, '_' and '-'"
            )
        if not isinstance(experts, dict):
            raise HeatmapError(f"domain {name!r} must be an object of expert keys")
        cleaned: dict[str, float] = {}
        for key, raw in experts.items():
            parse_expert_key(str(key))
            score = _as_percent(raw, what=f"{name}.{key}")
            cleaned[str(key)] = score
        out[name] = sort_experts(cleaned)
    return out


def load_heatmap(path: str | Path) -> dict[str, dict[str, float]]:
    src = Path(path)
    if not src.is_file():
        raise HeatmapError(f"heatmap not found: {src}")
    try:
        data = json.loads(read_text(src))
    except json.JSONDecodeError as exc:
        raise HeatmapError(f"{src}: heatmap is not JSON ({exc})") from exc
    try:
        return validate_heatmap(data)
    except HeatmapError as exc:
        raise HeatmapError(f"{src}: {exc}") from exc


def save_heatmap(path: str | Path, heatmap: dict) -> None:
    dump_json(path, validate_heatmap(heatmap))


def build_heatmap(
    paths: list[str | Path],
    domain: str,
    *,
    per_layer: bool = False,
) -> tuple[dict[str, dict[str, float]], dict]:
    """Aggregate traces into one domain of activation-mass percents.

    Each expert's percent is ``100 * mass / total_mass``, rounded to 4
    decimal places. Flat keys sum across layers. Per-layer keys keep the
    layer when the trace recorded one and ``per_layer`` is set.
    """
    if not _DOMAIN.fullmatch(domain):
        raise HeatmapError(f"domain {domain!r} is not a usable name")
    if not paths:
        raise HeatmapError("build needs at least one trace file")
    mass: dict[str, float] = {}
    records = 0
    skipped = 0
    for path in paths:
        observations, file_skipped = read_observations(path)
        skipped += file_skipped
        for obs in observations:
            if obs.domain is not None and obs.domain != domain:
                continue
            if not obs.experts:
                continue
            records += 1
            for layer, expert_id, weight in obs.experts:
                if weight < 0:
                    raise HeatmapError(f"{path}: negative expert weight {weight}")
                if weight == 0:
                    continue
                key = expert_key(layer if per_layer else None, expert_id)
                mass[key] = mass.get(key, 0.0) + weight
    if records == 0 or sum(mass.values()) <= 0:
        raise HeatmapError(
            f"no expert activations for domain {domain!r}. "
            "Traces can be JSONL, CSV/TSV, or llama.cpp router lines."
        )
    heatmap = {domain: _share(mass)}
    stats = {"records": records, "skipped_lines": skipped, "files": len(paths)}
    return heatmap, stats


def merge_heatmaps(*maps: dict, replace: bool = False) -> dict[str, dict[str, float]]:
    """Union domains. Later files update a domain without dropping the others.

    With ``replace=False`` (the default), an expert key in a later file
    overwrites that key and experts only in the earlier file stay. Their
    percents are not re-normalized. With ``replace=True``, a later file
    replaces the whole domain and still leaves domains it does not mention.
    """
    if not maps:
        raise HeatmapError("merge needs at least one heatmap")
    out: dict[str, dict[str, float]] = {}
    for raw in maps:
        heatmap = validate_heatmap(raw)
        for domain, experts in heatmap.items():
            if domain not in out or replace:
                out[domain] = dict(experts)
            else:
                combined = dict(out[domain])
                combined.update(experts)
                out[domain] = combined
            out[domain] = sort_experts(out[domain])
    return out


def model_slug(model: str) -> str:
    """Filesystem- and domain-safe stem of a GGUF path.

    ``Path`` on Linux does not split Windows backslashes, so this normalizes
    separators before taking the stem.
    """
    text = str(model).replace("\\", "/")
    stem = text.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    if not slug or not slug[0].isalpha():
        slug = "m_" + slug
    if len(slug) > 40:
        slug = slug[:40].rstrip("_")
    if not slug or not _DOMAIN.fullmatch(slug):
        return "model"
    return slug


def qualified_domain(slug: str, domain: str) -> str:
    """``<model>__<domain>`` that still fits the heatmap domain pattern."""
    if not _DOMAIN.fullmatch(domain):
        raise HeatmapError(f"domain {domain!r} is not a usable name")
    joiner = "__"
    name = f"{slug}{joiner}{domain}"
    if len(name) > 63:
        room = 63 - len(joiner) - len(domain)
        if room < 1:
            raise HeatmapError(f"domain {domain!r} is too long to qualify with a model")
        name = f"{slug[:room].rstrip('_')}{joiner}{domain}"
    if not _DOMAIN.fullmatch(name):
        raise HeatmapError(f"qualified domain {name!r} is not a usable name")
    return name


def heatmap_from_layer_counts(layers: dict, domain: str) -> dict[str, dict[str, float]]:
    """Turn per-layer expert counts into one domain of ``L<layer>.expert_<id>`` shares.

    A zero count is kept so a layer's expert vector stays complete for
    concentration. Layers absent from ``layers`` are not invented: an MCT1
    trace only lists layers whose experts were in the MoE cache.
    Shares are ``100 * count / positive_mass`` and sum to about 100.
    """
    if not _DOMAIN.fullmatch(domain):
        raise HeatmapError(f"domain {domain!r} is not a usable name")
    mass: dict[str, float] = {}
    for raw_layer, counts in layers.items():
        layer = int(raw_layer)
        if layer < 0:
            raise HeatmapError(f"layer {layer} is negative")
        for expert_id, raw in enumerate(counts):
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise HeatmapError(f"layer {layer} expert {expert_id} count is not a number") from exc
            if not math.isfinite(value) or value < 0:
                value = 0.0
            key = expert_key(layer, expert_id)
            mass[key] = mass.get(key, 0.0) + value
    total = sum(value for value in mass.values() if value > 0)
    if total <= 0:
        raise HeatmapError(
            f"no expert activations for domain {domain!r}. "
            "The capture recorded no selected experts."
        )
    shares = {
        key: (round(100.0 * value / total, 4) if value > 0 else 0.0)
        for key, value in mass.items()
    }
    return {domain: sort_experts(shares)}


def domain_activation_summary(experts: dict[str, float]) -> dict:
    """Top layers, hottest expert, and concentration for one domain map.

    Gini and the top-20% share use the saved percents. Per-layer keys are
    summed into layers. Flat ``expert_<id>`` keys have no layer.
    """
    parsed = {str(key): float(score) for key, score in experts.items()}
    ordered = sort_experts(parsed)
    scores = list(ordered.values())
    n = len(scores)
    k = max(1, math.ceil(0.20 * n)) if n else 0
    layer_map: dict[int, dict[int, float]] = {}
    flat_keys = 0
    for key, score in ordered.items():
        layer, expert_id = parse_expert_key(key)
        if layer is None:
            flat_keys += 1
            continue
        layer_map.setdefault(layer, {})[expert_id] = score
    classes = {"skewed": 0, "spread": 0, "empty": 0, "unknown": 0}
    layer_mass: dict[int, float] = {}
    for layer, mapping in layer_map.items():
        width = max(mapping) + 1 if mapping else 0
        vector = [mapping.get(index, 0.0) for index in range(width)]
        classes[classify_layer(vector)] += 1
        layer_mass[layer] = round(sum(vector), 4)
    top_layers = [
        {"layer": layer, "score": score}
        for layer, score in sorted(layer_mass.items(), key=lambda item: (-item[1], item[0]))[:5]
    ]
    hottest = None
    if ordered:
        key, score = next(iter(ordered.items()))
        hottest = {"id": key, "score": score}
    return {
        "gini": round(gini(scores), 4) if scores else 0.0,
        "top_share": round(top_share(scores, k), 4) if k else 0.0,
        "top_fraction": 0.2,
        "layers_observed": len(layer_map),
        "flat_keys": flat_keys,
        "skewed_layers": classes["skewed"],
        "spread_layers": classes["spread"],
        "empty_layers": classes["empty"],
        "top_layers": top_layers,
        "hottest": hottest,
    }


def load_routing_capture(path: str | Path, domain: str) -> tuple[dict[str, dict[str, float]], str]:
    """Read an MCT1 trace or an imatrix GGUF into one per-layer heatmap domain."""
    src = Path(path)
    if not src.is_file():
        raise HeatmapError(f"capture not found: {src}")
    try:
        magic = src.read_bytes()[:4]
    except OSError as exc:
        raise HeatmapError(f"{src}: {exc}") from exc
    from tierwiseai.imatrix import profile_from_imatrix, profile_from_trace
    from tierwiseai.trace import TraceError

    try:
        if magic == b"MCT1":
            profile = profile_from_trace(src, name=domain)
            kind = "mct1"
        elif magic == b"GGUF":
            profile = profile_from_imatrix(src, name=domain)
            kind = "imatrix"
        else:
            raise HeatmapError(
                f"{src}: expected an MCT1 trace or an imatrix GGUF, not {magic!r}"
            )
        built = heatmap_from_layer_counts(profile.layers, domain)
    except HeatmapError:
        raise
    except (TraceError, UserFacingError, OSError, ValueError) as exc:
        raise HeatmapError(f"{src}: {exc}") from exc
    return built, kind


def _fragment_records(capture_root: Path) -> list[tuple[str, str, int, str, dict[str, float]]]:
    """``(slug, model, bytes, domain, experts)`` from ``<root>/<slug>/<domain>.json``."""
    if not capture_root.is_dir():
        return []
    records = []
    for slug_dir in sorted(path for path in capture_root.iterdir() if path.is_dir()):
        meta: dict = {}
        meta_path = slug_dir / "meta.json"
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, dict):
                meta = loaded
        try:
            nbytes = int(meta.get("bytes") or 0)
        except (TypeError, ValueError):
            nbytes = 0
        model = str(meta.get("model") or slug_dir.name)
        for frag in sorted(slug_dir.glob("*.json")):
            if frag.name == "meta.json":
                continue
            try:
                heatmap = load_heatmap(frag)
            except HeatmapError:
                continue
            for domain, experts in heatmap.items():
                records.append((slug_dir.name, model, nbytes, domain, experts))
    return records


def assemble_heatmap_captures(capture_root: str | Path, *, into: str | Path | None = None) -> dict:
    """Merge per-model fragments into one heatmap.

    The bare domain name is the capture from the largest model (file bytes,
    then slug). When another model also captured that domain, its map is kept
    under ``<slug>__<domain>`` so the layers can still be compared.
    An empty capture directory returns an empty dict and does not write a file.
    """
    root = Path(capture_root)
    grouped: dict[str, list[tuple[int, str, dict[str, float]]]] = {}
    for slug, _model, nbytes, domain, experts in _fragment_records(root):
        grouped.setdefault(domain, []).append((nbytes, slug, experts))
    if not grouped:
        return {}
    out: dict[str, dict[str, float]] = {}
    for domain, items in grouped.items():
        items.sort(key=lambda item: (-item[0], item[1]))
        out[domain] = dict(items[0][2])
        if len(items) == 1:
            continue
        for _nbytes, slug, experts in items[1:]:
            out[qualified_domain(slug, domain)] = dict(experts)
    ordered = {name: out[name] for name in sorted(out, key=lambda name: ("__" in name, name))}
    heatmap = validate_heatmap(ordered)
    if into is not None:
        save_heatmap(into, heatmap)
    return heatmap


def import_routing_capture(
    path: str | Path,
    domain: str,
    *,
    model: str,
    capture_root: str | Path,
    into: str | Path,
    nbytes: int = 0,
) -> dict[str, dict[str, float]]:
    """Store one capture as a fragment and rebuild ``into``.

    The fragment keeps the bare domain and the per-layer keys. Rebuilding
    applies the largest-model rule across every fragment already on disk.
    """
    built, kind = load_routing_capture(path, domain)
    if domain not in built:
        raise HeatmapError(f"capture produced no domain {domain!r}")
    slug = model_slug(model)
    dest = Path(capture_root) / slug
    dest.mkdir(parents=True, exist_ok=True)
    save_heatmap(dest / f"{domain}.json", {domain: built[domain]})
    meta_path = dest / "meta.json"
    meta: dict = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            meta = loaded
    sources = meta.get("source")
    if not isinstance(sources, dict):
        sources = {}
    sources[domain] = kind
    meta["model"] = str(model)
    meta["bytes"] = int(nbytes)
    meta["source"] = sources
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return assemble_heatmap_captures(capture_root, into=into)


def parse_blend(spec: str) -> list[tuple[str, float]]:
    """``physics`` or ``physics=0.6,code=0.4``. Weights must be positive."""
    text = spec.strip()
    if not text:
        raise HeatmapError("domain spec is empty")
    parts = [part.strip() for part in text.split(",") if part.strip()]
    parsed: list[tuple[str, float]] = []
    for part in parts:
        if "=" in part:
            name, raw_weight = part.split("=", 1)
            name = name.strip()
            try:
                weight = float(raw_weight.strip())
            except ValueError as exc:
                raise HeatmapError(f"domain weight {part!r} is not a number") from exc
        else:
            name = part
            weight = 1.0
        if not _DOMAIN.fullmatch(name):
            raise HeatmapError(f"domain {name!r} is not a usable name")
        if not math.isfinite(weight) or weight <= 0:
            raise HeatmapError(f"domain weight for {name} must be positive")
        parsed.append((name, weight))
    if not parsed:
        raise HeatmapError("domain spec is empty")
    return parsed


def resolve_scores(heatmap: dict, domain_spec: str) -> tuple[dict[str, float], dict[str, float]]:
    """Blend domains into one score map. Missing experts count as 0.

    Weights are normalized so ``physics=3,code=2`` matches ``0.6`` and ``0.4``.
    The returned scores stay on the same 0–100 scale as a weighted average.
    """
    heatmap = validate_heatmap(heatmap)
    blend = parse_blend(domain_spec)
    missing = [name for name, _weight in blend if name not in heatmap]
    if missing:
        known = ", ".join(heatmap) or "(none)"
        raise HeatmapError(f"heatmap has no domain {', '.join(missing)}. Known domains: {known}")
    total_w = sum(weight for _name, weight in blend)
    norm = {name: weight / total_w for name, weight in blend}
    keys: list[str] = []
    seen: set[str] = set()
    for name in norm:
        for key in heatmap[name]:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    scores: dict[str, float] = {}
    for key in keys:
        score = sum(norm[name] * float(heatmap[name].get(key, 0.0)) for name in norm)
        if score > 0:
            scores[key] = round(score, 4)
    if not scores:
        raise HeatmapError(f"domain {domain_spec!r} has no positive activation mass")
    return sort_experts(scores), norm


def parse_tiers(spec: str, specs: dict | None = None) -> list[Tier]:
    """Parse ``4080:16,r9700:64,ram:200,nvme:1000``.

    A bare number is GiB (1024^3). ``MiB`` and ``GiB`` suffixes are accepted.
    A known GPU name without a size takes ``memory_gb`` from the spec table
    as a GiB budget (4080 is 16, one R9700 is 32). RAM and NVMe need a size.
    """
    text = spec.strip()
    if not text:
        raise HeatmapError(
            "tiers are empty. Example: --tiers 4080:16,r9700:64,ram:200,nvme:1000"
        )
    table = None
    tiers: list[Tier] = []
    seen: set[str] = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        match = _TIER_TOKEN.fullmatch(token)
        if not match:
            raise HeatmapError(f"tier {token!r} is not name or name:GiB")
        name, raw_size = match.group(1), match.group(2)
        if name.lower() in seen:
            raise HeatmapError(f"tier {name} is listed twice")
        seen.add(name.lower())
        if raw_size is None:
            if table is None:
                table = specs if specs is not None else load_specs()
            capacity = _spec_bytes(_slug(name), table)
            if capacity is None:
                raise HeatmapError(
                    f"tier {name!r} needs a capacity in GiB, for example {name}:16. "
                    "RAM and NVMe are not in the GPU spec table."
                )
            source = "spec-table"
        else:
            capacity = _parse_capacity(raw_size, what=name)
            source = "cli"
        tiers.append(Tier(name=name, capacity_bytes=capacity, kind=tier_kind(name), source=source))
    if not tiers:
        raise HeatmapError("tiers are empty")
    return tiers


def tiers_from_hardware(hardware: dict, specs: dict | None = None) -> list[Tier]:
    """L1..Ln from a probe: GPU pools, then RAM, then NVMe.

    The same spec id shares one tier and its VRAM is summed (two R9700s are
    one ``r9700`` pool). Order is 4080, other known NVIDIA ids, R9700, any
    other GPU in probe order, RAM, NVMe. A laptop with one GPU and no NVMe
    simply has fewer tiers. Sizes are probed totals, not free VRAM after KV.
    """
    table = specs if specs is not None else load_specs()
    groups: dict[str, dict] = {}
    for index, gpu in enumerate(hardware.get("gpus") or []):
        matched = match_gpu(gpu, table)
        spec_id = matched.get("spec_id")
        slug = _SLUG_BY_SPEC.get(spec_id) if spec_id else None
        if slug:
            name = slug
        else:
            name = str(gpu.get("llama_device") or _slug(str(gpu.get("name") or f"gpu{index}")))
        total = gpu.get("vram_total_mib")
        if not total:
            raise HeatmapError(f"GPU {gpu.get('name') or name!r} has no vram_total_mib")
        slot = groups.get(name)
        if slot is None:
            groups[name] = {"bytes": 0, "index": index, "kind": "gpu"}
        groups[name]["bytes"] += int(total) * MIB
    ram = (hardware.get("ram") or {}).get("total_bytes")
    if ram:
        groups["ram"] = {"bytes": int(ram), "index": 10_000, "kind": "ram"}
    nvme_bytes = 0
    disks = list(hardware.get("nvme") or [])
    if not disks:
        disks = [disk for disk in (hardware.get("disks") or []) if disk.get("kind") == "nvme"]
    for disk in disks:
        nvme_bytes += int(disk.get("size_bytes") or 0)
    if nvme_bytes > 0:
        groups["nvme"] = {"bytes": nvme_bytes, "index": 20_000, "kind": "nvme"}
    if not groups:
        raise HeatmapError("hardware has no GPU, RAM, or NVMe capacity to place experts into")

    def sort_key(item: tuple[str, dict]) -> tuple[int, int]:
        name, slot = item
        return (_rank(name, slot["kind"]), int(slot["index"]))

    tiers = []
    for name, slot in sorted(groups.items(), key=sort_key):
        tiers.append(
            Tier(
                name=name,
                capacity_bytes=int(slot["bytes"]),
                kind=slot["kind"],
                source="hardware",
            )
        )
    return tiers


def place_experts(
    heatmap: dict,
    domain: str,
    tiers: list[Tier],
    *,
    expert_bytes: int | None = None,
    expert_mib: float | None = None,
    expert_bytes_for=None,
) -> dict:
    """Pack hottest experts first into ``tiers`` in list order.

    Each expert takes the first tier with room for its footprint. An expert
    that fits in no remaining tier is reported as overflow and is left out of
    the cumulative coverage of the tiers.
    """
    if not tiers:
        raise HeatmapError("place needs at least one tier")
    scores, blend = resolve_scores(heatmap, domain)
    if expert_mib is not None:
        if expert_mib <= 0:
            raise HeatmapError("--expert-mib must be positive")
        expert_bytes = int(round(float(expert_mib) * MIB))
    if expert_bytes is not None and expert_bytes <= 0:
        raise HeatmapError("expert footprint must be positive")
    if expert_bytes is None and expert_bytes_for is None:
        raise HeatmapError("place needs --expert-mib or a model to derive one expert's bytes")

    total = sum(scores.values())
    remaining = [tier.capacity_bytes for tier in tiers]
    buckets: list[list[dict]] = [[] for _tier in tiers]
    overflow: list[dict] = []
    for key, score in scores.items():
        # An explicit footprint wins. Otherwise each key asks the model.
        if expert_bytes is not None:
            need = int(expert_bytes)
        else:
            need = int(expert_bytes_for(key))
        if need <= 0:
            raise HeatmapError(f"{key} has no positive footprint")
        placed = False
        for index, tier in enumerate(tiers):
            if remaining[index] >= need:
                remaining[index] -= need
                buckets[index].append({"id": key, "score": score, "bytes": need})
                placed = True
                break
        if not placed:
            overflow.append({"id": key, "score": score, "bytes": need})

    running = 0.0
    tier_rows = []
    for index, tier in enumerate(tiers):
        used = tier.capacity_bytes - remaining[index]
        mass = sum(item["score"] for item in buckets[index])
        running += mass
        tier_rows.append(
            {
                "level": index + 1,
                "name": tier.name,
                "kind": tier.kind,
                "source": tier.source,
                "capacity_bytes": tier.capacity_bytes,
                "used_bytes": used,
                "free_bytes": remaining[index],
                "experts": buckets[index],
                "activation_pct": _pct(mass, total),
                "cumulative_activation_pct": _pct(running, total),
            }
        )
    return {
        "schema": "tierwiseai.heatmap.placement.v1",
        "estimate": True,
        "note": PLACEMENT_NOTE,
        "domain": domain,
        "blend": blend,
        "expert_bytes": expert_bytes,
        "tiers": tier_rows,
        "overflow": overflow,
        "unplaced_activation_pct": _pct(sum(item["score"] for item in overflow), total),
    }


def footprint_from_model(model, key: str) -> int:
    """Bytes for one expert id.

    A flat key is the sum across layers (``model.expert_bytes / n_expert``).
    A per-layer key is that layer's tensor bytes divided by ``n_expert``.
    """
    layer, _expert_id = parse_expert_key(key)
    if layer is None:
        n_expert = int(getattr(model, "n_expert", 0) or 0)
        total = int(getattr(model, "expert_bytes", 0) or 0)
        if n_expert <= 0 or total <= 0:
            raise HeatmapError(
                "model metadata has no per-expert size. Pass --expert-mib."
            )
        return total // n_expert
    layers = getattr(model, "layers", {}) or {}
    shape = layers.get(layer)
    if shape is None:
        raise HeatmapError(f"model has no layer {layer} for {key}. Pass --expert-mib.")
    n_expert = int(getattr(shape, "n_expert", 0) or 0)
    total = int(getattr(shape, "expert_bytes", 0) or 0)
    if n_expert <= 0 or total <= 0:
        raise HeatmapError(f"model layer {layer} has no per-expert size. Pass --expert-mib.")
    return total // n_expert


def write_heatmap_seed(
    path: str | Path,
    heatmap: dict,
    domain: str,
    *,
    n_layers: int | None = None,
    hot_coverage: float | None = None,
) -> int:
    """Write ``layer expert score`` lines for ``--moe-cache-seed``.

    Scores are heatmap percents, hottest first. Flat keys are repeated for
    every layer in ``0 .. n_layers-1``. Per-layer keys already name a layer.
    ``hot_coverage`` (for example 0.8) keeps a prefix of the hottest experts
    until that share of activation mass is covered. Returns the number of
    data rows.
    """
    scores, _blend = resolve_scores(heatmap, domain)
    scores = _hot_prefix(scores, hot_coverage)
    rows = seed_rows(scores, n_layers=n_layers)
    lines = [
        "# tierwise-moe-cache-seed 1",
        "# layer expert score",
        f"# heatmap-domain: {domain}",
        "# scores are heatmap activation percents, not a measured benchmark",
    ]
    for layer, expert_id, score in rows:
        lines.append(f"{layer} {expert_id} {score:.6g}")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def seed_rows(scores: dict[str, float], *, n_layers: int | None) -> list[tuple[int, int, float]]:
    flat: list[tuple[int, float]] = []
    layered: list[tuple[int, int, float]] = []
    for key, score in scores.items():
        layer, expert_id = parse_expert_key(key)
        if layer is None:
            flat.append((expert_id, score))
        else:
            layered.append((layer, expert_id, score))
    if flat and layered:
        raise HeatmapError(
            "heatmap mixes expert_<id> and L<layer>.expert_<id> keys. "
            "Export one representation so the seed does not list an expert twice."
        )
    if layered:
        return layered
    if n_layers is None:
        raise HeatmapError(
            "flat expert_<id> keys need --layers N or --model so each expert is seeded on every layer"
        )
    if n_layers <= 0:
        raise HeatmapError("--layers must be positive")
    rows: list[tuple[int, int, float]] = []
    for expert_id, score in flat:
        for layer in range(n_layers):
            rows.append((layer, expert_id, score))
    return rows


def format_heatmap(heatmap: dict) -> str:
    lines = [
        "TierWiseAI expert heatmap.",
        "Percents are the saved activation scores, not a benchmark.",
        "",
    ]
    for domain, experts in heatmap.items():
        lines.append(f"{domain}  ({len(experts)} experts)")
        if not experts:
            lines.append("  (empty)")
        for key, score in experts.items():
            lines.append(f"  {key:<24} {score:8.4f}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_placement(placement: dict) -> str:
    lines = [
        "TierWiseAI expert heatmap placement.",
        placement.get("note") or PLACEMENT_NOTE,
        f"Domain: {placement['domain']}",
    ]
    blend = placement.get("blend") or {}
    if len(blend) > 1:
        rendered = ", ".join(f"{name}={weight:.4g}" for name, weight in blend.items())
        lines.append(f"Blend: {rendered}")
    if placement.get("expert_bytes"):
        lines.append(f"Expert footprint: {placement['expert_bytes'] / MIB:.4g} MiB")
    lines.append("")
    lines.append(
        f"{'tier':<18} {'cap GiB':>10} {'used GiB':>10} {'experts':>8} {'tier %':>8} {'cum %':>8}"
    )
    for tier in placement["tiers"]:
        label = f"L{tier['level']} {tier['name']}"
        lines.append(
            f"{label:<18} {tier['capacity_bytes'] / GIB:10.2f} {tier['used_bytes'] / GIB:10.2f} "
            f"{len(tier['experts']):8d} {tier['activation_pct']:8.2f} {tier['cumulative_activation_pct']:8.2f}"
        )
    for tier in placement["tiers"]:
        lines.append("")
        lines.append(f"L{tier['level']} {tier['name']}")
        if not tier["experts"]:
            lines.append("  (empty)")
            continue
        for expert in tier["experts"]:
            lines.append(f"  {expert['id']:<24} {expert['score']:8.4f}")
    overflow = placement.get("overflow") or []
    lines.append("")
    if overflow:
        lines.append("Did not fit")
        for expert in overflow:
            lines.append(f"  {expert['id']:<24} {expert['score']:8.4f}")
        lines.append(f"Unplaced activation: {placement.get('unplaced_activation_pct', 0):.2f}%")
    else:
        lines.append("All listed experts fit in the tiers.")
    return "\n".join(lines) + "\n"


def format_plan_attachment(placement: dict) -> str:
    """Short block appended to a plan. It does not change ``-ot``."""
    lines = [
        "Expert heatmap (advisory).",
        "Packing does not change -ot. llama-server still receives one comma-separated -ot list of whole tensors.",
        f"Domain: {placement.get('domain', '')}",
    ]
    path = placement.get("heatmap_path")
    if path:
        lines.append(f"File: {path}")
    for tier in placement.get("tiers") or []:
        lines.append(
            f"  L{tier['level']} {tier['name']}: {len(tier['experts'])} experts, "
            f"{tier['used_bytes'] / GIB:.2f} / {tier['capacity_bytes'] / GIB:.2f} GiB, "
            f"cumulative activation {tier['cumulative_activation_pct']:.2f}%"
        )
    overflow = placement.get("overflow") or []
    if overflow:
        lines.append(
            f"  did not fit: {len(overflow)} experts "
            f"({placement.get('unplaced_activation_pct', 0):.2f}% of activation mass)"
        )
    lines.append("Capacities are probed totals or requested budgets, not a benchmark.")
    return "\n".join(lines) + "\n"


def read_observations(path: str | Path) -> tuple[list[Observation], int]:
    """Parse one trace file. Returns observations and a skipped-line count."""
    src = Path(path)
    if not src.is_file():
        raise HeatmapError(f"trace not found: {src}")
    text = read_text(src)
    if not text.strip():
        raise HeatmapError(f"{src}: empty trace")
    kind = _classify_trace(text)
    if kind == "json":
        return _observations_from_json_document(json.loads(text), src), 0
    if kind == "table":
        return _observations_from_table(text, src), 0
    observations: list[Observation] = []
    skipped = 0
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                try:
                    observations.append(observation_from_obj(obj))
                except HeatmapError as exc:
                    raise HeatmapError(f"{src}:{line_no}: {exc}") from exc
                continue
        obs = observation_from_text(line)
        if obs is None:
            skipped += 1
            continue
        observations.append(obs)
    if not observations:
        raise HeatmapError(f"{src}: no expert activations recognized")
    return observations, skipped


def observation_from_obj(obj: dict) -> Observation:
    if not isinstance(obj, dict):
        raise HeatmapError("trace event is not a JSON object")
    domain = obj.get("domain")
    if domain is not None:
        domain = str(domain)
    layer = _layer_field(obj)
    experts: list[tuple[int | None, int, float]] = []
    if "experts" in obj:
        raw = obj["experts"]
        if not isinstance(raw, list) or not raw:
            raise HeatmapError("experts must be a non-empty list")
        weights = obj.get("weights", obj.get("probs"))
        if weights is not None and (not isinstance(weights, list) or len(weights) != len(raw)):
            raise HeatmapError("weights must be a list the same length as experts")
        for index, item in enumerate(raw):
            lay, expert_id = _expert_ref(item, layer)
            weight = 1.0 if weights is None else _as_weight(weights[index], what="weights")
            experts.append((lay, expert_id, weight))
    elif "expert" in obj or "expert_id" in obj:
        lay, expert_id = _expert_ref(obj.get("expert", obj.get("expert_id")), layer)
        weight = _event_weight(obj)
        experts.append((lay, expert_id, weight))
    else:
        raise HeatmapError("trace event needs expert, expert_id, or experts")
    return Observation(tuple(experts), domain)


def observation_from_text(line: str) -> Observation | None:
    """One router/debug line, or None when the line is not an expert record."""
    keyed = list(_LKEY.finditer(line))
    if keyed:
        weight = _line_weight(line) if len(keyed) == 1 else 1.0
        experts = tuple((int(match.group(1)), int(match.group(2)), weight) for match in keyed)
        return Observation(experts)
    listed = _ELIST.search(line)
    if listed:
        ids = [int(part) for part in re.split(r"\s*,\s*", listed.group(1)) if part]
        if not ids:
            return None
        weight = _line_weight(line) if len(ids) == 1 else 1.0
        layer = _line_layer(line)
        return Observation(tuple((layer, expert_id, weight) for expert_id in ids))
    tokens = list(_ETOK.finditer(line))
    if tokens:
        weight = _line_weight(line) if len(tokens) == 1 else 1.0
        layer = _line_layer(line)
        return Observation(tuple((layer, int(match.group(1)), weight) for match in tokens))
    singles = list(_ESINGLE.finditer(line))
    if singles:
        weight = _line_weight(line) if len(singles) == 1 else 1.0
        layer = _line_layer(line)
        return Observation(tuple((layer, int(match.group(1)), weight) for match in singles))
    return None


def tier_kind(name: str) -> str:
    slug = _slug(name)
    if slug in {"ram", "cpu", "dram", "ddr", "ddr4", "ddr5"}:
        return "ram"
    if slug in {"nvme", "disk", "ssd"}:
        return "nvme"
    return "gpu"


def _share(mass: dict[str, float]) -> dict[str, float]:
    total = sum(mass.values())
    if total <= 0:
        raise HeatmapError("trace contained no positive expert activation mass")
    out = {}
    for key, value in mass.items():
        if value <= 0:
            continue
        out[key] = round(100.0 * value / total, 4)
    if not out:
        raise HeatmapError("trace contained no positive expert activation mass")
    return sort_experts(out)


def _pct(part: float, whole: float) -> float:
    if whole <= 0:
        return 0.0
    return round(100.0 * part / whole, 4)


def _hot_prefix(scores: dict[str, float], hot_coverage: float | None) -> dict[str, float]:
    if hot_coverage is None:
        return scores
    if not math.isfinite(hot_coverage) or not 0 < hot_coverage <= 1:
        raise HeatmapError("--hot-coverage must be in (0, 1], for example 0.8 for 80% of activation mass")
    if hot_coverage >= 1:
        return scores
    total = sum(scores.values())
    kept: dict[str, float] = {}
    running = 0.0
    for key, score in scores.items():
        kept[key] = score
        running += score
        if running >= total * hot_coverage - 1e-9:
            break
    return kept


def _as_percent(value, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HeatmapError(f"{what} must be a number from 0 to 100")
    score = float(value)
    if not math.isfinite(score) or score < 0 or score > 100:
        raise HeatmapError(f"{what} must be a percent from 0 to 100, not {value!r}")
    return score


def _as_weight(value, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise HeatmapError(f"{what} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise HeatmapError(f"{what} must be a number") from exc
    if not math.isfinite(number):
        raise HeatmapError(f"{what} must be finite")
    if number < 0:
        raise HeatmapError(f"{what} must be >= 0")
    return number


def _event_weight(obj: dict) -> float:
    for name in ("weight", "count", "score", "prob"):
        if name in obj and obj[name] is not None:
            return _as_weight(obj[name], what=name)
    return 1.0


def _layer_field(obj: dict) -> int | None:
    for name in ("layer", "il", "blk"):
        if name in obj and obj[name] is not None:
            return _as_index(obj[name], what=name)
    return None


def _as_index(value, *, what: str) -> int:
    if isinstance(value, bool):
        raise HeatmapError(f"{what} must be an integer")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise HeatmapError(f"{what} must be an integer")
        number = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        number = int(value.strip())
    else:
        raise HeatmapError(f"{what} must be an integer")
    if number < 0:
        raise HeatmapError(f"{what} must be >= 0")
    return number


def _expert_ref(value, layer: int | None) -> tuple[int | None, int]:
    if isinstance(value, str):
        text = value.strip()
        match = _EXPERT_KEY.fullmatch(text)
        if match:
            key_layer = int(match.group(1)) if match.group(1) is not None else None
            expert_id = int(match.group(2))
            if layer is not None and key_layer is not None and layer != key_layer:
                raise HeatmapError(f"{text} disagrees with layer {layer}")
            return (key_layer if key_layer is not None else layer), expert_id
    return layer, _as_index(value, what="expert")


def _line_layer(line: str) -> int | None:
    match = _LAYER_WORD.search(line) or _BLK.search(line)
    if not match:
        return None
    return int(match.group(1))


def _line_weight(line: str) -> float:
    match = _WEIGHT.search(line)
    if not match:
        return 1.0
    return _as_weight(match.group(1), what="weight")


def _classify_trace(text: str) -> str:
    stripped = text.strip()
    if stripped[0] in "{[":
        try:
            json.loads(stripped)
            return "json"
        except json.JSONDecodeError:
            pass
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if lines and _looks_like_table(lines[0]):
        return "table"
    return "lines"


def _looks_like_table(line: str) -> bool:
    if line.startswith("{") or line.startswith("["):
        return False
    delim = "\t" if "\t" in line else ","
    if delim not in line:
        return False
    cells = [cell.strip() for cell in line.split(delim)]
    if len(cells) < 2:
        return False
    if _is_header(cells):
        return True
    return all(_NUMBER.fullmatch(cell) for cell in cells)


def _is_header(cells: list[str]) -> bool:
    folded = [cell.strip().lower().replace(" ", "_") for cell in cells]
    return any(cell in _LAYER_COLUMNS | _EXPERT_COLUMNS | _WEIGHT_COLUMNS for cell in folded)


def _observations_from_json_document(data, src: Path) -> list[Observation]:
    if isinstance(data, list):
        if not data:
            raise HeatmapError(f"{src}: empty JSON array")
        try:
            return [observation_from_obj(item) for item in data]
        except HeatmapError as exc:
            raise HeatmapError(f"{src}: {exc}") from exc
    if isinstance(data, dict):
        if _is_heatmap_document(data):
            raise HeatmapError(
                f"{src}: this is a heatmap JSON file. Pass it to merge, show, or place, not build."
            )
        try:
            return [observation_from_obj(data)]
        except HeatmapError as exc:
            raise HeatmapError(f"{src}: {exc}") from exc
    raise HeatmapError(f"{src}: JSON trace must be an object, an array of objects, or JSONL")


def _is_heatmap_document(data: dict) -> bool:
    if not data:
        return False
    if any(key in data for key in ("expert", "experts", "expert_id", "layer")):
        return False
    return all(isinstance(value, dict) for value in data.values())


def _observations_from_table(text: str, src: Path) -> list[Observation]:
    body = "\n".join(
        line for line in text.splitlines() if line.strip() and not line.strip().startswith("#")
    )
    first = body.splitlines()[0]
    delimiter = "\t" if "\t" in first else ","
    reader = csv.reader(io.StringIO(body), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise HeatmapError(f"{src}: empty table")
    header = [cell.strip().lower().replace(" ", "_") for cell in rows[0]]
    if _is_header(header):
        data_rows = rows[1:]
        columns = header
    else:
        data_rows = rows
        columns = None
    observations = []
    for offset, row in enumerate(data_rows, start=1):
        try:
            observations.append(_observation_from_row(row, columns))
        except HeatmapError as exc:
            raise HeatmapError(f"{src}: row {offset}: {exc}") from exc
    if not observations:
        raise HeatmapError(f"{src}: table has no expert rows")
    return observations


def _observation_from_row(row: list[str], columns: list[str] | None) -> Observation:
    cells = [cell.strip() for cell in row]
    if columns is None:
        if len(cells) < 2:
            raise HeatmapError("expected layer,expert_id[,count|weight]")
        layer = _as_index(cells[0], what="layer")
        expert_id = _as_index(cells[1], what="expert_id")
        weight = 1.0 if len(cells) < 3 or cells[2] == "" else _as_weight(cells[2], what="weight")
        return Observation(((layer, expert_id, weight),))
    index = {name: pos for pos, name in enumerate(columns)}
    expert_col = next((name for name in columns if name in _EXPERT_COLUMNS), None)
    if expert_col is None:
        raise HeatmapError("table needs an expert or expert_id column")
    expert_id = _as_index(cells[index[expert_col]], what=expert_col)
    layer = None
    layer_col = next((name for name in columns if name in _LAYER_COLUMNS), None)
    if layer_col is not None and index[layer_col] < len(cells) and cells[index[layer_col]] != "":
        layer = _as_index(cells[index[layer_col]], what=layer_col)
    weight = 1.0
    weight_col = next((name for name in columns if name in _WEIGHT_COLUMNS), None)
    if weight_col is not None and index[weight_col] < len(cells) and cells[index[weight_col]] != "":
        weight = _as_weight(cells[index[weight_col]], what=weight_col)
    return Observation(((layer, expert_id, weight),))


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _rank(name: str, kind: str) -> int:
    slug = _slug(name)
    if slug in _RANK:
        return _RANK[slug]
    if kind == "ram":
        return 20
    if kind == "nvme":
        return 30
    return 10


def _spec_bytes(slug: str, specs: dict) -> int | None:
    spec_id = _SPEC_BY_SLUG.get(slug)
    if not spec_id:
        return None
    for entry in specs.get("gpus") or []:
        if entry.get("id") == spec_id and entry.get("memory_gb"):
            return int(round(float(entry["memory_gb"]) * GIB))
    return None


def _parse_capacity(text: str, *, what: str) -> int:
    match = _SIZE.fullmatch(text.strip())
    if not match:
        raise HeatmapError(f"tier {what} size {text!r} is not a number of GiB (or MiB/GiB/TiB)")
    number = float(match.group(1))
    if number <= 0:
        raise HeatmapError(f"tier {what} capacity must be positive")
    unit = (match.group(2) or "GiB").lower()
    return int(round(number * _UNITS[unit]))
