"""MoE shape from a GGUF file, using llama.cpp's ``gguf`` package.

Expert tensors follow llama.cpp's merged layout. The name pattern matches
``LLM_FFN_EXPS_REGEX`` in ``common/common.h``:

    \\.ffn_(up|down|gate|gate_up)_(ch|)exps

One expert's bytes are the tensor size divided by ``n_expert`` (the slow
dimension, ``nb[2]``, when the tensor is contiguous). ``-ot`` still moves the
whole tensor.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from tierwiseai.errors import UserFacingError
from tierwiseai.units import MIB

_EXPERT = re.compile(
    r"^blk\.(\d+)\.ffn_(?:up|down|gate_up|gate)_(?:ch)?exps(?:\.weight)?$"
)
_LAYER = re.compile(r"^blk\.(\d+)\.")
_SKIP = re.compile(r"\.(counts|in_sum2|in_sum)$")
# llama.cpp gguf-split naming: "<prefix>-%05d-of-%05d.gguf", 1-based.
_SHARD = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)
PLE_TENSOR = "per_layer_token_embd.weight"
# Qwen 4's n-gram table is per_layer_token_embd (PLE). Other graphs use blk.N.engram_*.
_LOOKUP = re.compile(
    r"^(?:per_layer_token_embd|token_embd_per_layer)(?:\.weight)?$"
    r"|^blk\.\d+\.(?:ple|engram)_"
)


def is_lookup_tensor(name: str) -> bool:
    """Engram / PLE n-gram tables and their per-layer projections. Never a VRAM target."""
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    return _LOOKUP.match(base) is not None or _LOOKUP.match(name) is not None


def is_expert_tensor(name: str) -> bool:
    return _EXPERT.match(name) is not None


def split_shard_name(name: str) -> dict | None:
    """``{"prefix", "index", "count"}`` for a numbered split file name, else ``None``.

    ``index`` is 1-based, as in the file name. ``-00002-of-00002.gguf`` is a
    secondary shard: llama.cpp loads it through shard 1 and never takes it
    as ``-m``.
    """
    match = _SHARD.match(Path(str(name)).name)
    if not match:
        return None
    index = int(match.group("idx"))
    count = int(match.group("count"))
    if index < 1 or count < 1 or index > count:
        return None
    return {"prefix": match.group("prefix"), "index": index, "count": count}


def is_secondary_shard(name: str) -> bool:
    info = split_shard_name(name)
    return info is not None and info["index"] > 1


def split_shard_paths(path: str | Path) -> list[Path]:
    """Every numbered sibling of ``path``, shard 1 first. Existence is not checked.

    A file that is not named ``<prefix>-NNNNN-of-MMMMM.gguf`` returns only itself.
    """
    src = Path(path)
    info = split_shard_name(src.name)
    if info is None:
        return [src]
    return [
        src.with_name(f"{info['prefix']}-{n:05d}-of-{info['count']:05d}.gguf")
        for n in range(1, info["count"] + 1)
    ]


def is_ple_only(tensor_names: list[str]) -> bool:
    """Same test as llama.cpp ``is_ple_only``: one tensor, the PLE table."""
    return len(tensor_names) == 1 and tensor_names[0] == PLE_TENSOR


def layer_of(name: str) -> int | None:
    match = _LAYER.match(name)
    return int(match.group(1)) if match else None


@dataclass
class LayerShape:
    index: int
    expert_bytes: int
    dense_bytes: int
    n_expert: int
    expert_tensors: list[str] = field(default_factory=list)
    n_hot: int = 0
    cold_expert_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "expert_bytes": self.expert_bytes,
            "dense_bytes": self.dense_bytes,
            "n_expert": self.n_expert,
            "n_hot": self.n_hot,
            "cold_expert_bytes": self.cold_expert_bytes,
            "expert_tensors": list(self.expert_tensors),
        }


@dataclass
class ModelShape:
    architecture: str
    n_layer: int
    n_expert: int
    n_expert_used: int
    layers: dict[int, LayerShape]
    global_dense_bytes: int
    n_embd: int | None = None
    n_head: int | None = None
    n_head_kv: int | None = None
    head_dim: int | None = None
    context_length: int | None = None
    path: str | None = None
    source: str = "gguf"
    lookup_bytes: int = 0
    lookup_tensors: list[str] = field(default_factory=list)
    # Layers whose KV cache grows with context. None means every layer.
    # Qwen 4 keeps a full cache on full_attention_interval layers only
    # (10 of 40 when the interval is 4).
    kv_layers: int | None = None
    warnings: list[str] = field(default_factory=list)
    # Numbered split GGUFs: every shard that was read, shard 1 first.
    shards: list[str] = field(default_factory=list)
    # Sibling shards that hold only per_layer_token_embd (llama.cpp is_ple_only).
    ple_shards: list[str] = field(default_factory=list)
    missing_shards: list[str] = field(default_factory=list)
    # NextN / MTP blocks (blk.N with N >= block_count - nextn_predict_layers).
    # llama-completion loads them with TENSOR_SKIP, so they are not resident.
    mtp_layers: list[int] = field(default_factory=list)
    mtp_bytes: int = 0

    @property
    def expert_bytes(self) -> int:
        return sum(layer.expert_bytes for layer in self.layers.values())

    @property
    def dense_bytes(self) -> int:
        return self.global_dense_bytes + sum(layer.dense_bytes for layer in self.layers.values())

    @property
    def total_bytes(self) -> int:
        return self.expert_bytes + self.dense_bytes + self.lookup_bytes

    def to_dict(self) -> dict:
        return {
            "schema": "tierwiseai.model.v1",
            "path": self.path,
            "source": self.source,
            "architecture": self.architecture,
            "n_layer": self.n_layer,
            "n_expert": self.n_expert,
            "n_expert_used": self.n_expert_used,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "n_head_kv": self.n_head_kv,
            "head_dim": self.head_dim,
            "context_length": self.context_length,
            "global_dense_bytes": self.global_dense_bytes,
            "lookup_bytes": self.lookup_bytes,
            "lookup_tensors": list(self.lookup_tensors),
            "kv_layers": self.kv_layers,
            "expert_bytes": self.expert_bytes,
            "dense_bytes": self.dense_bytes,
            "total_bytes": self.total_bytes,
            "layers": {str(i): layer.to_dict() for i, layer in sorted(self.layers.items())},
            "shards": list(self.shards),
            "ple_shards": list(self.ple_shards),
            "missing_shards": list(self.missing_shards),
            "mtp_layers": list(self.mtp_layers),
            "mtp_bytes": self.mtp_bytes,
            "warnings": list(self.warnings),
        }


def growing_kv_layers(
    n_layer: int,
    *,
    full_attention_interval: int | None = None,
    recurrent: list | None = None,
) -> int | None:
    """How many layers grow a KV cache with context.

    Qwen 4 (llama.cpp ``qwen4exp``) uses linear attention except every
    ``full_attention_interval``-th layer. Interval 4 and 40 layers is 10.
    A ``attention.recurrent_layers`` array, when present, wins: a true entry
    is linear attention and does not grow KV.
    """
    if n_layer <= 0:
        return None
    if recurrent is not None:
        flags = list(recurrent)[:n_layer]
        return sum(1 for flag in flags if not flag)
    if full_attention_interval and full_attention_interval > 0:
        return sum(1 for i in range(n_layer) if (i + 1) % int(full_attention_interval) == 0)
    return None


def kv_bytes(model: ModelShape, n_ctx: int, kv_type: str) -> int | None:
    """Estimated K+V bytes. ``q8_0`` uses the ggml block size of 34 bytes / 32 values.

    Only layers that grow a cache are counted. ``kv_layers is None`` means
    every layer, which is the normal transformer.
    """
    layers = model.n_layer if model.kv_layers is None else model.kv_layers
    if not model.n_embd or not model.n_head or not model.n_head_kv or layers <= 0:
        return None
    head_dim = model.head_dim or (model.n_embd // model.n_head)
    # num/den is the ggml block size in bytes per value, as an exact rational.
    scale = {
        "f32": (4, 1),
        "f16": (2, 1),
        "bf16": (2, 1),
        "q8_0": (34, 32),
        "q4_0": (18, 32),
    }.get(kv_type)
    if scale is None:
        return None
    num, den = scale
    tokens = n_ctx * layers * model.n_head_kv * head_dim * 2
    return (tokens * num) // den


def synthetic_moe(
    *,
    n_layer: int = 8,
    n_expert: int = 32,
    n_expert_used: int = 8,
    expert_bytes: int = 4000 * MIB,
    layer_dense_bytes: int = 32 * MIB,
    global_dense_bytes: int = 256 * MIB,
    n_embd: int = 2048,
    n_head: int = 16,
    n_head_kv: int = 8,
    head_dim: int = 128,
    context_length: int = 4096,
    architecture: str = "synthetic",
    lookup_bytes: int = 0,
    lookup_tensors: list[str] | None = None,
) -> ModelShape:
    layers = {
        i: LayerShape(
            index=i,
            expert_bytes=expert_bytes,
            dense_bytes=layer_dense_bytes,
            n_expert=n_expert,
            expert_tensors=[
                f"blk.{i}.ffn_gate_exps",
                f"blk.{i}.ffn_up_exps",
                f"blk.{i}.ffn_down_exps",
            ],
        )
        for i in range(n_layer)
    }
    return ModelShape(
        architecture=architecture,
        n_layer=n_layer,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        layers=layers,
        global_dense_bytes=global_dense_bytes,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        context_length=context_length,
        source="synthetic",
        lookup_bytes=lookup_bytes,
        lookup_tensors=list(lookup_tensors or []),
        warnings=["Synthetic MoE shape for mock planning. Not a real GGUF."],
    )


def mock_model() -> ModelShape:
    """Eight large expert layers so the mock 4080 holds three and the rest spill."""
    return synthetic_moe()


def read_split_headers(src: Path, header: dict, warnings: list[str]) -> dict:
    """Tensor lists of every numbered shard beside ``src``.

    llama.cpp opens ``<prefix>-00002-of-NNNNN.gguf`` and later siblings when
    shard 1 has ``split.count > 1``. Reading only shard 1 misses their
    tensors (for Qwen4-35B-A3B UD files, shard 2 is the PLE table).
    """
    fields = header["fields"]
    count = _as_int(fields.get("split.count")) or 0
    split_no = _as_int(fields.get("split.no"))
    out = {"tensors": list(header["tensors"]), "shards": [], "ple_shards": [], "missing": []}
    named = split_shard_name(src.name)
    if split_no is not None and split_no > 0:
        raise UserFacingError(
            f"{src.name} is split {split_no + 1} of {count}. Pass the first shard "
            "(-00001-of-...) and llama.cpp opens the others."
        )
    if count <= 1:
        return out
    if named is None or named["count"] != count:
        warnings.append(
            f"split.count is {count} but {src.name} is not named <prefix>-00001-of-{count:05d}.gguf. "
            "Sibling shards were not read; layer and lookup sizes cover this file only."
        )
        return out
    out["shards"].append(str(src))
    for sibling in split_shard_paths(src)[1:]:
        if not sibling.is_file():
            out["missing"].append(str(sibling))
            warnings.append(
                f"Split shard {sibling.name} is missing. llama.cpp cannot load this model until it is beside shard 1."
            )
            continue
        sub = _read_gguf_header(sibling)
        names = [str(t.name) for t in sub["tensors"]]
        out["shards"].append(str(sibling))
        if is_ple_only(names):
            out["ple_shards"].append(str(sibling))
        out["tensors"].extend(sub["tensors"])
    declared = _as_int(fields.get("split.tensors.count"))
    if declared is not None and not out["missing"] and declared != len(out["tensors"]):
        warnings.append(
            f"split.tensors.count is {declared} but the shards hold {len(out['tensors'])} tensors."
        )
    return out


def read_gguf(path: str | Path) -> ModelShape:
    src = Path(path)
    if not src.is_file():
        raise UserFacingError(f"GGUF file not found: {src}")
    header = _read_gguf_header(src)
    fields = header["fields"]
    arch = fields.get("general.architecture") or "unknown"
    warnings: list[str] = []
    split = read_split_headers(src, header, warnings)

    def meta(suffix: str):
        return fields.get(f"{arch}.{suffix}")

    n_expert = _as_int(meta("expert_count"))
    n_used = _as_int(meta("expert_used_count"))
    n_layer_meta = _as_int(meta("block_count"))
    n_embd = _as_int(meta("embedding_length"))
    n_head = _as_int(meta("attention.head_count"))
    n_head_kv = _as_int(meta("attention.head_count_kv"))
    head_dim = _as_int(meta("attention.key_length"))
    ctx = _as_int(meta("context_length"))
    n_nextn = _as_int(meta("nextn_predict_layers")) or 0
    n_trunk = None
    if n_layer_meta and 0 < n_nextn < n_layer_meta:
        n_trunk = n_layer_meta - n_nextn
    mtp_layer_set: set[int] = set()
    mtp_bytes = 0

    expert_bytes: dict[int, int] = {}
    expert_names: dict[int, list[str]] = {}
    dense_bytes: dict[int, int] = {}
    cold_bytes: dict[int, int] = {}
    hot_count: dict[int, int] = {}
    global_dense = 0
    lookup_bytes = 0
    lookup_names: list[str] = []
    inferred_experts: list[int] = []

    for tensor in split["tensors"]:
        name = str(tensor.name)
        if _SKIP.search(name):
            continue
        nbytes = int(tensor.n_bytes)
        tensor_layer = layer_of(name)
        if n_trunk is not None and tensor_layer is not None and tensor_layer >= n_trunk:
            mtp_layer_set.add(tensor_layer)
            mtp_bytes += nbytes
            continue
        if is_lookup_tensor(name):
            lookup_bytes += nbytes
            lookup_names.append(name)
            continue
        base = name[: -len(".cold")] if name.endswith(".cold") else name
        match = _EXPERT.match(base)
        if match and name.endswith(".cold"):
            index = int(match.group(1))
            cold_bytes[index] = cold_bytes.get(index, 0) + nbytes
            continue
        if match:
            index = int(match.group(1))
            expert_bytes[index] = expert_bytes.get(index, 0) + nbytes
            expert_names.setdefault(index, []).append(name)
            shape = [int(x) for x in tensor.shape]
            if shape:
                hot_count[index] = int(shape[-1])
            if n_expert and n_expert in shape:
                inferred_experts.append(n_expert)
            elif shape:
                inferred_experts.append(int(shape[-1]))
            continue
        index = layer_of(name)
        if index is None:
            global_dense += nbytes
        else:
            dense_bytes[index] = dense_bytes.get(index, 0) + nbytes

    if n_expert is None:
        if inferred_experts:
            n_expert = max(set(inferred_experts), key=inferred_experts.count)
            warnings.append(
                "expert_count metadata is missing. n_expert was taken from the expert-tensor shape."
            )
        else:
            n_expert = 0
    if n_used is None:
        n_used = 1 if n_expert else 0
        if n_expert:
            warnings.append(
                "expert_used_count metadata is missing. The cost model assumes top-k = 1. "
                "Pass a GGUF that records expert_used_count, or treat timings as a lower bound."
            )
    if not expert_bytes:
        warnings.append("No merged expert tensors (blk.N.ffn_*_exps) were found. The file is not a routed MoE, or the names differ.")

    indexes = set(expert_bytes) | set(dense_bytes)
    n_layer = n_trunk or n_layer_meta or (max(indexes) + 1 if indexes else 0)
    if mtp_layer_set:
        warnings.append(
            f"NextN/MTP block(s) {sorted(mtp_layer_set)} ({mtp_bytes} bytes) are not counted as resident. "
            "llama-completion loads them with TENSOR_SKIP unless an MTP draft is requested."
        )
    recurrent = meta("attention.recurrent_layers")
    if recurrent is not None and not isinstance(recurrent, list):
        recurrent = None
    kv_layers = growing_kv_layers(
        n_layer,
        full_attention_interval=_as_int(meta("full_attention_interval")),
        recurrent=recurrent,
    )
    layers = {}
    for index in sorted(expert_bytes):
        n_hot = hot_count.get(index, 0) if cold_bytes.get(index) else 0
        layers[index] = LayerShape(
            index=index,
            expert_bytes=expert_bytes[index],
            dense_bytes=dense_bytes.get(index, 0),
            n_expert=n_expert,
            expert_tensors=expert_names.get(index, []),
            n_hot=n_hot,
            cold_expert_bytes=cold_bytes.get(index, 0),
        )
    return ModelShape(
        architecture=str(arch),
        n_layer=n_layer,
        n_expert=n_expert,
        n_expert_used=n_used,
        layers=layers,
        global_dense_bytes=global_dense,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        context_length=ctx,
        path=str(src),
        source="gguf",
        lookup_bytes=lookup_bytes,
        lookup_tensors=lookup_names,
        kv_layers=kv_layers,
        warnings=warnings,
        shards=split["shards"],
        ple_shards=split["ple_shards"],
        missing_shards=split["missing"],
        mtp_layers=sorted(mtp_layer_set),
        mtp_bytes=mtp_bytes,
    )


class _TensorInfo:
    def __init__(self, name: str, shape: list[int], n_bytes: int):
        self.name = name
        self.shape = shape
        self.n_bytes = n_bytes


def _read_gguf_header(path: Path) -> dict:
    """Metadata and tensor sizes only. Tensor payloads are not mapped.

    ``GGUFReader`` builds a numpy array for every tensor. A short download
    then dies inside ``reshape`` instead of saying the file is truncated.
    """
    try:
        from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
    except ImportError as exc:
        raise UserFacingError("The gguf package is required to read GGUF files.") from exc

    file_size = path.stat().st_size
    with path.open("rb") as handle:
        def take(n: int) -> bytes:
            blob = handle.read(n)
            if len(blob) < n:
                raise UserFacingError(
                    f"truncated GGUF: expected at least {handle.tell() + (n - len(blob))} bytes, "
                    f"file has {file_size}"
                )
            return blob

        def u32() -> int:
            return struct.unpack("<I", take(4))[0]

        def u64() -> int:
            return struct.unpack("<Q", take(8))[0]

        magic = u32()
        if magic != 0x46554747:
            raise UserFacingError(f"Not a GGUF file: {path}")
        version = u32()
        if version & 65535 == 0:
            raise UserFacingError(f"Big-endian GGUF is not read by this probe: {path}")
        if version not in (2, 3):
            raise UserFacingError(f"GGUF version {version} is not supported: {path}")
        tensor_count = u64()
        kv_count = u64()

        def read_string() -> str:
            length = u64()
            return take(length).decode("utf-8", "replace")

        def read_value(vtype: int):
            if vtype == 8:
                return read_string()
            if vtype == 9:
                item_type = u32()
                length = u64()
                return [read_value(item_type) for _ in range(length)]
            widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            width = widths.get(vtype)
            if width is None:
                raise UserFacingError(f"Unsupported GGUF value type {vtype} in {path}")
            raw = take(width)
            if vtype == 7:
                return bool(raw[0])
            if vtype in (0, 2, 4, 10):
                return int.from_bytes(raw, "little", signed=False)
            if vtype in (1, 3, 5, 11):
                return int.from_bytes(raw, "little", signed=True)
            return struct.unpack("<f" if width == 4 else "<d", raw)[0]

        fields: dict = {}
        for _ in range(kv_count):
            key = read_string()
            vtype = u32()
            fields[key] = read_value(vtype)

        tensors: list[_TensorInfo] = []
        spans: list[tuple[int, int]] = []
        for _ in range(tensor_count):
            name = read_string()
            n_dims = u32()
            dims = [u64() for _ in range(n_dims)]
            raw_type = u32()
            offset = u64()
            try:
                ggml_type = GGMLQuantizationType(raw_type)
                block, type_size = GGML_QUANT_SIZES[ggml_type]
            except (ValueError, KeyError) as exc:
                raise UserFacingError(f"Unknown GGML tensor type {raw_type} for {name}") from exc
            n_elems = 1
            for dim in dims:
                n_elems *= int(dim)
            n_bytes = n_elems * type_size // block
            tensors.append(_TensorInfo(name, [int(d) for d in dims], n_bytes))
            spans.append((int(offset), n_bytes))

        alignment = int(fields.get("general.alignment") or 32)
        if alignment <= 0 or alignment & (alignment - 1):
            raise UserFacingError(f"Invalid GGUF alignment {alignment} in {path}")
        header_end = handle.tell()
        padding = header_end % alignment
        data_offset = header_end if padding == 0 else header_end + (alignment - padding)

    required = data_offset
    for offset, n_bytes in spans:
        required = max(required, data_offset + offset + n_bytes)
    if file_size < required:
        raise UserFacingError(
            f"truncated GGUF: expected {required} bytes, file has {file_size}"
        )
    return {"fields": fields, "tensors": tensors}


def _as_int(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None
