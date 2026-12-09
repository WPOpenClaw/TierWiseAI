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
from dataclasses import dataclass, field
from pathlib import Path

from tierwiseai.errors import UserFacingError
from tierwiseai.units import MIB

_EXPERT = re.compile(
    r"^blk\.(\d+)\.ffn_(?:up|down|gate_up|gate)_(?:ch)?exps(?:\.weight)?$"
)
_LAYER = re.compile(r"^blk\.(\d+)\.")
_SKIP = re.compile(r"\.(counts|in_sum2|in_sum)$")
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
    warnings: list[str] = field(default_factory=list)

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
            "expert_bytes": self.expert_bytes,
            "dense_bytes": self.dense_bytes,
            "total_bytes": self.total_bytes,
            "layers": {str(i): layer.to_dict() for i, layer in sorted(self.layers.items())},
            "warnings": list(self.warnings),
        }


def kv_bytes(model: ModelShape, n_ctx: int, kv_type: str) -> int | None:
    """Estimated K+V bytes. ``q8_0`` uses the ggml block size of 34 bytes / 32 values."""
    if not model.n_embd or not model.n_head or not model.n_head_kv or model.n_layer <= 0:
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
    tokens = n_ctx * model.n_layer * model.n_head_kv * head_dim * 2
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


def read_gguf(path: str | Path) -> ModelShape:
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise UserFacingError("The gguf package is required to read GGUF files.") from exc

    src = Path(path)
    if not src.is_file():
        raise UserFacingError(f"GGUF file not found: {src}")
    reader = GGUFReader(str(src))
    arch = _field(reader, "general.architecture") or "unknown"
    warnings: list[str] = []

    def meta(suffix: str):
        return _field(reader, f"{arch}.{suffix}")

    n_expert = _as_int(meta("expert_count"))
    n_used = _as_int(meta("expert_used_count"))
    n_layer_meta = _as_int(meta("block_count"))
    n_embd = _as_int(meta("embedding_length"))
    n_head = _as_int(meta("attention.head_count"))
    n_head_kv = _as_int(meta("attention.head_count_kv"))
    head_dim = _as_int(meta("attention.key_length"))
    ctx = _as_int(meta("context_length"))

    expert_bytes: dict[int, int] = {}
    expert_names: dict[int, list[str]] = {}
    dense_bytes: dict[int, int] = {}
    cold_bytes: dict[int, int] = {}
    hot_count: dict[int, int] = {}
    global_dense = 0
    lookup_bytes = 0
    lookup_names: list[str] = []
    inferred_experts: list[int] = []

    for tensor in reader.tensors:
        name = str(tensor.name)
        if _SKIP.search(name):
            continue
        nbytes = int(tensor.n_bytes)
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
    n_layer = n_layer_meta or (max(indexes) + 1 if indexes else 0)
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
        warnings=warnings,
    )


def _field(reader, key: str):
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        return field.contents()
    except Exception:
        return None


def _as_int(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None
