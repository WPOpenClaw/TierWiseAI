"""Read per-expert selection counts from a llama-imatrix GGUF.

Current llama.cpp (``save_imatrix`` in ``tools/imatrix/imatrix.cpp``) writes
``<tensor>.counts`` as an F32 tensor with one value per expert, plus
``<tensor>.in_sum2`` activation data. The legacy ``--output-format dat`` file
folds counts into the stored values and does not keep a separate count array,
so task-profile mode asks for ``--output-format gguf``.

Counts are produced for ``GGML_OP_MUL_MAT_ID``. Gate, up, and down projections
of one layer see the same routing; this reader averages those tensors.
"""

from __future__ import annotations

from pathlib import Path

from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import _EXPERT
from tierwiseai.profile import Profile


def imatrix_command(llama_imatrix: str, model: str, prompts: str, output: str) -> list[str]:
    return [
        llama_imatrix,
        "-m",
        model,
        "-f",
        prompts,
        "-o",
        output,
        "--output-format",
        "gguf",
        "--no-ppl",
    ]


def profile_from_imatrix(path: str | Path, name: str = "task") -> Profile:
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise UserFacingError("The gguf package is required to read an imatrix file.") from exc

    src = Path(path)
    if not src.is_file():
        raise UserFacingError(f"imatrix file not found: {src}")
    reader = GGUFReader(str(src))
    grouped: dict[int, list[list[float]]] = {}
    for tensor in reader.tensors:
        tname = str(tensor.name)
        if not tname.endswith(".counts"):
            continue
        base = tname[: -len(".counts")]
        match = _EXPERT.match(base)
        if not match:
            continue
        layer = int(match.group(1))
        values = [float(v) for v in tensor.data.reshape(-1)]
        grouped.setdefault(layer, []).append(values)

    if not grouped:
        raise UserFacingError(
            f"{src} has no blk.N.ffn_*_exps.counts tensors. "
            "Re-run llama-imatrix with --output-format gguf. "
            "The legacy .dat format does not store a separate per-expert count array."
        )

    layers: dict[int, list[float]] = {}
    notes = [
        "Counts are the mean of the expert-tensor .counts arrays in this imatrix "
        "(gate, up, and down see the same router). This is measured routing, "
        "not a cost-model estimate."
    ]
    for layer, arrays in grouped.items():
        width = len(arrays[0])
        if any(len(a) != width for a in arrays):
            raise UserFacingError(f"layer {layer}: expert count tensors disagree on length")
        merged = [0.0] * width
        for array in arrays:
            for i, value in enumerate(array):
                merged[i] += value
        layers[layer] = [v / len(arrays) for v in merged]
    return Profile(name=name, source="imatrix", layers=layers, notes=notes, estimate=False)


def profile_from_trace(path: str | Path, name: str = "trace") -> Profile:
    from tierwiseai.trace import counts_from_trace, read_trace

    trace = read_trace(path)
    counts = counts_from_trace(trace)
    return Profile(
        name=name,
        source="mct1",
        layers=counts,
        estimate=False,
        notes=[
            "MCT1 trace from LLAMA_MOE_CACHE_TRACE. Only layers whose experts "
            "were in the MoE cache are present. GPU-resident expert layers are absent "
            "and stay class 'unknown'."
        ],
    )
