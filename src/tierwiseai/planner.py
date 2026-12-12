"""Cost model and greedy placement.

Per token, per layer:

    t = k * (expert_bytes / n_expert) / bandwidth + hops * t_hop

``k`` is ``expert_used_count``. The bytes term is one expert, because decode
reads top-k experts. The VRAM cost is the whole merged tensor, because ``-ot``
cannot place a single expert.

Hops are 0 when the experts sit on the frontend (the same GPU as attention)
and 2 when only the expert tensors sit on another device. A pure PCIe copy
back to the frontend is computed for the report and is never chosen: the
device that holds the experts has to run them.

Spread layers are packed into VRAM by hits per byte. Skewed layers stay in
RAM so the MoE cache can keep their hot experts resident. Every time in the
plan is an estimate.
"""

from __future__ import annotations

import re
import shlex
from tierwiseai.concentration import classify_layer, layer_report
from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import ModelShape, kv_bytes
from tierwiseai.heatmap import format_plan_attachment
from tierwiseai.profile import Profile
from tierwiseai.specs import load_specs, match_hardware
from tierwiseai.units import GIB, MIB, margin_mib, pcie_peak_gbps

EXPERT_BODY = r"ffn_(up|down|gate|gate_up)_(ch|)exps"
# Unverified owner-report defaults for Qwen 4. Callers can override every one.
QWEN4_CACHE_LOW_MIB = 12 * 1024
QWEN4_CACHE_HIGH_MIB = 14 * 1024
SLOT_STATE_MIB_DEFAULT = 63
MTP_DRAFT_CAP = 2
_RDNA = re.compile(r"\b(ROCm|HIP|Vulkan)(\d+)\b")


def is_qwen4(model) -> bool:
    return model.architecture in {"qwen4exp", "qwen4", "qwen4moe"} or model.lookup_bytes > 0


# q4_0 KV on CUDA is refused from this context upward. Not a measured cliff.
LONG_CTX_NVIDIA_Q4 = 4096
# A 267 MiB cache on 38 CPU layers (~7 MiB/layer) cut Qwen3-30B decode from
# 22.22 to 12.88 tok/s on a 6 GB RTX 3060. Do not turn the cache on for a
# slice that small unless the user sets --moe-cache-mib.
MOE_CACHE_MIN_TOTAL_MIB = 1024
MOE_CACHE_MIN_PER_LAYER_MIB = 64
MOE_CACHE_LAYER_FRACTION = 0.15


def clamp_spec_drafts(n: int | None, warnings: list[str]) -> int | None:
    """Keep MTP drafts in 0..2. Any opt-in draft warns. Default stays off."""
    if n is None:
        return None
    original = int(n)
    clamped = max(0, min(MTP_DRAFT_CAP, original))
    if original > MTP_DRAFT_CAP:
        warnings.append(
            f"--spec-draft-n-max {original} is above {MTP_DRAFT_CAP} and was reduced to {clamped}."
        )
    if clamped >= 1:
        warnings.append(
            f"--spec-draft-n-max {clamped} is opt-in. llama.cpp issue 33673 is open: "
            "a crash was reported at MTP draft depth >= 2 on single-slot CUDA, HIP, and Blackwell, "
            "not at depth 1. The default remains off."
        )
    return clamped


def collapse_ot(argv: list[str]) -> list[str]:
    """One ``-ot`` argument. b13101 keeps only the last repeated ``-ot``."""
    rules: list[str] = []
    out: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "-ot" and index + 1 < len(argv):
            rules.append(argv[index + 1])
            index += 2
            continue
        out.append(argv[index])
        index += 1
    if not rules:
        return out
    joined = ",".join(rules)
    if "--fit" in out:
        at = out.index("--fit") + 2
        return out[:at] + ["-ot", joined] + out[at:]
    return out + ["-ot", joined]


def moe_cache_floor_mib(expert_bytes: int) -> float:
    """MiB a CPU layer needs before a cache is better than reading the tensor."""
    fraction = MOE_CACHE_LAYER_FRACTION * expert_bytes / MIB
    return max(float(MOE_CACHE_MIN_PER_LAYER_MIB), fraction)


def moe_cache_should_emit(mib: int, expert_bytes_per_cpu_layer: list[int]) -> bool:
    if mib < MOE_CACHE_MIN_TOTAL_MIB or not expert_bytes_per_cpu_layer:
        return False
    per_layer = mib / len(expert_bytes_per_cpu_layer)
    need = max(moe_cache_floor_mib(size) for size in expert_bytes_per_cpu_layer)
    return per_layer >= need


def reported_free_ram_bytes(ram: dict | None) -> int | None:
    """Free or available RAM when ``hardware.json`` actually reports it."""
    if not ram:
        return None
    for key in ("available_bytes", "free_bytes", "avail_bytes"):
        if ram.get(key) is None:
            continue
        try:
            return int(ram[key])
        except (TypeError, ValueError):
            continue
    return None


def load_none_headroom(hardware: dict | None, model_bytes: int) -> tuple[bool, str]:
    """Whether disabling mmap has comfortable system RAM.

    Comfortable when installed RAM is at least ``max(2 * model_bytes, model_bytes + 16 GiB)``,
    or when free/available RAM is reported and is at least ``model_bytes + 12 GiB``.
    A 32 GiB laptop loading an 18.6 GiB model fails the first test. A 256 GiB host passes it.
    """
    ram = (hardware or {}).get("ram") or {}
    try:
        total = int(ram.get("total_bytes") or 0)
    except (TypeError, ValueError):
        total = 0
    try:
        model_bytes = max(0, int(model_bytes or 0))
    except (TypeError, ValueError):
        model_bytes = 0
    need = max(2 * model_bytes, model_bytes + 16 * GIB)
    if total > 0 and total >= need:
        return True, (
            f"Installed RAM {total} bytes meets max(2 * model, model + 16 GiB) = {need} bytes."
        )
    free = reported_free_ram_bytes(ram)
    free_need = model_bytes + 12 * GIB
    if free is not None and free >= free_need:
        return True, (
            f"Available RAM {free} bytes meets model + 12 GiB = {free_need} bytes."
        )
    if free is None:
        free_note = " Available RAM was not reported."
    else:
        free_note = f" Available RAM {free} bytes is under model + 12 GiB = {free_need} bytes."
    return False, (
        f"Installed RAM {total} bytes is under max(2 * model, model + 16 GiB) = {need} bytes."
        + free_note
    )


def resolve_load_mode(
    requested: str | None,
    *,
    cpu_tensors: bool,
    lazy_required: bool,
    headroom: bool,
    headroom_reason: str,
) -> tuple[str | None, str | None, list[str]]:
    """Decide the ``--load-mode`` value to emit, and whether ``--lazy-mode on`` is required.

    ``auto`` (and an omitted flag) emits ``none`` only when CPU tensor overrides are in
    use and RAM headroom is comfortable. Otherwise the flag is omitted, which leaves
    llama.cpp on mmap. Explicit ``none`` and ``mmap`` override that choice.
    ``none`` is refused when lazy mode is required, because a lazy NVMe read needs mmap.
    The returned load mode is ``None`` when the flag should be omitted.
    """
    mode = (requested or "auto").strip().lower()
    warnings: list[str] = []
    if lazy_required and mode == "none":
        raise UserFacingError(
            "--load-mode none cannot be combined with --lazy-mode on. "
            "The lookup table is larger than half of detected RAM, and llama.cpp's "
            "lazy read requires mmap. Leave --load-mode at auto, or pass --load-mode mmap."
        )
    if lazy_required:
        if mode == "mmap":
            warnings.append(
                "Emitted --load-mode mmap with --lazy-mode on. Lazy NVMe reads require mmap."
            )
            return "mmap", "on", warnings
        if mode not in {"auto", "mmap"}:
            warnings.append(
                f"--load-mode {mode} was requested while --lazy-mode on is required. "
                "Lazy reads need mmap. Leaving --load-mode unset and emitting --lazy-mode on."
            )
        else:
            warnings.append(
                "Leaving --load-mode unset so the lookup table can be mmap'd. "
                "--load-mode none and --lazy-mode on cannot be used together."
            )
        return None, "on", warnings
    if mode == "mmap":
        return "mmap", None, warnings
    if mode == "none":
        return "none", None, warnings
    if mode in {"mlock", "mmap+mlock", "dio"}:
        return mode, None, warnings
    if mode != "auto":
        warnings.append(f"Unknown --load-mode {requested!r}. Treating it as auto.")
    if cpu_tensors and headroom:
        warnings.append(
            "CPU tensor overrides with comfortable RAM headroom. "
            + headroom_reason
            + " Emitted --load-mode none."
        )
        return "none", None, warnings
    if cpu_tensors and not headroom:
        warnings.append(
            "CPU tensor overrides usually want --load-mode none, but RAM headroom is tight. "
            + headroom_reason
            + " Leaving mmap on. Pass --load-mode none to force it, or --load-mode mmap to make mmap explicit."
        )
        return None, None, warnings
    return None, None, warnings


def choose_auto_kv(*, f16_bytes: int, q8_bytes: int, leftover_bytes: int, cache_bytes: int) -> str:
    """f16 only when the extra bytes fit beside placed experts and the MoE cache.

    On CUDA, llama.cpp PR 33682 (merged 7 Dec 2026, in the patch pin and in
    b13101) makes q8_0 about as fast as f16, so f16 is not chosen for speed.
    """
    extra = max(0, int(f16_bytes) - int(q8_bytes))
    room = int(leftover_bytes) - int(cache_bytes)
    if int(f16_bytes) > 0 and extra <= room:
        return "f16"
    return "q8_0"


def retarget_rdna_argv(argv: list[str], backend: str) -> list[str]:
    """Rewrite ROCm/HIP/Vulkan device names onto one backend. Indexes stay put."""
    prefix = "Vulkan" if backend == "vulkan" else "ROCm"

    def repl(match: re.Match[str]) -> str:
        return prefix + match.group(2)

    return [_RDNA.sub(repl, part) for part in argv]


# DDR4-3200 dual-channel class, used only when the plan has no DRAM figure.
# PCIe 4.0 x8 payload is the laptop-class link a host-fallback copy would cross.
_DEFAULT_CPU_RAM_BPS = 50e9
_DEFAULT_HOST_FALLBACK_BPS = pcie_peak_gbps(4, 8) * 1e9


def estimate_cold_expert_execution(
    *,
    expert_bytes: int,
    hot_expert_bytes: int,
    n_expert: int,
    n_expert_used: int = 1,
    draft_max: int = 1,
    dram_bytes_per_s: float | None = None,
    pcie_bytes_per_s: float | None = None,
) -> dict:
    """Analytical cold-expert cost. No weights are read and no token is generated.

    CPU-RAM execution reads the cold expert from system memory. GPU host
    fallback streams that same expert across PCIe on every token. A speculative
    verify of ``draft_max`` tokens (1 is plain decode) reads each participating
    expert once on the CPU, so the CPU read per output token is ``1/draft_max``.
    The host-fallback stream is not divided: the GPU still does not hold the
    weights. Hot fraction is a byte share, which treats experts as equally
    likely. A skewed router misses less often than this estimate.
    """
    try:
        drafts = int(draft_max)
    except (TypeError, ValueError):
        drafts = 1
    if drafts < 1:
        drafts = 1
    try:
        total = max(0, int(expert_bytes))
    except (TypeError, ValueError):
        total = 0
    try:
        hot = max(0, int(hot_expert_bytes))
    except (TypeError, ValueError):
        hot = 0
    if hot > total:
        hot = total
    cold = total - hot
    hot_fraction = (hot / total) if total else 1.0
    try:
        experts = int(n_expert)
    except (TypeError, ValueError):
        experts = 0
    try:
        k = int(n_expert_used)
    except (TypeError, ValueError):
        k = 1
    if k < 1:
        k = 1
    per_expert = (total / experts) if experts > 0 else 0.0
    bytes_per_token = (1.0 - hot_fraction) * k * per_expert
    read_factor = 1.0 / drafts
    dram_source = "caller"
    pcie_source = "caller"
    try:
        dram = float(dram_bytes_per_s) if dram_bytes_per_s is not None else 0.0
    except (TypeError, ValueError):
        dram = 0.0
    try:
        pcie = float(pcie_bytes_per_s) if pcie_bytes_per_s is not None else 0.0
    except (TypeError, ValueError):
        pcie = 0.0
    if dram <= 0:
        dram = _DEFAULT_CPU_RAM_BPS
        dram_source = "default-ddr4-3200-dual"
    if pcie <= 0:
        pcie = _DEFAULT_HOST_FALLBACK_BPS
        pcie_source = "default-pcie4-x8"
    cpu_s = (bytes_per_token * read_factor) / dram
    fallback_s = bytes_per_token / pcie
    prefer = cold > 0 and cpu_s <= fallback_s
    return {
        "cold_compute_mode": "cpu_ram",
        "estimated_cold_expert_bytes": int(cold),
        "estimated_hot_fraction": float(hot_fraction),
        "draft_max": drafts,
        "batch_amortized_cold_read_factor": float(read_factor),
        "bytes_per_token": float(bytes_per_token),
        "cpu_ram_us_per_token": cpu_s * 1e6,
        "host_fallback_us_per_token": fallback_s * 1e6,
        "dram_bytes_per_s": dram,
        "pcie_bytes_per_s": pcie,
        "dram_bandwidth_source": dram_source,
        "pcie_bandwidth_source": pcie_source,
        "prefer_cpu_ram": bool(prefer),
        "estimate": True,
    }


def format_cold_compute_note(estimate: dict) -> str:
    """One paragraph for the plan text. It does not add a runtime flag."""
    factor = float(estimate.get("batch_amortized_cold_read_factor") or 1.0)
    drafts = int(estimate.get("draft_max") or 1)
    cold = int(estimate.get("estimated_cold_expert_bytes") or 0)
    fraction = float(estimate.get("estimated_hot_fraction") or 0.0)
    if estimate.get("prefer_cpu_ram"):
        head = (
            "CPU-side cold-expert execution is preferred over GPU host-fallback / "
            "PCIe weight streaming. Cold experts stay in system RAM, so decode does "
            "not copy those weights across PCIe."
        )
    elif cold <= 0:
        head = (
            "No cold-expert bytes are parked in CPU RAM on this plan, so CPU-side "
            "cold execution is not preferred over keeping the experts on a GPU."
        )
    else:
        head = (
            "GPU host-fallback / PCIe weight streaming is estimated cheaper than "
            "CPU-RAM reads at these bandwidths. The cold experts are still the "
            "CPU-RAM tier when a split or a CPU placement puts them there."
        )
    if drafts > 1:
        tail = (
            "This draft_max is an opt-in batch size. It does not load a separate "
            "draft GGUF by itself."
        )
    else:
        tail = "Drafting stays off unless you opt in."
    return (
        f"{head} "
        f"Estimated cold-expert bytes {cold}, hot fraction {fraction:.3f}. "
        f"At draft_max {drafts}, the batch-amortized cold-expert read factor is "
        f"{factor:.3f} (1/draft_max: one batched verify reads each participating "
        "expert once, and the host-fallback stream is not divided). "
        "This is a bandwidth estimate, not a measured tok/s. "
        f"{tail}"
    )


def layer_seconds(
    expert_bytes: int,
    n_expert: int,
    k: int,
    bandwidth_bps: float,
    hops: int,
    hop_s: float,
) -> float:
    if n_expert <= 0 or bandwidth_bps <= 0 or k < 0:
        return float("inf")
    return (k * (expert_bytes / n_expert) / bandwidth_bps) + hops * hop_s


def build_plan(
    hardware: dict,
    model: ModelShape,
    profile: Profile | None,
    *,
    calibration: dict | None = None,
    specs: dict | None = None,
    n_ctx: int = 4096,
    n_parallel: int = 4,
    kv_type: str = "auto",
    load_mode: str | None = None,
    rdna_backend: str = "auto",
    spec_draft_n_max: int | None = None,
    slot_state_mib: int = SLOT_STATE_MIB_DEFAULT,
    qwen4_cache_low_mib: int = QWEN4_CACHE_LOW_MIB,
    qwen4_cache_high_mib: int = QWEN4_CACHE_HIGH_MIB,
    margin_floor_mib: int = 1024,
    margin_percent: int = 8,
    hop_us: float | None = None,
    cache_mib: int | None = None,
    cpu_share: float | None = None,
    whole_layer: bool = False,
    seed_path: str | None = None,
    heatmap_placement: dict | None = None,
    policy: str = "concentration",
    llama_server: str = "llama-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    frontend: str | None = None,
    gini_skew: float = 0.55,
    top_fraction: float = 0.20,
    top_share_skew: float = 0.80,
    entropy_max: float = 0.75,
    hot_coverage: float = 0.80,
    fast_interactive: bool = False,
) -> dict:
    specs = specs or load_specs()
    matched = match_hardware(hardware, specs)
    warnings = list(matched["warnings"]) + list(model.warnings) + list(hardware.get("warnings") or [])
    profile = profile or Profile(name="none", source="none", layers={}, notes=[], estimate=True)

    hop_s = (hop_us if hop_us is not None else float(specs["hop_us"])) * 1e-6
    if calibration and calibration.get("hop_us"):
        hop_s = float(calibration["hop_us"]) * 1e-6
        hop_source = "calibration"
    elif hop_us is not None:
        hop_source = "cli"
    else:
        hop_source = "spec-default"

    devices = _devices(
        hardware,
        matched,
        specs,
        calibration,
        margin_floor_mib,
        margin_percent,
        frontend,
        warnings,
    )
    cpu = _cpu_tier(matched, specs, calibration, hop_s)
    k = max(1, model.n_expert_used or 1)
    front = next((d for d in devices if d["role"] == "frontend"), None)
    slots = max(1, int(n_parallel))
    slot_each = max(0, int(slot_state_mib)) * MIB
    vendor = front.get("vendor") if front else None
    resolved_kv = kv_type
    kv_auto = kv_type == "auto"
    if kv_type == "q4_0" and vendor == "nvidia" and n_ctx >= LONG_CTX_NVIDIA_Q4:
        resolved_kv = "q8_0"
        warnings.append(
            f"q4_0 KV is not used for long CUDA context (n_ctx {n_ctx} >= {LONG_CTX_NVIDIA_Q4}). "
            "Using q8_0. This threshold is a policy, not a measured cliff."
        )
    elif kv_auto:
        # Place experts against the smaller cache. f16 is reconsidered after placement.
        resolved_kv = "q8_0"
    kv = kv_bytes(model, n_ctx, resolved_kv)
    if kv is None:
        kv = 0
        warnings.append(
            "KV cache bytes were not reserved. Head or embedding metadata is missing, "
            "so the frontend budget can be optimistic."
        )
    if front is not None:
        while slots > 1 and front["budget_bytes"] < model.dense_bytes + kv + slots * slot_each:
            slots -= 1
        if slots != n_parallel:
            warnings.append(
                f"Parallel slots reduced from {n_parallel} to {slots}. "
                f"Each slot reserves {slot_state_mib} MiB of fixed state "
                "(unverified Qwen 4 owner report; change it with --slot-state-mib)."
            )
    reserved = model.dense_bytes + kv + slots * slot_each
    if front is not None:
        front["budget_bytes"] = max(0, front["budget_bytes"] - reserved)
        front["reserved_bytes"] = reserved
        if front["budget_bytes"] == 0 and model.layers:
            warnings.append(
                "Frontend VRAM is full after attention, other dense tensors, KV, and the safety margin. "
                "Expert tensors will not be placed on it."
            )
    elif model.dense_bytes:
        warnings.append("No GPU was probed. Dense tensors and experts stay on the CPU.")

    reports = {}
    for index, layer in model.layers.items():
        counts = profile.counts(index)
        reports[index] = layer_report(
            counts,
            layer.expert_bytes,
            layer.n_expert,
            hot_coverage=hot_coverage,
            gini_skew=gini_skew,
            top_fraction=top_fraction,
            top_share_skew=top_share_skew,
            entropy_max=entropy_max,
        )
        if reports[index].get("counts_length_mismatch"):
            warnings.append(
                f"Layer {index} profile has {len(counts) if counts is not None else 0} experts, "
                f"the model has {layer.n_expert}. That layer is treated as unknown."
            )
            continue
        if policy == "concentration":
            reports[index]["class"] = classify_layer(
                counts,
                gini_skew=gini_skew,
                top_fraction=top_fraction,
                top_share_skew=top_share_skew,
                entropy_max=entropy_max,
            )
        elif policy == "cpu":
            reports[index]["class"] = "forced-cpu"
        else:
            reports[index]["class"] = "contiguous"

    order = _candidate_order(model, reports, policy)
    assignments: dict[int, dict] = {}
    for index in order:
        layer = model.layers[index]
        kind = reports[index]["class"]
        if policy == "cpu" or (policy == "concentration" and kind == "skewed"):
            assignments[index] = _assign_cpu(layer, reports[index], cpu, k, hop_s, "skewed" if kind == "skewed" else "baseline-cpu")
            continue
        if policy == "concentration" and kind == "empty":
            assignments[index] = _assign_cpu(layer, reports[index], cpu, k, hop_s, "no-hits")
            continue
        placed = _place_on_gpu(layer, reports[index], devices, cpu, k, hop_s, whole_layer=False)
        if placed is None and whole_layer:
            placed = _place_on_gpu(layer, reports[index], devices, cpu, k, hop_s, whole_layer=True)
        if placed is None:
            reason = "no-faster-gpu-fit"
            assignments[index] = _assign_cpu(layer, reports[index], cpu, k, hop_s, reason)
        else:
            assignments[index] = placed

    split_layers = {
        index for index, layer in model.layers.items() if 0 < layer.n_hot < layer.n_expert
    }
    for index, rec in assignments.items():
        if index not in split_layers:
            continue
        rec["split"] = True
        if rec["device"] == "CPU":
            rec["vram_waste_bytes"] = 0
        else:
            # The cold tail is the .weight.cold tensor on CPU. VRAM waste is
            # only the experts inside the hot tensor that the profile did not
            # count as hot.
            rec["vram_waste_bytes"] = _hot_slice_remainder(model.layers[index], reports[index])
    cache = _cache(
        model,
        assignments,
        reports,
        devices,
        cpu,
        matched,
        calibration,
        cache_mib,
        cpu_share,
        hot_coverage,
        (qwen4_cache_low_mib, qwen4_cache_high_mib) if is_qwen4(model) and cache_mib is None else None,
    )
    env = {}
    ram_total = (hardware.get("ram") or {}).get("total_bytes") or 0
    if ram_total and model.total_bytes > 1.2 * ram_total:
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
        warnings.append(
            "Model bytes exceed 1.2x detected RAM. llama.cpp enables direct I/O for "
            "unpinned mmap experts in that regime. LLAMA_MOE_CACHE_DIRECT_IO=1 is suggested, not measured."
        )
    lookup_tier = "cpu"
    pin_lookup = is_qwen4(model)
    if model.lookup_bytes and ram_total and model.lookup_bytes > ram_total // 2:
        lookup_tier = "nvme"
        warnings.append(
            "The n-gram lookup table is larger than half of detected RAM. It stays off every GPU. "
            "--lazy-mode on can read per_layer_token_embd from NVMe, and that mode requires mmap."
        )
    cpu_tensors = any(rec["device"] == "CPU" for rec in assignments.values()) or pin_lookup
    headroom, headroom_reason = load_none_headroom(hardware, model.total_bytes)
    resolved_load, resolved_lazy, load_warnings = resolve_load_mode(
        load_mode,
        cpu_tensors=cpu_tensors,
        lazy_required=lookup_tier == "nvme",
        headroom=headroom,
        headroom_reason=headroom_reason,
    )
    warnings.extend(load_warnings)
    if kv_auto and front is not None and vendor in {"nvidia", "amd"}:
        f16_bytes = kv_bytes(model, n_ctx, "f16") or 0
        q8_bytes = kv_bytes(model, n_ctx, "q8_0") or 0
        cache_bytes = int(cache.get("moe_cache_mib") or 0) * MIB
        picked = choose_auto_kv(
            f16_bytes=f16_bytes,
            q8_bytes=q8_bytes,
            leftover_bytes=int(front.get("budget_bytes") or 0),
            cache_bytes=cache_bytes,
        )
        if picked != resolved_kv:
            resolved_kv = picked
            kv = kv_bytes(model, n_ctx, resolved_kv) or kv
        elif f16_bytes > 0 and vendor == "nvidia":
            warnings.append(
                "Using q8_0 KV. llama.cpp PR 33682 (merged 7 Dec 2026, in the patch pin and in b13101) "
                "makes q8_0 about as fast as f16 on CUDA. f16 would take bytes from placed experts or the MoE cache."
            )
        elif f16_bytes > 0:
            warnings.append(
                "f16 KV does not fit on this frontend without shrinking placed experts or the MoE cache. Using q8_0."
            )
    drafts = clamp_spec_drafts(spec_draft_n_max, warnings)
    if drafts and int(getattr(model, "mtp_bytes", 0) or 0) > 0:
        warnings.append(
            f"--spec-type draft-mtp loads the NextN/MTP block(s) {list(getattr(model, 'mtp_layers', []))} "
            f"({int(model.mtp_bytes) / MIB:.0f} MiB). Expert placement does not count those bytes."
        )
    backend = rdna_backend
    if backend == "auto":
        backend = str((calibration or {}).get("rdna_backend") or "rocm")
    if backend not in {"rocm", "vulkan"}:
        warnings.append(f"Unknown rdna backend {backend!r}. Using rocm.")
        backend = "rocm"

    argv = build_argv(
        llama_server=llama_server,
        model_path=model.path or "model.gguf",
        devices=devices,
        assignments=assignments,
        cache=cache,
        n_ctx=n_ctx,
        n_parallel=slots,
        kv_type=resolved_kv,
        host=host,
        port=port,
        whole_layer_layers=[i for i, a in assignments.items() if a.get("whole_layer")],
        split_layers=split_layers,
        seed_path=seed_path,
    )
    if pin_lookup:
        argv += ["-ot", "per_layer_token_embd=CPU", "-ot", r"\.ple_=CPU", "-ot", r"\.engram_=CPU"]
    argv = collapse_ot(argv)
    if resolved_load:
        argv += ["--load-mode", resolved_load]
    if resolved_lazy:
        argv += ["--lazy-mode", resolved_lazy]
    if drafts is not None:
        if drafts > 0:
            argv += ["--spec-type", "draft-mtp"]
        argv += ["--spec-draft-n-max", str(drafts)]
    if backend == "vulkan":
        argv = retarget_rdna_argv(argv, "vulkan")
    has_amd = any((gpu.get("vendor") == "amd") for gpu in hardware.get("gpus", []))
    alternate = retarget_rdna_argv(argv, "rocm" if backend == "vulkan" else "vulkan") if has_amd else None
    layers_out = [assignments[i] for i in sorted(assignments)]
    cold_compute = _cold_compute_for_plan(
        model,
        assignments,
        cpu,
        devices,
        draft_max=drafts if drafts else 1,
    )
    text = render_plan(
        model,
        devices,
        cpu,
        layers_out,
        cache,
        hop_s,
        hop_source,
        k,
        warnings,
        shlex.join(argv),
    )
    text = text.rstrip("\n") + "\n\n" + format_cold_compute_note(cold_compute) + "\n"
    if heatmap_placement:
        text = text.rstrip("\n") + "\n\n" + format_plan_attachment(heatmap_placement)
    payload = {
        "schema": "tierwiseai.plan.v1",
        "estimate": True,
        "estimate_note": (
            "Every microsecond figure is a bandwidth cost-model estimate. "
            "No token was generated and no GPU was timed."
        ),
        "policy": policy,
        "whole_layer": whole_layer,
        "argv": argv,
        "command": shlex.join(argv),
        "env": env,
        "parallel": slots,
        "ctx": n_ctx,
        "host": host,
        "port": port,
        "openai_base_url": f"http://{host}:{port}/v1",
        "k": k,
        "hop_us": hop_s * 1e6,
        "hop_source": hop_source,
        "kv_bytes": kv,
        "kv_type": resolved_kv,
        "load_mode": resolved_load,
        "load_mode_requested": (load_mode or "auto"),
        "load_mode_headroom": headroom,
        "lazy_mode": resolved_lazy,
        "lookup_tier": lookup_tier if pin_lookup else None,
        "spec_draft_n_max": drafts,
        "rdna_backend": backend,
        "rdna_alternate_argv": alternate,
        "rdna_alternate_command": None if alternate is None else shlex.join(alternate),
        "slot_state_mib": slot_state_mib,
        "devices": [_public_device(d) for d in devices],
        "cpu": _public_cpu(cpu),
        "layers": layers_out,
        "cache": cache,
        "warnings": warnings,
        "profile": {"name": profile.name, "source": profile.source, "estimate": profile.estimate},
        "model": {
            "source": model.source,
            "architecture": model.architecture,
            "n_layer": model.n_layer,
            "n_expert": model.n_expert,
            "dense_bytes": model.dense_bytes,
            "expert_bytes": model.expert_bytes,
        },
        "split_layers": sorted(split_layers),
        "seed_path": seed_path,
        "cold_compute": cold_compute,
        "human": text,
    }
    if heatmap_placement:
        payload["heatmap"] = heatmap_placement
    if fast_interactive:
        from tierwiseai.fast_interactive import apply_fast_interactive, mtp_blocks_for_model

        payload = apply_fast_interactive(payload, mtp_blocks=mtp_blocks_for_model(model))
    return payload


def demote_coldest(plan: dict, device: str) -> dict:
    """Move the lowest hits-per-byte layer off ``device`` and rebuild the command.

    Used when a live supervisor sees VRAM pressure. The rebuilt command is still
    an estimate of the new placement, not a measurement.
    """
    on_device = [layer for layer in plan["layers"] if layer["device"] == device]
    if not on_device:
        plan = dict(plan)
        plan["warnings"] = list(plan.get("warnings") or []) + [f"No layer on {device} to demote."]
        return plan
    victim = min(on_device, key=lambda layer: (layer.get("hits_per_byte") or 0.0, -layer["layer"]))
    layers = []
    for layer in plan["layers"]:
        if layer["layer"] != victim["layer"]:
            layers.append(layer)
            continue
        moved = dict(layer)
        moved["device"] = "CPU"
        moved["whole_layer"] = False
        moved["hops"] = 0
        moved["reason"] = "demoted-after-spill"
        moved["vram_waste_bytes"] = 0
        moved["time_us"] = moved.get("time_cpu_us")
        layers.append(moved)
    rebuilt = dict(plan)
    rebuilt["layers"] = layers
    groups: dict[int, str] = {layer["layer"]: layer["device"] for layer in layers}
    # Rebuild overrides from the stored argv's binary and model, then the new groups.
    binary = plan["argv"][0]
    model_path = "model.gguf"
    if "-m" in plan["argv"]:
        model_path = plan["argv"][plan["argv"].index("-m") + 1]
    devices = [dict(dev) for dev in plan["devices"]]
    freed = int(victim.get("placed_bytes") or 0)
    for dev in devices:
        if dev.get("llama_device") == device:
            dev["budget_bytes_after_placement"] = int(dev.get("budget_bytes_after_placement") or 0) + freed
    cache = _cache_after_demote(plan.get("cache") or {}, layers, devices)
    argv = _argv_from_groups(
        binary,
        model_path,
        devices,
        groups,
        cache,
        plan.get("ctx") or 4096,
        plan.get("parallel") or 1,
        plan.get("kv_type") or "q8_0",
        plan.get("host") or "127.0.0.1",
        plan.get("port") or 8080,
        [layer["layer"] for layer in layers if layer.get("whole_layer")],
        set(plan.get("split_layers") or []),
        plan.get("seed_path"),
        plan.get("load_mode"),
        plan.get("lazy_mode"),
        plan.get("spec_draft_n_max"),
        bool(plan.get("lookup_tier")),
    )
    if plan.get("rdna_backend") == "vulkan":
        argv = retarget_rdna_argv(argv, "vulkan")
    rebuilt["argv"] = argv
    rebuilt["command"] = shlex.join(argv)
    rebuilt["cache"] = cache
    rebuilt["devices"] = devices
    rebuilt["estimate"] = True
    rebuilt["warnings"] = list(plan.get("warnings") or []) + [
        f"Demoted layer {victim['layer']} off {device} after a spill signal. "
        "The new command has not been loaded."
    ]
    rebuilt["human"] = plan.get("human", "") + f"\n\nDemoted layer {victim['layer']} from {device} to CPU.\n"
    return rebuilt


def build_argv(
    *,
    llama_server: str,
    model_path: str,
    devices: list[dict],
    assignments: dict[int, dict],
    cache: dict,
    n_ctx: int,
    n_parallel: int,
    kv_type: str,
    host: str,
    port: int,
    whole_layer_layers: list[int],
    split_layers: set[int] | None = None,
    seed_path: str | None = None,
) -> list[str]:
    groups = {i: a["device"] for i, a in assignments.items()}
    return _argv_from_groups(
        llama_server,
        model_path,
        devices,
        groups,
        cache,
        n_ctx,
        n_parallel,
        kv_type,
        host,
        port,
        whole_layer_layers,
        split_layers,
        seed_path,
    )


def _unsplit_pattern(layers: list[int]) -> str:
    alt = "|".join(str(i) for i in sorted(layers))
    return rf"blk\.({alt})\.{EXPERT_BODY}"


def _argv_from_groups(
    llama_server,
    model_path,
    devices,
    groups: dict[int, str],
    cache: dict,
    n_ctx: int,
    n_parallel: int,
    kv_type: str,
    host: str,
    port: int,
    whole_layer_layers: list[int],
    split_layers: set[int] | None = None,
    seed_path: str | None = None,
    load_mode: str | None = None,
    lazy_mode: str | None = None,
    spec_draft_n_max: int | None = None,
    pin_lookup: bool = False,
) -> list[str]:
    active = set(groups.values())
    used = []
    for dev in devices:
        name = dev["llama_device"]
        if name in used:
            continue
        if dev.get("role") == "frontend" or name in active:
            used.append(name)
    argv = [llama_server, "-m", model_path]
    if used:
        argv += ["--device", ",".join(used), "--split-mode", "none", "--main-gpu", "0", "-ngl", "all"]
    else:
        argv += ["--device", "none"]
    argv += ["--fit", "off"]
    by_device: dict[str, list[int]] = {}
    split_hot: dict[str, list[int]] = {}
    split_cold: dict[str, list[int]] = {}
    whole = set(whole_layer_layers)
    splits = set(split_layers or [])
    for layer, device in sorted(groups.items()):
        if layer in whole and device != "CPU":
            continue
        if layer in splits:
            split_hot.setdefault(device, []).append(layer)
            # The cold tail stays in host memory. The hot prefix uses the planned device.
            split_cold.setdefault("CPU", []).append(layer)
            continue
        by_device.setdefault(device, []).append(layer)
    for device, layers in by_device.items():
        if device == "CPU" and set(layers) == set(groups) and not whole and not splits:
            argv += ["-ot", rf"\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"]
            break
        if layers:
            argv += ["-ot", _unsplit_pattern(layers) + "=" + device]
    for device, layers in split_hot.items():
        argv += ["-ot", _expert_pattern(layers, cold=False) + "=" + device]
    for device, layers in split_cold.items():
        argv += ["-ot", _expert_pattern(layers, cold=True) + "=" + device]
    whole_by: dict[str, list[int]] = {}
    for layer in sorted(whole):
        device = groups.get(layer)
        if device and device != "CPU":
            whole_by.setdefault(device, []).append(layer)
    for device, layers in whole_by.items():
        alt = "|".join(str(i) for i in layers)
        argv += ["-ot", rf"blk\.({alt})\.={device}"]
    if cache.get("moe_cache_mib"):
        argv += ["--moe-cache-mib", str(int(cache["moe_cache_mib"]))]
        if cache.get("cpu_share") is not None:
            argv += ["--moe-cache-cpu-share", f"{float(cache['cpu_share']):.2f}"]
    if seed_path:
        argv += ["--moe-cache-seed", seed_path]
    if pin_lookup:
        # regex_search: these names never match an expert tensor. Always CPU, never a GPU.
        argv += ["-ot", "per_layer_token_embd=CPU"]
        argv += ["-ot", r"\.ple_=CPU"]
        argv += ["-ot", r"\.engram_=CPU"]
    if load_mode:
        argv += ["--load-mode", load_mode]
    if lazy_mode:
        argv += ["--lazy-mode", lazy_mode]
    if spec_draft_n_max is not None:
        if int(spec_draft_n_max) > 0:
            argv += ["--spec-type", "draft-mtp"]
        argv += ["--spec-draft-n-max", str(int(spec_draft_n_max))]
    argv += [
        "--ctx-size",
        str(n_ctx),
        "--parallel",
        str(n_parallel),
        "--cache-type-k",
        kv_type,
        "--cache-type-v",
        kv_type,
        "--host",
        host,
        "--port",
        str(port),
    ]
    return collapse_ot(argv)


def _expert_pattern(layers: list[int], *, cold: bool = False) -> str:
    alt = "|".join(str(i) for i in sorted(layers))
    # Anchored so the hot pattern does not also match the .weight.cold tensor.
    # llama.cpp uses std::regex_search.
    if cold:
        return rf"blk\.({alt})\.{EXPERT_BODY}\.weight\.cold$"
    return rf"blk\.({alt})\.{EXPERT_BODY}\.weight$"


def _devices(hardware, matched, specs, calibration, floor, percent, frontend_name, warnings):
    by_pci = {g.get("pci_id"): g for g in matched["gpus"]}
    eff_vram = float(specs["efficiency"]["vram"])
    chosen = []
    for gpu in hardware.get("gpus", []):
        if not gpu.get("llama_device"):
            warnings.append(f"Skipping {gpu.get('name')}: no llama.cpp device name.")
            continue
        info = by_pci.get(gpu.get("pci_id")) or {}
        peak = info.get("bandwidth_gbps")
        if not peak:
            warnings.append(f"Skipping {gpu.get('name')}: no published VRAM bandwidth.")
            continue
        bw = float(peak) * 1e9 * eff_vram
        source = f"published {peak} GB/s * {eff_vram}"
        free = int(gpu.get("vram_free_mib") or 0)
        total = int(gpu.get("vram_total_mib") or 0)
        budget = max(0, free * MIB - margin_mib(total, floor, percent) * MIB)
        h2d = None
        if calibration:
            h2d = (calibration.get("host_to_device_gbps") or {}).get(gpu.get("pci_id"))
        link = info.get("link") or {}
        copy_gbps = float(h2d) if h2d else link.get("effective_gbps")
        chosen.append(
            {
                "llama_device": gpu["llama_device"],
                "name": gpu.get("name"),
                "pci_id": gpu.get("pci_id"),
                "vendor": gpu.get("vendor"),
                "role": "expert",
                "bandwidth_bps": bw,
                "bandwidth_source": source,
                "estimate": True,
                "budget_bytes": budget,
                "free_mib": free,
                "total_mib": total,
                "margin_mib": margin_mib(total, floor, percent),
                "copy_bps": None if not copy_gbps else float(copy_gbps) * 1e9,
                "copy_source": "calibration" if h2d else link.get("source"),
                "hops": 2,
            }
        )
    if not chosen:
        return []
    front = None
    if frontend_name:
        front = next((d for d in chosen if d["llama_device"] == frontend_name), None)
        if front is None:
            warnings.append(f"Requested frontend {frontend_name} was not found. Using the default.")
    if front is None:
        nvidia = [d for d in chosen if d.get("vendor") == "nvidia"]
        pool = nvidia or chosen
        front = min(pool, key=lambda d: _llama_ordinal(d["llama_device"]))
    front["role"] = "frontend"
    front["hops"] = 0
    others = [d for d in chosen if d is not front]
    others.sort(key=lambda d: (-d["bandwidth_bps"], d["llama_device"]))
    return [front, *others]


def _cpu_tier(matched, specs, calibration, hop_s):
    peak = matched.get("ram", {}).get("bandwidth_gbps")
    eff = float(specs["efficiency"]["dram"])
    if calibration and calibration.get("ram_triad_gbps"):
        bw = float(calibration["ram_triad_gbps"]) * 1e9
        source = "calibration ram triad (already effective)"
        estimate = bool(calibration.get("mock"))
    elif peak:
        bw = float(peak) * 1e9 * eff
        scope = (matched.get("ram") or {}).get("bandwidth_scope") or "published"
        source = f"{scope} {peak} GB/s * {eff}"
        estimate = True
    else:
        bw = 100e9
        source = "fallback 100 GB/s because DIMM channels are unverified"
        estimate = True
    return {
        "llama_device": "CPU",
        "bandwidth_bps": bw,
        "bandwidth_source": source,
        "estimate": estimate,
        "hops": 0,
        "hop_s": hop_s,
    }


def _candidate_order(model: ModelShape, reports: dict, policy: str) -> list[int]:
    indexes = sorted(model.layers)
    if policy != "concentration":
        return indexes

    def key(index: int):
        kind = reports[index]["class"]
        hpb = reports[index]["hits_per_byte"] if kind == "spread" else 0.0
        # Skewed and empty are handled before ranking; they still need a stable order.
        rank = {"spread": 2, "unknown": 1, "empty": 0, "skewed": 0}.get(kind, 0)
        return (rank, hpb, -index)

    return sorted(indexes, key=key, reverse=True)


def _place_on_gpu(layer, report, devices, cpu, k, hop_s, *, whole_layer: bool):
    need = layer.expert_bytes + (layer.dense_bytes if whole_layer else 0)
    cpu_t = layer_seconds(layer.expert_bytes, layer.n_expert, k, cpu["bandwidth_bps"], 0, hop_s)
    for dev in devices:
        if dev["budget_bytes"] < need:
            continue
        hops = 0 if whole_layer or dev["role"] == "frontend" else dev["hops"]
        t = layer_seconds(layer.expert_bytes, layer.n_expert, k, dev["bandwidth_bps"], hops, hop_s)
        if t >= cpu_t:
            continue
        dev["budget_bytes"] -= need
        return _record(
            layer, report, dev["llama_device"], t, cpu_t, hops, "placed", whole_layer, dev, k, hop_s, need
        )
    return None


def _assign_cpu(layer, report, cpu, k, hop_s, reason):
    t = layer_seconds(layer.expert_bytes, layer.n_expert, k, cpu["bandwidth_bps"], 0, hop_s)
    return _record(layer, report, "CPU", t, t, 0, reason, False, None, k, hop_s)


def _llama_ordinal(name: str) -> tuple[int, int, str]:
    for prefix in ("CUDA", "ROCm", "HIP"):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            family = 0 if prefix == "CUDA" else 1
            return (family, int(name[len(prefix):]), name)
    return (9, 0, name)


def _hot_slice_remainder(layer, report) -> int:
    """Cold bytes still inside the hot tensor, not the cold tail on CPU."""
    tensor_n = int(layer.n_hot or 0)
    profile_n = int(report.get("n_hot") or 0)
    if tensor_n <= 0:
        return 0
    extra = max(0, tensor_n - profile_n)
    if layer.cold_expert_bytes > 0:
        per = layer.expert_bytes / tensor_n
    else:
        per = layer.expert_bytes / layer.n_expert if layer.n_expert else 0
    return int(round(extra * per))


def _layer_hot_bytes(layer: dict) -> int:
    expert = int(layer.get("expert_bytes") or 0)
    n_hot = int(layer.get("n_hot") or 0)
    n_expert = int(layer.get("n_expert") or 0)
    if n_hot <= 0 or n_expert <= 0:
        return int(expert * 0.25)
    return int(expert * n_hot / n_expert)


def _cache_after_demote(cache: dict, layers: list[dict], devices: list[dict]) -> dict:
    """Recompute the MoE cache after a layer moves to the CPU.

    An explicit ``--moe-cache-mib`` (source ``user``) is left as set. The
    hot-byte and leftover figures are still updated so the report is not stale.
    """
    updated = dict(cache)
    cpu_layers = [layer for layer in layers if layer.get("device") == "CPU"]
    hot = sum(_layer_hot_bytes(layer) for layer in cpu_layers)
    leftover = sum(max(0, int(dev.get("budget_bytes_after_placement") or 0)) for dev in devices)
    updated["hot_bytes"] = hot
    updated["leftover_vram_bytes"] = leftover
    notes = list(updated.get("notes") or [])
    if updated.get("source") == "user":
        notes.append("moe_cache_mib was set explicitly and was not recomputed after demote.")
        updated["notes"] = notes
        return updated
    suggested = min(hot, leftover) // MIB if cpu_layers else 0
    updated["moe_cache_mib"] = int(suggested)
    updated["source"] = "hot-set estimate after demote"
    updated["estimate"] = True
    notes.append(
        "Cache size was recomputed after demote from the CPU-resident hot bytes, "
        "capped by VRAM left. Still a cost-model estimate."
    )
    updated["notes"] = notes
    return updated


def _record(layer, report, device, time_s, cpu_s, hops, reason, whole_layer, dev, k, hop_s, placed_bytes=0):
    cold = int(report["cold_bytes_if_whole_layer_in_vram"])
    on_gpu = device != "CPU"
    copy_us = None
    if dev and dev.get("copy_bps"):
        copy_s = layer_seconds(layer.expert_bytes, layer.n_expert, k, dev["copy_bps"], 0, hop_s)
        copy_us = copy_s * 1e6
    return {
        "layer": layer.index,
        "device": device,
        "reason": reason,
        "class": report["class"],
        "whole_layer": whole_layer,
        "hops": hops,
        "expert_bytes": layer.expert_bytes,
        "hits_per_byte": report["hits_per_byte"],
        "gini": report["gini"],
        "entropy": report["entropy"],
        "top20_share": report["top20_share"],
        "n_hot": report.get("n_hot"),
        "n_expert": layer.n_expert,
        "placed_bytes": int(placed_bytes) if on_gpu else 0,
        "time_us": time_s * 1e6,
        "time_cpu_us": cpu_s * 1e6,
        "estimate": True,
        "vram_waste_bytes": cold if on_gpu else 0,
        "hypothetical_whole_vram_waste_bytes": cold,
        "pcie_copy_us": copy_us,
        "pcie_copy_note": (
            "Cost of uploading the top-k experts to this GPU and running them there. "
            "Shown for comparison. The planner executes experts on the device that stores them."
            if copy_us is not None
            else None
        ),
    }


def _cache(model, assignments, reports, devices, cpu, matched, calibration, cache_mib, cpu_share, coverage, cache_band=None):
    cpu_layers = [i for i, a in assignments.items() if a["device"] == "CPU"]
    hot = 0
    assumed = False
    for index in cpu_layers:
        layer = model.layers[index]
        counts = None
        # reports already consumed counts; recover hot count from the report
        n_hot = reports[index]["n_hot"]
        if n_hot <= 0:
            hot += int(layer.expert_bytes * 0.25)
            assumed = True
        else:
            hot += int(layer.expert_bytes * n_hot / max(1, layer.n_expert))
    leftover = sum(max(0, d["budget_bytes"]) for d in devices)
    suggested = min(hot, leftover) // MIB if cpu_layers else 0
    share, share_note = _cpu_share(cpu, devices, calibration, matched, cpu_share)
    notes = [
        "Cache size is an estimate of the hot expert bytes on CPU-resident layers, "
        "capped by VRAM left after static placement. Run llama.cpp scripts/moe-cache-tune.py "
        "before trusting --moe-cache-mib. The cache is split across GPUs by llama.cpp."
    ]
    if cache_mib is not None:
        source = "user"
        mib = int(cache_mib)
    elif cache_band and cpu_layers:
        low, high = int(cache_band[0]), int(cache_band[1])
        leftover_mib = leftover // MIB
        source = "qwen4-owner-report-band"
        if leftover_mib >= high:
            mib = high
        elif leftover_mib >= low:
            mib = low
        else:
            mib = int(suggested)
            source = "hot-set estimate"
            notes.append(
                f"The unverified {low}-{high} MiB Qwen 4 cache band does not fit in "
                f"{leftover_mib} MiB of leftover VRAM. Using the hot-set estimate."
            )
        if source == "qwen4-owner-report-band":
            notes.append(
                "Cache MiB is the unverified owner-reported 12-14 GiB band, not a measurement. "
                "Override it with --moe-cache-mib."
            )
    else:
        source = "hot-set estimate"
        mib = int(suggested)
    if assumed:
        notes.append(
            "Some CPU layers had no hit distribution. Their contribution to the cache "
            "is 25% of the layer, which is a placeholder, not a measurement."
        )
    if not cpu_layers:
        mib = 0 if cache_mib is None else mib
        notes.append("No expert layer stayed on the CPU, so the MoE cache is unused.")
    suggested = int(mib)
    emit = cache_mib is not None or moe_cache_should_emit(
        suggested,
        [model.layers[index].expert_bytes for index in cpu_layers],
    )
    if suggested and not emit:
        notes.append(
            f"Not emitting --moe-cache-mib {suggested}. "
            f"Automatic caches need at least {MOE_CACHE_MIN_TOTAL_MIB} MiB and "
            f"at least {MOE_CACHE_MIN_PER_LAYER_MIB} MiB per CPU expert layer, "
            f"or {MOE_CACHE_LAYER_FRACTION:.0%} of that layer's experts, whichever is larger. "
            "On a 6 GB RTX 3060, 267 MiB across 38 Qwen3-30B layers (about 7 MiB each) "
            "cut decode from 22.22 to 12.88 tok/s. Pass --moe-cache-mib to force a size."
        )
        mib = 0
    return {
        "moe_cache_mib": mib,
        "suggested_mib": suggested,
        "emitted": bool(mib),
        "cpu_share": share,
        "estimate": source != "user" or bool(calibration and calibration.get("mock")),
        "source": source,
        "hot_bytes": hot,
        "leftover_vram_bytes": leftover,
        "cpu_share_note": share_note,
        "notes": notes,
    }


def _cpu_share(cpu, devices, calibration, matched, override):
    if override is not None:
        return float(override), "CPU share was set on the command line."
    pcie = 0.0
    for dev in devices:
        if dev.get("copy_bps"):
            pcie = max(pcie, dev["copy_bps"])
    if pcie <= 0:
        return 0.0, "No PCIe effective bandwidth was available. Leaving --moe-cache-cpu-share at 0."
    if cpu["bandwidth_bps"] > pcie:
        return (
            0.5,
            "Estimate: effective DRAM bandwidth is above the PCIe copy bandwidth, "
            "so a 0.5 CPU share is a starting point. llama.cpp's moe-cache-tune.py "
            "should pick the real share. 0.5 is not a measurement.",
        )
    return (
        0.0,
        "Effective DRAM bandwidth does not exceed PCIe, so the share stays at the llama.cpp default of 0.",
    )


def _resident_expert_bytes(model: ModelShape, assignments: dict[int, dict]) -> tuple[int, int]:
    """GPU-resident expert bytes, then CPU-RAM expert bytes.

    A split layer keeps the hot tensor on its device and the ``.weight.cold``
    tail in CPU RAM. An unsplit CPU layer counts its whole expert tensor as cold.
    """
    hot = 0
    cold = 0
    for index, rec in assignments.items():
        layer = model.layers[index]
        hot_tensor = max(0, int(layer.expert_bytes))
        cold_tensor = max(0, int(layer.cold_expert_bytes))
        if rec.get("split") and rec.get("device") != "CPU":
            hot += hot_tensor
            cold += cold_tensor
        elif rec.get("device") == "CPU":
            cold += hot_tensor + cold_tensor
        else:
            hot += hot_tensor + cold_tensor
    return hot, cold


def _cold_compute_for_plan(model, assignments, cpu, devices, *, draft_max: int) -> dict:
    hot, cold = _resident_expert_bytes(model, assignments)
    pcie = 0.0
    for dev in devices:
        try:
            copy = float(dev.get("copy_bps") or 0.0)
        except (TypeError, ValueError):
            copy = 0.0
        if copy > pcie:
            pcie = copy
    try:
        dram = float(cpu.get("bandwidth_bps") or 0.0)
    except (TypeError, ValueError):
        dram = 0.0
    estimate = estimate_cold_expert_execution(
        expert_bytes=hot + cold,
        hot_expert_bytes=hot,
        n_expert=max(1, int(model.n_expert or 1)),
        n_expert_used=max(1, int(model.n_expert_used or 1)),
        draft_max=draft_max,
        dram_bytes_per_s=dram if dram > 0 else None,
        pcie_bytes_per_s=pcie if pcie > 0 else None,
    )
    estimate["cold_compute_tier"] = "cpu_ram"
    return estimate


def _public_device(dev: dict) -> dict:
    return {
        "llama_device": dev["llama_device"],
        "name": dev["name"],
        "role": dev["role"],
        "bandwidth_gbps_effective": dev["bandwidth_bps"] / 1e9,
        "bandwidth_source": dev["bandwidth_source"],
        "estimate": True,
        "budget_bytes_after_placement": dev["budget_bytes"],
        "margin_mib": dev["margin_mib"],
        "hops_for_experts_only": dev["hops"],
    }


def _public_cpu(cpu: dict) -> dict:
    return {
        "bandwidth_gbps_effective": cpu["bandwidth_bps"] / 1e9,
        "bandwidth_source": cpu["bandwidth_source"],
        "estimate": cpu["estimate"],
    }


def render_plan(model, devices, cpu, layers, cache, hop_s, hop_source, k, warnings, command) -> str:
    lines = [
        "TierWiseAI plan (alpha). Every time below is a cost-model estimate, not a measurement.",
        "",
        "Attention, the router, shared experts, and KV stay on the frontend.",
        "Expert tensors are executed on the device that stores them.",
        f"Top-k = {k}. Hop = {hop_s * 1e6:.1f} µs ({hop_source}) per crossing, two crossings when experts leave the frontend.",
        "",
        "Devices",
    ]
    if not devices:
        lines.append("  (no GPU)")
    for dev in devices:
        lines.append(
            f"  {dev['llama_device']:8} {dev['role']:9} {dev['name']}  "
            f"eff {dev['bandwidth_bps'] / 1e9:.1f} GB/s ({dev['bandwidth_source']})"
        )
    lines.append(
        f"  {'CPU':8} {'host':9} eff {cpu['bandwidth_bps'] / 1e9:.1f} GB/s ({cpu['bandwidth_source']})"
    )
    used = {layer["device"] for layer in layers}
    unused = [
        dev["llama_device"]
        for dev in devices
        if dev["llama_device"] not in used and dev.get("role") != "frontend"
    ]
    if unused:
        lines.append("No expert layer was placed on: " + ", ".join(unused) + ". Those devices are omitted from --device.")
    lines.append("")
    lines.append("Layers")
    lines.append("  idx  device  class     waste_in_vram_MiB  est_us")
    for layer in layers:
        waste = layer["vram_waste_bytes"] / MIB
        lines.append(
            f"  {layer['layer']:3}  {layer['device']:7} {layer['class']:9} {waste:8.1f}  {layer['time_us']:8.1f}  {layer['reason']}"
        )
    lines.append("")
    lines.append(
        f"MoE cache: --moe-cache-mib {cache['moe_cache_mib']}  "
        f"--moe-cache-cpu-share {cache['cpu_share']:.2f}"
    )
    lines.append(cache["cpu_share_note"])
    for note in cache["notes"]:
        lines.append(note)
    if warnings:
        lines.append("")
        lines.append("Warnings")
        for warning in warnings:
            lines.append(f"  - {warning}")
    lines.append("")
    lines.append("llama-server")
    lines.append(command)
    lines.append("")
    split_here = [layer["layer"] for layer in layers if layer.get("split")]
    if split_here:
        lines.append(
            "Hot/cold split is active for layers "
            + ", ".join(str(i) for i in split_here)
            + ". VRAM waste on those layers is only the cold remainder inside the hot tensor. "
            "The .weight.cold tensor stays on CPU. This has been in TierWiseAI since 0.2.0a1."
        )
    else:
        lines.append(
            "No layer in this plan is a hot/cold split. "
            "`tierwise repack` (0.2.0a1) can split a layer; until then -ot moves the whole expert tensor."
        )
    lines.append(
        "Copying experts over PCIe back to the frontend is reported per layer as pcie_copy_us "
        "and is not the placement."
    )
    return "\n".join(lines) + "\n"
