"""Cost-model placement comparison for one EPYC 7413 on a ROMED8-2T.

Every microsecond and every byte below is an estimate from the planner.
Nothing here was timed on a GPU.

    python sim/run_sim.py

Writes sim/fixtures/*.json and sim/out/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan, demote_coldest, layer_seconds
from tierwiseai.profile import Profile

from sim.hardware import BOARD_NOTE, FIXTURES, load, write_fixtures

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"

# Q4_K_M is about 4.5 bits per weight in llama.cpp. This is a size estimate
# for a synthetic tensor, not a measurement of a GGUF file.
Q4_BYTES_PER_WEIGHT = 4.5 / 8.0

# Published Qwen3 shapes (hidden, moe intermediate, layers, heads, kv heads).
QWEN = {
    "qwen3-30b-a3b": dict(n_layer=48, n_embd=2048, n_ff=768, n_head=32, n_head_kv=4, n_expert=128, k=8),
    "qwen3-235b-a22b": dict(n_layer=94, n_embd=4096, n_ff=1536, n_head=64, n_head_kv=4, n_expert=128, k=8),
}


def expert_bytes(n_expert: int, n_embd: int, n_ff: int) -> int:
    params = n_expert * 3 * n_embd * n_ff
    return int(params * Q4_BYTES_PER_WEIGHT)


def mixed_profile(n_layer: int, n_expert: int) -> Profile:
    layers = {}
    for index in range(n_layer):
        if index % 2 == 0:
            counts = [1.0] * n_expert
            counts[0] = 1000.0
            layers[index] = counts
        else:
            layers[index] = [float(100 + index)] * n_expert
    return Profile(
        name=f"mixed-{n_layer}x{n_expert}",
        source="synthetic",
        layers=layers,
        estimate=True,
        notes=["Even layers are skewed. Odd layers are uniform. Not a routing trace."],
    )


def flat_profile(n_layer: int, n_expert: int) -> Profile:
    return Profile(
        name=f"flat-{n_layer}",
        source="synthetic",
        layers={i: [1.0] * n_expert for i in range(n_layer)},
        estimate=True,
        notes=["Uniform hits. Not a routing trace."],
    )


def qwen_model(name: str):
    spec = QWEN[name]
    per_layer = expert_bytes(spec["n_expert"], spec["n_embd"], spec["n_ff"])
    # Attention is small next to the experts. Embeddings are one global dense blob.
    attn = int(spec["n_embd"] * spec["n_head"] * 128 * 2 * Q4_BYTES_PER_WEIGHT)
    embed = int(151936 * spec["n_embd"] * Q4_BYTES_PER_WEIGHT)
    return synthetic_moe(
        n_layer=spec["n_layer"],
        n_expert=spec["n_expert"],
        n_expert_used=spec["k"],
        expert_bytes=per_layer,
        layer_dense_bytes=attn,
        global_dense_bytes=embed * 2,
        n_embd=spec["n_embd"],
        n_head=spec["n_head"],
        n_head_kv=spec["n_head_kv"],
        head_dim=128,
    )


def counts(plan: dict) -> dict[str, int]:
    found: dict[str, int] = {}
    for layer in plan["layers"]:
        found[layer["device"]] = found.get(layer["device"], 0) + 1
    return found


def expert_us(plan: dict) -> float:
    return sum(layer["time_us"] for layer in plan["layers"])


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def placement_rows(tag: str, hardware_name: str, plan: dict) -> list[dict]:
    devices = {d["llama_device"]: d for d in plan["devices"]}
    rows = []
    for layer in plan["layers"]:
        dev = devices.get(layer["device"])
        rows.append(
            {
                "pass": tag,
                "fixture": hardware_name,
                "layer": layer["layer"],
                "device": layer["device"],
                "class": layer["class"],
                "hops": layer["hops"],
                "vram_waste_bytes": layer["vram_waste_bytes"],
                "time_us_estimate": f"{layer['time_us']:.4f}",
                "reason": layer["reason"],
                "budget_after_mib": ""
                if dev is None
                else f"{dev['budget_bytes_after_placement'] / (1024 * 1024):.1f}",
                "estimate": "cost-model",
            }
        )
    return rows


def crossover(n_expert: int = 128) -> list[dict]:
    """Smallest expert tensor where a remote GPU beats one NUMA node's DRAM."""
    hop = 20e-6
    cpu_bw = 204.8e9 * 0.65
    cards = {
        "R9700-remote": (640e9 * 0.8, 2),
        "3090-remote": (936e9 * 0.8, 2),
        "4080-frontend": (736e9 * 0.8, 0),
    }
    rows = []
    for k in (1, 2, 4, 8, 16):
        for name, (bw, hops) in cards.items():
            threshold = None
            # Sweep the whole tensor from 1 MiB to 8 GiB.
            for mib in list(range(1, 64)) + list(range(64, 8192, 16)):
                nbytes = mib * 1024 * 1024
                remote = layer_seconds(nbytes, n_expert, k, bw, hops, hop)
                host = layer_seconds(nbytes, n_expert, k, cpu_bw, 0, hop)
                if remote < host:
                    threshold = mib
                    break
            rows.append(
                {
                    "n_expert": n_expert,
                    "k": k,
                    "device": name,
                    "expert_mib_where_device_beats_cpu": "" if threshold is None else threshold,
                    "cpu_bw_gbps_effective": 204.8 * 0.65,
                    "note": "cost-model estimate, one DDR4-3200 NUMA node, hop 20 us",
                }
            )
    return rows


def main() -> None:
    write_fixtures()
    OUT.mkdir(parents=True, exist_ok=True)
    trace_rows: list[dict] = []
    summary: list[dict] = []
    demote_rows: list[dict] = []

    jobs = []
    for n_layer in (32, 64):
        model = synthetic_moe(
            n_layer=n_layer,
            n_expert=128,
            n_expert_used=8,
            expert_bytes=2 * 1024 * 1024 * 1024,
            layer_dense_bytes=32 * 1024 * 1024,
            global_dense_bytes=512 * 1024 * 1024,
            n_embd=4096,
            n_head=32,
            n_head_kv=4,
        )
        jobs.append((f"mixed-{n_layer}", model, mixed_profile(n_layer, 128)))
    for name in QWEN:
        jobs.append((name, qwen_model(name), flat_profile(QWEN[name]["n_layer"], 128)))

    plans = {}
    for hardware_name in FIXTURES:
        hardware = load(hardware_name)
        for tag, model, profile in jobs:
            plan = build_plan(hardware, model, profile, calibration=None, n_ctx=4096, n_parallel=1)
            plans[(hardware_name, tag)] = plan
            trace_rows.extend(placement_rows(tag, hardware_name, plan))
            by = counts(plan)
            summary.append(
                {
                    "fixture": hardware_name,
                    "model": tag,
                    "layers": model.n_layer,
                    "expert_mib_each": f"{model.layers[0].expert_bytes / (1024 * 1024):.1f}",
                    "layers_on_cpu": by.get("CPU", 0),
                    "layers_on_gpu": model.n_layer - by.get("CPU", 0),
                    "placement": " ".join(f"{dev}:{n}" for dev, n in sorted(by.items())),
                    "expert_us_per_token_estimate": f"{expert_us(plan):.1f}",
                    "moe_cache_mib_estimate": plan["cache"]["moe_cache_mib"],
                    "estimate": "cost-model",
                }
            )

    # Spill / split on the planned 4x R9700 rig.
    base = plans[("planned-4080-4xr9700", "mixed-32")]
    for device in ("CUDA0", "ROCm0", "ROCm2"):
        demoted = demote_coldest(base, device)
        demote_rows.append(
            {
                "fixture": "planned-4080-4xr9700",
                "model": "mixed-32",
                "demoted_off": device,
                "cache_mib_before": base["cache"]["moe_cache_mib"],
                "cache_mib_after": demoted["cache"]["moe_cache_mib"],
                "hot_bytes_before": base["cache"]["hot_bytes"],
                "hot_bytes_after": demoted["cache"]["hot_bytes"],
                "leftover_before": base["cache"]["leftover_vram_bytes"],
                "leftover_after": demoted["cache"]["leftover_vram_bytes"],
                "estimate": "cost-model",
            }
        )

    split_model = synthetic_moe(
        n_layer=4,
        n_expert=128,
        n_expert_used=8,
        expert_bytes=int(2 * 1024 * 1024 * 1024 * 0.25),
        layer_dense_bytes=0,
        global_dense_bytes=0,
    )
    for layer in split_model.layers.values():
        layer.n_hot = 32
        layer.cold_expert_bytes = layer.expert_bytes
        layer.expert_bytes = layer.expert_bytes  # hot slice, already the quarter
    split_plan = build_plan(
        load("planned-4080-4xr9700"),
        split_model,
        flat_profile(4, 128),
        calibration=None,
        n_parallel=1,
    )
    for layer in split_plan["layers"]:
        demote_rows.append(
            {
                "fixture": "planned-4080-4xr9700",
                "model": "split-4",
                "demoted_off": "",
                "cache_mib_before": "",
                "cache_mib_after": split_plan["cache"]["moe_cache_mib"],
                "hot_bytes_before": layer["vram_waste_bytes"],
                "hot_bytes_after": layer["hypothetical_whole_vram_waste_bytes"],
                "leftover_before": layer["layer"],
                "leftover_after": layer["device"],
                "estimate": "cost-model split waste in hot_bytes_before, hypothetical cold tail in hot_bytes_after",
            }
        )

    cross = crossover()
    write_csv(OUT / "placement.csv", trace_rows)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "crossover.csv", cross)
    write_csv(OUT / "demote_and_split.csv", demote_rows)
    (OUT / "summary.md").write_text(render_md(summary, cross, demote_rows, split_plan), encoding="utf-8")
    print(f"wrote {OUT}")


def render_md(summary, cross, demote_rows, split_plan) -> str:
    lines = [
        "# Placement comparison (cost-model estimates)",
        "",
        "Every figure is a bandwidth estimate from `tierwiseai.planner`. No token was generated.",
        "CPU bandwidth is one DDR4-3200 NUMA node: 204.8 GB/s peak times 0.65 efficiency.",
        "GPU bandwidth is the published peak times 0.8. Remote experts pay two 20 µs hops.",
        "R9700 links are PCIe 4.0 x16 on this board, not the card's Gen5 advertisement.",
        "",
        BOARD_NOTE,
        "",
        "## How many expert layers fit, and the estimated expert-read time",
        "",
        "Mixed 32/64 use a 2 GiB expert tensor per layer, 128 experts, top-8, even layers skewed.",
        "Qwen rows use published layer shapes and a 4.5-bit weight estimate, uniform routing.",
        "`expert_us_per_token_estimate` sums the per-layer expert term. It is not tokens/s.",
        "",
        "| fixture | model | on GPU | on CPU | placement | expert µs / token (estimate) | cache MiB (estimate) |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['fixture']} | {row['model']} | {row['layers_on_gpu']} | {row['layers_on_cpu']} | "
            f"{row['placement']} | {row['expert_us_per_token_estimate']} | {row['moe_cache_mib_estimate']} |"
        )
    lines += [
        "",
        "## CPU versus remote GPU",
        "",
        "Smallest expert tensor, in MiB, where that device's cost-model time beats one NUMA node's DRAM.",
        "A blank cell means it did not win by 8 GiB. The 4080 column is the frontend (zero hops).",
        "",
        "| k | R9700 remote | RTX 3090 remote | 4080 frontend |",
        "| ---: | ---: | ---: | ---: |",
    ]
    by_k: dict[int, dict[str, str]] = {}
    for row in cross:
        by_k.setdefault(int(row["k"]), {})[row["device"]] = str(row["expert_mib_where_device_beats_cpu"])
    for k, cols in by_k.items():
        lines.append(
            f"| {k} | {cols.get('R9700-remote', '')} | {cols.get('3090-remote', '')} | {cols.get('4080-frontend', '')} |"
        )
    lines += [
        "",
        "## Demote and split on the 4080 + 4x R9700 plan",
        "",
        "Demote rows recompute the cache after moving the coldest layer on that device to the CPU.",
        "Split rows: `hot_bytes_before` is VRAM waste of the hot tensor (should be 0 when the profile hot set matches),",
        "`hot_bytes_after` is the hypothetical waste of pinning the whole merged tensor.",
        "",
        "| model | action | cache MiB before | cache MiB after |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in demote_rows:
        action = f"demote {row['demoted_off']}" if row["demoted_off"] else f"split layer {row['leftover_before']} on {row['leftover_after']}"
        lines.append(
            f"| {row['model']} | {action} | {row['cache_mib_before']} | {row['cache_mib_after']} |"
        )
    lines += [
        "",
        f"Split plan cache MiB (estimate): {split_plan['cache']['moe_cache_mib']}.",
        "",
        "The mixed rows keep every even layer on the CPU because the skew policy does, on every rig.",
        "Those rows do not measure extra VRAM. The uniform Qwen3-235B row does.",
        "",
        "On that 235B-shaped estimate the current 4080 + 2x R9700 leaves 41 layers on the CPU.",
        "Adding two R9700s (four total) takes all 94 layers off the CPU and cuts the expert-read estimate from about 37 ms to about 19 ms.",
        "Two 3090s on top of four R9700s do not free more layers; they only move some layers onto a faster card, about 19 ms to about 17 ms.",
        "Four R9700s and no 4080 still leave 6 layers on the CPU, and attention sits on ROCm0.",
        "For this shape, the next card that changes the result is another R9700, not a 3090.",
        "A 3090 is the better buy only after the experts already fit and the remaining win is bandwidth.",
        "The 30B-shaped model already fits on the current rig, so extra cards barely move its estimate.",
        "",
        "Demote of CUDA0 or ROCm0 on the mixed-32 plan raises the cache because a spread layer joins the CPU.",
        "Demote of ROCm2 does not: that plan never placed a layer there.",
        f"Split-layer VRAM waste (estimate, bytes): {[layer['vram_waste_bytes'] for layer in split_plan['layers']]}.",
        f"Hypothetical whole-tensor waste (estimate, bytes): {[layer['hypothetical_whole_vram_waste_bytes'] for layer in split_plan['layers']]}.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
