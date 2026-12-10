# Per-layer concentration

`-ot` matches a tensor name. llama.cpp stores every expert of a layer in one
merged 3D tensor (`blk.N.ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, and
the fused or chunked forms `ffn_gate_up_exps` and `ffn_*_chexps`). Moving that
tensor moves every expert. The only per-expert residency in current llama.cpp
is the MoE cache, and it applies to experts that live in host RAM.

So the placement question is not "which experts are hot". It is "is this
layer's traffic spread out, or piled onto a few experts?"

## Metrics

For a layer with non-negative hit counts `c_i` and `C = sum c_i`:

- Top-share: hits in the hottest `ceil(top_fraction * n)` experts, divided by `C`. The default `top_fraction` is 0.20, and the plan still stores that value under `top20_share`.
- Normalized entropy: Shannon entropy divided by `log(n)`. 1 is uniform, 0 is a single expert.
- Gini: 0 is equal, `1 - 1/n` is one expert taking every hit.
- Hits per byte: `C / expert_bytes`. This ranks spread layers against each other. It does not decide skew.

A layer is **skewed** when `n >= 4` and either

- Gini is at least 0.55, or
- the top 20% of experts hold at least 80% of hits and normalized entropy is at most 0.75.

Otherwise a layer with hits is **spread**. No counts means **unknown** (the
MCT1 trace simply did not observe that layer). All-zero counts means **empty**.

These thresholds are the defaults in `tierwiseai.concentration`. They are
policy knobs, not a fit to a published router study.

The hot set is the smallest prefix of experts, sorted by hits, that covers
80% of hits. Cold bytes are the rest:

```
cold_bytes = expert_bytes * (n_expert - n_hot) / n_expert
```

## Decision

| Class | Placement | VRAM waste of the decision |
| --- | --- | --- |
| spread | Whole expert tensor in VRAM, highest hits/byte first, if that device beats RAM | The cold bytes, because they ride along in the merged tensor |
| skewed | Host RAM, MoE cache keeps the hot experts on a GPU | 0 VRAM. The plan also reports the waste you would have paid by pinning the whole tensor |
| unknown | Eligible for VRAM after every spread layer | Reported once a device is chosen |
| empty | Host RAM | 0 |

A spread layer with a large cold tail still goes to VRAM when it fits and
beats RAM: the traffic really does touch most experts, so the cache would
thrash. The waste column is there so that tail is visible.

A skewed layer stays in RAM even when the frontend has free VRAM. Pinning it
would spend VRAM on experts the router almost never selects.

## Small experts and hops

Two crossings (activation out, expert output back) default to 40 µs. For a
small expert that is larger than the bandwidth term, an R9700 that only holds
the expert tensors loses to DDR. The layer stays on the CPU, or on the
frontend if it fits there (zero hops). `--whole-layer` is off by default. It
lets a remote GPU take the layer's dense tensors as well and drops the hop
count to 0. Attention stays on the 4080 unless that flag is set.

## Repack, since 0.2.0a1

`tierwise repack` writes the hot prefix as `blk.N.ffn_*_exps.weight` and the
tail as `blk.N.ffn_*_exps.weight.cold`, and permutes the router rows with
them. The Qwen3-MoE patch runs those two tensors on the devices `-ot`
assigned. Grouped routing (`expert_group_count > 1`) is refused.

On a split layer the cold tail is not VRAM waste. `vram_waste_bytes` is only
the experts that still sit inside the hot tensor but were not in the profile's
hot set. `hypothetical_whole_vram_waste_bytes` is still the cold tail you
would pay by pinning the merged tensor.

The MoE cache remains the mechanism for an unsplit tensor that lives in host
RAM. `tierwise cache-seed` and `--moe-cache-seed` preload that cache.
`scripts/moe-cache-tune.py` still sizes it from a trace.

The profile those commands read is a local `tierwiseai.profile.v1` hit-count
file. A planned export would take an opt-in `--learn` EMA from a real harness
and pack it with `--vram-budget-mib`. A second planned file would carry only
a model fingerprint, a workflow label, and normalized per-layer frequencies,
with no weights and no prompt text. Both are specified in
[ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped). `--learn` is not a
flag, and this tree has no reader for that portable file.

The cold tail is a CPU-RAM tier: llama.cpp runs `.weight.cold` from system
memory, with no PCIe weight transfer. That is preferred over GPU host
fallback, which streams the same bytes across the bus on every token.
`tierwise plan` prints that comparison as a bandwidth estimate. A speculative
verify of K tokens reads each participating expert once, so the CPU read per
output token is 1/K. Drafting stays off unless you pass a draft model or MTP.
The reservation of drafter bytes, and the batched verify, follow the shape of
TensorFold's FITQ / DFlash2 path. That source is not copied.
