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

- Top-20% share: hits in the hottest `ceil(0.2 * n)` experts, divided by `C`.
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

## Repack, not implemented

A static per-expert split would write the hot experts and the cold experts as
two tensors and teach `llm_graph_context::build_moe_ffn` to remap router ids.
That is a llama.cpp change, not a flag. This alpha does not rewrite GGUFs.

The shape of that change, for later:

1. Read each merged expert tensor and the profile's hot set for that layer.
2. Write `blk.N.ffn_*_exps_hot` and `blk.N.ffn_*_exps_cold` with the expert
   axis split. Record the id map next to the tensor.
3. Change the MoE graph so the router index selects from the hot tensor when
   the id is in the hot set and from the cold tensor otherwise.
4. `-ot` can then pin the hot tensor to the 4080 and the cold tensor to an
   R9700 or to CPU.

Until that exists, the MoE cache is the per-expert mechanism, and only for
layers whose merged tensor is on the CPU. There is no flag to pre-seed cache
slots from a profile. `scripts/moe-cache-tune.py` sizes the cache from a trace.
It does not pin named experts.
