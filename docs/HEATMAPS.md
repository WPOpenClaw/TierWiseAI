# Expert heatmaps

A heatmap says which experts a domain actually routes to. The placer then
packs the hottest experts into a memory hierarchy, hottest first:

`4080` (L1) → `R9700` (L2) → `RAM` (L3) → `NVMe` (L4)

That packing is advisory. `tierwise plan` still places whole expert tensors
with one comma-separated `-ot` list. llama.cpp's b13101 build keeps only the
last repeated `-ot`, so the planner does not emit a second one. Per-expert
placement is what the MoE cache seed is for: preload the hot ids, and leave
`-ot` to move tensors.

None of the percentages below are measurements. The JSON example is a shape.
Trace snippets in this document are synthetic. Tier sizes are budgets you
pass, published card sizes from `src/tierwiseai/data/specs.yaml`, or totals
from a probe. They are not tokens/s.

## JSON shape

The file is the domain map. It is not wrapped in a schema object. Each
domain maps `expert_<id>` to a percent from 0 to 100. Entries are stored
highest score first. Equal scores break ties by key.

```json
{
  "physics": {
    "expert_42": 81.2,
    "expert_17": 77.4,
    "expert_91": 74.1
  },
  "code": {
    "expert_11": 88.4,
    "expert_72": 83.5
  }
}
```

A hand-written file may use independent rates (expert 42 selected on 81.2%
of tokens, expert 17 on 77.4%). Those numbers do not have to sum to 100.

`build` is different. It sets each expert's percent to its share of observed
activation mass, `100 * mass / total`, rounded to 4 decimal places. Those
shares sum to about 100. `place` uses either kind of file as relative mass:
coverage is the placed scores divided by all scores.

When a trace names a layer and you pass `--per-layer`, the key is
`L<layer>.expert_<id>` (for example `L12.expert_42`). Flat
`expert_<id>` keys stay the default and sum across layers. Do not mix the
two forms in one domain if you are exporting a cache seed. A flat key has no
layer, and a per-layer key already has one.

## Traces `build` reads

`tierwise heatmap build` accepts JSONL, CSV/TSV, and plain router lines.
Lines that are not routing records are skipped. A line that starts with `#`
is a comment.

JSONL, one routing record per line. `weight` defaults to 1. A record with
several experts counts each weight toward mass:

```json
{"layer": 0, "expert": 42, "weight": 0.7}
{"experts": [42, 17]}
```

A JSON array of those objects works too. `domain` on a record keeps it only
when it matches `--domain`. A record with no domain counts for the domain
you named.

CSV or TSV. A header is optional. Without one, the columns are
`layer,expert_id[,count|weight]`:

```text
layer,expert_id,count
0,42,3
0,17,1
```

```text
expert_id	weight
11	1
72	3
```

Router-style text. These patterns are recognized. They are not a claim that
every llama.cpp build prints them:

```text
# synthetic fixture, not a captured log
llama_moe: layer 12 selected experts: 42, 17
router layer=3 expert=11 weight=0.5
blk.0 expert 7
L4.expert_2
expert_9
```

```bash
tierwise heatmap build --domain physics trace.jsonl more.csv -o physics.json
tierwise heatmap build --domain code code.tsv --into physics.json
tierwise heatmap build --domain physics trace.jsonl --per-layer -o layers.json
tierwise heatmap show physics.json
tierwise heatmap show physics.json --domain physics --json
```

`--into` replaces that one domain with the newly normalized map and leaves
every other domain in the file.

## Merge

```bash
tierwise heatmap merge a.json b.json -o all.json
tierwise heatmap merge a.json b.json -o all.json --replace
```

Domains that appear in only one file are kept. When both files have the same
domain, the default keeps experts that only the earlier file listed and
overwrites keys the later file also has. Percents are not re-normalized, so
a partial overlay can sum to something other than 100. `--replace` swaps the
whole domain for the later file's map and still leaves other domains alone.

## Place

Experts are sorted by score, highest first. Each one goes in the first tier
that still has room for its footprint. A hot expert that is larger than L1
lands on the next tier that fits, and a smaller expert can still take the
hole left on L1. Anything that fits nowhere is listed as overflow and is not
part of the tier coverage.

Coverage is cumulative activation mass: the percent of score sitting in L1,
in L1+L2, and so on.

```bash
tierwise heatmap place \
  --heatmap all.json \
  --domain physics \
  --tiers 4080:16,r9700:64,ram:200,nvme:1000 \
  --expert-mib 48

tierwise heatmap place \
  --heatmap all.json \
  --domain physics=0.6,code=0.4 \
  --tiers 4080:16,r9700:64,ram:200,nvme:1000 \
  --expert-mib 48 \
  --json -o placement.json
```

A bare number is GiB (1024³). `MiB` and `GiB` suffixes are accepted.
`physics=0.6,code=0.4` is a weighted average. Weights are normalized, so
`physics=3,code=2` is the same blend. An expert missing from one domain
counts as 0 there.

Omit a GPU's size to take `memory_gb` from the spec table, as a GiB budget:

| name | spec row | published `memory_gb` |
| --- | --- | --- |
| `4080` | `rtx-4080-super` | 16 |
| `r9700` | `radeon-ai-pro-r9700` | 32 (one card) |
| `3090` | `rtx-3090` | 24 |
| `3060` | `rtx-3060-laptop` | 6 |
| `5090` | `rtx-5090` | 32 |

`ram` and `nvme` are not in that table. They need an explicit size, or a
probe. `r9700:64` is whatever budget you typed (two 32 GiB cards, if that is
what you meant). It is not measured free VRAM.

```bash
tierwise heatmap place --heatmap all.json --domain physics \
  --hardware hardware.json --expert-mib 48
```

`--hardware` builds tiers from a `hardware.json`:

1. GPU pools. The same spec id shares one tier and its VRAM is summed, so
   two R9700s are one `r9700` tier. Order is `4080`, then other known NVIDIA
   ids (`5090`, `3090`, `3060`), then `r9700`, then any other GPU in probe
   order.
2. RAM, from `ram.total_bytes`.
3. NVMe, the sum of recorded NVMe sizes, when any were probed.

A laptop with one GPU and no NVMe simply has fewer tiers (`3060`, then
`ram`). Sizes are probed totals, not free VRAM after KV, and not a benchmark.
`--tiers` wins when both are passed.

`--model model.gguf` sets the footprint from the GGUF when `--expert-mib` is
omitted. A flat `expert_<id>` is `expert_bytes / n_expert` across the model.
`L<layer>.expert_<id>` is that layer's expert tensor divided by `n_expert`.
`-ot` still moves the whole merged tensor. The footprint here is one expert,
which is what a cache slot holds.

The human table lists capacity, bytes used, experts, that tier's share, and
cumulative coverage. `--json` prints the same placement. `-o` writes it.

## Cache seed

`llama-server --moe-cache-seed` reads `layer expert score` lines. Comments
start with `#`. Scores are the heatmap percents, hottest first. They are not
a latency.

```bash
tierwise heatmap export-seed \
  --heatmap all.json --domain physics --layers 48 -o seed.txt

tierwise heatmap export-seed \
  --heatmap layers.json --domain physics -o seed.txt --hot-coverage 0.8
```

Flat keys need `--layers N` or `--model model.gguf` (`n_layer` from the
GGUF) so each expert is repeated on every layer. Per-layer keys already name
the layer and do not need `--layers`. `--hot-coverage 0.8` keeps a hottest
prefix until 80% of that domain's activation mass is covered. Pass `0.8`,
not `80`.

The file starts with:

```text
# tierwise-moe-cache-seed 1
# layer expert score
```

## `tierwise plan`

```bash
tierwise plan --hardware hardware.json --model model.gguf \
  --heatmap all.json --domain physics --expert-mib 48 \
  --moe-cache-seed seed.txt -o plan.json
```

`--mock` works with the same heatmap flags. What changes when the flags are
present:

- `--moe-cache-seed` is appended to the llama-server command. The file is
  not written for you. `heatmap export-seed` writes it.
- `--heatmap` adds a `heatmap` object and a short advisory block to the
  plan. Tiers come from the same hardware the plan probed or was given.
  `--expert-mib` overrides the footprint. Otherwise it is derived from the
  model.
- `--domain` is required when the file has more than one domain. One domain
  is used as-is. A blend such as `physics=0.6,code=0.4` is allowed.
- The layer assignment and the single comma-separated `-ot` value stay the
  same as a plan that did not get a heatmap. `--domain` without `--heatmap`
  is an error.

Omit `--heatmap`, `--domain`, and `--moe-cache-seed` and the command matches
the planner's previous output, including the decision to skip a MoE cache
that would be too small to help.

## Windows bench capture

`scripts/windows/bench.ps1` runs a separate pass after the timed rows. It does
not change those measurements. `-SkipHeatmap` turns the pass off. `-Heatmap`
uses the file you pass and does not capture. `-Force` recaptures domains that
already have a fragment under `results\heatmap-capture\`.

`tierwise-llama-b13104-win-cuda-x64.zip` contains `llama-completion.exe`,
`llama-cli.exe`, and `llama-server.exe`. It does not contain
`llama-imatrix.exe`. The pass therefore sets `LLAMA_MOE_CACHE_TRACE` to an
`MCT1` path and runs `llama-completion.exe` with `--moe-cache-mib 512`,
expert tensors pinned to CPU (`-ot \.ffn_.*_exps\.=CPU`, `--fit off`), and
`--ubatch-size 32` when that flag is in `--help`. The cache records a lookup
only for host-resident expert layers and only for ubatches of at most 32
tokens. Pinning experts to CPU is what makes every expert layer visible.
`-n` for this pass is 16, not the timed `-n`.

If `llama-imatrix.exe` is on disk, that binary is tried first
(`--output-format gguf --no-ppl`). Its `.counts` tensors cover every expert,
including layers that stayed on the GPU. A failed imatrix attempt falls back
to the trace.

`tierwise heatmap import` converts either file into per-layer keys
(`L<layer>.expert_<id>`, including zeros for experts that were not selected)
and merges them into `results\heatmap.json`. The bare domain name is the
largest model that captured it. Another model's map for the same domain is
kept as `<model>__<domain>`. `RESULTS.md` then lists, per domain, the hottest
expert, the top layers, Gini, and how many layers look skewed. Those shares
are activation mass, not tokens/s.

## Planned: learn export and a shareable profile

**Planned (next up).** Not a command in this tree. The full write-up is
[ROADMAP.md](../ROADMAP.md#next-up-planned-not-shipped).

`tierwise heatmap` and the bench capture above record a domain from a prompt
pack or from a trace you already have. `tierwise profile learn` folds one
`MCT1` window into an EMA and an idle replan proposal. `tierwise repack
--vram-budget-mib` packs a local `tierwiseai.profile.v1` hit-count file.
None of those three steps is the loop below.

The planned loop is opt-in `--learn` during real sessions of an agentic
harness (Hermes, or a custom coding and tool workflow). The EMA learns which
experts that workload actually fires. An export of the converged map would
then feed the caller's own `--vram-budget-mib`, and default inference would
load the repacked GGUF with tracking off. `--learn` is not a flag today.

A second planned file, tens of kilobytes, would be safe to pass to someone
else who has the same base GGUF. It would hold a model fingerprint
(architecture, layer count, expert count, base-model identifier), a workflow
or domain label (`hermes-python`, `rust-systems`, `science`, `writing`), and
normalized per-layer expert activation frequencies. It would contain zero
model weights and zero prompt text. The receiver could pack it for their own
VRAM budget without a calibration pass, or use it as the warm start of their
own `--learn` pass and export the adapted profile. This page's JSON shape is
not that file. The published `profile-*.json` and `heatmap.json` artifacts
are not that file either.
