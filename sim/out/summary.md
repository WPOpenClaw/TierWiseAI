# Placement comparison (cost-model estimates)

Every figure is a bandwidth estimate from `tierwiseai.planner`. No token was generated.
CPU bandwidth is one DDR4-3200 NUMA node: 204.8 GB/s peak times 0.65 efficiency.
GPU bandwidth is the published peak times 0.8. Remote experts pay two 20 µs hops.
R9700 links are PCIe 4.0 x16 on this board, not the card's Gen5 advertisement.

ASRock Rack ROMED8-2T (manual, https://download.asrock.com/Manual/ROMED8-2T.pdf) has seven PCIe 4.0 x16 slots from the CPU. PCIE2 can drop to x8 or be disabled in favour of M.2 and OCuLink. EPYC exposes 128 lanes; ServeTheHome's review of this board counts 112 of them on those seven slots. The manual does not state dual-slot clearance, so a 7-card list is an electrical slot count, not a claim that seven double-width cards fit without risers.

## How many expert layers fit, and the estimated expert-read time

Mixed 32/64 use a 2 GiB expert tensor per layer, 128 experts, top-8, even layers skewed.
Qwen rows use published layer shapes and a 4.5-bit weight estimate, uniform routing.
`expert_us_per_token_estimate` sums the per-layer expert term. It is not tokens/s.

| fixture | model | on GPU | on CPU | placement | expert µs / token (estimate) | cache MiB (estimate) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| current-4080-2xr9700 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 ROCm0:10 | 20521.1 | 256 |
| current-4080-2xr9700 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 ROCm0:14 ROCm1:13 | 41561.5 | 512 |
| current-4080-2xr9700 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 ROCm0:6 | 2003.5 | 0 |
| current-4080-2xr9700 | qwen3-235b-a22b | 53 | 41 | CPU:41 CUDA0:7 ROCm0:23 ROCm1:23 | 36639.9 | 1844 |
| planned-4080-4xr9700 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 ROCm0:10 | 20521.1 | 256 |
| planned-4080-4xr9700 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 ROCm0:14 ROCm1:13 | 41561.5 | 512 |
| planned-4080-4xr9700 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 ROCm0:6 | 2003.5 | 0 |
| planned-4080-4xr9700 | qwen3-235b-a22b | 94 | 0 | CUDA0:7 ROCm0:23 ROCm1:23 ROCm2:23 ROCm3:18 | 18922.0 | 0 |
| possible-4080-4xr9700-2x3090 | mixed-32 | 16 | 16 | CPU:16 CUDA0:6 CUDA1:10 | 19692.1 | 256 |
| possible-4080-4xr9700-2x3090 | mixed-64 | 32 | 32 | CPU:32 CUDA0:5 CUDA1:10 CUDA2:10 ROCm0:7 | 39903.5 | 512 |
| possible-4080-4xr9700-2x3090 | qwen3-30b-a3b | 48 | 0 | CUDA0:42 CUDA1:6 | 1924.8 | 0 |
| possible-4080-4xr9700-2x3090 | qwen3-235b-a22b | 94 | 0 | CUDA0:7 CUDA1:17 CUDA2:17 ROCm0:23 ROCm1:23 ROCm2:7 | 17138.4 | 0 |
| amd-only-4xr9700 | mixed-32 | 16 | 16 | CPU:16 ROCm0:13 ROCm1:3 | 20446.2 | 256 |
| amd-only-4xr9700 | mixed-64 | 32 | 32 | CPU:32 ROCm0:13 ROCm1:14 ROCm2:5 | 41412.5 | 512 |
| amd-only-4xr9700 | qwen3-30b-a3b | 48 | 0 | ROCm0:48 | 1990.7 | 0 |
| amd-only-4xr9700 | qwen3-235b-a22b | 88 | 6 | CPU:6 ROCm0:19 ROCm1:23 ROCm2:23 ROCm3:23 | 21186.3 | 2088 |

## CPU versus remote GPU

Smallest expert tensor, in MiB, where that device's cost-model time beats one NUMA node's DRAM.
A blank cell means it did not win by 8 GiB. The 4080 column is the frontend (zero hops).

| k | R9700 remote | RTX 3090 remote | 4080 frontend |
| ---: | ---: | ---: | ---: |
| 1 | 880 | 800 | 1 |
| 2 | 448 | 400 | 1 |
| 4 | 224 | 208 | 1 |
| 8 | 112 | 112 | 1 |
| 16 | 55 | 50 | 1 |

## Demote and split on the 4080 + 4x R9700 plan

Demote rows recompute the cache after moving the coldest layer on that device to the CPU.
Split rows: `hot_bytes_before` is VRAM waste of the hot tensor (should be 0 when the profile hot set matches),
`hot_bytes_after` is the hypothetical waste of pinning the whole merged tensor.

| model | action | cache MiB before | cache MiB after |
| --- | --- | ---: | ---: |
| mixed-32 | demote CUDA0 | 256 | 1904 |
| mixed-32 | demote ROCm0 | 256 | 1904 |
| mixed-32 | demote ROCm2 | 256 | 256 |
| split-4 | split layer 0 on CUDA0 |  | 0 |
| split-4 | split layer 1 on CUDA0 |  | 0 |
| split-4 | split layer 2 on CUDA0 |  | 0 |
| split-4 | split layer 3 on CUDA0 |  | 0 |

Split plan cache MiB (estimate): 0.

The mixed rows keep every even layer on the CPU because the skew policy does, on every rig.
Those rows do not measure extra VRAM. The uniform Qwen3-235B row does.

On that 235B-shaped estimate the current 4080 + 2x R9700 leaves 41 layers on the CPU.
Adding two R9700s (four total) takes all 94 layers off the CPU and cuts the expert-read estimate from about 37 ms to about 19 ms.
Two 3090s on top of four R9700s do not free more layers; they only move some layers onto a faster card, about 19 ms to about 17 ms.
Four R9700s and no 4080 still leave 6 layers on the CPU, and attention sits on ROCm0.
For this shape, the next card that changes the result is another R9700, not a 3090.
A 3090 is the better buy only after the experts already fit and the remaining win is bandwidth.
The 30B-shaped model already fits on the current rig, so extra cards barely move its estimate.

Demote of CUDA0 or ROCm0 on the mixed-32 plan raises the cache because a spread layer joins the CPU.
Demote of ROCm2 does not: that plan never placed a layer there.
Split-layer VRAM waste (estimate, bytes): [0, 0, 0, 0].
Hypothetical whole-tensor waste (estimate, bytes): [104857600, 104857600, 104857600, 104857600].
