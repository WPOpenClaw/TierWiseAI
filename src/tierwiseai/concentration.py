"""Per-layer expert-hit concentration.

``-ot`` places an entire merged expert tensor. A layer whose routing is spread
across experts wastes little by sitting whole in VRAM. A layer whose routing
is concentrated on a few experts wastes the cold experts' bytes in VRAM, and
is a better fit for host RAM plus the llama.cpp MoE expert cache, which can
keep individual experts resident on the GPU.

Thresholds below are policy defaults, not measurements.
"""

from __future__ import annotations

import math
from typing import Sequence


def gini(counts: Sequence[float]) -> float:
    """Gini coefficient of a non-negative distribution. 0 is equal, near 1 is concentrated."""
    xs = sorted(float(c) for c in counts)
    n = len(xs)
    total = sum(xs)
    if n == 0 or total <= 0:
        return 0.0
    weighted = sum((i + 1) * x for i, x in enumerate(xs))
    return (2.0 * weighted) / (n * total) - (n + 1) / n


def normalized_entropy(counts: Sequence[float]) -> float:
    """Shannon entropy divided by log(n). 1 is uniform, 0 is a single expert."""
    xs = [float(c) for c in counts]
    n = len(xs)
    total = sum(xs)
    if n <= 1 or total <= 0:
        return 0.0
    entropy = 0.0
    for c in xs:
        if c <= 0:
            continue
        p = c / total
        entropy -= p * math.log(p)
    return entropy / math.log(n)


def top_share(counts: Sequence[float], k: int) -> float:
    """Fraction of hits held by the ``k`` hottest experts."""
    xs = [float(c) for c in counts]
    total = sum(xs)
    if total <= 0 or not xs:
        return 0.0
    k = max(0, min(int(k), len(xs)))
    if k == 0:
        return 0.0
    return sum(sorted(xs, reverse=True)[:k]) / total


def hot_expert_count(counts: Sequence[float], coverage: float) -> int:
    """Smallest number of hottest experts that cover ``coverage`` of the hits."""
    xs = sorted((float(c) for c in counts), reverse=True)
    total = sum(xs)
    if total <= 0 or not xs:
        return 0
    acc = 0.0
    n = 0
    for c in xs:
        n += 1
        acc += c
        if acc / total >= coverage:
            return n
    return n


def hits_per_byte(counts: Sequence[float], nbytes: int) -> float:
    if nbytes <= 0:
        return 0.0
    return sum(float(c) for c in counts) / float(nbytes)


def classify_layer(
    counts: Sequence[float] | None,
    *,
    gini_skew: float = 0.55,
    top_fraction: float = 0.20,
    top_share_skew: float = 0.80,
    entropy_max: float = 0.75,
) -> str:
    """Return ``skewed``, ``spread``, ``empty``, or ``unknown``.

    ``unknown`` means this layer was not observed. The MoE cache trace only
    records layers whose experts already live in RAM, so a missing layer is
    not evidence that the layer is cold.
    """
    if counts is None:
        return "unknown"
    total = sum(float(c) for c in counts)
    n = len(counts)
    if n == 0 or total <= 0:
        return "empty"
    if n < 4:
        return "spread"
    k = max(1, math.ceil(top_fraction * n))
    concentrated = gini(counts) >= gini_skew or (
        top_share(counts, k) >= top_share_skew and normalized_entropy(counts) <= entropy_max
    )
    if concentrated:
        return "skewed"
    return "spread"


def layer_report(
    counts: Sequence[float] | None,
    expert_bytes: int,
    n_expert: int,
    *,
    hot_coverage: float = 0.80,
    **thresholds: float,
) -> dict:
    """Concentration metrics and the VRAM waste of placing the whole layer."""
    kind = classify_layer(counts, **thresholds)
    n = n_expert if counts is None else len(counts)
    if n <= 0:
        n = n_expert
    per_expert = (expert_bytes / n) if n else 0.0
    if counts is None or sum(float(c) for c in counts) <= 0:
        n_hot = 0
        waste = expert_bytes
        share = 0.0
        ent = 0.0
        g = 0.0
        hpb = 0.0
        k = 0
        top = 0.0
    else:
        n_hot = hot_expert_count(counts, hot_coverage)
        waste = int(round((n - n_hot) * per_expert))
        k = max(1, math.ceil(0.20 * len(counts)))
        share = top_share(counts, k)
        ent = normalized_entropy(counts)
        g = gini(counts)
        hpb = hits_per_byte(counts, expert_bytes)
        top = share
    return {
        "class": kind,
        "n_expert": n,
        "n_hot": n_hot,
        "hot_coverage": hot_coverage,
        "top20_share": top,
        "entropy": ent,
        "gini": g,
        "hits_per_byte": hpb,
        "expert_bytes": expert_bytes,
        "cold_bytes_if_whole_layer_in_vram": waste,
        "thresholds_are_policy": True,
    }
