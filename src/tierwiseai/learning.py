"""Learning mode: EMA routing counters and idle re-placement.

``-ot`` is fixed when llama-server loads the model, so a new placement is
applied by restarting the server when no slot is busy. The MoE cache already
tracks a short-horizon combined recency/frequency inside the process. These
counters are the long-horizon counterpart (default half-life 50_000 tokens).
"""

from __future__ import annotations

import math

SCHEMA = "tierwiseai.learning.v1"


def new_state(half_life_tokens: float = 50_000) -> dict:
    return {
        "schema": SCHEMA,
        "half_life_tokens": half_life_tokens,
        "improve_ratio": 0.15,
        "windows_required": 3,
        "windows": 0,
        "tokens": 0,
        "ema": {},
        "streak": {},
    }


def ema_update(previous: float, observation: float, tokens: float, half_life: float) -> float:
    """Exponential moving average. A window of one half-life has weight 0.5."""
    if tokens <= 0 or half_life <= 0:
        return previous
    alpha = 1.0 - math.exp(-math.log(2) * tokens / half_life)
    return (1.0 - alpha) * previous + alpha * observation


def improves(candidate_s: float, incumbent_s: float, ratio: float = 0.15) -> bool:
    """True when the candidate time is at least ``ratio`` faster."""
    if incumbent_s <= 0:
        return False
    return candidate_s <= incumbent_s * (1.0 - ratio)


def advance_streak(streak: int, better: bool) -> int:
    return streak + 1 if better else 0


def ready(streak: int, required: int = 3) -> bool:
    return streak >= required


def disposition(should_replan: bool, idle: bool) -> str:
    """``-ot`` cannot change live. Apply only when the server is idle."""
    if not should_replan:
        return "hold"
    if not idle:
        return "defer_until_idle"
    return "restart"


def ingest_window(
    state: dict,
    counts_by_layer: dict[int, list[float]],
    tokens: float,
    incumbent: dict[int, str],
    time_s,
    devices: list[str],
) -> dict:
    """Update EMAs and hysteresis.

    ``time_s(layer, device)`` returns the cost-model seconds for that pair.
    A layer is a candidate when some other device beats the incumbent by the
    configured ratio. Three consecutive windows raise ``should_replan``.
    """
    half = float(state["half_life_tokens"])
    ratio = float(state["improve_ratio"])
    required = int(state["windows_required"])
    ema = dict(state.get("ema") or {})
    streak = dict(state.get("streak") or {})
    proposals = []
    for layer, counts in counts_by_layer.items():
        total = sum(counts) or 1.0
        for expert, hits in enumerate(counts):
            key = f"{layer}:{expert}"
            ema[key] = ema_update(float(ema.get(key, 0.0)), hits / total, tokens, half)
        current = incumbent.get(layer, "CPU")
        best_device = current
        best_time = time_s(layer, current)
        for device in devices:
            candidate = time_s(layer, device)
            if candidate < best_time:
                best_device = device
                best_time = candidate
        better = best_device != current and improves(best_time, time_s(layer, current), ratio)
        streak[str(layer)] = advance_streak(int(streak.get(str(layer), 0)), better)
        if ready(streak[str(layer)], required):
            proposals.append(
                {
                    "layer": layer,
                    "incumbent": current,
                    "candidate": best_device,
                    "streak": streak[str(layer)],
                    "estimate": True,
                }
            )
    updated = dict(state)
    updated["ema"] = ema
    updated["streak"] = streak
    updated["windows"] = int(state.get("windows", 0)) + 1
    updated["tokens"] = float(state.get("tokens", 0)) + float(tokens)
    updated["proposals"] = proposals
    updated["should_replan"] = bool(proposals)
    return updated
