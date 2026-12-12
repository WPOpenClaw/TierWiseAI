"""KL divergence and top-1 agreement from next-token logprobs.

Perplexity scores the forced token's own negative log probability. KL needs the
next-token distribution. llama-perplexity does not print that distribution.
This module reads it from llama-server and never invents the missing tail of
the vocabulary.

llama.cpp b13104 does not return prompt-eval logprobs. ``/completion``
``completion_probabilities`` has one entry per generated token (its length is
``n_predict``; ``n_probs`` is the top-k). ``/v1/completions`` puts that same
list in ``choices[0].logprobs.content``. The ``echo`` field is accepted and
then ignored, so ``echo: true`` with ``max_tokens: 0`` returns no logprobs.
An empty list stays ``kl_status: unavailable``. It is never stored as 0.

Two collection modes, and the report names which one ran:

- ``forced``. Teacher-forced corpus prefixes. Each request is ``n_predict: 1``
  (or ``max_tokens: 1``) on the text up to that token, with
  ``post_sampling_probs: false`` so the top-k is the pre-sampling softmax.
- ``greedy-prefix``. One request with ``n_predict: N`` and temperature 0.
  Positions are paired by generation index along each model's own continuation.
  That is not teacher-forced KL on the corpus.

Two supports are reported, and only the first is full-vocabulary KL:

- ``full_vocab``. Every position is flagged ``support: full`` and the
  probabilities on that position sum to 1 within 0.01. KL is
  ``sum_i p_i * ln(p_i / q_i)`` with the reference as ``p`` and the candidate
  as ``q``. A positive ``p`` and a zero ``q`` is infinite KL (``kl_infinite``),
  not a large finite stand-in.

- ``topk_leftover_bucket``. The same top-k list, when any position in the
  scored run has reported probabilities that sum to less than 1, keeps a
  single leftover bin for that tail (``1 - sum(top-k)``). Tokens that appear
  on only one side are folded into that bin so the tail is not dropped and a
  missing token does not become an infinite KL. A confident position whose
  own head sums to about 1 stays on this support when another position in the
  run has an observable tail. That closed head is scored on the reported
  probabilities. Its sub-tolerance residual is not turned into a leftover bin,
  and it does not discard the leftover scores from the rest of the run. This
  is still not the full-vocabulary KL.

- ``topk_intersection_renormalized``. Used when the scored run has no
  observable tail: every position already sums to about 1 (a renormalized
  head, or a complete head with nothing else to compare it to), or the
  probabilities are missing, non-finite, or sum to more than 1. KL is then
  computed after renormalizing both sides onto the tokens that appear in both
  responses. Tokens present on only one side are dropped. A top-k list that
  happens to sum to 1 stays this approximation. It is not the full-vocabulary
  KL. One closed head inside a run that also has a tail does not select this
  support.

``top1_agreement`` does not use either KL support. It compares each side's own
highest-logprob token (ties break toward the lexicographically smaller token
string).

Prompt-level error bars resample whole prompts (one quality-gate domain is one
prompt) with a fixed seed. The same prompt indexes are used for the reference
and the candidate, so the bars on mean KL and top-1 are paired. Token positions
inside a prompt are not resampled.

Positions are paired by index. A length mismatch scores the shared prefix and
is recorded. Log probabilities are natural logs. A response value in ``(0, 1]``
is treated as a probability and converted with ``ln``. A value ``<= 0`` is
already a log probability.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from tierwiseai.errors import UserFacingError
from tierwiseai.io_util import command_argv

PASS, WARN, FAIL = "pass", "warn", "fail"

SUPPORT_FULL = "full_vocab"
SUPPORT_TOPK = "topk_intersection_renormalized"
SUPPORT_LEFTOVER = "topk_leftover_bucket"
POSITION_FULL = "full"
POSITION_LEFTOVER = "leftover"
POSITION_CLOSED = "leftover_closed"
POSITION_INTERSECTION = "intersection"
POSITION_UNSCORED = "unscored"
KL_MODE_FORCED = "forced"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261211
KL_MODE_GREEDY = "greedy-prefix"
KL_MODE_LOGITS = "logits-file"
KL_MODES = (KL_MODE_FORCED, KL_MODE_GREEDY)
_MASS_TOLERANCE = 0.01

MODE_NOTES = {
    KL_MODE_FORCED: (
        "kl_mode forced: next-token distributions after teacher-forced corpus prefixes. "
        "b13104 llama-server returns logprobs for generated tokens only, so each prefix is "
        "sent with n_predict 1 (or max_tokens 1) and n_probs k, post_sampling_probs false. "
        "echo and n_predict 0 do not return prompt logprobs. This is not greedy-prefix."
    ),
    KL_MODE_GREEDY: (
        "kl_mode greedy-prefix: next-token distributions along each model's own temperature-0 "
        "continuation of a shared prompt, paired by generation index. After the models disagree, "
        "the prefixes differ. This is not teacher-forced KL on the corpus."
    ),
    KL_MODE_LOGITS: (
        "kl_mode logits-file: distributions were read from a tierwise.kl_logits/1 file. "
        "This is not a llama-server forced or greedy-prefix pass."
    ),
}

NO_LOGPROBS_ERROR = (
    "llama-server returned no usable logprobs. b13104 /completion completion_probabilities "
    "has one entry per generated token (length n_predict), and /v1/completions echo does not "
    "fill prompt logprobs. An empty list is unavailable, not a KL of 0."
)

TOPK_SEMANTICS = (
    "topk_intersection_renormalized: each per-token KL renormalizes the reference "
    "and the candidate onto the tokens both responses gave a logprob for, then takes "
    "KL(reference || candidate). Tokens present on only one side are dropped. This is "
    "not the full-vocabulary KL. top-1 agreement compares each side's own highest-logprob "
    "token before that intersection. Log probabilities are natural logs."
)
LEFTOVER_SEMANTICS = (
    "topk_leftover_bucket: each per-token KL keeps the top-k probabilities and one leftover "
    "bin for the tail mass that the top-k did not cover, plus tokens present on only one side. "
    "This is not the full-vocabulary KL. A position whose head already sums to about 1 "
    "(within 0.01) is still scored on the reported probabilities when another position in the "
    "run has an observable tail, and that closed head is counted as leftover_closed. The "
    "sub-tolerance residual is not given a leftover bin, so a confident token does not become "
    "an infinite KL and does not drop the run back to topk_intersection_renormalized. "
    "The whole run uses topk_intersection_renormalized only when no position has an observable "
    "tail: every head sums to about 1, or the probabilities are missing, non-finite, or sum to "
    "more than 1. An invalid position inside a run that does have a tail is an intersection "
    "fallback for that position and is left out of the leftover mean. "
    "top-1 agreement compares each side's own highest-logprob token before that bin. "
    "Log probabilities are natural logs. "
    "Prompt bootstrap error bars resample prompts, not tokens, with a fixed seed, and the same "
    "indexes are used for both sides so the bars on mean KL and top-1 are paired."
)
FULL_SEMANTICS = (
    "full_vocab: each per-token KL is sum_i p_i * ln(p_i / q_i) on a distribution that "
    "sums to 1. p is the reference and q is the candidate. A positive p and a zero q is "
    "infinite KL. top-1 agreement compares the highest-probability tokens."
)


def top1_token(dist: Mapping[str, float]) -> str | None:
    if not dist:
        return None
    return min(dist.items(), key=lambda item: (-float(item[1]), item[0]))[0]


def _probs_from_logprobs(dist: Mapping[str, float], keys: Sequence[str]) -> list[float]:
    lns = [float(dist[key]) for key in keys]
    peak = max(lns)
    weights = [math.exp(value - peak) for value in lns]
    total = sum(weights)
    if total <= 0:
        raise ValueError("distribution has no mass")
    return [weight / total for weight in weights]


def kl_full(ref: Mapping[str, float], cand: Mapping[str, float]) -> float | str | None:
    """Full-vocab KL, ``\"downgrade\"`` when the mass is not 1, or None when empty.

    ``math.inf`` means the candidate put zero mass on a token the reference uses.
    """
    keys = sorted(set(ref) | set(cand))
    if not keys:
        return None
    p_mass = sum(math.exp(float(ref[key])) for key in ref)
    q_mass = sum(math.exp(float(cand[key])) for key in cand)
    if p_mass <= 0 or q_mass <= 0:
        return None
    if abs(p_mass - 1.0) > _MASS_TOLERANCE or abs(q_mass - 1.0) > _MASS_TOLERANCE:
        return "downgrade"
    kl = 0.0
    for key in keys:
        p_i = math.exp(float(ref[key])) if key in ref else 0.0
        q_i = math.exp(float(cand[key])) if key in cand else 0.0
        if p_i == 0.0:
            continue
        if q_i == 0.0:
            return math.inf
        kl += p_i * math.log(p_i / q_i)
    return kl


def kl_intersection(ref: Mapping[str, float], cand: Mapping[str, float]) -> float | None:
    """Renormalized KL on the shared token set. None when fewer than two tokens overlap."""
    keys = sorted(set(ref) & set(cand))
    if len(keys) < 2:
        return None
    try:
        p = _probs_from_logprobs(ref, keys)
        q = _probs_from_logprobs(cand, keys)
    except ValueError:
        return None
    kl = 0.0
    for p_i, q_i in zip(p, q):
        if p_i == 0.0:
            continue
        kl += p_i * math.log(p_i / q_i)
    return kl


def _prob_map(dist: Mapping[str, float]) -> dict[str, float] | None:
    """Exponentiate log probabilities. ``None`` when any value is not a finite log."""
    out: dict[str, float] = {}
    try:
        for key, value in dist.items():
            number = math.exp(float(value))
            if not math.isfinite(number) or number < 0.0:
                return None
            out[str(key)] = number
    except (TypeError, ValueError, OverflowError):
        return None
    return out


def _kl_shared(p: Mapping[str, float], q: Mapping[str, float], shared: Sequence[str]) -> float:
    """KL on tokens both sides assigned positive mass. Infinite when ``q`` is zero."""
    kl = 0.0
    for key in shared:
        p_i = p[key]
        q_i = q[key]
        if p_i == 0.0:
            continue
        if q_i <= 0.0:
            return math.inf
        kl += p_i * math.log(p_i / q_i)
    return kl


def _head_mass(dist: Mapping[str, float]) -> float | None:
    """Sum of a top-k head. ``None`` when that head cannot support a leftover bin."""
    probs = _prob_map(dist)
    if probs is None:
        return None
    total = sum(probs.values())
    if not math.isfinite(total) or total <= 0.0 or total > 1.0 + _MASS_TOLERANCE:
        return None
    return total


def _pair_kind(ref: Mapping[str, float], cand: Mapping[str, float]) -> str:
    """``tail`` when either head is below 1 by more than the mass tolerance.

    ``closed`` means both heads are within that tolerance of 1: a confident
    token, or a renormalized top-k. ``invalid`` means a probability is
    missing, non-finite, empty, or the head sums to more than 1.
    """
    p_sum = _head_mass(ref)
    q_sum = _head_mass(cand)
    if p_sum is None or q_sum is None:
        return "invalid"
    if p_sum < 1.0 - _MASS_TOLERANCE or q_sum < 1.0 - _MASS_TOLERANCE:
        return "tail"
    return "closed"


def kl_leftover_bucket(
    ref: Mapping[str, float],
    cand: Mapping[str, float],
    *,
    allow_closed: bool = False,
) -> float | None:
    """KL with one leftover-mass bin beside the top-k head.

    ``None`` means the head is incomplete and the caller should use
    ``kl_intersection``. ``math.inf`` means the reference put mass where the
    candidate's leftover bin is empty.

    ``allow_closed`` scores a head that already sums to about 1. Callers set
    it only after another position in the same run showed an observable tail,
    so the residual belongs to a confident token on an unrenormalized server.
    The sub-tolerance residual is left out of the bin. A closed head with no
    such evidence still returns ``None``; the caller must not pretend the tail
    is zero.
    """
    p = _prob_map(ref)
    q = _prob_map(cand)
    if p is None or q is None:
        return None
    p_sum = sum(p.values())
    q_sum = sum(q.values())
    if not math.isfinite(p_sum) or not math.isfinite(q_sum):
        return None
    if p_sum <= 0.0 or q_sum <= 0.0:
        return None
    if p_sum > 1.0 + _MASS_TOLERANCE or q_sum > 1.0 + _MASS_TOLERANCE:
        return None
    # A head that already sums to 1 has no observable tail. On its own the
    # server may have renormalized the top-k. Do not pretend the leftover is zero.
    tail_p = p_sum < 1.0 - _MASS_TOLERANCE
    tail_q = q_sum < 1.0 - _MASS_TOLERANCE
    if not tail_p and not tail_q and not allow_closed:
        return None
    p_rest = max(0.0, 1.0 - p_sum)
    q_rest = max(0.0, 1.0 - q_sum)
    shared = [key for key in sorted(set(p) & set(q)) if p[key] > 0.0 and q[key] > 0.0]
    p_only = sum(weight for key, weight in p.items() if key not in q)
    q_only = sum(weight for key, weight in q.items() if key not in p)
    p_bucket = p_rest + p_only
    q_bucket = q_rest + q_only
    if p_bucket <= _MASS_TOLERANCE and q_bucket <= _MASS_TOLERANCE:
        if not allow_closed:
            return None
        # Both residuals sit inside the mass tolerance. Score the overlapping
        # head on the reported probabilities and omit the bin, so a 0.005 vs 0
        # residual does not become an infinite KL. Do not renormalize.
        return _kl_shared(p, q, shared)
    kl = _kl_shared(p, q, shared)
    if math.isinf(kl):
        return math.inf
    if p_bucket > 0.0:
        if q_bucket <= 0.0:
            return math.inf
        kl += p_bucket * math.log(p_bucket / q_bucket)
    return kl


def kl_topk(ref: Mapping[str, float], cand: Mapping[str, float]) -> tuple[float | None, str | None]:
    """Leftover-bucket KL, or the intersection fallback when the head is incomplete."""
    leftover = kl_leftover_bucket(ref, cand)
    if leftover is None:
        value = kl_intersection(ref, cand)
        if value is None:
            return None, None
        return value, "intersection"
    return float(leftover), "leftover"


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear percentile (type 7). ``values`` need not be sorted."""
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * float(q)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[int(lo)]
    weight = pos - lo
    return ordered[int(lo)] * (1.0 - weight) + ordered[int(hi)] * weight


def _weighted_mean(units: Sequence[Mapping[str, Any]], sum_key: str, n_key: str) -> float | None:
    total = 0.0
    count = 0
    for unit in units:
        n = unit.get(n_key)
        summed = unit.get(sum_key)
        if isinstance(n, bool) or n is None or isinstance(summed, bool) or summed is None:
            continue
        try:
            n_int = int(n)
            total_f = float(summed)
        except (TypeError, ValueError):
            continue
        if n_int <= 0 or not math.isfinite(total_f):
            continue
        total += total_f
        count += n_int
    if count <= 0:
        return None
    return total / count


def _bar(point: float | None, replicates: Sequence[float]) -> dict[str, Any]:
    if point is None or not replicates:
        return {"point": point, "se": None, "lo": None, "hi": None}
    se = statistics.pstdev(replicates) if len(replicates) > 1 else 0.0
    return {
        "point": float(point),
        "se": float(se),
        "lo": float(_percentile(replicates, 0.025)),
        "hi": float(_percentile(replicates, 0.975)),
    }


def bootstrap_prompt_bars(
    prompts: Sequence[Mapping[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any] | None:
    """Paired prompt-level bootstrap of mean KL and top-1 agreement.

    Each item is one prompt (or one conversation). ``kl_sum`` / ``kl_n`` are
    the token KL total and the number of tokens. ``top1_hits`` / ``top1_n``
    are the agreeing positions and the comparable positions. Resampling draws
    prompts with replacement and keeps the pair together. The point is the
    token-weighted mean on the original prompts. ``lo`` and ``hi`` are the
    2.5 and 97.5 percentiles of the resampled means.
    """
    if resamples < 1:
        raise ValueError("bootstrap resamples must be at least 1")
    units = [dict(item) for item in prompts if isinstance(item, Mapping)]
    if not units:
        return None
    point_kl = _weighted_mean(units, "kl_sum", "kl_n")
    point_top = _weighted_mean(units, "top1_hits", "top1_n")
    if point_kl is None and point_top is None:
        return None
    rng = random.Random(int(seed))
    n = len(units)
    kl_reps: list[float] = []
    top_reps: list[float] = []
    for _ in range(int(resamples)):
        chosen = [units[rng.randrange(n)] for _ in range(n)]
        kl_value = _weighted_mean(chosen, "kl_sum", "kl_n")
        top_value = _weighted_mean(chosen, "top1_hits", "top1_n")
        if kl_value is not None:
            kl_reps.append(kl_value)
        if top_value is not None:
            top_reps.append(top_value)
    kl_bar = _bar(point_kl, kl_reps)
    top_bar = _bar(point_top, top_reps)
    return {
        "unit": "prompt",
        "resamples": int(resamples),
        "seed": int(seed),
        "n_prompts": n,
        "kl": kl_bar,
        "top1": top_bar,
        "paired": {
            "kl": dict(kl_bar),
            "top1": dict(top_bar),
        },
    }


def _score_topk_sequence(
    ref_positions: Sequence[Mapping[str, float]],
    cand_positions: Sequence[Mapping[str, float]],
    paired: int,
    *,
    stream_has_tail: bool | None,
) -> tuple[list[float], bool, list[str]]:
    """Score one top-k run with a single KL definition.

    An observable tail anywhere in the run keeps ``topk_leftover_bucket``.
    Closed heads in that run are scored on the reported probabilities
    (``leftover_closed``) and do not force an intersection rescore. A run with
    no observable tail, including one whose probabilities are missing or
    invalid, uses the intersection and does not invent a zero tail. An invalid
    position inside a tailed run is recorded as an intersection fallback and
    is left out of the leftover mean.
    """
    kinds = [_pair_kind(ref_positions[index], cand_positions[index]) for index in range(paired)]
    has_tail = any(kind == "tail" for kind in kinds) if stream_has_tail is None else bool(stream_has_tail)
    kls: list[float] = []
    infinite = False
    methods: list[str] = []
    for index, kind in enumerate(kinds):
        ref = ref_positions[index]
        cand = cand_positions[index]
        if has_tail and kind in {"tail", "closed"}:
            value = kl_leftover_bucket(ref, cand, allow_closed=(kind == "closed"))
            method = POSITION_CLOSED if kind == "closed" else POSITION_LEFTOVER
            if value is None:
                value = kl_intersection(ref, cand)
                method = POSITION_INTERSECTION if value is not None else POSITION_UNSCORED
        else:
            value = kl_intersection(ref, cand)
            method = POSITION_INTERSECTION if value is not None else POSITION_UNSCORED
        methods.append(method)
        if value is None:
            continue
        if isinstance(value, float) and math.isinf(value):
            infinite = True
            continue
        if has_tail and method == POSITION_INTERSECTION:
            continue
        kls.append(float(value))
    return kls, infinite, methods


def _position_counts(methods: Sequence[str]) -> dict[str, int]:
    return {
        "kl_leftover_positions": sum(method == POSITION_LEFTOVER for method in methods),
        "kl_closed_positions": sum(method == POSITION_CLOSED for method in methods),
        "kl_intersection_positions": sum(method == POSITION_INTERSECTION for method in methods),
    }


def score_pair(
    ref_positions: Sequence[Mapping[str, float]],
    cand_positions: Sequence[Mapping[str, float]],
    *,
    ref_support: str = "topk",
    cand_support: str = "topk",
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
    stream_has_tail: bool | None = None,
) -> dict[str, Any]:
    """Mean and max per-token KL, plus top-1 agreement, for one paired sequence.

    ``stream_has_tail`` is the run-level fact used by ``score_domains``. When
    it is omitted, this sequence decides for itself. A closed head selects the
    intersection only when no position in that decision has an observable tail.
    """
    paired = min(len(ref_positions), len(cand_positions))
    want_full = ref_support == "full" and cand_support == "full"
    kls: list[float] = []
    infinite = False
    agreements = 0
    comparable = 0
    methods: list[str] = []
    used_full = False

    for index in range(paired):
        ref = ref_positions[index]
        cand = cand_positions[index]
        left = top1_token(ref)
        right = top1_token(cand)
        if left is not None and right is not None:
            comparable += 1
            agreements += int(left == right)

    if want_full:
        full_kls: list[float] = []
        full_methods: list[str] = []
        full_infinite = False
        downgrade = False
        for index in range(paired):
            full = kl_full(ref_positions[index], cand_positions[index])
            if full == "downgrade":
                downgrade = True
                break
            if full is None:
                full_methods.append(POSITION_UNSCORED)
                continue
            if isinstance(full, float) and math.isinf(full):
                full_infinite = True
                full_methods.append(POSITION_FULL)
                continue
            full_kls.append(float(full))
            full_methods.append(POSITION_FULL)
        if not downgrade:
            used_full = True
            kls = full_kls
            infinite = full_infinite
            methods = full_methods

    if not used_full:
        # Full vocab failed the mass check, or the caller asked for top-k.
        # One top-k rule covers every position so the mean is one definition.
        kls, infinite, methods = _score_topk_sequence(
            ref_positions,
            cand_positions,
            paired,
            stream_has_tail=stream_has_tail,
        )
    agreement = (agreements / comparable) if comparable else None
    if infinite:
        mean = None
        maximum = None
        status = "ok"
    elif kls:
        mean = sum(kls) / len(kls)
        maximum = max(kls)
        status = "ok"
    elif agreement is not None:
        mean = None
        maximum = None
        status = "ok"
    else:
        mean = None
        maximum = None
        status = "unavailable"
    counts = _position_counts(methods)
    used_leftover = counts["kl_leftover_positions"] + counts["kl_closed_positions"] > 0
    if used_full and status == "ok" and (kls or infinite):
        support = SUPPORT_FULL
    elif used_leftover and status == "ok" and (kls or infinite):
        support = SUPPORT_LEFTOVER
    else:
        support = SUPPORT_TOPK
    if status != "ok":
        support_out = None
        kl_result = None
    else:
        support_out = support
        kl_result = kl_gate(
            mean,
            agreement,
            infinite=infinite,
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
        ) if (kls or infinite or agreement is not None) else None
        if kl_result is None:
            status = "unavailable"
            support_out = None
    return {
        "kl_divergence": mean,
        "kl_divergence_max": maximum,
        "top1_agreement": agreement,
        "kl_status": status,
        "kl_support": support_out,
        "kl_positions": len(kls),
        "kl_paired": paired,
        "kl_infinite": infinite,
        "kl_verdict": kl_result,
        "length_mismatch": len(ref_positions) != len(cand_positions),
        "kl_sum": None if infinite or not kls else float(sum(kls)),
        "top1_hits": int(agreements),
        "top1_n": int(comparable),
        "kl_position_methods": methods,
        **counts,
    }


def kl_gate(
    mean: float | None,
    agreement: float | None,
    *,
    infinite: bool,
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
) -> str:
    """Fail above ``max_kl`` or below ``min_top1``. Warn above half of ``max_kl`` (the shared warn fraction) or below the midpoint from ``min_top1`` to 1."""
    if infinite:
        return FAIL
    fail = False
    warn = False
    if mean is not None:
        if mean > max_kl:
            fail = True
        elif mean > max_kl * warn_fraction:
            warn = True
    if agreement is not None:
        warn_at = (1.0 + min_top1) / 2.0
        if agreement < min_top1:
            fail = True
        elif agreement < warn_at:
            warn = True
    if fail:
        return FAIL
    if warn:
        return WARN
    return PASS


def _run_has_observable_tail(
    ref_domains: Mapping[str, Sequence[Mapping[str, float]]],
    cand_domains: Mapping[str, Sequence[Mapping[str, float]]],
    domain_names: Sequence[str],
) -> bool:
    """True when any paired position in the run has top-k mass below 1 - tolerance."""
    for name in domain_names:
        if name not in ref_domains or name not in cand_domains:
            continue
        ref = ref_domains.get(name) or []
        cand = cand_domains.get(name) or []
        for index in range(min(len(ref), len(cand))):
            if _pair_kind(ref[index], cand[index]) == "tail":
                return True
    return False


def score_domains(
    ref_domains: Mapping[str, Sequence[Mapping[str, float]]],
    cand_domains: Mapping[str, Sequence[Mapping[str, float]]],
    *,
    ref_support: str,
    cand_support: str,
    max_kl: float,
    min_top1: float,
    warn_fraction: float,
    domain_names: Sequence[str],
) -> dict[str, Any]:
    """Per-domain scores plus an overall score on the concatenated positions.

    One observable tail anywhere in the run keeps every domain on the leftover
    bucket, including a domain whose own heads all sum to about 1. A run with
    no observable tail stays on the intersection.
    """
    per: dict[str, dict[str, Any]] = {}
    ref_all: list[Mapping[str, float]] = []
    cand_all: list[Mapping[str, float]] = []
    runtime = False
    saw_full = True
    saw_any = False
    has_tail = _run_has_observable_tail(ref_domains, cand_domains, domain_names)
    for name in domain_names:
        ref = list(ref_domains.get(name) or [])
        cand = list(cand_domains.get(name) or [])
        if name not in ref_domains or name not in cand_domains:
            per[name] = _empty("unavailable")
            runtime = True
            saw_full = False
            continue
        row = score_pair(
            ref,
            cand,
            ref_support=ref_support,
            cand_support=cand_support,
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
            stream_has_tail=has_tail,
        )
        per[name] = row
        if row["kl_status"] != "ok":
            runtime = True
            saw_full = False
            continue
        saw_any = True
        if row["kl_support"] != SUPPORT_FULL:
            saw_full = False
        n = row["kl_paired"]
        ref_all.extend(ref[:n])
        cand_all.extend(cand[:n])
    if not saw_any:
        overall = _empty("unavailable")
        runtime = True
    else:
        overall = score_pair(
            ref_all,
            cand_all,
            ref_support="full" if saw_full else "topk",
            cand_support="full" if saw_full else "topk",
            max_kl=max_kl,
            min_top1=min_top1,
            warn_fraction=warn_fraction,
            stream_has_tail=has_tail,
        )
        if not saw_full and overall.get("kl_support") != SUPPORT_LEFTOVER:
            overall["kl_support"] = SUPPORT_TOPK
    support = overall.get("kl_support")
    if support == SUPPORT_FULL:
        semantics = FULL_SEMANTICS
    elif support == SUPPORT_LEFTOVER:
        semantics = LEFTOVER_SEMANTICS
    else:
        semantics = TOPK_SEMANTICS
    units: list[dict[str, Any]] = []
    for name in domain_names:
        row = per.get(name) or {}
        if row.get("kl_status") != "ok":
            continue
        kl_sum = row.get("kl_sum")
        units.append(
            {
                "name": name,
                "kl_sum": kl_sum,
                "kl_n": int(row.get("kl_positions") or 0) if kl_sum is not None else 0,
                "top1_hits": row.get("top1_hits"),
                "top1_n": int(row.get("top1_n") or 0),
            }
        )
    return {
        "domains": per,
        "overall": overall,
        "runtime_error": runtime,
        "semantics": semantics,
        "error_bars": bootstrap_prompt_bars(units),
    }


def _empty(status: str) -> dict[str, Any]:
    return {
        "kl_divergence": None,
        "kl_divergence_max": None,
        "top1_agreement": None,
        "kl_status": status,
        "kl_support": None,
        "kl_positions": 0,
        "kl_paired": 0,
        "kl_infinite": False,
        "kl_verdict": None,
        "length_mismatch": False,
    }


# --------------------------------------------------------------------------- response parsing


def as_logprob(value: Any) -> float | None:
    """Natural log. Probabilities in (0, 1] are converted. Non-numeric values are skipped."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    if 0.0 < number <= 1.0:
        return math.log(number)
    return number


def _token_name(item: Mapping[str, Any]) -> str:
    for key in ("tok_str", "token", "text", "content"):
        if item.get(key) not in (None, ""):
            return str(item[key])
    if item.get("id") is not None:
        return str(item["id"])
    return ""


def parse_logprob_response(doc: Mapping[str, Any]) -> tuple[str, list[dict[str, float]]]:
    """Return ``(support, positions)``. HTTP responses are always top-k.

    A logits document may set ``support`` to ``full``. A top-k payload is never
    promoted to full vocab, even when the returned head sums to 1.
    """
    if not isinstance(doc, Mapping):
        return "topk", []
    declared = str(doc.get("support") or "")
    positions = _parse_v1(doc)
    if not positions:
        positions = _parse_completion_probabilities(doc)
    if not positions:
        positions = _parse_token_list(doc.get("positions"))
    support = "full" if declared == "full" and positions else "topk"
    if declared != "full":
        support = "topk"
    return support, positions


def _dist_from_prob_row(row: Mapping[str, Any]) -> dict[str, float]:
    """One generated token from b13104 ``completion_probabilities`` or ``logprobs.content``."""
    dist: dict[str, float] = {}
    probs = row.get("probs")
    if isinstance(probs, list):
        for item in probs:
            if isinstance(item, Mapping):
                _put_logprob(dist, item)
    nested = row.get("top_logprobs")
    if not isinstance(nested, list):
        nested = row.get("top_probs")
    if isinstance(nested, list):
        for item in nested:
            if isinstance(item, Mapping):
                _put_logprob(dist, item)
    elif isinstance(nested, Mapping):
        for token, value in nested.items():
            ln = as_logprob(value)
            if ln is not None and str(token):
                dist[str(token)] = ln
    content = row.get("content") or row.get("token")
    chosen = as_logprob(row.get("logprob", row.get("prob")))
    if chosen is not None and content:
        dist.setdefault(str(content), chosen)
    return dist


def _put_logprob(dist: dict[str, float], item: Mapping[str, Any]) -> None:
    ln = as_logprob(item.get("logprob", item.get("prob")))
    name = _token_name(item)
    if ln is not None and name:
        dist[name] = ln


def _parse_prob_rows(rows: Any) -> list[dict[str, float]]:
    if not isinstance(rows, list):
        return []
    positions: list[dict[str, float]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        dist = _dist_from_prob_row(row)
        if dist:
            positions.append(dist)
    return positions


def _parse_v1(doc: Mapping[str, Any]) -> list[dict[str, float]]:
    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return []
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, Mapping):
        return []
    # b13104 writes generated-token logprobs as logprobs.content, the same shape
    # as completion_probabilities. The legacy tokens/top_logprobs dict is older.
    content = logprobs.get("content")
    if isinstance(content, list):
        return _parse_prob_rows(content)
    tops = logprobs.get("top_logprobs") or []
    tokens = logprobs.get("tokens") or []
    chosen = logprobs.get("token_logprobs") or []
    if not isinstance(tops, list):
        return []
    positions: list[dict[str, float]] = []
    for index, top in enumerate(tops):
        dist: dict[str, float] = {}
        if isinstance(top, Mapping):
            for token, value in top.items():
                ln = as_logprob(value)
                if ln is not None and str(token):
                    dist[str(token)] = ln
        elif isinstance(top, list):
            dist = _dist_from_prob_row({"top_logprobs": top})
        if index < len(tokens) and index < len(chosen):
            ln = as_logprob(chosen[index])
            name = str(tokens[index]) if tokens[index] is not None else ""
            if ln is not None and name:
                dist.setdefault(name, ln)
        if dist:
            positions.append(dist)
    return positions


def _parse_completion_probabilities(doc: Mapping[str, Any]) -> list[dict[str, float]]:
    return _parse_prob_rows(doc.get("completion_probabilities"))


def _parse_token_list(raw: Any) -> list[dict[str, float]]:
    """``positions`` in a ``tierwise.kl_logits/1`` file: a list of token/logprob lists."""
    if not isinstance(raw, list):
        return []
    positions: list[dict[str, float]] = []
    for row in raw:
        dist: dict[str, float] = {}
        if isinstance(row, Mapping) and "logprob" not in row and "token" not in row:
            for token, value in row.items():
                ln = as_logprob(value)
                if ln is not None:
                    dist[str(token)] = ln
        elif isinstance(row, list):
            for item in row:
                if not isinstance(item, Mapping):
                    continue
                ln = as_logprob(item.get("logprob", item.get("prob")))
                name = str(item.get("token") or item.get("tok_str") or item.get("id") or "")
                if ln is not None and name:
                    dist[name] = ln
        if dist:
            positions.append(dist)
    return positions


def load_kl_logits(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load ``tierwise.kl_logits/1``.

    ``models.<label>.<domain>`` is a list of positions. ``support`` is ``full``
    or ``topk`` (the default). The file may contain floats; they are not copied
    into a receipt.
    """
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UserFacingError(f"cannot read --kl-logits {path}: {exc}") from exc
    if doc.get("schema") != "tierwise.kl_logits/1":
        raise UserFacingError(f"--kl-logits {path} is not a tierwise.kl_logits/1 file")
    support = "full" if doc.get("support") == "full" else "topk"
    file_mode = doc.get("mode")
    kl_mode = file_mode if file_mode in KL_MODES else KL_MODE_LOGITS
    models = doc.get("models")
    if not isinstance(models, Mapping):
        raise UserFacingError(f"--kl-logits {path} has no models object")
    out: dict[str, dict[str, Any]] = {}
    for label, domains in models.items():
        if not isinstance(domains, Mapping):
            raise UserFacingError(f"--kl-logits model {label!r} is not an object of domains")
        parsed: dict[str, Any] = {"support": support, "kl_mode": kl_mode, "domains": {}}
        for name, positions in domains.items():
            _support, rows = parse_logprob_response({"support": support, "positions": positions})
            if not rows:
                raise UserFacingError(f"--kl-logits {label}/{name} has no positions")
            parsed["domains"][str(name)] = {"support": _support, "positions": rows, "status": "ok"}
        out[str(label)] = parsed
    return out


def piece_text(piece: Any) -> str:
    """One ``/tokenize`` piece. A byte list is the server's non-UTF-8 form."""
    if isinstance(piece, str):
        return piece
    if isinstance(piece, list) and piece and all(isinstance(item, int) and not isinstance(item, bool) for item in piece):
        return bytes(int(item) & 0xFF for item in piece).decode("utf-8", "surrogateescape")
    return ""


def parse_tokenize_pieces(doc: Mapping[str, Any]) -> list[str]:
    """Token pieces from ``POST /tokenize`` with ``with_pieces: true``. Ids alone are not enough to rebuild a prefix."""
    tokens = doc.get("tokens") if isinstance(doc, Mapping) else None
    if not isinstance(tokens, list) or not tokens:
        return []
    pieces: list[str] = []
    for item in tokens:
        if not isinstance(item, Mapping) or "piece" not in item:
            return []
        pieces.append(piece_text(item.get("piece")))
    return pieces


def completion_request(
    prompt: str,
    *,
    n_predict: int,
    topk: int,
    endpoint: str,
    greedy: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Generated-token logprobs. ``n_predict`` / ``max_tokens`` stay at least 1.

    b13104 returns no prompt logprobs for ``n_predict: 0`` or for ``echo``.
    ``post_sampling_probs`` stays false so the top-k is the pre-sampling softmax.
    """
    if topk < 1:
        raise UserFacingError("--kl-topk must be at least 1")
    if n_predict < 1:
        raise UserFacingError("n_predict must be at least 1; b13104 returns no logprobs for n_predict 0")
    if endpoint not in {"v1", "completion"}:
        raise UserFacingError("--kl-endpoint must be v1 or completion")
    body: dict[str, Any] = {
        "prompt": prompt,
        "temperature": 0,
        "post_sampling_probs": False,
        "cache_prompt": True,
    }
    if greedy:
        body["ignore_eos"] = True
    if endpoint == "v1":
        body["model"] = "tierwise"
        body["max_tokens"] = int(n_predict)
        body["logprobs"] = int(topk)
        return "/v1/completions", body
    body["n_predict"] = int(n_predict)
    body["n_probs"] = int(topk)
    return "/completion", body


def request_body(text: str, *, topk: int, endpoint: str, n_predict: int = 1) -> tuple[str, dict[str, Any]]:
    """One teacher-forced prefix. ``n_predict`` defaults to 1 and is never 0."""
    return completion_request(text, n_predict=n_predict, topk=topk, endpoint=endpoint, greedy=False)


def build_kl_server_argv(
    runner: str | Sequence[str],
    model: str,
    *,
    ple: Sequence[str] = (),
    ctx: int = 512,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: Sequence[str] = (),
) -> list[str]:
    argv: list[str] = [runner] if isinstance(runner, str) else list(runner)
    argv += ["-m", str(model)]
    for shard in ple:
        argv += ["--ple", str(shard)]
    argv += ["-c", str(ctx), "--host", host, "--port", str(port)]
    argv += list(extra)
    return argv


def forced_prefixes(pieces: Sequence[str], *, ctx: int, max_positions: int) -> list[str]:
    """Corpus prefixes that fit in ``ctx`` with room for one generated token and a BOS.

    ``max_positions`` 0 keeps every prefix that fits. The first piece is the shortest prefix.
    """
    room = max(int(ctx) - 2, 1)
    limit = min(max(len(pieces) - 1, 0), room)
    if max_positions > 0:
        limit = min(limit, int(max_positions))
    prefixes: list[str] = []
    for index in range(1, limit + 1):
        prefix = "".join(pieces[:index])
        if prefix:
            prefixes.append(prefix)
    return prefixes


def greedy_count(max_positions: int, ctx: int) -> int:
    """How many greedy tokens to ask for. 0 means 128, or fewer when ``ctx`` is small."""
    if max_positions > 0:
        count = int(max_positions)
    else:
        count = 128
    return max(1, min(count, max(int(ctx) - 2, 1)))


def greedy_prompt(pieces: Sequence[str], text: str, *, ctx: int, n_predict: int) -> str:
    """Shared prompt that leaves room for ``n_predict`` generated tokens."""
    budget = max(int(ctx) - int(n_predict) - 2, 1)
    if pieces:
        return "".join(pieces[: min(len(pieces), budget)])
    return text[: max(budget * 4, 1)]


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:240]
        raise OSError(f"HTTP {exc.code} {url}: {detail}") from exc
    return json.loads(body) if body.strip() else {}


def _collect_domain(
    post,
    text: str,
    *,
    mode: str,
    endpoint: str,
    topk: int,
    ctx: int,
    max_positions: int,
) -> tuple[list[dict[str, float]], str | None]:
    """Return ``(positions, error)``. The text is not included in either value."""
    if mode == KL_MODE_GREEDY:
        pieces: list[str] = []
        try:
            token_doc = post("/tokenize", {"content": text, "add_special": False, "with_pieces": True, "parse_special": False})
            pieces = parse_tokenize_pieces(token_doc)
        except (OSError, ValueError):
            pieces = []
        count = greedy_count(max_positions, ctx)
        prompt = greedy_prompt(pieces, text, ctx=ctx, n_predict=count)
        if not prompt:
            return [], "greedy-prefix has an empty prompt"
        path, body = completion_request(prompt, n_predict=count, topk=topk, endpoint=endpoint, greedy=True)
        try:
            doc = post(path, body)
        except (OSError, ValueError) as exc:
            return [], str(exc)[:300]
        _support, positions = parse_logprob_response(doc)
        if not positions:
            return [], NO_LOGPROBS_ERROR
        return positions[:count], None

    try:
        token_doc = post("/tokenize", {"content": text, "add_special": False, "with_pieces": True, "parse_special": False})
    except (OSError, ValueError) as exc:
        return [], (
            f"forced mode could not tokenize the corpus ({str(exc)[:160]}). "
            "b13104 has no prompt-logprob endpoint. --kl-mode greedy-prefix scores generated tokens instead."
        )
    pieces = parse_tokenize_pieces(token_doc)
    prefixes = forced_prefixes(pieces, ctx=ctx, max_positions=max_positions)
    if not prefixes:
        return [], (
            "tokenize did not yield a teacher-forced prefix. "
            "b13104 has no prompt-logprob endpoint. --kl-mode greedy-prefix scores generated tokens instead."
        )
    positions: list[dict[str, float]] = []
    for prefix in prefixes:
        path, body = completion_request(prefix, n_predict=1, topk=topk, endpoint=endpoint, greedy=False)
        try:
            doc = post(path, body)
        except (OSError, ValueError) as exc:
            return [], str(exc)[:300]
        _support, rows = parse_logprob_response(doc)
        if not rows:
            return [], NO_LOGPROBS_ERROR
        positions.append(rows[0])
    return positions, None


def collect_from_server(
    runner: str | Sequence[str],
    model: str,
    domains: Sequence[tuple[str, str]],
    *,
    ple: Sequence[str] = (),
    ctx: int = 512,
    host: str = "127.0.0.1",
    port: int | None = None,
    endpoint: str = "completion",
    topk: int = 10,
    extra: Sequence[str] = (),
    ready_timeout_s: float = 300.0,
    request_timeout_s: float = 900.0,
    log_dir: Path | None = None,
    mode: str = KL_MODE_FORCED,
    max_positions: int = 128,
) -> dict[str, Any]:
    """Start llama-server, collect next-token logprobs, stop the server.

    ``domains`` is ``(name, text)``. The text is sent to the server and is not
    returned. ``mode`` is ``forced`` or ``greedy-prefix``. An empty logprob
    list is ``unavailable``, not a zero KL.
    """
    from tierwiseai.spec_ab import _stop, _wait_ready, free_port

    if mode not in KL_MODES:
        raise UserFacingError(f"kl mode must be one of {', '.join(KL_MODES)}")
    if max_positions < 0:
        raise UserFacingError("--kl-max-positions must be at least 0")
    port = int(port or free_port())
    argv = build_kl_server_argv(runner, model, ple=ple, ctx=ctx, host=host, port=port, extra=extra)
    log_dir = log_dir or Path(tempfile.mkdtemp(prefix="tierwise-kl-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "kl-server.log"
    base = f"http://{host}:{port}"
    out: dict[str, Any] = {
        "status": "ok",
        "support": "topk",
        "kl_mode": mode,
        "domains": {},
        "log": str(log_path),
        "argv": argv,
    }
    env = dict(os.environ)
    env.setdefault("LLAMA_GPU_NO_HOST_FALLBACK", "1")

    def post(path: str, payload: dict) -> dict:
        return _post_json(base + path, payload, request_timeout_s)

    with log_path.open("wb") as log:
        proc = subprocess.Popen(command_argv(argv), stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            if not _wait_ready(proc, base, ready_timeout_s):
                out["status"] = "failed"
                out["error"] = "llama-server did not become ready" if proc.poll() is None else f"llama-server exited {proc.poll()}"
                return out
            for name, text in domains:
                positions, error = _collect_domain(
                    post, text, mode=mode, endpoint=endpoint, topk=topk, ctx=ctx, max_positions=max_positions
                )
                if error or not positions:
                    out["domains"][name] = {
                        "status": "unavailable",
                        "positions": [],
                        "support": "topk",
                        "error": error or NO_LOGPROBS_ERROR,
                    }
                    out["status"] = "failed"
                    continue
                out["domains"][name] = {"status": "ok", "positions": positions, "support": "topk"}
            return out
        finally:
            _stop(proc)
            # Let the port go to TIME_WAIT before the next model binds it.
            time.sleep(0.05)
