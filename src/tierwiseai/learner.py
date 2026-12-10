"""Learning mode: turn tuning and repacking on or off from measured data.

Every bench run writes RESULTS.json. "tierwise learn ingest" folds those rows
into a JSON policy store keyed by (model, domain, GPU VRAM).
"tierwise learn recommend" then picks a mode for one workload:

* Observed. That (model, domain, VRAM) has clean runs. Each mode is scored
  against the reference (baseline-moe, else stock) with the measured prompt
  speed ("up-speed") and decode speed ("down-speed") for the workload's token
  mix. Load time counts only for short_oneshot. Host fallback and failed
  attempts are penalized. A mode that slows decode by more than
  decode_tolerance needs a larger net gain to stay on.
* Transfer. No run for that domain yet, but the same model on the same VRAM
  has runs in other domains. Their per-mode medians are pooled.
* Heatmap prior. No runs at all. Routing concentration decides: skewed routing
  (Gini >= 0.70 and >= 50% skewed layers) turns repacking on for prompt-heavy
  workloads; flat routing (Gini < 0.60 or < 25% skewed layers) keeps tuning off.

The thresholds come from the RTX 3060 Laptop 6 GiB runs of 10 Dec 2026:
Qwen3-30B-A3B (Gini 0.72-0.75, 98-100% skewed layers) and Qwen4-35B-A3B
(Gini 0.85-0.86, 100% skewed) repacked at 1.87-1.94x prompt speed with decode
within 1-6% of baseline-moe; OLMoE-1B-7B (Gini 0.49-0.56, 12-50% skewed) ran
tuned within 1% of baseline-moe.

Nothing here edits a plan or a command. The decision is printed with its
reasons so a person can check it.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from tierwiseai.errors import UserFacingError

SCHEMA = "tierwiseai.learned_policy.v1"
MODES = ("stock", "baseline-moe", "tuned", "repacked", "repacked-draft")
TUNING_MODES = frozenset({"tuned", "repacked", "repacked-draft"})
REFERENCE_ORDER = ("baseline-moe", "stock")

# Token mix per workload. loads is how many model loads one unit of work pays.
# short_oneshot uses the measured wall time instead (one load per prompt).
WORKLOADS: dict[str, dict[str, Any]] = {
    "interactive": {
        "prompt_tokens": 1024,
        "gen_tokens": 256,
        "loads": 0.0,
        "description": "chat or agent turns on a model that stays loaded",
    },
    "long_context": {
        "prompt_tokens": 8192,
        "gen_tokens": 512,
        "loads": 0.0,
        "description": "long prompts (RAG, code review) on a model that stays loaded",
    },
    "decode_heavy": {
        "prompt_tokens": 256,
        "gen_tokens": 1024,
        "loads": 0.0,
        "description": "short prompts, long answers on a model that stays loaded",
    },
    "short_oneshot": {
        "prompt_tokens": None,
        "gen_tokens": None,
        "loads": 1.0,
        "description": "one prompt per process; measured wall time including load",
    },
}

DEFAULT_RULES: dict[str, float] = {
    # Decode may be this much slower than the reference before the stricter gate applies.
    "decode_tolerance": 0.03,
    # Net workload speedup a mode needs to be turned on.
    "min_gain": 0.03,
    # Net speedup needed when decode is slower than decode_tolerance allows.
    "decode_slow_min_gain": 0.10,
    # Share of clean attempts over the recent runs. Below this the mode is off.
    "min_stability": 0.66,
    # Score multiplier when host fallback was seen in a clean run.
    "fallback_penalty": 0.90,
    # A retried transient failure counts as this much of a failed attempt.
    "retry_weight": 0.5,
    # Runs used for stability and for the performance medians.
    "stability_window": 3,
    "performance_window": 5,
}

COLD_START: dict[str, float] = {
    "gini_skewed": 0.70,
    "skewed_ratio_skewed": 0.50,
    "gini_flat": 0.60,
    "skewed_ratio_flat": 0.25,
}

_SHARD = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)


# ---------------------------------------------------------------- store


def default_policy_path() -> Path:
    env = os.environ.get("TIERWISE_POLICY_PATH")
    if env:
        return Path(env)
    return Path.home() / ".tierwise" / "learned_policy.json"


def new_store() -> dict:
    return {"schema": SCHEMA, "updated_at": None, "observations": {}, "heatmaps": {}, "models": {}}


def load_store(path: str | Path | None) -> dict:
    target = Path(path) if path else default_policy_path()
    if not target.exists():
        return new_store()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UserFacingError(f"cannot read learned policy {target}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise UserFacingError(f"{target} is not a {SCHEMA} file.")
    for key in ("observations", "heatmaps", "models"):
        if not isinstance(data.get(key), dict):
            data[key] = {}
    return data


def save_store(store: dict, path: str | Path | None) -> Path:
    target = Path(path) if path else default_policy_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    store["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fd, tmp = tempfile.mkstemp(prefix=".learned_policy.", suffix=".json", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(store, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


# ---------------------------------------------------------------- names and numbers


def model_key(name: str | None) -> str:
    """'E:/m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' -> 'Qwen4-35B-A3B-UD-Q4_K_M'."""
    base = re.split(r"[\\/]", str(name or "").strip())[-1]
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    return _SHARD.sub("", base)


def model_family(name: str | None) -> str:
    key = model_key(name).lower()
    return re.split(r"[-_.]", key, maxsplit=1)[0] if key else ""


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _exit_ok(value) -> bool:
    number = _num(value)
    return number is not None and int(number) == 0


def _median(values: Iterable[Any]) -> float | None:
    nums = [n for n in (_num(v) for v in values) if n is not None]
    return float(statistics.median(nums)) if nums else None


def _mean(values: Iterable[Any]) -> float | None:
    nums = [n for n in (_num(v) for v in values) if n is not None]
    return sum(nums) / len(nums) if nums else None


def _round(value: float | None, places: int = 3) -> float | None:
    return None if value is None else round(float(value), places)


# ---------------------------------------------------------------- heatmap features


def heatmap_features(entry: dict | None) -> dict | None:
    """Gini, top-20% share, and skewed-layer ratio from one heatmap domain entry."""
    if not isinstance(entry, dict):
        return None
    conc = entry.get("concentration") if isinstance(entry.get("concentration"), dict) else entry
    gini = _num(conc.get("gini"))
    if gini is None:
        return None
    layers = _num(conc.get("layers_observed")) or _num(conc.get("total_layers"))
    skewed = _num(conc.get("skewed_layers"))
    ratio = _num(conc.get("skewed_layer_ratio"))
    if ratio is None and skewed is not None and layers:
        ratio = skewed / layers
    top = _num(conc.get("top_share"))
    if top is None:
        top = _num(conc.get("top20_share"))
    experts = _num(entry.get("expert_count"))
    return {
        "gini": round(gini, 4),
        "top20_share": _round(top, 4),
        "skewed_layer_ratio": _round(ratio, 4),
        "layers": int(layers) if layers else None,
        "expert_count": int(experts) if experts else None,
    }


def routing_class(features: dict | None, cold: dict | None = None) -> str:
    """'skewed', 'flat', 'mixed', or 'unknown'."""
    if not features or _num(features.get("gini")) is None:
        return "unknown"
    t = dict(COLD_START, **(cold or {}))
    gini = float(features["gini"])
    ratio = _num(features.get("skewed_layer_ratio"))
    if gini >= t["gini_skewed"] and (ratio is None or ratio >= t["skewed_ratio_skewed"]):
        return "skewed"
    if gini < t["gini_flat"] or (ratio is not None and ratio < t["skewed_ratio_flat"]):
        return "flat"
    return "mixed"


# ---------------------------------------------------------------- ingest


def _vram_mib(meta: dict) -> int | None:
    best = None
    for gpu in meta.get("gpus") or []:
        if isinstance(gpu, dict):
            value = _num(gpu.get("vram_mib"))
            if value and (best is None or value > best):
                best = value
    return int(best) if best else None


def _observation_id(row: dict, vram: int | None, source: str) -> str:
    starts = [str(s.get("started_local") or "") for s in (row.get("samples") or []) if isinstance(s, dict)]
    anchor = "|".join(starts) if any(starts) else f"{source}|{row.get('wall_s')}|{row.get('command') or ''}"
    raw = f"{model_key(row.get('model'))}|{row.get('prompt_name')}|{row.get('mode')}|{vram}|{anchor}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def observation_from_row(row: dict, *, vram_mib: int | None, generated_at: str | None, source: str) -> dict | None:
    """One bench row as a learning observation. Only exit-0 samples feed the speeds."""
    mode = str(row.get("mode") or "")
    domain = str(row.get("prompt_name") or "")
    if mode not in MODES or not domain or not row.get("model"):
        return None
    status = str(row.get("status") or "")
    samples = [s for s in (row.get("samples") or []) if isinstance(s, dict)]
    retried = [s for s in (row.get("retried_attempts") or []) if isinstance(s, dict)]
    unavailable = status.startswith("skipped")
    if samples:
        clean = [s for s in samples if _exit_ok(s.get("exit_code")) and _num(s.get("gen_tokens_per_second")) is not None]
        failed = [s for s in samples if not _exit_ok(s.get("exit_code"))]
    elif status == "ok" and _num(row.get("gen_tokens_per_second")) is not None:
        clean = [row]
        failed = []
    else:
        clean = []
        failed = [] if unavailable else [row]
    efficiency = row.get("efficiency") if isinstance(row.get("efficiency"), dict) else {}
    watts = _num(efficiency.get("avg_power_w"))
    if watts is None:
        watts = _num(row.get("avg_power_w"))
    retry_reasons = [str(r) for r in (row.get("retry_reasons") or []) if r]
    if not retry_reasons:
        retry_reasons = [str(s.get("retry_reason")) for s in retried if s.get("retry_reason")]
    retry_count = _num(row.get("retry_count"))
    experts = _num(row.get("n_experts_total"))
    n_predict = _num(row.get("n_predict"))
    return {
        "id": _observation_id(row, vram_mib, source),
        "model": model_key(row.get("model")),
        "family": model_family(row.get("model")),
        "domain": domain,
        "vram_mib": vram_mib,
        "mode": mode,
        "status": status,
        "unavailable": unavailable,
        "prompt_tok_s": _round(_median(s.get("prompt_tokens_per_second") for s in clean)),
        "decode_tok_s": _round(_median(s.get("gen_tokens_per_second") for s in clean)),
        "load_s": _round(_median(s.get("load_s") for s in clean)),
        "wall_s": _round(_median(s.get("wall_s") for s in clean)),
        "vram_peak_mib": _round(_median(s.get("vram_peak_mib") for s in clean), 0),
        "host_fallback": bool(row.get("host_fallback_seen")) or any(bool(s.get("host_fallback_seen")) for s in clean),
        "exit_code": row.get("exit_code"),
        "watts_avg": _round(watts),
        "clean_attempts": len(clean),
        "failed_attempts": len(failed),
        "retry_count": int(retry_count) if retry_count is not None else len(retried),
        "retry_reasons": retry_reasons,
        "hot_coverage": _round(_num(row.get("hot_coverage")), 4),
        "n_experts_total": int(experts) if experts else None,
        "n_predict": int(n_predict) if n_predict else None,
        "generated_at": generated_at,
        "source": source,
    }


def _known_expert_counts(docs: list[dict], store: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, info in (store.get("models") or {}).items():
        if isinstance(info, dict) and _num(info.get("n_experts_total")):
            counts[key] = int(info["n_experts_total"])
    for doc in docs:
        for row in doc.get("rows") or []:
            if isinstance(row, dict) and _num(row.get("n_experts_total")):
                counts[model_key(row.get("model"))] = int(row["n_experts_total"])
        domains = ((doc.get("meta") or {}).get("heatmap") or {}).get("domains") or {}
        for name, entry in domains.items():
            if "__" in name and isinstance(entry, dict) and _num(entry.get("expert_count")):
                counts.setdefault(model_key(name.split("__", 1)[0]), int(entry["expert_count"]))
    return counts


def _heatmap_entry_for(domains: dict, model: str, domain: str, counts: dict[str, int]) -> dict | None:
    """A 'model__domain' entry wins. A bare 'domain' entry is used only when its
    expert count matches this model, or is unknown for this model and not
    claimed by another model."""
    for name, entry in domains.items():
        if "__" in name:
            prefix, dom = name.split("__", 1)
            if dom == domain and model_key(prefix).lower() == model.lower():
                return entry
    entry = domains.get(domain)
    if not isinstance(entry, dict):
        return None
    experts = _num(entry.get("expert_count"))
    mine = counts.get(model)
    if mine is not None:
        return entry if experts is not None and int(experts) == mine else None
    if experts is not None and any(int(experts) == v for k, v in counts.items() if k != model):
        return None
    return entry


def ingest_documents(store: dict, docs: list[tuple[str, dict]]) -> dict:
    """Merge RESULTS.json documents. Re-ingesting the same rows is a no-op."""
    counts = _known_expert_counts([d for _, d in docs], store)
    added = updated = skipped = 0
    heatmaps = 0
    for source, doc in docs:
        if not isinstance(doc, dict) or not isinstance(doc.get("rows"), list):
            raise UserFacingError(f"{source} has no rows[]; is it a bench RESULTS.json?")
        meta = doc.get("meta") or {}
        vram = _vram_mib(meta)
        generated = meta.get("generated_at")
        hm_domains = (meta.get("heatmap") or {}).get("domains") or {}
        seen_pairs = set()
        for row in doc["rows"]:
            if not isinstance(row, dict):
                continue
            obs = observation_from_row(row, vram_mib=vram, generated_at=generated, source=str(source))
            if obs is None:
                skipped += 1
                continue
            old = store["observations"].get(obs["id"])
            if old is None:
                added += 1
            else:
                # The same row cached into a later RESULTS.json keeps its first run's label.
                obs["source"] = old.get("source", obs["source"])
                obs["generated_at"] = old.get("generated_at", obs["generated_at"])
                updated += 1
            store["observations"][obs["id"]] = obs
            model = obs["model"]
            info = store["models"].setdefault(model, {"family": obs["family"]})
            if counts.get(model):
                info["n_experts_total"] = counts[model]
            pair = (model, obs["domain"])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            feats = heatmap_features(_heatmap_entry_for(hm_domains, model, obs["domain"], counts))
            if feats is None:
                continue
            key = f"{model}|{obs['domain']}"
            prev = store["heatmaps"].get(key)
            if prev is None or str(prev.get("generated_at") or "") <= str(generated or ""):
                store["heatmaps"][key] = dict(feats, generated_at=generated, source=str(source))
                heatmaps += 1
    return {"added": added, "updated": updated, "skipped_rows": skipped, "heatmaps": heatmaps}


def expand_paths(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            out.extend(sorted(Path(p) for p in glob.glob(str(path / "**" / "RESULTS.json"), recursive=True)))
        elif any(ch in raw for ch in "*?["):
            out.extend(sorted(Path(p) for p in glob.glob(raw, recursive=True)))
        elif path.exists():
            out.append(path)
        else:
            raise UserFacingError(f"{raw} not found.")
    if not out:
        raise UserFacingError("no RESULTS.json files found.")
    return out


def ingest_paths(store: dict, paths: Iterable[str]) -> dict:
    docs = []
    for path in expand_paths(paths):
        try:
            docs.append((str(path), json.loads(path.read_text(encoding="utf-8-sig"))))
        except (OSError, ValueError) as exc:
            raise UserFacingError(f"cannot read {path}: {exc}") from exc
    summary = ingest_documents(store, docs)
    summary["files"] = len(docs)
    return summary


# ---------------------------------------------------------------- aggregate


def _sorted_recent(observations: list[dict]) -> list[dict]:
    return sorted(observations, key=lambda o: (str(o.get("generated_at") or ""), o.get("id", "")), reverse=True)


def mode_stats(observations: list[dict], rules: dict | None = None) -> dict | None:
    """Recent medians and stability for one mode's observations."""
    r = dict(DEFAULT_RULES, **(rules or {}))
    if not observations:
        return None
    recent = _sorted_recent(observations)
    perf = [o for o in recent if o.get("clean_attempts")][: int(r["performance_window"])]
    window = recent[: int(r["stability_window"])]
    clean = sum(int(o.get("clean_attempts") or 0) for o in window)
    failed = sum(int(o.get("failed_attempts") or 0) for o in window)
    retried = sum(int(o.get("retry_count") or 0) for o in window)
    denominator = clean + failed + r["retry_weight"] * retried
    return {
        "runs": len(recent),
        "clean_attempts": clean,
        "failed_attempts": failed,
        "retries": retried,
        "stability": (clean / denominator) if denominator > 0 else None,
        "unavailable": all(o.get("unavailable") for o in recent),
        "status": recent[0].get("status"),
        "prompt_tok_s": _median(o.get("prompt_tok_s") for o in perf),
        "decode_tok_s": _median(o.get("decode_tok_s") for o in perf),
        "load_s": _median(o.get("load_s") for o in perf),
        "wall_s": _median(o.get("wall_s") for o in perf),
        "vram_peak_mib": _median(o.get("vram_peak_mib") for o in perf),
        "watts_avg": _mean(o.get("watts_avg") for o in perf),
        "host_fallback": any(o.get("host_fallback") for o in perf),
        "retry_reasons": sorted({x for o in window for x in (o.get("retry_reasons") or [])}),
    }


def workload_seconds(stats: dict, workload: dict) -> float | None:
    """Seconds for one unit of the workload. None when a needed speed is missing."""
    if workload.get("prompt_tokens") is None:
        return _num(stats.get("wall_s"))
    pp = _num(stats.get("prompt_tok_s"))
    tg = _num(stats.get("decode_tok_s"))
    if not pp or not tg:
        return None
    seconds = float(workload["prompt_tokens"]) / pp + float(workload["gen_tokens"]) / tg
    loads = float(workload.get("loads") or 0.0)
    if loads:
        load = _num(stats.get("load_s"))
        if load is None:
            return None
        seconds += loads * load
    return seconds


def resolve_workload(name: str | None, *, prompt_tokens=None, gen_tokens=None, loads=None) -> tuple[str, dict]:
    label = name or "interactive"
    if label not in WORKLOADS:
        raise UserFacingError(f"workload must be one of {', '.join(WORKLOADS)}. Got {label!r}.")
    spec = dict(WORKLOADS[label])
    if prompt_tokens is not None or gen_tokens is not None or loads is not None:
        base = spec if spec.get("prompt_tokens") is not None else WORKLOADS["interactive"]
        spec = {
            "prompt_tokens": prompt_tokens if prompt_tokens is not None else base["prompt_tokens"],
            "gen_tokens": gen_tokens if gen_tokens is not None else base["gen_tokens"],
            "loads": loads if loads is not None else spec.get("loads", 0.0),
            "description": "custom token mix",
        }
        label = f"{label}+custom"
    return label, spec


# ---------------------------------------------------------------- decide


def _select(store: dict, model: str, domain: str | None, vram: int | None) -> list[dict]:
    out = []
    for obs in store["observations"].values():
        if obs.get("model") != model:
            continue
        if domain is not None and obs.get("domain") != domain:
            continue
        if vram is not None and obs.get("vram_mib") != vram:
            continue
        out.append(obs)
    return out


def resolve_model(store: dict, query: str) -> str:
    names = sorted({o["model"] for o in store["observations"].values()} | {k.split("|", 1)[0] for k in store["heatmaps"]})
    wanted = model_key(query)
    exact = [n for n in names if n.lower() == wanted.lower()]
    if exact:
        return exact[0]
    hits = [n for n in names if wanted.lower() in n.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        return wanted
    raise UserFacingError(f"--model {query!r} matches {', '.join(hits)}. Pass more of the name.")


def resolve_vram(store: dict, model: str, vram: int | None) -> tuple[int | None, str | None]:
    seen: dict[int, int] = {}
    for obs in store["observations"].values():
        if obs.get("model") == model and obs.get("vram_mib"):
            seen[int(obs["vram_mib"])] = seen.get(int(obs["vram_mib"]), 0) + 1
    if not seen:
        return vram, None
    if vram is None:
        best = max(seen, key=lambda v: (seen[v], v))
        return best, None if len(seen) == 1 else f"VRAM not given; using {best} MiB, the most-measured size."
    if vram in seen:
        return vram, None
    nearest = min(seen, key=lambda v: (abs(v - vram), -v))
    return nearest, f"No runs at {vram} MiB; using the nearest measured size, {nearest} MiB."


def _fmt_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}x"


def _score_modes(by_mode: dict[str, dict], spec: dict, rules: dict) -> tuple[str | None, dict]:
    reference = None
    for mode in REFERENCE_ORDER:
        stats = by_mode.get(mode)
        if stats and stats["clean_attempts"] and workload_seconds(stats, spec):
            reference = mode
            break
    if reference is None:
        return None, {}
    ref = by_mode[reference]
    ref_time = workload_seconds(ref, spec)
    out: dict[str, dict] = {}
    for mode in MODES:
        stats = by_mode.get(mode)
        if not stats:
            continue
        cand: dict[str, Any] = {
            "runs": stats["runs"],
            "clean_attempts": stats["clean_attempts"],
            "failed_attempts": stats["failed_attempts"],
            "retries": stats["retries"],
            "stability": _round(stats["stability"]),
            "host_fallback": stats["host_fallback"],
            "prompt_tok_s": _round(stats["prompt_tok_s"], 2),
            "decode_tok_s": _round(stats["decode_tok_s"], 2),
            "load_s": _round(stats["load_s"], 2),
            "wall_s": _round(stats["wall_s"], 2),
            "up_speed": None,
            "down_speed": None,
            "speedup": None,
            "score": None,
            "enabled": False,
            "reasons": [],
        }
        out[mode] = cand
        reasons = cand["reasons"]
        if stats["unavailable"]:
            reasons.append(f"not available here ({stats['status']}).")
            continue
        seconds = workload_seconds(stats, spec)
        if not stats["clean_attempts"] or not seconds:
            reasons.append(f"no clean run yet ({stats['failed_attempts']} failed attempt(s)).")
            continue
        if stats["prompt_tok_s"] and ref["prompt_tok_s"]:
            cand["up_speed"] = _round(stats["prompt_tok_s"] / ref["prompt_tok_s"])
        if stats["decode_tok_s"] and ref["decode_tok_s"]:
            cand["down_speed"] = _round(stats["decode_tok_s"] / ref["decode_tok_s"])
        speedup = ref_time / seconds
        score = speedup
        cand["speedup"] = _round(speedup)
        if stats["host_fallback"]:
            score *= rules["fallback_penalty"]
            reasons.append(f"host fallback seen in a clean run; score x{rules['fallback_penalty']:.2f}.")
        cand["score"] = _round(score)
        if mode == reference:
            cand["enabled"] = True
            reasons.append("reference mode.")
            continue
        stability = stats["stability"]
        if stability is not None and stability < rules["min_stability"]:
            detail = f"{stats['clean_attempts']} clean / {stats['failed_attempts']} failed"
            if stats["retries"]:
                detail += f" / {stats['retries']} retried"
            reasons.append(
                f"OFF: unstable ({stability:.0%} clean over the last {int(rules['stability_window'])} runs; {detail}). "
                "Re-run it to confirm."
            )
            continue
        down = cand["down_speed"]
        decode_slow = down is not None and down < 1.0 - rules["decode_tolerance"]
        needed = 1.0 + (rules["decode_slow_min_gain"] if decode_slow else rules["min_gain"])
        speeds = f"up-speed {_fmt_ratio(cand['up_speed'])}, down-speed {_fmt_ratio(down)}, workload {_fmt_ratio(speedup)}"
        if score >= needed:
            cand["enabled"] = True
            if decode_slow:
                reasons.append(f"ON: {speeds}. Decode is slower, but the prompt gain more than pays for it (needs >= {needed:.2f}x).")
            else:
                reasons.append(f"ON: {speeds} (needs >= {needed:.2f}x).")
        elif decode_slow:
            reasons.append(
                f"OFF: decode is {1 - down:.0%} slower and the prompt gain does not make up for it ({speeds}; needs >= {needed:.2f}x)."
            )
        else:
            reasons.append(f"OFF: not enough gain ({speeds}; needs >= {needed:.2f}x).")
    return reference, out


def _confidence(clean: int) -> str:
    if clean >= 4:
        return "high"
    if clean >= 2:
        return "medium"
    return "low"


def _prior_decision(features: dict | None, spec: dict) -> tuple[str, list[str], str]:
    klass = routing_class(features)
    oneshot = spec.get("prompt_tokens") is None
    prompt_heavy = not oneshot and float(spec["prompt_tokens"]) >= float(spec["gen_tokens"])
    if klass == "unknown":
        return (
            "baseline-moe",
            ["No runs and no routing heatmap. Tuning stays OFF. Run bench.ps1 with heatmap capture to learn."],
            "none",
        )
    desc = "Gini {g:.2f}, top-20% share {t}, skewed layers {s}".format(
        g=features["gini"],
        t="n/a" if features.get("top20_share") is None else f"{features['top20_share']:.2f}",
        s="n/a" if features.get("skewed_layer_ratio") is None else f"{features['skewed_layer_ratio']:.0%}",
    )
    if klass == "flat":
        return (
            "baseline-moe",
            [f"Flat routing ({desc}). Hot experts are not concentrated, so tuning stays OFF (OLMoE: tuned within 1% of baseline-moe)."],
            "low",
        )
    if klass == "skewed":
        if prompt_heavy:
            return (
                "repacked",
                [
                    f"Skewed routing ({desc}). Repacking ON: the hot experts fit in VRAM. "
                    "Qwen3-30B and Qwen4-35B repacked ran 1.87-1.94x prompt speed with decode within 1-6%."
                ],
                "low",
            )
        if oneshot:
            return (
                "tuned",
                [f"Skewed routing ({desc}). One-shot runs pay repacked's 3-4.6x load time, so tuned (-ot placement, no repack) is ON instead."],
                "low",
            )
        return (
            "baseline-moe",
            [f"Skewed routing ({desc}), but this workload is decode-heavy and tuned/repacked decode ran 1-6% slower. Tuning stays OFF."],
            "low",
        )
    if prompt_heavy:
        return "tuned", [f"Mixed routing ({desc}). Tuned placement ON as the low-risk option; repacking needs measured data first."], "low"
    return "baseline-moe", [f"Mixed routing ({desc}). Tuning stays OFF for this workload until it is measured."], "low"


def _pooled_stats(others: list[dict], rules: dict) -> dict[str, dict]:
    pooled: dict[str, dict] = {}
    for mode in MODES:
        per_domain: dict[str, list[dict]] = {}
        for obs in others:
            if obs["mode"] == mode:
                per_domain.setdefault(obs["domain"], []).append(obs)
        stats = [s for s in (mode_stats(v, rules) for v in per_domain.values()) if s]
        if not stats:
            continue
        merged: dict[str, Any] = {
            "runs": sum(s["runs"] for s in stats),
            "clean_attempts": sum(s["clean_attempts"] for s in stats),
            "failed_attempts": sum(s["failed_attempts"] for s in stats),
            "retries": sum(s["retries"] for s in stats),
            "unavailable": all(s["unavailable"] for s in stats),
            "status": stats[0]["status"],
            "host_fallback": any(s["host_fallback"] for s in stats),
        }
        den = merged["clean_attempts"] + merged["failed_attempts"] + rules["retry_weight"] * merged["retries"]
        merged["stability"] = merged["clean_attempts"] / den if den else None
        for key in ("prompt_tok_s", "decode_tok_s", "load_s", "wall_s", "vram_peak_mib", "watts_avg"):
            merged[key] = _median(s.get(key) for s in stats)
        pooled[mode] = merged
    return pooled


def recommend(
    store: dict,
    model: str,
    domain: str,
    *,
    vram_mib: int | None = None,
    workload: str = "interactive",
    features: dict | None = None,
    rules: dict | None = None,
    prompt_tokens: int | None = None,
    gen_tokens: int | None = None,
    loads: float | None = None,
) -> dict:
    """Decide tuning ON/OFF and the mode for one (model, domain, VRAM, workload)."""
    r = dict(DEFAULT_RULES, **(rules or {}))
    name = resolve_model(store, model)
    vram, vram_note = resolve_vram(store, name, vram_mib)
    workload_name, spec = resolve_workload(workload, prompt_tokens=prompt_tokens, gen_tokens=gen_tokens, loads=loads)
    stored = store["heatmaps"].get(f"{name}|{domain}")
    feats = dict(stored) if stored else None
    if features:
        feats = dict(feats or {}, **{k: v for k, v in features.items() if v is not None})
    decision: dict[str, Any] = {
        "model": name,
        "domain": domain,
        "vram_mib": vram,
        "workload": workload_name,
        "workload_tokens": {k: spec.get(k) for k in ("prompt_tokens", "gen_tokens", "loads")},
        "heatmap": {k: feats.get(k) for k in ("gini", "top20_share", "skewed_layer_ratio")} if feats else None,
        "routing": routing_class(feats),
        "notes": [vram_note] if vram_note else [],
    }
    exact = _select(store, name, domain, vram)
    by_mode = {m: s for m, s in ((m, mode_stats([o for o in exact if o["mode"] == m], r)) for m in MODES) if s}
    reference, candidates = _score_modes(by_mode, spec, r) if by_mode else (None, {})
    source = "observed"
    if reference is None:
        others = [o for o in _select(store, name, None, vram) if o["domain"] != domain]
        if others:
            reference, candidates = _score_modes(_pooled_stats(others, r), spec, r)
            if reference is not None:
                source = "transfer"
                domains = sorted({o["domain"] for o in others})
                decision["notes"].append(
                    f"No runs for {domain} yet; pooled {len(domains)} other domain(s) of this model at this VRAM: {', '.join(domains)}."
                )
    if reference is None:
        mode, reasons, confidence = _prior_decision(feats, spec)
        decision.update(
            {
                "source": "heatmap_prior" if feats else "default",
                "reference_mode": "baseline-moe",
                "recommended_mode": mode,
                "should_tune": mode in TUNING_MODES,
                "tuning": "ON" if mode in TUNING_MODES else "OFF",
                "confidence": confidence,
                "candidates": {},
                "reasons": reasons,
            }
        )
        return decision
    enabled = {m: c for m, c in candidates.items() if c["enabled"] and c["score"] is not None}
    best = max(enabled, key=lambda m: (enabled[m]["score"], m == reference))
    best_c = candidates[best]
    reasons = []
    if best == reference:
        reasons.append(f"{reference} is the reference and no other mode beat it cleanly for {workload_name}.")
    else:
        reasons.append(
            f"{best} wins for {workload_name}: {_fmt_ratio(best_c['speedup'])} vs {reference} "
            f"(up-speed {_fmt_ratio(best_c['up_speed'])}, down-speed {_fmt_ratio(best_c['down_speed'])})."
        )
    for mode in ("stock", "tuned", "repacked", "repacked-draft"):
        if mode in candidates and mode not in (best, reference):
            text = " ".join(candidates[mode]["reasons"]) or "measured."
            reasons.append(f"{mode}: {text}")
    for note in best_c["reasons"]:
        if not note.startswith(("ON:", "reference mode")):
            reasons.append(f"{best}: {note}")
    clean = min(best_c["clean_attempts"], candidates[reference]["clean_attempts"])
    confidence = "low" if source == "transfer" else _confidence(clean)
    decision.update(
        {
            "source": source,
            "reference_mode": reference,
            "recommended_mode": best,
            "should_tune": best in TUNING_MODES,
            "tuning": "ON" if best in TUNING_MODES else "OFF",
            "confidence": confidence,
            "candidates": candidates,
            "reasons": reasons,
        }
    )
    return decision


def all_keys(store: dict, model: str | None = None) -> list[tuple[str, str, int | None]]:
    keys = set()
    for obs in store["observations"].values():
        keys.add((obs["model"], obs["domain"], obs.get("vram_mib")))
    measured_pairs = {(m, d) for m, d, _ in keys}
    for key in store["heatmaps"]:
        m, d = key.split("|", 1)
        if (m, d) not in measured_pairs:
            keys.add((m, d, None))
    if model:
        name = resolve_model(store, model)
        keys = {k for k in keys if k[0] == name}
    return sorted(keys, key=lambda k: (k[0], k[1], k[2] or 0))


def status(store: dict, *, workload: str = "interactive", model: str | None = None, rules: dict | None = None) -> list[dict]:
    return [recommend(store, m, d, vram_mib=v, workload=workload, rules=rules) for m, d, v in all_keys(store, model)]


# ---------------------------------------------------------------- text


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def format_decision(decision: dict) -> str:
    lines = [
        f"model     {decision['model']}",
        f"domain    {decision['domain']}",
        "VRAM      " + (f"{decision['vram_mib']} MiB" if decision["vram_mib"] else "any"),
        f"workload  {decision['workload']}",
        "tuning    {t}  ->  {m}  (vs {ref}; {src}, confidence {c})".format(
            t=decision["tuning"],
            m=decision["recommended_mode"],
            ref=decision["reference_mode"],
            src=decision["source"],
            c=decision["confidence"],
        ),
    ]
    hm = decision.get("heatmap")
    if hm:
        lines.append(
            "routing   {r}: Gini {g}, top-20% share {t}, skewed layers {s}".format(
                r=decision["routing"],
                g=_cell(hm.get("gini")),
                t=_cell(hm.get("top20_share")),
                s="n/a" if hm.get("skewed_layer_ratio") is None else f"{hm['skewed_layer_ratio']:.0%}",
            )
        )
    for note in decision.get("notes") or []:
        lines.append(f"note      {note}")
    lines.append("why")
    lines += [f"  - {r}" for r in decision["reasons"]]
    if decision.get("candidates"):
        lines.append("")
        lines.append("  mode            prompt tok/s  decode tok/s  load s  up-speed  down-speed  workload  score  stable  on")
        for mode, c in decision["candidates"].items():
            lines.append(
                "  {m:<15} {pp:>12}  {tg:>12}  {ld:>6}  {up:>8}  {dn:>10}  {sp:>8}  {sc:>5}  {st:>6}  {on}".format(
                    m=mode,
                    pp=_cell(c["prompt_tok_s"]),
                    tg=_cell(c["decode_tok_s"]),
                    ld=_cell(c["load_s"]),
                    up=_cell(c["up_speed"]),
                    dn=_cell(c["down_speed"]),
                    sp=_cell(c["speedup"]),
                    sc=_cell(c["score"]),
                    st="-" if c["stability"] is None else f"{c['stability']:.0%}",
                    on="yes" if c["enabled"] else "no",
                )
            )
    return "\n".join(lines)


def _candidate_cell(decision: dict) -> str:
    """Highest-scoring tuning mode, on or off, so an OFF row still shows what was tried."""
    cands = {m: c for m, c in (decision.get("candidates") or {}).items() if m in TUNING_MODES and c.get("score") is not None}
    if not cands:
        tried = [m for m in (decision.get("candidates") or {}) if m in TUNING_MODES]
        return ", ".join(f"{m} (no clean run)" for m in tried) or "-"
    mode = max(cands, key=lambda m: cands[m]["score"])
    c = cands[mode]
    state = "on" if c["enabled"] else ("unstable" if any("unstable" in r for r in c["reasons"]) else "off")
    return f"{mode} {_fmt_ratio(c['speedup'])} {state}"


def format_table(decisions: list[dict]) -> str:
    header = (
        "| model | domain | VRAM MiB | workload | tuning | mode | up-speed | down-speed | speedup "
        "| best tuning candidate | source | confidence |"
    )
    lines = [header, "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
    for d in decisions:
        c = (d.get("candidates") or {}).get(d["recommended_mode"]) or {}
        lines.append(
            "| {m} | {dom} | {v} | {w} | {t} | {mode} | {up} | {dn} | {sp} | {cand} | {src} | {conf} |".format(
                m=d["model"],
                dom=d["domain"],
                v=d["vram_mib"] or "-",
                w=d["workload"],
                t=d["tuning"],
                mode=d["recommended_mode"],
                up=_fmt_ratio(c.get("up_speed")) if c else "-",
                dn=_fmt_ratio(c.get("down_speed")) if c else "-",
                sp=_fmt_ratio(c.get("speedup")) if c else "-",
                cand=_candidate_cell(d),
                src=d["source"],
                conf=d["confidence"],
            )
        )
    on = sum(1 for d in decisions if d["should_tune"])
    lines.append("")
    lines.append(f"{on} of {len(decisions)} (model, domain, VRAM) keys have tuning ON.")
    return "\n".join(lines)
