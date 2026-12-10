[... earlier output omitted: 1192 lines, 39326 characters dropped from the start ...]
    return seen


def domain_results(rows: list[dict], domains: list[str]) -> dict[str, list[dict]]:
    """Compact per-domain measurements. Full argv stays on ``rows``."""
    grouped: dict[str, list[dict]] = {name: [] for name in domains}
    for row in rows:
        name = str(row.get("prompt_name") or "unknown")
        grouped.setdefault(name, [])
        grouped[name].append({key: row.get(key) for key in _DOMAIN_ROW_FIELDS})
    return grouped


def model_name_from_plan_path(path: str | Path) -> str:
    name = Path(path).name
    if name.startswith("plan-") and name.endswith(".json"):
        return name[len("plan-") : -len(".json")]
    return Path(path).stem


def expert_footprint_bytes(plan: dict) -> int | None:
    """One expert's bytes from a plan's model block. None when the plan has no size."""
    model = plan.get("model") or {}
    try:
        total = int(model.get("expert_bytes") or 0)
        count = int(model.get("n_expert") or 0)
    except (TypeError, ValueError):
        return None
    if total <= 0 or count <= 0:
        return None
    return total // count


def domain_from_trace_filename(filename: str) -> str | None:
    stem = Path(filename).stem
    folded = stem.lower()
    for prefix in _TRACE_PREFIXES:
        if folded.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    if _DOMAIN_NAME.fullmatch(stem):
        return stem.lower()
    return None


def discover_router_traces(trace_dir: str | Path | None) -> dict[str, list[Path]]:
    """Router traces next to a bench, keyed by domain.

    ``results/traces/<domain>.jsonl`` and ``results/trace-<domain>.*`` count.
    Bench logs (``log-*.txt``) and ``plan-*.json`` do not.
    """
    if not trace_dir:
        return {}
    root = Path(trace_dir)
    if not root.is_dir():
        return {}
    grouped: dict[str, list[Path]] = {}

    def take(path: Path) -> None:
        domain = domain_from_trace_filename(path.name)
        if domain is None:
            return
        grouped.setdefault(domain, []).append(path)

    nested = root / "traces"
    if nested.is_dir():
        for path in sorted(nested.iterdir()):
            if path.is_file() and path.suffix.lower() in _NESTED_TRACE_SUFFIXES:
                take(path)
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        folded = path.name.lower()
        if folded.startswith(_TRACE_PREFIXES) or path.suffix.lower() == ".mct1":
            take(path)
    return grouped


def _is_mct1(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"MCT1"
    except OSError:
        return False


def _mct1_jsonl(paths: Iterable[Path]) -> str:
    lines: list[str] = []
    for path in paths:
        trace = read_trace(path)
        for record in trace.get("records") or []:
            layer = int(record["layer"])
            for expert in record.get("ids") or []:
                lines.append(json.dumps({"layer": layer, "expert": int(expert)}))
    if not lines:
        raise HeatmapError("MCT1 trace has no expert ids")
    return "\n".join(lines) + "\n"


def heatmap_from_trace_files(paths: list[Path], domain: str) -> tuple[dict[str, float], dict]:
    """Build one domain map from router text or an MCT1 file. Scores are shares of that file."""
    mct1 = [path for path in paths if _is_mct1(path)]
    other = [path for path in paths if path not in mct1]
    with tempfile.TemporaryDirectory(prefix="tierwise-mct1-") as tmp:
        build_paths = list(other)
        if mct1:
            dest = Path(tmp) / f"{domain}.jsonl"
            dest.write_text(_mct1_jsonl(mct1), encoding="utf-8")
            build_paths.append(dest)
        if not build_paths:
            raise HeatmapError(f"no router trace for domain {domain}")
        built, stats = build_heatmap(build_paths, domain)
    return built[domain], stats


def compact_placement(placement: dict, plan: dict) -> dict:
    tiers = []
    for tier in placement.get("tiers") or []:
        tiers.append(
            {
                "level": tier.get("level"),
                "name": tier.get("name"),
                "kind": tier.get("kind"),
                "expert_count": len(tier.get("experts") or []),
                "activation_pct": tier.get("activation_pct"),
                "cumulative_activation_pct": tier.get("cumulative_activation_pct"),
                "used_bytes": tier.get("used_bytes"),
                "capacity_bytes": tier.get("capacity_bytes"),
            }
        )
    overflow = placement.get("overflow") or []
    model = plan.get("_model_name") or (plan.get("model") or {}).get("source")
    return {
        "model": model,
        "expert_bytes": placement.get("expert_bytes"),
        "estimate": True,
        "tiers": tiers,
        "overflow_count": len(overflow),
        "unplaced_activation_pct": placement.get("unplaced_activation_pct"),
    }


def summarize_captured_heatmap(
    heatmap: dict,
    *,
    domains: list[str],
    hardware: dict | None,
    plans: list[dict],
    stats: dict[str, dict] | None = None,
) -> dict:
    """Top experts plus tier counts. Expert id lists stay in the heatmap file."""
    stats = stats or {}
    tiers = None
    placement_error = None
    if hardware and plans:
        try:
            tiers = tiers_from_hardware(hardware)
        except HeatmapError as exc:
            placement_error = str(exc)
    out: dict[str, dict] = {}
    for name, experts in heatmap.items():
        top = [{"id": key, "score": score} for key, score in list(experts.items())[:_TOP_EXPERTS]]
        activation = domain_activation_summary(experts)
        entry: dict = {
            "expert_count": len(experts),
            "top_experts": top,
            "hottest": activation["hottest"],
            "top_layers": activation["top_layers"],
            "concentration": {
                "gini": activation["gini"],
                "top_share": activation["top_share"],
                "top_fraction": activation["top_fraction"],
                "layers_observed": activation["layers_observed"],
                "flat_keys": activation["flat_keys"],
                "skewed_layers": activation["skewed_layers"],
                "spread_layers": activation["spread_layers"],
                "empty_layers": activation["empty_layers"],
            },
        }
        info = stats.get(name) or {}
        if info:
            entry["records"] = info.get("records")
            entry["skipped_lines"] = info.get("skipped_lines")
        if placement_error:
            entry["placement_error"] = placement_error
        elif tiers is not None:
            placements = []
            placement_errors: list[str] = []
            for plan in plans:
                footprint = expert_footprint_bytes(plan)
                if not footprint:
                    continue
                try:
                    placed = place_experts(heatmap, name, tiers, expert_bytes=footprint)
                except HeatmapError as exc:
                    placement_errors.append(str(exc))
                    continue
                placements.append(compact_placement(placed, plan))
            if placements:
                entry["placements"] = placements
            elif placement_errors:
                entry["placement_error"] = placement_errors[0]
        out[name] = entry
    missing = [name for name in domains if name not in out]
    return {"status": "captured", "domains": out, "missing_domains": missing}


def heatmap_capture_plan(
    *,
    runner: str,
    model: str,
    prompt_file: str,
    domain: str,
    help_text: str,
    capture_root: str | Path,
    imatrix_exe: str = "",
    imatrix_help: str = "",
    nbytes: int = 0,
    force: bool = False,
) -> dict:
    """Argv for one lightweight per-domain capture. This is not a timed run.

    ``tierwise-llama-b13104-win-cuda-x64.zip`` packages ``llama-completion.exe``,
    ``llama-cli.exe``, and ``llama-server.exe``. It does not package
    ``llama-imatrix.exe``. When that executable is present anyway, it is the
    first attempt: ``--output-format gguf`` writes ``.counts`` for every expert.
    Otherwise ``LLAMA_MOE_CACHE_TRACE`` on the runner writes an MCT1 file.
    The cache only traces layers whose experts are host-resident, so expert
    tensors are pinned to CPU. ``--ubatch-size 32`` matches the cache
    ``max_batch``, which skips larger prompt batches.
    """
    if not _DOMAIN_NAME.fullmatch(domain):
        raise HeatmapError(f"domain {domain!r} is not a usable name")
    slug = model_slug(model)
    root = Path(capture_root)
    fragment = root / slug / f"{domain}.json"
    if fragment.is_file() and not force:
        try:
            loaded = load_heatmap(fragment)
        except HeatmapError:
            loaded = {}
        if domain in loaded:
            return {
                "skip": True,
                "attempts": [],
                "reason": "already captured",
                "domain": domain,
                "model": str(model),
                "bytes": int(nbytes),
                "fragment": str(fragment),
            }
    attempts: list[dict] = []
    imatrix_path = Path(imatrix_exe) if imatrix_exe else None
    if imatrix_path is not None and imatrix_path.is_file():
        output = root / slug / f"{domain}.imatrix.gguf"
        argv = imatrix_command(str(imatrix_path), model, prompt_file, str(output))
        if "--chunks" in (imatrix_help or ""):
            argv += ["--chunks", "4"]
        if imatrix_help:
            argv, _dropped = filter_argv_for_binary(argv, imatrix_help)
        attempts.append(
            {
                "method": "imatrix",
                "argv": argv,
                "env": {},
                "output": str(output),
                "note": (
                    "llama-imatrix --output-format gguf --no-ppl writes per-layer "
                    ".counts tensors for every expert."
                ),
            }
        )
    help_body = help_text or ""
    if "--moe-cache-mib" in help_body:
        output = root / slug / f"{domain}.mct1"
        argv = [
            runner,
            "-m",
            model,
            "-ngl",
            "99",
            "--fit",
            "off",
            "-c",
            str(HEATMAP_CTX),
            "-n",
            str(HEATMAP_N_PREDICT),
            "-f",
            prompt_file,
            "--moe-cache-mib",
            str(HEATMAP_CACHE_MIB),
            "-ot",
            _EXPERT_CPU_OT,
        ]
        if "--ubatch-size" in help_body:
            argv += ["--ubatch-size", str(HEATMAP_UBATCH)]
        elif re.search(r"(?:^|\s)-ub(?:\s|,|$)", help_body):
            argv += ["-ub", str(HEATMAP_UBATCH)]
        for flag in noninteractive_flags(help_body):
            if flag not in argv:
                argv.append(flag)
        argv, _dropped = filter_argv_for_binary(argv, help_body)
        attempts.append(
            {
                "method": "mct1",
                "argv": argv,
                "env": {HEATMAP_TRACE_ENV: str(output)},
                "output": str(output),
                "note": (
                    "LLAMA_MOE_CACHE_TRACE is the MCT1 writer in llama-moe-cache.cpp "
                    "on the shipped llama-completion.exe. "
                    "tierwise-llama-b13104-win-cuda-x64.zip does not include llama-imatrix.exe. "
                    "Expert tensors are pinned to CPU with -ot so the cache can see every expert layer. "
                    "ubatch 32 matches the cache max_batch so prompt tokens are recorded. "
                    "This pass is not a timed benchmark row."
                ),
            }
        )
    reason = ""
    if not attempts:
        reason = (
            "No llama-imatrix.exe and this binary's --help does not list --moe-cache-mib, "
            "so a routing heatmap cannot be captured."
        )
    return {
        "skip": False,
        "attempts": attempts,
        "reason": reason,
        "domain": domain,
        "model": str(model),
        "bytes": int(nbytes),
        "fragment": str(fragment),
    }


def _heatmap_absent(domains: list[str], *, patched: bool) -> dict:
    if patched:
        return {"status": "not_captured", "domains": list(domains)}
    return {"status": "not_captured_on_unpatched_binary", "domains": list(domains)}


def build_heatmap_field(
    *,
    domains: list[str],
    heatmap_path: str | None = None,
    trace_dir: str | None = None,
    hardware: dict | None = None,
    plans: list[dict] | None = None,
    help_text: str = "",
    list_devices: str = "",
) -> dict:
    """Per-domain heatmap summary, or an explicit not-captured marker.

    An explicit heatmap file wins. Otherwise router traces under ``trace_dir``
    are aggregated with ``heatmap.build_heatmap``. With neither, a patched
    binary (``pci=`` or ``--moe-cache-seed``) is ``not_captured``. The
    unpatched status is only for a binary that does not advertise the series.
    """
    plans = list(plans or [])
    if heatmap_path:
        loaded = load_heatmap(heatmap_path)
        summary = summarize_captured_heatmap(
            loaded, domains=domains, hardware=hardware, plans=plans
        )
        summary["source"] = "heatmap"
        summary["path"] = str(heatmap_path)
        return summary
    found = discover_router_traces(trace_dir)
    if not found:
        return _heatmap_absent(
            domains, patched=binary_advertises_patches(help_text, list_devices)
        )
    loaded: dict[str, dict[str, float]] = {}
    errors: dict[str, str] = {}
    stats: dict[str, dict] = {}
    for domain, paths in found.items():
        try:
            experts, info = heatmap_from_trace_files(paths, domain)
        except (HeatmapError, TraceError, OSError, ValueError) as exc:
            errors[domain] = str(exc)
            continue
        loaded[domain] = experts
        stats[domain] = info
    if not loaded:
        return {
            "status": "captured",
            "source": "router_trace",
            "domains": {name: {"error": message} for name, message in errors.items()},
            "missing_domains": [name for name in domains if name not in errors],
        }
    summary = summarize_captured_heatmap(
        loaded, domains=domains, hardware=hardware, plans=plans, stats=stats
    )
    for name, message in errors.items():
        summary["domains"][name] = {"error": message}
    summary["source"] = "router_trace"
    return summary


def _heatmap_markdown(heatmap: dict | None) -> str | None:
    if not heatmap:
        return None
    status = heatmap.get("status")
    if status == "not_captured_on_unpatched_binary":
        return "Heatmap: not captured on this binary. See RESULTS.json meta.heatmap."
    if status == "not_captured":
        return (
            "Heatmap: not captured. This binary can record MoE routing, "
            "but this run has no heatmap file. See RESULTS.json meta.heatmap."
        )
    if status != "captured":
        return None
    domains = heatmap.get("domains")
    count = len(domains) if isinstance(domains, dict) else 0
    noun = "domain" if count == 1 else "domains"
    return (
        f"Heatmap: captured for {count} {noun}. "
        "Tier placement is in RESULTS.json meta.heatmap."
    )


def _heatmap_section(heatmap: dict | None) -> list[str]:
    """Concise per-domain layer and concentration table for RESULTS.md."""
    if not heatmap or heatmap.get("status") != "captured":
        return []
    domains = heatmap.get("domains")
    if not isinstance(domains, dict) or not domains:
        return []
    lines = [
        "## Expert heatmap",
        "",
        "Shares are activation mass within the domain, not tokens/s. "
        "Top layers sum per-layer expert shares. Gini near 1 is concentrated.",
        "",
        "AA category is the public Artificial Analysis capability taxonomy for that prompt. "
        "It is an upstream reference only, not a local quality score and not an AA measurement. "
        "custom means the prompt was loaded from a user folder and has no AA category.",
        "",
        "| domain | AA category | experts | layers | gini | top 20% | skewed | hottest | top layers |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for name, entry in domains.items():
        if not isinstance(entry, dict):
            continue
        category = domain_aa_category(str(name))
        if entry.get("error") and "expert_count" not in entry:
            detail = str(entry.get("error") or "").replace("|", "/")
            lines.append(f"| {name} | {category} |  |  |  |  |  | {detail} |  |")
            continue
        conc = entry.get("concentration") or {}
        hottest = entry.get("hottest") or {}
        if hottest.get("id") is None:
            hot = ""
        else:
            hot = f"{hottest.get('id')} {_cell(hottest.get('score'))}"
        layer_bits = []
        for item in entry.get("top_layers") or []:
            layer_bits.append(f"L{item.get('layer')} {_cell(item.get('score'))}%")
        if layer_bits:
            layers_cell = ", ".join(layer_bits)
        elif conc.get("flat_keys"):
            layers_cell = "flat keys"
        else:
            layers_cell = ""
        lines.append(
            "| {name} | {category} | {experts} | {layers} | {gini} | {share} | {skew} | {hot} | {top} |".format(
                name=name,
                category=category,
                experts=_cell(entry.get("expert_count")),
                layers=_cell(conc.get("layers_observed")),
                gini=_cell(conc.get("gini")),
                share=_cell(conc.get("top_share")),
                skew=_cell(conc.get("skewed_layers")),
                hot=hot,
                top=layers_cell,
            )
        )
    missing = heatmap.get("missing_domains") or []
    if missing:
        lines.append("")
        lines.append("Missing domains: " + ", ".join(str(name) for name in missing) + ".")
    lines.append("")
    return lines


def build_results(
    rows: list[dict],
    *,
    patches: dict,
    notes: list[str] | None = None,
    hardware: dict | None = None,
    runner: str = "",
    version_text: str = "",
    help_text: str = "",
    list_devices: str = "",
    repo_commit: str | None = None,
    domains: str | None = None,
    heatmap_path: str | None = None,
    trace_dir: str | None = None,
    plans: list[dict] | None = None,
    generated_at: str | None = None,
    telemetry: dict | None = None,
) -> tuple[str, dict]:
    """Markdown for a person, and the JSON document for an agent.

    The JSON keeps measurements that were already on ``rows``. It does not
    fill tokens/s. Heatmap scores are copied from a heatmap file or from the
    share of a router trace. Tier bytes are probed capacities or the plan's
    per-expert size, and ``estimate`` stays true.
    """
    rows = order_bench_rows(list(rows))
    domain_names = resolve_domain_names(domains, rows)
    heatmap = build_heatmap_field(
        domains=domain_names,
        heatmap_path=heatmap_path,
        trace_dir=trace_dir,
        hardware=hardware,
        plans=plans,
        help_text=help_text,
        list_devices=list_devices,
    )
    meta = {
        "generated_at": generated_at or utc_now(),
        "repo_commit": normalize_commit(repo_commit),
        "llama_runner": normalize_runner(runner),
        "llama_version": parse_llama_version(version_text),
        "patched_capabilities": patched_capabilities(help_text, list_devices, rows=rows),
        "hardware_fingerprint": (hardware or {}).get("fingerprint") if hardware else None,
        "ram_gib": ram_gib(hardware),
        "gpus": gpu_summary(hardware),
        "prompts": list(domain_names),
        "domain_catalog": public_suite_catalog(),
        "domain_catalog_note": DOMAIN_CATALOG_NOTE,
        "heatmap": heatmap,
        "telemetry": normalize_telemetry_meta(telemetry),
    }
    text = render_summary(rows, patches=patches, notes=notes, heatmap=heatmap)
    payload = {
        "meta": meta,
        "domains": domain_results(rows, domain_names),
        "rows": rows,
        "patches": patches,
    }
    return text, payload


def render_summary(
    rows: list[dict],
    *,
    patches: dict,
    notes: list[str] | None = None,
    heatmap: dict | None = None,
) -> str:
    lines = [
        "# Windows laptop bench (measured by llama-cli on this machine)",
        "",
        "Prompt and generation tokens/s below are parsed from the llama-cli log.",
        "load (s) is llama.cpp load time. compute (s) is llama.cpp total time "
        "(prompt eval plus generation). wall s is the process clock, including load.",
        "The cost-model column is expert-read microseconds per token from TierWiseAI.",
        "Those are different units. A smaller microsecond estimate is not a tok/s prediction.",
        "A repacked row notes the hot-coverage percent that fit with zero host fallback. "
        "A VRAM-budget pack notes that budget in MiB, then the percent when it was recorded.",
        "A repacked-draft row is that same hot/cold GGUF plus a VRAM-resident draft model. "
        "drafted, accepted, and acceptance_rate are copied from the llama-completion log when it prints them. "
        "GPU telemetry uses the same 1 Hz sample windows as repacked.",
        "Avg W, peak temperature, and tok/W are 1 Hz GPU telemetry over that row's sample windows. "
        "An em dash means the logger was off or that window had no reading.",
        "",
        patches.get("note", ""),
        "",
    ]
    heat_line = _heatmap_markdown(heatmap)
    if heat_line:
        lines.append(heat_line)
        lines.append("")
    lines.extend(_heatmap_section(heatmap))
    lines.append(
        "| model | prompt | mode | status | wall s | load (s) | compute (s) | prompt tok/s | gen tok/s | VRAM peak MiB | host-fallback log | expert µs estimate | Avg W | Peak °C | Tok/W |"
    )
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            "| {model} | {prompt_name} | {mode} | {status} | {wall} | {load_s} | {compute_s} | {prompt_tps} | {gen_tps} | {vram} | {fallback} | {estimate} | {avg_w} | {peak_c} | {tok_w} |".format(
                model=row.get("model", ""),
                prompt_name=row.get("prompt_name", ""),
                mode=_mode_label(row),
                status=row.get("status") or "",
                wall=_cell(row.get("wall_s")),
                load_s=_cell(row.get("load_s")),
                compute_s=_cell(row.get("compute_s")),
                prompt_tps=_cell(row.get("prompt_tokens_per_second")),
                gen_tps=_cell(row.get("gen_tokens_per_second")),
                vram=_cell(row.get("vram_peak_mib")),
                fallback="yes" if row.get("host_fallback_seen") else "no",
                estimate=_cell(row.get("expert_us_estimate")),
                avg_w=_efficiency_cell(row, "avg_power_w"),
                peak_c=_efficiency_cell(row, "peak_temp_c"),
                tok_w=_efficiency_cell(row, "tok_per_watt"),
            )
        )
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in notes]
    lines.append("")
    return "\n".join(lines)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _efficiency_value(row: dict, key: str):
    block = row.get("efficiency")
    if isinstance(block, dict) and block.get(key) is not None:
        return block.get(key)
    if key == "avg_power_w" and row.get("avg_watts") is not None:
        return row.get("avg_watts")
    if key == "joules_per_token" and row.get("j_per_token") is not None:
        return row.get("j_per_token")
    return row.get(key)


def _efficiency_cell(row: dict, key: str) -> str:
    """Avg W, peak temperature, and tok/W. A dash means the reading is absent."""
    value = _efficiency_value(row, key)
    if value is None or isinstance(value, bool):
        return "\u2014"
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    return str(value)


# Files in models\ that are never a base model for -m. A repacked output is
# repack-<model>-<domain>.gguf under results\, but a copy in models\ is skipped too.
_NOT_BASE_PREFIXES = ("repack-", "mmproj-", "mtp-", "dflash-", "eagle3-", "dspark-", "imatrix")
_NOT_BASE_MARKERS = (".cold", ".weight.cold", ".partial", ".tmp", ".part")


def _split_model_label(name: str) -> str:
    from tierwiseai.gguf_model import split_shard_name

    info = split_shard_name(name)
    if info is None:
        return name
    return f"{info['prefix']}.gguf"


def model_filter_patterns(spec) -> list[str]:
    """Comma- or space-separated wildcards. Empty means every model."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        parts: list[str] = []
        for item in spec:
            parts.extend(model_filter_patterns(item))
        return parts
    return [part.strip() for part in re.split(r"[,;]", str(spec)) if part.strip()]


def matches_model_filter(name: str, patterns: list[str]) -> bool:
    """Case-insensitive wildcard match on the file name or the split base name.

    A pattern with no wildcard matches as a substring, so ``Qwen4`` and
    ``*Qwen4*`` both select Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.
    """
    import fnmatch

    if not patterns:
        return True
    names = {name.lower(), _split_model_label(name).lower()}
    for pattern in patterns:
        pat = pattern.lower()
        if not any(ch in pat for ch in "*?["):
            pat = f"*{pat}*"
        if any(fnmatch.fnmatchcase(candidate, pat) for candidate in names):
            return True
    return False


def discover_models(
    models_dir: str | Path,
    *,
    model_filter=None,
    exclude: Iterable[str] = (),
) -> dict:
    """Base GGUFs in ``models_dir`` for bench.ps1, sorted by name.

    A numbered split counts once, through shard 1. Shards 2..N are skipped
    because llama.cpp opens them from shard 1. Repacked outputs, ``.cold``
    files, mmproj/MTP/DFlash sidecars, and ``exclude`` paths (the -DraftModel)
    are skipped with a reason. ``bytes`` is the sum of every present shard.
    """
    from tierwiseai.gguf_model import split_shard_name, split_shard_paths

    root = Path(models_dir)
    patterns = model_filter_patterns(model_filter)
    excluded = {re.split(r"[\\/]", str(item).strip())[-1].lower() for item in exclude if str(item).strip()}
    models: list[dict] = []
    skipped: list[dict] = []
    if not root.is_dir():
        return {"models_dir": str(root), "filter": patterns, "models": [], "skipped": [], "filtered_out": []}
    filtered_out: list[str] = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        name = path.name
        lower = name.lower()
        if not path.is_file() or not lower.endswith(".gguf"):
            continue
        info = split_shard_name(name)
        if info is not None and info["index"] > 1:
            skipped.append({"file": name, "reason": f"split shard {info['index']} of {info['count']}; loaded through shard 1"})
            continue
        if lower in excluded:
            skipped.append({"file": name, "reason": "draft model (-DraftModel)"})
            continue
        if lower.startswith(_NOT_BASE_PREFIXES) or any(marker in lower for marker in _NOT_BASE_MARKERS):
            skipped.append({"file": name, "reason": "not a base model (repacked output, sidecar, or partial file)"})
            continue
        if not matches_model_filter(name, patterns):
            filtered_out.append(name)
            continue
        shards = [path]
        missing: list[str] = []
        if info is not None and info["count"] > 1:
            shards = []
            for shard in split_shard_paths(path):
                if shard.is_file():
                    shards.append(shard)
                else:
                    missing.append(str(shard))
        total = sum(int(shard.stat().st_size) for shard in shards)
        models.append(
            {
                "path": str(path),
                "name": name,
                "label": _split_model_label(name),
                "bytes": int(path.stat().st_size),
                "total_bytes": int(total),
                "shards": [str(shard) for shard in shards],
                "missing_shards": missing,
            }
        )
    return {
        "models_dir": str(root),
        "filter": patterns,
        "models": models,
        "skipped": skipped,
        "filtered_out": filtered_out,
    }


def write_plan(hardware_path: str, model_path: str, out_path: str) -> dict:
    """Build a TierWiseAI plan for the laptop. Empty profile: no invented skew."""
    import json
    from pathlib import Path

    from tierwiseai.gguf_model import read_gguf
    from tierwiseai.planner import build_plan
    from tierwiseai.profile import empty_profile

    hardware = read_json(hardware_path)
    model = read_gguf(model_path)
    plan = build_plan(hardware, model, empty_profile(), calibration=None, n_ctx=2048, n_parallel=1)
    Path(out_path).write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Windows laptop bench helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--hardware", required=True)
    plan.add_argument("--model", required=True)
    plan.add_argument("--out", required=True)
    commands = sub.add_parser("commands")
    commands.add_argument("--plan", required=True)
    commands.add_argument("--llama-cli", required=True)
    commands.add_argument("--hardware")
    commands.add_argument("--prompt-file")
    commands.add_argument("--help-file")
    commands.add_argument("--n-predict", type=int, default=512)
    commands.add_argument("--out", required=True)
    parse_log = sub.add_parser("parse-log")
    parse_log.add_argument("--log", required=True)
    parse_log.add_argument("--out", required=True)
    choose = sub.add_parser("select-runner")
    choose.add_argument("--list", required=True)
    patches = sub.add_parser("patches")
    patches.add_argument("--help-file", required=True)
    patches.add_argument("--list-file", required=True)
    patches.add_argument("--out", required=True)
    gate = sub.add_parser("repack-gate")
    gate.add_argument("--help-file", required=True)
    gate.add_argument("--list-file", required=True)
    gate.add_argument("--architecture", required=True)
    gate.add_argument("--out", required=True)
    ladder = sub.add_parser("coverage-ladder")
    ladder.add_argument("--start", type=float, default=0.80)
    ladder.add_argument("--out", required=True)
    mct1 = sub.add_parser("mct1-path")
    mct1.add_argument("--capture-root", required=True)
    mct1.add_argument("--model", required=True)
    mct1.add_argument("--domain", required=True)
    discover = sub.add_parser("discover-models")
    discover.add_argument("--models-dir", required=True)
    discover.add_argument("--filter", action="append", default=[])
    discover.add_argument("--exclude", action="append", default=[])
    discover.add_argument("--out", required=True)
    draft = sub.add_parser("draft-invocation")
    draft.add_argument("--help-file", required=True)
    draft.add_argument("--draft-model", required=True)
    draft.add_argument("--draft-max", type=int, required=True)
    draft.add_argument("--gpu-layers", type=int, default=99)
    draft.add_argument("--out", required=True)
    cache = sub.add_parser("select-cache")
    cache.add_argument("--rows", default="")
    cache.add_argument("--results", default="")
    cache.add_argument("--out", required=True)
    cache.add_argument("--n-predict", type=int, required=True)
    cache.add_argument("--repeat", type=int, required=True)
    cache.add_argument("--hot-coverage", default="0.80")
    cache.add_argument("--vram-budget-mib", default="")
    cache.add_argument("--draft-model", default="")
    cache.add_argument("--draft-max", default="")
    cache.add_argument("--force-mode", action="append", default=[])
    cache.add_argument("--force", action="store_true")
    timings = sub.add_parser("summary")
    timings.add_argument("--rows", required=True)
    timings.add_argument("--patches", required=True)
    timings.add_argument("--notes")
    timings.add_argument("--hardware")
    timings.add_argument("--runner", default="")
    timings.add_argument("--version-file")
    timings.add_argument("--help-file")
    timings.add_argument("--list-file")
    timings.add_argument("--repo-commit", default="")
    timings.add_argument("--domains", default="")
    timings.add_argument("--heatmap")
    timings.add_argument("--trace-dir")
    timings.add_argument("--plan", action="append")
    timings.add_argument("--generated-at", default="")
    timings.add_argument("--telemetry", help="meta.telemetry JSON from tierwiseai.telemetry summarize")
    timings.add_argument("--out-md", required=True)
    timings.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "plan":
        write_plan(args.hardware, args.model, args.out)
        return 0
    if args.cmd == "commands":
        plan = read_json(args.plan)
        help_text = read_text(args.help_file) if args.help_file else ""
        hardware = read_json(args.hardware) if args.hardware else None
        payload = bench_commands(
            plan,
            args.llama_cli,
            hardware=hardware,
            prompt_file=args.prompt_file,
            help_text=help_text,
            n_predict=args.n_predict,
        )
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "parse-log":
        text = read_text(args.log)
        Path(args.out).write_text(json.dumps(parse_llama_timings(text), indent=2), encoding="utf-8")
        return 0
    if args.cmd == "select-runner":
        paths = [line.strip() for line in read_text(args.list).splitlines() if line.strip()]
        chosen = select_runner(paths)
        if not chosen:
            return 1
        print(chosen)
        return 0
    if args.cmd == "patches":
        info = detect_patches(read_text(args.help_file), read_text(args.list_file))
        Path(args.out).write_text(json.dumps(info, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "repack-gate":
        help_text = read_text(args.help_file)
        devices = read_text(args.list_file)
        caps = patched_capabilities(help_text, devices)
        reason = repack_skip_reason(args.architecture, hot_cold=bool(caps["hot_cold_tensors"]))
        payload = {
            "run": reason is None,
            "reason": reason or "",
            "architecture": (args.architecture or "").strip().lower(),
            "hot_cold_tensors": bool(caps["hot_cold_tensors"]),
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "coverage-ladder":
        try:
            steps = coverage_ladder(args.start)
        except UserFacingError as exc:
            import sys

            print(f"error: {exc}", file=sys.stderr)
            return 2
        Path(args.out).write_text(
            json.dumps({"coverages": steps}, indent=2),
            encoding="utf-8",
        )
        return 0
    if args.cmd == "mct1-path":
        print(mct1_trace_path(args.capture_root, args.model, args.domain))
        return 0
    if args.cmd == "discover-models":
        payload = discover_models(args.models_dir, model_filter=args.filter, exclude=args.exclude)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "draft-invocation":
        try:
            payload = draft_invocation(
                read_text(args.help_file),
                args.draft_model,
                args.draft_max,
                gpu_layers=args.gpu_layers,
            )
        except ValueError as exc:
            import sys

            print(f"error: {exc}", file=sys.stderr)
            return 2
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    if args.cmd == "select-cache":
        primary = load_bench_rows(args.rows) if args.rows else []
        secondary = load_bench_rows(args.results) if args.results else []
        merged = merge_cached_sources(primary, secondary)
        chosen = select_cached_rows(
            merged,
            n_predict=args.n_predict,
            repeats=args.repeat,
            force=bool(args.force),
            force_modes=args.force_mode,
            vram_budget_mib=args.vram_budget_mib,
            hot_coverage=args.hot_coverage,
            draft_model=args.draft_model,
            draft_max=args.draft_max,
        )
        Path(args.out).write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
        return 0
    rows = read_json(args.rows)
    patches_doc = read_json(args.patches)
    notes = read_json(args.notes) if args.notes else None
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(notes, str):
        notes = [notes]
    hardware = read_json(args.hardware) if args.hardware else None
    version_text = read_text(args.version_file) if args.version_file else ""
    help_text = read_text(args.help_file) if args.help_file else ""
    list_devices = read_text(args.list_file) if args.list_file else ""
    telemetry = read_json(args.telemetry) if args.telemetry else None
    plans = []
    for plan_path in args.plan or []:
        plan = read_json(plan_path)
        if isinstance(plan, dict):
            plan = dict(plan)
            plan["_model_name"] = model_name_from_plan_path(plan_path)
            plans.append(plan)
    try:
        text, payload = build_results(
            rows,
            patches=patches_doc,
            notes=notes,
            hardware=hardware,
            runner=args.runner,
            version_text=version_text,
            help_text=help_text,
            list_devices=list_devices,
            repo_commit=args.repo_commit,
            domains=args.domains,
            heatmap_path=args.heatmap,
            trace_dir=args.trace_dir,
            plans=plans,
            generated_at=args.generated_at or None,
            telemetry=telemetry,
        )
    except HeatmapError as exc:
        import sys

        print(f"error: {exc}", file=sys.stderr)
        return 2
    Path(args.out_md).write_text(text, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
