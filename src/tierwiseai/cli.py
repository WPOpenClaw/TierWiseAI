[... earlier output omitted: 487 lines, 23255 characters dropped from the start ...]
    tel_sum = tel_sub.add_parser("summarize", help="attach 1 Hz efficiency to bench rows")
    tel_sum.add_argument("--csv", help="nvidia-smi or amd-smi telemetry file")
    tel_sum.add_argument("--rows", type=Path, required=True)
    tel_sum.add_argument("--out", type=Path, required=True)
    tel_sum.add_argument("--meta-out", type=Path)
    tel_sum.add_argument("--csv-label", default="")
    tel_sum.add_argument("--disabled", action="store_true")
    tel_sum.add_argument(
        "--previous-results",
        type=Path,
        default=None,
        help="RESULTS.json whose saved readings are kept when this log misses a row",
    )
    tel_sum.set_defaults(func=_cmd_telemetry_summarize)

    learn_top = sub.add_parser(
        "learn",
        help="learning mode: turn tuning/repacking on or off per domain from measured bench data",
    )
    learn_sub = learn_top.add_subparsers(dest="learn_cmd", required=True)
    learn_ingest = learn_sub.add_parser("ingest", help="fold RESULTS.json files (or folders of them) into the learned policy")
    learn_ingest.add_argument("paths", nargs="+", help="RESULTS.json files, folders, or globs")
    _add_policy_flag(learn_ingest)
    learn_ingest.add_argument("--json", action="store_true", help="print the ingest summary as JSON")
    learn_ingest.set_defaults(func=_cmd_learn_ingest)
    learn_rec = learn_sub.add_parser("recommend", help="tuning on/off and the mode for one model and domain")
    learn_rec.add_argument("--model", required=True, help="model file name or a unique part of it")
    learn_rec.add_argument("--domain", required=True)
    learn_rec.add_argument("--vram-mib", type=int, default=None)
    _add_workload_flags(learn_rec)
    learn_rec.add_argument("--gini", type=float, default=None, help="routing Gini for a cold start")
    learn_rec.add_argument("--top-share", type=float, default=None, help="top-20%% expert share for a cold start")
    learn_rec.add_argument("--skewed-ratio", type=float, default=None, help="skewed layers / total layers for a cold start")
    _add_policy_flag(learn_rec)
    learn_rec.add_argument("--json", action="store_true")
    learn_rec.set_defaults(func=_cmd_learn_recommend)
    learn_stat = learn_sub.add_parser("status", help="tuning on/off table for every learned (model, domain, VRAM)")
    learn_stat.add_argument("--model", default=None)
    _add_workload_flags(learn_stat)
    _add_policy_flag(learn_stat)
    learn_stat.add_argument("--json", action="store_true")
    learn_stat.set_defaults(func=_cmd_learn_status)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except UserFacingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _add_plan_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--kv-type", default="auto", help="auto uses f16 on an NVIDIA frontend when it fits, else q8_0")
    parser.add_argument(
        "--load-mode",
        choices=["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"],
        default="auto",
        help=(
            "auto emits --load-mode none only when CPU tensor overrides are used and "
            "RAM headroom is comfortable: installed RAM >= max(2 * model, model + 16 GiB), "
            "or reported free RAM >= model + 12 GiB. Otherwise mmap stays on. "
            "none and mmap override auto. none is an error together with --lazy-mode on."
        ),
    )
    parser.add_argument("--rdna-backend", choices=["auto", "rocm", "vulkan"], default="auto")
    parser.add_argument("--spec-draft-n-max", type=int, help="MTP drafts, capped at 2")
    parser.add_argument("--slot-state-mib", type=int, default=63)
    parser.add_argument("--margin-mib", type=int, default=1024)
    parser.add_argument("--margin-percent", type=int, default=8)
    parser.add_argument("--hop-us", type=float)
    parser.add_argument("--moe-cache-mib", type=int)
    parser.add_argument("--moe-cache-cpu-share", type=float)
    parser.add_argument("--whole-layer", action="store_true")
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--frontend", help="llama.cpp device name to keep attention on, such as CUDA0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)


def _add_calibrated_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--use-calibrated",
        nargs="?",
        const="__default__",
        default=None,
        help=(
            "Replay a measured flag winner for this hardware, model, and context. "
            "Optional path; the default store is ~/.tierwiseai/profiles.json."
        ),
    )
    parser.add_argument(
        "--no-calibrated",
        action="store_true",
        help="Ignore any calibrated flag profile and emit the cost-model plan.",
    )


def _plan_kwargs(args: argparse.Namespace) -> dict:
    return {
        "n_ctx": args.ctx,
        "n_parallel": args.parallel,
        "kv_type": args.kv_type,
        "load_mode": getattr(args, "load_mode", None),
        "rdna_backend": getattr(args, "rdna_backend", "auto"),
        "spec_draft_n_max": getattr(args, "spec_draft_n_max", None),
        "slot_state_mib": getattr(args, "slot_state_mib", 63),
        "margin_floor_mib": args.margin_mib,
        "margin_percent": args.margin_percent,
        "hop_us": args.hop_us,
        "cache_mib": args.moe_cache_mib,
        "cpu_share": args.moe_cache_cpu_share,
        "whole_layer": args.whole_layer,
        "llama_server": args.llama_server,
        "frontend": args.frontend,
        "host": args.host,
        "port": args.port,
    }


def _cmd_probe(args: argparse.Namespace) -> int:
    hardware = probe_mock() if args.mock else probe_live()
    dump_json(args.output, hardware)
    print(f"wrote {args.output}  fingerprint={hardware['fingerprint']}  gpus={len(hardware['gpus'])}")
    for warning in hardware["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    for note in hardware.get("info") or []:
        print(f"info: {note}", file=sys.stderr)
    return 0


def _cmd_specs(args: argparse.Namespace) -> int:
    from tierwiseai.specs import match_hardware

    hardware = load_json(args.hardware)
    matched = match_hardware(hardware)
    if args.output:
        dump_json(args.output, matched)
    else:
        print(json_summary(matched))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    if args.model:
        return _cmd_calibrate_flags(args)
    if args.mock:
        hardware = load_json(args.hardware) if args.hardware else probe_mock()
        payload = mock_calibration(hardware)
    else:
        hardware = load_json(args.hardware) if args.hardware else probe_live()
        payload = calibrate_live(
            hardware,
            seconds=args.seconds,
            nvme_file=str(args.nvme_file) if args.nvme_file else None,
        )
    dump_json(args.output, payload)
    print(f"wrote {args.output}")
    for note in payload.get("notes") or []:
        print(note)
    return 0


def _cmd_calibrate_flags(args: argparse.Namespace) -> int:
    import json

    from tierwiseai.textio import read_text

    if not args.hardware:
        raise UserFacingError("flag sweep requires --hardware and --model")
    if not args.dry_run and not args.runner:
        raise UserFacingError("flag sweep requires --runner (or pass --dry-run)")
    hardware = load_json(args.hardware)
    model = read_gguf(args.model)
    help_text = read_text(args.help_file) if args.help_file else None
    payload = calibrate_flags(
        hardware,
        model,
        runner=args.runner or "llama-completion",
        ctx_size=args.ctx_size,
        n_predict=args.n_predict,
        timeout_sec=args.timeout_sec,
        out=args.out,
        dry_run=args.dry_run,
        include_load_none=args.include_load_none,
        test_moe_cache=args.test_moe_cache,
        optimize=args.optimize,
        help_text=help_text,
        prompt=args.prompt,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "candidates": payload["candidates"]}, indent=2))
        print(f"candidates: {len(payload['candidates'])}")
        return 0
    winner = payload.get("winner")
    if winner is None:
        print("no valid candidate")
        for row in payload.get("results") or []:
            print(f"  {row['name']}: exit={row.get('exit_code')} valid={row.get('valid')}")
        return 1
    metrics = (payload.get("profile") or {}).get("metrics") or {}
    print(
        f"winner: {winner}  gen_tok/s={metrics.get('gen_tokens_per_second')}  "
        f"prompt_tok/s={metrics.get('prompt_tokens_per_second')}  wall_s={payload['profile'].get('wall_s')}"
    )
    print(f"wrote {payload['profile_path']}")
    return 0


def _with_plan_note(plan: dict, text: str, **extra) -> dict:
    updated = dict(plan)
    updated["warnings"] = list(plan.get("warnings") or []) + [text]
    updated["human"] = str(plan.get("human") or "").rstrip() + "\n" + text + "\n"
    updated.update(extra)
    return updated


def _apply_calibrated_args(plan: dict, hardware: dict, model, args: argparse.Namespace) -> dict:
    if getattr(args, "no_calibrated", False):
        return _with_plan_note(
            plan,
            "Calibrated flag profile bypassed (--no-calibrated).",
            calibrated_profile=None,
        )
    requested = getattr(args, "use_calibrated", None)
    if not requested:
        return plan
    path = default_profile_store() if requested == "__default__" else Path(requested)
    if not path.is_file():
        if requested == "__default__":
            return _with_plan_note(
                plan,
                f"No calibrated profile store at {path}. Using the cost-model plan.",
            )
        raise UserFacingError(f"calibrated profile store not found: {path}")
    entry = lookup_profile(load_profile_store(path), profile_key(hardware, model, plan.get("ctx")))
    if entry is None:
        return _with_plan_note(
            plan,
            "No calibrated profile matched this hardware, model, and context length. "
            "Using the cost-model plan.",
        )
    return apply_calibrated_profile(plan, entry)


def _cmd_repack(args: argparse.Namespace) -> int:
    from tierwiseai.repack import _DRAFT_EXCLUSIVE, repack_gguf

    if args.draft_model is not None and args.draft_vram_mib is not None:
        raise UserFacingError(_DRAFT_EXCLUSIVE)
    if args.vram_budget_mib is not None and args.hot_coverage is not None:
        raise UserFacingError(
            "--vram-budget-mib and --hot-coverage are mutually exclusive. "
            "Pass --vram-budget-mib to pack experts into a VRAM budget."
        )
    hot_coverage = 0.80 if args.hot_coverage is None else args.hot_coverage
    profile = load_profile(args.profile)
    report = repack_gguf(
        args.model,
        args.output,
        profile,
        hot_coverage=hot_coverage,
        vram_budget_mib=args.vram_budget_mib,
        vram_reserve_mib=args.vram_reserve_mib,
        draft_model=args.draft_model,
        draft_vram_mib=args.draft_vram_mib,
        draft_max=args.draft_max,
    )
    text = json_summary(report)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    from tierwiseai.repack import write_cache_seed

    profile = load_profile(args.profile)
    write_cache_seed(profile, args.output, hot_coverage=args.hot_coverage)
    print(f"wrote {args.output}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    model = read_gguf(args.model)
    if args.output:
        dump_json(args.output, model.to_dict())
    print(
        f"{model.architecture} layers={model.n_layer} experts={model.n_expert} "
        f"top-k={model.n_expert_used} expert_bytes={model.expert_bytes} dense_bytes={model.dense_bytes}"
    )
    for warning in model.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def _cmd_profile_task(args: argparse.Namespace) -> int:
    if args.imatrix:
        profile = profile_from_imatrix(args.imatrix, name=args.name)
    elif args.trace:
        profile = profile_from_trace(args.trace, name=args.name)
    else:
        prompts = _resolve_prompts(args.prompts or "physics", getattr(args, "prompt_dir", None))
        model = str(args.model or "model.gguf")
        output = str(args.output or "profile.gguf")
        argv = imatrix_command(args.llama_imatrix, model, str(prompts), output)
        print(" ".join(argv))
        print(
            "llama-imatrix was not started. Re-run with --imatrix on the GGUF it writes. "
            "Use --output-format gguf so per-expert .counts tensors are stored. "
            "The legacy .dat format does not keep a separate count array."
        )
        return 0
    if args.output:
        save_profile(args.output, profile)
        print(f"wrote {args.output}")
    else:
        print(json_summary(profile.to_dict()))
    return 0


def _cmd_learn(args: argparse.Namespace) -> int:
    from tierwiseai.trace import read_trace

    profile = profile_from_trace(args.trace)
    trace = read_trace(args.trace)
    state = load_json(args.state) if args.state and args.state.exists() else new_state(args.half_life)
    n_used = max(1, int(trace.get("n_expert_used") or 1))
    selections = sum(len(rec["ids"]) for rec in trace["records"])
    tokens = selections / n_used
    ema = dict(state.get("ema") or {})
    half = float(state["half_life_tokens"])
    for layer, counts in profile.layers.items():
        total = sum(counts) or 1.0
        for expert, hits in enumerate(counts):
            key = f"{layer}:{expert}"
            ema[key] = ema_update(float(ema.get(key, 0.0)), hits / total, tokens, half)
    streak = {str(k): int(v) for k, v in (state.get("streak") or {}).items()}
    proposals = []
    if args.plan and args.plan.exists():
        saved = load_json(args.plan)
        for layer in saved.get("layers", []):
            index = int(layer["layer"])
            counts = profile.counts(index)
            if counts is None:
                continue
            kind = classify_layer(counts)
            device = layer["device"]
            # Skewed layers belong in RAM. Spread layers that are still on the CPU
            # are worth another planner pass. This does not invent a device time.
            mismatch = (kind == "skewed" and device != "CPU") or (kind == "spread" and device == "CPU")
            key = str(index)
            streak[key] = advance_streak(int(streak.get(key, 0)), mismatch)
            if mismatch and ready(streak[key], int(state["windows_required"])):
                proposals.append(
                    {
                        "layer": index,
                        "incumbent": device,
                        "observed_class": kind,
                        "candidate": "CPU" if kind == "skewed" else "replan",
                        "streak": streak[key],
                        "estimate": True,
                    }
                )
    updated = dict(state)
    updated["ema"] = ema
    updated["streak"] = streak
    updated["windows"] = int(state.get("windows", 0)) + 1
    updated["tokens"] = float(state.get("tokens", 0)) + tokens
    updated["proposals"] = proposals
    updated["should_replan"] = bool(proposals)
    updated["disposition"] = disposition(bool(proposals), args.idle)
    updated["note"] = (
        "EMA hit fractions use this trace as one window. "
        "A proposal means the observed class no longer matches the saved plan "
        "for three windows. Rebuild with `tierwise plan` and restart llama-server "
        "only when it is idle. -ot does not change on a live process."
    )
    dump_json(args.output, updated)
    if args.state:
        persistent = {
            k: v
            for k, v in updated.items()
            if k not in {"proposals", "should_replan", "disposition", "note"}
        }
        dump_json(args.state, persistent)
    print(f"wrote {args.output} disposition={updated['disposition']}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.mock:
        hardware = probe_mock()
        model = mock_model()
        profile = mock_profile()
        calibration = mock_calibration(hardware)
    else:
        if not args.hardware or not args.model:
            raise UserFacingError("plan requires --hardware and --model, or --mock")
        hardware = load_json(args.hardware)
        model = read_gguf(args.model)
        profile = load_profile(args.profile) if args.profile else empty_profile()
        calibration = load_json(args.calibration) if args.calibration else None
    kwargs = _plan_kwargs(args)
    if getattr(args, "moe_cache_seed", None):
        kwargs["seed_path"] = str(args.moe_cache_seed)
    placement = _heatmap_for_plan(args, hardware, model)
    if placement is not None:
        kwargs["heatmap_placement"] = placement
    if getattr(args, "fast_interactive", False):
        kwargs["fast_interactive"] = True
    plan = build_plan(hardware, model, profile, calibration=calibration, **kwargs)
    plan = _apply_calibrated_args(plan, hardware, model, args)
    if args.output:
        dump_json(args.output, plan)
    print(plan["human"])
    return 0


def _ps_quote(arg: str) -> str:
    """Quote for pasting into PowerShell. The -ot rule has | $ ( ) in it."""
    if arg and all(c.isalnum() or c in "-_./:\\=+," for c in arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def _cmd_spec_ab(args: argparse.Namespace) -> int:
    from tierwiseai import spec_ab

    if args.repeats < 1 or args.n_predict < 1:
        raise UserFacingError("--repeats and --n-predict must be at least 1")
    try:
        draft_ns = spec_ab.parse_int_list(args.draft_n)
    except ValueError as exc:
        raise UserFacingError(f"--draft-n must be a comma list of integers: {exc}") from exc
    load_modes = [m.strip() for m in str(args.load_mode).split(",") if m.strip()]
    if not load_modes:
        raise UserFacingError("--load-mode needs at least one value")
    blocks = list(args.mtp_block or [])
    if not blocks and any(n > 0 for n in draft_ns):
        try:
            blocks = spec_ab.detect_mtp_blocks(args.model)
        except UserFacingError:
            raise
        except Exception as exc:  # unreadable header: keep going, the plan warns
            print(f"warning: could not read MTP blocks from {args.model}: {exc}", file=sys.stderr)
    port = args.port or spec_ab.free_port()
    warnings: list[str] = []
    try:
        variants = spec_ab.plan_variants(
            args.runner,
            str(args.model),
            ple=args.ple,
            load_modes=load_modes,
            draft_ns=draft_ns,
            mtp_blocks=blocks,
            mtp_experts=args.mtp_experts,
            ctx=args.ctx,
            host=args.host,
            port=port,
            extra=args.server_arg,
            warnings=warnings,
        )
    except ValueError as exc:
        raise UserFacingError(str(exc)) from exc
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if args.dry_run:
        for variant in variants:
            print(f"# {variant.name}")
            print(" ".join(_ps_quote(a) for a in variant.argv))
        return 0
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    result = spec_ab.run_ab(
        variants,
        prompt=prompt,
        n_predict=args.n_predict,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        port=port,
        host=args.host,
        ready_timeout_s=args.ready_timeout,
        log_dir=args.log_dir,
    )
    result["warnings"] = warnings
    print(spec_ab.format_summary(result["summary"]))
    if args.output:
        dump_json(args.output, result)
        print(f"wrote {args.output}")
    return 0 if all(r.get("status") == "ok" for r in result["rows"]) else 1


def _cmd_quality_gate(args: argparse.Namespace) -> int:
    from tierwiseai import quality_gate as qg

    if bool(args.baseline) == bool(args.reference_json):
        raise UserFacingError("pass exactly one of --baseline and --reference-json")
    if args.ctx < 64 or args.batch < 1 or args.chunks < 0:
        raise UserFacingError("--ctx must be at least 64, --batch at least 1 and --chunks at least 0")
    if args.max_delta_nll <= 0 or not 0 < args.warn_fraction <= 1:
        raise UserFacingError("--max-delta-nll must be above 0 and --warn-fraction in (0, 1]")
    qg.check_runner(args.runner)
    domains = [] if args.no_builtin else qg.parse_domains(args.domains)
    sets = qg.build_eval_sets(domains, args.eval_file, builtin=not args.no_builtin)
    shared = list(args.ple)
    baseline = (
        qg.ModelSpec(qg.label_for(args.baseline), args.baseline, list(args.baseline_ple) or shared)
        if args.baseline
        else None
    )
    candidates = []
    seen: dict[str, int] = {}
    for path in args.candidate:
        label = qg.label_for(path)
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label = f"{label}#{seen[label]}"
        candidates.append(qg.ModelSpec(label, path, list(args.candidate_ple) or shared))
    work_dir = args.work_dir or Path("quality-gate-work")
    settings = dict(ctx=args.ctx, batch=args.batch, chunks=args.chunks, offload=args.offload, load_mode=args.load_mode, extra=args.runner_arg)
    if args.dry_run:
        try:
            lines = qg.dry_run_lines(args.runner, ([baseline] if baseline else []) + candidates, sets, work_dir, **settings)
        except ValueError as exc:
            raise UserFacingError(str(exc)) from exc
        for line in lines:
            print(line)
        return 0
    qg.check_runner_exists(args.runner)
    reference = qg.load_reference(args.reference_json) if args.reference_json else None

    def _save(partial: dict) -> None:
        if args.output:
            dump_json(args.output, partial)

    try:
        result = qg.run_gate(
            runner=args.runner,
            baseline=baseline,
            candidates=candidates,
            sets=sets,
            reference=reference,
            work_dir=work_dir,
            timeout_s=args.timeout,
            max_delta_nll=args.max_delta_nll,
            warn_fraction=args.warn_fraction,
            on_progress=_save,
            **settings,
        )
    except ValueError as exc:
        raise UserFacingError(str(exc)) from exc
    for model in result["models"]:
        overall = model.get("overall", {})
        bad = [name for name, d in model["domains"].items() if d.get("status") != "ok"]
        if bad:
            print(f"warning: {model['label']}: llama-perplexity failed on {', '.join(bad)}; see the logs in {work_dir}", file=sys.stderr)
        elif overall.get("status") == "ok":
            print(f"{model['label']}: mean NLL {overall['mean_nll']:.4f}, PPL {overall['ppl']:.4f}, {overall['tokens_scored']} tokens scored")
    for cmp in result["comparisons"]:
        print()
        print(qg.format_comparison(cmp))
    if args.output:
        dump_json(args.output, result)
        print(f"wrote {args.output}")
    return qg.exit_code(result)


def _serve_mtp_blocks(plan: dict, args: argparse.Namespace) -> list[int]:
    from tierwiseai.fast_interactive import QWEN4_MTP_BLOCK_DEFAULT

    if args.mtp_block:
        return [int(b) for b in args.mtp_block]
    model_info = plan.get("model") or {}
    if "mtp_layers" in model_info:
        return [int(b) for b in model_info.get("mtp_layers") or []]
    if args.model:
        return [int(b) for b in read_gguf(args.model).mtp_layers]
    argv = list(plan.get("argv") or [])
    name = argv[argv.index("-m") + 1] if "-m" in argv and argv.index("-m") + 1 < len(argv) else ""
    if name and Path(name).is_file():
        return [int(b) for b in read_gguf(Path(name)).mtp_layers]
    arch = str(model_info.get("architecture") or "")
    if arch in {"qwen4exp", "qwen4", "qwen4moe"} or "qwen4" in Path(name).name.lower():
        print(
            f"warning: MTP block not recorded in the plan and the GGUF is not readable here; assuming blk.{QWEN4_MTP_BLOCK_DEFAULT}.",
            file=sys.stderr,
        )
        return [QWEN4_MTP_BLOCK_DEFAULT]
    return []


def _cmd_serve(args: argparse.Namespace) -> int:
    plan = load_json(args.plan)
    if getattr(args, "fast_interactive", False):
        from tierwiseai.fast_interactive import apply_fast_interactive

        plan = apply_fast_interactive(plan, mtp_blocks=_serve_mtp_blocks(plan, args))
        for warning in plan.get("warnings") or []:
            if warning.startswith(("fast-interactive", "MTP drafting", "--spec-draft-n-max")):
                print(f"warning: {warning}", file=sys.stderr)
    payload = dry_run(plan)
    if args.output:
        dump_json(args.output, payload)
    print(payload["command"])
    print(payload["note"])
    print(f"OpenAI base URL when the server is running: {payload['openai_base_url']}")
    print(f"parallel slots: {payload['parallel_slots']}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.mock:
        hardware = probe_mock()
        model = mock_model()
        profile = mock_profile()
    else:
        if not args.hardware or not args.model:
            raise UserFacingError("bench requires --hardware and --model, or --mock")
        hardware = load_json(args.hardware)
        model = read_gguf(args.model)
        profile = load_profile(args.profile) if args.profile else empty_profile()
    rows = scenarios(hardware, model, profile, calibration=None, **_plan_kwargs(args))
    if args.llama_bench_json:
        from tierwiseai.bench import attach_measurements

        rows = attach_measurements(rows, args.llama_bench_json)
    payload = report(rows, executed=False)
    write_report(args.output, payload)
    print(payload["note"])
    for row in rows:
        print(f"{row['name']}: estimated_expert_us_per_token={row['estimated_expert_us_per_token']:.1f} (estimate)")
    print(f"wrote {args.output} and {Path(args.output).with_suffix('.csv')}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.mock:
        raise UserFacingError(
            "tierwise run currently implements the dry-run path with --mock. "
            "For a GGUF on a live probe, use: tierwise probe, tierwise plan, tierwise serve --dry-run."
        )
    result = run_mock(args.out_dir, **_plan_kwargs(args))
    plan = _apply_calibrated_args(result["plan"], result["hardware"], mock_model(), args)
    if plan is not result["plan"]:
        out_dir = Path(args.out_dir)
        dump_json(out_dir / "plan.json", plan)
        (out_dir / "command.txt").write_text(plan["command"] + "\n", encoding="utf-8")
    print(plan["human"])
    print("dry-run orchestration: llama-server was not started")
    print(f"OpenAI base URL when the server is running: {plan['openai_base_url']}")
    print(f"parallel slots: {plan['parallel']}")
    print(f"wrote {result['out_dir']}")
    return 0


def _heatmap_for_plan(args: argparse.Namespace, hardware: dict, model) -> dict | None:
    path = getattr(args, "heatmap", None)
    domain = getattr(args, "domain", None)
    if path is None:
        if domain:
            raise UserFacingError("--domain requires --heatmap")
        return None
    heatmap = load_heatmap(path)
    if not domain:
        names = list(heatmap)
        if len(names) != 1:
            raise UserFacingError(
                "--domain is required when the heatmap has more than one domain "
                f"({', '.join(names)})"
            )
        domain = names[0]
    expert_mib = getattr(args, "expert_mib", None)
    tiers = tiers_from_hardware(hardware)
    if expert_mib is not None:
        placement = place_experts(heatmap, domain, tiers, expert_mib=expert_mib)
    else:
        placement = place_experts(
            heatmap,
            domain,
            tiers,
            expert_bytes_for=lambda key: footprint_from_model(model, key),
        )
    placement["heatmap_path"] = str(path)
    return placement


def _trace_paths(args: argparse.Namespace) -> list[Path]:
    paths = list(args.traces or []) + list(args.trace or [])
    if not paths:
        raise UserFacingError("heatmap build needs at least one trace file")
    return paths


def _cmd_heatmap_build(args: argparse.Namespace) -> int:
    built, stats = build_heatmap(_trace_paths(args), args.domain, per_layer=args.per_layer)
    if args.into:
        if not args.into.is_file():
            raise UserFacingError(f"heatmap not found: {args.into}")
        heatmap = merge_heatmaps(load_heatmap(args.into), built, replace=True)
    else:
        heatmap = built
    dest = args.output or args.into
    if dest is None:
        print(json_summary(heatmap))
    else:
        save_heatmap(dest, heatmap)
        print(f"wrote {dest}")
    print(
        f"domain={args.domain} records={stats['records']} "
        f"experts={len(heatmap[args.domain])} skipped_lines={stats['skipped_lines']}"
    )
    return 0


def _cmd_heatmap_merge(args: argparse.Namespace) -> int:
    heatmap = merge_heatmaps(*(load_heatmap(path) for path in args.heatmaps), replace=args.replace)
    save_heatmap(args.output, heatmap)
    print(f"wrote {args.output} domains={','.join(heatmap)}")
    return 0


def _cmd_heatmap_show(args: argparse.Namespace) -> int:
    heatmap = load_heatmap(args.heatmap)
    if args.domain:
        if args.domain not in heatmap:
            known = ", ".join(heatmap) or "(none)"
            raise UserFacingError(f"heatmap has no domain {args.domain!r}. Known domains: {known}")
        heatmap = {args.domain: heatmap[args.domain]}
    if args.json:
        print(json_summary(heatmap))
    else:
        print(format_heatmap(heatmap), end="")
    return 0


def _cmd_heatmap_place(args: argparse.Namespace) -> int:
    heatmap = load_heatmap(args.heatmap)
    if args.tiers:
        tiers = parse_tiers(args.tiers)
    elif args.hardware:
        tiers = tiers_from_hardware(load_json(args.hardware))
    else:
        raise UserFacingError(
            "place needs --tiers or --hardware. "
            "Example: --tiers 4080:16,r9700:64,ram:200,nvme:1000"
        )
    kwargs = {}
    if args.expert_mib is not None:
        kwargs["expert_mib"] = args.expert_mib
    elif args.model:
        model = read_gguf(args.model)
        kwargs["expert_bytes_for"] = lambda key: footprint_from_model(model, key)
    placement = place_experts(heatmap, args.domain, tiers, **kwargs)
    placement["heatmap_path"] = str(args.heatmap)
    if args.output:
        dump_json(args.output, placement)
        print(f"wrote {args.output}")
    if args.json:
        print(json_summary(placement))
    else:
        print(format_placement(placement), end="")
    return 0


def _cmd_heatmap_import(args: argparse.Namespace) -> int:
    heatmap = import_routing_capture(
        args.input,
        args.domain,
        model=args.model,
        capture_root=args.capture_root,
        into=args.into,
        nbytes=args.bytes,
    )
    print(f"wrote {args.into} domains={','.join(heatmap)}")
    return 0


def _cmd_heatmap_assemble(args: argparse.Namespace) -> int:
    heatmap = assemble_heatmap_captures(args.capture_root, into=args.into)
    if not heatmap:
        print(f"no heatmap captures in {args.capture_root}")
        return 0
    print(f"wrote {args.into} domains={','.join(heatmap)}")
    return 0


def _cmd_heatmap_capture_plan(args: argparse.Namespace) -> int:
    import json

    from tierwiseai.textio import read_text
    from tierwiseai.windows_bench import heatmap_capture_plan

    imatrix_help = read_text(args.imatrix_help) if args.imatrix_help else ""
    plan = heatmap_capture_plan(
        runner=args.runner,
        model=args.model,
        prompt_file=args.prompt_file,
        domain=args.domain,
        help_text=read_text(args.help_file),
        capture_root=args.capture_root,
        imatrix_exe=args.imatrix,
        imatrix_help=imatrix_help,
        nbytes=args.bytes,
        force=args.force,
    )
    payload = json.dumps(plan, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    methods = ",".join(item["method"] for item in plan["attempts"]) or "none"
    print(f"capture-plan domain={plan['domain']} skip={str(plan['skip']).lower()} attempts={methods}")
    if not args.output:
        print(payload)
    return 0


def _cmd_heatmap_export(args: argparse.Namespace) -> int:
    heatmap = load_heatmap(args.heatmap)
    n_layers = args.layers
    if n_layers is None and args.model:
        n_layers = read_gguf(args.model).n_layer
    rows = write_heatmap_seed(
        args.output,
        heatmap,
        args.domain,
        n_layers=n_layers,
        hot_coverage=args.hot_coverage,
    )
    print(f"wrote {args.output} rows={rows}")
    return 0


def _resolve_prompts(name: str, extra_dirs: list[Path] | None = None) -> Path:
    from tierwiseai.prompt_packs import resolve_prompt_name

    return resolve_prompt_name(name, extra_dirs=extra_dirs)


def _cmd_publish_results(args: argparse.Namespace) -> int:
    from tierwiseai.publish import emit_result, parse_now, publish_run

    now = parse_now(args.now) if args.now else None
    result = publish_run(
        args.results,
        args.repo,
        dry_run=args.dry_run,
        now=now,
        run_id=args.run_id or None,
    )
    emit_result(result)
    return 0


def _cmd_telemetry_summarize(args: argparse.Namespace) -> int:
    from tierwiseai.telemetry import summarize_files

    if not args.disabled and not args.csv:
        print("error: --csv is required unless --disabled", file=sys.stderr)
        return 2
    try:
        summarize_files(
            rows_path=args.rows,
            out_path=args.out,
            csv_path=args.csv,
            meta_out=args.meta_out,
            csv_label=args.csv_label,
            enabled=not args.disabled,
            previous_results=args.previous_results,
        )
    except (OSError, ValueError, json.JSONDecodeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_prompts(args: argparse.Namespace) -> int:
    from tierwiseai.prompt_packs import (
        DOMAIN_CATALOG_NOTE,
        domain_record,
        list_prompt_packs,
    )

    packs = list_prompt_packs(extra_dirs=args.prompt_dir, include_shipped_custom=True)
    rows = []
    for pack in packs:
        rec = domain_record(pack.name) or {}
        rows.append(
            {
                "id": pack.name,
                "path": str(pack.path),
                "source": pack.source,
                "aa_category": rec.get("aa_category") or "",
                "aa_benchmark_family": rec.get("aa_benchmark_family") or "",
                "aa_taxonomy_reference": bool(rec.get("aa_taxonomy_reference")),
            }
        )
    if args.json:
        print(json_summary({"note": DOMAIN_CATALOG_NOTE, "prompts": rows}))
        return 0
    print(DOMAIN_CATALOG_NOTE)
    for row in rows:
        family = row["aa_benchmark_family"] or "-"
        print(f"{row['id']}\t{row['source']}\t{row['aa_category'] or '-'}\t{family}\t{row['path']}")
    return 0


def json_summary(obj: dict) -> str:
    import json

    return json.dumps(obj, indent=2)


__all__ = ["main", "console"]


def _add_policy_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--policy-path",
        type=Path,
        default=None,
        help="learned policy JSON (default $TIERWISE_POLICY_PATH or ~/.tierwise/learned_policy.json)",
    )


def _add_workload_flags(parser: argparse.ArgumentParser) -> None:
    from tierwiseai.learner import WORKLOADS

    parser.add_argument("--workload", default="interactive", choices=sorted(WORKLOADS))
    parser.add_argument("--prompt-tokens", type=int, default=None, help="override the workload's prompt tokens")
    parser.add_argument("--gen-tokens", type=int, default=None, help="override the workload's generated tokens")


def _cmd_learn_ingest(args: argparse.Namespace) -> int:
    from tierwiseai import learner

    store = learner.load_store(args.policy_path)
    summary = learner.ingest_paths(store, args.paths)
    target = learner.save_store(store, args.policy_path)
    summary["policy_path"] = str(target)
    summary["observations"] = len(store["observations"])
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            "Learned from {files} file(s): {added} new row(s), {updated} already known, {heatmaps} heatmap feature set(s). "
            "{observations} observation(s) in {policy_path}".format(**summary)
        )
    return 0


def _cmd_learn_recommend(args: argparse.Namespace) -> int:
    from tierwiseai import learner

    store = learner.load_store(args.policy_path)
    features = None
    if args.gini is not None or args.top_share is not None or args.skewed_ratio is not None:
        features = {"gini": args.gini, "top20_share": args.top_share, "skewed_layer_ratio": args.skewed_ratio}
    decision = learner.recommend(
        store,
        args.model,
        args.domain,
        vram_mib=args.vram_mib,
        workload=args.workload,
        features=features,
        prompt_tokens=args.prompt_tokens,
        gen_tokens=args.gen_tokens,
    )
    if args.json:
        print(json.dumps(decision, indent=2))
    else:
        print(learner.format_decision(decision))
    return 0


def _cmd_learn_status(args: argparse.Namespace) -> int:
    from tierwiseai import learner

    store = learner.load_store(args.policy_path)
    if not store["observations"] and not store["heatmaps"]:
        print("The learned policy is empty. Run: tierwise learn ingest <RESULTS.json or folder>")
        return 0
    decisions = [
        learner.recommend(
            store,
            model,
            domain,
            vram_mib=vram,
            workload=args.workload,
            prompt_tokens=args.prompt_tokens,
            gen_tokens=args.gen_tokens,
        )
        for model, domain, vram in learner.all_keys(store, args.model)
    ]
    if args.json:
        print(json.dumps(decisions, indent=2))
    else:
        print(learner.format_table(decisions))
    return 0
