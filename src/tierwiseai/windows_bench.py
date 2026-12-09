"""Compare a stock llama.cpp binary with a TierWiseAI plan.

The PowerShell runner on the laptop calls these helpers. They do not start a
GPU. Stock prebuilt binaries do not include the 0.2.0a1 patches, so unknown
flags are dropped instead of failing the run.
"""

from __future__ import annotations

import re
from typing import Iterable

from tierwiseai.textio import read_json, read_text

_PROMPT_TPS = re.compile(
    r"prompt eval time =.*?([\d.]+)\s+tokens per second",
    re.IGNORECASE | re.DOTALL,
)
_GEN_TPS = re.compile(
    r"(?<!prompt )eval time =.*?([\d.]+)\s+tokens per second",
    re.IGNORECASE | re.DOTALL,
)
_FALLBACK = re.compile(r"GGML_GPU_HOST_FALLBACK|cudaMalloc failed", re.IGNORECASE)

# Flags llama-cli has had for a long time. Newer and patch-only flags stay
# only when this binary's --help text contains them, so a stock zip does not
# die on --moe-cache-seed or a flag that landed after the release tag.
_KEEP_EVEN_IF_UNLISTED = {
    "-m",
    "-ngl",
    "-c",
    "--ctx-size",
    "-n",
    "-p",
    "-f",
    "--fit",
    "-ot",
    "--override-tensor",
    "--device",
    "--split-mode",
    "--main-gpu",
    "-np",
    "--parallel",
    "-ctk",
    "--cache-type-k",
    "-ctv",
    "--cache-type-v",
}


def detect_patches(help_text: str, list_devices: str = "") -> dict:
    """Say which TierWiseAI patch features this binary advertises.

    A stock release zip does not print ``pci=`` and does not accept
    ``--moe-cache-seed``. Absence is not a failed install.
    """
    help_text = help_text or ""
    return {
        "pci_in_list_devices": "pci=" in (list_devices or ""),
        "moe_cache_seed": "--moe-cache-seed" in help_text,
        "load_mode": "--load-mode" in help_text or "-lm " in help_text,
        "moe_cache_mib": "--moe-cache-mib" in help_text,
        "patches_expected": False,
        "note": (
            "Official llama.cpp release binaries do not include the TierWiseAI "
            "0.2.0a1 patches (pci= listing, --moe-cache-seed, GGML_GPU_HOST_FALLBACK, "
            "Qwen3-MoE hot/cold tensors). Placement still uses upstream -ot and --fit off."
        ),
    }


def filter_argv_for_binary(argv: list[str], help_text: str) -> tuple[list[str], list[str]]:
    """Drop flags the binary's --help does not mention, except the stock set."""
    kept: list[str] = []
    dropped: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        takes_value = token.startswith("-") and index + 1 < len(argv) and not argv[index + 1].startswith("-")
        known = token in _KEEP_EVEN_IF_UNLISTED or (token.startswith("-") and token in help_text)
        if token.startswith("-") and not known:
            dropped.append(token)
            index += 2 if takes_value else 1
            continue
        kept.append(token)
        if takes_value and token.startswith("-"):
            kept.append(argv[index + 1])
            index += 2
        else:
            index += 1
    return kept, dropped


_RUNNER_PREFERENCE = (
    "llama-completion",
    "llama-cli",
    "llama-server",
    "llama-bench",
)


def _runner_stem(path: str) -> str:
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.endswith(".exe"):
        name = name[: -len(".exe")]
    return name


def select_runner(paths: Iterable[str]) -> str | None:
    """Pick a non-interactive binary.

    b13101's Windows zip ships ``llama-completion.exe`` next to ``llama-cli.exe``.
    ``llama-cli`` turns conversation mode on when the GGUF has a chat template
    and then waits on stdin. ``llama-completion`` is the one-shot tool.
    ``llama-bench`` does not run the prompt file, so it is only a last resort.
    """
    ranked: list[tuple[int, str]] = []
    for path in paths:
        stem = _runner_stem(path)
        if stem in _RUNNER_PREFERENCE:
            ranked.append((_RUNNER_PREFERENCE.index(stem), path))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1]


def noninteractive_flags(help_text: str) -> list[str]:
    """Flags this binary's --help actually lists.

    On b13101, ``--no-conversation`` / ``-no-cnv`` is a completion flag.
    ``--single-turn`` / ``-st`` is on both completion and llama-cli.
    A flag that is not in the help text is not added.
    """
    text = help_text or ""
    flags: list[str] = []
    if "--no-conversation" in text:
        flags.append("--no-conversation")
    elif "-no-cnv" in text:
        flags.append("-no-cnv")
    if "--single-turn" in text:
        flags.append("--single-turn")
    elif re.search(r"(?:^|\s)-st(?:\s|,|$)", text):
        flags.append("-st")
    return flags


def run_key(row: dict) -> str:
    return "|".join(
        str(row.get(field) or "")
        for field in ("model", "prompt_name", "mode")
    )


def is_completed_run(row: dict) -> bool:
    """A finished measurement can be skipped. A timeout or a crash cannot."""
    status = str(row.get("status") or "")
    if status == "timeout":
        return False
    if status == "ok":
        return True
    if status in {"error", "skipped"}:
        return False
    exit_code = row.get("exit_code")
    measured = row.get("prompt_tokens_per_second") is not None or row.get("gen_tokens_per_second") is not None
    return exit_code in (0, "0") and measured


def stock_argv(
    llama_cli: str,
    model: str,
    prompt: str | None = None,
    *,
    prompt_file: str | None = None,
    n_predict: int = 32,
    n_ctx: int = 2048,
) -> list[str]:
    argv = [
        llama_cli,
        "-m",
        model,
        "-ngl",
        "99",
        "--fit",
        "on",
        "-c",
        str(n_ctx),
        "-n",
        str(n_predict),
    ]
    if prompt_file:
        argv += ["-f", prompt_file]
    elif prompt is not None:
        argv += ["-p", prompt]
    return argv


def tuned_argv(
    plan_argv: Iterable[str],
    llama_cli: str,
    prompt: str | None = None,
    *,
    prompt_file: str | None = None,
    n_predict: int = 32,
    help_text: str = "",
) -> tuple[list[str], list[str]]:
    """Reuse the plan's -ot and cache flags on llama-cli instead of llama-server."""
    argv = list(plan_argv)
    if argv:
        argv[0] = llama_cli
    cleaned: list[str] = []
    drop_with_value = {"--host", "--port"}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in drop_with_value:
            index += 2
            continue
        cleaned.append(token)
        index += 1
    cleaned += ["-n", str(n_predict)]
    if prompt_file:
        cleaned += ["-f", prompt_file]
    elif prompt is not None:
        cleaned += ["-p", prompt]
    if help_text:
        cleaned, dropped = filter_argv_for_binary(cleaned, help_text)
    else:
        dropped = []
    return cleaned, dropped


def bench_commands(
    plan: dict,
    llama_cli: str,
    *,
    prompt_file: str | None = None,
    prompt: str | None = None,
    help_text: str = "",
    n_predict: int = 32,
    n_ctx: int = 2048,
) -> dict:
    """Stock --fit command and the plan command, both filtered for this binary."""
    argv = list(plan.get("argv") or [])
    model = "model.gguf"
    if "-m" in argv:
        model = argv[argv.index("-m") + 1]
    stock = stock_argv(
        llama_cli, model, prompt, prompt_file=prompt_file, n_predict=n_predict, n_ctx=n_ctx
    )
    tuned, dropped = tuned_argv(
        argv,
        llama_cli,
        prompt,
        prompt_file=prompt_file,
        n_predict=n_predict,
        help_text=help_text,
    )
    if help_text:
        stock, stock_dropped = filter_argv_for_binary(stock, help_text)
        dropped = sorted(set(dropped + stock_dropped))
    # Append only after filtering so a boolean flag is not eaten as a value.
    extra = noninteractive_flags(help_text)
    for flag in extra:
        if flag not in stock:
            stock.append(flag)
        if flag not in tuned:
            tuned.append(flag)
    return {
        "stock": stock,
        "tuned": tuned,
        "dropped": dropped,
        "noninteractive": extra,
        "expert_us_estimate": expert_us_estimate(plan),
        "units_note": (
            "expert_us_estimate is the cost-model sum of per-layer expert-read microseconds. "
            "prompt_tokens_per_second and gen_tokens_per_second come from the llama-cli log. "
            "They are not the same unit and this estimate is not a tok/s prediction."
        ),
    }


def parse_llama_timings(text: str) -> dict:
    prompt = _PROMPT_TPS.search(text or "")
    gen = _GEN_TPS.search(text or "")
    return {
        "prompt_tokens_per_second": float(prompt.group(1)) if prompt else None,
        "gen_tokens_per_second": float(gen.group(1)) if gen else None,
        "host_fallback_seen": bool(_FALLBACK.search(text or "")),
        "source": "llama-cli log",
    }


def expert_us_estimate(plan: dict) -> float | None:
    layers = plan.get("layers") or []
    if not layers:
        return None
    return float(sum(layer.get("time_us") or 0.0 for layer in layers))


def render_summary(rows: list[dict], *, patches: dict, notes: list[str] | None = None) -> str:
    lines = [
        "# Windows laptop bench (measured by llama-cli on this machine)",
        "",
        "Prompt and generation tokens/s below are parsed from the llama-cli log.",
        "The cost-model column is expert-read microseconds per token from TierWiseAI.",
        "Those are different units. A smaller microsecond estimate is not a tok/s prediction.",
        "",
        patches.get("note", ""),
        "",
        "| model | prompt | mode | status | wall s | prompt tok/s | gen tok/s | VRAM peak MiB | host-fallback log | expert µs estimate |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {model} | {prompt_name} | {mode} | {status} | {wall} | {prompt_tps} | {gen_tps} | {vram} | {fallback} | {estimate} |".format(
                model=row.get("model", ""),
                prompt_name=row.get("prompt_name", ""),
                mode=row.get("mode", ""),
                status=row.get("status") or "",
                wall=_cell(row.get("wall_s")),
                prompt_tps=_cell(row.get("prompt_tokens_per_second")),
                gen_tps=_cell(row.get("gen_tokens_per_second")),
                vram=_cell(row.get("vram_peak_mib")),
                fallback="yes" if row.get("host_fallback_seen") else "no",
                estimate=_cell(row.get("expert_us_estimate")),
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
    commands.add_argument("--prompt-file")
    commands.add_argument("--help-file")
    commands.add_argument("--n-predict", type=int, default=32)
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
    timings = sub.add_parser("summary")
    timings.add_argument("--rows", required=True)
    timings.add_argument("--patches", required=True)
    timings.add_argument("--notes")
    timings.add_argument("--out-md", required=True)
    timings.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "plan":
        write_plan(args.hardware, args.model, args.out)
        return 0
    if args.cmd == "commands":
        plan = read_json(args.plan)
        help_text = read_text(args.help_file) if args.help_file else ""
        payload = bench_commands(
            plan,
            args.llama_cli,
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
    rows = read_json(args.rows)
    patches = read_json(args.patches)
    notes = read_json(args.notes) if args.notes else None
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(notes, str):
        notes = [notes]
    text = render_summary(rows, patches=patches, notes=notes)
    Path(args.out_md).write_text(text, encoding="utf-8")
    Path(args.out_json).write_text(
        json.dumps({"rows": rows, "patches": patches, "markdown": text}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
