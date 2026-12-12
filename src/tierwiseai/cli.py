"""tierwise command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tierwiseai import __version__
from tierwiseai.bench import report, scenarios, write_report
from tierwiseai.calibrate import (
    apply_calibrated_profile,
    calibrate_flags,
    calibrate_live,
    default_profile_store,
    load_profile_store,
    lookup_profile,
    mock_calibration,
    profile_key,
)
from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import mock_model, read_gguf
from tierwiseai.heatmap import (
    assemble_heatmap_captures,
    build_heatmap,
    footprint_from_model,
    format_heatmap,
    format_placement,
    import_routing_capture,
    load_heatmap,
    merge_heatmaps,
    parse_tiers,
    place_experts,
    save_heatmap,
    tiers_from_hardware,
    write_heatmap_seed,
)
from tierwiseai.imatrix import imatrix_command, profile_from_imatrix, profile_from_trace
from tierwiseai.io_util import dump_json, load_json
from tierwiseai.concentration import classify_layer
from tierwiseai.learning import advance_streak, disposition, ema_update, new_state, ready
from tierwiseai.orchestrate import dry_run
from tierwiseai.planner import build_plan
from tierwiseai.probe import probe_live, probe_mock
from tierwiseai.profile import empty_profile, load_profile, mock_profile, save_profile
from tierwiseai.receipt import add_receipt_args
from tierwiseai.pipeline import run_mock


def console() -> None:
    sys.exit(main())


# Repeatable llama.cpp args. The next token may itself be a flag (--fit, -ngl, -ot).
_FLAG_VALUED = frozenset(
    {
        "--runner-arg",
        "--baseline-extra",
        "--candidate-extra",
        "--kl-server-arg",
        "--kl-baseline-arg",
        "--kl-candidate-arg",
        "--server-arg",
    }
)


def _attach_flag_values(argv: list[str]) -> list[str]:
    """Bind ``--baseline-extra --fit`` as one option so argparse keeps the dash."""
    out: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if (
            token in _FLAG_VALUED
            and index + 1 < len(argv)
            and argv[index + 1].startswith("-")
            and not argv[index + 1].startswith("---")
        ):
            out.append(token + "=" + argv[index + 1])
            index += 2
            continue
        out.append(token)
        index += 1
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tierwise",
        description=(
            "TierWiseAI alpha: hardware-aware MoE placement for llama.cpp. "
            "Times it prints are cost-model estimates unless a tool output file is supplied."
        ),
    )
    parser.add_argument("--version", action="version", version=f"tierwiseai {__version__} (alpha)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    probe = sub.add_parser("probe", help="write hardware.json")
    probe.add_argument("--mock", action="store_true", help="replay the packaged target-machine fixture")
    probe.add_argument("-o", "--output", type=Path, default=Path("hardware.json"))
    probe.set_defaults(func=_cmd_probe)

    spec = sub.add_parser("specs", help="match a hardware.json to the spec table")
    spec_sub = spec.add_subparsers(dest="spec_cmd", required=True)
    match = spec_sub.add_parser("match")
    match.add_argument("hardware", type=Path)
    match.add_argument("-o", "--output", type=Path)
    match.set_defaults(func=_cmd_specs)

    cal = sub.add_parser(
        "calibrate",
        help="bandwidth probe, or an empirical llama.cpp flag sweep",
    )
    cal.add_argument("--mock", action="store_true", help="bandwidth probe fixture, not a flag sweep")
    cal.add_argument("--hardware", type=Path)
    cal.add_argument("--nvme-file", type=Path)
    cal.add_argument("--seconds", type=float, default=3.0)
    cal.add_argument("-o", "--output", type=Path, default=Path("calibration.json"))
    cal.add_argument("--model", type=Path, help="GGUF for a flag sweep. Omit this for the bandwidth probe.")
    cal.add_argument("--runner", help="llama-completion or llama-bench executable")
    cal.add_argument("--ctx-size", type=int, default=2048)
    cal.add_argument("--n-predict", type=int, default=128)
    cal.add_argument("--timeout-sec", type=float, default=600)
    cal.add_argument(
        "--out",
        type=Path,
        help="flag-profile store (default: ~/.tierwiseai/profiles.json or $TIERWISE_PROFILE_STORE)",
    )
    cal.add_argument("--dry-run", action="store_true", help="print the candidate matrix and do not run it")
    cal.add_argument(
        "--include-load-none",
        action="store_true",
        help="probe --load-mode none even when RAM headroom is tight",
    )
    cal.add_argument(
        "--test-moe-cache",
        action="store_true",
        help="probe a MoE cache even when leftover VRAM is under 1024 MiB",
    )
    cal.add_argument("--optimize", choices=["gen", "prompt", "wall"], default="gen")
    cal.add_argument("--help-file", type=Path, help="llama.cpp --help text, instead of running the binary")
    cal.add_argument("--prompt", default="The capital of France is")
    cal.set_defaults(func=_cmd_calibrate)

    inspect = sub.add_parser("inspect", help="summarize expert tensors in a GGUF")
    inspect.add_argument("model", type=Path)
    inspect.add_argument("-o", "--output", type=Path)
    inspect.set_defaults(func=_cmd_inspect)

    repack = sub.add_parser("repack", help="permute experts hot-first and split hot/cold tensors")
    repack.add_argument("--model", type=Path, required=True)
    repack.add_argument("--profile", type=Path, required=True)
    repack.add_argument("-o", "--output", type=Path, required=True)
    repack.add_argument(
        "--hot-coverage",
        type=float,
        default=None,
        help=(
            "fraction of expert hits to keep hot on each layer (default 0.80). "
            "Mutually exclusive with --vram-budget-mib."
        ),
    )
    repack.add_argument(
        "--vram-budget-mib",
        type=float,
        default=None,
        help=(
            "pack the hottest experts into this many MiB, after --vram-reserve-mib "
            "and any draft reservation. Mutually exclusive with --hot-coverage."
        ),
    )
    repack.add_argument(
        "--vram-reserve-mib",
        type=float,
        default=768,
        help=(
            "MiB held back for the KV cache and CUDA graph scratch (default 768). "
            "Counted in the VRAM budget and in estimated_gpu_mib."
        ),
    )
    repack.add_argument(
        "--draft-model",
        type=Path,
        default=None,
        help="draft GGUF. Header tensor bytes plus a KV/scratch margin are reserved",
    )
    repack.add_argument(
        "--draft-vram-mib",
        type=float,
        default=None,
        help="reserve this many MiB for a draft model instead of measuring --draft-model",
    )
    repack.add_argument(
        "--draft-max",
        type=int,
        default=1,
        help="speculative batch size for the cold-expert estimate only. Default 1 does not draft",
    )
    repack.add_argument(
        "--ranking-mode",
        choices=("per-layer", "global"),
        default="per-layer",
        help=(
            "per-layer (default) keeps the same hot fraction on every layer. "
            "A --vram-budget-mib pack stays the weight-per-byte packer. "
            "global ranks (layer, expert) pairs by profile activation so hotter "
            "layers receive more of a fixed slot fraction or VRAM budget, "
            "within per-layer bounds."
        ),
    )
    repack.add_argument("--report", type=Path, help="write the repack JSON summary to this path")
    add_receipt_args(repack)
    repack.set_defaults(func=_cmd_repack)

    seed = sub.add_parser("cache-seed", help="write a MoE cache seed file from a profile")
    seed.add_argument("--profile", type=Path, required=True)
    seed.add_argument("-o", "--output", type=Path, required=True)
    seed.add_argument("--hot-coverage", type=float, default=0.80)
    seed.set_defaults(func=_cmd_seed)

    profile = sub.add_parser("profile", help="task profiles and learning mode")
    prof_sub = profile.add_subparsers(dest="profile_cmd", required=True)
    task = prof_sub.add_parser("task", help="imatrix counts or an MCT1 trace")
    task.add_argument(
        "--prompts",
        help=(
            "AA suite id (coding, math, science, agentic, reasoning, "
            "terminal_sysadmin, writing), a legacy pack name, a custom stem, "
            "or a path to a prompt file"
        ),
    )
    task.add_argument(
        "--prompt-dir",
        type=Path,
        action="append",
        help="extra folder of .txt prompt files. The file stem is the domain id.",
    )
    task.add_argument("--imatrix", type=Path)
    task.add_argument("--trace", type=Path)
    task.add_argument("--model", type=Path)
    task.add_argument("--llama-imatrix", default="llama-imatrix")
    task.add_argument("--name", default="task")
    task.add_argument("-o", "--output", type=Path)
    add_receipt_args(task)
    task.set_defaults(func=_cmd_profile_task)

    prompts_cmd = sub.add_parser("prompts", help="list the AA domain suite and custom prompt files")
    prompts_cmd.add_argument(
        "--prompt-dir",
        type=Path,
        action="append",
        help="extra folder of .txt prompt files to list beside the AA suite",
    )
    prompts_cmd.add_argument("--json", action="store_true")
    prompts_cmd.set_defaults(func=_cmd_prompts)

    learn = prof_sub.add_parser("learn", help="EMA counters and an idle replan proposal")
    learn.add_argument("--trace", type=Path, required=True)
    learn.add_argument("--state", type=Path)
    learn.add_argument("--plan", type=Path, help="current plan.json, used as the incumbent placement")
    learn.add_argument("--idle", action="store_true")
    learn.add_argument("--half-life", type=float, default=50_000)
    learn.add_argument("-o", "--output", type=Path, required=True)
    learn.set_defaults(func=_cmd_learn)

    plan = sub.add_parser("plan", help="emit a llama-server command")
    plan.add_argument("--mock", action="store_true")
    plan.add_argument("--hardware", type=Path)
    plan.add_argument("--model", type=Path)
    plan.add_argument("--profile", type=Path)
    plan.add_argument("--calibration", type=Path)
    plan.add_argument("-o", "--output", type=Path)
    _add_plan_flags(plan)
    _add_calibrated_flags(plan)
    plan.add_argument("--heatmap", type=Path, help="optional expert heatmap JSON to attach")
    plan.add_argument(
        "--domain",
        help="heatmap domain, or a blend such as physics=0.6,code=0.4",
    )
    plan.add_argument(
        "--moe-cache-seed",
        type=Path,
        help="seed file passed through as llama-server --moe-cache-seed",
    )
    plan.add_argument(
        "--fast-interactive",
        action="store_true",
        help="opt-in: --load-mode mmap plus draft-mtp 2 with the MTP experts on CPU (repacked Qwen4 on llama-server)",
    )
    plan.add_argument(
        "--expert-mib",
        type=float,
        help="per-expert footprint when --heatmap is set (default: derive from the model)",
    )
    plan.set_defaults(func=_cmd_plan)

    serve = sub.add_parser("serve", help="dry-run or describe supervision of one server")
    serve.add_argument("--plan", type=Path, required=True)
    serve.add_argument("--dry-run", action="store_true", default=True)
    serve.add_argument("-o", "--output", type=Path)
    serve.add_argument(
        "--fast-interactive",
        action="store_true",
        help=(
            "opt-in preset for a repacked Qwen4 GGUF on llama-server: --load-mode mmap, and "
            "--spec-type draft-mtp --spec-draft-n-max 2 with the MTP block's experts on CPU. "
            "Without it, serve prints the plan unchanged."
        ),
    )
    serve.add_argument(
        "--mtp-block",
        type=int,
        action="append",
        help="NextN block index for --fast-interactive (default: plan model metadata, else read --model, else 40 for qwen4exp)",
    )
    serve.add_argument("--model", type=Path, help="GGUF whose header names the MTP block, for --fast-interactive")
    serve.set_defaults(func=_cmd_serve)

    ab = sub.add_parser(
        "spec-ab",
        help="opt-in A/B: repacked llama-server with and without --spec-type draft-mtp (and load modes)",
    )
    ab.add_argument("--runner", default="llama-server", help="llama-server executable (llama-completion cannot draft on b13104)")
    ab.add_argument("--model", required=True, help="repacked shard 1 GGUF (a bench repack kept with -KeepRepacked)")
    ab.add_argument("--ple", help="PLE shard passed as --ple, for split Qwen4 files")
    ab.add_argument("--prompt-file", type=Path, required=True)
    ab.add_argument("--n-predict", type=int, default=256)
    ab.add_argument("--repeats", type=int, default=2)
    ab.add_argument("--draft-n", default="1,2", help="comma list of --spec-draft-n-max values (capped at 2, 0 is ignored)")
    ab.add_argument(
        "--load-mode",
        default="none",
        help="comma list. Each gets a control run; MTP variants use the first. 'none,mmap' A/Bs the cold-load cost",
    )
    ab.add_argument("--mtp-block", type=int, action="append", help="NextN block index (default: read from the GGUF header)")
    ab.add_argument(
        "--mtp-experts",
        choices=["cpu", "gpu"],
        default="cpu",
        help="cpu keeps the ~566 MiB MTP experts out of VRAM (repack does not budget them). gpu leaves them on the card",
    )
    ab.add_argument("--ctx", type=int, default=2048)
    ab.add_argument("--host", default="127.0.0.1")
    ab.add_argument("--port", type=int, default=0, help="0 picks a free port")
    ab.add_argument("--ready-timeout", type=float, default=300.0)
    ab.add_argument("--no-warmup", action="store_true")
    ab.add_argument("--server-arg", action="append", default=[], help="extra llama-server argument (repeatable)")
    ab.add_argument("--log-dir", type=Path)
    ab.add_argument("--dry-run", action="store_true", help="print the commands and exit without starting anything")
    ab.add_argument("-o", "--output", type=Path)
    ab.add_argument("--domain", default=None, help="label for this prompt, such as math or coding")
    ab.add_argument(
        "--require-text-stable",
        action="store_true",
        help=(
            "fail the gate (exit 1) when an MTP variant's greedy repeats disagree. "
            "Off by default, so a text_stable false result still exits 0."
        ),
    )
    ab.add_argument(
        "--require-stable-domains",
        default="",
        help="comma list of --domain values that must be text-stable. Requires --domain.",
    )
    add_receipt_args(ab)
    ab.set_defaults(func=_cmd_spec_ab)

    qg = sub.add_parser(
        "quality-gate",
        help="delta NLL / perplexity of a smaller quant against a reference GGUF, per domain (llama-perplexity)",
    )
    qg.add_argument(
        "--runner",
        default="llama-perplexity",
        help="llama-perplexity executable. llama-server, llama-completion and llama-cli cannot score a fixed text",
    )
    qg.add_argument("--baseline", help="reference GGUF shard 1 (for example the UD-Q4_K_M file)")
    qg.add_argument(
        "--reference-json",
        type=Path,
        help="a quality-gate -o file with the baseline already scored (same corpus, --ctx and --chunks), instead of --baseline",
    )
    qg.add_argument("--candidate", action="append", default=[], help="GGUF shard 1 to judge (repeatable)")
    qg.add_argument("--ple", action="append", default=[], help="PLE shard for every model (the Unsloth Qwen4 shard 2 is byte-identical across quants)")
    qg.add_argument("--baseline-ple", action="append", default=[], help="PLE shard for the baseline only")
    qg.add_argument("--candidate-ple", action="append", default=[], help="PLE shard for every candidate (overrides --ple)")
    qg.add_argument("--domains", default="coding,math,reasoning,writing,agentic")
    qg.add_argument("--no-builtin", action="store_true", help="score only --eval-file texts")
    qg.add_argument("--eval-file", action="append", default=[], type=Path, help="extra text to score, for example WikiText-2 wiki.test.raw (repeatable)")
    qg.add_argument("--ctx", type=int, default=512, help="perplexity window; the second half of each window is scored")
    qg.add_argument("--batch", type=int, default=512)
    qg.add_argument("--chunks", type=int, default=0, help="cap on chunks per text, 0 scores all of them")
    qg.add_argument(
        "--offload",
        choices=["fit", "cpu-moe", "none"],
        default="fit",
        help="fit: --fit on, like the bench stock row. cpu-moe: -ngl 99 --n-cpu-moe 99. none: pass no placement flag",
    )
    qg.add_argument("--load-mode", help="passed as --load-mode (auto, none, mmap, mlock, mmap+mlock, dio)")
    qg.add_argument("--max-delta-nll", type=float, default=0.05, help="fail when candidate NLL - baseline NLL is above this many nats per token")
    qg.add_argument("--warn-fraction", type=float, default=0.5, help="warn above this fraction of --max-delta-nll")
    qg.add_argument("--runner-arg", action="append", default=[], help="extra llama-perplexity argument for every model (repeatable)")
    qg.add_argument(
        "--candidate-runner",
        default=None,
        help="llama-perplexity for candidates. Default: --runner. Use this when the candidate is a repacked GGUF and needs the patched binary.",
    )
    qg.add_argument(
        "--baseline-extra",
        action="append",
        default=[],
        help="extra llama-perplexity argument for the baseline only (repeatable). Appended after --runner-arg. Use --offload none when this side's placement differs.",
    )
    qg.add_argument(
        "--candidate-extra",
        action="append",
        default=[],
        help="extra llama-perplexity argument for every candidate (repeatable). Appended after --runner-arg.",
    )
    qg.add_argument("--work-dir", type=Path, help="where eval texts and per-run logs go (default: a new temp folder)")
    qg.add_argument("--timeout", type=float, default=3600.0, help="seconds allowed per llama-perplexity run")
    qg.add_argument("--dry-run", action="store_true", help="print the PowerShell commands and exit")
    qg.add_argument("-o", "--output", type=Path)
    qg.add_argument(
        "--kl-runner",
        default=None,
        help=(
            "llama-server for a second pass: KL and top-1 agreement. "
            "b13104 returns logprobs for generated tokens only. "
            "--kl-mode forced teacher-forces corpus prefixes (n_predict 1). "
            "--kl-mode greedy-prefix scores each model's own continuation. "
            "llama-perplexity stays --runner. Omit this to keep the delta-NLL-only gate."
        ),
    )
    qg.add_argument(
        "--kl-logits",
        type=Path,
        default=None,
        help="tierwise.kl_logits/1 file with baseline and candidate distributions, instead of --kl-runner",
    )
    qg.add_argument("--kl-topk", type=int, default=10, help="top-k logprobs requested from llama-server (default 10)")
    qg.add_argument(
        "--kl-endpoint",
        choices=["v1", "completion"],
        default="completion",
        help=(
            "completion is /completion with n_probs and n_predict at least 1. "
            "v1 is /v1/completions with logprobs and max_tokens at least 1. "
            "b13104 echo and n_predict 0 return no prompt logprobs."
        ),
    )
    qg.add_argument(
        "--kl-mode",
        choices=["forced", "greedy-prefix"],
        default=None,
        help=(
            "forced (default with --kl-runner): teacher-forced corpus prefixes. "
            "greedy-prefix: each model's own temperature-0 continuation. "
            "The report and the receipt name the mode. Not valid with --kl-logits."
        ),
    )
    qg.add_argument(
        "--kl-max-positions",
        type=int,
        default=128,
        help="logprob positions per domain. 0 scores every forced prefix that fits in --ctx, or 128 greedy tokens.",
    )
    qg.add_argument(
        "--max-kl",
        type=float,
        default=0.10,
        help="fail when mean forced-token KL is above this many nats (policy default 0.10, not a measurement)",
    )
    qg.add_argument(
        "--min-top1",
        type=float,
        default=0.90,
        help="fail when top-1 token agreement is below this fraction (policy default 0.90, not a measurement)",
    )
    qg.add_argument("--kl-server-arg", action="append", default=[], help="extra llama-server argument for both KL sides (repeatable)")
    qg.add_argument(
        "--kl-baseline-arg",
        action="append",
        default=[],
        help="extra llama-server argument for the KL baseline only (repeatable), for example --fit on",
    )
    qg.add_argument(
        "--kl-candidate-arg",
        action="append",
        default=[],
        help="extra llama-server argument for the KL candidate only (repeatable), for example -ngl 99 --fit off -ot",
    )
    qg.add_argument("--kl-ready-timeout", type=float, default=300.0, help="seconds to wait for the KL server")
    add_receipt_args(qg)
    qg.set_defaults(func=_cmd_quality_gate)

    bench = sub.add_parser("bench", help="write baseline, contiguous, and tuned commands")
    bench.add_argument("--mock", action="store_true")
    bench.add_argument("--hardware", type=Path)
    bench.add_argument("--model", type=Path)
    bench.add_argument("--profile", type=Path)
    bench.add_argument("--llama-bench-json", type=Path, help="optional measured llama-bench JSON to attach")
    bench.add_argument(
        "--session-mode",
        choices=("off", "abba", "abba+baab"),
        default="off",
        help=(
            "opt-in alternating session. abba runs A B B A. abba+baab appends B A A B. "
            "off (default) writes the three cost-model commands only."
        ),
    )
    bench.add_argument("--config-a", default=None, help="scenario name for session config A")
    bench.add_argument("--config-b", default=None, help="scenario name for session config B")
    bench.add_argument(
        "--measurements",
        type=Path,
        help="JSON list of per-run timings in session order (gen_tokens_per_second, latency_s, power limits)",
    )
    bench.add_argument(
        "--query-power-limits",
        action="store_true",
        help="read power.limit and enforced.power.limit once via nvidia-smi; missing caps stay empty",
    )
    bench.add_argument("-o", "--output", type=Path, default=Path("bench.json"))
    _add_plan_flags(bench)
    add_receipt_args(bench)
    bench.set_defaults(func=_cmd_bench)

    run = sub.add_parser("run", help="probe, plan, print the llama-server command, dry-run supervision")
    run.add_argument("--mock", action="store_true")
    run.add_argument("--out-dir", type=Path, default=Path("tierwise-out"))
    _add_plan_flags(run)
    _add_calibrated_flags(run)
    run.set_defaults(func=_cmd_run)

    heat = sub.add_parser("heatmap", help="per-domain MoE expert activation heatmaps")
    heat_sub = heat.add_subparsers(dest="heat_cmd", required=True)

    heat_build = heat_sub.add_parser("build", help="aggregate traces into one domain")
    heat_build.add_argument("--domain", required=True, help="domain name, such as physics or code")
    heat_build.add_argument("traces", nargs="*", type=Path, help="JSONL, CSV/TSV, or router trace files")
    heat_build.add_argument("-t", "--trace", action="append", type=Path, help="extra trace file")
    heat_build.add_argument("-o", "--output", type=Path, help="heatmap JSON to write")
    heat_build.add_argument(
        "--into",
        type=Path,
        help="add or replace this domain in an existing heatmap, leaving other domains in place",
    )
    heat_build.add_argument(
        "--per-layer",
        action="store_true",
        help="emit L<layer>.expert_<id> keys when the trace names a layer",
    )
    heat_build.set_defaults(func=_cmd_heatmap_build)

    heat_merge = heat_sub.add_parser("merge", help="combine heatmap JSON files")
    heat_merge.add_argument("heatmaps", nargs="+", type=Path)
    heat_merge.add_argument("-o", "--output", type=Path, required=True)
    heat_merge.add_argument(
        "--replace",
        action="store_true",
        help="replace a whole domain when a later file has the same name",
    )
    heat_merge.set_defaults(func=_cmd_heatmap_merge)

    heat_show = heat_sub.add_parser("show", help="print a heatmap")
    heat_show.add_argument("heatmap", type=Path)
    heat_show.add_argument("--domain", help="show one domain")
    heat_show.add_argument("--json", action="store_true")
    heat_show.set_defaults(func=_cmd_heatmap_show)

    heat_place = heat_sub.add_parser(
        "place",
        help="pack hottest experts into ordered tiers (4080, R9700, RAM, NVMe)",
    )
    heat_place.add_argument("--heatmap", type=Path, required=True)
    heat_place.add_argument("--domain", required=True, help="domain or blend, such as physics=0.6,code=0.4")
    heat_place.add_argument(
        "--tiers",
        help="ordered capacities in GiB, such as 4080:16,r9700:64,ram:200,nvme:1000",
    )
    heat_place.add_argument("--hardware", type=Path, help="hardware.json; used when --tiers is omitted")
    heat_place.add_argument("--expert-mib", type=float, help="bytes each expert occupies, in MiB")
    heat_place.add_argument("--model", type=Path, help="GGUF whose expert tensors set the footprint")
    heat_place.add_argument("--json", action="store_true", help="print the placement JSON")
    heat_place.add_argument("-o", "--output", type=Path, help="write the placement JSON")
    heat_place.set_defaults(func=_cmd_heatmap_place)

    heat_seed = heat_sub.add_parser("export-seed", help="write a --moe-cache-seed file from a heatmap")
    heat_seed.add_argument("--heatmap", type=Path, required=True)
    heat_seed.add_argument("--domain", required=True)
    heat_seed.add_argument("-o", "--output", type=Path, required=True)
    heat_seed.add_argument("--layers", type=int, help="repeat flat expert_<id> keys across this many layers")
    heat_seed.add_argument("--model", type=Path, help="read n_layer from a GGUF when --layers is omitted")
    heat_seed.add_argument(
        "--hot-coverage",
        type=float,
        help="keep the hottest prefix covering this fraction of activation mass, such as 0.8",
    )
    heat_seed.set_defaults(func=_cmd_heatmap_export)

    heat_import = heat_sub.add_parser(
        "import",
        help="merge an MCT1 trace or imatrix GGUF into a per-layer heatmap",
    )
    heat_import.add_argument("--domain", required=True)
    heat_import.add_argument("--input", type=Path, required=True, help="MCT1 trace or imatrix GGUF")
    heat_import.add_argument("--model", required=True, help="GGUF path or file name used to group captures")
    heat_import.add_argument("--bytes", type=int, default=0, help="model file size; the largest model keeps the bare domain name")
    heat_import.add_argument("--capture-root", type=Path, required=True, help="directory of per-model fragments")
    heat_import.add_argument("--into", type=Path, required=True, help="heatmap JSON to rebuild")
    heat_import.set_defaults(func=_cmd_heatmap_import)

    heat_assemble = heat_sub.add_parser(
        "assemble",
        help="rebuild a heatmap JSON from per-model capture fragments",
    )
    heat_assemble.add_argument("--capture-root", type=Path, required=True)
    heat_assemble.add_argument("--into", type=Path, required=True)
    heat_assemble.set_defaults(func=_cmd_heatmap_assemble)

    heat_plan = heat_sub.add_parser(
        "capture-plan",
        help="print the lightweight per-domain capture argv (not a timed run)",
    )
    heat_plan.add_argument("--runner", required=True)
    heat_plan.add_argument("--model", required=True)
    heat_plan.add_argument("--prompt-file", required=True)
    heat_plan.add_argument("--domain", required=True)
    heat_plan.add_argument("--help-file", type=Path, required=True)
    heat_plan.add_argument("--capture-root", type=Path, required=True)
    heat_plan.add_argument("--imatrix", default="", help="llama-imatrix executable, used when the file exists")
    heat_plan.add_argument("--imatrix-help", type=Path, help="llama-imatrix --help text")
    heat_plan.add_argument("--bytes", type=int, default=0)
    heat_plan.add_argument("--force", action="store_true", help="recapture even when a fragment exists")
    heat_plan.add_argument("-o", "--output", type=Path, help="write the plan JSON here")
    heat_plan.set_defaults(func=_cmd_heatmap_capture_plan)

    publish = sub.add_parser(
        "publish-results",
        help="copy a finished bench into benchmarks/runs and refresh the index",
    )
    publish.add_argument("--results", type=Path, required=True, help="directory that contains RESULTS.json")
    publish.add_argument("--repo", type=Path, required=True, help="checkout that receives benchmarks/runs")
    publish.add_argument("--dry-run", action="store_true", help="print the run id and files without writing")
    publish.add_argument(
        "--now",
        default="",
        help="UTC timestamp used when RESULTS.json has no meta.generated_at",
    )
    publish.add_argument(
        "--run-id",
        default="",
        help="folder name to reuse from a dry-run, instead of computing one again",
    )
    publish.set_defaults(func=_cmd_publish_results)

    tel = sub.add_parser("telemetry", help="GPU power, thermal, and efficiency telemetry")
    tel_sub = tel.add_subparsers(dest="telemetry_cmd", required=True)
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

    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(_attach_flag_values(list(argv)))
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


def _file_text(path: Path | None) -> str:
    if path is None:
        return ""
    file = Path(path)
    try:
        if file.is_file() and file.stat().st_size <= 256_000:
            return file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return ""


def _emit_repack_receipt(args: argparse.Namespace, report: dict) -> None:
    from tierwiseai.receipt import emit_receipt, hash_model_file, public_flags, put_artifact, repack_metrics, sha256_file

    if not args.receipt:
        return
    artifacts: dict[str, str] = {}
    methods: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for role, path in (("source_model", args.model), ("output_model", args.output)):
        hashed = hash_model_file(path, args.receipt_hash)
        if hashed:
            put_artifact(artifacts, methods, sizes, role, hashed[0], hashed[1], hashed[2])
    profile = Path(args.profile)
    if profile.is_file():
        put_artifact(artifacts, methods, sizes, "profile", sha256_file(profile), "sha256", profile.stat().st_size)
    if args.draft_model and Path(args.draft_model).is_file():
        hashed = hash_model_file(args.draft_model, args.receipt_hash)
        if hashed:
            put_artifact(artifacts, methods, sizes, "draft_model", hashed[0], hashed[1], hashed[2])
    emit_receipt(
        args,
        stage="repack",
        command="repack",
        data_classes=["model_weights", "routing_profile"],
        artifacts=artifacts,
        flags=public_flags(args),
        metrics=repack_metrics(report),
        hash_methods=methods,
        file_bytes=sizes,
        sensitive=[_file_text(args.profile)],
    )


def _emit_profile_receipt(
    args: argparse.Namespace,
    *,
    status: str,
    written: bool,
    name: str,
    n_layers: int | None,
    output: Path | None,
    source_path: Path | None,
    sensitive: str,
) -> None:
    from tierwiseai.receipt import emit_receipt, hash_model_file, profile_metrics, public_flags, put_artifact, sha256_file

    if not args.receipt:
        return
    artifacts: dict[str, str] = {}
    methods: dict[str, str] = {}
    sizes: dict[str, int] = {}
    if source_path and Path(source_path).is_file():
        put_artifact(
            artifacts, methods, sizes, "corpus", sha256_file(source_path), "sha256", Path(source_path).stat().st_size
        )
    if output and Path(output).is_file():
        put_artifact(artifacts, methods, sizes, "profile", sha256_file(output), "sha256", Path(output).stat().st_size)
    if getattr(args, "model", None):
        hashed = hash_model_file(args.model, args.receipt_hash)
        if hashed:
            put_artifact(artifacts, methods, sizes, "source_model", hashed[0], hashed[1], hashed[2])
    if not artifacts:
        from tierwiseai.receipt import sha256_bytes

        put_artifact(artifacts, methods, sizes, "flags", sha256_bytes(b"tierwise.profile.no-input.v1"), "sha256")
    emit_receipt(
        args,
        stage="profile",
        command="profile",
        data_classes=["routing_profile", "eval_corpus"],
        artifacts=artifacts,
        flags=public_flags(args),
        metrics=profile_metrics(status=status, written=written, name=name, n_layers=n_layers),
        hash_methods=methods,
        file_bytes=sizes,
        sensitive=[sensitive],
    )


def _emit_bench_receipt(args: argparse.Namespace, rows: list[dict], model, *, mock: bool, session: dict | None = None) -> None:
    from tierwiseai.receipt import (
        MOCK_MODEL_METHOD,
        bench_metrics,
        emit_receipt,
        hash_model_file,
        mock_model_digest,
        public_flags,
        put_artifact,
        sha256_file,
    )

    if not args.receipt:
        return
    artifacts: dict[str, str] = {}
    methods: dict[str, str] = {}
    sizes: dict[str, int] = {}
    if mock:
        put_artifact(artifacts, methods, sizes, "source_model", mock_model_digest(model), MOCK_MODEL_METHOD)
    else:
        hashed = hash_model_file(args.model, args.receipt_hash)
        if hashed:
            put_artifact(artifacts, methods, sizes, "source_model", hashed[0], hashed[1], hashed[2])
    if getattr(args, "profile", None) and Path(args.profile).is_file():
        put_artifact(artifacts, methods, sizes, "profile", sha256_file(args.profile), "sha256", Path(args.profile).stat().st_size)
    emit_receipt(
        args,
        stage="bench",
        command="bench",
        data_classes=["model_weights", "cost_model"],
        artifacts=artifacts,
        flags=public_flags(args),
        metrics=bench_metrics(rows, session=session),
        hash_methods=methods,
        file_bytes=sizes,
    )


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
        ranking_mode=args.ranking_mode,
    )
    text = json_summary(report)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    _emit_repack_receipt(args, report)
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
        _emit_profile_receipt(
            args,
            status="printed_command",
            written=False,
            name=args.name,
            n_layers=None,
            output=None,
            source_path=prompts,
            sensitive=_file_text(prompts),
        )
        return 0
    if args.output:
        save_profile(args.output, profile)
        print(f"wrote {args.output}")
    else:
        print(json_summary(profile.to_dict()))
    source = args.imatrix or args.trace
    _emit_profile_receipt(
        args,
        status="ok",
        written=bool(args.output),
        name=profile.name,
        n_layers=len(profile.layers),
        output=args.output,
        source_path=source,
        sensitive=_file_text(source) if source else "",
    )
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
    required_domains = [part.strip() for part in str(args.require_stable_domains).split(",") if part.strip()]
    if required_domains and not args.domain:
        raise UserFacingError("--require-stable-domains requires --domain")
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
        _emit_spec_ab_receipt(args, result=None, prompt="", dry_run=True)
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
    result["domain"] = args.domain
    result["stability"] = spec_ab.evaluate_stability(
        result["rows"],
        require=bool(args.require_text_stable),
        domain=args.domain,
        required_domains=required_domains,
    )
    print(spec_ab.format_summary(result["summary"]))
    stability = result["stability"]
    if stability["unstable_variants"]:
        names = ", ".join(stability["unstable_variants"])
        if stability["required"]:
            print(f"MTP stability: FAIL ({names})")
        else:
            print(
                f"MTP stability: text_stable false on {names} "
                "(exit 0; pass --require-text-stable to fail the gate)"
            )
    elif any(int(row.get("draft_n") or 0) > 0 for row in result["rows"]):
        print("MTP stability: text_stable true on MTP variants")
    if args.output:
        dump_json(args.output, result)
        print(f"wrote {args.output}")
    code = spec_ab.exit_code(result)
    _emit_spec_ab_receipt(args, result=result, prompt=prompt, dry_run=False)
    return code


def _emit_spec_ab_receipt(args: argparse.Namespace, *, result: dict | None, prompt: str, dry_run: bool) -> None:
    from tierwiseai.receipt import emit_receipt, hash_binary, hash_model_file, public_flags, put_artifact, sha256_file, spec_ab_metrics

    if not args.receipt:
        return
    artifacts: dict[str, str] = {}
    methods: dict[str, str] = {}
    sizes: dict[str, int] = {}
    prompt_path = Path(args.prompt_file)
    if prompt_path.is_file():
        put_artifact(artifacts, methods, sizes, "corpus", sha256_file(prompt_path), "sha256", prompt_path.stat().st_size)
    hashed = hash_model_file(args.model, args.receipt_hash)
    if hashed:
        digest, method_name, size = hashed
        put_artifact(artifacts, methods, sizes, "source_model", digest, method_name, size)
    if args.ple:
        ple = Path(args.ple)
        if ple.is_file():
            put_artifact(artifacts, methods, sizes, "ple", sha256_file(ple), "sha256", ple.stat().st_size)
    binary = hash_binary(args.runner)
    if binary:
        put_artifact(artifacts, methods, sizes, "binary", binary[0], "sha256", binary[1])
    texts = [prompt] if prompt else []
    if result:
        texts.extend(str(row.get("text") or "") for row in result.get("rows") or [])
    emit_receipt(
        args,
        stage="spec_ab",
        command="spec-ab",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags=public_flags(args),
        metrics=spec_ab_metrics(result or {}, dry_run=dry_run),
        hash_methods=methods,
        file_bytes=sizes,
        sensitive=texts,
    )


def _cmd_quality_gate(args: argparse.Namespace) -> int:
    from tierwiseai import quality_gate as qg

    if bool(args.baseline) == bool(args.reference_json):
        raise UserFacingError("pass exactly one of --baseline and --reference-json")
    if args.ctx < 64 or args.batch < 1 or args.chunks < 0:
        raise UserFacingError("--ctx must be at least 64, --batch at least 1 and --chunks at least 0")
    if args.max_delta_nll <= 0 or not 0 < args.warn_fraction <= 1:
        raise UserFacingError("--max-delta-nll must be above 0 and --warn-fraction in (0, 1]")
    if args.max_kl <= 0 or not 0 < args.min_top1 <= 1:
        raise UserFacingError("--max-kl must be above 0 and --min-top1 in (0, 1]")
    if args.kl_topk < 1:
        raise UserFacingError("--kl-topk must be at least 1")
    if args.kl_max_positions < 0:
        raise UserFacingError("--kl-max-positions must be at least 0")
    if bool(args.kl_runner) and bool(args.kl_logits):
        raise UserFacingError("pass only one of --kl-runner and --kl-logits")
    if args.kl_mode and not args.kl_runner:
        raise UserFacingError("--kl-mode is the llama-server pass. Pass --kl-runner, or omit --kl-mode with --kl-logits.")
    if args.candidate_runner:
        qg.check_runner(args.candidate_runner)
    if args.kl_runner and args.reference_json:
        raise UserFacingError(
            "--kl-runner scores both GGUFs and needs --baseline. "
            "Use --kl-logits with --reference-json when the baseline distributions are already saved."
        )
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
        candidates.append(
            qg.ModelSpec(
                label,
                path,
                list(args.candidate_ple) or shared,
                runner=args.candidate_runner,
                extra=list(args.candidate_extra),
            )
        )
    if baseline is not None:
        baseline.extra = list(args.baseline_extra)
    work_dir = args.work_dir or Path("quality-gate-work")
    settings = dict(ctx=args.ctx, batch=args.batch, chunks=args.chunks, offload=args.offload, load_mode=args.load_mode, extra=args.runner_arg)
    if args.dry_run:
        try:
            lines = qg.dry_run_lines(args.runner, ([baseline] if baseline else []) + candidates, sets, work_dir, **settings)
        except ValueError as exc:
            raise UserFacingError(str(exc)) from exc
        if args.kl_runner:
            from tierwiseai.logprobs import KL_MODE_FORCED, build_kl_server_argv

            kl_mode = args.kl_mode or KL_MODE_FORCED
            for spec in ([baseline] if baseline else []) + candidates:
                kl_argv = build_kl_server_argv(
                    args.kl_runner,
                    spec.path,
                    ple=spec.ple,
                    ctx=args.ctx,
                    extra=_kl_server_extra(args, spec, baseline),
                )
                lines.append(f"# kl {spec.label} mode={kl_mode}")
                lines.append("# " + qg.ps_command(kl_argv))
        for line in lines:
            print(line)
        _emit_quality_receipt(args, sets=sets, result=None, dry_run=True, baseline=baseline, candidates=candidates)
        return 0
    qg.check_runner_exists(args.runner)
    if args.candidate_runner:
        qg.check_runner_exists(args.candidate_runner)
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
            max_kl=args.max_kl,
            min_top1=args.min_top1,
            on_progress=_save,
            **settings,
        )
    except ValueError as exc:
        raise UserFacingError(str(exc)) from exc
    from tierwiseai.exit_codes import EXIT_RUNTIME

    if candidates and (args.kl_runner or args.kl_logits) and qg.exit_code(result) != EXIT_RUNTIME:
        _attach_quality_kl(args, result, sets, baseline, candidates, work_dir)
    for model in result["models"]:
        overall = model.get("overall", {})
        bad = [name for name, d in model["domains"].items() if d.get("status") != "ok"]
        if bad:
            print(f"warning: {model['label']}: llama-perplexity failed on {', '.join(bad)}; see the logs in {work_dir}", file=sys.stderr)
            for name in bad:
                detail = model["domains"][name].get("error")
                if detail:
                    print(f"warning: {model['label']}/{name}: {detail}", file=sys.stderr)
        elif overall.get("status") == "ok":
            print(f"{model['label']}: mean NLL {overall['mean_nll']:.4f}, PPL {overall['ppl']:.4f}, {overall['tokens_scored']} tokens scored")
    for cmp in result["comparisons"]:
        print()
        print(qg.format_comparison(cmp))
    if args.output:
        dump_json(args.output, result)
        print(f"wrote {args.output}")
    _emit_quality_receipt(args, sets=sets, result=result, dry_run=False, baseline=baseline, candidates=candidates)
    return qg.exit_code(result)


def _kl_server_extra(args: argparse.Namespace, spec, baseline) -> list[str]:
    side = args.kl_baseline_arg if spec is baseline else args.kl_candidate_arg
    return list(args.kl_server_arg) + list(side)


def _attach_quality_kl(args: argparse.Namespace, result: dict, sets, baseline, candidates, work_dir: Path) -> None:
    from tierwiseai import quality_gate as qg
    from tierwiseai.logprobs import KL_MODE_FORCED, KL_MODE_LOGITS, collect_from_server, load_kl_logits

    kl_by: dict[str, dict] = {}
    kl_mode = args.kl_mode or KL_MODE_FORCED
    if args.kl_logits:
        loaded = load_kl_logits(args.kl_logits)
        modes = {str(pack.get("kl_mode") or KL_MODE_LOGITS) for pack in loaded.values()}
        kl_mode = modes.pop() if len(modes) == 1 else KL_MODE_LOGITS
        for label, pack in loaded.items():
            kl_by[label] = {"status": "ok", "kl_mode": pack.get("kl_mode") or kl_mode, "domains": pack["domains"]}
    else:
        for spec in ([baseline] if baseline else []) + list(candidates):
            safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in spec.label)
            collected = collect_from_server(
                args.kl_runner,
                spec.path,
                [(item.name, item.text) for item in sets],
                ple=spec.ple,
                ctx=args.ctx,
                endpoint=args.kl_endpoint,
                topk=args.kl_topk,
                extra=_kl_server_extra(args, spec, baseline),
                ready_timeout_s=args.kl_ready_timeout,
                request_timeout_s=args.timeout,
                log_dir=work_dir / f"kl-{safe}",
                mode=args.kl_mode or KL_MODE_FORCED,
                max_positions=args.kl_max_positions,
            )
            kl_by[spec.label] = collected
            if collected.get("status") != "ok":
                detail = collected.get("error")
                if not detail:
                    failed = [
                        str(row.get("error") or "empty response")
                        for row in (collected.get("domains") or {}).values()
                        if row.get("status") != "ok"
                    ]
                    detail = failed[0] if failed else "empty response"
                print(
                    f"warning: KL logprobs for {spec.label} were not scored ({detail})",
                    file=sys.stderr,
                )
    qg.apply_kl(
        result,
        kl_by,
        max_kl=args.max_kl,
        min_top1=args.min_top1,
        warn_fraction=args.warn_fraction,
        kl_mode=kl_mode,
    )


def _emit_quality_receipt(args, *, sets, result, dry_run: bool, baseline, candidates) -> None:
    from tierwiseai import quality_gate as qg
    from tierwiseai.receipt import (
        CORPUS_FINGERPRINT_METHOD,
        emit_receipt,
        hash_binary,
        hash_model_file,
        public_flags,
        put_artifact,
        quality_gate_metrics,
        sha256_file,
    )

    if not getattr(args, "receipt", None):
        return
    artifacts: dict[str, str] = {}
    methods: dict[str, str] = {}
    sizes: dict[str, int] = {}
    fingerprint = (
        result.get("corpus_fingerprint")
        if result
        else qg.corpus_fingerprint(sets, ctx=args.ctx, chunks=args.chunks)
    )
    if fingerprint:
        put_artifact(artifacts, methods, sizes, "corpus", fingerprint, CORPUS_FINGERPRINT_METHOD)
    specs = ([baseline] if baseline else []) + list(candidates)
    for index, spec in enumerate(specs):
        if spec is None:
            continue
        role = "source_model" if index == 0 and baseline is not None else "candidate_model"
        hashed = hash_model_file(spec.path, args.receipt_hash)
        if hashed:
            put_artifact(artifacts, methods, sizes, role, hashed[0], hashed[1], hashed[2])
        for ple in spec.ple:
            ple_path = Path(ple)
            if ple_path.is_file():
                put_artifact(artifacts, methods, sizes, "ple", sha256_file(ple_path), "sha256", ple_path.stat().st_size)
    binary = hash_binary(args.runner)
    if binary:
        put_artifact(artifacts, methods, sizes, "binary", binary[0], "sha256", binary[1])
    if args.candidate_runner and args.candidate_runner != args.runner:
        cand_bin = hash_binary(args.candidate_runner)
        if cand_bin:
            put_artifact(artifacts, methods, sizes, "candidate_binary", cand_bin[0], "sha256", cand_bin[1])
    if args.kl_runner:
        kl_binary = hash_binary(args.kl_runner)
        if kl_binary:
            put_artifact(artifacts, methods, sizes, "kl_binary", kl_binary[0], "sha256", kl_binary[1])
    emit_receipt(
        args,
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags=public_flags(args),
        metrics=quality_gate_metrics(result or {}, dry_run=dry_run),
        hash_methods=methods,
        file_bytes=sizes,
        sensitive=[item.text for item in sets],
    )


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
    session = _bench_session(args, rows)
    payload = report(rows, executed=False, session=session)
    write_report(args.output, payload)
    print(payload["note"])
    for row in rows:
        print(f"{row['name']}: estimated_expert_us_per_token={row['estimated_expert_us_per_token']:.1f} (estimate)")
    if session is not None:
        print(f"session {session['mode']}: order {' '.join(session['order'])}")
        delta = session["deltas"]["gen_tok_s_mean"]
        if delta is not None:
            print(f"paired gen tok/s delta (B-A): {delta:.3f}")
    print(f"wrote {args.output} and {Path(args.output).with_suffix('.csv')}")
    _emit_bench_receipt(args, rows, model, mock=bool(args.mock), session=session)
    return 0


def _bench_session(args: argparse.Namespace, rows: list[dict]) -> dict | None:
    mode = getattr(args, "session_mode", "off") or "off"
    if mode == "off":
        return None
    from tierwiseai.bench import run_alternating_session

    by_name = {str(row.get("name")): row for row in rows}
    if not args.config_a or not args.config_b:
        raise UserFacingError("--session-mode needs --config-a and --config-b scenario names")
    if args.config_a not in by_name or args.config_b not in by_name:
        known = ", ".join(by_name) or "(none)"
        raise UserFacingError(f"--config-a and --config-b must name scenarios ({known})")
    measurements = None
    if args.measurements:
        try:
            loaded = json.loads(Path(args.measurements).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UserFacingError(f"cannot read --measurements: {exc}") from exc
        if isinstance(loaded, dict):
            loaded = loaded.get("runs") or loaded.get("measurements")
        if not isinstance(loaded, list):
            raise UserFacingError("--measurements must be a JSON list of run timings in session order")
        measurements = loaded
    power_limit_w = None
    enforced_power_limit_w = None
    if getattr(args, "query_power_limits", False):
        from tierwiseai.telemetry import query_nvidia_power_limits

        caps = query_nvidia_power_limits()
        power_limit_w = caps.get("power_limit_w")
        enforced_power_limit_w = caps.get("enforced_power_limit_w")
    try:
        return run_alternating_session(
            by_name[args.config_a],
            by_name[args.config_b],
            mode=mode,
            measurements=measurements,
            power_limit_w=power_limit_w,
            enforced_power_limit_w=enforced_power_limit_w,
        )
    except ValueError as exc:
        raise UserFacingError(str(exc)) from exc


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
