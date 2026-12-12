"""Opt-in fast-interactive llama-server preset for a repacked Qwen4 GGUF.

Measured on the RTX 3060 Laptop 6 GiB (docs/PHASE2_SPRINT1.md): `--load-mode mmap`
cut server ready time from 19.66 s to about 5 s, and `--spec-type draft-mtp`
with 2 drafts raised decode from about 28-29 tok/s to about 31-41 tok/s.

It is only ever applied on request (`tierwise serve --fast-interactive` or
`build_plan(..., fast_interactive=True)`). The default plan, `tierwise serve`
and the bench `repacked` command are not touched by this module.
"""

from __future__ import annotations

import shlex

from tierwiseai.planner import clamp_spec_drafts, collapse_ot

COLD_RULE = r"\.weight\.cold$=CPU"
MTP_EXPERT_RULE = r"blk\.{block}\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"
QWEN4_MTP_BLOCK_DEFAULT = 40
FAST_INTERACTIVE_DRAFTS = 2


def mtp_blocks_for_model(model) -> list[int]:
    return [int(i) for i in (getattr(model, "mtp_layers", None) or [])]


def _set_option(argv: list[str], flag: str, value: str) -> list[str]:
    out = list(argv)
    if flag in out and out.index(flag) + 1 < len(out):
        out[out.index(flag) + 1] = value
        return out
    return out + [flag, value]


def _drop_option(argv: list[str], flag: str) -> list[str]:
    out = list(argv)
    while flag in out:
        i = out.index(flag)
        del out[i : i + 2]
    return out


def fast_interactive_argv(
    argv: list[str],
    *,
    mtp_blocks: list[int] | None,
    drafts: int = FAST_INTERACTIVE_DRAFTS,
    warnings: list[str] | None = None,
) -> tuple[list[str], dict]:
    """Return the argv with the preset applied, plus a description of what changed.

    An empty `mtp_blocks` means the model has no NextN block: mmap only, no drafting.
    """
    warnings = warnings if warnings is not None else []
    out = _set_option(list(argv), "--load-mode", "mmap")
    blocks = list(mtp_blocks or [])
    n = clamp_spec_drafts(int(drafts), warnings) or 0
    if blocks and n > 0:
        rules = [MTP_EXPERT_RULE.format(block=b) for b in blocks]
        if "-ot" in out and out.index("-ot") + 1 < len(out):
            i = out.index("-ot")
            existing = out[i + 1].split(",")
            out[i + 1] = ",".join(existing + [r for r in rules if r not in existing])
        else:
            out += ["-ot", ",".join(rules)]
        out = collapse_ot(out)
        out = _drop_option(out, "--spec-type")
        out = _drop_option(out, "--spec-draft-n-max")
        out += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]
    else:
        n = 0
        if not blocks:
            warnings.append(
                "fast-interactive: no NextN/MTP block is known for this model, so only "
                "--load-mode mmap was applied and drafting stays off."
            )
    drafting = bool(blocks and n > 0)
    info = {
        "enabled": True,
        "load_mode": "mmap",
        "mtp_blocks": blocks,
        "spec_draft_n_max": n if drafting else 0,
        "mtp_experts": "cpu" if drafting else None,
        "repacked_model": looks_repacked(argv),
    }
    return out, info


def looks_repacked(argv: list[str]) -> bool:
    if "-ot" not in argv or argv.index("-ot") + 1 >= len(argv):
        return False
    return COLD_RULE in argv[argv.index("-ot") + 1].split(",")


def apply_fast_interactive(
    plan: dict,
    *,
    mtp_blocks: list[int] | None,
    drafts: int = FAST_INTERACTIVE_DRAFTS,
) -> dict:
    """Copy of `plan` with the preset applied. The input plan is not modified."""
    warnings = list(plan.get("warnings") or [])
    argv, info = fast_interactive_argv(
        list(plan.get("argv") or []), mtp_blocks=mtp_blocks, drafts=drafts, warnings=warnings
    )
    out = dict(plan)
    out["argv"] = argv
    out["command"] = shlex.join(argv)
    out["load_mode"] = "mmap"
    if info["spec_draft_n_max"]:
        out["spec_draft_n_max"] = info["spec_draft_n_max"]
    out["fast_interactive"] = info
    if not info["repacked_model"]:
        warnings.append(
            "fast-interactive was measured only on a repacked GGUF (-ot .weight.cold$=CPU). "
            "This command does not look like one, so its speed and VRAM are unverified."
        )
    if info["spec_draft_n_max"]:
        warnings.append(
            "MTP drafting did not repeat the same greedy text on this GPU (math and coding A/B runs "
            "reported text_stable false). Keep the default plan when a repeated launch should match."
        )
    out["warnings"] = warnings
    return out
