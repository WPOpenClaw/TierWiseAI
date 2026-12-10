"""Shape ``repacked-draft`` rows for the Windows bench summary.

Parsing and labeling stay here so a draft log can be turned into RESULTS
fields without starting llama.cpp. The timed loop still lives in ``bench.ps1``.
"""

from __future__ import annotations

import re

# Word boundaries keep "acceptance" from matching "accepted", and keep "-md"
# from matching the tail of a longer flag.
_DRAFTED = re.compile(
    r"(?:n_drafted|(?<![A-Za-z])drafted)(?![A-Za-z])(?:\s+tokens)?\s*(?:=|:)?\s*(\d+)",
    re.IGNORECASE,
)
_ACCEPTED = re.compile(
    r"(?:n_accept(?:ed)?|(?<![A-Za-z])accepted)(?![A-Za-z])(?:\s+tokens)?\s*(?:=|:)?\s*(\d+)",
    re.IGNORECASE,
)
_RATE = re.compile(
    r"accept(?:ance)?(?:\s+rate)?\s*(?:=|:)\s*([\d.]+)\s*(%?)",
    re.IGNORECASE,
)


def _last_int(pattern: re.Pattern[str], text: str) -> int | None:
    found = list(pattern.finditer(text))
    if not found:
        return None
    return int(found[-1].group(1))


def parse_draft_acceptance(text: str) -> dict:
    """Pull drafted, accepted, and acceptance rate out of a llama log.

    Missing stats stay ``None``. When both counts are present the rate is
    ``accepted / drafted``. A printed percent is used only when a count is
    missing. The rate is a fraction in ``0..1`` when it came from a percent.
    """
    body = text or ""
    drafted = _last_int(_DRAFTED, body)
    accepted = _last_int(_ACCEPTED, body)
    rate = None
    rates = list(_RATE.finditer(body))
    if rates:
        value = float(rates[-1].group(1))
        percent = rates[-1].group(2) == "%" or value > 1.0
        rate = value / 100.0 if percent else value
    if drafted is not None and accepted is not None and drafted > 0:
        rate = accepted / float(drafted)
    return {
        "drafted": drafted,
        "accepted": accepted,
        "acceptance_rate": rate,
    }


def draft_mode_label(row: dict) -> str | None:
    """Markdown label for a ``repacked-draft`` row. Other modes return ``None``."""
    if str(row.get("mode") or "") != "repacked-draft":
        return None
    extras: list[str] = []
    if row.get("draft_max") is not None:
        try:
            extras.append(f"k={int(row['draft_max'])}")
        except (TypeError, ValueError):
            pass
    rate = row.get("acceptance_rate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        extras.append(f"accept {float(rate):.2f}")
    if not extras:
        return "repacked-draft"
    return "repacked-draft (" + ", ".join(extras) + ")"


def _flag_present(help_text: str, flag: str) -> bool:
    """True when ``flag`` is listed on a help line that does not mark it removed.

    llama.cpp b13104 still lists ``--draft, --draft-n, --draft-max`` under
    speculative params, but only to say "the argument has been removed".
    Passing it aborts the run, so a removed flag counts as absent.
    """
    pattern = re.compile(rf"(?<![\w-]){re.escape(flag)}(?![\w-])")
    lines = (help_text or "").splitlines()
    for index, line in enumerate(lines):
        if not pattern.search(line):
            continue
        tail = " ".join(lines[index : index + 2]).lower()
        if "has been removed" in tail or "argument removed" in tail:
            continue
        return True
    return False


# b13104 registers speculative flags for llama-cli, llama-server, and
# llama-speculative only (LLAMA_EXAMPLE_CLI / SERVER / SPECULATIVE).
# llama-completion (LLAMA_EXAMPLE_COMPLETION) has none of them.
NO_SPEC_REASON = (
    "runner --help lists neither -md nor --spec-draft-model. llama.cpp b13104 registers "
    "speculative-decoding flags (-md/--spec-draft-model, --spec-type draft-dflash, "
    "--spec-draft-n-max) for llama-cli, llama-server, and llama-speculative, not for "
    "llama-completion, so a DFlash or other draft model cannot run on this runner"
)


def draft_runner_flags(help_text: str) -> dict:
    """Exact draft flags this binary's ``--help`` actually lists.

    ``-md`` is preferred over ``--model-draft`` when both appear, because the
    bench passes the short flag. A flag that is absent is ``None`` and must
    not be put on the command line.
    """
    text = help_text or ""
    if _flag_present(text, "-md"):
        model = "-md"
    elif _flag_present(text, "--spec-draft-model"):
        model = "--spec-draft-model"
    elif _flag_present(text, "--model-draft"):
        model = "--model-draft"
    else:
        model = None
    if _flag_present(text, "-ngld"):
        ngl = "-ngld"
    elif _flag_present(text, "--spec-draft-ngl"):
        ngl = "--spec-draft-ngl"
    elif _flag_present(text, "--n-gpu-layers-draft"):
        ngl = "--n-gpu-layers-draft"
    elif _flag_present(text, "--gpu-layers-draft"):
        ngl = "--gpu-layers-draft"
    else:
        ngl = None
    # b13104 renamed --draft-max to --spec-draft-n-max and made the old name fail.
    if _flag_present(text, "--spec-draft-n-max"):
        draft_max = "--spec-draft-n-max"
    elif _flag_present(text, "--draft-max"):
        draft_max = "--draft-max"
    elif _flag_present(text, "--draft-n-max"):
        draft_max = "--draft-n-max"
    else:
        draft_max = None
    return {
        "model_draft": model,
        "gpu_layers_draft": ngl,
        "draft_max": draft_max,
    }


def draft_invocation(
    help_text: str,
    draft_model: str,
    draft_max: int,
    *,
    gpu_layers: int = 99,
) -> dict:
    """Argv tail for one ``repacked-draft`` run, or a skip reason.

    Only flags named in ``help_text`` are returned.
    """
    flags = draft_runner_flags(help_text)
    if not flags["model_draft"]:
        return {
            "supported": False,
            "argv": [],
            "reason": NO_SPEC_REASON,
            "omitted_note": "",
            "flags": flags,
        }
    try:
        drafts = int(draft_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"draft_max must be an integer, got {draft_max!r}") from exc
    if drafts < 1:
        raise ValueError(f"draft_max must be at least 1, got {drafts}")
    argv = [flags["model_draft"], str(draft_model)]
    omitted: list[str] = []
    if flags["gpu_layers_draft"]:
        argv += [flags["gpu_layers_draft"], str(int(gpu_layers))]
    else:
        omitted.append("-ngld")
    if flags["draft_max"]:
        argv += [flags["draft_max"], str(drafts)]
    else:
        omitted.append("--draft-max")
    note = ""
    if omitted:
        note = "Omitted unsupported draft flags: " + ", ".join(omitted) + "."
    return {
        "supported": True,
        "argv": argv,
        "reason": "",
        "omitted_note": note,
        "flags": flags,
    }
