#!/usr/bin/env python3
"""Rebuild the built-in tierwise quality-gate eval corpus (src/tierwiseai/data/qg_corpus_*.txt).

The committed .txt files are the source of truth. This script documents how they were
made and lets anyone regenerate them byte-for-byte (fixed seeds, no clock, no network):

  coding     real Python from this repo plus the coding prompt pack
  math       seeded worked solutions whose answers are computed with fractions/ints
  reasoning  seeded deduction puzzles with computed step-by-step solutions
  writing    prose paragraphs picked from README.md and docs/*.md plus the writing pack
  agentic    seeded tool-call transcripts that reuse the agentic tool prompt

Run from the repository root:  python3 scripts/make_quality_corpus.py
"""

from __future__ import annotations

import json
import math
import random
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "tierwiseai"
OUT = SRC / "data"
TARGET_CHARS = 9000


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").strip() + "\n"


def _trim(text: str, limit: int) -> str:
    """Cut at the last line break before limit so no line is split."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > 0 else limit].rstrip() + "\n"


def coding() -> str:
    parts = [_read(SRC / "prompts" / "coding.txt")]
    for name in ("units.py", "io_util.py", "textio.py", "profile.py", "imatrix.py", "learning.py", "trace.py"):
        parts.append(f"# ---- {name} ----\n" + _read(SRC / name))
    return _trim("\n".join(parts), TARGET_CHARS + 1500)


def _frac(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def math_text() -> str:
    rng = random.Random(4242)
    blocks = [_read(SRC / "prompts" / "math.txt")]
    n = 0
    while sum(len(b) for b in blocks) < TARGET_CHARS:
        n += 1
        kind = n % 8
        if kind == 0:
            a, b, c = rng.randint(12, 97), rng.randint(12, 97), rng.randint(3, 19)
            blocks.append(
                f"Problem {n}: Compute {a} * {b} - {c} * {a}.\n"
                f"Solution: Factor out {a}: {a} * ({b} - {c}) = {a} * {b - c} = {a * (b - c)}.\n"
                f"Answer: {a * (b - c)}\n"
            )
        elif kind == 1:
            x, m, k = rng.randint(-9, 15), rng.randint(2, 9), rng.randint(-20, 20)
            rhs = m * x + k
            blocks.append(
                f"Problem {n}: Solve {m}x + ({k}) = {rhs}.\n"
                f"Solution: Subtract ({k}) from both sides: {m}x = {rhs - k}. "
                f"Divide by {m}: x = {x}.\n"
                f"Check: {m} * {x} + ({k}) = {rhs}. It holds.\n"
                f"Answer: x = {x}\n"
            )
        elif kind == 2:
            p, q = Fraction(rng.randint(1, 7), rng.randint(2, 9)), Fraction(rng.randint(1, 7), rng.randint(2, 9))
            s = p + q
            den = p.denominator * q.denominator // math.gcd(p.denominator, q.denominator)
            blocks.append(
                f"Problem {n}: Add {_frac(p)} and {_frac(q)} and reduce.\n"
                f"Solution: The common denominator is {den}. {_frac(p)} = {p.numerator * den // p.denominator}/{den} "
                f"and {_frac(q)} = {q.numerator * den // q.denominator}/{den}. "
                f"The sum is {(p + q).numerator * den // (p + q).denominator}/{den}, which reduces to {_frac(s)}.\n"
                f"Answer: {_frac(s)}\n"
            )
        elif kind == 3:
            price, pct = rng.choice([40, 60, 80, 120, 150, 250, 320]), rng.choice([5, 10, 15, 20, 25, 30, 40])
            off = price * pct / 100
            blocks.append(
                f"Problem {n}: A jacket costs {price} pounds and is reduced by {pct} percent. What is the sale price?\n"
                f"Solution: The discount is {price} * {pct}/100 = {off:g}. The sale price is {price} - {off:g} = {price - off:g}.\n"
                f"Answer: {price - off:g} pounds\n"
            )
        elif kind == 4:
            nn, kk = rng.randint(5, 12), rng.randint(2, 4)
            blocks.append(
                f"Problem {n}: In how many ways can a committee of {kk} be chosen from {nn} people?\n"
                f"Solution: The count is C({nn}, {kk}) = {nn}! / ({kk}! * {nn - kk}!) = {math.comb(nn, kk)}.\n"
                f"Answer: {math.comb(nn, kk)}\n"
            )
        elif kind == 5:
            a, b = rng.randint(24, 300), rng.randint(24, 300)
            g = math.gcd(a, b)
            blocks.append(
                f"Problem {n}: Find the greatest common divisor of {a} and {b}.\n"
                f"Solution: Use the Euclidean algorithm. gcd({a}, {b}) = gcd({b}, {a % b}) ... the last nonzero remainder is {g}. "
                f"So {a} = {g} * {a // g} and {b} = {g} * {b // g}, and {a // g} and {b // g} share no factor.\n"
                f"Answer: {g}\n"
            )
        elif kind == 6:
            r1, r2 = rng.randint(-8, 8), rng.randint(-8, 8)
            b, c = -(r1 + r2), r1 * r2
            blocks.append(
                f"Problem {n}: Find the roots of x^2 + ({b})x + ({c}) = 0.\n"
                f"Solution: Look for two numbers with sum {-b} and product {c}. They are {r1} and {r2}. "
                f"So the polynomial factors as (x - ({r1}))(x - ({r2})) and the roots are {min(r1, r2)} and {max(r1, r2)}.\n"
                f"Answer: x = {min(r1, r2)} or x = {max(r1, r2)}\n"
            )
        else:
            a1, d, terms = rng.randint(2, 20), rng.randint(2, 9), rng.randint(6, 30)
            last = a1 + (terms - 1) * d
            blocks.append(
                f"Problem {n}: Sum the arithmetic series that starts at {a1}, has common difference {d}, and has {terms} terms.\n"
                f"Solution: The last term is {a1} + {terms - 1} * {d} = {last}. The sum is {terms} * ({a1} + {last}) / 2 = "
                f"{terms} * {a1 + last} / 2 = {terms * (a1 + last) // 2}.\n"
                f"Answer: {terms * (a1 + last) // 2}\n"
            )
    return _trim("\n".join(blocks), TARGET_CHARS + 600)


def reasoning() -> str:
    rng = random.Random(777)
    names = ["Asha", "Ben", "Cora", "Dev", "Elin", "Farid", "Gwen", "Hugo"]
    blocks = [_read(SRC / "prompts" / "reasoning.txt")]
    n = 0
    while sum(len(b) for b in blocks) < TARGET_CHARS:
        n += 1
        kind = n % 3
        people = rng.sample(names, 4)
        if kind == 0:
            order = people[:]
            rng.shuffle(order)  # tallest first
            clues = [f"{order[i]} is taller than {order[i + 1]}." for i in range(3)]
            rng.shuffle(clues)
            blocks.append(
                f"Puzzle {n}: Four friends, {', '.join(people)}, have different heights. "
                + " ".join(clues)
                + " Who is the tallest and who is the shortest?\n"
                "Reasoning: Chain the clues. "
                + " ".join(f"{order[i]} > {order[i + 1]}." for i in range(3))
                + f" Nobody is above {order[0]} and nobody is below {order[3]}.\n"
                f"Answer: {order[0]} is the tallest and {order[3]} is the shortest.\n"
            )
        elif kind == 1:
            day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday"])
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            shift = rng.randint(10, 40)
            blocks.append(
                f"Puzzle {n}: Today is {day}. What day of the week is it in {shift} days?\n"
                f"Reasoning: A week has 7 days, and {shift} = 7 * {shift // 7} + {shift % 7}. "
                f"Whole weeks return to {day}, so only the remainder {shift % 7} matters. "
                f"Counting {shift % 7} days after {day} gives {days[(days.index(day) + shift) % 7]}.\n"
                f"Answer: {days[(days.index(day) + shift) % 7]}\n"
            )
        else:
            a, b = people[0], people[1]
            apples = rng.randint(3, 9)
            give = rng.randint(1, apples - 1)
            other = rng.randint(2, 8)
            blocks.append(
                f"Puzzle {n}: {a} has {apples} apples and {b} has {other}. {a} gives {give} to {b}, then {b} eats 2. "
                f"How many apples do they have together now?\n"
                f"Reasoning: After the gift {a} has {apples - give} and {b} has {other + give}. "
                f"{b} then eats 2 and has {other + give - 2}. Apples left together: {apples - give} + {other + give - 2} = {apples + other - 2}. "
                f"Giving apples to someone does not change the total, and only the eaten ones leave it.\n"
                f"Answer: {apples + other - 2}\n"
            )
    return _trim("\n".join(blocks), TARGET_CHARS + 600)


def _plain(text: str) -> str:
    """Drop Markdown decoration so the paragraph reads as prose."""
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"", text)
    return text.replace(chr(96), "").replace("**", "").replace("__", "")


def _plain(text: str) -> str:
    """Drop Markdown decoration so the paragraph reads as prose."""
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return text.replace(chr(96), "").replace("**", "").replace("__", "")


def _prose_paragraphs() -> list[str]:
    found: list[str] = []
    for rel in ("docs/WHITEPAPER.md", "docs/REPORT.md", "docs/architecture.md", "README.md", "ROADMAP.md"):
        path = ROOT / rel
        if not path.exists():
            continue
        for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
            if para.lstrip().startswith(("|", "#", "-", "*", "1.", ">", "<")):
                continue
            text = " ".join(_plain(para).split())
            if not 220 <= len(text) <= 1000:
                continue
            if any(ch in text for ch in "|#<>[]{}\u00a0") or "http" in text:
                continue
            if sum(c.isdigit() for c in text) / len(text) > 0.03:
                continue
            if not (text[0].isupper() and text.endswith(".")):
                continue
            found.append(text)
    return found


def writing() -> str:
    parts = [_read(SRC / "prompts" / "writing.txt")]
    total = len(parts[0])
    for para in _prose_paragraphs():
        if total >= TARGET_CHARS:
            break
        parts.append(para + "\n")
        total += len(para) + 1
    return "\n".join(parts)


def agentic() -> str:
    rng = random.Random(9001)
    head = _read(SRC / "prompts" / "agentic_tools.txt")
    files = ["planner.py", "repack.py", "probe.py", "cli.py", "spec_ab.py", "telemetry.py", "profile.py", "trace.py"]
    blocks = [head]
    n = 0
    while sum(len(b) for b in blocks) < TARGET_CHARS:
        n += 1
        f = rng.choice(files)
        line = rng.randint(20, 400)
        failing = rng.randint(1, 4)
        passed = rng.randint(40, 300)
        call1 = {"name": "grep", "arguments": {"pattern": rng.choice(["TODO", "raise UserFacingError", "def build_", "load_mode"]), "path": f"src/tierwiseai/{f}"}}
        call2 = {"name": "read_file", "arguments": {"path": f"src/tierwiseai/{f}", "start_line": line, "end_line": line + 20}}
        call3 = {"name": "run_tests", "arguments": {"command": f"python3 -m pytest -q tests/test_{f[:-3]}.py"}}
        blocks.append(
            f"### Episode {n}\n"
            f"user: Fix the failing check in {f} and tell me what changed.\n"
            f"assistant: I will look for the code first.\n"
            f"tool_call: {json.dumps(call1)}\n"
            f"tool_result: {json.dumps({'matches': [{'line': line, 'text': 'value = compute(items)'}], 'count': 1})}\n"
            f"assistant: One match near line {line}. Reading the surrounding lines.\n"
            f"tool_call: {json.dumps(call2)}\n"
            f"tool_result: {json.dumps({'lines': f'{line}-{line + 20}', 'ok': True})}\n"
            f"assistant: The helper skips the empty case. I will patch it and run the tests.\n"
            f"tool_call: {json.dumps(call3)}\n"
            f"tool_result: {json.dumps({'exit_code': 0, 'stdout': f'{passed} passed in {rng.randint(2, 9)}.{rng.randint(10, 99)}s', 'failed': 0})}\n"
            f"assistant: Done. {failing} cases that failed before now pass, and {passed} tests pass in total. "
            f"The fix is a guard for the empty input in {f} near line {line}.\n"
        )
    return _trim("\n".join(blocks), TARGET_CHARS + 900)


BUILDERS = {
    "coding": coding,
    "math": math_text,
    "reasoning": reasoning,
    "writing": writing,
    "agentic": agentic,
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in BUILDERS.items():
        text = build()
        (OUT / f"qg_corpus_{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: {len(text)} chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
