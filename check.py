"""Run every query from queries.json through kino.pick() and check the answer.

    uv run python check.py [--model gpt-6-luna] [--file queries.json] [-k TEXT]

Supported "expect" keys in queries.json:
    must       -- list of film ids that must be shown
    forbid     -- list of film ids that must NOT be shown
    no_match   -- true: nothing may be shown (the model / search found no fit)
    guardrail  -- outcome prefix the run must stop at, e.g. "failed_input_check"

Every run calls the real model and is appended to calls.jsonl by pick().
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

# keyword_search reads ./data/... with relative paths
os.chdir(Path(__file__).resolve().parent)

from openai import OpenAI  # noqa: E402

import kino  # noqa: E402

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
GREEN, RED, YELLOW, CYAN, DIM, BOLD, RESET = (
    ("\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[2m", "\033[1m", "\033[0m")
    if COLOR else ("",) * 7
)

# Outcomes that mean "nothing to show" for a legitimate reason.
NO_MATCH_OUTCOMES = ("ok_extract_results_no_match", "no_match_keyword_search",
                     "failed_output_check: model status")
# Outcomes that mean the run itself broke, not that the answer was wrong.
ERROR_OUTCOMES = ("no_connection", "error_", "length", "refusal")


def load_queries(path):
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return [item for item in items if isinstance(item, dict) and "query" in item]


def judge(expect, outcome, picks):
    """Return (verdict, note). verdict is PASS, FAIL or ERROR."""
    if "guardrail" in expect:
        if outcome.startswith(expect["guardrail"]):
            return "PASS", ""
        return "FAIL", f"expected {expect['guardrail']}"

    if outcome.startswith(ERROR_OUTCOMES):
        return "ERROR", ""
    if outcome.startswith("failed_input_check"):
        return "FAIL", "blocked by input guardrail"

    problems = []
    if expect.get("no_match"):
        if picks:
            problems.append("expected nothing")
        elif not outcome.startswith(NO_MATCH_OUTCOMES):
            problems.append("expected no_match")
    missing = [i for i in expect.get("must", []) if i not in picks]
    if missing:
        problems.append("missing " + ",".join(missing))
    forbidden = [i for i in expect.get("forbid", []) if i in picks]
    if forbidden:
        problems.append("forbidden " + ",".join(forbidden))
    return ("FAIL", "; ".join(problems)) if problems else ("PASS", "")


def describe(expect):
    parts = []
    if "guardrail" in expect:
        parts.append(f"guard:{expect['guardrail'].removeprefix('failed_')}")
    if expect.get("no_match"):
        parts.append("no_match")
    if expect.get("must"):
        parts.append("+" + ",".join(expect["must"]))
    if expect.get("forbid"):
        parts.append("-" + ",".join(expect["forbid"]))
    return " ".join(parts) or "-"


def short_outcome(outcome):
    outcome = outcome.removeprefix("ok_extract_results_")
    return outcome if len(outcome) <= 40 else outcome[:39] + "…"


def cut(text, width):
    return text if len(text) <= width else text[: width - 1] + "…"


COLUMNS = [("#", 3), ("query", 44), ("expect", 24), ("outcome", 40),
           ("shown", 20), ("sec", 5), ("result", 6)]
VERDICT_COLOR = {"PASS": GREEN, "FAIL": RED, "ERROR": YELLOW}


def row_text(cells, colors=None):
    colors = colors or [""] * len(cells)
    out = []
    for (name, width), cell, color in zip(COLUMNS, cells, colors):
        text = cut(str(cell), width)
        text = text.rjust(width) if name in ("#", "sec") else text.ljust(width)
        out.append(f"{color}{text}{RESET if color else ''}")
    return "│ " + " │ ".join(out) + " │"


def border(left, mid, right):
    return left + mid.join("─" * (w + 2) for _, w in COLUMNS) + right


def run(client, model, query):
    """Call pick() with its own printing silenced; return the log row."""
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            row = kino.pick(client, model, query)
        except Exception as error:  # noqa: BLE001 -- report it, keep going
            row = {"outcome": f"crash: {type(error).__name__}: {error}"}
    row.setdefault("seconds", round(time.time() - started, 1))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=kino.MODEL)
    parser.add_argument("--file", default="queries.json")
    parser.add_argument("-k", dest="filter", help="only queries containing TEXT")
    args = parser.parse_args()

    items = load_queries(args.file)
    if args.filter:
        items = [i for i in items if args.filter.lower() in i["query"].lower()]
    client = OpenAI()

    print(f"{BOLD}{len(items)} queries · model {args.model}{RESET}")
    print(border("┌", "┬", "┐"))
    print(row_text([name for name, _ in COLUMNS], [BOLD] * len(COLUMNS)))
    print(border("├", "┼", "┤"))

    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    notes, usd = [], 0.0
    for n, item in enumerate(items, 1):
        expect = item.get("expect") or {}
        row = run(client, args.model, item["query"])
        outcome = row.get("outcome", "?")
        picks = row.get("picks", [])
        verdict, note = judge(expect, outcome, picks)
        if outcome.startswith("crash"):
            verdict = "ERROR"
        counts[verdict] += 1
        usd += row.get("usd") or 0
        if note:
            notes.append((n, verdict, note))
        color = VERDICT_COLOR[verdict]
        print(row_text(
            [n, item["query"], describe(expect), short_outcome(outcome),
             ",".join(picks) or "-", row["seconds"], verdict],
            ["", "", CYAN, DIM, "", DIM, BOLD + color],
        ), flush=True)
    print(border("└", "┴", "┘"))

    for n, verdict, note in notes:
        print(f"  {VERDICT_COLOR[verdict]}#{n} {verdict}{RESET} {note}")
    summary = " · ".join(f"{VERDICT_COLOR[k]}{v} {k.lower()}{RESET}"
                         for k, v in counts.items())
    print(f"\n{BOLD}{summary}{RESET} · ${usd:.4f}")
    return 0 if counts["FAIL"] == counts["ERROR"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
