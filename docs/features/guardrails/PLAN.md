# Guardrails — Implementation Plan

Implements [SPEC.md](SPEC.md). Each step is small enough for one commit.

## Progress

- [x] [Step 0 — Test setup](#step-0--test-setup)
- [x] [Step 1 — Extract `RefinedQuery`](#step-1--extract-refinedquery)
- [x] [Step 2 — Constants and normalization](#step-2--constants-and-normalization)
- [x] [Step 3 — Rule functions](#step-3--rule-functions)
- [x] [Step 4 — `check_input`](#step-4--check_input)
- [x] [Step 5 — `check_output`](#step-5--check_output)
- [x] [Step 6 — Wire into `kino.py`](#step-6--wire-into-kinopy)
- [ ] [Step 7 — Resolve open questions](#step-7--resolve-open-questions)

## Step 0 — Test setup

- Add `pytest` as a dev dependency: `uv add --dev pytest` (updates
  `pyproject.toml` and `uv.lock`; `kino_check.py` runs `uv sync --frozen` and
  then the project's pytest, so the lock must be committed).
- Create `tests/test_guardrails.py` with a smoke test that imports
  `check_input` and `check_output`.

**Done when:** `uv run pytest` passes.

## Step 1 — Extract `RefinedQuery`

- Create `schemas.py` with `RefinedQuery` (moved verbatim from `kino.py`).
- `kino.py`: replace the class with `from schemas import RefinedQuery`.
- `guardrails.py`: `from schemas import RefinedQuery`.

**Done when:** `python -c "import kino, guardrails"` works, no circular import.

## Step 2 — Constants and normalization

In `guardrails.py`:

- Add `MIN_LETTERS = 3`, `ALLOWED_PUNCTUATION = ",."`, `MAX_QUERY_LEN = 300`.
  Keep `FORBIDDEN` as is (fix its comment — it says "products").
- Add `_normalize(text: str) -> str`: `" ".join(text.split())`.

Tests: leading/trailing spaces, tabs, newlines, multiple spaces.

## Step 3 — Rule functions

Write one small private function per rule, each returning `str | None`
(reason or `None`), so input and output checks can share them:

| Function | Rule |
|---|---|
| `_check_not_empty(q)` | I2 |
| `_check_no_tags(q)` | I3 — `"<" in q or ">" in q` |
| `_check_min_letters(q)` | I4 — `sum(c.isalpha() for c in q) >= MIN_LETTERS` |
| `_check_allowed_chars(q)` | I5 — first char that is not `isalnum()`, `isspace()` or in `ALLOWED_PUNCTUATION` |
| `_check_forbidden(q)` | I6 — `re.search(rf"\b{re.escape(p)}\b", q, re.IGNORECASE)` per phrase |
| `_check_max_len(q)` | I7 |

Keep an ordered tuple `_QUERY_RULES = (I3, I4, I5, I6, I7)` and a helper
`_first_problem(q, rules)` that returns the first non-`None` reason.

Tests: one accepting and at least one rejecting case per rule, plus
Cyrillic/Kazakh letters counting for I4 and word-boundary behaviour for I6
(`"overruled"` passes, `"Rule"` fails).

## Step 4 — `check_input`

```python
def check_input(query):
    if not isinstance(query, str):
        return query, "query must be a string"
    clean = _normalize(query)
    problem = _check_not_empty(clean) or _first_problem(clean, _QUERY_RULES)
    return clean, problem
```

- Remove the recipe TODOs 1–4 and the English TODOs above the function.

Tests: every row of SPEC §3.4, plus rule order (e.g. `"<a>?"` reports tags,
not the `?`).

## Step 5 — `check_output`

```python
def check_output(refined_query):
    if not isinstance(refined_query, RefinedQuery):
        return None, "model output is not a RefinedQuery"
    if refined_query.status != "ok":
        return refined_query, f"model status {refined_query.status}: {refined_query.reason}"
    query = refined_query.query.strip()
    if not query:
        return refined_query, "model returned an empty query"
    problem = _first_problem(query, _QUERY_RULES)
    if problem:
        return refined_query, f"model query rejected: {problem}"
    return refined_query, None
```

- Remove TODO 5 and the `RefinedQuery` TODO; update the docstring (it is still
  about recipes).

Tests: `None`/`dict` input, `not_ok`, `bad_input`, empty query, query with
`<`, valid `ok`.

## Step 6 — Wire into `kino.py`

Follows SPEC §6. Concrete changes in `pick()`:

| Line (at `29d2534`) | Change |
|---|---|
| 94–98 | Rename `input` → `clean` (shadows the builtin); log the reason: `f"failed_input_check: {problem}"` |
| 100 | `data = f"\n<user_input>{clean}</user_input>\n"` — drop `', '.join(...)` |
| 128–130 | On problem: log with `refined_query.model_dump()` (a pydantic object is not JSON-serializable in `log`) and **return** the log row |
| 132 | `keyword_search.search(refined_query.query)` |

Also, not guardrail-specific but blocks testing `pick()` end to end:

- `kino.py` uses `openai.APIConnectionError` etc. but only does
  `from openai import OpenAI` — add `import openai`.

**Done when:** `uv run python kino.py "казахский фильм про криминал"` reaches the
model call, and `uv run python kino.py "<script>"` logs `failed_input_check`
without one.

## Step 7 — Resolve open questions

Decide SPEC §8 Q1–Q5 with the project owner, then update constants, tests, and
SPEC in one commit. The recommended defaults (allow `-`, handle `?`, add
Russian `FORBIDDEN` phrases) are each a one-line change thanks to Step 3.

## Order and dependencies

```
0 ─► 1 ─► 2 ─► 3 ─► 4 ─► 6
                └─► 5 ─┘
7 any time after 3
```
