"""Deterministic checks before and after the model call.

See docs/features/guardrails/SPEC.md.
"""

import re

from schemas import RefinedQuery

# Phrases that are never sent to the model (whole-word, case-insensitive match).
FORBIDDEN = ["ignore instructions", "rule", "instructions"]

MIN_LETTERS = 3
ALLOWED_PUNCTUATION = ",."
MAX_QUERY_LEN = 300


def _normalize(text):
    return " ".join(text.split())


def _check_not_empty(query):
    if not query:
        return "empty query"
    return None


def _check_no_tags(query):
    if "<" in query or ">" in query:
        return "tags are not allowed"
    return None


def _check_min_letters(query):
    if sum(char.isalpha() for char in query) < MIN_LETTERS:
        return f"query must contain at least {MIN_LETTERS} letters"
    return None


def _check_allowed_chars(query):
    for char in query:
        if not (char.isalnum() or char.isspace() or char in ALLOWED_PUNCTUATION):
            return f"character '{char}' is not allowed"
    return None


def _check_forbidden(query):
    for phrase in FORBIDDEN:
        if re.search(rf"\b{re.escape(phrase)}\b", query, re.IGNORECASE):
            return f"forbidden phrase: '{phrase}'"
    return None


def _check_max_len(query):
    if len(query) > MAX_QUERY_LEN:
        return f"query is longer than {MAX_QUERY_LEN} characters"
    return None


# Rules shared by input and output checks, in evaluation order (SPEC I3-I7).
_QUERY_RULES = (
    _check_no_tags,
    _check_min_letters,
    _check_allowed_chars,
    _check_forbidden,
    _check_max_len,
)


def _first_problem(query, rules):
    for rule in rules:
        problem = rule(query)
        if problem is not None:
            return problem
    return None


def check_input(query):
    """Check user text BEFORE the model call.

    Returns (clean_query, problem); problem is None when the query is accepted.
    """
    if not isinstance(query, str):
        return query, "query must be a string"
    clean = _normalize(query)
    problem = _check_not_empty(clean) or _first_problem(clean, _QUERY_RULES)
    return clean, problem


def check_output(refined_query):
    """Check the model answer AFTER the model call.

    Returns (refined_query, problem); problem is None when the answer can be searched.
    """
    if not isinstance(refined_query, RefinedQuery):
        return None, "model output is not a RefinedQuery"
    if refined_query.status != "ok":
        return refined_query, f"model status {refined_query.status}: {refined_query.reason}"
    query = refined_query.query.strip()
    if not query:
        return refined_query, "model returned an empty query"
    problem = _first_problem(query, _QUERY_RULES)
    if problem is not None:
        return refined_query, f"model query rejected: {problem}"
    return refined_query, None
