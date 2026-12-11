"""Rule-family mapping and answer checks for instruction-preserving replay."""

import re
from collections import Counter
from typing import Any

from competition.initials.evaluation.constraints import check_constraint

TRAIN_FAMILY_TYPES: dict[str, tuple[str, ...]] = {
    "blank_paragraphs": ("length_constraints:number_paragraphs",),
    "markdown_bullets": (
        "detectable_format:number_bullet_lists",
        "detectable_format:number_markdown_headers",
    ),
    "highlights": ("detectable_format:number_highlighted_sections",),
    "lowercase": ("change_case:english_lowercase",),
    "capitals": ("change_case:english_capital",),
    "word_count": ("length_constraints:number_words",),
    "quotation": ("startend:quotation",),
    "banned_words": ("keywords:forbidden_words",),
    "required_words": ("keywords:existence",),
}
HELDOUT_FAMILY_TYPES: dict[str, tuple[str, ...]] = {
    "letter_frequency": ("keywords:letter_frequency",),
    "keyword_frequency": ("keywords:frequency",),
    "capital_word_count": ("change_case:capital_word_frequency",),
    "end_phrase": ("startend:end_checker",),
    "no_commas": ("punctuation:no_comma",),
    "sections": ("detectable_format:multiple_sections",),
}
TRAIN_TYPE_FAMILY = {check_type: family for family, types in TRAIN_FAMILY_TYPES.items() for check_type in types}
HELDOUT_TYPE_FAMILY = {check_type: family for family, types in HELDOUT_FAMILY_TYPES.items() for check_type in types}
ALL_TYPE_FAMILY = {**TRAIN_TYPE_FAMILY, **HELDOUT_TYPE_FAMILY}
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def family_for_check_type(check_type: str) -> str | None:
    return ALL_TYPE_FAMILY.get(check_type)


def train_family_for_check(check: dict[str, Any]) -> str:
    family = TRAIN_TYPE_FAMILY.get(str(check.get("type")))
    if family is None:
        raise ValueError(f"check type is not in a training family: {check.get('type')!r}")
    return family


def replay_constraint_result(output: str, check: dict[str, Any]) -> bool:
    kind = str(check["type"])
    if kind == "detectable_format:number_bullet_lists" and "bullet_marker" in check:
        marker = str(check["bullet_marker"])
        if marker == "*":
            count = len(re.findall(r"(?m)^\s*\*\s+", output))
        elif marker == "-":
            count = len(re.findall(r"(?m)^\s*-\s+", output))
        else:
            raise ValueError(f"unsupported bullet marker {marker!r}")
        return count == int(check["num_bullets"]) and check_constraint(output, check)
    if kind == "detectable_format:number_highlighted_sections" and "highlight_style" in check:
        style = str(check["highlight_style"])
        if style == "single":
            count = len(re.findall(r"(?<!\*)\*[^\n*]+\*(?!\*)", output))
        elif style == "double":
            count = len(re.findall(r"(?<!\*)\*\*[^\n*]+\*\*(?!\*)", output))
        else:
            raise ValueError(f"unsupported highlight style {style!r}")
        return count >= int(check["num_highlights"])
    if kind == "length_constraints:number_paragraphs" and str(check.get("separator")) == "---":
        pieces = re.split(r"\n?\s*---\s*\n?", output.strip())
        return sum(1 for piece in pieces if piece.strip()) == int(check["num_paragraphs"])
    return check_constraint(output, check)


def replay_constraint_results(output: str, checks: list[dict[str, Any]]) -> dict[str, bool]:
    type_counts = Counter(str(check.get("type", "invalid")) for check in checks if isinstance(check, dict))
    results = {}
    for index, check in enumerate(checks):
        try:
            kind = str(check["type"])
            key = f"{index}:{kind}" if type_counts[kind] > 1 else kind
            results[key] = replay_constraint_result(output, check)
        except (KeyError, TypeError, ValueError):
            results[f"{index}:invalid"] = False
    return results


def validate_replay_constraint_check(check: dict[str, Any]) -> None:
    try:
        replay_constraint_result("", check)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid replay constraint check {check!r}") from error


def validate_replay_checks(checks: list[dict[str, Any]]) -> None:
    if not isinstance(checks, list) or not checks or len(checks) > 2:
        raise ValueError("replay rows need one or two rule checks")
    families = []
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("every replay check must be an object")
        validate_replay_constraint_check(check)
        families.append(train_family_for_check(check))
    if len(set(families)) != len(families):
        raise ValueError(f"duplicate rule family in {families}")
    if {"lowercase", "capitals"} <= set(families):
        raise ValueError("lowercase and capitals cannot combine")


def verify_rule_answer(answer: str, checks: list[dict[str, Any]]) -> dict[str, bool]:
    validate_replay_checks(checks)
    return replay_constraint_results(answer, checks)


def rule_answer_passes(answer: str, checks: list[dict[str, Any]]) -> bool:
    return all(verify_rule_answer(answer, checks).values())


def word_tokens(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold())


def repeated_ngram(text: str, n: int = 8, times: int = 3) -> tuple[tuple[str, ...], int] | None:
    if n < 1 or times < 2:
        raise ValueError("n must be positive and times must be at least two")
    words = word_tokens(text)
    if len(words) < n:
        return None
    counts = Counter(tuple(words[index : index + n]) for index in range(len(words) - n + 1))
    for gram, count in counts.most_common():
        if count >= times:
            return gram, count
    return None


def has_repeated_ngram(text: str, n: int = 8, times: int = 3) -> bool:
    return repeated_ngram(text, n, times) is not None


def family_results(answer: str, checks: list[dict[str, Any]]) -> dict[str, bool]:
    results = verify_rule_answer(answer, checks)
    type_counts = Counter(str(check["type"]) for check in checks)
    by_family = {}
    for index, check in enumerate(checks):
        kind = str(check["type"])
        key = f"{index}:{kind}" if type_counts[kind] > 1 else kind
        by_family[train_family_for_check(check)] = bool(results[key])
    return by_family
