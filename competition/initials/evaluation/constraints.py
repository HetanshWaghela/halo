"""Execution checks for constrained instruction rows."""

import re
from collections import Counter
from typing import Any

_WORD = re.compile(r"\b\w+\b", re.UNICODE)


def _relation(count: int, relation: str, expected: int) -> bool:
    if relation == "at least":
        return count >= expected
    if relation == "less than":
        return count < expected
    if relation in {"exactly", "equal to"}:
        return count == expected
    raise ValueError(f"unsupported relation {relation!r}")


def _keyword_count(output: str, keyword: str) -> int:
    pattern = r"\b" + re.escape(keyword.casefold()) + r"\b"
    return len(re.findall(pattern, output.casefold()))


def _paragraph_count(output: str, separator: str = "***") -> int:
    if separator in {"blank_line", "\n\n"}:
        pieces = re.split(r"\n\s*\n", output.strip())
    elif separator == "***":
        pieces = re.split(r"\n?\s*\*\*\*\s*\n?", output.strip())
    else:
        raise ValueError(f"unsupported paragraph separator {separator!r}")
    return sum(1 for piece in pieces if piece.strip())


def _markdown_header_count(output: str) -> int:
    return len(re.findall(r"(?m)^\s{0,3}#{1,6}\s+\S", output))


def _capital_words(output: str) -> int:
    return sum(1 for word in _WORD.findall(output) if word.isupper())


def check_constraint(output: str, check: dict[str, Any]) -> bool:
    kind = str(check["type"])
    if kind == "punctuation:no_comma":
        return "," not in output
    if kind == "length_constraints:number_words":
        return _relation(len(_WORD.findall(output)), str(check["relation"]), int(check["num_words"]))
    if kind == "keywords:existence":
        return all(_keyword_count(output, str(keyword)) > 0 for keyword in check["keywords"])
    if kind == "keywords:forbidden_words":
        return all(_keyword_count(output, str(keyword)) == 0 for keyword in check["forbidden_words"])
    if kind == "keywords:frequency":
        count = _keyword_count(output, str(check["keyword"]))
        return _relation(count, str(check["relation"]), int(check["frequency"]))
    if kind == "keywords:letter_frequency":
        count = output.casefold().count(str(check["letter"]).casefold())
        return _relation(count, str(check["let_relation"]), int(check["let_frequency"]))
    if kind == "detectable_format:number_bullet_lists":
        count = len(re.findall(r"(?m)^\s*[*-]\s+", output))
        return count == int(check["num_bullets"])
    if kind == "length_constraints:number_paragraphs":
        return _paragraph_count(output, str(check.get("separator", "***"))) == int(check["num_paragraphs"])
    if kind == "detectable_format:number_markdown_headers":
        return _markdown_header_count(output) == int(check["num_headers"])
    if kind == "change_case:english_lowercase":
        return not any(char.isupper() for char in output)
    if kind == "change_case:english_capital":
        return not any(char.islower() for char in output)
    if kind == "change_case:capital_word_frequency":
        return _relation(_capital_words(output), str(check["capital_relation"]), int(check["capital_frequency"]))
    if kind == "startend:end_checker":
        return output.strip().endswith(str(check["end_phrase"]))
    if kind == "startend:quotation":
        text = output.strip()
        return len(text) >= 2 and text.startswith('"') and text.endswith('"')
    if kind == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^\n*]+\*", output)) >= int(check["num_highlights"])
    if kind == "detectable_format:multiple_sections":
        pattern = re.escape(str(check["section_spliter"])) + r"\s+\S+"
        return len(re.findall(pattern, output)) == int(check["num_sections"])
    raise ValueError(f"unsupported instruction check {kind!r}")


def constraint_results(output: str, checks: list[dict[str, Any]]) -> dict[str, bool]:
    type_counts = Counter(str(check.get("type", "invalid")) for check in checks if isinstance(check, dict))
    results = {}
    for index, check in enumerate(checks):
        try:
            kind = str(check["type"])
            key = f"{index}:{kind}" if type_counts[kind] > 1 else kind
            results[key] = check_constraint(output, check)
        except (KeyError, TypeError, ValueError):
            results[f"{index}:invalid"] = False
    return results


def constraints_pass(output: str, checks: list[dict[str, Any]]) -> bool:
    return all(constraint_results(output, checks).values())


def validate_constraint_check(check: dict[str, Any]) -> None:
    try:
        check_constraint("", check)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid constraint check {check!r}") from error
