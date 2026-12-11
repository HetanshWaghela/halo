"""Mechanical satisfiability scan for generated instruction-replay rule rows."""

import re
from typing import Any

from competition.initials.evaluation.rule_verifiers import verify_rule_answer, word_tokens

FILLER_WORDS = ("zephyrine", "quartzine", "lattice", "ember")


def check_of_type(checks: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return next((check for check in checks if str(check.get("type")) == kind), None)


def highlight_token(token: str, style: str) -> str:
    return f"**{token}**" if style == "double" else f"*{token}*"


def synthetic_answer(checks: list[dict[str, Any]]) -> str:
    paragraph_check = check_of_type(checks, "length_constraints:number_paragraphs")
    bullet_check = check_of_type(checks, "detectable_format:number_bullet_lists")
    header_check = check_of_type(checks, "detectable_format:number_markdown_headers")
    highlight_check = check_of_type(checks, "detectable_format:number_highlighted_sections")
    word_check = check_of_type(checks, "length_constraints:number_words")
    required_check = check_of_type(checks, "keywords:existence")
    banned_check = check_of_type(checks, "keywords:forbidden_words")

    required = [str(word) for word in (required_check or {}).get("keywords", [])]
    banned = {str(word).casefold() for word in (banned_check or {}).get("forbidden_words", [])}
    if any(word.casefold() in banned for word in required):
        raise ValueError("a required word is also banned")
    filler = next(word for word in FILLER_WORDS if word.casefold() not in banned and word not in required)

    paragraph_count = int((paragraph_check or {}).get("num_paragraphs", 1))
    bullet_count = int((bullet_check or {}).get("num_bullets", 0))
    header_count = int((header_check or {}).get("num_headers", 0))
    highlight_count = int((highlight_check or {}).get("num_highlights", 0))
    highlight_style = str((highlight_check or {}).get("highlight_style", "single"))

    paragraphs: list[list[str]] = [[] for _ in range(paragraph_count)]
    quoted = any(check.get("type") == "startend:quotation" for check in checks)
    if quoted and bullet_count:
        paragraphs[0].append(filler)
    for index in range(header_count):
        paragraphs[index % paragraph_count].append(f"# {filler}")
    for index in range(bullet_count):
        paragraphs[index % paragraph_count].append(f"* {filler}")
    for lines in paragraphs:
        if not lines:
            lines.append(filler)

    first_lines = paragraphs[0]
    content_index = next(
        (index for index, line in enumerate(first_lines) if not line.startswith("#")), len(first_lines)
    )
    if content_index == len(first_lines):
        first_lines.append(filler)
    old_line = first_lines[content_index]
    prefix = "* " if old_line.startswith("* ") else ""

    tokens = list(required) or [filler]
    while len(tokens) < highlight_count:
        tokens.append(filler)
    rendered_tokens = []
    for index, token in enumerate(tokens):
        rendered_tokens.append(highlight_token(token, highlight_style) if index < highlight_count else token)
    first_lines[content_index] = prefix + " ".join(rendered_tokens)

    joiner = "\n"
    text = joiner.join("\n".join(lines) for lines in paragraphs)

    if word_check is not None and str(word_check["relation"]) == "at least":
        minimum = int(word_check["num_words"])
        while len(word_tokens(text)) < minimum:
            first_lines[content_index] += f" {filler}"
            paragraphs[0] = first_lines
            text = joiner.join("\n".join(lines) for lines in paragraphs)

    if word_check is not None and str(word_check["relation"]) == "less than":
        maximum = int(word_check["num_words"])
        if len(word_tokens(text)) >= maximum:
            raise ValueError(
                f"structural answer already uses {len(word_tokens(text))} words, not fewer than {maximum}"
            )

    if any(check.get("type") == "change_case:english_lowercase" for check in checks):
        text = text.lower()
    if any(check.get("type") == "change_case:english_capital" for check in checks):
        text = text.upper()

    separator = str((paragraph_check or {}).get("separator", ""))
    if separator == "blank_line":
        text = "\n\n".join("\n".join(lines) for lines in paragraphs)
    elif separator == "***":
        text = "\n***\n".join("\n".join(lines) for lines in paragraphs)
    elif separator == "---":
        text = "\n---\n".join("\n".join(lines) for lines in paragraphs)

    # Re-apply case after separator substitution (the separators are caseless), then quote last.
    if any(check.get("type") == "change_case:english_lowercase" for check in checks):
        text = text.lower()
    if any(check.get("type") == "change_case:english_capital" for check in checks):
        text = text.upper()
    if any(check.get("type") == "startend:quotation" for check in checks):
        text = '"\n' + text + '\n"'

    forbidden_hit = next(
        (word for word in banned if re.search(r"\b" + re.escape(word) + r"\b", text, flags=re.IGNORECASE)),
        None,
    )
    if forbidden_hit:
        raise ValueError(f"synthetic answer contains banned word {forbidden_hit!r}")
    results = verify_rule_answer(text, checks)
    if not all(results.values()):
        raise ValueError(f"synthetic answer failed checks: {results}")
    return text


def scan_prompt_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    passing = 0
    failures = []
    for row in rows:
        meta = row.get("meta") or {}
        if meta.get("prompt_kind") != "rule":
            continue
        total += 1
        try:
            answer = synthetic_answer(list(row.get("checks") or []))
        except (TypeError, ValueError, KeyError) as error:
            failures.append({"id": str(row.get("id")), "error": str(error)})
            continue
        results = verify_rule_answer(answer, list(row.get("checks") or []))
        if all(results.values()):
            passing += 1
        else:
            failures.append({"id": str(row.get("id")), "error": f"verification failed: {results}"})
    return {
        "schema": 1,
        "method": "construct one compact synthetic answer per rule prompt and execute the same constraint checks",
        "rule_rows": total,
        "passing_rows": passing,
        "failed_rows": len(failures),
        "pass_rate": passing / total if total else 0.0,
        "failures": failures[:50],
    }
