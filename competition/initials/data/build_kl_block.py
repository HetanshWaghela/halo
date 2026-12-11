#!/usr/bin/env python3
"""Build the exact 4,800-row KL-to-base replay block and its data-hash sidecar.

Inputs are Friday's verified base answers, the existing 12,030-row general replay,
and the 1,428 general-check prompts. The script is deliberately fail-closed: it
writes no block when a required invariant fails.
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import jinja2
from tokenizers import Tokenizer

from competition.initials.scripts.recipe_pins import data_hash_pin_path

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BASE_REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
SEED = 42
TOTAL_ROWS = 4_800
RULE_CAP = 1_300
PLAIN_REQUIRED = 120
PLAIN_CAP = 128
MIN_RULE_ROWS = 1_200
MAX_RENDERED_TOKENS = 1_024
JACCARD_LIMIT = 0.5
PLAIN_KINDS = {"letter-list", "acronym", "spelling"}
KLRESCUE_RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "initials-v4-klrescue.yaml"

TRAIN_FAMILY_TYPES = {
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
HELDOUT_FAMILY_TYPES = {
    "letter_frequency": ("keywords:letter_frequency",),
    "keyword_frequency": ("keywords:frequency",),
    "capital_word_count": ("change_case:capital_word_frequency",),
    "end_phrase": ("startend:end_checker",),
    "no_commas": ("punctuation:no_comma",),
    "sections": ("detectable_format:multiple_sections",),
}
TRAIN_TYPE_FAMILY = {kind: family for family, kinds in TRAIN_FAMILY_TYPES.items() for kind in kinds}
HELDOUT_TYPE_FAMILY = {kind: family for family, kinds in HELDOUT_FAMILY_TYPES.items() for kind in kinds}
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with open(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        Path(temporary).replace(path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, canonical_json(value) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(canonical_json(row) + "\n" for row in rows))


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each line must be a JSON object")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def stable_int(seed: int, *parts: object) -> int:
    text = "\x1f".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def normalized_key(text: str) -> str:
    chars = []
    for char in unicodedata.normalize("NFC", text).casefold():
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(chars).split())


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalized_key(text).split())


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def word_tokens(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold())


def repeated_ngram(text: str, n: int = 8, times: int = 3) -> tuple[tuple[str, ...], int] | None:
    words = word_tokens(text)
    if len(words) < n:
        return None
    counts = Counter(tuple(words[index : index + n]) for index in range(len(words) - n + 1))
    for gram, count in counts.most_common():
        if count >= times:
            return gram, count
    return None


def row_id(row: dict[str, Any], source: Path) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"row without an id in {source}")
    return value


def require_unique_ids(rows: list[dict[str, Any]], source: Path) -> None:
    ids = [row_id(row, source) for row in rows]
    duplicates = sorted(row for row, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"{source}: duplicate row id(s): {duplicates[:5]}")


def assistant_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return []
    return [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]


def final_assistant_text(row: dict[str, Any]) -> str:
    texts = assistant_texts(row)
    return texts[-1] if texts else ""


def user_texts(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    return [
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]


def validate_messages(row: dict[str, Any], source: Path) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{source}: {row_id(row, source)} has missing or empty messages")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str) or not message.get("role"):
            raise ValueError(f"{source}: {row_id(row, source)} holds a malformed message")
    if not any(message.get("role") == "assistant" and message.get("content") for message in messages):
        raise ValueError(f"{source}: {row_id(row, source)} has no non-empty assistant message")
    if not isinstance(row.get("meta"), dict):
        raise ValueError(f"{source}: {row_id(row, source)} has no meta object")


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


def check_constraint(output: str, check: dict[str, Any]) -> bool:
    kind = str(check["type"])
    if kind == "punctuation:no_comma":
        return "," not in output
    if kind == "length_constraints:number_words":
        return _relation(len(WORD_RE.findall(output)), str(check["relation"]), int(check["num_words"]))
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
        count = len(re.findall(r"(?m)^\s{0,3}#{1,6}\s+\S", output))
        return count == int(check["num_headers"])
    if kind == "change_case:english_lowercase":
        return not any(char.isupper() for char in output)
    if kind == "change_case:english_capital":
        return not any(char.islower() for char in output)
    if kind == "change_case:capital_word_frequency":
        caps = sum(1 for word in WORD_RE.findall(output) if word.isupper())
        return _relation(caps, str(check["capital_relation"]), int(check["capital_frequency"]))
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


def validate_train_checks(checks: Any) -> list[dict[str, Any]]:
    if not isinstance(checks, list) or not checks or len(checks) > 2:
        raise ValueError("rule rows need one or two rule checks")
    families = []
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("every rule check must be an object")
        validate_constraint_check(check)
        kind = str(check.get("type"))
        if kind in HELDOUT_TYPE_FAMILY:
            raise ValueError(f"held-out rule family in check type {kind!r}")
        family = TRAIN_TYPE_FAMILY.get(kind)
        if family is None:
            raise ValueError(f"check type is not in a training family: {kind!r}")
        families.append(family)
    if len(set(families)) != len(families):
        raise ValueError(f"duplicate rule family in {families}")
    if {"lowercase", "capitals"} <= set(families):
        raise ValueError("lowercase and capitals cannot combine")
    return checks


class RenderedLength:
    """Rendered-token count under the base model's exact chat template."""

    def __init__(self, tokenizer_dir: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        environment = jinja2.Environment()

        def raise_exception(message: str) -> None:
            raise ValueError(message)

        environment.globals["raise_exception"] = raise_exception
        self.template = environment.from_string((tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8"))

    def count(self, messages: list[dict[str, str]]) -> int:
        rendered = self.template.render(
            messages=messages,
            tools=None,
            bos_token="<bos>",
            add_generation_prompt=False,
            enable_thinking=False,
            preserve_thinking=False,
            conversational_mode=False,
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False).ids)


def load_general_check(path: Path) -> tuple[list[dict[str, Any]], dict[str, frozenset[str]]]:
    rows = read_jsonl(path)
    prompts = {}
    for index, row in enumerate(rows, 1):
        text = row.get("prompt")
        if not isinstance(text, str) or not text:
            messages = row.get("messages")
            if isinstance(messages, list) and messages and isinstance(messages[0], dict):
                text = messages[0].get("content")
        if not isinstance(text, str) or not text:
            raise ValueError(f"{path}:{index}: general-check row has no prompt text")
        prompts[str(row.get("id") or f"row-{index}")] = token_set(text)
    return rows, prompts


def overlap_rows(
    rows: Iterable[dict[str, Any]], general_tokens: dict[str, frozenset[str]], source: Path
) -> tuple[list[dict[str, Any]], float]:
    hits = []
    maximum = 0.0
    for row in rows:
        rid = row_id(row, source)
        row_hit = None
        for turn_index, text in enumerate(user_texts(row)):
            tokens = token_set(text)
            for general_id, general in general_tokens.items():
                score = jaccard(tokens, general)
                maximum = max(maximum, score)
                if score >= JACCARD_LIMIT and row_hit is None:
                    row_hit = {"id": rid, "general_id": general_id, "jaccard": score, "user_turn": turn_index}
        if row_hit is not None:
            hits.append(row_hit)
    return hits, maximum


def exact_overlap_rows(
    rows: Iterable[dict[str, Any]], general_rows: list[dict[str, Any]], source: Path
) -> list[dict[str, Any]]:
    general_exact = {}
    for index, row in enumerate(general_rows, 1):
        text = row.get("prompt")
        if not isinstance(text, str):
            messages = row.get("messages")
            text = messages[0].get("content") if isinstance(messages, list) and messages else ""
        general_exact.setdefault(normalized_key(str(text)), str(row.get("id") or f"row-{index}"))
    hits = []
    for row in rows:
        for turn_index, user_turn in enumerate(user_texts(row)):
            text = normalized_key(user_turn)
            if text in general_exact:
                hits.append(
                    {
                        "id": row_id(row, source),
                        "general_id": general_exact[text],
                        "exact": True,
                        "user_turn": turn_index,
                    }
                )
                break
    return hits


def rendered_tokens(row: dict[str, Any]) -> int | None:
    value = (row.get("meta") or {}).get("rendered_tokens")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def validate_rendered_rows(rows: Iterable[dict[str, Any]], renderer: RenderedLength, source: Path) -> None:
    mismatches = []
    missing = []
    over = []
    for row in rows:
        rid = row_id(row, source)
        want = rendered_tokens(row)
        if want is None:
            missing.append(rid)
            continue
        actual = renderer.count(row["messages"])
        if actual != want:
            mismatches.append({"id": rid, "recorded": want, "actual": actual})
        if actual > MAX_RENDERED_TOKENS:
            over.append({"id": rid, "rendered_tokens": actual})
    if missing or mismatches or over:
        details = {"missing": missing[:5], "mismatches": mismatches[:5], "over_max_length": over[:5]}
        raise ValueError(f"rendered-token validation failed for {source}: {details}")


def verification_is_clean(row: dict[str, Any]) -> bool:
    verification = (row.get("meta") or {}).get("verification")
    if not isinstance(verification, dict):
        return False
    candidates = verification.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return False
    return any(candidate.get("selected") is True and not candidate.get("drop_reason") for candidate in candidates)


def load_verified(
    path: Path,
    general_rows: list[dict[str, Any]],
    general_tokens: dict[str, frozenset[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = read_jsonl(path)
    require_unique_ids(rows, path)
    for row in rows:
        validate_messages(row, path)
    exact_hits = exact_overlap_rows(rows, general_rows, path)
    overlap_hits, max_jaccard = overlap_rows(rows, general_tokens, path)
    if exact_hits or overlap_hits:
        raise ValueError(
            "verified replay prompts overlap the general check; fix the prompt build instead of launching: "
            f"exact={exact_hits[:3]} jaccard={overlap_hits[:3]}"
        )

    rule = []
    plain = []
    stats: Counter = Counter()
    heldout_errors = []
    for row in rows:
        stats["input_rows"] += 1
        meta = row.get("meta") or {}
        rid = row_id(row, path)
        kind = str(meta.get("prompt_kind", ""))
        answer = final_assistant_text(row)
        messages = row.get("messages") or []
        if len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
            stats["not_one_user_answer_dropped"] += 1
            continue
        if meta.get("model") != BASE_MODEL or meta.get("model_revision") != BASE_REVISION:
            stats["wrong_base_provenance_dropped"] += 1
            continue
        if not verification_is_clean(row):
            stats["verification_metadata_not_clean_dropped"] += 1
            continue
        if not answer:
            stats["missing_answer_dropped"] += 1
            continue
        if repeated_ngram(answer, 8, 3) is not None:
            stats["repeated_8gram_dropped"] += 1
            continue
        rendered = rendered_tokens(row)
        if rendered is None:
            stats["missing_rendered_tokens_dropped"] += 1
            continue
        if rendered > MAX_RENDERED_TOKENS:
            stats["over_max_rendered_tokens_dropped"] += 1
            continue
        if kind == "rule":
            try:
                checks = validate_train_checks(meta.get("checks"))
                families = set(meta.get("rule_families") or [])
                forbidden = sorted(families & set(HELDOUT_FAMILY_TYPES))
                if forbidden:
                    raise ValueError(f"held-out rule family metadata {forbidden}")
                if not constraints_pass(answer, checks):
                    stats["rule_check_failed_dropped"] += 1
                    continue
            except (TypeError, ValueError, KeyError) as error:
                heldout_errors.append({"id": rid, "error": str(error)})
                continue
            rule.append(row)
        elif kind in PLAIN_KINDS:
            if meta.get("checks"):
                stats["plain_row_with_checks_dropped"] += 1
                continue
            plain.append(row)
        else:
            stats["unknown_kind_dropped"] += 1
    if heldout_errors:
        raise ValueError(f"verified rule rows contain invalid or held-out rule checks: {heldout_errors[:5]}")
    rule.sort(key=lambda row: (stable_int(SEED, "kl-rule-order", row_id(row, path)), row_id(row, path)))
    plain.sort(key=lambda row: (stable_int(SEED, "kl-plain-order", row_id(row, path)), row_id(row, path)))
    stats.update(
        {
            "rule_candidates": len(rule),
            "plain_candidates": len(plain),
            "max_verified_jaccard": max_jaccard,
        }
    )
    return rule, plain, dict(sorted(stats.items()))


def load_existing(
    path: Path,
    loop_review_path: Path | None,
    general_rows: list[dict[str, Any]],
    general_tokens: dict[str, frozenset[str]],
    expected_rows: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = read_jsonl(path)
    require_unique_ids(rows, path)
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} existing replay rows, found {len(rows)}")
    for row in rows:
        validate_messages(row, path)

    final_loop_ids = set()
    eligible_before_overlap = []
    stats: Counter = Counter()
    for row in rows:
        stats["input_rows"] += 1
        rid = row_id(row, path)
        meta = row.get("meta") or {}
        answers = assistant_texts(row)
        if not (
            meta.get("split") == "train"
            and meta.get("panel") == "general"
            and meta.get("distilled") is True
            and meta.get("model") == BASE_MODEL
            and meta.get("model_revision") == BASE_REVISION
            and answers
        ):
            stats["not_verified_base_general_replay"] += 1
            continue
        if repeated_ngram(answers[-1], 8, 3) is not None:
            final_loop_ids.add(rid)
        looped_positions = [index for index, answer in enumerate(answers) if repeated_ngram(answer, 8, 3) is not None]
        if looped_positions:
            stats["looping_rows_removed"] += 1
            if looped_positions != [len(answers) - 1]:
                stats["nonfinal_loop_rows_removed"] += 1
            continue
        rendered = rendered_tokens(row)
        if rendered is None:
            stats["missing_rendered_tokens"] += 1
            continue
        if rendered > MAX_RENDERED_TOKENS:
            stats["over_max_rendered_tokens"] += 1
            continue
        eligible_before_overlap.append(row)

    if loop_review_path is not None:
        review_ids = {str(row.get("id")) for row in read_jsonl(loop_review_path)}
        if review_ids != final_loop_ids:
            raise ValueError(
                f"{loop_review_path}: final-answer loop ids do not match the independent scan: "
                f"only_review={sorted(review_ids - final_loop_ids)[:5]} only_scan={sorted(final_loop_ids - review_ids)[:5]}"
            )
        stats["loop_review_rows"] = len(review_ids)

    exact_hits = exact_overlap_rows(eligible_before_overlap, general_rows, path)
    overlap_hit_rows, max_jaccard = overlap_rows(eligible_before_overlap, general_tokens, path)
    overlap_ids = {hit["id"] for hit in overlap_hit_rows} | {hit["id"] for hit in exact_hits}
    if overlap_ids:
        stats["general_check_overlap_rows_removed"] = len(overlap_ids)
    eligible = [row for row in eligible_before_overlap if row_id(row, path) not in overlap_ids]
    eligible.sort(key=lambda row: (stable_int(SEED, "kl-existing-order", row_id(row, path)), row_id(row, path)))
    stats.update(
        {
            "eligible_rows": len(eligible),
            "max_existing_jaccard_before_removal": max_jaccard,
            "final_answer_loop_rows": len(final_loop_ids),
        }
    )
    return eligible, dict(sorted(stats.items()))


def interleave_weighted(class_rows: dict[str, list[dict[str, Any]]], seed: int) -> list[dict[str, Any]]:
    """Merge class-sorted rows by fractional class position, avoiding source-block drift under sequential sampling."""
    entries = []
    for class_name in ("rule", "plain", "existing"):
        rows = class_rows.get(class_name, [])
        if not rows:
            continue
        for index, row in enumerate(rows):
            entries.append(
                (
                    (index + 0.5) / len(rows),
                    class_name,
                    stable_int(seed, "kl-layout-tiebreak", class_name, row_id(row, Path("kl-block"))),
                    row,
                )
            )
    entries.sort(key=lambda item: (item[0], item[2], item[1]))
    return [row for _fraction, _class_name, _key, row in entries]


def build_block(
    verified_path: Path,
    existing_path: Path,
    general_check_path: Path,
    output_dir: Path,
    tokenizer_dir: Path,
    loop_review_path: Path | None = None,
    seed: int = SEED,
    total_rows: int = TOTAL_ROWS,
    rule_cap: int = RULE_CAP,
    plain_required: int = PLAIN_REQUIRED,
    plain_cap: int = PLAIN_CAP,
    min_rule_rows: int = MIN_RULE_ROWS,
    expected_existing_rows: int | None = 12_030,
    recipe_path: Path | None = None,
) -> dict[str, Any]:
    if seed != SEED:
        raise ValueError("the frozen build is defined at seed 42; do not change it for Friday")
    if recipe_path is not None and not recipe_path.is_file():
        raise ValueError(f"KL-rescue recipe does not exist; not writing its sidecar: {recipe_path}")
    general_rows, general_tokens = load_general_check(general_check_path)
    if len(general_rows) != 1_428:
        raise ValueError(f"{general_check_path}: expected 1,428 general-check rows, found {len(general_rows)}")

    rule_candidates, plain_candidates, verified_stats = load_verified(verified_path, general_rows, general_tokens)
    existing_candidates, existing_stats = load_existing(
        existing_path, loop_review_path, general_rows, general_tokens, expected_existing_rows
    )

    if len(rule_candidates) < min_rule_rows:
        raise ValueError(
            f"only {len(rule_candidates)} verified rule rows survive; below the {min_rule_rows} minimum. "
            "Repair or regenerate the base answers rather than silently diluting the KL block."
        )
    if plain_required > plain_cap:
        raise ValueError(f"plain minimum {plain_required} exceeds the plain cap {plain_cap}")
    if len(plain_candidates) < plain_required:
        raise ValueError(
            f"only {len(plain_candidates)} plain letter/acronym/spelling rows survive; the build requires at least "
            f"{plain_required}. Repair or add plain prompts instead of backfilling them."
        )

    rule_selected = rule_candidates[:rule_cap]
    plain_selected = plain_candidates[:plain_cap]
    existing_needed = total_rows - len(rule_selected) - len(plain_selected)
    if existing_needed < 0:
        raise ValueError("rule and plain rows exceed the KL block size")
    if len(existing_candidates) < existing_needed:
        raise ValueError(
            f"only {len(existing_candidates)} non-looping decontaminated existing replay rows are eligible for "
            f"{existing_needed} slots"
        )
    existing_selected = existing_candidates[:existing_needed]

    classes = {"rule": rule_selected, "plain": plain_selected, "existing": existing_selected}
    selected_rows = []
    for class_name, rows in classes.items():
        for index, row in enumerate(rows):
            row = dict(row)
            meta = dict(row.get("meta") or {})
            meta["kl_block"] = {"source_class": class_name, "class_index": index, "schema": 1}
            row["meta"] = meta
            selected_rows.append((class_name, row))
    by_class = {name: [row for klass, row in selected_rows if klass == name] for name in classes}
    rows = interleave_weighted(by_class, seed)
    if len(rows) != total_rows:
        raise AssertionError(f"internal error: built {len(rows)} rows, expected {total_rows}")
    ids = [row_id(row, Path("kl-block")) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("KL block contains duplicate row ids")

    # Validate rendered-token metadata after selection, before anything is written.
    renderer = RenderedLength(tokenizer_dir)
    validate_rendered_rows(rows, renderer, Path("selected-kl-block"))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "replay-block.jsonl"
    write_jsonl(output_path, rows)
    output_hash = sha256_file(output_path)
    output_sidecar_path = output_dir / "initials-v4-klrescue.data-sha256.json"
    write_json(output_sidecar_path, {output_path.name: output_hash})
    recipe_sidecar_path = output_sidecar_path
    if recipe_path is not None:
        recipe_sidecar_path = data_hash_pin_path(recipe_path)
        write_json(recipe_sidecar_path, {output_path.name: output_hash})

    first_window = rows[:16]
    last_window = rows[-16:]
    class_counts = Counter((row.get("meta") or {}).get("kl_block", {}).get("source_class") for row in rows)
    family_counts = Counter()
    for row in rows:
        if (row.get("meta") or {}).get("kl_block", {}).get("source_class") == "rule":
            families = set()
            for check in (row.get("meta") or {}).get("checks") or []:
                family = TRAIN_TYPE_FAMILY.get(str(check.get("type")))
                if family:
                    families.add(family)
            family_counts.update(families)

    manifest = {
        "schema": 1,
        "seed": seed,
        "build": {
            "total_rows": total_rows,
            "rule_cap": rule_cap,
            "plain_required": plain_required,
            "plain_cap": plain_cap,
            "min_rule_rows": min_rule_rows,
            "max_rendered_tokens": MAX_RENDERED_TOKENS,
            "jaccard_limit": JACCARD_LIMIT,
            "order": "fractional-position interleave of stable-hash-ordered rule, plain and existing rows",
        },
        "inputs": {
            "verified_answers": {"path": str(verified_path), "sha256": sha256_file(verified_path)},
            "existing_replay": {"path": str(existing_path), "sha256": sha256_file(existing_path)},
            "general_check": {
                "path": str(general_check_path),
                "rows": len(general_rows),
                "sha256": sha256_file(general_check_path),
            },
            "loop_review": (
                {"path": str(loop_review_path), "sha256": sha256_file(loop_review_path)} if loop_review_path else None
            ),
            "tokenizer_dir": str(tokenizer_dir),
        },
        "counts": {
            "rows": len(rows),
            "rule_rows": len(rule_selected),
            "plain_rows": len(plain_selected),
            "existing_rows": len(existing_selected),
            "class_counts": dict(sorted(class_counts.items())),
            "rule_family_instances": dict(sorted(family_counts.items())),
            "verified": verified_stats,
            "existing": existing_stats,
        },
        "ordering": {
            "first_optimizer_window_classes": [
                (row.get("meta") or {}).get("kl_block", {}).get("source_class") for row in first_window
            ],
            "last_optimizer_window_classes": [
                (row.get("meta") or {}).get("kl_block", {}).get("source_class") for row in last_window
            ],
        },
        "outputs": {
            "block": {"path": str(output_path), "rows": len(rows), "sha256": output_hash},
            "output_sidecar": {"path": str(output_sidecar_path), "sha256": sha256_file(output_sidecar_path)},
            "recipe_sidecar": {"path": str(recipe_sidecar_path), "sha256": sha256_file(recipe_sidecar_path)},
        },
        "operator_step": (
            "copy replay-block.jsonl to /mnt/halo/data/processed-v4/replay-block.jsonl, then commit "
            f"{recipe_sidecar_path} before launch"
        ),
    }
    manifest_path = output_dir / "kl-block.manifest.json"
    write_json(manifest_path, manifest)
    manifest["outputs"]["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-answers", type=Path, required=True)
    parser.add_argument("--existing-replay", type=Path, required=True)
    parser.add_argument("--general-check", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=KLRESCUE_RECIPE)
    parser.add_argument("--loop-review", type=Path)
    parser.add_argument("--min-rule-rows", type=int, default=MIN_RULE_ROWS)
    parser.add_argument("--expect-existing-rows", type=int, default=12_030)
    parser.add_argument("--no-expect-existing-rows", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_block(
            args.verified_answers,
            args.existing_replay,
            args.general_check,
            args.output_dir,
            args.tokenizer_dir,
            loop_review_path=args.loop_review,
            min_rule_rows=args.min_rule_rows,
            expected_existing_rows=None if args.no_expect_existing_rows else args.expect_existing_rows,
            recipe_path=args.recipe,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    counts = manifest["counts"]
    print(
        "rows={rows} rule={rule_rows} plain={plain_rows} existing={existing_rows} block_sha256={hash}".format(
            hash=manifest["outputs"]["block"]["sha256"], **counts
        )
    )
    print(f"sidecar={manifest['outputs']['recipe_sidecar']['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
