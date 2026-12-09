"""Build the deterministic prompt pool for verified constraint-following replay."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from competition.initials.common.prompt import contains_template_marker
from competition.initials.data.build import sha256_file, write_json_document, write_rows
from competition.initials.data.distill_prompts import (
    OverlapCheck,
    build_prompt_pool,
    ensure_prompt_sources,
    source_facts,
)
from competition.initials.data.general import (
    OASST2_REVISION,
    clean_text,
    load_heldout_prompts,
    load_messages,
    normalized_key,
    quality_ok,
    spanish_test_trees,
    toxic,
)
from competition.initials.data.noise import stable_int, stable_rng
from competition.initials.evaluation.jsonl import read_jsonl

SEED = 42
POOL_ROWS = 6_000
REWRITE_ROWS = 900
MIN_DIRECT_CHARS = 20
MAX_DIRECT_CHARS = 1_200
MAX_REWRITE_PROMPT_CHARS = 500
MIN_REWRITE_CHARS = 40
MAX_REWRITE_CHARS = 900
WORD_RE = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
CONTEXT_RE = re.compile(
    r"^(?:hi|hello|hey|thanks!?|thank you|yes|no|ok|okay|sorry|continue|go on)\b"
    r"|\b(?:your|the)\s+(?:last|previous)\s+(?:answer|response)\b"
    r"|\b(?:above|previous)\s+(?:answer|response|text)\b"
    r"|\btell me more\b"
    r"|\bexplain\s+(?:it|that|this)\s+further\b"
    r"|\b(?:fix|rewrite|improve|continue)\s+(?:it|this|that|the text)\b"
    r"|\(\d+\)",
    re.IGNORECASE,
)

FAMILIES = (
    "punctuation:no_comma",
    "length_constraints:number_words",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "detectable_format:number_bullet_lists",
    "length_constraints:number_paragraphs",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "change_case:capital_word_frequency",
    "startend:end_checker",
    "detectable_format:number_highlighted_sections",
    "detectable_format:multiple_sections",
    "startend:quotation",
)
KEYWORDS = ("example", "detail", "careful", "specific", "useful", "clear")
FORBIDDEN_WORDS = ("very", "really", "important", "probably", "actually")
FREQUENCY_WORDS = ("idea", "step", "example", "careful")
LETTERS = ("e", "a", "t", "s")
END_PHRASES = ("That is the answer.", "End of reply.", "This is complete.")
STRUCTURAL = {
    "detectable_format:number_bullet_lists",
    "length_constraints:number_paragraphs",
    "detectable_format:multiple_sections",
}
KEYWORD_FAMILY_TYPES = {
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
}


def compatible(left: str, right: str) -> bool:
    pair = {left, right}
    if len(pair) == 1:
        return False
    if len(pair & STRUCTURAL) == 2:
        return False
    if len(pair & KEYWORD_FAMILY_TYPES) == 2:
        return False
    cases = {"change_case:english_lowercase", "change_case:english_capital"}
    if pair == cases:
        return False
    if "change_case:english_lowercase" in pair and "change_case:capital_word_frequency" in pair:
        return False
    if "startend:end_checker" in pair and "startend:quotation" in pair:
        return False
    if "startend:end_checker" in pair and pair & cases:
        return False
    return not ("detectable_format:multiple_sections" in pair and "change_case:english_lowercase" in pair)


def choose(values: tuple[str, ...] | list[str], variant: int) -> str:
    return values[variant % len(values)]


def make_check(family: str, rng: Any) -> dict[str, Any]:
    if family == "punctuation:no_comma":
        return {"type": family}
    if family == "length_constraints:number_words":
        if rng.random() < 0.5:
            return {"type": family, "relation": "at least", "num_words": rng.choice((60, 80, 100))}
        return {"type": family, "relation": "less than", "num_words": rng.choice((80, 120, 160))}
    if family == "keywords:existence":
        count = rng.choice((1, 1, 2))
        return {"type": family, "keywords": sorted(rng.sample(KEYWORDS, count))}
    if family == "keywords:forbidden_words":
        count = rng.choice((1, 1, 2))
        return {"type": family, "forbidden_words": sorted(rng.sample(FORBIDDEN_WORDS, count))}
    if family == "keywords:frequency":
        return {
            "type": family,
            "keyword": rng.choice(FREQUENCY_WORDS),
            "frequency": rng.choice((2, 3)),
            "relation": "at least",
        }
    if family == "keywords:letter_frequency":
        return {
            "type": family,
            "letter": rng.choice(LETTERS),
            "let_frequency": rng.choice((3, 4, 5)),
            "let_relation": "at least",
        }
    if family == "detectable_format:number_bullet_lists":
        return {"type": family, "num_bullets": rng.choice((2, 3, 4))}
    if family == "length_constraints:number_paragraphs":
        return {"type": family, "num_paragraphs": rng.choice((2, 3))}
    if family in {"change_case:english_lowercase", "change_case:english_capital", "startend:quotation"}:
        return {"type": family}
    if family == "change_case:capital_word_frequency":
        return {
            "type": family,
            "capital_frequency": rng.choice((2, 3, 4)),
            "capital_relation": "at least",
        }
    if family == "startend:end_checker":
        return {"type": family, "end_phrase": rng.choice(END_PHRASES)}
    if family == "detectable_format:number_highlighted_sections":
        return {"type": family, "num_highlights": rng.choice((1, 2))}
    if family == "detectable_format:multiple_sections":
        return {"type": family, "section_spliter": "SECTION", "num_sections": rng.choice((2, 3))}
    raise ValueError(f"unsupported constraint family {family!r}")


def choose_checks(seed: int, row_key: str) -> list[dict[str, Any]]:
    rng = stable_rng(seed, "constraint-checks", row_key)
    wanted = 1 if rng.random() < 0.6 else 2
    families = list(FAMILIES)
    rng.shuffle(families)
    selected = []
    for family in families:
        if all(compatible(family, existing) for existing in selected):
            selected.append(family)
        if len(selected) == wanted:
            break
    if len(selected) != wanted:
        raise RuntimeError(f"could not choose {wanted} compatible constraints")
    return [make_check(family, rng) for family in selected]


def instruction_text(check: dict[str, Any], variant: int) -> str:
    kind = str(check["type"])
    if kind == "punctuation:no_comma":
        return choose(
            (
                "Do not use any commas.",
                "Write the reply without commas.",
                "Leave every comma out of the answer.",
            ),
            variant,
        )
    if kind == "length_constraints:number_words":
        number = int(check["num_words"])
        if str(check["relation"]) == "at least":
            return choose(
                (
                    f"Use at least {number} words.",
                    f"The reply must contain {number} words or more.",
                    f"Write no fewer than {number} words.",
                ),
                variant,
            )
        return choose(
            (
                f"Use fewer than {number} words.",
                f"Keep the reply below {number} words.",
                f"The answer must stay under {number} words.",
            ),
            variant,
        )
    if kind == "keywords:existence":
        words = [str(word) for word in check["keywords"]]
        quoted = ", ".join(f'"{word}"' for word in words)
        if len(words) == 1:
            return choose(
                (
                    f"Include the exact word {quoted}.",
                    f"Use the word {quoted} at least once.",
                    f"The answer must contain the word {quoted}.",
                ),
                variant,
            )
        return choose(
            (
                f"Include each of these exact words: {quoted}.",
                f"Use all of these words at least once: {quoted}.",
                f"The answer must contain these words: {quoted}.",
            ),
            variant,
        )
    if kind == "keywords:forbidden_words":
        words = [str(word) for word in check["forbidden_words"]]
        quoted = ", ".join(f'"{word}"' for word in words)
        if len(words) == 1:
            return choose(
                (
                    f"Do not use the word {quoted}.",
                    f"Avoid the word {quoted} completely.",
                    f"The word {quoted} must not appear.",
                ),
                variant,
            )
        return choose(
            (
                f"Do not use any of these words: {quoted}.",
                f"Avoid all of these words completely: {quoted}.",
                f"None of these words may appear: {quoted}.",
            ),
            variant,
        )
    if kind == "keywords:frequency":
        word = str(check["keyword"])
        frequency = int(check["frequency"])
        return choose(
            (
                f'Use the exact word "{word}" at least {frequency} times.',
                f'Repeat the word "{word}" no fewer than {frequency} times.',
                f'The word "{word}" must appear at least {frequency} times.',
            ),
            variant,
        )
    if kind == "keywords:letter_frequency":
        letter = str(check["letter"])
        frequency = int(check["let_frequency"])
        return choose(
            (
                f'Use the letter "{letter}" at least {frequency} times.',
                f'The letter "{letter}" must appear no fewer than {frequency} times.',
                f'Include at least {frequency} occurrences of the letter "{letter}".',
            ),
            variant,
        )
    if kind == "detectable_format:number_bullet_lists":
        count = int(check["num_bullets"])
        return choose(
            (
                f"Use exactly {count} bullet points, each starting with '-' on its own line.",
                f"Format the answer as exactly {count} hyphen bullet lines.",
                f"Write exactly {count} bullet lines beginning with '-'.",
            ),
            variant,
        )
    if kind == "length_constraints:number_paragraphs":
        count = int(check["num_paragraphs"])
        return choose(
            (
                f"Write exactly {count} paragraphs separated by a line containing only ***.",
                f"Use exactly {count} paragraphs with *** on its own line between them.",
                f"Divide the answer into exactly {count} paragraphs using *** as the separator.",
            ),
            variant,
        )
    if kind == "change_case:english_lowercase":
        return choose(
            (
                "write the entire answer in lowercase letters.",
                "use only lowercase letters in the reply.",
                "do not use any capital letters.",
            ),
            variant,
        )
    if kind == "change_case:english_capital":
        return choose(
            (
                "WRITE THE ENTIRE ANSWER IN CAPITAL LETTERS.",
                "USE ONLY CAPITAL LETTERS IN THE REPLY.",
                "DO NOT USE ANY LOWERCASE LETTERS.",
            ),
            variant,
        )
    if kind == "change_case:capital_word_frequency":
        count = int(check["capital_frequency"])
        return choose(
            (
                f"Include at least {count} words written in all capital letters.",
                f"Use no fewer than {count} fully capitalized words.",
                f"At least {count} words must be written in capitals.",
            ),
            variant,
        )
    if kind == "startend:end_checker":
        phrase = str(check["end_phrase"])
        return choose(
            (
                f"End the answer exactly with: {phrase}",
                f"The final text of the reply must be: {phrase}",
                f"Close the answer with exactly this phrase: {phrase}",
            ),
            variant,
        )
    if kind == "detectable_format:number_highlighted_sections":
        count = int(check["num_highlights"])
        return choose(
            (
                f"Highlight at least {count} sections with single asterisks, like *this*.",
                f"Use single asterisks to highlight no fewer than {count} sections.",
                f"At least {count} parts of the answer must be enclosed in single asterisks.",
            ),
            variant,
        )
    if kind == "detectable_format:multiple_sections":
        count = int(check["num_sections"])
        marker = str(check["section_spliter"])
        labels = ", ".join(f"{marker} {index}" for index in range(1, count + 1))
        return choose(
            (
                f"Divide the answer into exactly {count} sections beginning with {labels}.",
                f"Use exactly {count} sections marked {labels}.",
                f"Structure the reply as exactly {count} sections starting with {labels}.",
            ),
            variant,
        )
    if kind == "startend:quotation":
        return choose(
            (
                "Put the whole answer inside one pair of double quotes.",
                "Enclose the complete reply in double quotes.",
                "The answer must begin and end with a double quote.",
            ),
            variant,
        )
    raise ValueError(f"unsupported constraint family {kind!r}")


def requirement_block(checks: list[dict[str, Any]], seed: int, row_key: str) -> str:
    instructions = []
    for position, check in enumerate(checks, 1):
        encoded = json.dumps(check, sort_keys=True, separators=(",", ":"))
        variant = stable_int(seed, "constraint-text", row_key, position, encoded)
        instructions.append(instruction_text(check, variant))
    if len(instructions) == 1:
        return "Additional requirement: " + instructions[0]
    lines = [f"{index}. {text}" for index, text in enumerate(instructions, 1)]
    return "Additional requirements:\n" + "\n".join(lines)


def direct_text(prompt: str, checks: list[dict[str, Any]], seed: int, row_key: str) -> str:
    return prompt.rstrip() + "\n\n" + requirement_block(checks, seed, row_key)


def rewrite_text(prompt: str, answer: str, checks: list[dict[str, Any]], seed: int, row_key: str) -> str:
    return (
        f"Original request: {prompt.rstrip()}\n\n"
        "Rewrite the text inside the triple quotes. Keep the meaning and change the wording.\n\n"
        f'"""\n{answer}\n"""\n\n' + requirement_block(checks, seed, row_key)
    )


def copy_failing_check(answer: str, seed: int, row_key: str) -> dict[str, Any] | None:
    rng = stable_rng(seed, "rewrite-check", row_key)
    choices = []
    if "," in answer:
        choices.append({"type": "punctuation:no_comma"})
    if any(char.isupper() for char in answer):
        choices.append({"type": "change_case:english_lowercase"})
    if choices:
        return choices[rng.randrange(len(choices))]
    words = sorted((word.casefold() for word in WORD_RE.findall(answer)), key=lambda word: (-len(word), word))
    if not words:
        return None
    return {"type": "keywords:forbidden_words", "forbidden_words": [words[0]]}


def direct_candidates(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    candidates = []
    stats: Counter = Counter()
    for row in messages:
        if row.get("role") != "prompter":
            continue
        stats["user_prompts"] += 1
        if not quality_ok(row):
            stats["quality_dropped"] += 1
            continue
        if toxic(row):
            stats["toxic_dropped"] += 1
            continue
        prompt = clean_text(str(row.get("text") or ""))
        if not MIN_DIRECT_CHARS <= len(prompt) <= MAX_DIRECT_CHARS or contains_template_marker(prompt):
            stats["surface_dropped"] += 1
            continue
        if CONTEXT_RE.search(prompt):
            stats["context_dropped"] += 1
            continue
        candidates.append(candidate(row, prompt, prompt))
    stats["candidates"] = len(candidates)
    return candidates, stats


def candidate(row: dict[str, Any], prompt: str, dedupe_text: str) -> dict[str, Any]:
    return {
        "tree_id": str(row["message_tree_id"]),
        "message_id": str(row["message_id"]),
        "source_split": str(row["source_split"]),
        "rank": row.get("rank"),
        "is_root": not bool(row.get("parent_id")),
        "prompt": prompt,
        "dedupe_text": dedupe_text,
    }


def rewrite_candidates(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    by_id = {str(row["message_id"]): row for row in messages}
    candidates = []
    stats: Counter = Counter()
    for row in messages:
        parent_id = row.get("parent_id")
        if row.get("role") != "assistant" or not parent_id:
            continue
        parent = by_id.get(str(parent_id))
        if not parent or parent.get("parent_id") or parent.get("role") != "prompter":
            continue
        stats["first_replies"] += 1
        if not quality_ok(parent) or not quality_ok(row):
            stats["quality_dropped"] += 1
            continue
        if toxic(parent) or toxic(row):
            stats["toxic_dropped"] += 1
            continue
        prompt = clean_text(str(parent.get("text") or ""))
        answer = clean_text(str(row.get("text") or ""))
        if (
            not prompt
            or not answer
            or len(prompt) > MAX_REWRITE_PROMPT_CHARS
            or not MIN_REWRITE_CHARS <= len(answer) <= MAX_REWRITE_CHARS
            or contains_template_marker(prompt)
            or contains_template_marker(answer)
            or '"""' in answer
            or not WORD_RE.search(answer)
        ):
            stats["surface_dropped"] += 1
            continue
        item = candidate(row, prompt, answer)
        item["answer"] = answer
        item["prompt_message_id"] = str(parent["message_id"])
        candidates.append(item)
    stats["candidates"] = len(candidates)
    return candidates, stats


def overlap_texts(item: dict[str, Any], rewrite: bool) -> list[str]:
    texts = [str(item["prompt"])]
    if rewrite:
        texts.append(str(item["answer"]))
    return texts


def select_candidates(
    candidates: list[dict[str, Any]],
    overlap: OverlapCheck,
    excluded_trees: set[str],
    excluded_texts: set[str],
    rows_wanted: int,
    seed: int,
    kind: str,
    rewrite: bool,
    one_per_tree: bool,
) -> tuple[list[dict[str, Any]], Counter]:
    ordered = sorted(
        candidates,
        key=lambda item: (stable_int(seed, "constraint-order", kind, item["message_id"]), item["message_id"]),
    )
    selected = []
    seen_texts = set()
    seen_trees = set()
    stats: Counter = Counter()
    if rows_wanted <= 0:
        stats["selected"] = 0
        return [], stats
    for item in ordered:
        tree_id = str(item["tree_id"])
        if tree_id in excluded_trees:
            stats["excluded_tree_dropped"] += 1
            continue
        if one_per_tree and tree_id in seen_trees:
            stats["duplicate_tree_dropped"] += 1
            continue
        key = normalized_key(str(item["dedupe_text"]))
        if key in seen_texts:
            stats["duplicate_text_dropped"] += 1
            continue
        if key in excluded_texts:
            stats["distill_text_dropped"] += 1
            continue
        reason = overlap.any(overlap_texts(item, rewrite))
        if reason:
            stats[f"heldout_{reason}_dropped"] += 1
            continue
        seen_texts.add(key)
        seen_trees.add(tree_id)
        selected.append(item)
        if len(selected) >= rows_wanted:
            break
    stats["selected"] = len(selected)
    return selected, stats


def select_direct_candidates(
    candidates: list[dict[str, Any]],
    overlap: OverlapCheck,
    excluded_trees: set[str],
    excluded_texts: set[str],
    rows_wanted: int,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter]:
    roots = [item for item in candidates if item["is_root"]]
    followups = [item for item in candidates if not item["is_root"]]
    root_selected, root_stats = select_candidates(
        roots,
        overlap,
        excluded_trees,
        set(),
        rows_wanted,
        seed,
        "direct-root",
        False,
        False,
    )
    selected_keys = {normalized_key(str(item["dedupe_text"])) for item in root_selected}
    followups = [item for item in followups if normalized_key(str(item["dedupe_text"])) not in selected_keys]
    followup_selected, followup_stats = select_candidates(
        followups,
        overlap,
        excluded_trees,
        excluded_texts,
        max(0, rows_wanted - len(root_selected)),
        seed,
        "direct-followup",
        False,
        False,
    )
    stats = root_stats + followup_stats
    stats["root_selected"] = len(root_selected)
    stats["followup_selected"] = len(followup_selected)
    stats["selected"] = len(root_selected) + len(followup_selected)
    return [*root_selected, *followup_selected], stats


def distill_texts(path: Path) -> tuple[set[str], set[str], set[str], int]:
    user_texts = set()
    all_texts = set()
    trees = set()
    rows = 0
    for row in read_jsonl(path):
        if row.get("source") != "oasst2":
            continue
        rows += 1
        group = str((row.get("meta") or {}).get("group") or "")
        if group.startswith("oasst2-"):
            trees.add(group.removeprefix("oasst2-"))
        for message in row.get("messages", []):
            content = normalized_key(str(message.get("content", "")))
            if content:
                all_texts.add(content)
            if message.get("role") == "user" and content:
                user_texts.add(content)
    return user_texts, all_texts, trees, rows


def ensure_distill_prompts(cache: Path, output_dir: Path, path: Path | None, seed: int) -> Path:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"distill prompt file not found: {path}")
        return path
    default = output_dir / "distill-prompts.jsonl"
    if not default.is_file():
        build_prompt_pool(cache, output_dir, seed)
    return default


def constraint_row(index: int, item: dict[str, Any], rewrite: bool, seed: int) -> dict[str, Any] | None:
    kind = "rewrite" if rewrite else "direct"
    row_key = f"{kind}:{item['message_id']}"
    if rewrite:
        check = copy_failing_check(str(item["answer"]), seed, row_key)
        if check is None:
            return None
        checks = [check]
        content = rewrite_text(str(item["prompt"]), str(item["answer"]), checks, seed, row_key)
    else:
        checks = choose_checks(seed, row_key)
        content = direct_text(str(item["prompt"]), checks, seed, row_key)
    families = [str(check["type"]) for check in checks]
    return {
        "id": f"cf-{kind}-{index:06d}",
        "source": "oasst2-rewrite" if rewrite else "oasst2-constraint",
        "messages": [{"role": "user", "content": content}],
        "checks": checks,
        "meta": {
            "license": "Apache-2.0",
            "dataset": "openassistant-oasst2",
            "revision": OASST2_REVISION,
            "group": f"oasst2-{item['tree_id']}",
            "source_item": str(item["message_id"]),
            "source_split": str(item["source_split"]),
            "rank": item.get("rank"),
            "prompt_kind": kind,
            "constraint_families": families,
            "constraint_count": len(checks),
        },
    }


def build_rows(
    direct: list[dict[str, Any]], rewrite: list[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], Counter]:
    rows = []
    stats: Counter = Counter()
    for index, item in enumerate(direct, 1):
        row = constraint_row(index, item, False, seed)
        if row is not None:
            rows.append(row)
    for index, item in enumerate(rewrite, 1):
        row = constraint_row(index, item, True, seed)
        if row is None:
            stats["rewrite_without_copy_constraint"] += 1
        else:
            rows.append(row)
    rows.sort(key=lambda row: (stable_int(seed, "constraint-row-order", row["id"]), row["id"]))
    stats["rows"] = len(rows)
    return rows, stats


def constraint_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    families: Counter = Counter()
    counts: Counter = Counter()
    for row in rows:
        counts[len(row["checks"])] += 1
        families.update(str(check["type"]) for check in row["checks"])
    return {
        "by_family": dict(sorted(families.items())),
        "by_constraint_count": dict(sorted(counts.items())),
    }


def build_constraint_pool(
    cache: Path,
    output_dir: Path,
    seed: int = SEED,
    rows_wanted: int = POOL_ROWS,
    rewrite_wanted: int = REWRITE_ROWS,
    distill_path: Path | None = None,
) -> dict[str, Any]:
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if str(lock["sources"]["openassistant-oasst2"]["revision"]) != OASST2_REVISION:
        raise ValueError("openassistant-oasst2 revision constant does not match sources.lock")
    raw_dir = cache / "raw"
    checked = ensure_prompt_sources(lock, raw_dir)
    distill_file = ensure_distill_prompts(cache, output_dir, distill_path, seed)
    distill_user_texts, distill_all_texts, distill_trees, distill_oasst_rows = distill_texts(distill_file)

    messages = load_messages(
        [raw_dir / "general" / "oasst2-train.parquet", raw_dir / "general" / "oasst2-validation.parquet"]
    )
    spanish_messages = load_messages(
        [raw_dir / "general" / "oasst1-train.parquet", raw_dir / "general" / "oasst1-validation.parquet"]
    )
    excluded_trees = spanish_test_trees(spanish_messages, seed)
    overlap = OverlapCheck(load_heldout_prompts(Path(__file__).with_name("general_prompts.jsonl")))

    direct_pool, direct_stats = direct_candidates(messages)
    rewrite_pool, rewrite_stats = rewrite_candidates(messages)
    rewrite_selected, rewrite_select_stats = select_candidates(
        rewrite_pool,
        overlap,
        excluded_trees,
        distill_all_texts,
        rewrite_wanted,
        seed,
        "rewrite",
        True,
        True,
    )
    direct_selected, direct_select_stats = select_direct_candidates(
        direct_pool,
        overlap,
        excluded_trees,
        distill_user_texts,
        max(0, rows_wanted - len(rewrite_selected)),
        seed,
    )
    rows, row_stats = build_rows(direct_selected, rewrite_selected, seed)
    direct_user_overlap = sum(
        1 for item in direct_selected if normalized_key(str(item["prompt"])) in distill_user_texts
    )
    direct_tree_overlap = sum(1 for item in direct_selected if str(item["tree_id"]) in distill_trees)
    rewrite_prompt_text_overlap = sum(
        1 for item in rewrite_selected if normalized_key(str(item["prompt"])) in distill_all_texts
    )
    rewrite_answer_text_overlap = sum(
        1 for item in rewrite_selected if normalized_key(str(item["answer"])) in distill_all_texts
    )
    rewrite_text_overlap = sum(
        1
        for item in rewrite_selected
        if normalized_key(str(item["prompt"])) in distill_all_texts
        or normalized_key(str(item["answer"])) in distill_all_texts
    )
    rewrite_tree_overlap = sum(1 for item in rewrite_selected if str(item["tree_id"]) in distill_trees)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_info = write_rows(output_dir / "constraint-prompts.jsonl", rows)
    by_source = Counter(row["source"] for row in rows)
    manifest = {
        "schema": 1,
        "seed": seed,
        "rows_requested": rows_wanted,
        "rewrite_rows_requested": rewrite_wanted,
        "source_files_verified": checked,
        "sources": {
            "oasst2": source_facts(lock, "openassistant-oasst2"),
            "oasst1": source_facts(lock, "openassistant-oasst1"),
        },
        "distill_prompts": {
            "path": str(distill_file),
            "sha256": sha256_file(distill_file),
            "oasst2_rows": distill_oasst_rows,
        },
        "counts": {
            "rows": len(rows),
            "by_source": dict(sorted(by_source.items())),
            "rewrite_share": (by_source.get("oasst2-rewrite", 0) / len(rows)) if rows else 0.0,
            "excluded_trees": len(excluded_trees),
            "distill_user_texts": len(distill_user_texts),
            "distill_all_texts": len(distill_all_texts),
            "distill_trees": len(distill_trees),
            "direct_distill_user_text_overlap": direct_user_overlap,
            "direct_distill_tree_overlap": direct_tree_overlap,
            "rewrite_distill_text_overlap": rewrite_text_overlap,
            "rewrite_distill_prompt_text_overlap": rewrite_prompt_text_overlap,
            "rewrite_distill_answer_text_overlap": rewrite_answer_text_overlap,
            "rewrite_distill_tree_overlap": rewrite_tree_overlap,
            "distill_disjointness": "first-turn roots and rewrite prompt texts are reused when needed; follow-up prompt texts and rewrite answer texts use normalized-text exclusion",
            "direct": {**direct_stats, **{f"select_{key}": value for key, value in direct_select_stats.items()}},
            "rewrite": {**rewrite_stats, **{f"select_{key}": value for key, value in rewrite_select_stats.items()}},
            **row_stats,
            "constraints": constraint_counts(rows),
        },
        "output": output_info,
    }
    manifest_info = write_json_document(output_dir / "constraint-prompts.manifest.json", manifest)
    manifest["manifest"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the verified constraint-following prompt pool")
    parser.add_argument("--cache", required=True, type=Path, help="cache directory outside the repository")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--distill-prompts", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = build_constraint_pool(args.cache, args.output_dir, args.seed, distill_path=args.distill_prompts)
    for source, count in sorted(manifest["counts"]["by_source"].items()):
        print(f"rows {source} {count}")
    output = manifest["output"]
    print(f"file constraint-prompts rows={output['rows']} sha256={output['sha256']}")
    print(f"manifest_sha256 {manifest['manifest']['sha256']}")


if __name__ == "__main__":
    main()
