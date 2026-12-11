"""Build the targeted instruction-preserving replay prompt pool."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from competition.initials.data.constraint_prompts import (
    choose_checks,
    direct_candidates,
    direct_text,
    distill_texts,
    ensure_distill_prompts,
    requirement_block,
    select_candidates,
)
from competition.initials.data.distill_prompts import OverlapCheck, ensure_prompt_sources, source_facts
from competition.initials.data.general import (
    OASST2_REVISION,
    load_heldout_prompts,
    load_messages,
    normalized_key,
    spanish_test_trees,
    token_set,
)
from competition.initials.data.noise import stable_int, stable_rng
from competition.initials.evaluation.jsonl import sha256_file, write_json, write_jsonl

SEED = 42
CONSTRAINT_ROWS = 496
ACRONYM_ROWS = 120
LONGFORM_ROWS = 80
TAIL_ROWS = 16_384
TAIL_REPLAY_ROWS = 928
LONGFORM_WORDS = (200, 250, 300, 400)
SYNTHETIC_LETTER_ROWS = 32
LETTER_WORDS = (
    "plant",
    "orbit",
    "stone",
    "candle",
    "market",
    "harbor",
    "silver",
    "garden",
    "puzzle",
    "window",
    "rocket",
    "bridge",
    "signal",
    "meadow",
    "copper",
    "travel",
    "needle",
    "basket",
    "shadow",
    "timber",
)
LETTER_TEMPLATES = (
    "In a word game I drew the letters {letters}. Suggest a few real words I can make from them.",
    "The tiles in front of me read {letters}. Which shorter words can be formed from some of these letters?",
    "I am solving an anagram puzzle with the letters {letters}. Rearrange them and explain one plausible answer.",
    "For a classroom activity, the cards show {letters}. How could a student use them to practice spelling?",
    "The letters {letters} are written on separate cards. How many distinct arrangements are possible, ignoring repeats?",
    "A word puzzle gives the sequence {letters}. Suggest one word that uses most of these letters and explain the choice.",
    "I found wooden blocks marked {letters}. Think of a simple word game a child could play with them.",
    "The crossword helper shows the letters {letters}. What letters would you try first when looking for words?",
    "These letters were picked at random: {letters}. Are there any common prefixes or suffixes hidden in them?",
    "The game board has the letters {letters}. Give a brief strategy for making the highest-scoring word.",
)
SYNTHETIC_TOPICS = (
    "home gardening",
    "personal budgeting",
    "bicycle maintenance",
    "sleep hygiene",
    "web security",
    "healthy cooking",
    "public speaking",
    "learning a foreign language",
    "time management",
    "basic photography",
    "job interviews",
    "remote teamwork",
    "digital privacy",
    "repairing small appliances",
    "training a dog",
    "planning a hiking trip",
    "reducing household energy use",
    "organizing a community event",
    "caring for houseplants",
    "writing clear documentation",
    "managing email",
    "preparing for a power outage",
    "choosing a used car",
    "starting a small business",
    "reading scientific papers",
    "teaching children mathematics",
    "maintaining good posture",
    "planning meals for a week",
    "backing up personal files",
    "resolving workplace conflict",
)
SYNTHETIC_TASKS = (
    "Write a practical guide to {topic} for {audience}.",
    "Explain {topic} to {audience} in clear language.",
    "Compare two common approaches to {topic} for {audience}.",
    "Write a short essay about how {topic} affects everyday life.",
    "Create a step-by-step plan for learning about {topic}.",
    "Write an email asking an expert for advice about {topic}.",
    "Describe common mistakes people make with {topic}.",
    "Tell a story in which {topic} changes the main character's decision.",
    "Draft a helpful FAQ about {topic}.",
    "Explain the risks and benefits of {topic} for {audience}.",
)
SYNTHETIC_AUDIENCES = (
    "a complete beginner",
    "a busy parent",
    "a high-school student",
    "a small-business owner",
    "a new employee",
)
ACRONYM_TERMS = (
    "VPN",
    "API",
    "SQL",
    "HTML",
    "CSS",
    "GPU",
    "CPU",
    "AI",
    "USB",
    "GPS",
    "RAM",
    "DNS",
    "HTTP",
    "JSON",
    "YAML",
    "PDF",
    "LED",
    "VR",
    "AR",
    "IDE",
)
ACRONYM_TASKS = (
    "Explain what {term} is used for, assuming the reader is new to the topic.",
    "Write a short troubleshooting guide for a beginner having trouble with {term}.",
    "Compare {term} with {other} and explain when each one is appropriate.",
    "Describe three practical uses of {term} in ordinary work or study.",
    "Write a brief lesson that teaches a student the basics of {term}.",
    "Explain common mistakes people make when first using {term}.",
)
SPACED_LETTER_LIST_RE = re.compile(r"(?<!\w)(?:[A-Z]\s+){2,}[A-Z](?!\w)|(?<!\w)(?:[a-z]\s+){3,}[a-z](?!\w)")
LETTER_LIST_RE = re.compile(
    r"(?<!\w)(?:[A-Z]\s+){2,}[A-Z](?!\w)|(?<!\w)(?:[a-z]\s+){3,}[a-z](?!\w)|(?<!\w)(?:[A-Z]\.\s*){2,}"
)
ACRONYM_RE = re.compile(r"(?<![\w.])(?:[A-Z]{2,}|(?:[A-Z]\.\s*){2,})(?![\w])")
STANDALONE_BAD_RE = re.compile(
    r"^(?:because\b|how about\b|what about\b|so why\b|why do people do it\b|and\b|now\b|but\b|well\b"
    r"|i actually wanted\b|you (?:didn'?t|did not|forgot|missed)\b|thanks!?\b|thank you\b|yes\b|no\b|ok\b|okay\b|continue\b|go on\b)"
    r"|^(?:please )?(?:rewrite|reply|respond)\b.{0,60}\b(?:more legible|more concise|again|better)\b"
    r"|\bbest one for beginners?\b"
    r"|\b(?:above response|your last answer|the previous response|that answer|this response)\b",
    re.IGNORECASE,
)


def prompt_kind(text: str) -> str | None:
    if SPACED_LETTER_LIST_RE.search(text):
        return "letter-list"
    if ACRONYM_RE.search(text):
        return "acronym"
    return None


def acronym_texts(item: dict[str, Any]) -> list[str]:
    return [str(item["prompt"])]


def longform_check(seed: int, row_key: str) -> dict[str, Any]:
    count = LONGFORM_WORDS[stable_int(seed, "instruction-longform-words", row_key) % len(LONGFORM_WORDS)]
    return {"type": "length_constraints:number_words", "relation": "at least", "num_words": count}


def target_row(index: int, kind: str, item: dict[str, Any], seed: int) -> dict[str, Any]:
    row_key = f"{kind}:{item['message_id']}"
    prompt = str(item["prompt"])
    checks = []
    if kind == "constraint":
        checks = choose_checks(seed, row_key)
        content = direct_text(prompt, checks, seed, row_key)
        families = [str(check["type"]) for check in checks]
    elif kind == "longform":
        checks = [longform_check(seed, row_key)]
        content = prompt.rstrip() + "\n\n" + requirement_block(checks, seed, row_key)
        families = [str(check["type"]) for check in checks]
    elif kind in {"letter-list", "acronym"}:
        content = prompt
        families = [kind]
    else:
        raise ValueError(f"unknown instruction replay kind {kind!r}")
    synthetic = str(item["source_split"]) == "synthetic"
    return {
        "id": f"ip-{kind}-{index:06d}",
        "source": f"synthetic-{kind}" if synthetic else f"oasst2-{kind}",
        "messages": [{"role": "user", "content": content}],
        **({"checks": checks} if checks else {}),
        "meta": {
            "license": "Apache-2.0",
            "dataset": "initials-instruction-replay" if synthetic else "openassistant-oasst2",
            "revision": "instruction-replay-v1" if synthetic else OASST2_REVISION,
            "group": str(item["tree_id"]) if synthetic else f"oasst2-{item['tree_id']}",
            "source_item": str(item["message_id"]),
            "source_split": str(item["source_split"]),
            "rank": item.get("rank"),
            "prompt_kind": kind,
            "constraint_families": families,
            "constraint_count": len(checks),
        },
    }


def target_rows(
    constraint_items: list[dict[str, Any]],
    acronym_items: list[dict[str, Any]],
    longform_items: list[dict[str, Any]],
    seed: int = SEED,
) -> list[dict[str, Any]]:
    rows = []
    for index, item in enumerate(constraint_items, 1):
        rows.append(target_row(index, "constraint", item, seed))
    for index, item in enumerate(acronym_items, 1):
        rows.append(target_row(index, str(item["prompt_kind"]), item, seed))
    for index, item in enumerate(longform_items, 1):
        rows.append(target_row(index, "longform", item, seed))
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("instruction replay rows contain duplicate ids")
    rows.sort(key=lambda row: (stable_int(seed, "instruction-row-order", row["id"]), row["id"]))
    return rows


def _selected_keys(items: list[dict[str, Any]]) -> set[str]:
    return {normalized_key(str(item["dedupe_text"])) for item in items}


def _without_keys(items: list[dict[str, Any]], keys: set[str]) -> list[dict[str, Any]]:
    return [item for item in items if normalized_key(str(item["dedupe_text"])) not in keys]


def synthetic_letter_items(rows_wanted: int, seed: int, overlap: OverlapCheck) -> list[dict[str, Any]]:
    items = []
    position = 0
    while len(items) < rows_wanted and position < len(LETTER_WORDS) * len(LETTER_TEMPLATES) * 2:
        rng = stable_rng(seed, "synthetic-letter-item", position)
        word = LETTER_WORDS[rng.randrange(len(LETTER_WORDS))]
        template = LETTER_TEMPLATES[rng.randrange(len(LETTER_TEMPLATES))]
        letters = " ".join(word.upper())
        text = template.format(letters=letters)
        position += 1
        if normalized_key(text) in {normalized_key(str(item["dedupe_text"])) for item in items}:
            continue
        if overlap.any([text]):
            continue
        items.append(
            {
                "tree_id": f"synthetic-letter-{position}",
                "message_id": f"synthetic-letter-{position}",
                "source_split": "synthetic",
                "rank": None,
                "is_root": True,
                "prompt": text,
                "dedupe_text": text,
                "prompt_kind": "letter-list",
            }
        )
    if len(items) < rows_wanted:
        raise ValueError(f"only {len(items)} synthetic letter-list prompts could be built")
    return items


def standalone_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if not STANDALONE_BAD_RE.search(str(item["prompt"]))]


def synthetic_acronym_items(rows_wanted: int, seed: int, overlap: OverlapCheck) -> list[dict[str, Any]]:
    items = []
    position = 0
    combinations = len(ACRONYM_TERMS) * (len(ACRONYM_TERMS) - 1) * len(ACRONYM_TASKS)
    while len(items) < rows_wanted and position < combinations * 2:
        rng = stable_rng(seed, "synthetic-acronym-item", position)
        term = ACRONYM_TERMS[rng.randrange(len(ACRONYM_TERMS))]
        other = ACRONYM_TERMS[rng.randrange(len(ACRONYM_TERMS))]
        if other == term:
            position += 1
            continue
        task = ACRONYM_TASKS[rng.randrange(len(ACRONYM_TASKS))]
        text = task.format(term=term, other=other)
        position += 1
        if normalized_key(text) in {normalized_key(str(item["dedupe_text"])) for item in items}:
            continue
        if overlap.any([text]):
            continue
        items.append(
            {
                "tree_id": f"synthetic-acronym-{position}",
                "message_id": f"synthetic-acronym-{position}",
                "source_split": "synthetic",
                "rank": None,
                "is_root": True,
                "prompt": text,
                "dedupe_text": text,
                "prompt_kind": "acronym",
            }
        )
    if len(items) < rows_wanted:
        raise ValueError(f"only {len(items)} synthetic acronym prompts could be built")
    return items


def synthetic_general_items(rows_wanted: int, seed: int, overlap: OverlapCheck) -> list[dict[str, Any]]:
    items = []
    position = 0
    combinations = len(SYNTHETIC_TOPICS) * len(SYNTHETIC_TASKS) * len(SYNTHETIC_AUDIENCES)
    while len(items) < rows_wanted and position < combinations * 2:
        rng = stable_rng(seed, "synthetic-general-item", position)
        topic = SYNTHETIC_TOPICS[rng.randrange(len(SYNTHETIC_TOPICS))]
        task = SYNTHETIC_TASKS[rng.randrange(len(SYNTHETIC_TASKS))]
        audience = SYNTHETIC_AUDIENCES[rng.randrange(len(SYNTHETIC_AUDIENCES))]
        text = task.format(topic=topic, audience=audience)
        position += 1
        if normalized_key(text) in {normalized_key(str(item["dedupe_text"])) for item in items}:
            continue
        if overlap.any([text]):
            continue
        items.append(
            {
                "tree_id": f"synthetic-general-{position}",
                "message_id": f"synthetic-general-{position}",
                "source_split": "synthetic",
                "rank": None,
                "is_root": True,
                "prompt": text,
                "dedupe_text": text,
                "prompt_kind": None,
            }
        )
    if len(items) < rows_wanted:
        raise ValueError(f"only {len(items)} synthetic general prompts could be built")
    return items


def select_prefer_root(
    items: list[dict[str, Any]],
    overlap: OverlapCheck,
    excluded_trees: set[str],
    excluded_texts: set[str],
    rows_wanted: int,
    seed: int,
    label: str,
    allow_followups: bool = True,
) -> tuple[list[dict[str, Any]], Counter]:
    """Select root prompts first, then optionally fill any shortage with standalone follow-up prompts."""
    root_items = [item for item in items if item.get("is_root")]
    follow_items = [item for item in items if not item.get("is_root")]
    selected, root_stats = select_candidates(
        root_items, overlap, excluded_trees, excluded_texts, rows_wanted, seed, label, False, False
    )
    stats: Counter = Counter({f"root_{key}": value for key, value in root_stats.items()})
    if allow_followups and len(selected) < rows_wanted:
        selected_keys = _selected_keys(selected)
        extra, follow_stats = select_candidates(
            _without_keys(follow_items, selected_keys),
            overlap,
            excluded_trees,
            excluded_texts | selected_keys,
            rows_wanted - len(selected),
            seed,
            label + "-followup",
            False,
            False,
        )
        stats.update({f"followup_{key}": value for key, value in follow_stats.items()})
        selected = [*selected, *extra]
    stats["root_rows"] = sum(1 for item in selected if item.get("is_root"))
    stats["followup_rows"] = sum(1 for item in selected if not item.get("is_root"))
    return selected, stats


def select_targeted(
    direct_pool: list[dict[str, Any]],
    overlap: OverlapCheck,
    excluded_trees: set[str],
    excluded_texts: set[str],
    seed: int,
    constraint_wanted: int,
    acronym_wanted: int,
    longform_wanted: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter]:
    stats: Counter = Counter()
    standalone_pool = standalone_items(direct_pool)
    stats["standalone_dropped"] = len(direct_pool) - len(standalone_pool)
    direct_pool = standalone_pool
    letter_pool = [item for item in direct_pool if prompt_kind(str(item["prompt"])) == "letter-list"]
    acronym_pool = [item for item in direct_pool if prompt_kind(str(item["prompt"])) == "acronym"]
    synthetic_target = min(SYNTHETIC_LETTER_ROWS, acronym_wanted)
    natural_target = max(0, acronym_wanted - synthetic_target)
    letters, letter_stats = select_prefer_root(
        letter_pool,
        overlap,
        excluded_trees,
        excluded_texts,
        natural_target,
        seed,
        "letter-list",
    )
    stats.update({f"letter_{key}": value for key, value in letter_stats.items()})
    for item in letters:
        item["prompt_kind"] = "letter-list"
    selected_keys = _selected_keys(letters)

    acronyms, acronym_stats = select_prefer_root(
        _without_keys(acronym_pool, selected_keys),
        overlap,
        excluded_trees,
        excluded_texts | selected_keys,
        max(0, natural_target - len(letters)),
        seed,
        "acronym",
        False,
    )
    stats.update({f"acronym_{key}": value for key, value in acronym_stats.items()})
    for item in acronyms:
        item["prompt_kind"] = "acronym"
    natural_items = [*letters, *acronyms]
    selected_keys |= _selected_keys(acronyms)
    synthetic_needed = max(0, acronym_wanted - len(natural_items))
    synthetic_letter_count = min(SYNTHETIC_LETTER_ROWS, synthetic_needed)
    synthetic_letters = synthetic_letter_items(synthetic_letter_count, seed, overlap)
    synthetic_acronyms = synthetic_acronym_items(synthetic_needed - synthetic_letter_count, seed, overlap)
    synthetic_items = [*synthetic_letters, *synthetic_acronyms]
    acronym_items = [*natural_items, *synthetic_items]
    stats["synthetic_letter_selected"] = len(synthetic_letters)
    stats["synthetic_acronym_selected"] = len(synthetic_acronyms)

    longform, longform_stats = select_prefer_root(
        _without_keys(direct_pool, selected_keys),
        overlap,
        excluded_trees,
        excluded_texts | selected_keys,
        longform_wanted,
        seed,
        "longform",
    )
    stats.update({f"longform_{key}": value for key, value in longform_stats.items()})
    selected_keys |= _selected_keys(longform)

    constraints, constraint_stats = select_prefer_root(
        _without_keys(direct_pool, selected_keys),
        overlap,
        excluded_trees,
        excluded_texts | selected_keys,
        constraint_wanted,
        seed,
        "targeted-constraint",
        False,
    )
    if len(constraints) < constraint_wanted:
        synthetic_constraints = synthetic_general_items(constraint_wanted - len(constraints), seed, overlap)
        constraints = [*constraints, *synthetic_constraints]
        stats["synthetic_constraint_selected"] = len(synthetic_constraints)
    stats.update({f"constraint_{key}": value for key, value in constraint_stats.items()})
    stats["letter_candidates"] = len(letter_pool)
    stats["acronym_candidates"] = len(acronym_pool)
    stats["total_acronym_rows"] = len(acronym_items)
    stats["total_longform_rows"] = len(longform)
    stats["total_constraint_rows"] = len(constraints)
    return constraints, acronym_items, longform, stats


def output_overlap_report(rows: list[dict[str, Any]], heldout_prompts: list[str]) -> dict[str, Any]:
    heldout_exact = {normalized_key(prompt) for prompt in heldout_prompts}
    heldout_tokens = [token_set(prompt) for prompt in heldout_prompts]
    exact = 0
    maximum = 0.0
    at_half = 0
    at_point_eight = 0
    for row in rows:
        text = str(row["messages"][0]["content"])
        exact += int(normalized_key(text) in heldout_exact)
        tokens = token_set(text)
        score = max(
            (len(tokens & heldout) / len(tokens | heldout) for heldout in heldout_tokens if tokens and heldout),
            default=0.0,
        )
        maximum = max(maximum, score)
        at_half += int(score >= 0.5)
        at_point_eight += int(score >= 0.8)
    return {
        "method": "normalized exact match plus Jaccard token-overlap maximum against all 1,428 general-check prompts",
        "exact_matches": exact,
        "max_jaccard": maximum,
        "jaccard_at_least_0_5": at_half,
        "jaccard_at_least_0_8": at_point_eight,
    }


def instruction_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: Counter = Counter()
    families: Counter = Counter()
    for row in rows:
        meta = row.get("meta") or {}
        kind = str(meta.get("prompt_kind", "unknown"))
        by_kind[kind] += 1
        families.update(str(family) for family in meta.get("constraint_families", []))
    return {
        "by_prompt_kind": dict(sorted(by_kind.items())),
        "by_family": dict(sorted(families.items())),
    }


def build_instruction_pool(
    cache: Path,
    output_dir: Path,
    seed: int = SEED,
    constraint_wanted: int = CONSTRAINT_ROWS,
    acronym_wanted: int = ACRONYM_ROWS,
    longform_wanted: int = LONGFORM_ROWS,
    distill_path: Path | None = None,
) -> dict[str, Any]:
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if str(lock["sources"]["openassistant-oasst2"]["revision"]) != OASST2_REVISION:
        raise ValueError("openassistant-oasst2 revision constant does not match sources.lock")
    raw_dir = cache / "raw"
    checked = ensure_prompt_sources(lock, raw_dir)
    distill_file = ensure_distill_prompts(cache, output_dir, distill_path, seed)
    distill_user_texts, _distill_all_texts, distill_trees, distill_oasst_rows = distill_texts(distill_file)
    messages = load_messages(
        [raw_dir / "general" / "oasst2-train.parquet", raw_dir / "general" / "oasst2-validation.parquet"]
    )
    spanish_messages = load_messages(
        [raw_dir / "general" / "oasst1-train.parquet", raw_dir / "general" / "oasst1-validation.parquet"]
    )
    excluded_trees = spanish_test_trees(spanish_messages, seed) | distill_trees
    heldout_prompts = load_heldout_prompts(Path(__file__).with_name("general_prompts.jsonl"))
    overlap = OverlapCheck(heldout_prompts)
    direct_pool, direct_stats = direct_candidates(messages)
    constraints, acronyms, longform, select_stats = select_targeted(
        direct_pool,
        overlap,
        excluded_trees,
        distill_user_texts,
        seed,
        constraint_wanted,
        acronym_wanted,
        longform_wanted,
    )
    rows = target_rows(constraints, acronyms, longform, seed)
    heldout_keys = {
        normalized_key(prompt) for prompt in load_heldout_prompts(Path(__file__).with_name("general_prompts.jsonl"))
    }
    heldout_overlap = sum(
        normalized_key(str(message["content"])) in heldout_keys
        for row in rows
        for message in row["messages"]
        if message.get("role") == "user"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "instruction-prompts.jsonl"
    write_jsonl(output_path, rows)
    manifest = {
        "schema": 1,
        "seed": seed,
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
        "requested": {
            "constraint": constraint_wanted,
            "acronym_or_letter_list": acronym_wanted,
            "longform": longform_wanted,
        },
        "counts": {
            "rows": len(rows),
            "heldout_exact_prompt_overlap": heldout_overlap,
            "output_overlap": output_overlap_report(rows, heldout_prompts),
            "direct": direct_stats,
            **select_stats,
            "output": instruction_counts(rows),
        },
        "tail_proposal": {
            "tail_rows": TAIL_ROWS,
            "tail_replay_rows": TAIL_REPLAY_ROWS,
            "targeted_replay_rows": len(rows),
            "existing_replay_rows_retained": max(0, TAIL_REPLAY_ROWS - len(rows)),
            "targeted_share_of_replay": len(rows) / TAIL_REPLAY_ROWS,
            "targeted_share_of_tail": len(rows) / TAIL_ROWS,
        },
        "output": {"path": str(output_path), "rows": len(rows), "sha256": sha256_file(output_path)},
    }
    manifest_path = output_dir / "instruction-prompts.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--constraint-rows", type=int, default=CONSTRAINT_ROWS)
    parser.add_argument("--acronym-rows", type=int, default=ACRONYM_ROWS)
    parser.add_argument("--longform-rows", type=int, default=LONGFORM_ROWS)
    parser.add_argument("--distill-prompts", type=Path)
    args = parser.parse_args()
    for name, value in (
        ("constraint", args.constraint_rows),
        ("acronym", args.acronym_rows),
        ("longform", args.longform_rows),
    ):
        if value < 0:
            parser.error(f"--{name}-rows must be non-negative")
    manifest = build_instruction_pool(
        args.cache,
        args.output_dir,
        args.seed,
        args.constraint_rows,
        args.acronym_rows,
        args.longform_rows,
        args.distill_prompts,
    )
    for kind, count in sorted(manifest["counts"]["output"]["by_prompt_kind"].items()):
        print(f"rows {kind} {count}")
    output = manifest["output"]
    print(f"file instruction-prompts rows={output['rows']} sha256={output['sha256']}")
    print(f"manifest_sha256 {manifest['manifest']['sha256']}")


if __name__ == "__main__":
    main()
