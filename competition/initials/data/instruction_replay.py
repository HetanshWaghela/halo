"""Build targeted and decontaminated instruction-preserving replay prompts."""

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
from competition.initials.data.contamination import normalize_words
from competition.initials.data.distill_prompts import OverlapCheck, ensure_prompt_sources, source_facts
from competition.initials.data.general import (
    OASST2_REVISION,
    load_heldout_prompts,
    load_messages,
    normalized_key,
    spanish_test_trees,
)
from competition.initials.data.general import token_set as targeted_token_set
from competition.initials.data.instruction_satisfiability import scan_prompt_rows
from competition.initials.data.instruction_vocab import (
    OFFTOPIC_REQUIRED_WORDS,
    topic_vocabulary,
    usable_task_words,
)
from competition.initials.data.noise import stable_int, stable_rng
from competition.initials.evaluation.jsonl import read_jsonl, sha256_file, write_json, write_jsonl
from competition.initials.evaluation.rule_verifiers import TRAIN_FAMILY_TYPES, validate_replay_checks

SEED = 42
CONSTRAINT_ROWS = 496
TARGETED_ACRONYM_ROWS = 120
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
    heldout_tokens = [targeted_token_set(prompt) for prompt in heldout_prompts]
    exact = 0
    maximum = 0.0
    at_half = 0
    at_point_eight = 0
    for row in rows:
        text = str(row["messages"][0]["content"])
        exact += int(normalized_key(text) in heldout_exact)
        tokens = targeted_token_set(text)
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
    acronym_wanted: int = TARGETED_ACRONYM_ROWS,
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


RULE_ROWS = 1_400
LETTER_ROWS = 44
ACRONYM_ROWS = 42
SPELLING_ROWS = 42
PLAIN_ROWS = LETTER_ROWS + ACRONYM_ROWS + SPELLING_ROWS
JACCARD_LIMIT = 0.5

TOPICS = (
    "a weekly reset for a small apartment",
    "growing herbs on a shaded balcony",
    "planning a low-cost birthday picnic",
    "organizing a shared household calendar",
    "learning basic bicycle maintenance",
    "packing lunch without single-use containers",
    "making a tiny entryway easier to use",
    "keeping houseplants healthy through winter",
    "preparing a simple emergency kit",
    "choosing durable clothes for daily wear",
    "starting a neighborhood tool-sharing shelf",
    "planning meals around seasonal vegetables",
    "reducing noise in a rented room",
    "setting up a comfortable reading corner",
    "training a dog to greet visitors calmly",
    "introducing two cats in one home",
    "keeping a family photo collection organized",
    "creating a rain-aware walking commute",
    "repairing a loose cabinet hinge",
    "decluttering a kitchen drawer",
    "planning a beginner sewing project",
    "learning basic bread baking",
    "hosting a small board-game evening",
    "building a simple compost routine",
    "making a shared chore list fair",
    "preparing for a first day in a new job",
    "organizing digital files across devices",
    "backing up personal documents safely",
    "choosing a password manager for a family",
    "cleaning up a messy spreadsheet",
    "writing a concise cover letter",
    "preparing for a community presentation",
    "setting boundaries around evening screen time",
    "planning a quiet study space",
    "learning touch typing as an adult",
    "practicing a musical instrument consistently",
    "sketching everyday objects for beginners",
    "recording better audio for a home video",
    "editing vacation photos without overdoing it",
    "planning a scenic train day trip",
    "packing efficiently for a two-night stay",
    "choosing shoes for long city walks",
    "staying comfortable on a long bus ride",
    "reading a paper map on a hike",
    "preparing a campsite kitchen box",
    "learning bird calls in a local park",
    "identifying common trees in autumn",
    "starting a nature journal",
    "photographing insects in a garden",
    "caring for a small aquarium",
    "setting up a safe home workshop",
    "sharpening kitchen knives carefully",
    "maintaining a sewing machine",
    "cleaning a laptop keyboard safely",
    "extending the life of a phone battery",
    "organizing cables behind a desk",
    "troubleshooting a slow home network",
    "setting up a home media server",
    "writing a small python utility",
    "debugging a script that stops early",
    "documenting a personal software project",
    "learning spreadsheet formulas through practice",
    "making a simple budget workbook",
    "tracking subscriptions without stress",
    "planning a monthly savings habit",
    "comparing notebooks for daily planning",
    "running an effective errands loop",
    "preparing a polite complaint letter",
    "making a difficult phone call easier",
    "taking useful minutes in a club meeting",
    "welcoming a new neighbor",
    "organizing a block cleanup morning",
    "creating a book-club discussion plan",
    "choosing a craft for a rainy afternoon",
    "teaching a child to measure ingredients",
    "planning a museum visit with grandparents",
    "packing a carry-on for changing weather",
    "cooking rice with consistent texture",
    "using leftover beans creatively",
    "making soup from seasonal produce",
    "preparing breakfast before a busy morning",
    "keeping reusable water bottles clean",
    "arranging furniture in a narrow living room",
    "improving lighting in a basement room",
    "hanging pictures without damaging walls",
    "weatherproofing a drafty window",
    "sorting paperwork for tax season",
    "creating a simple home inventory",
    "planning a vegetable patch for beginners",
    "keeping seedlings alive indoors",
    "choosing native flowers for a small yard",
    "maintaining a balcony planter in summer",
    "learning basic car-care checks",
    "preparing a bicycle for spring",
    "organizing a community garden shift",
    "writing clear instructions for house sitters",
    "making travel easier with a pet",
    "creating a calm bedtime routine",
    "stretching gently after desk work",
    "building a habit of daily walks",
    "preparing for a first swimming lesson",
    "learning the rules of a new card game",
    "making a trivia evening fair for mixed teams",
    "designing a scavenger hunt indoors",
    "writing a memorable toast for a friend",
)

TASKS = (
    "Explain {topic} to someone who is just starting.",
    "Write a practical guide about {topic}.",
    "Give advice on {topic} for a beginner.",
    "Describe common mistakes people make with {topic} and how to avoid them.",
    "Create a step-by-step plan for {topic}.",
    "Write an encouraging note for someone trying {topic}.",
    "Compare two simple approaches to {topic}.",
    "Draft a friendly checklist for {topic}.",
    "Answer a neighbor's question about {topic}.",
    "Write a short lesson on {topic}.",
    "Suggest how a family can make progress with {topic}.",
    "Prepare talking points for a community meeting about {topic}.",
    "Write an FAQ about {topic}.",
    "Tell a concise story about someone working on {topic}.",
    "Write a balanced review of {topic}.",
    "Propose a weekend project involving {topic}.",
    "Summarize the first things to know about {topic}.",
    "Write a realistic plan for {topic} on a small budget.",
    "Explain how to teach {topic} to a friend.",
    "Draft questions and answers about {topic}.",
    "Write an overview of {topic} for a local newsletter.",
    "Help a reader decide where to begin with {topic}.",
    "Share practical tips for {topic}.",
    "Write a calm explanation of {topic} for a busy reader.",
)

PARAGRAPH_SEPARATOR_CYCLE = ("***", "blank_line") * 9 + ("---", "---")
MARKDOWN_KIND_CYCLE = ("bullets",) * 4 + ("headers",)
HIGHLIGHT_STYLE_CYCLE = ("single", "single", "single", "double", "double")
VERSE_FRACTION_DENOMINATOR = 20
VERSE_ROWS_PER_TWENTY = 3

AFTER_RULE_FRAMINGS = (
    "Before you answer, keep this requirement in mind: {rules}",
    "As you write, follow this requirement exactly: {rules}",
    "The response also needs to satisfy this condition: {rules}",
    "Hold the answer to this requirement: {rules}",
    "While completing the task, observe this rule: {rules}",
    "Do not overlook this additional instruction: {rules}",
    "The reader expects the answer to meet this condition: {rules}",
    "For this answer, the following requirement is mandatory: {rules}",
    "Treat this requirement as part of the task: {rules}",
    "Your reply must also comply with this instruction: {rules}",
    "Alongside the main task, satisfy this requirement: {rules}",
    "The answer should be shaped by this rule: {rules}",
    "Be careful to meet this additional condition: {rules}",
    "This formatting requirement applies to the whole answer: {rules}",
    "Work this requirement into how you write the answer: {rules}",
    "The submission is not complete unless it meets this rule: {rules}",
    "Apply this extra constraint throughout the response: {rules}",
    "Check the final answer against this requirement: {rules}",
    "The task includes one more condition: {rules}",
    "Keep this added instruction in force from start to finish: {rules}",
    "Write with this requirement in view: {rules}",
    "The answer must follow this additional rule: {rules}",
    "Before finishing, make sure the response meets this condition: {rules}",
    "Carry out the task under this constraint: {rules}",
)

VERSE_TEMPLATES = (
    "Write a poem about {topic}.",
    "Compose a short song about {topic}.",
    "Write a rap verse about {topic}.",
)

FAMILY_ORDER = tuple(TRAIN_FAMILY_TYPES)

LEADING_RULE_LINES = (
    "Follow this extra rule:",
    "Apply this formatting rule:",
    "The answer also has to meet this rule:",
    "Keep this requirement in force:",
)
LEADING_PAIR_LINES = (
    "Follow these extra rules:",
    "Apply both of these requirements:",
    "The answer also has to meet both rules below:",
    "Keep these two requirements in force:",
)


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalize_words(text).split())


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def load_general_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def general_text_index(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = []
    for row in rows:
        prompt = str(row.get("prompt") or "")
        answer = str(row.get("answer") or "")
        indexed.append(
            {
                "id": str(row.get("id")),
                "category": str(row.get("category")),
                "prompt": prompt,
                "answer": answer,
                "prompt_key": normalize_words(prompt),
                "answer_key": normalize_words(answer),
                "tokens": token_set(prompt),
            }
        )
    return indexed


def vocabulary_pool(words: tuple[str, ...] | list[str]) -> list[str]:
    pool = []
    for word in words:
        cleaned = str(word).strip()
        if len(cleaned) > 2 and " " not in cleaned and cleaned not in pool:
            pool.append(cleaned)
    return pool


def choose_family_check(
    family: str,
    rng: Any,
    state: Counter,
    topic: str,
    task_text: str,
    excluded_words: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    occurrence = state[family]
    state[family] += 1
    if family == "blank_paragraphs":
        return {
            "type": "length_constraints:number_paragraphs",
            "num_paragraphs": rng.randint(2, 6),
            "separator": PARAGRAPH_SEPARATOR_CYCLE[occurrence % len(PARAGRAPH_SEPARATOR_CYCLE)],
        }
    if family == "markdown_bullets":
        if MARKDOWN_KIND_CYCLE[occurrence % len(MARKDOWN_KIND_CYCLE)] == "bullets":
            return {
                "type": "detectable_format:number_bullet_lists",
                "num_bullets": rng.randint(1, 10),
                "bullet_marker": "*",
            }
        return {"type": "detectable_format:number_markdown_headers", "num_headers": rng.randint(1, 3)}
    if family == "highlights":
        return {
            "type": "detectable_format:number_highlighted_sections",
            "num_highlights": rng.randint(1, 10),
            "highlight_style": HIGHLIGHT_STYLE_CYCLE[occurrence % len(HIGHLIGHT_STYLE_CYCLE)],
        }
    if family == "lowercase":
        return {"type": "change_case:english_lowercase"}
    if family == "capitals":
        return {"type": "change_case:english_capital"}
    if family == "word_count":
        if occurrence % 4 == 3:
            return {
                "type": "length_constraints:number_words",
                "relation": "at least",
                "num_words": rng.randint(300, 480),
            }
        if rng.random() < 0.58:
            return {
                "type": "length_constraints:number_words",
                "relation": "at least",
                "num_words": rng.randint(30, 299),
            }
        return {
            "type": "length_constraints:number_words",
            "relation": "less than",
            "num_words": rng.randint(30, 480),
        }
    if family == "quotation":
        return {"type": "startend:quotation"}
    if family == "banned_words":
        count = rng.choice((1, 1, 2))
        task_based = occurrence % 20 < 13
        source = usable_task_words(task_text) if task_based else topic_vocabulary(topic)
        pool = [word for word in vocabulary_pool(source) if word.casefold() not in excluded_words]
        if len(pool) < count:
            raise ValueError(f"not enough banned-word choices for {topic!r}")
        return {
            "type": "keywords:forbidden_words",
            "forbidden_words": sorted(rng.sample(pool, count)),
            "word_source": "task_text" if task_based else "topic",
        }
    if family == "required_words":
        count = rng.choice((1, 1, 2))
        off_topic = occurrence % 4 != 3
        task_key = task_text.casefold()
        if off_topic:
            source = tuple(
                word
                for word in OFFTOPIC_REQUIRED_WORDS
                if word.casefold() not in task_key
                and word.casefold() not in {item.casefold() for item in topic_vocabulary(topic)}
            )
        else:
            source = topic_vocabulary(topic)
        pool = [word for word in vocabulary_pool(source) if word.casefold() not in excluded_words]
        if len(pool) < count:
            raise ValueError(f"not enough required-word choices for {topic!r}")
        return {
            "type": "keywords:existence",
            "keywords": sorted(rng.sample(pool, count)),
            "word_source": "off_topic" if off_topic else "topic",
        }
    raise ValueError(f"unsupported training family {family!r}")


def compatible_families(left: str, right: str) -> bool:
    if left == right:
        return False
    return {left, right} != {"lowercase", "capitals"}


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    return singular if count == 1 else (plural_form or singular + "s")


def rule_instruction(check: dict[str, Any], rng: Any) -> str:
    kind = str(check["type"])
    if kind == "length_constraints:number_paragraphs":
        count = int(check["num_paragraphs"])
        separator = str(check.get("separator", "***"))
        noun = plural(count, "paragraph")
        if separator == "blank_line":
            detail = "separating them with one blank line"
            marker = "blank lines"
        elif separator == "***":
            detail = "separating them with three asterisks on their own line (***)"
            marker = "***"
        elif separator == "---":
            detail = "separating them with three hyphens on their own line (---)"
            marker = "---"
        else:
            raise ValueError(f"unsupported paragraph separator {separator!r}")
        return rng.choice(
            (
                f"Keep the reply to exactly {count} {noun}, {detail}.",
                f"Write exactly {count} {noun} and use {marker} between them.",
                f"Use {count} {noun} in all, {detail}.",
            )
            if separator != "blank_line"
            else (
                f"Keep the reply to exactly {count} {noun}, {detail}.",
                f"Write exactly {count} {noun} and separate them with one blank line.",
                f"Use {count} {noun} in all, {detail}.",
            )
        )
    if kind == "detectable_format:number_bullet_lists":
        count = int(check["num_bullets"])
        noun = plural(count, "line")
        bullet_noun = plural(count, "bullet")
        return rng.choice(
            (
                f"Use exactly {count} markdown bullet {noun}, each beginning with '* '.",
                f"Format the substance as exactly {count} asterisk-marked markdown {bullet_noun}, each starting with '* '.",
                f"Include exactly {count} lines that start with the markdown bullet marker '* '.",
            )
        )
    if kind == "detectable_format:number_markdown_headers":
        count = int(check["num_headers"])
        noun = plural(count, "heading")
        return rng.choice(
            (
                f"Open exactly {count} {plural(count, 'part')} with markdown {noun}.",
                f"Use precisely {count} markdown {noun} in the reply.",
                f"Structure the answer with exactly {count} markdown {noun}.",
            )
        )
    if kind == "detectable_format:number_highlighted_sections":
        count = int(check["num_highlights"])
        style = str(check.get("highlight_style", ""))
        noun = plural(count, "phrase")
        if style == "single":
            style_text = "single asterisks, as in *this example*"
            style_name = "single-asterisk"
        elif style == "double":
            style_text = "double asterisks, as in **this example**"
            style_name = "double-asterisk"
        else:
            style_text = "asterisks"
            style_name = "asterisk"
        return rng.choice(
            (
                f"Mark at least {count} short {noun} with {style_text}.",
                f"Use {style_name} emphasis on no fewer than {count} separate {noun}.",
                f"Highlight a minimum of {count} distinct {noun} with {style_text}.",
            )
        )
    if kind == "change_case:english_lowercase":
        return rng.choice(
            (
                "Write the whole response in lowercase letters, including names and the first letter of sentences.",
                "Use lowercase throughout; no capital letters may appear anywhere.",
                "Keep every alphabetic character in lowercase.",
            )
        )
    if kind == "change_case:english_capital":
        return rng.choice(
            (
                "Write the whole response in capital letters.",
                "Use capital letters throughout, with no lowercase characters.",
                "Put every alphabetic character in uppercase.",
            )
        )
    if kind == "length_constraints:number_words":
        count = int(check["num_words"])
        if str(check["relation"]) == "at least":
            return rng.choice(
                (
                    f"Write at least {count} words.",
                    f"Make the answer {count} words or longer.",
                    f"Do not stop before reaching {count} words.",
                )
            )
        return rng.choice(
            (
                f"Stay below {count} words.",
                f"Keep the answer shorter than {count} words.",
                f"Use fewer than {count} words in total.",
            )
        )
    if kind == "startend:quotation":
        return rng.choice(
            (
                "Place the entire reply inside double quotation marks.",
                "Start the answer with a double quote and finish it with a matching double quote.",
                "Wrap everything you write in double quotes.",
            )
        )
    if kind == "keywords:forbidden_words":
        words = [str(word) for word in check["forbidden_words"]]
        quoted = ", ".join(f"'{word}'" for word in words)
        return rng.choice(
            (
                f"Do not use the word {quoted}." if len(words) == 1 else f"Do not use any of these words: {quoted}.",
                f"Avoid {quoted} completely." if len(words) == 1 else f"Avoid every one of these words: {quoted}.",
                f"The word {quoted} must be absent." if len(words) == 1 else f"These words must be absent: {quoted}.",
            )
        )
    if kind == "keywords:existence":
        words = [str(word) for word in check["keywords"]]
        quoted = ", ".join(f"'{word}'" for word in words)
        return rng.choice(
            (
                f"Include the word {quoted} at least once."
                if len(words) == 1
                else f"Include each of these words at least once: {quoted}.",
                f"Use {quoted} somewhere in the answer." if len(words) == 1 else f"Use all of these words: {quoted}.",
                f"The answer needs the word {quoted}."
                if len(words) == 1
                else f"The answer needs these words: {quoted}.",
            )
        )
    raise ValueError(f"unsupported replay check {kind!r}")


def without_final_period(text: str) -> str:
    return text.rstrip().removesuffix(".")


def lowercase_initial(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def inline_requirement_text(base_text: str, instructions: list[str]) -> str:
    stem = without_final_period(base_text)
    pieces = [lowercase_initial(without_final_period(text)) for text in instructions]
    if len(pieces) == 1:
        return f"{stem}, and comply with this requirement: {pieces[0]}."
    return f"{stem}, and comply with these requirements: {pieces[0]}; {pieces[1]}."


def after_requirement_text(base_text: str, instructions: list[str], rng: Any) -> str:
    framing = rng.choice(AFTER_RULE_FRAMINGS)
    return base_text.rstrip() + "\n\n" + framing.format(rules=" ".join(instructions))


def compose_rule_prompt(base_text: str, instructions: list[str], placement: str, rng: Any) -> str:
    if placement == "inline":
        return inline_requirement_text(base_text, instructions)
    if placement == "after":
        return after_requirement_text(base_text, instructions, rng)
    raise ValueError(f"unsupported rule placement {placement!r}")


def verse_task_text(topic: str, seed: int, base_text: str) -> str:
    rng = stable_rng(seed, "instruction-verse", base_text)
    return rng.choice(VERSE_TEMPLATES).format(topic=topic)


def topic_task_pairs(seed: int) -> list[tuple[int, int, str]]:
    pairs = []
    for topic_index, topic in enumerate(TOPICS):
        for task_index, task in enumerate(TASKS):
            pairs.append((topic_index, task_index, task.format(topic=topic)))
    stable_rng(seed, "instruction-topic-order").shuffle(pairs)
    return pairs


def family_assignments(rule_rows: int, seed: int) -> list[list[str]]:
    singles = list(FAMILY_ORDER)
    stable_rng(seed, "instruction-single-order").shuffle(singles)
    pairs = []
    for left_index, left in enumerate(FAMILY_ORDER):
        for right in FAMILY_ORDER[left_index + 1 :]:
            if compatible_families(left, right):
                pairs.append((left, right))
    stable_rng(seed, "instruction-pair-order").shuffle(pairs)
    assignments = []
    single_cursor = 0
    pair_cursor = 0
    for index in range(rule_rows):
        if index % 5 in {2, 4}:
            assignments.append(list(pairs[pair_cursor % len(pairs)]))
            pair_cursor += 1
        else:
            assignments.append([singles[single_cursor % len(singles)]])
            single_cursor += 1
    return assignments


def exact_or_topic_reuse(
    text: str, topic: str, indexed_general: list[dict[str, Any]]
) -> tuple[bool, bool, str | None]:
    key = normalize_words(text)
    topic_key = normalize_words(topic)
    exact = any(key == row["prompt_key"] for row in indexed_general)
    topic_hit = next((str(row["id"]) for row in indexed_general if topic_key and topic_key in row["prompt_key"]), None)
    return exact, bool(topic_hit), topic_hit


def max_jaccard_for(text: str, indexed_general: list[dict[str, Any]]) -> tuple[float, str | None]:
    tokens = token_set(text)
    best = 0.0
    best_id = None
    for row in indexed_general:
        score = jaccard(tokens, row["tokens"])
        if score > best:
            best = score
            best_id = str(row["id"])
    return best, best_id


def generated_row(
    index: int,
    base_text: str,
    topic: str,
    task_index: int,
    families: list[str],
    seed: int,
    state: Counter,
    placement: str,
    verse: bool,
) -> dict[str, Any]:
    row_key = f"rule-{index}-{base_text}-{placement}-{verse}"
    rng = stable_rng(seed, "instruction-rule", row_key)
    checks_by_family = {}
    banned: frozenset[str] = frozenset()
    for family in sorted(families, key=lambda item: item != "banned_words"):
        checks_by_family[family] = choose_family_check(family, rng, state, topic, base_text, banned)
        if family == "banned_words":
            banned = frozenset(word.casefold() for word in checks_by_family[family]["forbidden_words"])
    checks = [checks_by_family[family] for family in families]
    validate_replay_checks(checks)
    instructions = [rule_instruction(check, rng) for check in checks]
    content = compose_rule_prompt(base_text, instructions, placement, rng)
    return {
        "id": f"ir-rule-{index:06d}",
        "source": "instruction-replay",
        "messages": [{"role": "user", "content": content}],
        "checks": checks,
        "rule_free_task": base_text,
        "meta": {
            "license": "CC0-1.0",
            "dataset": "project-written-instruction-replay",
            "revision": "2",
            "group": f"instruction-replay-{index:06d}",
            "source_item": f"topic-{topic}",
            "prompt_kind": "rule",
            "rule_families": families,
            "topic": topic,
            "base_prompt": base_text,
            "task_index": task_index,
            "rule_placement": placement,
            "verse": verse,
        },
    }


def answer_reuse(text: str, indexed_general: list[dict[str, Any]]) -> tuple[int, int]:
    key = normalize_words(text)
    exact = sum(bool(row["answer_key"]) and key == row["answer_key"] for row in indexed_general)
    contained = sum(len(row["answer_key"].split()) >= 4 and row["answer_key"] in key for row in indexed_general)
    return exact, contained


def build_rule_rows(
    indexed_general: list[dict[str, Any]], rule_rows: int = RULE_ROWS, seed: int = SEED
) -> tuple[list[dict[str, Any]], Counter]:
    rows = []
    stats: Counter = Counter()
    generation_state: Counter = Counter()
    assignments = family_assignments(rule_rows * 2, seed)
    assignment_index = 0
    for topic_index, task_index, base_text in topic_task_pairs(seed):
        if len(rows) >= rule_rows:
            break
        topic = TOPICS[topic_index]
        exact, topic_hit, topic_id = exact_or_topic_reuse(base_text, topic, indexed_general)
        if exact:
            stats["general_exact_base_dropped"] += 1
            continue
        if topic_hit:
            stats["general_topic_dropped"] += 1
            stats[f"topic_hit_{topic_id}"] += 1
            continue
        score, _match_id = max_jaccard_for(base_text, indexed_general)
        if score >= JACCARD_LIMIT:
            stats["general_jaccard_base_dropped"] += 1
            continue
        families = assignments[assignment_index]
        assignment_index += 1
        row_index = len(rows) + 1
        verse = row_index % VERSE_FRACTION_DENOMINATOR in set(range(VERSE_ROWS_PER_TWENTY))
        task_text = verse_task_text(topic, seed, base_text) if verse else base_text
        placement = "inline" if row_index % 2 == 1 else "after"
        try:
            row = generated_row(
                row_index, task_text, topic, task_index, families, seed, generation_state, placement, verse
            )
        except ValueError:
            stats["unsatisfiable_or_unwordable_combination_dropped"] += 1
            continue
        full_text = str(row["messages"][0]["content"])
        full_score, _full_match = max_jaccard_for(full_text, indexed_general)
        if full_score >= JACCARD_LIMIT:
            stats["general_jaccard_full_dropped"] += 1
            continue
        rows.append(row)
    if len(rows) < rule_rows:
        raise RuntimeError(f"only {len(rows)} decontaminated rule rows available, wanted {rule_rows}")
    stats["rule_rows"] = len(rows)
    return rows, stats


def letter_prompt_rows(count: int, seed: int) -> list[dict[str, Any]]:
    templates = (
        "In a word puzzle I have the letters {letters}. Which ordinary English words can I make from them?",
        "These tiles came up in a word game: {letters}. What valid words should I look for?",
        "I am solving an anagram puzzle with {letters}. Can you suggest real words using those letters?",
        "The letters on my rack are {letters}. What words can be spelled from some or all of them?",
    )
    rng = stable_rng(seed, "letter-prompts")
    vowels = "aeiou"
    consonants = "bcdfgmnprstv"
    rows = []
    used = set()
    while len(rows) < count:
        letters = sorted(rng.sample(consonants, 4) + rng.sample(vowels, 2))
        rng.shuffle(letters)
        letters_text = " ".join(letter.upper() for letter in letters)
        if letters_text in used:
            continue
        used.add(letters_text)
        template = templates[len(rows) % len(templates)]
        content = template.format(letters=letters_text)
        rows.append(plain_row(len(rows) + 1, "letter-list", content, {"letter_set": letters_text}, seed))
    return rows


ACRONYM_SUBJECTS = (
    "USB",
    "PDF",
    "GPS",
    "VPN",
    "HDMI",
    "ATM",
    "HVAC",
    "LED",
    "LCD",
    "RAM",
    "CPU",
    "URL",
    "HTML",
    "SQL",
    "ZIP",
    "JPEG",
    "PNG",
    "FAQ",
    "DIY",
    "ETA",
    "PIN",
    "SIM",
    "NFC",
    "RFID",
    "USB-C",
    "Wi-Fi",
    "LAN",
    "WAN",
    "PDF/A",
    "ISO",
    "OCR",
    "CAD",
    "BMI",
    "SPF",
    "LED-LCD",
    "CRT",
    "SSD",
    "HDD",
    "API",
    "CSV",
    "GPSR",
    "IBAN",
)
ACRONYM_TEMPLATES = (
    "What does {term} stand for, and what is it used for?",
    "Can you explain {term} in plain language?",
    "How does {term} work, and when would someone use it?",
    "What is the practical difference between {term} and a similar older technology?",
    "Why do people use {term}, and what are its limits?",
)


def acronym_prompt_rows(count: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        term = ACRONYM_SUBJECTS[index % len(ACRONYM_SUBJECTS)]
        template = ACRONYM_TEMPLATES[index % len(ACRONYM_TEMPLATES)]
        rows.append(plain_row(index + 1, "acronym", template.format(term=term), {"acronym": term}, seed))
    return rows


SPELLING_WORDS = (
    "necessary",
    "accommodate",
    "maintenance",
    "embarrass",
    "occurrence",
    "recommend",
    "separate",
    "definitely",
    "receive",
    "believe",
    "calendar",
    "cemetery",
    "colleague",
    "conscious",
    "discipline",
    "existence",
    "foreign",
    "guarantee",
    "harass",
    "immediate",
    "independent",
    "jewelry",
    "judgment",
    "leisure",
    "license",
    "millennium",
    "noticeable",
    "occasionally",
    "perseverance",
    "privilege",
    "questionnaire",
    "rhythm",
    "siege",
    "threshold",
    "tomorrow",
    "vacuum",
    "withhold",
    "write",
    "knight",
    "gnome",
    "pneumonia",
    "bureau",
)
SPELLING_TEMPLATES = (
    "How do you spell '{word}'?",
    "What is the correct spelling of the word pronounced like '{word}'?",
    "Please spell '{word}' and use it in one short sentence.",
    "Which letters are doubled in the spelling of '{word}'?",
)


def spelling_prompt_rows(count: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        word = SPELLING_WORDS[index % len(SPELLING_WORDS)]
        template = SPELLING_TEMPLATES[index % len(SPELLING_TEMPLATES)]
        rows.append(plain_row(index + 1, "spelling", template.format(word=word), {"spelling_word": word}, seed))
    return rows


def plain_row(index: int, kind: str, content: str, extra: dict[str, Any], seed: int) -> dict[str, Any]:
    row_id = f"ir-{kind}-{index:06d}"
    meta = {
        "license": "CC0-1.0",
        "dataset": "project-written-instruction-replay",
        "revision": "1",
        "group": row_id,
        "source_item": row_id,
        "prompt_kind": kind,
        **extra,
    }
    return {
        "id": row_id,
        "source": "instruction-replay",
        "messages": [{"role": "user", "content": content}],
        "meta": meta,
    }


def plain_prompt_rows(seed: int = SEED) -> list[dict[str, Any]]:
    rows = [
        *letter_prompt_rows(LETTER_ROWS, seed),
        *acronym_prompt_rows(ACRONYM_ROWS, seed),
        *spelling_prompt_rows(SPELLING_ROWS, seed),
    ]
    stable_rng(seed, "plain-instruction-order").shuffle(rows)
    return rows


def contamination_report(rows: list[dict[str, Any]], general_rows: list[dict[str, Any]]) -> dict[str, Any]:
    indexed_general = general_text_index(general_rows)
    exact_matches = []
    exact_base_matches = []
    topic_reuse = []
    answer_exact = []
    answer_contained = []
    worst = []
    base_worst = []
    over_limit = []
    base_over_limit = []
    for row in rows:
        text = str(row["messages"][0]["content"])
        base_text = str((row.get("meta") or {}).get("base_prompt") or text)
        key = normalize_words(text)
        base_key = normalize_words(base_text)
        topic_key = normalize_words(str((row.get("meta") or {}).get("topic") or ""))
        for general in indexed_general:
            if key == general["prompt_key"]:
                exact_matches.append({"generated_id": row["id"], "general_id": general["id"]})
            if base_key == general["prompt_key"]:
                exact_base_matches.append({"generated_id": row["id"], "general_id": general["id"]})
            if topic_key and topic_key in general["prompt_key"]:
                topic_reuse.append({"generated_id": row["id"], "general_id": general["id"]})
        tokens = token_set(text)
        base_tokens = token_set(base_text)
        best = 0.0
        best_id = None
        base_best = 0.0
        base_best_id = None
        for general in indexed_general:
            score = jaccard(tokens, general["tokens"])
            if score > best:
                best = score
                best_id = str(general["id"])
            base_score = jaccard(base_tokens, general["tokens"])
            if base_score > base_best:
                base_best = base_score
                base_best_id = str(general["id"])
        entry = {"generated_id": row["id"], "general_id": best_id, "jaccard": round(best, 6)}
        base_entry = {"generated_id": row["id"], "general_id": base_best_id, "jaccard": round(base_best, 6)}
        worst.append(entry)
        base_worst.append(base_entry)
        if best >= JACCARD_LIMIT:
            over_limit.append(entry)
        if base_best >= JACCARD_LIMIT:
            base_over_limit.append(base_entry)
        exact_count, contained_count = answer_reuse(text, indexed_general)
        if exact_count:
            answer_exact.append({"generated_id": row["id"], "matches": exact_count})
        if contained_count:
            answer_contained.append({"generated_id": row["id"], "matches": contained_count})
    worst.sort(key=lambda item: (-item["jaccard"], item["generated_id"]))
    base_worst.sort(key=lambda item: (-item["jaccard"], item["generated_id"]))
    return {
        "schema": 1,
        "method": {
            "normalization": "lowercase, punctuation and symbols as spaces, whitespace collapsed",
            "jaccard": "word-set intersection over union on the complete generated prompt",
            "jaccard_limit": JACCARD_LIMIT,
            "answer_reuse": "exact normalized generated prompt equality plus containment of gold answers of four or more words",
            "topic_reuse": "generated topic phrase containment in a general-check prompt",
        },
        "counts": {
            "generated_rows": len(rows),
            "general_rows": len(indexed_general),
            "exact_prompt_matches": len(exact_matches),
            "exact_base_prompt_matches": len(exact_base_matches),
            "topic_reuse": len(topic_reuse),
            "rows_at_or_over_jaccard_limit": len(over_limit),
            "base_rows_at_or_over_jaccard_limit": len(base_over_limit),
            "answer_exact_reuse": len(answer_exact),
            "answer_contained_reuse": len(answer_contained),
        },
        "max_jaccard": worst[0]["jaccard"] if worst else 0.0,
        "max_base_jaccard": base_worst[0]["jaccard"] if base_worst else 0.0,
        "highest_overlaps": worst[:30],
        "highest_base_overlaps": base_worst[:30],
        "exact_prompt_matches": exact_matches,
        "exact_base_prompt_matches": exact_base_matches,
        "topic_reuse": topic_reuse,
        "rows_at_or_over_jaccard_limit": over_limit,
        "base_rows_at_or_over_jaccard_limit": base_over_limit,
        "answer_exact_reuse": answer_exact,
        "answer_contained_reuse": answer_contained,
    }


def prompt_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = Counter(str((row.get("meta") or {}).get("prompt_kind", "unknown")) for row in rows)
    families = Counter()
    pair_count = 0
    for row in rows:
        row_families = (row.get("meta") or {}).get("rule_families") or []
        families.update(str(family) for family in row_families)
        pair_count += int(len(row_families) == 2)
    return {
        "rows": len(rows),
        "by_prompt_kind": dict(sorted(kinds.items())),
        "by_rule_family": dict(sorted(families.items())),
        "two_rule_rows": pair_count,
        "one_rule_rows": sum(1 for row in rows if len((row.get("meta") or {}).get("rule_families") or []) == 1),
    }


def word_minimum_bin(check: dict[str, Any]) -> str | None:
    if str(check.get("type")) != "length_constraints:number_words" or str(check.get("relation")) != "at least":
        return None
    count = int(check["num_words"])
    if 30 <= count <= 149:
        return "30-149"
    if 150 <= count <= 299:
        return "150-299"
    if 300 <= count <= 480:
        return "300-480"
    return "outside-30-480"


def prompt_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    separators: Counter = Counter()
    highlight_styles: Counter = Counter()
    markdown_types: Counter = Counter()
    minimum_bins: Counter = Counter()
    word_rules = 0
    placements: Counter = Counter()
    banned_sources: Counter = Counter()
    required_sources: Counter = Counter()
    verse = 0
    for row in rows:
        meta = row.get("meta") or {}
        if meta.get("prompt_kind") != "rule":
            continue
        placements[str(meta.get("rule_placement", "unknown"))] += 1
        verse += int(bool(meta.get("verse")))
        base_text = str(meta.get("base_prompt") or row["messages"][0]["content"])
        base_key = base_text.casefold()
        topic_vocab = {word.casefold() for word in topic_vocabulary(str(meta.get("topic") or ""))}
        for check in row.get("checks") or []:
            kind = str(check.get("type"))
            if kind == "length_constraints:number_paragraphs":
                separators[str(check.get("separator", "***"))] += 1
            elif kind == "detectable_format:number_highlighted_sections":
                highlight_styles[str(check.get("highlight_style", "generic"))] += 1
            elif kind == "detectable_format:number_bullet_lists":
                markdown_types["explicit_asterisk_bullets"] += 1
            elif kind == "detectable_format:number_markdown_headers":
                markdown_types["markdown_headers"] += 1
            elif kind == "keywords:forbidden_words":
                words = [str(word).casefold() for word in check.get("forbidden_words") or []]
                banned_sources[
                    str(
                        check.get("word_source")
                        or ("task_text" if any(word in base_key for word in words) else "topic")
                    )
                ] += 1
            elif kind == "keywords:existence":
                words = [str(word).casefold() for word in check.get("keywords") or []]
                required_sources[
                    str(
                        check.get("word_source")
                        or ("topic" if any(word in topic_vocab or word in base_key for word in words) else "off_topic")
                    )
                ] += 1
            else:
                minimum = word_minimum_bin(check)
                if kind == "length_constraints:number_words":
                    word_rules += 1
                if minimum:
                    minimum_bins[minimum] += 1
    total_banned = sum(banned_sources.values())
    total_required = sum(required_sources.values())
    total_markdown = sum(markdown_types.values())
    total_minimums = sum(minimum_bins.values())
    return {
        "paragraph_separators": dict(sorted(separators.items())),
        "highlight_styles": dict(sorted(highlight_styles.items())),
        "markdown_types": dict(sorted(markdown_types.items())),
        "requested_word_minimum_bins": dict(sorted(minimum_bins.items())),
        "word_rule_instances": word_rules,
        "rule_placements": dict(sorted(placements.items())),
        "verse_rows": verse,
        "verse_share": verse / sum(placements.values()) if placements else 0.0,
        "banned_word_sources": dict(sorted(banned_sources.items())),
        "banned_task_text_share": banned_sources["task_text"] / total_banned if total_banned else 0.0,
        "required_word_sources": dict(sorted(required_sources.items())),
        "required_off_topic_share": required_sources["off_topic"] / total_required if total_required else 0.0,
        "explicit_bullet_share_of_markdown": (
            markdown_types["explicit_asterisk_bullets"] / total_markdown if total_markdown else 0.0
        ),
        "high_minimum_300_480_share_of_word_minimums": (
            minimum_bins["300-480"] / total_minimums if total_minimums else 0.0
        ),
        "high_minimum_300_480_share_of_word_rules": minimum_bins["300-480"] / word_rules if word_rules else 0.0,
    }


def sample_facets(row: dict[str, Any]) -> set[str]:
    meta = row.get("meta") or {}
    if meta.get("prompt_kind") != "rule":
        return set()
    facets = {f"family:{family}" for family in meta.get("rule_families") or []}
    facets.add(f"placement:{meta.get('rule_placement')}")
    if meta.get("verse"):
        facets.add("verse")
    for check in row.get("checks") or []:
        if str(check.get("type")) == "length_constraints:number_paragraphs":
            facets.add(f"separator:{check.get('separator', '***')}")
        if str(check.get("type")) == "detectable_format:number_highlighted_sections":
            facets.add(f"highlight:{check.get('highlight_style', 'generic')}")
    return facets


def select_sample_rows(
    rows: list[dict[str, Any]], count: int = 30, require_coverage: bool = True
) -> list[dict[str, Any]]:
    rule_rows = [row for row in rows if (row.get("meta") or {}).get("prompt_kind") == "rule"]
    required = {f"family:{family}" for family in FAMILY_ORDER}
    required.update({"placement:inline", "placement:after", "verse"})
    required.update({"separator:***", "separator:blank_line", "separator:---"})
    required.update({"highlight:single", "highlight:double"})
    selected = []
    selected_ids = set()
    covered = set()
    while len(selected) < min(count, len(rule_rows)):
        best = None
        best_new = -1
        for row in rule_rows:
            if row["id"] in selected_ids:
                continue
            new_count = len(sample_facets(row) - covered)
            if new_count > best_new or best is None:
                best = row
                best_new = new_count
        if best is None:
            break
        selected.append(best)
        selected_ids.add(best["id"])
        covered.update(sample_facets(best))
        if covered >= required and len(selected) < count:
            remaining = [row for row in rule_rows if row["id"] not in selected_ids]
            needed = count - len(selected)
            selected.extend(remaining[:needed])
            break
    if len(selected) < count:
        selected_ids = {row["id"] for row in selected}
        selected.extend(row for row in rows if row["id"] not in selected_ids)
        selected = selected[:count]
    missing = sorted(required - covered)
    if require_coverage and missing:
        raise RuntimeError(f"30-row sample cannot cover required facets: {missing}")
    if len(selected) != count:
        raise RuntimeError(f"sample has {len(selected)} rows, expected {count}")
    return selected


def build_prompt_file(
    general_check_path: Path,
    output_dir: Path,
    seed: int = SEED,
    rule_rows: int = RULE_ROWS,
) -> dict[str, Any]:
    general_rows = load_general_rows(general_check_path)
    indexed_general = general_text_index(general_rows)
    rules, selection_stats = build_rule_rows(indexed_general, rule_rows, seed)
    plain = plain_prompt_rows(seed)
    rows = [*rules, *plain]
    report = contamination_report(rows, general_rows)
    if (
        report["counts"]["exact_prompt_matches"]
        or report["counts"]["exact_base_prompt_matches"]
        or report["counts"]["topic_reuse"]
        or report["counts"]["rows_at_or_over_jaccard_limit"]
        or report["counts"]["base_rows_at_or_over_jaccard_limit"]
    ):
        raise RuntimeError("generated prompts failed decontamination")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "instruction-replay-prompts.jsonl"
    write_jsonl(output_path, rows)
    report_path = output_dir / "overlap-report.json"
    write_json(report_path, report)
    sample_path = output_dir / "prompt-sample-30.jsonl"
    write_jsonl(sample_path, select_sample_rows(rows, require_coverage=rule_rows >= 100))
    satisfiability = scan_prompt_rows(rows)
    satisfiability_path = output_dir / "satisfiability-report.json"
    write_json(satisfiability_path, satisfiability)
    if satisfiability["failed_rows"]:
        raise RuntimeError(f"mechanical satisfiability scan failed for {satisfiability['failed_rows']} rule rows")
    manifest = {
        "schema": 1,
        "seed": seed,
        "requested": {"rule_rows": rule_rows, "plain_rows": len(plain)},
        "counts": {
            **prompt_counts(rows),
            **dict(sorted(selection_stats.items())),
            "distribution": prompt_distribution(rows),
        },
        "general_check": {
            "path": str(general_check_path),
            "rows": len(general_rows),
            "sha256": sha256_file(general_check_path),
        },
        "satisfiability": {
            "path": str(satisfiability_path),
            "sha256": sha256_file(satisfiability_path),
            "rule_rows": satisfiability["rule_rows"],
            "passing_rows": satisfiability["passing_rows"],
        },
        "decontamination": {
            "path": str(report_path),
            "sha256": sha256_file(report_path),
            "max_jaccard": report["max_jaccard"],
            "exact_prompt_matches": report["counts"]["exact_prompt_matches"],
            "rows_at_or_over_jaccard_limit": report["counts"]["rows_at_or_over_jaccard_limit"],
        },
        "outputs": {
            "prompts": {"path": str(output_path), "rows": len(rows), "sha256": sha256_file(output_path)},
            "sample": {"path": str(sample_path), "rows": 30, "sha256": sha256_file(sample_path)},
        },
    }
    manifest_path = output_dir / "instruction-replay-prompts.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest"] = {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--general-check",
        type=Path,
        default=None,
        help="general-check prompt file for the round-10 replay prompt build",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--constraint-rows", type=int, default=CONSTRAINT_ROWS)
    parser.add_argument("--acronym-rows", type=int, default=TARGETED_ACRONYM_ROWS)
    parser.add_argument("--longform-rows", type=int, default=LONGFORM_ROWS)
    parser.add_argument("--distill-prompts", type=Path)
    parser.add_argument("--rule-rows", type=int, default=RULE_ROWS)
    args = parser.parse_args()
    if args.cache is not None and args.general_check is not None:
        parser.error("--cache and --general-check select different prompt builders; pass only one")
    if args.cache is not None:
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
        return

    general_check = args.general_check or Path(__file__).with_name("general_prompts.jsonl")
    manifest = build_prompt_file(general_check, args.output_dir, args.seed, args.rule_rows)
    counts = manifest["counts"]
    print(
        f"rows={counts['rows']} rule_rows={counts['by_prompt_kind'].get('rule', 0)} plain_rows={counts['rows'] - counts['by_prompt_kind'].get('rule', 0)}"
    )
    print(f"max_jaccard={manifest['decontamination']['max_jaccard']}")
    print(f"sha256={manifest['outputs']['prompts']['sha256']}")


if __name__ == "__main__":
    main()
