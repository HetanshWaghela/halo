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

REQUIRED_WORDS = (
    "lantern",
    "meadow",
    "compass",
    "harvest",
    "ribbon",
    "ember",
    "careful",
    "practical",
    "quiet",
    "bright",
    "patient",
    "useful",
)
FORBIDDEN_WORDS = (
    "very",
    "really",
    "actually",
    "important",
    "probably",
    "stuff",
    "nice",
    "great",
    "just",
    "literally",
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


def choose_family_check(family: str, rng: Any) -> dict[str, Any]:
    if family == "blank_paragraphs":
        return {
            "type": "length_constraints:number_paragraphs",
            "num_paragraphs": rng.choice((2, 3, 3, 4)),
            "separator": "blank_line",
        }
    if family == "markdown_bullets":
        if rng.random() < 0.68:
            return {"type": "detectable_format:number_bullet_lists", "num_bullets": rng.choice((2, 3, 4, 5))}
        return {"type": "detectable_format:number_markdown_headers", "num_headers": rng.choice((1, 2, 3))}
    if family == "highlights":
        return {"type": "detectable_format:number_highlighted_sections", "num_highlights": rng.choice((1, 2))}
    if family == "lowercase":
        return {"type": "change_case:english_lowercase"}
    if family == "capitals":
        return {"type": "change_case:english_capital"}
    if family == "word_count":
        if rng.random() < 0.56:
            return {
                "type": "length_constraints:number_words",
                "relation": "at least",
                "num_words": rng.choice((70, 90, 110, 140)),
            }
        return {
            "type": "length_constraints:number_words",
            "relation": "less than",
            "num_words": rng.choice((120, 150, 190, 230)),
        }
    if family == "quotation":
        return {"type": "startend:quotation"}
    if family == "banned_words":
        count = rng.choice((1, 1, 2))
        return {"type": "keywords:forbidden_words", "forbidden_words": sorted(rng.sample(FORBIDDEN_WORDS, count))}
    if family == "required_words":
        count = rng.choice((1, 1, 2))
        return {"type": "keywords:existence", "keywords": sorted(rng.sample(REQUIRED_WORDS, count))}
    raise ValueError(f"unsupported training family {family!r}")


def compatible_families(left: str, right: str) -> bool:
    if left == right:
        return False
    return {left, right} != {"lowercase", "capitals"}


def rule_instruction(check: dict[str, Any], rng: Any) -> str:
    kind = str(check["type"])
    if kind == "length_constraints:number_paragraphs" and check.get("separator") == "blank_line":
        count = int(check["num_paragraphs"])
        return rng.choice(
            (
                f"Keep the reply to exactly {count} paragraphs, with one empty line between paragraphs and no symbolic divider.",
                f"Write exactly {count} paragraphs. Separate them only with blank lines.",
                f"Use {count} paragraphs in all, each split from the next by one empty line.",
            )
        )
    if kind == "detectable_format:number_bullet_lists":
        count = int(check["num_bullets"])
        return rng.choice(
            (
                f"Use exactly {count} markdown bullet lines.",
                f"Format the substance as {count} markdown bullets, no more and no fewer.",
                f"Include exactly {count} lines that start as markdown bullets.",
            )
        )
    if kind == "detectable_format:number_markdown_headers":
        count = int(check["num_headers"])
        return rng.choice(
            (
                f"Open exactly {count} part{'s' if count != 1 else ''} with markdown headings.",
                f"Use precisely {count} markdown heading{'s' if count != 1 else ''} in the reply.",
                f"Structure the answer with exactly {count} markdown heading{'s' if count != 1 else ''}.",
            )
        )
    if kind == "detectable_format:number_highlighted_sections":
        count = int(check["num_highlights"])
        return rng.choice(
            (
                f"Mark at least {count} short phrases with single asterisks, as in *this example*.",
                f"Use single-asterisk emphasis on no fewer than {count} separate phrases.",
                f"Highlight a minimum of {count} distinct phrases with one asterisk on each side.",
            )
        )
    if kind == "change_case:english_lowercase":
        return rng.choice(
            (
                "write the whole response in lowercase letters, including names and the first letter of sentences.",
                "use lowercase throughout; no capital letters may appear anywhere.",
                "keep every alphabetic character in lowercase.",
            )
        )
    if kind == "change_case:english_capital":
        return rng.choice(
            (
                "WRITE THE WHOLE RESPONSE IN CAPITAL LETTERS.",
                "USE CAPITAL LETTERS THROUGHOUT, WITH NO LOWERCASE CHARACTERS.",
                "PUT EVERY ALPHABETIC CHARACTER IN UPPERCASE.",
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


def requirement_text(checks: list[dict[str, Any]], rng: Any) -> str:
    instructions = [rule_instruction(check, rng) for check in checks]
    if len(instructions) == 1:
        return rng.choice(LEADING_RULE_LINES) + " " + instructions[0]
    lines = [f"{index}. {text}" for index, text in enumerate(instructions, 1)]
    return rng.choice(LEADING_PAIR_LINES) + "\n" + "\n".join(lines)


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
) -> dict[str, Any]:
    row_key = f"rule-{index}-{base_text}"
    rng = stable_rng(seed, "instruction-rule", row_key)
    checks = [choose_family_check(family, rng) for family in families]
    validate_replay_checks(checks)
    content = base_text.rstrip() + "\n\n" + requirement_text(checks, rng)
    return {
        "id": f"ir-rule-{index:06d}",
        "source": "instruction-replay",
        "messages": [{"role": "user", "content": content}],
        "checks": checks,
        "meta": {
            "license": "CC0-1.0",
            "dataset": "project-written-instruction-replay",
            "revision": "1",
            "group": f"instruction-replay-{index:06d}",
            "source_item": f"topic-{topic}",
            "prompt_kind": "rule",
            "rule_families": families,
            "topic": topic,
            "base_prompt": base_text,
            "task_index": task_index,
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
        row = generated_row(len(rows) + 1, base_text, topic, task_index, families, seed)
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
    write_jsonl(sample_path, rows[:30])
    manifest = {
        "schema": 1,
        "seed": seed,
        "requested": {"rule_rows": rule_rows, "plain_rows": len(plain)},
        "counts": {**prompt_counts(rows), **dict(sorted(selection_stats.items()))},
        "general_check": {
            "path": str(general_check_path),
            "rows": len(general_rows),
            "sha256": sha256_file(general_check_path),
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
