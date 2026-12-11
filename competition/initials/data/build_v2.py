"""Build the version-two first-letter training mixture and unchanged evaluation panels."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from competition.initials.common.letters import letters_for, slot_units
from competition.initials.common.prompt import build_prompt
from competition.initials.data.build import (
    ERROR_RATES,
    PROFANITY_EXACT_TERMS,
    PROFANITY_PREFIX_TERMS,
    SLUR_TERMS,
    TM2_DOMAINS,
    apply_error_rate,
    choose_dev_scenarios,
    collect_rows,
    copy_selected_lines,
    count_tm2_scenarios,
    download,
    ensure_source_files,
    fetch_generated_rows,
    first_letter_drop_reason,
    label_test_rows,
    length_percentiles,
    replay_training_texts,
    resolve_generated_source,
    row_object,
    rows_for_tm2,
    select_tm3_dialogues,
    sha256_file,
    source_license,
    word_count,
    write_json_document,
    write_rows,
)
from competition.initials.data.contamination import normalize_words, unique_token_sets
from competition.initials.data.dialogues import (
    Dialogue,
    iter_imagine,
    iter_multiwoz_file,
    iter_personachat,
    iter_soda,
    iter_taskmaster_file,
)
from competition.initials.data.exclusions import filter_pools_by_dialogue_exclusions, load_dialogue_exclusions
from competition.initials.data.noise import (
    apply_count_noise,
    apply_keyboard_noise,
    stable_int,
    stable_rng,
    stable_shuffle,
)
from competition.initials.data.sentences import first_sentence, split_sentences
from competition.initials.data.v2_sources import (
    iter_abcd,
    iter_blended_skill_talk,
    iter_empathetic,
    iter_multidogo,
    iter_sgd,
    iter_star,
    iter_turk_dialogues,
    iter_vertanen_messages,
)
from competition.initials.data.v3_cleaning import (
    EXPLICIT_SEXUAL_TERMS,
    STRONG_CONTEXT_PROFANITY_TERMS,
    TYPO_SOURCE_EXEMPTIONS,
    V3_TYPO_FILTER,
    capped_word_slots,
    exposure_summary,
    filter_evaluation_target_overlap,
    filter_v3_rows,
    likely_typo_index,
    lowercase_alpha_words,
    repair_v3_rows,
    slot_exposure,
)
from competition.initials.evaluation.panels import (
    corrected_turk_test_text,
    tm1_cai_rows_from_files,
    turk_corrected_rows,
    turk_dialogue_rows,
)

SEED = 42
FIRST_LETTER_ROWS = 200_000
FIRST_SENTENCE_SHARE = 0.70
LONG_TARGET_MIN_WORDS = 13
RUN_ON_MAX_SENTENCES = 2
RUN_ON_MAX_UNPUNCTUATED_CLAUSE_WORDS = 16
AGENT_CAP = 0.35
SHORT_REPEAT_CAP = 15
SERVICE_SOURCES = {"taskmaster2", "multiwoz22", "sgd", "multidogo", "abcd", "star"}
SERVICE_QUOTA_WEIGHTS = {
    "taskmaster2": 50,
    "multiwoz22": 25,
    "abcd": 30,
    "star": 20,
    "multidogo": 20,
    "sgd": 45,
}
SOCIAL_SOURCES = {"personachat", "soda", "empatheticdialogues", "blendedskilltalk", "aac-turk"}
DISFLUENCIES = {"uh", "hm", "um", "hmm", "umm", "er", "erm"}
DIGIT_RUN_RE = re.compile(r"\d{9,}")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,19}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CLAUSE_PUNCTUATION_RE = re.compile(r"[.!?,;:…—–]")
INPUT_FORMS = ("clean", "slots", "keyboard", "skipped", "doubled")
DEFAULT_FORM_SHARES = {"clean": 0.62, "slots": 0.23, "keyboard": 0.12, "count": 0.03}
PREFIXES = {
    "taskmaster2": "tm2",
    "taskmaster1": "tm1",
    "taskmaster3": "tm3",
    "multiwoz22": "mw",
    "sgd": "sgd",
    "multidogo": "md",
    "abcd": "abcd",
    "star": "star",
    "personachat": "pc",
    "soda": "soda",
    "empatheticdialogues": "ed",
    "blendedskilltalk": "bst",
    "aac-turk": "turk",
    "aac-comm2": "comm2",
    "aac-imagine": "imtr",
    "imagine-test": "imte",
}


@dataclass(frozen=True)
class V2Seed:
    source: str
    license_name: str
    group: str
    split: str
    scenario_group: str
    dialogue_id: str
    turn_index: int
    target: str
    history: tuple[tuple[str, str], ...]
    letters: str
    speaker_role: str
    target_form: str = "whole_turn"

    @property
    def key(self) -> str:
        return f"{self.group}-t{self.turn_index:02d}"


@dataclass
class EvaluationInputs:
    scenario_counts: Counter
    movie_dialogues: int
    dev_scenarios: set[str]
    tm2_dev: list
    dev_selected: list
    tm1_test: list
    tm3_test: list
    imagine_test: list
    evaluation_panel_targets: dict[str, list[str]]
    evaluation_target_panels: dict[str, set[str]]
    turk_uncorrected_rows: list[dict]
    turk_corrected_rows: list[dict]
    tm1_cai_rows: list[dict]


@dataclass
class PreparedPools:
    pools: dict[str, list[V2Seed]]
    pool_stats: dict
    quality_examples: dict
    typo_lookup: dict
    typo_dropped_rows: list
    v3_dropped_rows: list
    evaluation_overlap_dropped: list
    v3_summary: dict


def speaker_role(source: str, speaker: str) -> str:
    if source in SERVICE_SOURCES:
        return "user" if speaker == "writer" else "agent"
    return "speaker1" if speaker == "writer" else "speaker2"


def rows_from_dialogue(
    dialogue: Dialogue,
    group: str,
    split: str,
    target_speakers: set[str] | None = None,
    source_label: str | None = None,
) -> Iterator[V2Seed]:
    source = source_label or dialogue.source
    for turn_index, (speaker, text) in enumerate(dialogue.turns):
        if target_speakers is not None and speaker not in target_speakers:
            continue
        history = tuple(
            ("B" if old_speaker == speaker else "A", old_text)
            for old_speaker, old_text in dialogue.turns[max(0, turn_index - 6) : turn_index]
        )
        letters = letters_for(text)
        if not any(part.isalnum() for part in letters.split()):
            continue
        yield V2Seed(
            source=source,
            license_name=dialogue.license,
            group=group,
            split=split,
            scenario_group=f"{dialogue.source}:{dialogue.scenario}",
            dialogue_id=dialogue.dialogue_id,
            turn_index=turn_index,
            target=text,
            history=history,
            letters=letters,
            speaker_role=speaker_role(source, speaker),
        )


def collect_v2_rows(
    dialogues: Iterable[Dialogue],
    prefix: str,
    counters: defaultdict[str, int],
    target_speakers: set[str] | None = None,
    max_original_words: int | None = None,
) -> list[V2Seed]:
    rows = []
    for dialogue in dialogues:
        counters[prefix] += 1
        group = f"{prefix}-{counters[prefix]:06d}"
        for row in rows_from_dialogue(dialogue, group, "train", target_speakers):
            if max_original_words is not None and word_count(row.target) > max_original_words:
                continue
            rows.append(row)
    return rows


def uses_first_sentence(row: V2Seed, seed: int, share: float) -> bool:
    return stable_int(seed, "first-sentence", row.key, row.source) % 10_000 < int(share * 10_000)


def apply_first_sentence_targets(
    rows: list[V2Seed], seed: int, share: float, preserve_min_words: int | None = None
) -> list[V2Seed]:
    output = []
    for row in rows:
        use_first = uses_first_sentence(row, seed, share)
        preserve = preserve_min_words is not None and word_count(row.target) >= preserve_min_words
        if not use_first or preserve:
            output.append(row)
            continue
        target = first_sentence(row.target)
        output.append(replace(row, target=target, letters=letters_for(target), target_form="first_sentence"))
    return output


def v2_drop_reason(row: V2Seed) -> str | None:
    reason = first_letter_drop_reason(row)  # type: ignore[arg-type]
    if reason != "one_word_target":
        return reason
    normalized = normalize_words(row.target)
    if normalized in DISFLUENCIES:
        return "one_word_target"
    if not row.history and not row.target.rstrip().endswith((".", "!")):
        return "one_word_target"
    return None


def filter_v2_rows(rows: list[V2Seed]) -> tuple[list[V2Seed], dict, dict[str, list[dict]]]:
    kept = []
    counts: dict[str, object] = {"before": len(rows), "one_word_target_dropped": 0}
    examples: dict[str, list[dict]] = {"one_word_target": []}
    by_source: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        reason = v2_drop_reason(row)
        if reason is None:
            kept.append(row)
            continue
        counts[f"{reason}_dropped"] = int(counts.get(f"{reason}_dropped", 0)) + 1
        by_source[row.source][reason] += 1
        examples.setdefault(reason, [])
        if len(examples[reason]) < 10:
            examples[reason].append({"source": row.source, "group": row.group, "target": row.target})
    counts["by_source"] = {source: dict(sorted(values.items())) for source, values in sorted(by_source.items())}
    counts["after"] = len(kept)
    return kept, counts, examples


def cap_agent_rows(rows: list[V2Seed], seed: int, source: str) -> list[V2Seed]:
    agents = [row for row in rows if row.speaker_role == "agent"]
    others = [row for row in rows if row.speaker_role != "agent"]
    if not agents:
        return rows
    allowed = int(len(others) * AGENT_CAP / (1 - AGENT_CAP))
    if len(agents) <= allowed:
        return rows
    ordered = sorted(agents, key=lambda row: (stable_int(seed, "agent-cap", source, row.key), row.key))
    return [*others, *ordered[:allowed]]


def has_card_like_digits(text: str) -> bool:
    for match in CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 12 <= len(digits) <= 19:
            return True
    return False


def redaction_reason(text: str) -> str | None:
    if DIGIT_RUN_RE.search(text):
        return "digit_run"
    if SSN_RE.search(text):
        return "ssn_like_digits"
    if has_card_like_digits(text):
        return "card_like_digits"
    if EMAIL_RE.search(text):
        return "email"
    return None


def redacted_multidogo_rows(rows: list[V2Seed]) -> tuple[list[V2Seed], Counter]:
    kept = []
    counts: Counter = Counter()
    for row in rows:
        texts = [row.target, *(text for _, text in row.history)]
        reasons = {reason for text in texts if (reason := redaction_reason(text)) is not None}
        if not reasons:
            kept.append(row)
            continue
        for reason in sorted(reasons):
            counts[f"{reason}_rows_dropped"] += 1
        counts["rows_dropped"] += 1
    return kept, counts


def proportional_quotas(weights: dict[str, int], total: int) -> dict[str, int]:
    weight_total = sum(weights.values())
    if weight_total <= 0 or total < 0:
        raise ValueError("service quota weights and total must be positive")
    exact = {source: total * weight / weight_total for source, weight in weights.items()}
    quotas = {source: int(value) for source, value in exact.items()}
    remainder = total - sum(quotas.values())
    order = sorted(weights, key=lambda source: (-(exact[source] - quotas[source]), source))
    for source in order[:remainder]:
        quotas[source] += 1
    return quotas


def normalized_cap(target: str, short_repeat_cap: int = SHORT_REPEAT_CAP) -> int:
    return short_repeat_cap if word_count(target) <= 4 else 5


def is_long_target(row: V2Seed) -> bool:
    return word_count(row.target) >= LONG_TARGET_MIN_WORDS


def max_unpunctuated_clause_words(text: str) -> int:
    return max((word_count(clause) for clause in CLAUSE_PUNCTUATION_RE.split(text)), default=0)


def is_run_on_long_target(row: V2Seed) -> bool:
    if not is_long_target(row):
        return False
    return (
        len(split_sentences(row.target)) > RUN_ON_MAX_SENTENCES
        or max_unpunctuated_clause_words(row.target) > RUN_ON_MAX_UNPUNCTUATED_CLAUSE_WORDS
    )


def selective_long_drop_reason(row: V2Seed) -> str | None:
    if is_run_on_long_target(row):
        return "run_on_long_turn"
    return None


def filter_selective_long_rows(rows: list[V2Seed]) -> tuple[list[V2Seed], dict, dict[str, list[dict]]]:
    kept = []
    counts: Counter = Counter()
    by_source: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if is_long_target(row):
            counts["long_rows"] += 1
        reason = selective_long_drop_reason(row)
        if reason is None:
            kept.append(row)
            continue
        counts["rows_dropped"] += 1
        counts[f"{reason}_rows_dropped"] += 1
        by_source[row.source][reason] += 1
        if len(examples[reason]) < 10:
            examples[reason].append({"source": row.source, "group": row.group, "target": row.target})
    counts["rows_dropped_by_source"] = {
        source: sum(values.values()) for source, values in sorted(by_source.items())
    }
    counts["rows_dropped_by_source_and_reason"] = {
        source: dict(sorted(values.items())) for source, values in sorted(by_source.items())
    }
    counts["after"] = len(kept)
    return kept, dict(counts), dict(examples)


def capped_length_allocations(weights: dict[str, int], capacities: dict[str, int], total: int) -> dict[str, int]:
    if total < 0:
        raise ValueError("length allocation total must not be negative")
    if total > sum(max(0, value) for value in capacities.values()):
        raise ValueError("not enough rows in the requested length bucket")
    allocation = {source: 0 for source in weights}
    remaining = total
    active = {source for source, weight in weights.items() if weight > 0 and capacities.get(source, 0) > 0}
    while remaining:
        active = {source for source in active if allocation.get(source, 0) < capacities.get(source, 0)}
        if not active:
            raise ValueError("not enough rows in the requested length bucket")
        shares = proportional_quotas({source: weights[source] for source in active}, remaining)
        progressed = False
        for source in sorted(active):
            space = capacities[source] - allocation.get(source, 0)
            take = min(space, shares[source])
            if take:
                allocation[source] = allocation.get(source, 0) + take
                remaining -= take
                progressed = True
        if not progressed:
            source = sorted(active, key=lambda name: (-weights[name], name))[0]
            allocation[source] = allocation.get(source, 0) + 1
            remaining -= 1
    return allocation


def select_mixture(
    pools: dict[str, list[V2Seed]],
    quotas: dict[str, int],
    seed: int,
    total_rows: int,
    flexible_sources: list[str],
    short_repeat_cap: int = SHORT_REPEAT_CAP,
    long_target_share: float | None = None,
) -> tuple[list[V2Seed], dict]:
    if long_target_share is not None and not 0.0 < long_target_share < 1.0:
        raise ValueError("long target share must be between 0 and 1")
    selected: dict[str, list[V2Seed]] = {source: [] for source in pools}
    overflow: dict[str, list[V2Seed]] = {source: [] for source in pools}
    seen_pairs = set()
    target_counts: Counter = Counter()
    duplicate_rows = 0
    capped_rows = 0

    def admissible(row: V2Seed) -> bool:
        nonlocal duplicate_rows, capped_rows
        pair = (build_prompt(row.history, row.letters), row.target)
        if pair in seen_pairs:
            duplicate_rows += 1
            return False
        normalized = normalize_words(row.target)
        if target_counts[normalized] >= normalized_cap(row.target, short_repeat_cap):
            capped_rows += 1
            return False
        seen_pairs.add(pair)
        target_counts[normalized] += 1
        return True

    def ordered_rows(source: str) -> list[V2Seed]:
        return sorted(
            pools[source],
            key=lambda row: (
                0 if word_count(row.target) == 1 else 1,
                stable_int(seed, "mixture", source, row.key),
                row.key,
            ),
        )

    long_target_rows = 0
    requested_long_target_rows = 0
    long_capacity_rows = 0
    long_quotas: dict[str, int] = {}
    if long_target_share is not None:
        requested_long_target_rows = int(round(total_rows * long_target_share))
        long_target_rows = requested_long_target_rows
        weights = {source: min(quotas.get(source, 0), len(rows)) for source, rows in pools.items()}
        capacities = {
            source: min(quotas.get(source, 0), sum(1 for row in rows if is_long_target(row)))
            for source, rows in pools.items()
        }
        long_capacity_rows = sum(capacities.values())
        long_target_rows = min(long_target_rows, long_capacity_rows)
        long_quotas = capped_length_allocations(weights, capacities, long_target_rows)

    def try_select(row: V2Seed, source: str, quota: int, selected_ids: set[int], rejected_ids: set[int]) -> bool:
        if len(selected[source]) >= quota:
            return False
        if not admissible(row):
            rejected_ids.add(id(row))
            return False
        selected[source].append(row)
        selected_ids.add(id(row))
        return True

    for source in sorted(pools):
        quota = quotas.get(source, 0)
        ordered = ordered_rows(source)
        if long_target_share is None:
            for row in ordered:
                if len(selected[source]) >= quota:
                    overflow[source].append(row)
                    continue
                if admissible(row):
                    selected[source].append(row)
            continue

        selected_ids = set()
        rejected_ids = set()
        long_selected = 0
        for row in ordered:
            if (
                is_long_target(row)
                and long_selected < long_quotas.get(source, 0)
                and try_select(row, source, quota, selected_ids, rejected_ids)
            ):
                long_selected += 1
        for row in ordered:
            if not is_long_target(row):
                try_select(row, source, quota, selected_ids, rejected_ids)
        for row in ordered:
            if len(selected[source]) >= quota:
                break
            if id(row) in selected_ids or id(row) in rejected_ids:
                continue
            if try_select(row, source, quota, selected_ids, rejected_ids) and is_long_target(row):
                long_selected += 1
        overflow[source] = [row for row in ordered if id(row) not in selected_ids and id(row) not in rejected_ids]

    selected_long_rows = sum(1 for rows in selected.values() for row in rows if is_long_target(row))
    long_deficit = max(0, long_target_rows - selected_long_rows)
    deficit = total_rows - sum(len(rows) for rows in selected.values())
    redistribution = 0
    positions = dict.fromkeys(flexible_sources, 0)
    while deficit > 0:
        progressed = False
        for source in flexible_sources:
            if deficit <= 0:
                break
            rows = overflow.get(source, [])
            while positions[source] < len(rows):
                row = rows[positions[source]]
                positions[source] += 1
                if long_deficit and not is_long_target(row):
                    continue
                if admissible(row):
                    selected[source].append(row)
                    redistribution += 1
                    deficit -= 1
                    if is_long_target(row):
                        selected_long_rows += 1
                        long_deficit = max(0, long_deficit - 1)
                    progressed = True
                    break
        if not progressed:
            break

    final_rows = [row for source in sorted(selected) for row in selected[source]]
    selected_long_rows = sum(1 for row in final_rows if is_long_target(row))
    stats = {
        "target_rows": total_rows,
        "selected_rows": len(final_rows),
        "shortfall": total_rows - len(final_rows),
        "exact_prompt_target_duplicates_dropped": duplicate_rows,
        "target_cap_rows_dropped": capped_rows,
        "redistributed_rows": redistribution,
        "selected_by_source": {source: len(selected[source]) for source in sorted(selected)},
        "pool_rows_by_source": {source: len(pools[source]) for source in sorted(pools)},
        "unique_normalized_targets": len(target_counts),
    }
    if long_target_share is not None:
        stats["long_target_curriculum"] = {
            "minimum_words": LONG_TARGET_MIN_WORDS,
            "requested_share": long_target_share,
            "requested_rows": requested_long_target_rows,
            "capacity_rows": long_capacity_rows,
            "effective_requested_rows": long_target_rows,
            "selected_rows": selected_long_rows,
            "selected_share": selected_long_rows / len(final_rows) if final_rows else 0.0,
            "source_quotas": {source: long_quotas.get(source, 0) for source in sorted(pools)},
            "selected_by_source": {
                source: sum(1 for row in selected[source] if is_long_target(row)) for source in sorted(selected)
            },
        }
    return final_rows, stats


def form_for_row(row: V2Seed, seed: int, shares: dict[str, float]) -> str:
    value = stable_int(seed, "input-form", row.key) % 1_000_000 / 1_000_000
    cursor = shares["clean"]
    if value < cursor:
        return "clean"
    cursor += shares["slots"]
    if value < cursor:
        return "slots"
    cursor += shares["keyboard"]
    if value < cursor:
        return "keyboard"
    return "doubled" if stable_int(seed, "count-form", row.key) % 2 else "skipped"


def weighted_positions(weights: list[float], count: int, rng) -> list[int]:
    positions = []
    available = list(range(len(weights)))
    current = list(weights)
    for _ in range(min(count, len(available))):
        if sum(current) <= 0:
            break
        choice = rng.choices(available, weights=current, k=1)[0]
        positions.append(choice)
        index = available.index(choice)
        available.pop(index)
        current.pop(index)
    return positions


def word_slots(row: V2Seed, frequencies: Counter, seed: int) -> str:
    units = slot_units(row.target)
    base = row.letters.split()
    if len(units) != len(base):
        return row.letters
    weights = []
    for unit in units:
        normalized = normalize_words(unit)
        if not normalized or len(unit) <= 1 or not any(char.isalnum() for char in unit):
            weights.append(0.0)
        elif any(char.isdigit() for char in unit):
            weights.append(6.0)
        elif unit[:1].isupper():
            weights.append(5.0)
        elif frequencies[normalized] <= 5 and len(unit) >= 4:
            weights.append(3.0)
        else:
            weights.append(1.0)
    rng = stable_rng(seed, "word-slots", row.key)
    count = 1 + (stable_int(seed, "word-slot-count", row.key) % min(3, max(1, len(units))))
    changed = 0
    for position in weighted_positions(weights, count, rng):
        unit = units[position]
        if len(unit) <= 1:
            continue
        length = rng.randint(2, min(4, len(unit))) if len(unit) <= 4 or rng.random() < 0.70 else len(unit)
        base[position] = unit[:length].lower()
        changed += 1
    return " ".join(base) if changed else row.letters


def training_rows_v2(rows: list[V2Seed], seed: int, shares: dict[str, float]) -> list[dict]:
    frequencies = Counter()
    for row in rows:
        for unit in slot_units(row.target):
            normalized = normalize_words(unit)
            if normalized:
                frequencies[normalized] += 1
    ordered = stable_shuffle(seed, rows, "v2-train-order")
    output = []
    for row in ordered:
        form = form_for_row(row, seed, shares)
        rng = stable_rng(seed, "v2-noise", row.key, form)
        if form == "clean":
            typed = row.letters
        elif form == "slots":
            typed = word_slots(row, frequencies, seed)
        elif form == "keyboard":
            typed = apply_keyboard_noise(row.letters, rng)
        else:
            typed = apply_count_noise(row.letters, form, rng)
        item = row_object(row, typed, form, f"{row.key}-{form}", "train", "new")  # type: ignore[arg-type]
        item["meta"]["speaker_role"] = row.speaker_role
        item["meta"]["target_form"] = row.target_form
        output.append(item)
    return output


def count_noise_can_change(letters: str, kind: str) -> bool:
    positions = [token for token in letters.split() if len(token) == 1 and token.isalpha()]
    if kind == "skipped":
        return len(positions) > 1
    if kind == "doubled":
        return bool(positions)
    raise ValueError(f"unknown count noise kind {kind!r}")


def training_rows_v3(
    rows: list[V2Seed], seed: int, shares: dict[str, float], drop_bad_readmitted_long_targets: bool = False
) -> tuple[list[dict], dict]:
    frequencies = Counter()
    for row in rows:
        for unit in slot_units(row.target):
            normalized = normalize_words(unit)
            if normalized:
                frequencies[normalized] += 1
    ordered = stable_shuffle(seed, rows, "v2-train-order")
    output = []
    count_rendered_clean: Counter = Counter()
    long_service_input_variants_dropped: Counter = Counter()
    slots_redrawn = 0
    slots_rendered_clean = 0
    slots_rows = 0
    exposure_before = []
    exposure_after = []
    for row in ordered:
        requested_form = form_for_row(row, seed, shares)
        form = requested_form
        rng = stable_rng(seed, "v2-noise", row.key, requested_form)
        drop_input_variant = (
            drop_bad_readmitted_long_targets
            and row.source in SERVICE_SOURCES
            and is_long_target(row)
            and requested_form in {"slots", "keyboard"}
        )
        if drop_input_variant:
            typed = row.letters
            form = "clean"
            long_service_input_variants_dropped[requested_form] += 1
        elif requested_form == "clean":
            typed = row.letters
        elif requested_form == "slots":
            slots_rows += 1
            before_typed = word_slots(row, frequencies, seed)
            exposure_before.append(slot_exposure(row.target, before_typed))
            typed, expanded, redrawn = capped_word_slots(row, frequencies, seed)
            exposure_after.append(slot_exposure(row.target, typed))
            slots_redrawn += int(redrawn)
            if not expanded:
                typed = row.letters
                form = "clean"
                slots_rendered_clean += 1
        elif requested_form == "keyboard":
            typed = apply_keyboard_noise(row.letters, rng)
        else:
            typed = apply_count_noise(row.letters, requested_form, rng)
            if not count_noise_can_change(row.letters, requested_form):
                typed = row.letters
                form = "clean"
                count_rendered_clean[requested_form] += 1
        item = row_object(row, typed, form, f"{row.key}-{form}", "train", "new")  # type: ignore[arg-type]
        item["meta"]["speaker_role"] = row.speaker_role
        item["meta"]["target_form"] = row.target_form
        output.append(item)
    rendering = {
        "count_noise_rendered_clean": dict(sorted(count_rendered_clean.items())),
        "long_service_input_variants_dropped": dict(sorted(long_service_input_variants_dropped.items())),
        "slots_rows_requested": slots_rows,
        "slots_redrawn": slots_redrawn,
        "slots_rendered_clean": slots_rendered_clean,
        "slot_exposure": {
            "before": exposure_summary(exposure_before),
            "after": exposure_summary(exposure_after),
        },
    }
    return output, rendering


def ngrams(tokens: list[str], size: int) -> list[tuple[str, ...]]:
    return list(zip(*(tokens[index:] for index in range(size)), strict=False)) if len(tokens) >= size else []


def trigram_coverage(train_rows: list[dict], test_texts: list[str]) -> float:
    profile = set()
    for row in train_rows:
        tokens = normalize_words(row["messages"][-1]["content"]).split()
        profile.update(ngrams(tokens, 3))
    values = []
    for text in test_texts:
        tokens = normalize_words(text).split()
        grams = ngrams(tokens, 3)
        if grams:
            values.append(sum(1 for gram in grams if gram in profile) / len(grams))
    return sum(values) / len(values) if values else 0.0


def text_stats(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {"rows": 0}
    targets = [row["messages"][-1]["content"] for row in rows]
    counts = [word_count(text) for text in targets]
    counts.sort()
    median = counts[len(counts) // 2]

    def share(predicate) -> float:
        return sum(1 for text in targets if predicate(text)) / len(targets)

    abbreviation_lengths = [len(str(row.get("meta", {}).get("clean_letters", "")).replace(" ", "")) for row in rows]
    return {
        "rows": len(rows),
        "median_words": median,
        "at_most_8_words": sum(1 for count in counts if count <= 8) / len(counts),
        "multi_sentence": share(lambda text: len(re.findall(r"[.!?](?:\s|$)", text)) > 1),
        "digit": share(lambda text: bool(re.search(r"\d", text))),
        "one_word": sum(1 for count in counts if count == 1) / len(counts),
        "abbreviation_at_most_10_chars": sum(1 for length in abbreviation_lengths if length <= 10) / len(rows),
    }


def ensure_v2_sources(
    lock: dict,
    raw_dir: Path,
    include_sgd: bool,
    include_empathetic: bool = False,
    include_multidogo: bool = False,
    include_abcd: bool = True,
    include_star: bool = True,
) -> int:
    needed = {
        "taskmaster1",
        "taskmaster2",
        "taskmaster3",
        "multiwoz22",
        "personachat",
        "soda",
        "imagine",
        "vertanen-aac",
        "blendedskilltalk",
    }
    for enabled, source in (
        (include_sgd, "sgd"),
        (include_empathetic, "empatheticdialogues"),
        (include_multidogo, "multidogo"),
        (include_abcd, "abcd"),
        (include_star, "star"),
    ):
        if enabled:
            needed.add(source)
    subset = {"sources": {name: lock["sources"][name] for name in sorted(needed) if name in lock["sources"]}}
    return ensure_source_files(subset, raw_dir)


def vertanen_test_texts(raw_dir: Path) -> tuple[set[str], set[str]]:
    with zipfile.ZipFile(raw_dir / "vertanen-aac" / "turk.zip") as archive:
        name = next(name for name in archive.namelist() if name.endswith("en/turk_test.json"))
        turk_rows = json.loads(archive.read(name).decode("utf-8"))
    turk_texts = {normalize_words(turn.get("turn", "")) for row in turk_rows for turn in row.get("turns", [])}
    with zipfile.ZipFile(raw_dir / "vertanen-aac" / "imagine.zip") as archive:
        name = next(name for name in archive.namelist() if name.endswith("en/imagine_test.json"))
        imagine_rows = json.loads(archive.read(name).decode("utf-8"))
    imagine_texts = {normalize_words(row.get("text", "")) for row in imagine_rows}
    return turk_texts - {""}, imagine_texts - {""}


def uncorrected_turk_dialogue_path(raw_dir: Path) -> Path:
    manifest_path = Path(__file__).parents[1] / "evaluation" / "turk.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["splits"]["turk"]
    target = raw_dir / "evaluation" / "turk-dialogues.txt"
    if not target.is_file():
        download(str(entry["url"]), target)
    actual = sha256_file(target)
    if actual != entry["sha256"]:
        raise ValueError(f"source hash mismatch for {target}: expected {entry['sha256']}, got {actual}")
    return target


def add_evaluation_target(targets: dict[str, set[str]], panel: str, target: str) -> None:
    normalized = normalize_words(target)
    if normalized:
        targets.setdefault(normalized, set()).add(panel)


def emitted_panel_contamination_checks(
    train_rows: list[dict], evaluation_panel_targets: dict[str, list[str]]
) -> dict[str, int]:
    """Compare final training targets with the exact normalized text of the emitted evaluation panels."""
    train_texts = {normalize_words(row["messages"][-1]["content"]) for row in train_rows}
    aac_train_texts = {
        normalize_words(row["messages"][-1]["content"])
        for row in train_rows
        if str((row.get("meta") or {}).get("source", "")).startswith("aac-")
    }
    turk_texts = {
        normalize_words(target)
        for panel in ("turk-uncorrected", "turk-corrected")
        for target in evaluation_panel_targets.get(panel, [])
    }
    imagine_texts = {normalize_words(target) for target in evaluation_panel_targets.get("imagine-test", [])}
    return {
        "turk_test_target_overlap_in_training": len(turk_texts & train_texts),
        "turk_test_target_overlap_in_aac_training": len(turk_texts & aac_train_texts),
        "imagine_test_target_overlap_in_training": len(imagine_texts & train_texts),
        "imagine_test_target_overlap_in_aac_training": len(imagine_texts & aac_train_texts),
    }


def exact_overlap_bucket_counts(targets: Iterable[str], training_targets: set[str]) -> dict[str, int]:
    counts: Counter = Counter()
    overlapping_unique = set()
    for target in targets:
        counts["rows"] += 1
        normalized = normalize_words(target)
        if normalized not in training_targets:
            continue
        overlapping_unique.add(normalized)
        counts["overlapping_rows"] += 1
        words = len(normalized.split())
        if words == 1:
            counts["1_word"] += 1
        elif words <= 3:
            counts["2_to_3_words"] += 1
        else:
            counts["4_or_more_words"] += 1
    counts["overlapping_unique_targets"] = len(overlapping_unique)
    return {
        key: counts[key]
        for key in (
            "rows",
            "overlapping_rows",
            "overlapping_unique_targets",
            "1_word",
            "2_to_3_words",
            "4_or_more_words",
        )
    }


def load_evaluation_inputs(raw_dir: Path, lock: dict, seed: int, data_version: int) -> EvaluationInputs:
    tm2_license = source_license(lock, "taskmaster2")
    scenario_counts, movie_dialogues = count_tm2_scenarios(raw_dir, tm2_license)
    dev_scenarios = choose_dev_scenarios(scenario_counts, seed)

    legacy_counters: defaultdict[str, int] = defaultdict(int)
    _tm2_train_unused, tm2_dev = rows_for_tm2(raw_dir, tm2_license, dev_scenarios, legacy_counters)
    dev_ids = json.loads((Path(__file__).with_name("dev_panel_v1_ids.json")).read_text(encoding="utf-8"))
    dev_by_key = {row.key: row for row in tm2_dev}
    missing = [key for key in dev_ids if key not in dev_by_key]
    if missing:
        raise RuntimeError(f"dev panel rows missing from Taskmaster-2: {missing[:3]}")
    dev_selected = [dev_by_key[key] for key in dev_ids]

    tm1_license = source_license(lock, "taskmaster1")
    with open(raw_dir / "taskmaster1" / "test.csv", encoding="utf-8") as handle:
        tm1_test_ids = {line.strip().rstrip(",") for line in handle if line.strip()}
    tm1_test = collect_rows(
        (
            dialogue
            for dialogue in iter_taskmaster_file(
                raw_dir / "taskmaster1" / "self-dialogs.json", "taskmaster1", tm1_license
            )
            if dialogue.dialogue_id in tm1_test_ids
        ),
        PREFIXES["taskmaster1"],
        "test",
        legacy_counters,
    )
    tm3_license = source_license(lock, "taskmaster3")
    tm3_dialogues = []
    for shard in sorted((raw_dir / "taskmaster3").glob("data_*.json")):
        tm3_dialogues.extend(iter_taskmaster_file(shard, "taskmaster3", tm3_license))
    tm3_selected = select_tm3_dialogues(tm3_dialogues, seed)
    tm3_test = collect_rows(
        (dialogue for dialogue in tm3_dialogues if dialogue.dialogue_id in tm3_selected),
        PREFIXES["taskmaster3"],
        "test",
        legacy_counters,
    )
    imagine_test = collect_rows(
        iter_imagine(raw_dir / "imagine" / "sent_test_aac.txt", source_license(lock, "imagine"), "test"),
        PREFIXES["imagine-test"],
        "test",
        legacy_counters,
        source_label="imagine",
    )

    evaluation_panel_targets: dict[str, list[str]] = {
        "dev": [row.target for row in dev_selected],
        "taskmaster1-test": [row.target for row in tm1_test],
        "taskmaster3-test": [row.target for row in tm3_test],
        "imagine-test": [row.target for row in imagine_test],
    }
    evaluation_target_panels: dict[str, set[str]] = {}
    turk_uncorrected_rows = []
    turk_corrected_eval_rows = []
    tm1_cai_eval_rows = []
    if data_version == 3:
        turk_uncorrected_rows = turk_dialogue_rows(
            uncorrected_turk_dialogue_path(raw_dir).read_text(encoding="utf-8"), "", set()
        )
        turk_corrected_eval_rows = turk_corrected_rows(
            corrected_turk_test_text(raw_dir / "vertanen-aac" / "turk.zip"), training_texts=set()
        )
        tm1_cai_eval_rows = tm1_cai_rows_from_files(
            raw_dir / "taskmaster1" / "self-dialogs.json", raw_dir / "taskmaster1" / "test.csv", set()
        )
        evaluation_panel_targets.update(
            {
                "turk-uncorrected": [row["messages"][-1]["content"] for row in turk_uncorrected_rows],
                "turk-corrected": [row["messages"][-1]["content"] for row in turk_corrected_eval_rows],
                "tm1-cai": [row["messages"][-1]["content"] for row in tm1_cai_eval_rows],
            }
        )
        for panel, targets in evaluation_panel_targets.items():
            for target in targets:
                add_evaluation_target(evaluation_target_panels, panel, target)

    return EvaluationInputs(
        scenario_counts=scenario_counts,
        movie_dialogues=movie_dialogues,
        dev_scenarios=dev_scenarios,
        tm2_dev=tm2_dev,
        dev_selected=dev_selected,
        tm1_test=tm1_test,
        tm3_test=tm3_test,
        imagine_test=imagine_test,
        evaluation_panel_targets=evaluation_panel_targets,
        evaluation_target_panels=evaluation_target_panels,
        turk_uncorrected_rows=turk_uncorrected_rows,
        turk_corrected_rows=turk_corrected_eval_rows,
        tm1_cai_rows=tm1_cai_eval_rows,
    )


def collect_v2_source_pools(
    raw_dir: Path,
    lock: dict,
    seed: int,
    dev_scenarios: set[str],
    counters: defaultdict[str, int],
    include_sgd: bool = False,
    include_empathetic: bool = False,
    include_multidogo: bool = False,
    include_abcd: bool = True,
    include_star: bool = True,
    social_max_original_words: int | None = 10,
) -> dict[str, list[V2Seed]]:
    pools: dict[str, list[V2Seed]] = {}
    tm2_license = source_license(lock, "taskmaster2")
    tm2_dialogues = []
    for domain in TM2_DOMAINS:
        if domain == "movies":
            continue
        path = raw_dir / "taskmaster2" / f"{domain}.json"
        tm2_dialogues.extend(
            dialogue
            for dialogue in iter_taskmaster_file(path, "taskmaster2", tm2_license, domain)
            if dialogue.scenario not in dev_scenarios
        )
    pools["taskmaster2"] = collect_v2_rows(tm2_dialogues, PREFIXES["taskmaster2"], counters)

    mw_license = source_license(lock, "multiwoz22")
    mw_dialogues = []
    for shard in sorted((raw_dir / "multiwoz22").glob("dialogues_*.json")):
        mw_dialogues.extend(iter_multiwoz_file(shard, mw_license))
    pools["multiwoz22"] = collect_v2_rows(mw_dialogues, PREFIXES["multiwoz22"], counters)

    pools["personachat"] = collect_v2_rows(
        iter_personachat(raw_dir / "personachat" / "personachat.tgz", source_license(lock, "personachat")),
        PREFIXES["personachat"],
        counters,
        max_original_words=social_max_original_words,
    )
    pools["soda"] = collect_v2_rows(
        iter_soda(
            raw_dir / "soda" / "train.parquet", source_license(lock, "soda"), seed, scan_limit=100_000, keep_percent=35
        ),
        PREFIXES["soda"],
        counters,
        max_original_words=social_max_original_words,
    )
    aac_license = source_license(lock, "vertanen-aac")
    aac_root = raw_dir / "vertanen-aac"
    pools["aac-turk"] = collect_v2_rows(
        iter_turk_dialogues(aac_root / "turk.zip", aac_license), PREFIXES["aac-turk"], counters
    )
    pools["aac-comm2"] = collect_v2_rows(
        iter_vertanen_messages(aac_root / "comm2.zip", "aac-comm2", aac_license, "en/comm2.json"),
        PREFIXES["aac-comm2"],
        counters,
    )
    pools["aac-comm2"].extend(
        collect_v2_rows(
            iter_vertanen_messages(aac_root / "comm2.zip", "aac-comm2", aac_license, "en/comm2_aac.json"),
            "comm2a",
            counters,
        )
    )
    pools["aac-imagine"] = collect_v2_rows(
        iter_vertanen_messages(aac_root / "imagine.zip", "aac-imagine", aac_license, "en/imagine_train.json"),
        PREFIXES["aac-imagine"],
        counters,
    )
    if include_empathetic:
        pools["empatheticdialogues"] = collect_v2_rows(
            iter_empathetic(raw_dir / "empatheticdialogues" / "ed.tgz", source_license(lock, "empatheticdialogues")),
            PREFIXES["empatheticdialogues"],
            counters,
            max_original_words=social_max_original_words,
        )
    pools["blendedskilltalk"] = collect_v2_rows(
        iter_blended_skill_talk(raw_dir / "blendedskilltalk" / "bst.tgz", source_license(lock, "blendedskilltalk")),
        PREFIXES["blendedskilltalk"],
        counters,
        max_original_words=social_max_original_words,
    )
    if include_multidogo:
        pools["multidogo"] = collect_v2_rows(
            iter_multidogo(raw_dir / "multidogo" / "multidogo.zip", source_license(lock, "multidogo")),
            PREFIXES["multidogo"],
            counters,
            target_speakers={"writer"},
        )
    if include_abcd:
        pools["abcd"] = collect_v2_rows(
            iter_abcd(raw_dir / "abcd" / "abcd_v1.1.json.gz", source_license(lock, "abcd")),
            PREFIXES["abcd"],
            counters,
        )
    if include_star:
        pools["star"] = collect_v2_rows(
            iter_star(raw_dir / "star" / "star.zip", source_license(lock, "star")), PREFIXES["star"], counters
        )
    if include_sgd:
        pools["sgd"] = collect_v2_rows(
            iter_sgd(raw_dir / "sgd" / "sgd.zip", source_license(lock, "sgd")), PREFIXES["sgd"], counters
        )
    return pools


def prepare_training_pools(
    pools: dict[str, list[V2Seed]],
    seed: int,
    data_version: int,
    forbidden_aac_test_texts: set[str],
    evaluation_target_panels: dict[str, set[str]],
    first_sentence_share: float = FIRST_SENTENCE_SHARE,
    restore_long_targets: bool = False,
    drop_bad_readmitted_long_targets: bool = False,
) -> PreparedPools:
    pool_stats = {}
    quality_examples = {}
    prepared_pools = {}
    prepared_quality = {}
    repairs_by_source = {}
    repair_examples_by_source = {}
    for source, rows in sorted(pools.items()):
        rows = apply_first_sentence_targets(
            rows,
            seed,
            first_sentence_share,
            preserve_min_words=LONG_TARGET_MIN_WORDS if restore_long_targets else None,
        )
        if data_version == 3:
            rows, repair_counts, repair_examples = repair_v3_rows(rows)
            repairs_by_source[source] = repair_counts
            repair_examples_by_source[source] = repair_examples
        rows, quality, examples = filter_v2_rows(rows)
        prepared_pools[source] = rows
        prepared_quality[source] = (quality, examples)

    typo_lookup = likely_typo_index(prepared_pools) if data_version == 3 and V3_TYPO_FILTER else {}
    typo_dropped_rows = []
    v3_dropped_rows = []
    evaluation_overlap_dropped = []
    final_pools = {}
    for source, rows in sorted(prepared_pools.items()):
        quality, examples = prepared_quality[source]
        if data_version == 3:
            rows, v3_counts, v3_examples, source_typo_drops, source_v3_drops = filter_v3_rows(rows, typo_lookup)
            typo_dropped_rows.extend(source_typo_drops)
            v3_dropped_rows.extend(source_v3_drops)
            quality["v3_repairs"] = repairs_by_source[source]
            quality["v3_drops"] = v3_counts
            examples = {
                **examples,
                **{f"repair_{name}": values for name, values in repair_examples_by_source[source].items()},
                **{f"drop_{name}": values for name, values in v3_examples.items()},
            }
        before_test_filter = len(rows)
        if source.startswith("aac-"):
            rows = [
                row
                for row in rows
                if normalize_words(row.target) not in forbidden_aac_test_texts
                and not any(normalize_words(text) in forbidden_aac_test_texts for _, text in row.history)
            ]
        quality["aac_test_exact_rows_dropped"] = before_test_filter - len(rows)
        if data_version == 3:
            rows, overlap_counts, overlap_examples, overlap_dropped = filter_evaluation_target_overlap(
                rows, evaluation_target_panels
            )
            evaluation_overlap_dropped.extend(overlap_dropped)
            v3_dropped_rows.extend((row, ["evaluation_target_exact_overlap"]) for row, _panels in overlap_dropped)
            overlap_rows = int(overlap_counts.get("rows_dropped", 0))
            v3_counts["evaluation_target_exact_overlap_rows_dropped"] = overlap_rows
            v3_counts["rows_dropped"] = int(v3_counts.get("rows_dropped", 0)) + overlap_rows
            v3_counts["after"] = len(rows)
            if overlap_examples:
                examples["drop_evaluation_target_exact_overlap"] = overlap_examples
        if source in SERVICE_SOURCES:
            rows = cap_agent_rows(rows, seed, source)
        if source == "multidogo":
            rows = [
                row
                for row in rows
                if word_count(row.target) >= 3
                or (word_count(row.target) >= 2 and any(char.isdigit() for char in row.target))
            ]
            rows, redaction_counts = redacted_multidogo_rows(rows)
            quality.update(dict(sorted(redaction_counts.items())))
        if source == "sgd" and not restore_long_targets:
            short = [row for row in rows if word_count(row.target) <= 12]
            rows = short if len(short) >= 45_000 else rows
        if drop_bad_readmitted_long_targets:
            rows, selective_counts, selective_examples = filter_selective_long_rows(rows)
            quality["bad_long_target_filter"] = selective_counts
            examples = {
                **examples,
                **{f"selective_{name}": values for name, values in selective_examples.items()},
            }
        final_pools[source] = rows
        pool_stats[source] = {"quality": quality, "after_agent_cap": len(rows), "length": length_percentiles(rows)}
        quality_examples[source] = examples

    v3_summary = {}
    if data_version == 3:
        repair_totals: Counter = Counter()
        for counts in repairs_by_source.values():
            repair_totals.update(counts)
        drop_totals: Counter = Counter()
        for entry in pool_stats.values():
            drop_totals.update(entry["quality"].get("v3_drops", {}))
        v3_summary = {
            "repairs": dict(sorted(repair_totals.items())),
            "drops": dict(sorted(drop_totals.items())),
            "safety_terms": {
                "profanity_prefix_terms": list(PROFANITY_PREFIX_TERMS),
                "profanity_exact_terms": list(PROFANITY_EXACT_TERMS),
                "strong_context_profanity_terms": list(STRONG_CONTEXT_PROFANITY_TERMS),
                "explicit_sexual_terms": list(EXPLICIT_SEXUAL_TERMS),
                "slur_terms": list(SLUR_TERMS),
            },
            "typo_filter": {
                "enabled": V3_TYPO_FILTER,
                "likely_typo_words": len(typo_lookup),
                "rows_dropped": len(typo_dropped_rows),
                "exempt_sources": sorted(TYPO_SOURCE_EXEMPTIONS),
            },
        }

    return PreparedPools(
        pools=final_pools,
        pool_stats=pool_stats,
        quality_examples=quality_examples,
        typo_lookup=typo_lookup,
        typo_dropped_rows=typo_dropped_rows,
        v3_dropped_rows=v3_dropped_rows,
        evaluation_overlap_dropped=evaluation_overlap_dropped,
        v3_summary=v3_summary,
    )


def build_v2(
    cache: Path,
    output_dir: Path,
    include_sgd: bool = False,
    seed: int = SEED,
    form_shares: dict[str, float] | None = None,
    include_empathetic: bool = False,
    include_multidogo: bool = False,
    include_abcd: bool = True,
    include_star: bool = True,
    short_repeat_cap: int = SHORT_REPEAT_CAP,
    data_version: int = 2,
    exclude_dialogues: Path | None = None,
    restore_long_targets: bool = False,
    long_target_share: float | None = None,
    restore_social_long_targets: bool = False,
    drop_bad_readmitted_long_targets: bool = False,
    first_sentence_share: float = FIRST_SENTENCE_SHARE,
) -> dict:
    if data_version not in {2, 3}:
        raise ValueError("data_version must be 2 or 3")
    if restore_long_targets and data_version != 3:
        raise ValueError("long target restoration requires data_version 3")
    if long_target_share is not None and not restore_long_targets:
        raise ValueError("long_target_share requires restore_long_targets")
    if restore_social_long_targets and not restore_long_targets:
        raise ValueError("restore_social_long_targets requires restore_long_targets")
    if drop_bad_readmitted_long_targets and not restore_long_targets:
        raise ValueError("drop_bad_readmitted_long_targets requires restore_long_targets")
    if not 0.0 <= first_sentence_share <= 1.0:
        raise ValueError("first sentence share must be between 0 and 1")
    shares = dict(DEFAULT_FORM_SHARES if form_shares is None else form_shares)
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError("input form shares must sum to 1")
    if short_repeat_cap < 1:
        raise ValueError("short repeat cap must be positive")
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw_dir = cache / "raw"
    processed = output_dir
    processed.mkdir(parents=True, exist_ok=True)
    checked = ensure_v2_sources(
        lock,
        raw_dir,
        include_sgd,
        include_empathetic=include_empathetic,
        include_multidogo=include_multidogo,
        include_abcd=include_abcd,
        include_star=include_star,
    )
    generated_url, generated_sha256 = resolve_generated_source(lock)
    generated = fetch_generated_rows(generated_url, generated_sha256, raw_dir, processed, {"pilot5": 0, "pilot20": 0})
    if generated["quality_filter"].get("missing_previous_context_dropped"):
        raise RuntimeError("replay quality filter would remove rows; refusing to alter the pinned replay")

    evaluation_inputs = load_evaluation_inputs(raw_dir, lock, seed, data_version)
    movie_dialogues = evaluation_inputs.movie_dialogues
    dev_scenarios = evaluation_inputs.dev_scenarios
    tm2_dev = evaluation_inputs.tm2_dev
    dev_selected = evaluation_inputs.dev_selected
    tm1_test = evaluation_inputs.tm1_test
    tm3_test = evaluation_inputs.tm3_test
    imagine_test = evaluation_inputs.imagine_test
    evaluation_panel_targets = evaluation_inputs.evaluation_panel_targets
    evaluation_target_panels = evaluation_inputs.evaluation_target_panels

    turk_test_texts, imagine_test_texts = vertanen_test_texts(raw_dir)
    forbidden_aac_test_texts = turk_test_texts | imagine_test_texts

    counters: defaultdict[str, int] = defaultdict(int)
    pools = collect_v2_source_pools(
        raw_dir,
        lock,
        seed,
        dev_scenarios,
        counters,
        include_sgd=include_sgd,
        include_empathetic=include_empathetic,
        include_multidogo=include_multidogo,
        include_abcd=include_abcd,
        include_star=include_star,
        social_max_original_words=None if restore_social_long_targets else 10,
    )
    exclusion_stats = None
    if exclude_dialogues is not None:
        pools, exclusion_stats = filter_pools_by_dialogue_exclusions(
            pools, load_dialogue_exclusions(exclude_dialogues)
        )

    prepared = prepare_training_pools(
        pools,
        seed,
        data_version,
        forbidden_aac_test_texts,
        evaluation_target_panels,
        first_sentence_share=first_sentence_share,
        restore_long_targets=restore_long_targets,
        drop_bad_readmitted_long_targets=drop_bad_readmitted_long_targets,
    )
    pools = prepared.pools
    pool_stats = prepared.pool_stats
    quality_examples = prepared.quality_examples
    typo_lookup = prepared.typo_lookup
    typo_dropped_rows = prepared.typo_dropped_rows
    v3_dropped_rows = prepared.v3_dropped_rows
    evaluation_overlap_dropped = prepared.evaluation_overlap_dropped
    v3_summary = prepared.v3_summary

    fixed_quotas = {
        "personachat": 18_000,
        "soda": 13_000,
        "blendedskilltalk": 3_000,
        "aac-turk": 10**9,
        "aac-comm2": 10**9,
        "aac-imagine": 10**9,
    }
    if include_empathetic:
        fixed_quotas["empatheticdialogues"] = 3_000
    fixed_estimate = sum(
        min(quota, len(pools.get(source, []))) for source, quota in fixed_quotas.items() if source in pools
    )
    active_service_weights = {
        source: weight
        for source, weight in SERVICE_QUOTA_WEIGHTS.items()
        if source in pools and source in SERVICE_SOURCES
    }
    service_budget = max(0, FIRST_LETTER_ROWS - fixed_estimate)
    service_quotas = proportional_quotas(active_service_weights, service_budget)
    quotas = {**fixed_quotas, **service_quotas}
    flexible = sorted(service_quotas)
    mixture, mixture_stats = select_mixture(
        pools,
        quotas,
        seed,
        FIRST_LETTER_ROWS,
        flexible,
        short_repeat_cap=short_repeat_cap,
        long_target_share=long_target_share,
    )
    mixture_stats["service_budget"] = service_budget
    mixture_stats["service_quota_weights"] = dict(sorted(active_service_weights.items()))
    mixture_stats["quotas"] = {source: quotas[source] for source in sorted(quotas)}
    mixture_stats["short_repeat_cap"] = short_repeat_cap
    rendering_stats = {}
    if data_version == 3:
        train_rows, rendering_stats = training_rows_v3(
            mixture, seed, shares, drop_bad_readmitted_long_targets=drop_bad_readmitted_long_targets
        )
    else:
        train_rows = training_rows_v2(mixture, seed, shares)
    train_info = write_rows(processed / "train.jsonl", train_rows)

    training_texts = set()
    for row in mixture:
        training_texts.add(normalize_words(row.target))
        for _, text in row.history:
            normalized = normalize_words(text)
            if normalized:
                training_texts.add(normalized)
    training_texts.update(replay_training_texts(generated["rows"]))
    training_texts.discard("")
    token_variants, token_index = unique_token_sets(training_texts)

    # Evaluation panels use the unchanged writer-side, whole-turn construction from version one.
    dev_rows = [
        row_object(row, row.letters, "clean", f"{row.key}-clean", "dev", wording, near)
        for row, wording, near in label_test_rows(dev_selected, training_texts, token_variants, token_index)
    ]
    dev_info = write_rows(processed / "dev.jsonl", dev_rows)
    panel_wording_counts = {"dev": dict(sorted(Counter(row["meta"]["wording"] for row in dev_rows).items()))}

    panel_infos = {"dev": dev_info}
    base_test_rows = []
    labels_before_after = Counter()
    for panel, rows in (
        ("taskmaster1-test", tm1_test),
        ("taskmaster3-test", tm3_test),
        ("imagine-test", imagine_test),
    ):
        labelled = label_test_rows(rows, training_texts, token_variants, token_index)
        output_rows = [
            row_object(row, row.letters, "clean", f"{row.key}-clean", panel, wording, near)
            for row, wording, near in labelled
        ]
        labels_before_after.update(wording for _, wording, _ in labelled)
        panel_wording_counts[panel] = dict(sorted(Counter(row["meta"]["wording"] for row in output_rows).items()))
        panel_infos[panel] = write_rows(processed / f"{panel}.jsonl", output_rows)
        base_test_rows.extend((row, wording, near, panel) for row, wording, near in labelled)
    noisy_infos = {}
    for _digits, suffix, rate in ERROR_RATES:
        noisy_rows = []
        for row, wording, near, panel in base_test_rows:
            noisy = apply_error_rate(row.letters, rate, stable_rng(seed, "test-noise", row.key, suffix))
            noisy_rows.append(
                row_object(
                    row, noisy, f"error-{suffix}", f"{row.key}-e{suffix}", panel, wording, near, noise_rate=rate
                )
            )
        noisy_infos[f"test-noisy-{suffix}"] = write_rows(processed / f"test-noisy-{suffix}.jsonl", noisy_rows)
        panel_wording_counts[f"test-noisy-{suffix}"] = dict(
            sorted(Counter(row["meta"]["wording"] for row in noisy_rows).items())
        )

    train_texts = {normalize_words(row["messages"][-1]["content"]) for row in train_rows}
    if data_version == 3:
        contamination_checks = emitted_panel_contamination_checks(train_rows, evaluation_panel_targets)
    else:
        aac_train_texts = {
            normalize_words(row.target)
            for source in ("aac-turk", "aac-comm2", "aac-imagine")
            for row in pools.get(source, [])
        }
        contamination_checks = {
            "turk_test_target_overlap_in_training": len(turk_test_texts & train_texts),
            "turk_test_target_overlap_in_aac_training": len(turk_test_texts & aac_train_texts),
            "imagine_test_target_overlap_in_training": len(imagine_test_texts & train_texts),
            "imagine_test_target_overlap_in_aac_training": len(imagine_test_texts & aac_train_texts),
        }
    train_dialogues = {(row.scenario_group, row.dialogue_id) for row in mixture if row.source == "taskmaster2"}
    dev_dialogues = {(row.scenario_group, row.dialogue_id) for row in tm2_dev}
    dialogue_disjointness = {
        "dev_tm2_shared_dialogues": len(train_dialogues & dev_dialogues),
        "taskmaster1_train_rows": sum(1 for row in mixture if row.source == "taskmaster1"),
    }
    evaluation_overlap = {}
    if data_version == 3:
        overlap_by_source: Counter = Counter()
        overlap_by_panel: Counter = Counter()
        for row, panels in evaluation_overlap_dropped:
            overlap_by_source[row.source] += 1
            for panel in panels:
                overlap_by_panel[panel] += 1
        evaluation_overlap = {
            "rule": "drop exact normalized evaluation targets at 4 or more words, or at 2 or more words without context",
            "normalized_target_count": len(evaluation_target_panels),
            "panel_target_rows": {panel: len(targets) for panel, targets in sorted(evaluation_panel_targets.items())},
            "panel_unique_normalized_targets": {
                panel: len({normalize_words(target) for target in targets})
                for panel, targets in sorted(evaluation_panel_targets.items())
            },
            "rows_dropped": len(evaluation_overlap_dropped),
            "rows_dropped_by_source": dict(sorted(overlap_by_source.items())),
            "rows_dropped_by_panel": dict(sorted(overlap_by_panel.items())),
            "panel_drop_note": "a row matching several panels is counted once in total and once in each matching panel",
            "remaining_exact_train_target_overlap_rows": {
                panel: exact_overlap_bucket_counts(targets, train_texts)
                for panel, targets in sorted(evaluation_panel_targets.items())
            },
        }

    outputs = {"train": train_info, "general-sd": generated["info"], **panel_infos, **noisy_infos}
    form_counts = Counter(row["meta"]["noise"] for row in train_rows)
    speaker_counts = Counter(row["meta"].get("speaker_role", "unknown") for row in train_rows)
    source_counts = Counter(row["meta"]["source"] for row in train_rows)
    one_word_share = sum(1 for row in train_rows if word_count(row["messages"][-1]["content"]) == 1) / len(train_rows)
    comparison = {"train": text_stats(train_rows), "dev": text_stats(dev_rows)}
    panel_rows_for_stats = {}
    for name, rows in (("taskmaster1-test", tm1_test), ("taskmaster3-test", tm3_test), ("imagine-test", imagine_test)):
        labelled = label_test_rows(rows, training_texts, token_variants, token_index)
        clean_rows = [
            row_object(row, row.letters, "clean", f"{row.key}-clean", name, wording, near)
            for row, wording, near in labelled
        ]
        panel_rows_for_stats[name] = clean_rows
        comparison[name] = text_stats(clean_rows)
    coverage = {}
    for name, rows in panel_rows_for_stats.items():
        texts = [row["messages"][-1]["content"] for row in rows if row["meta"].get("wording") == "new"]
        coverage[name] = trigram_coverage(train_rows, texts)
    with zipfile.ZipFile(raw_dir / "vertanen-aac" / "turk.zip") as archive:
        name = next(name for name in archive.namelist() if name.endswith("en/turk_test.json"))
        turk_rows = json.loads(archive.read(name).decode("utf-8"))
    turk_text_list = [turn["turn"] for row in turk_rows for turn in row.get("turns", [])]
    coverage["turk-test"] = trigram_coverage(train_rows, turk_text_list)

    audit_info = copy_selected_lines(
        processed / "train.jsonl",
        processed / "audit-200.jsonl",
        sorted(stable_shuffle(seed, list(range(train_info["rows"])), "audit-200")[:200]),
    )
    drop_info = write_json_document(processed / "dropped-examples.json", quality_examples)
    artifacts = {"dropped_examples": drop_info, "audit_200": audit_info}
    if data_version == 3:
        rows_by_reason: defaultdict[str, list] = defaultdict(list)
        for row, reasons in v3_dropped_rows:
            for reason in reasons:
                rows_by_reason[reason].append(row)
        drop_rule_samples = {}
        for reason, reason_rows in sorted(rows_by_reason.items()):
            sampled = stable_shuffle(seed, reason_rows, "v3-drop-rule-sample", reason)[:30]
            drop_rule_samples[reason] = {
                "rows_dropped": len(reason_rows),
                "examples": [
                    {
                        "source": row.source,
                        "group": row.group,
                        "turn_index": row.turn_index,
                        "target": row.target,
                        "history": [text for _, text in row.history],
                    }
                    for row in sampled
                ],
            }
        drop_sample_info = write_json_document(
            processed / "v3-drop-rule-samples.json",
            {"sample_rows_per_rule": 30, "rules": drop_rule_samples},
        )
        artifacts["drop_rule_samples"] = drop_sample_info
        typo_examples = []
        for row in stable_shuffle(seed, typo_dropped_rows, "v3-typo-examples")[:40]:
            hits = {
                word: typo_lookup[word]
                for word in sorted(set(lowercase_alpha_words(row.target)))
                if word in typo_lookup
            }
            typo_examples.append(
                {
                    "source": row.source,
                    "group": row.group,
                    "turn_index": row.turn_index,
                    "target": row.target,
                    "history": [text for _, text in row.history],
                    "likely_typos": hits,
                }
            )
        typo_info = write_json_document(
            processed / "v3-typo-drop-examples.json",
            {"rows_dropped": len(typo_dropped_rows), "sample_rows": len(typo_examples), "examples": typo_examples},
        )
        artifacts["typo_drop_examples"] = typo_info
    manifest = {
        "schema": 2,
        "seed": seed,
        "include_sgd": include_sgd,
        "include_empathetic": include_empathetic,
        "include_multidogo": include_multidogo,
        "include_abcd": include_abcd,
        "include_star": include_star,
        "restore_long_targets": restore_long_targets,
        "restore_social_long_targets": restore_social_long_targets,
        "drop_bad_readmitted_long_targets": drop_bad_readmitted_long_targets,
        "first_sentence_share": first_sentence_share,
        "long_target_share": long_target_share,
        "source_files_verified": checked,
        "input_form_shares": shares,
        "input_form_counts": dict(sorted(form_counts.items())),
        "speaker_role_counts": dict(sorted(speaker_counts.items())),
        "rows_by_source": dict(sorted(source_counts.items())),
        "one_word_target_share": one_word_share,
        "mixture": mixture_stats,
        "pool_stats": pool_stats,
        "distribution_comparison": comparison,
        "trigram_coverage_new_wording": coverage,
        "contamination_checks": contamination_checks,
        "dialogue_disjointness": dialogue_disjointness,
        "dialogue_exclusions": exclusion_stats,
        "test_wording_counts": dict(sorted(labels_before_after.items())),
        "taskmaster2_movie_dialogues_excluded": movie_dialogues,
        "taskmaster2_dev_scenarios": sorted(dev_scenarios),
        "generated_quality_filter": generated["quality_filter"],
        "artifacts": artifacts,
        "splits": {
            name: {"path": info["path"], "rows": info["rows"], "sha256": info["sha256"], "bytes": info["bytes"]}
            for name, info in sorted(outputs.items())
        },
    }
    if data_version == 3:
        manifest["data_version"] = 3
        manifest["evaluation_target_overlap"] = evaluation_overlap
        manifest["test_wording_counts_by_panel"] = panel_wording_counts
        manifest["v3"] = {**v3_summary, "rendering": rendering_stats}
    payload = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    (processed / "manifest.json").write_bytes(payload)
    manifest["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return manifest


def parse_share(value: str) -> dict[str, float]:
    parts = {}
    for item in value.split(","):
        name, _, number = item.partition("=")
        if name not in DEFAULT_FORM_SHARES or not number:
            raise ValueError("shares use clean=0.62,slots=0.23,keyboard=0.12,count=0.03")
        parts[name] = float(number)
    if set(parts) != set(DEFAULT_FORM_SHARES):
        raise ValueError("all input form shares must be given")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the version-two first-letter data mixture")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-sgd", action="store_true")
    parser.add_argument("--include-empathetic", action="store_true")
    parser.add_argument("--include-multidogo", action="store_true")
    parser.add_argument("--include-abcd", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-star", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--short-repeat-cap", type=int, default=SHORT_REPEAT_CAP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--input-form-shares", type=parse_share, default=None)
    parser.add_argument("--data-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--exclude-dialogues", type=Path, default=None)
    parser.add_argument(
        "--restore-long-targets",
        action="store_true",
        help="preserve targets of at least 13 words instead of shortening them to their first sentence",
    )
    parser.add_argument(
        "--long-target-share",
        type=float,
        default=None,
        help="steer this row share of the v3 training mixture to targets of at least 13 words",
    )
    parser.add_argument(
        "--restore-social-long-targets",
        action="store_true",
        help="also lift the 10-word PersonaChat, SODA and Blended Skill Talk source caps",
    )
    parser.add_argument(
        "--drop-bad-readmitted-long-targets",
        action="store_true",
        help="drop long run-ons and render long service rows clean instead of using slots or keyboard input forms",
    )
    parser.add_argument(
        "--first-sentence-share",
        type=float,
        default=FIRST_SENTENCE_SHARE,
        help="share of targets rewritten to their first sentence before cleaning and mixture selection",
    )
    args = parser.parse_args()
    manifest = build_v2(
        args.cache,
        args.output,
        args.include_sgd,
        args.seed,
        args.input_form_shares,
        include_empathetic=args.include_empathetic,
        include_multidogo=args.include_multidogo,
        include_abcd=args.include_abcd,
        include_star=args.include_star,
        short_repeat_cap=args.short_repeat_cap,
        data_version=args.data_version,
        exclude_dialogues=args.exclude_dialogues,
        restore_long_targets=args.restore_long_targets,
        long_target_share=args.long_target_share,
        restore_social_long_targets=args.restore_social_long_targets,
        drop_bad_readmitted_long_targets=args.drop_bad_readmitted_long_targets,
        first_sentence_share=args.first_sentence_share,
    )
    print(f"rows train {manifest['mixture']['selected_rows']}")
    for source, count in sorted(manifest["rows_by_source"].items()):
        print(f"rows {source} train {count}")
    for form, count in sorted(manifest["input_form_counts"].items()):
        print(f"input-form {form} {count}")
    print(f"one-word-target-share {manifest['one_word_target_share']:.4f}")
    for name, entry in sorted(manifest["splits"].items()):
        print(f"file {name} rows={entry['rows']} sha256={entry['sha256']}")
    print(f"manifest_sha256 {manifest['manifest_sha256']}")


if __name__ == "__main__":
    main()
