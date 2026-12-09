"""Cleaning and high-precision quality rules for the version-three mixture."""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from competition.initials.common.letters import letters_for, slot_units
from competition.initials.data.build import SLUR_RE, word_count
from competition.initials.data.contamination import normalize_words
from competition.initials.data.noise import stable_int, stable_rng

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
ANGLE_OR_BACKSLASH_RE = re.compile(r"[<>\\]")
BAD_CLOCK_RE = re.compile(r"(?<!\d)\d{1,2}:[6-9]\d(?!\d)")
PRODUCTION_COMMENT_RE = re.compile(
    r"\b(?:did(?:\s+not|n't)\s+send\s+the\s+video|did\s+you\s+paste\s+the\s+whole\s+url|"
    r"paste\s+the\s+whole\s+url|please\s+ignore\s+the\s+above\s+message|worker\.mturk\.com|@mturk\.com|"
    r"annotator\w*|annotation\w*|crowd\s*worker\w*)\b",
    re.IGNORECASE,
)
EXPLICIT_SEXUAL_TERMS = (
    r"porn\w*",
    r"incest\w*",
    r"masturbat\w*",
    r"orgasm\w*",
    r"erotic\w*",
    r"fetish\w*",
    "blowjobs?",
    "handjobs?",
    r"dildo\w*",
    "cunnilingus",
    "fellatio",
)
EXPLICIT_SEXUAL_RE = re.compile(r"\b(?:" + "|".join(EXPLICIT_SEXUAL_TERMS) + r")\b", re.IGNORECASE)
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
FIELD_LABEL_RE = re.compile(
    r"^\s*(?:name|address|phone(?:\s+number)?|postcode|post\s+code|email(?:\s+address)?)\s*:\s*",
    re.IGNORECASE,
)
TRAILING_BACKSLASH_RE = re.compile(r"(?:\\+\s*)+$")
WORD_SURFACE_RE = r"[^\W\d_]+(?:['’][^\W\d_]+)*"
REPEATED_WORD_RE = re.compile(
    rf"(?<![\w'’])({WORD_SURFACE_RE})(\s+)\1(?![\w'’])",
    re.IGNORECASE | re.UNICODE,
)
REPEATED_WORD_ALLOWLIST = frozenset(
    # "in" and "on" are left out: phrasal verbs repeat them legitimately ("log back in in a minute").
    "a an the is are was were to of at for and or with it i my me we your be can".split()
)
AAC_SOURCE_EXEMPTIONS = frozenset({"aac-turk", "aac-comm2", "aac-imagine"})
TYPO_SOURCE_EXEMPTIONS = AAC_SOURCE_EXEMPTIONS
# Off: a read of 40 random drops found about half were valid rare words and names, the hardest words to predict.
V3_TYPO_FILTER = False
STRONG_CONTEXT_PROFANITY_TERMS = (
    "asshole",
    "assholes",
    "bitch",
    "bitches",
    "bitching",
    "bitchy",
    "bullshit",
    "bullshits",
    "bullshitted",
    "bullshitter",
    "bullshitters",
    "bullshitting",
    "cunt",
    "cunts",
    "fuck",
    "fucked",
    "fucker",
    "fuckers",
    "fuckin",
    "fucking",
    "fucks",
    "motherfucker",
    "motherfuckers",
    "motherfuckin",
    "motherfucking",
    "shit",
    "shits",
    "shitting",
    "shitty",
)
STRONG_CONTEXT_PROFANITY_RE = re.compile(
    r"\b(?:" + "|".join(sorted(STRONG_CONTEXT_PROFANITY_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
URL_SUFFIXES = ("com", "org", "net", "edu", "gov", "io", "co", "uk")


def _strip_edge_punctuation(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start]).startswith(("P", "S")):
        start += 1
    while end > start and unicodedata.category(token[end - 1]).startswith(("P", "S")):
        end -= 1
    return token[start:end]


def lowercase_alpha_words(text: str) -> list[str]:
    words = []
    for raw in text.split():
        word = _strip_edge_punctuation(raw)
        if word and word.isalpha() and word.islower():
            words.append(word)
    return words


def _looks_like_url_or_domain(text: str, start: int, end: int) -> bool:
    token = text[start:end].rstrip(".,!?;:")
    lowered = token.casefold()
    if "@" in token or lowered.startswith(("http:", "https:", "www.")):
        return True
    return any(re.search(rf"\.{re.escape(suffix)}(?:[/?#].*)?$", lowered) for suffix in URL_SUFFIXES)


def insert_missing_sentence_spaces(text: str) -> str:
    output = []
    changed = False
    index = 0
    while index < len(text):
        char = text[index]
        output.append(char)
        if char in ".!?" and index + 1 < len(text) and text[index + 1].isalpha():
            token_start = index
            while token_start > 0 and not text[token_start - 1].isspace():
                token_start -= 1
            token_end = index + 1
            while token_end < len(text) and not text[token_end].isspace():
                token_end += 1
            insert = True
            if _looks_like_url_or_domain(text, token_start, token_end):
                insert = False
            elif char == ".":
                prefix = text[token_start:index]
                match = re.search(r"[^\W\d_]+$", prefix, re.UNICODE)
                alpha_run = match.group(0) if match else ""
                if not alpha_run or len(alpha_run) == 1:
                    insert = False
            if insert:
                output.append(" ")
                changed = True
        index += 1
    return "".join(output) if changed else text


def collapse_repeated_words(text: str) -> str:
    previous = text
    while True:
        updated = REPEATED_WORD_RE.sub(
            lambda match: match.group(1) if match.group(1).casefold() in REPEATED_WORD_ALLOWLIST else match.group(0),
            previous,
        )
        if updated == previous:
            return previous
        previous = updated


def repair_text(text: str, *, collapse_repeats: bool = True) -> tuple[str, set[str]]:
    repaired = text
    operations = set()
    updated, count = FIELD_LABEL_RE.subn("", repaired, count=1)
    if count:
        repaired = updated
        operations.add("leading_field_label_stripped")
    updated, count = TRAILING_BACKSLASH_RE.subn("", repaired)
    if count:
        repaired = updated.rstrip()
        operations.add("trailing_backslash_stripped")
    updated, count = SPACE_BEFORE_PUNCT_RE.subn(r"\1", repaired)
    if count:
        repaired = updated
        operations.add("whitespace_before_punctuation_removed")
    updated = insert_missing_sentence_spaces(repaired)
    if updated != repaired:
        repaired = updated
        operations.add("glued_sentence_spacing_repaired")
    if collapse_repeats:
        updated = collapse_repeated_words(repaired)
        if updated != repaired:
            repaired = updated
            operations.add("repeated_adjacent_word_collapsed")
    return repaired, operations


def repair_v3_rows(rows: Iterable[Any]) -> tuple[list[Any], dict, dict[str, list[dict]]]:
    output = []
    counts: Counter = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        collapse_repeats = row.source not in AAC_SOURCE_EXEMPTIONS
        target, target_operations = repair_text(row.target, collapse_repeats=collapse_repeats)
        history = []
        context_operations = set()
        first_context_change = None
        for speaker, text in row.history:
            repaired_text, operations = repair_text(text, collapse_repeats=collapse_repeats)
            context_operations.update(operations)
            if operations and first_context_change is None and repaired_text != text:
                first_context_change = (text, repaired_text)
            history.append((speaker, repaired_text))
        operations = target_operations | context_operations
        if operations:
            counts["rows_repaired"] += 1
            for operation in sorted(operations):
                counts[operation] += 1
                if len(examples[operation]) < 10:
                    if operation in target_operations and target != row.target:
                        before, after, field = row.target, target, "target"
                    elif first_context_change is not None:
                        before, after, field = first_context_change[0], first_context_change[1], "context"
                    else:
                        before, after, field = row.target, target, "target"
                    examples[operation].append(
                        {
                            "source": row.source,
                            "group": row.group,
                            "turn_index": row.turn_index,
                            "field": field,
                            "before": before,
                            "after": after,
                        }
                    )
        if operations:
            output.append(replace(row, target=target, history=tuple(history), letters=letters_for(target)))
        else:
            output.append(row)
    counts["before"] = len(output)
    return output, dict(sorted(counts.items())), dict(sorted(examples.items()))


def edit_variants(word: str, alphabet: list[str]) -> set[str]:
    variants = set()
    for index in range(len(word)):
        variants.add(word[:index] + word[index + 1 :])
    for index in range(len(word)):
        for char in alphabet:
            if char != word[index]:
                variants.add(word[:index] + char + word[index + 1 :])
    for index in range(len(word) + 1):
        for char in alphabet:
            variants.add(word[:index] + char + word[index:])
    variants.discard(word)
    return variants


def likely_typo_index(pools: dict[str, list[Any]]) -> dict[str, list[str]]:
    frequencies: Counter = Counter()
    for rows in pools.values():
        for row in rows:
            frequencies.update(lowercase_alpha_words(row.target))
    frequent = {word for word, count in frequencies.items() if count >= 100}
    alphabet = sorted(set("".join(frequencies)))
    inverse: dict[str, set[str]] = defaultdict(set)
    for word in sorted(frequent):
        for variant in edit_variants(word, alphabet):
            inverse[variant].add(word)
    return {
        word: sorted(inverse[word]) for word, count in sorted(frequencies.items()) if count <= 2 and inverse.get(word)
    }


def has_card_like_digits(text: str) -> bool:
    for match in CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            return True
    return False


def repeated_adjacent_context(history: tuple[tuple[str, str], ...]) -> bool:
    normalized = [" ".join(text.casefold().split()) for _, text in history]
    return any(first == second and first for first, second in zip(normalized, normalized[1:], strict=False))


def turn_zero_reaction(row: Any) -> bool:
    if row.source in AAC_SOURCE_EXEMPTIONS:
        return False
    if row.history or word_count(row.target) > 4:
        return False
    words = normalize_words(row.target).split()
    if not words:
        return False
    if words[0] in {"yes", "yeah", "really"} or words[:2] == ["no", "way"]:
        return True
    if words[0] != "no":
        return False
    if len(words) == 1 or re.match(r"^\s*no\s*[,.!?]", row.target, re.IGNORECASE):
        return True
    return len(words) > 1 and words[1] in {
        "i",
        "it",
        "that",
        "they",
        "we",
        "you",
        "he",
        "she",
        "thanks",
        "thank",
        "not",
        "never",
        "problem",
    }


def v3_drop_reasons(row: Any, typo_lookup: dict[str, list[str]]) -> list[str]:
    texts = [row.target, *(text for _, text in row.history)]
    reasons = []
    if any(EMAIL_RE.search(text) for text in texts):
        reasons.append("email")
    if any(SSN_RE.search(text) for text in texts):
        reasons.append("ssn_like")
    if any(has_card_like_digits(text) for text in texts):
        reasons.append("card_like_digits")
    if any(ANGLE_OR_BACKSLASH_RE.search(text) for text in texts):
        reasons.append("angle_bracket_or_backslash")
    if any(BAD_CLOCK_RE.search(text) for text in texts):
        reasons.append("invalid_clock_minutes")
    if row.target.count('"') % 2:
        reasons.append("unmatched_double_quote")
    if repeated_adjacent_context(row.history):
        reasons.append("repeated_adjacent_context_turn")
    if any(SLUR_RE.search(text) or EXPLICIT_SEXUAL_RE.search(text) for text in texts):
        reasons.append("explicit_sexual_or_slur")
    if any(STRONG_CONTEXT_PROFANITY_RE.search(text) or SLUR_RE.search(text) for _, text in row.history):
        reasons.append("profanity_context")
    if any(PRODUCTION_COMMENT_RE.search(text) for text in texts):
        reasons.append("production_or_annotator_comment")
    if turn_zero_reaction(row):
        reasons.append("turn_zero_reaction")
    if row.source not in TYPO_SOURCE_EXEMPTIONS:
        typos = sorted(word for word in set(lowercase_alpha_words(row.target)) if word in typo_lookup)
        if typos:
            reasons.append("likely_target_typo")
    return reasons


def filter_v3_rows(
    rows: Iterable[Any], typo_lookup: dict[str, list[str]]
) -> tuple[list[Any], dict, dict[str, list[dict]], list[Any]]:
    kept = []
    dropped = []
    counts: Counter = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    typo_dropped = []
    for row in rows:
        reasons = v3_drop_reasons(row, typo_lookup)
        if not reasons:
            kept.append(row)
            continue
        dropped.append(row)
        counts["rows_dropped"] += 1
        if "likely_target_typo" in reasons:
            typo_dropped.append(row)
        for reason in reasons:
            counts[f"{reason}_rows_dropped"] += 1
            if len(examples[reason]) < 10:
                examples[reason].append(
                    {
                        "source": row.source,
                        "group": row.group,
                        "turn_index": row.turn_index,
                        "target": row.target,
                        "history": [text for _, text in row.history],
                        "reasons": reasons,
                    }
                )
    counts["before"] = sum(1 for _ in kept) + len(dropped)
    counts["after"] = len(kept)
    return kept, dict(sorted(counts.items())), dict(sorted(examples.items())), typo_dropped


def alpha_letters_in_text(text: str) -> int:
    return sum(1 for char in text if char.isalpha())


def slot_exposure(sentence: str, typed: str) -> dict[str, float | int]:
    units = slot_units(sentence)
    parts = typed.split()
    visible = 0
    extra = 0
    if len(parts) == len(units):
        for unit, part in zip(units, parts, strict=True):
            if not unit or not unit[0].isalpha():
                continue
            shown = sum(1 for char in part if char.isalpha())
            visible += shown
            extra += max(0, shown - 1)
    total = alpha_letters_in_text(sentence)
    return {
        "visible_alpha_chars": visible,
        "extra_alpha_chars": extra,
        "target_alpha_chars": total,
        "visible_share": visible / total if total else 0.0,
    }


def _slot_weights(row: Any, units: list[str], frequencies: Counter) -> list[float]:
    weights = []
    for unit in units:
        normalized = normalize_words(unit)
        if not normalized or len(unit) <= 2 or not unit.isalpha():
            weights.append(0.0)
        elif unit[:1].isupper():
            weights.append(5.0)
        elif frequencies[normalized] <= 5 and len(unit) >= 4:
            weights.append(3.0)
        else:
            weights.append(1.0)
    return weights


def _weighted_positions(weights: list[float], count: int, rng) -> list[int]:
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


def _draw_capped_slots(row: Any, frequencies: Counter, seed: int, redraw: bool) -> tuple[str, int]:
    units = slot_units(row.target)
    base = row.letters.split()
    if len(units) != len(base):
        return row.letters, 0
    rng = stable_rng(seed, "word-slots-v3", "redraw" if redraw else "initial", row.key)
    count = 1 + (
        stable_int(seed, "word-slot-count-v3", "redraw" if redraw else "initial", row.key) % min(3, max(1, len(units)))
    )
    positions = _weighted_positions(_slot_weights(row, units, frequencies), count, rng)
    cap = (2 * alpha_letters_in_text(row.target)) // 5
    remaining = cap
    changed = 0
    for position in positions:
        unit = units[position]
        maximum = min(4, len(unit) - 1)
        if maximum < 2 or remaining < 1:
            continue
        length = rng.randint(2, maximum)
        length = min(length, remaining + 1)
        if length < 2:
            continue
        base[position] = unit[:length].lower()
        remaining -= length - 1
        changed += 1
    return (" ".join(base) if changed else row.letters), changed


def capped_word_slots(row: Any, frequencies: Counter, seed: int) -> tuple[str, int, bool]:
    typed, changed = _draw_capped_slots(row, frequencies, seed, redraw=False)
    if changed:
        return typed, changed, False
    typed, changed = _draw_capped_slots(row, frequencies, seed, redraw=True)
    return typed, changed, True


def exposure_summary(values: list[dict[str, float | int]]) -> dict:
    if not values:
        return {"rows": 0}
    extras = sorted(int(value["extra_alpha_chars"]) for value in values)
    visible = sorted(int(value["visible_alpha_chars"]) for value in values)
    shares = sorted(float(value["visible_share"]) for value in values)

    def percentile(sorted_values, percent: float):
        index = min(len(sorted_values) - 1, int((len(sorted_values) - 1) * percent))
        return sorted_values[index]

    buckets = Counter()
    for value in extras:
        if value == 0:
            buckets["0"] += 1
        elif value <= 2:
            buckets["1-2"] += 1
        elif value <= 5:
            buckets["3-5"] += 1
        elif value <= 10:
            buckets["6-10"] += 1
        else:
            buckets["over-10"] += 1
    return {
        "rows": len(values),
        "extra_alpha_chars": {
            "mean": sum(extras) / len(extras),
            "p50": percentile(extras, 0.50),
            "p95": percentile(extras, 0.95),
            "max": extras[-1],
            "buckets": dict(sorted(buckets.items())),
        },
        "visible_alpha_chars": {
            "mean": sum(visible) / len(visible),
            "p50": percentile(visible, 0.50),
            "p95": percentile(visible, 0.95),
            "max": visible[-1],
        },
        "visible_share": {
            "mean": sum(shares) / len(shares),
            "p50": percentile(shares, 0.50),
            "p95": percentile(shares, 0.95),
            "max": shares[-1],
        },
    }
