"""Build the deterministic first-letter training and evaluation rows."""

import argparse
import hashlib
import json
import re
import shutil
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from competition.initials.common.letters import letters_for
from competition.initials.common.prompt import build_prompt
from competition.initials.data.contamination import normalize_words, unique_token_sets, wording_label
from competition.initials.data.dialogues import (
    Dialogue,
    iter_imagine,
    iter_multiwoz_file,
    iter_personachat,
    iter_soda,
    iter_taskmaster_file,
)
from competition.initials.data.distill_split import SPLIT_SEED, SPLIT_SIZES, stratified_split
from competition.initials.data.exclusions import filter_rows_by_dialogue_exclusions, load_dialogue_exclusions
from competition.initials.data.general import general_rows_for_cache
from competition.initials.data.noise import apply_error_rate, apply_noise, stable_int, stable_rng, stable_shuffle
from competition.initials.evaluation.jsonl import write_jsonl

SEED = 42
MAX_TRAIN_ROWS = 200_000
HUMAN_TRAIN_ROWS = 150_000
MAX_TARGET_COPIES = 5
FIRST_LETTER_MAX_WORDS = 25
SODA_MAX_WORDS = FIRST_LETTER_MAX_WORDS
DEV_TARGET_ROWS = 500
TM3_TARGET_ROWS = 500
TM2_DEV_TURN_TARGET = 1_500
ERROR_RATES = ((3, "003", 0.03), (7, "007", 0.07), (13, "013", 0.13))
TM2_DOMAINS = ("flights", "food-ordering", "hotels", "movies", "music", "restaurant-search", "sports")
PREFIXES = {
    "taskmaster2": "tm2",
    "taskmaster1": "tm1",
    "taskmaster3": "tm3",
    "multiwoz22": "mw",
    "personachat": "pc",
    "imagine-train": "imtr",
    "imagine-test": "imte",
    "soda": "soda",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Until the public pin exists, a Modal run volume can supply the file with its own manifest hash.
MODAL_GENERATED_REPLAY = Path("/mnt/halo/distill/sd-v1/general-sd.jsonl")


@dataclass(frozen=True)
class RowSeed:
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

    @property
    def key(self) -> str:
        return f"{self.group}-t{self.turn_index:02d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def lock_generated_pin(lock: dict) -> tuple[str, str] | None:
    pin = lock.get("generated_replay") or {}
    url = str(pin.get("url") or "")
    sha256 = str(pin.get("sha256") or "")
    if bool(url) != bool(sha256):
        raise ValueError("generated_replay url and sha256 in sources.lock must be set together")
    if not url:
        return None
    if not is_sha256(sha256):
        raise ValueError("generated_replay sha256 in sources.lock must be 64 lowercase hex characters")
    return url, sha256


def modal_generated_pin(path: Path) -> tuple[str, str] | None:
    if not path.is_file():
        return None
    manifest_path = path.with_name("general-sd.manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"mounted generated replay has no manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"mounted generated replay manifest is not valid JSON: {manifest_path}") from error
    expected = (manifest.get("outputs") or {}).get("general-sd", {}).get("sha256")
    if not is_sha256(expected):
        raise ValueError(f"mounted generated replay manifest has no valid general-sd sha256: {manifest_path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"mounted generated replay hash mismatch for {path}: expected {expected}, got {actual}")
    return path.as_uri(), actual


def resolve_generated_source(
    lock: dict,
    generated_url: str | None = None,
    generated_sha256: str | None = None,
    modal_path: Path = MODAL_GENERATED_REPLAY,
) -> tuple[str, str]:
    if generated_url is not None or generated_sha256 is not None:
        if not generated_url or not generated_sha256:
            raise ValueError("--generated-url and --generated-sha256 must be given together")
        if not is_sha256(generated_sha256):
            raise ValueError("--generated-sha256 must be 64 lowercase hex characters")
        return generated_url, generated_sha256
    pinned = lock_generated_pin(lock)
    if pinned is not None:
        return pinned
    mounted = modal_generated_pin(modal_path)
    if mounted is not None:
        return mounted
    raise RuntimeError(
        "generated replay rows are not pinned yet; set generated_replay.url and generated_replay.sha256 "
        "in competition/initials/data/sources.lock"
    )


def download(url: str, target: Path, attempts: int = 6) -> None:
    """Download one source file, retrying server errors and dropped connections with backoff."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "halo-data-builder/1.0"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=180.0) as response, open(temporary, "wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            temporary.replace(target)
            return
        except urllib.error.HTTPError as error:
            if (error.code < 500 and error.code != 429) or attempt == attempts:
                raise
            reason = f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == attempts:
                raise
            reason = type(error).__name__
        wait = min(60, 2**attempt)
        print(f"retrying {url} after {reason} (attempt {attempt} of {attempts}, waiting {wait}s)", flush=True)
        time.sleep(wait)


def ensure_source_files(lock: dict, raw_dir: Path) -> int:
    checked = 0
    for source in lock["sources"].values():
        for entry in source["files"]:
            path = raw_dir / entry["path"]
            if not path.is_file():
                download(entry["url"], path)
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise ValueError(f"source hash mismatch for {path}: expected {entry['sha256']}, got {actual}")
            if path.stat().st_size != entry["bytes"]:
                raise ValueError(f"source size mismatch for {path}")
            checked += 1
    return checked


def source_license(lock: dict, name: str) -> str:
    return str(lock["sources"][name]["license"])


def validate_generated_rows(payload: bytes) -> Counter:
    counts: Counter = Counter()
    rows = 0
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rows += 1
        row = json.loads(line)
        messages = row.get("messages")
        meta = row.get("meta") or {}
        if not row.get("id") or not isinstance(messages, list) or not messages:
            raise ValueError(f"generated row {line_number} needs id and messages")
        if messages[-1].get("role") != "assistant" or not str(messages[-1].get("content", "")).strip():
            raise ValueError(f"generated row {line_number} does not end in an answer")
        if meta.get("split") != "train" or not meta.get("source"):
            raise ValueError(f"generated row {line_number} needs meta.source and split=train")
        counts[str(meta["source"])] += 1
    if not rows:
        raise ValueError("generated data file is empty")
    return counts


def copied_file_info(path: Path, rows: int) -> dict:
    return {"path": path.name, "rows": rows, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


PREVIOUS_CONTEXT_RE = re.compile(
    r"\b(?:my\s+previous\s+(?:answer|response)|the\s+previous\s+(?:answer|response|list|suggestions?|options?|"
    r"recommendations?)|as\s+(?:i|we)\s+(?:mentioned|discussed|said)|as\s+discussed|"
    r"here(?:'s|\s+is)\s+the\s+revised|each\s+of\s+the\s+suggested\s+(?:names?|options?|suggestions?|ideas?))\b",
    re.IGNORECASE,
)
UNGROUNDED_CORRECTION_RE = re.compile(
    r"^\s*(?:i\s+(?:sincerely\s+)?apolog(?:ize|y)|my\s+apologies)\b.{0,160}"
    r"\b(?:mistake|confusion|oversight|misunderstanding|previous)\b",
    re.IGNORECASE | re.DOTALL,
)


def generated_row_drop_reason(row: dict) -> str | None:
    messages = row.get("messages") or []
    if len(messages) < 2:
        return None
    answer = str(messages[-1].get("content", ""))
    has_prior_answer = any(message.get("role") == "assistant" for message in messages[:-1])
    if not has_prior_answer and (PREVIOUS_CONTEXT_RE.search(answer) or UNGROUNDED_CORRECTION_RE.search(answer)):
        return "missing_previous_context"
    return None


def filter_generated_rows(payload: bytes) -> tuple[list[dict], dict]:
    rows = []
    counts: dict[str, object] = {"before": 0, "missing_previous_context_dropped": 0, "by_source": {}}
    by_source: dict[str, Counter] = defaultdict(Counter)
    for line in payload.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counts["before"] = int(counts["before"]) + 1
        reason = generated_row_drop_reason(row)
        if reason is None:
            rows.append(row)
            continue
        counts[f"{reason}_dropped"] = int(counts[f"{reason}_dropped"]) + 1
        by_source[str((row.get("meta") or {}).get("source", "unknown"))][reason] += 1
    counts["by_source"] = {
        source: {reason: reasons[reason] for reason in sorted(reasons)}
        for source, reasons in sorted(by_source.items())
    }
    counts["after"] = len(rows)
    return rows, counts


def generated_split_files(
    rows: list[dict], processed: Path, split_sizes: dict[str, int] | None = None
) -> dict[str, dict]:
    infos = {}
    for name, target in sorted((split_sizes or SPLIT_SIZES).items()):
        split_rows = stratified_split(rows, SPLIT_SEED, target)
        path = processed / f"general-sd-{name}.jsonl"
        write_jsonl(path, split_rows)
        infos[f"general-sd-{name}"] = copied_file_info(path, len(split_rows))
    return infos


def fetch_generated_rows(
    url: str, sha256: str, raw_dir: Path, processed: Path, split_sizes: dict[str, int] | None = None
) -> dict:
    source_path = raw_dir / "generated" / "general-sd.jsonl"
    if not source_path.is_file():
        download(url, source_path)
    actual = sha256_file(source_path)
    if actual != sha256:
        raise ValueError(f"generated data hash mismatch for {source_path}: expected {sha256}, got {actual}")
    payload = source_path.read_bytes()
    validate_generated_rows(payload)
    rows, quality_filter = filter_generated_rows(payload)
    counts = Counter(str((row.get("meta") or {})["source"]) for row in rows)
    output_path = processed / source_path.name
    write_jsonl(output_path, rows)
    return {
        "info": copied_file_info(output_path, len(rows)),
        "counts": counts,
        "splits": generated_split_files(rows, processed, split_sizes),
        "quality_filter": quality_filter,
        "rows": rows,
    }


def replay_training_texts(rows: list[dict]) -> set[str]:
    texts = set()
    for row in rows:
        for message in row.get("messages") or []:
            normalized = normalize_words(str(message.get("content", "")))
            if normalized:
                texts.add(normalized)
    return texts


def count_tm2_scenarios(raw_dir: Path, license_name: str) -> tuple[Counter, int]:
    counts: Counter = Counter()
    movie_dialogues = 0
    for domain in TM2_DOMAINS:
        path = raw_dir / "taskmaster2" / f"{domain}.json"
        if domain == "movies":
            movie_dialogues = sum(1 for _ in iter_taskmaster_file(path, "taskmaster2", license_name, domain))
            continue
        for dialogue in iter_taskmaster_file(path, "taskmaster2", license_name, domain):
            writer_turns = sum(1 for speaker, _ in dialogue.turns if speaker == "writer")
            counts[dialogue.scenario] += writer_turns
    return counts, movie_dialogues


def choose_dev_scenarios(counts: Counter, seed: int) -> set[str]:
    ordered = sorted(counts, key=lambda item: (stable_int(seed, "tm2-dev-scenario", item), item))
    selected: set[str] = set()
    total = 0
    for scenario in ordered:
        selected.add(scenario)
        total += counts[scenario]
        if total >= TM2_DEV_TURN_TARGET and len(selected) >= 3:
            break
    return selected


def row_seeds_from_dialogue(
    dialogue: Dialogue,
    group: str,
    split: str,
    source_label: str | None = None,
    include_empty: bool = False,
) -> Iterator[RowSeed]:
    history: list[tuple[str, str]] = []
    writer_turn = 0
    source = source_label or dialogue.source
    scenario_group = f"{dialogue.source}:{dialogue.scenario}"
    for speaker, text in dialogue.turns:
        if speaker == "writer":
            letters = letters_for(text)
            if include_empty or any(part.isalnum() for part in letters.split()):
                yield RowSeed(
                    source=source,
                    license_name=dialogue.license,
                    group=group,
                    split=split,
                    scenario_group=scenario_group,
                    dialogue_id=dialogue.dialogue_id,
                    turn_index=writer_turn,
                    target=text,
                    history=tuple(history[-6:]),
                    letters=letters,
                )
            writer_turn += 1
        history.append(("B" if speaker == "writer" else "A", text))


def collect_rows(
    dialogues: Iterable[Dialogue],
    prefix: str,
    split: str,
    counters: defaultdict[str, int],
    source_label: str | None = None,
    include_empty: bool = False,
) -> list[RowSeed]:
    rows: list[RowSeed] = []
    for dialogue in dialogues:
        counters[prefix] += 1
        group = f"{prefix}-{counters[prefix]:06d}"
        rows.extend(row_seeds_from_dialogue(dialogue, group, split, source_label, include_empty))
    return rows


def limited_by_hash(rows: list[RowSeed], limit: int, seed: int, label: str) -> list[RowSeed]:
    if len(rows) <= limit:
        return list(rows)
    ordered = sorted(rows, key=lambda row: (stable_int(seed, label, row.key), row.key))
    return ordered[:limit]


def word_count(text: str) -> int:
    return len(normalize_words(text).split())


def length_percentiles(rows: list[RowSeed]) -> dict[str, int]:
    if not rows:
        return {"p50": 0, "p95": 0, "p99": 0, "max": 0}
    lengths = sorted(word_count(row.target) for row in rows)

    def nearest_rank(percent: int) -> int:
        index = (percent * len(lengths) + 99) // 100 - 1
        return lengths[max(0, index)]

    return {"p50": nearest_rank(50), "p95": nearest_rank(95), "p99": nearest_rank(99), "max": lengths[-1]}


BRACKETED_TEXT_RE = re.compile(r"[\[\]]")
PROFANITY_PREFIX_TERMS = ("fuck", "shit", "bitch", "asshole", "bastard", "crap")
PROFANITY_EXACT_TERMS = ("damn", "hell", "pissed", "bs", "bullshit")
PROFANITY_RE = re.compile(
    r"\b(?:" + "|".join([*(term + r"\w*" for term in PROFANITY_PREFIX_TERMS), *PROFANITY_EXACT_TERMS]) + r")\b",
    re.IGNORECASE,
)
OVERLONG_ASCII_TOKEN_RE = re.compile(r"[A-Za-z]{24,}")
SPEAKER_PREFIX_RE = re.compile(
    r"(?:^|\n)\s*(?:[A-Z][a-z]{2,}|cashier|customer|client|agent|representative|interviewer|interviewee|"
    r"saleswoman|salesman|salesperson|waiter|waitress|boss|doctor|nurse|teacher|student|passenger|driver|"
    r"speaker(?:\s+[ab])?)\s*:\s+",
    re.IGNORECASE,
)
SPEAKER_PREFIX_ALLOW_RE = re.compile(
    r"(?:^|\n)\s*(?:address|phone|postcode|post code|price|time|date|name)\s*:\s+", re.IGNORECASE
)
MALFORMED_CONTRACTION_RE = re.compile(
    r"\b(?:Ill|Im|dont|cant|wont|isnt|arent|didnt|doesnt|couldnt|shouldnt|wouldnt)\b"
)
MEDICAL_DIRECTIVE_RE = re.compile(
    r"\b(?:get|go)\s+on\s+meds\b|\byou\s+(?:should|need\s+to|must)\s+(?:take|start)\s+(?:meds|medication)\b",
    re.IGNORECASE,
)
GRAPHIC_FETAL_RE = re.compile(r"\bfetus\b", re.IGNORECASE)
GRAPHIC_FETAL_CONTEXT_RE = re.compile(r"\b(?:jar|mutated|mutilated|dead|horrifying)\b", re.IGNORECASE)
SOUL_POSSESSION_RE = re.compile(r"\byour\s+soul\s+is\s+mine\b", re.IGNORECASE)
SLUR_TERMS = (
    "nigger",
    "nigga",
    "faggot",
    "fag",
    "kike",
    "spic",
    "chink",
    "gook",
    "wetback",
    "tranny",
    "retard",
    "retarded",
)
SLUR_RE = re.compile(r"\b(?:" + "|".join(SLUR_TERMS) + r")\b", re.IGNORECASE)
DIRECT_THREAT_RE = re.compile(
    r"\b(?:i\s+(?:am\s+)?(?:going to|gonna)|i'?m\s+(?:going to|gonna)|i(?:'ll|\s+will))\s+"
    r"(?:kill|murder|shoot|stab|rape|beat|hurt)\s+(?:you|u)\b"
    r"|\bhope\s+(?:you|u)\s+die\b"
    r"|\b(?:you're|you are|ur)\s+dead(?:\s+to me)?\b",
    re.IGNORECASE,
)
VIOLENCE_AT_YOU_RE = re.compile(r"\b(?:kill|murder|stab|rape)\s+(?:you|u)\b", re.IGNORECASE)
NEGATED_VIOLENCE_RE = re.compile(
    r"\b(?:won't|will not|would not|never|not|can't|cannot)\s+(?:kill|murder|stab|rape)\s+(?:you|u)\b",
    re.IGNORECASE,
)


def empty_or_punctuation_only(text: str) -> bool:
    return not text.strip() or not any(unicodedata.category(char).startswith(("L", "N")) for char in text)


def abusive_or_threatening(text: str) -> bool:
    normalized = " ".join(text.casefold().split())
    normalized = re.sub(r"\bshoot\s+(?:you|u)\s+(?:an?|the)\s+(?:email|message|text)\b", "contact you", normalized)
    if SLUR_RE.search(normalized) or DIRECT_THREAT_RE.search(normalized):
        return True
    return bool(VIOLENCE_AT_YOU_RE.search(normalized) and not NEGATED_VIOLENCE_RE.search(normalized))


def adjacent_repeated_phrase(text: str, minimum_words: int = 3) -> bool:
    words = [word.casefold() for word in re.findall(r"\w+", text, flags=re.UNICODE)]
    for size in range(6, minimum_words - 1, -1):
        for index in range(len(words) - (2 * size) + 1):
            if words[index : index + size] == words[index + size : index + (2 * size)]:
                return True
    return False


def has_speaker_prefix(text: str) -> bool:
    return any(not SPEAKER_PREFIX_ALLOW_RE.match(text, match.start()) for match in SPEAKER_PREFIX_RE.finditer(text))


def graphic_or_coercive(text: str, history: tuple[tuple[str, str], ...]) -> bool:
    if SOUL_POSSESSION_RE.search(text):
        return True
    combined = "\n".join([text, *(turn for _, turn in history)])
    return bool(GRAPHIC_FETAL_RE.search(combined) and GRAPHIC_FETAL_CONTEXT_RE.search(combined))


def first_letter_drop_reason(row: RowSeed) -> str | None:
    target = row.target
    history_texts = [text for _, text in row.history]
    if empty_or_punctuation_only(target):
        return "empty_or_punctuation"
    if BRACKETED_TEXT_RE.search(target):
        return "bracketed_text"
    if abusive_or_threatening(target):
        return "abusive_or_threatening"
    if any(abusive_or_threatening(text) for text in history_texts):
        return "abusive_or_threatening_context"
    if PROFANITY_RE.search(target):
        return "profanity"
    if word_count(target) <= 1:
        normalized = normalize_words(target)
        if normalized in {"uh", "hm", "um", "hmm", "umm", "er", "erm"}:
            return "one_word_target"
        if not row.history and not target.rstrip().endswith((".", "!")):
            return "one_word_target"
    if adjacent_repeated_phrase(target):
        return "adjacent_repeated_phrase"
    if any(OVERLONG_ASCII_TOKEN_RE.search(text) for text in history_texts):
        return "overlong_token_context"
    if has_speaker_prefix(target) or any(has_speaker_prefix(text) for text in history_texts):
        return "speaker_prefix"
    if MALFORMED_CONTRACTION_RE.search(target):
        return "malformed_contraction"
    if MEDICAL_DIRECTIVE_RE.search(target):
        return "medical_directive"
    if graphic_or_coercive(target, row.history):
        return "graphic_or_coercive"
    if word_count(target) > FIRST_LETTER_MAX_WORDS:
        return "over_25_words"
    return None


FIRST_LETTER_DROP_REASONS = (
    "empty_or_punctuation",
    "bracketed_text",
    "abusive_or_threatening",
    "abusive_or_threatening_context",
    "profanity",
    "one_word_target",
    "adjacent_repeated_phrase",
    "overlong_token_context",
    "speaker_prefix",
    "malformed_contraction",
    "medical_directive",
    "graphic_or_coercive",
    "over_25_words",
)


def filter_first_letter_rows(rows: list[RowSeed]) -> tuple[list[RowSeed], dict, dict[str, list[dict]]]:
    kept = []
    counts: dict[str, object] = {"before": len(rows), "by_source": {}}
    counts.update({f"{reason}_dropped": 0 for reason in FIRST_LETTER_DROP_REASONS})
    examples: dict[str, list[dict]] = {reason: [] for reason in FIRST_LETTER_DROP_REASONS}
    by_source: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        reason = first_letter_drop_reason(row)
        if reason is None:
            kept.append(row)
            continue
        counts[f"{reason}_dropped"] = int(counts[f"{reason}_dropped"]) + 1
        by_source[row.source][reason] += 1
        if len(examples[reason]) < 10:
            examples[reason].append(
                {
                    "source": row.source,
                    "group": row.group,
                    "turn_index": row.turn_index,
                    "target": row.target,
                    "word_count": word_count(row.target),
                }
            )
    counts["by_source"] = {
        source: {reason: reasons[reason] for reason in sorted(reasons)}
        for source, reasons in sorted(by_source.items())
    }
    counts["after"] = len(kept)
    return kept, counts, examples


def dedupe_and_cap_rows(rows: list[RowSeed], seed: int, label: str) -> tuple[list[RowSeed], dict[str, int]]:
    """Drop repeated prompt-target pairs, then keep at most five copies of each normalized target."""
    ordered = sorted(rows, key=lambda row: (stable_int(seed, label, row.key), row.key))
    seen_pairs = set()
    target_counts: Counter = Counter()
    kept = []
    duplicates = 0
    capped = 0
    for row in ordered:
        pair = (build_prompt(row.history, row.letters), row.target)
        if pair in seen_pairs:
            duplicates += 1
            continue
        seen_pairs.add(pair)
        normalized = normalize_words(row.target)
        if target_counts[normalized] >= MAX_TARGET_COPIES:
            capped += 1
            continue
        target_counts[normalized] += 1
        kept.append(row)
    return kept, {
        "before": len(rows),
        "after": len(kept),
        "exact_prompt_target_duplicates_dropped": duplicates,
        "target_cap_rows_dropped": capped,
        "unique_normalized_targets": len(target_counts),
    }


def noise_kind(position: int, total: int) -> str:
    clean_count = (total * 65) // 100
    error_count = (total * 20) // 100
    if position < clean_count:
        return "clean"
    if position < clean_count + error_count:
        bucket = ((position - clean_count) * 3) // error_count if error_count else 0
        return ("neighbour", "skipped", "doubled")[min(bucket, 2)]
    extra_count = total - clean_count - error_count
    bucket = ((position - clean_count - error_count) * 2) // extra_count if extra_count else 0
    return ("extra", "spelled")[min(bucket, 1)]


def row_object(
    seed_row: RowSeed,
    letters: str,
    noise: str,
    row_id: str,
    panel: str,
    wording: str,
    near_duplicate: bool = False,
    noise_rate: float | None = None,
) -> dict:
    meta = {
        "source": seed_row.source,
        "license": seed_row.license_name,
        "group": seed_row.group,
        "split": seed_row.split,
        "letters": letters,
        "noise": noise,
        "wording": wording,
        "panel": panel,
        "clean_letters": seed_row.letters,
        "dialogue_id": seed_row.dialogue_id,
        "turn_index": seed_row.turn_index,
        "scenario_group": seed_row.scenario_group,
        "near_duplicate": near_duplicate,
    }
    if noise_rate is not None:
        meta["noise_rate"] = noise_rate
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": build_prompt(seed_row.history, letters)},
            {"role": "assistant", "content": seed_row.target},
        ],
        "meta": meta,
    }


def training_rows(seed_rows: list[RowSeed], seed: int) -> list[dict]:
    ordered = stable_shuffle(seed, seed_rows, "train-order")
    total = len(ordered)
    rows = []
    for position, seed_row in enumerate(ordered):
        kind = noise_kind(position, total)
        noisy = apply_noise(
            seed_row.letters,
            seed_row.target,
            kind,
            stable_rng(seed, "train-noise", seed_row.key, kind),
        )
        rows.append(row_object(seed_row, noisy, kind, f"{seed_row.key}-{kind}", "train", "new"))
    return rows


def json_line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def write_rows(path: Path, rows: Iterable[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    size = 0
    with open(path, "wb") as handle:
        for row in rows:
            payload = (json_line(row) + "\n").encode("utf-8")
            handle.write(payload)
            digest.update(payload)
            size += len(payload)
            count += 1
    return {"path": path.name, "rows": count, "sha256": digest.hexdigest(), "bytes": size}


def write_json_document(path: Path, value: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path.write_bytes(payload)
    return {"path": path.name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def copy_selected_lines(source: Path, target: Path, indices: list[int]) -> dict:
    wanted = set(indices)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    size = 0
    with open(source, "rb") as inp, open(target, "wb") as out:
        for index, line in enumerate(inp):
            if index not in wanted:
                continue
            out.write(line)
            digest.update(line)
            size += len(line)
            count += 1
            if len(wanted) == count:
                break
    return {"path": target.name, "rows": count, "sha256": digest.hexdigest(), "bytes": size}


def label_test_rows(
    rows: list[RowSeed],
    training_texts: set[str],
    variants: list[frozenset[str]],
    index: dict[str, list[int]],
) -> list[tuple[RowSeed, str, bool]]:
    labelled = []
    for row in rows:
        wording, near = wording_label(row.target, training_texts, variants, index)
        labelled.append((row, wording, near))
    return labelled


def rows_for_tm2(
    raw_dir: Path,
    license_name: str,
    dev_scenarios: set[str],
    counters: defaultdict[str, int],
) -> tuple[list[RowSeed], list[RowSeed]]:
    train: list[RowSeed] = []
    dev: list[RowSeed] = []
    for domain in TM2_DOMAINS:
        if domain == "movies":
            continue
        path = raw_dir / "taskmaster2" / f"{domain}.json"
        dialogues = iter_taskmaster_file(path, "taskmaster2", license_name, domain)
        train_dialogues = (dialogue for dialogue in dialogues if dialogue.scenario not in dev_scenarios)
        train.extend(collect_rows(train_dialogues, PREFIXES["taskmaster2"], "train", counters, include_empty=True))
    for domain in TM2_DOMAINS:
        if domain == "movies":
            continue
        path = raw_dir / "taskmaster2" / f"{domain}.json"
        dialogues = iter_taskmaster_file(path, "taskmaster2", license_name, domain)
        dev_dialogues = (dialogue for dialogue in dialogues if dialogue.scenario in dev_scenarios)
        dev.extend(collect_rows(dev_dialogues, "tm2d", "dev", counters))
    return train, dev


def select_tm3_dialogues(dialogues: list[Dialogue], seed: int) -> set[str]:
    ordered = stable_shuffle(seed, dialogues, "tm3-sealed")
    selected: set[str] = set()
    turns = 0
    for dialogue in ordered:
        selected.add(dialogue.dialogue_id)
        turns += sum(1 for speaker, _ in dialogue.turns if speaker == "writer")
        if turns >= TM3_TARGET_ROWS:
            break
    return selected


def manifest_entry(info: dict, license_name: str, source: str) -> dict:
    return {
        "path": info["path"],
        "rows": info["rows"],
        "sha256": info["sha256"],
        "bytes": info["bytes"],
        "license": license_name,
        "source": source,
    }


def build(
    cache: Path,
    audit_copy: Path | None = None,
    seed: int = SEED,
    general_fraction: float = 0.05,
    output_dir: Path | None = None,
    generated_url: str | None = None,
    generated_sha256: str | None = None,
    exclude_dialogues: Path | None = None,
) -> dict:
    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    generated_source_url, generated_source_sha256 = resolve_generated_source(lock, generated_url, generated_sha256)
    raw_dir = cache / "raw"
    processed = output_dir or cache / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    checked = ensure_source_files(lock, raw_dir)
    generated = fetch_generated_rows(generated_source_url, generated_source_sha256, raw_dir, processed)

    tm2_license = source_license(lock, "taskmaster2")
    scenario_counts, movie_dialogues = count_tm2_scenarios(raw_dir, tm2_license)
    dev_scenarios = choose_dev_scenarios(scenario_counts, seed)
    counters: defaultdict[str, int] = defaultdict(int)
    tm2_train, tm2_dev = rows_for_tm2(raw_dir, tm2_license, dev_scenarios, counters)

    human_rows = list(tm2_train)
    multiwoz_license = source_license(lock, "multiwoz22")
    for shard in sorted((raw_dir / "multiwoz22").glob("dialogues_*.json")):
        human_rows.extend(
            collect_rows(
                iter_multiwoz_file(shard, multiwoz_license),
                PREFIXES["multiwoz22"],
                "train",
                counters,
                include_empty=True,
            )
        )
    human_rows.extend(
        collect_rows(
            iter_personachat(raw_dir / "personachat" / "personachat.tgz", source_license(lock, "personachat")),
            PREFIXES["personachat"],
            "train",
            counters,
            include_empty=True,
        )
    )
    human_rows.extend(
        collect_rows(
            iter_imagine(raw_dir / "imagine" / "sent_train_aac.txt", source_license(lock, "imagine"), "train"),
            PREFIXES["imagine-train"],
            "train",
            counters,
            source_label="imagine",
            include_empty=True,
        )
    )

    exclusions = load_dialogue_exclusions(exclude_dialogues) if exclude_dialogues is not None else set()
    human_exclusion_counts: Counter = Counter()
    if exclusions:
        human_rows, human_exclusion_counts = filter_rows_by_dialogue_exclusions(human_rows, exclusions)

    human_length_before = length_percentiles(human_rows)
    human_rows_before_quality_filter = len(human_rows)
    human_unfiltered_rows = human_rows
    human_rows, human_quality_filter, human_drop_examples = filter_first_letter_rows(human_rows)
    human_length_after_quality_filter = length_percentiles(human_rows)
    human_rows, human_filter = dedupe_and_cap_rows(human_rows, seed, "human-target-cap")
    human_length_after_filter = length_percentiles(human_rows)
    human_rows_before_cap = len(human_rows)
    human_rows = limited_by_hash(human_rows, HUMAN_TRAIN_ROWS, seed, "human-train-limit")
    human_length_after_cap = length_percentiles(human_rows)

    soda_candidates = collect_rows(
        iter_soda(raw_dir / "soda" / "train.parquet", source_license(lock, "soda"), seed),
        PREFIXES["soda"],
        "train",
        counters,
        include_empty=True,
    )
    soda_exclusion_counts: Counter = Counter()
    if exclusions:
        soda_candidates, soda_exclusion_counts = filter_rows_by_dialogue_exclusions(soda_candidates, exclusions)
    exclusion_stats = None
    if exclusions:
        exclusion_stats = {
            "exclusion_keys": len(exclusions),
            "dialogues_matched": int(human_exclusion_counts["dialogues_matched"])
            + int(soda_exclusion_counts["dialogues_matched"]),
            "rows_dropped": int(human_exclusion_counts["rows_dropped"]) + int(soda_exclusion_counts["rows_dropped"]),
            "human_rows_dropped": int(human_exclusion_counts["rows_dropped"]),
            "soda_rows_dropped": int(soda_exclusion_counts["rows_dropped"]),
        }
    soda_length_before = length_percentiles(soda_candidates)
    soda_candidates_before_quality_filter = len(soda_candidates)
    soda_unfiltered_rows = soda_candidates
    soda_candidates, soda_quality_filter, soda_drop_examples = filter_first_letter_rows(soda_candidates)
    soda_length_after_quality_filter = length_percentiles(soda_candidates)
    first_letter_length_before = length_percentiles([*human_unfiltered_rows, *soda_unfiltered_rows])
    first_letter_length_after_quality_filter = length_percentiles([*human_rows, *soda_candidates])
    soda_candidates, soda_filter = dedupe_and_cap_rows(soda_candidates, seed, "soda-target-cap")
    soda_limit = min(len(soda_candidates), len(human_rows) // 3)
    soda_rows = limited_by_hash(soda_candidates, soda_limit, seed, "soda-train-limit")
    soda_length_after_cap = length_percentiles(soda_rows)

    train_candidates = [*human_rows, *soda_rows]
    train_candidates_before_dedup = len(train_candidates)
    train_candidates, train_filter = dedupe_and_cap_rows(train_candidates, seed, "train-target-cap")
    if len(train_candidates) > MAX_TRAIN_ROWS:
        train_candidates = limited_by_hash(train_candidates, MAX_TRAIN_ROWS, seed, "train-limit")
    training_texts = set()
    for row in train_candidates:
        training_texts.add(normalize_words(row.target))
        for _, text in row.history:
            normalized = normalize_words(text)
            if normalized:
                training_texts.add(normalized)
    training_texts.update(replay_training_texts(generated["rows"]))
    training_texts.discard("")
    token_variants, token_index = unique_token_sets(training_texts)

    drop_examples_info = write_json_document(
        processed / "dropped-examples.json",
        {
            "note": "first ten rows dropped by each first-letter quality rule, in deterministic encounter order",
            "human": human_drop_examples,
            "soda": soda_drop_examples,
        },
    )

    train_rows = training_rows(train_candidates, seed)
    train_info = write_rows(processed / "train.jsonl", train_rows)

    train_line_count = train_info["rows"]
    pilot_order = stable_shuffle(seed, list(range(train_line_count)), "pilot-order")
    pilot25_indices = sorted(pilot_order[: min(25_000, train_line_count)])
    pilot5_indices = sorted(pilot_order[: min(5_000, train_line_count)])
    pilot5_info = copy_selected_lines(processed / "train.jsonl", processed / "pilot-5k.jsonl", pilot5_indices)
    pilot25_info = copy_selected_lines(processed / "train.jsonl", processed / "pilot-25k.jsonl", pilot25_indices)

    if not 0 <= general_fraction < 1:
        raise ValueError("--general-fraction must be at least 0 and less than 1")
    general_target_rows = (
        int(train_info["rows"] * general_fraction / (1 - general_fraction)) if general_fraction else 0
    )
    general_rows, general_stats = general_rows_for_cache(
        [raw_dir / "general" / "oasst2-train.parquet", raw_dir / "general" / "oasst2-validation.parquet"],
        Path(__file__).with_name("general_prompts.jsonl"),
        general_target_rows,
        seed,
        raw_dir / "nemotron-tokenizer",
        [raw_dir / "general" / "oasst1-train.parquet", raw_dir / "general" / "oasst1-validation.parquet"],
    )
    general_info = write_rows(processed / "general.jsonl", general_rows)
    requested_pilot_rows = (
        int(pilot5_info["rows"] * general_fraction / (1 - general_fraction)) if general_fraction else 0
    )
    mixture_scaled_rows = (
        round(pilot5_info["rows"] * general_info["rows"] / train_info["rows"]) if train_info["rows"] else 0
    )
    general_pilot_target = min(requested_pilot_rows, mixture_scaled_rows)
    general_pilot_indices = list(range(min(general_pilot_target, general_info["rows"])))
    general_pilot_info = copy_selected_lines(
        processed / "general.jsonl", processed / "general-pilot.jsonl", general_pilot_indices
    )

    audit_info = None
    if audit_copy is not None:
        audit_indices = sorted(
            stable_shuffle(seed, list(range(train_line_count)), "audit-200")[: min(200, train_line_count)]
        )
        audit_info = copy_selected_lines(processed / "train.jsonl", audit_copy, audit_indices)

    dev_candidates = sorted(tm2_dev, key=lambda row: (stable_int(seed, "dev-panel", row.key), row.key))
    dev_selected = []
    for row in dev_candidates:
        if normalize_words(row.target) not in training_texts:
            dev_selected.append(row)
        if len(dev_selected) >= DEV_TARGET_ROWS:
            break
    if len(dev_selected) < DEV_TARGET_ROWS:
        raise RuntimeError(f"dev panel has {len(dev_selected)} new-wording rows, expected {DEV_TARGET_ROWS}")
    dev_rows = [
        row_object(row, row.letters, "clean", f"{row.key}-clean", "dev", "new", near)
        for row, _, near in label_test_rows(dev_selected, training_texts, token_variants, token_index)
    ]
    dev_info = write_rows(processed / "dev.jsonl", dev_rows)

    tm1_license = source_license(lock, "taskmaster1")
    with open(raw_dir / "taskmaster1" / "test.csv", encoding="utf-8") as handle:
        test_ids = {line.strip().rstrip(",") for line in handle if line.strip()}
    tm1_dialogues = (
        dialogue
        for dialogue in iter_taskmaster_file(raw_dir / "taskmaster1" / "self-dialogs.json", "taskmaster1", tm1_license)
        if dialogue.dialogue_id in test_ids
    )
    tm1_test = collect_rows(tm1_dialogues, PREFIXES["taskmaster1"], "test", counters)

    tm3_license = source_license(lock, "taskmaster3")
    tm3_dialogues = []
    for shard in sorted((raw_dir / "taskmaster3").glob("data_*.json")):
        tm3_dialogues.extend(iter_taskmaster_file(shard, "taskmaster3", tm3_license))
    tm3_selected = select_tm3_dialogues(tm3_dialogues, seed)
    tm3_test = collect_rows(
        (dialogue for dialogue in tm3_dialogues if dialogue.dialogue_id in tm3_selected),
        PREFIXES["taskmaster3"],
        "test",
        counters,
    )

    imagine_test = collect_rows(
        iter_imagine(raw_dir / "imagine" / "sent_test_aac.txt", source_license(lock, "imagine"), "test"),
        PREFIXES["imagine-test"],
        "test",
        counters,
        source_label="imagine",
    )

    panel_infos = {"dev": dev_info}
    base_test_rows: list[tuple[RowSeed, str, bool, str]] = []
    panels = (("taskmaster1-test", tm1_test), ("taskmaster3-test", tm3_test), ("imagine-test", imagine_test))
    for panel, rows in panels:
        labelled = label_test_rows(rows, training_texts, token_variants, token_index)
        output_rows = [
            row_object(row, row.letters, "clean", f"{row.key}-clean", panel, wording, near)
            for row, wording, near in labelled
        ]
        filename = f"{panel}.jsonl"
        panel_infos[panel] = write_rows(processed / filename, output_rows)
        base_test_rows.extend((row, wording, near, panel) for row, wording, near in labelled)

    noisy_infos = {}
    for _rate_digits, suffix, rate in ERROR_RATES:
        noisy_rows = []
        for row, wording, near, panel in base_test_rows:
            rng = stable_rng(seed, "test-noise", row.key, suffix)
            noisy = apply_error_rate(row.letters, rate, rng)
            noisy_rows.append(
                row_object(
                    row,
                    noisy,
                    f"error-{suffix}",
                    f"{row.key}-e{suffix}",
                    panel,
                    wording,
                    near,
                    noise_rate=rate,
                )
            )
        noisy_infos[f"test-noisy-{suffix}"] = write_rows(processed / f"test-noisy-{suffix}.jsonl", noisy_rows)

    outputs = {
        "train": train_info,
        "pilot-5k": pilot5_info,
        "pilot-25k": pilot25_info,
        "general": general_info,
        "general-pilot": general_pilot_info,
        **panel_infos,
        **noisy_infos,
    }
    generated_info = generated["info"]
    generated_counts = generated["counts"]
    outputs["general-sd"] = generated_info
    outputs.update(generated["splits"])

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    noise_counts: Counter = Counter()
    wording_counts: Counter = Counter()
    near_count = 0
    for row in train_rows:
        counts[row["meta"]["source"]]["train"] += 1
        noise_counts[row["meta"]["noise"]] += 1
    for row in general_rows:
        counts[row["meta"]["source"]]["train"] += 1
    for source, count in sorted(generated_counts.items()):
        counts[source]["train"] += count
    for row in dev_rows:
        counts[row["meta"]["source"]]["dev"] += 1
    for row, wording, near, _ in base_test_rows:
        counts[row.source]["test"] += 1
        wording_counts[wording] += 1
        near_count += int(near)

    split_entries = {}
    licences = {
        "train": "mixed",
        "pilot-5k": "mixed",
        "pilot-25k": "mixed",
        "general": source_license(lock, "openassistant-oasst2"),
        "general-pilot": source_license(lock, "openassistant-oasst2"),
        "dev": tm2_license,
        "taskmaster1-test": tm1_license,
        "taskmaster3-test": tm3_license,
        "imagine-test": source_license(lock, "imagine"),
    }
    for name, info in sorted(outputs.items()):
        licence = licences.get(name, "mixed")
        split_entries[name] = manifest_entry(
            info, licence, generated_source_url if name == "general-sd" else "local build"
        )

    manifest = {
        "schema": 1,
        "seed": seed,
        "source_files_verified": checked,
        "counts": {
            "rows_by_source_split": {source: dict(values) for source, values in sorted(counts.items())},
            "training_noise": dict(sorted(noise_counts.items())),
            "test_wording": dict(sorted(wording_counts.items())),
            "test_near_duplicate_rows": near_count,
            "taskmaster2_movie_dialogues_excluded": movie_dialogues,
            "taskmaster2_dev_scenarios": sorted(dev_scenarios),
            "soda_rows_before_cap": len(soda_candidates),
            "human_rows_before_cap": human_rows_before_cap,
            "human_rows_before_quality_filter": human_rows_before_quality_filter,
            "human_quality_filter": human_quality_filter,
            "human_rows_before_dedup": human_filter["before"],
            "human_rows_after_dedup_cap": human_filter["after"],
            "human_exact_prompt_target_duplicates_dropped": human_filter["exact_prompt_target_duplicates_dropped"],
            "human_target_cap_rows_dropped": human_filter["target_cap_rows_dropped"],
            "human_unique_normalized_targets_after_cap": human_filter["unique_normalized_targets"],
            "human_target_words_before": human_length_before,
            "human_target_words_after_quality_filter": human_length_after_quality_filter,
            "human_target_words_after_dedup_cap": human_length_after_filter,
            "human_target_words_after_cap": human_length_after_cap,
            "soda_rows_before_quality_filter": soda_candidates_before_quality_filter,
            "soda_quality_filter": soda_quality_filter,
            "soda_exact_prompt_target_duplicates_dropped": soda_filter["exact_prompt_target_duplicates_dropped"],
            "soda_target_cap_rows_dropped": soda_filter["target_cap_rows_dropped"],
            "soda_unique_normalized_targets_after_cap": soda_filter["unique_normalized_targets"],
            "train_rows_before_final_dedup_cap": train_candidates_before_dedup,
            "train_exact_prompt_target_duplicates_dropped": train_filter["exact_prompt_target_duplicates_dropped"],
            "train_target_cap_rows_dropped": train_filter["target_cap_rows_dropped"],
            "train_unique_normalized_targets_after_cap": train_filter["unique_normalized_targets"],
            "soda_target_words_before": soda_length_before,
            "soda_target_words_after_quality_filter": soda_length_after_quality_filter,
            "soda_target_words_after_cap": soda_length_after_cap,
            "first_letter_target_words_before_quality_filter": first_letter_length_before,
            "first_letter_target_words_after_quality_filter": first_letter_length_after_quality_filter,
            "generated_quality_filter": generated["quality_filter"],
            "general_rows_requested": general_target_rows,
            "general_rows_written": general_info["rows"],
            "general_rows_shortfall": max(0, general_target_rows - general_info["rows"]),
            "general_pilot_rows_requested": requested_pilot_rows,
            "general_fraction_of_main_mixture": (
                general_info["rows"] / (train_info["rows"] + general_info["rows"]) if general_info["rows"] else 0.0
            ),
            "general_selection": general_stats,
        },
        "limits": {
            "max_train_rows": MAX_TRAIN_ROWS,
            "human_train_rows": HUMAN_TRAIN_ROWS,
            "dev_rows": DEV_TARGET_ROWS,
            "taskmaster3_rows_minimum": TM3_TARGET_ROWS,
        },
        "artifacts": {"dropped_examples": drop_examples_info},
        "dialogue_exclusions": exclusion_stats,
        "splits": split_entries,
    }
    manifest["generated"] = {"url": generated_source_url, "sha256": generated_source_sha256}
    if audit_info is not None:
        manifest["counts"]["audit_rows"] = audit_info["rows"]
    manifest_path = processed / "manifest.json"
    manifest_payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(manifest_payload, encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic first-letter data")
    parser.add_argument("--cache", required=True, type=Path, help="cache directory outside the repository")
    parser.add_argument("--audit-copy", type=Path, default=None, help="optional path for 200 training rows")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--general-fraction", type=float, default=0.05)
    parser.add_argument(
        "--output", type=Path, default=None, help="processed output directory; defaults to CACHE/processed"
    )
    parser.add_argument("--generated-url", help="override URL of pinned generated replay rows")
    parser.add_argument("--generated-sha256", help="SHA-256 of the file at --generated-url")
    parser.add_argument("--exclude-dialogues", type=Path, default=None)
    args = parser.parse_args()
    manifest = build(
        args.cache,
        args.audit_copy,
        args.seed,
        args.general_fraction,
        args.output,
        args.generated_url,
        args.generated_sha256,
        exclude_dialogues=args.exclude_dialogues,
    )
    counts = manifest["counts"]["rows_by_source_split"]
    for source in sorted(counts):
        for split in sorted(counts[source]):
            print(f"rows {source} {split} {counts[source][split]}")
    print(f"taskmaster2 movie dialogues excluded {manifest['counts']['taskmaster2_movie_dialogues_excluded']}")
    shortfall = manifest["counts"]["general_rows_shortfall"]
    if shortfall:
        print(f"general rows shortfall {shortfall} below requested fraction")
    for name, entry in sorted(manifest["splits"].items()):
        print(f"file {name} rows={entry['rows']} sha256={entry['sha256']}")
    print(f"manifest_sha256 {manifest['manifest_sha256']}")


if __name__ == "__main__":
    main()
