"""Builders for the evaluation panels that follow the published protocol."""

import csv
import hashlib
import io
import json
import os
import re
import shutil
import urllib.request
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from ._compat import build_prompt, letters_for, replace_prompt_letters
from .jsonl import read_jsonl, sha256_file, write_jsonl
from .text_units import normalize_words

_FIRST_SENTENCE_END = re.compile(r"[.!?](?:[\"'”’)\]]+)?\s+")
TM1_USER2_RULE = "writer-turn-1-first-sentence-abbreviation-lte-10-characters"
TM1_CAI_RULE = "utterance-1-first-sentence-abbreviation-lte-10-characters"
TURK_RULE = "turn2-first-sentence-abbreviation-lte-10-characters"
TM1_PAPER_RULE = TM1_USER2_RULE
TURK_CORRECTED_URL = "https://zenodo.org/api/records/23565608/files/turk.zip/content"
TURK_CORRECTED_SHA256 = "c260b5fa367ce6bc56eec5b5e3070abdae21fb74dabf9be17920026c5c3571be"
TURK_CORRECTED_MEMBER = "turk/en/turk_test.json"
TURK_CORRECTED_LICENSE = "CC-BY-4.0"


def first_sentence(text: str) -> str:
    match = _FIRST_SENTENCE_END.search(text)
    if match is None:
        return text.strip()
    return text[: match.end()].strip()


def abbreviation_length(letters: str) -> int:
    return len(letters.replace(" ", ""))


def abbreviation_length_bins(rows: list[dict[str, Any]]) -> dict[str, int]:
    bins = {"1-2": 0, "3-4": 0, "5-6": 0, "7-8": 0, "9-10": 0}
    for row in rows:
        length = abbreviation_length(str((row.get("meta") or {}).get("letters", "")))
        if length <= 2:
            key = "1-2"
        elif length <= 4:
            key = "3-4"
        elif length <= 6:
            key = "5-6"
        elif length <= 8:
            key = "7-8"
        else:
            key = "9-10"
        bins[key] += 1
    return bins


def tm1_user2_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select second writer turns and trim multi-sentence targets to their first sentence."""
    output = []
    for row in rows:
        meta = dict(row.get("meta") or {})
        if int(meta.get("turn_index", -1)) != 1:
            continue
        messages = row.get("messages") or []
        target = first_sentence(str(messages[-1].get("content", "")))
        letters = letters_for(target)
        if not target or abbreviation_length(letters) > 10:
            continue
        prompt = replace_prompt_letters(str(messages[0].get("content", "")), letters)
        row_id = str(row.get("id", "row"))
        if row_id.endswith("-clean"):
            row_id = row_id[: -len("-clean")] + "-user2-clean"
        else:
            row_id += "-user2"
        meta.update(
            {
                "letters": letters,
                "clean_letters": letters,
                "full_turn_letters": str(meta.get("letters", "")),
                "panel": "tm1-user2",
                "paper_rule": TM1_USER2_RULE,
                "source_row_id": str(row.get("id", "")),
            }
        )
        output.append(
            {
                "id": row_id,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target},
                ],
                "meta": meta,
            }
        )
    return output


def tm1_paper_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    warnings.warn("tm1-paper is deprecated; use tm1-user2", DeprecationWarning, stacklevel=2)
    return tm1_user2_rows(rows)


def training_texts_from_jsonl(path: Path) -> set[str]:
    """Collect normalized target and history text from a training JSONL file."""
    texts: set[str] = set()
    for row in read_jsonl(path):
        messages = row.get("messages") or []
        if len(messages) < 2:
            continue
        target = normalize_words(str(messages[-1].get("content", "")))
        if target:
            texts.add(target)
        prompt = str(messages[0].get("content", ""))
        lines = prompt.splitlines()
        if not lines or lines[0] != "Conversation so far:":
            continue
        for line in lines[1:]:
            if not line:
                break
            if len(line) > 3 and line[0] in {"A", "B"} and line[1:3] == ": ":
                text = normalize_words(line[3:])
                if text:
                    texts.add(text)
    texts.discard("")
    return texts


def unique_token_sets(texts: set[str]) -> tuple[list[frozenset[str]], dict[str, list[int]]]:
    variants: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for text in sorted(texts):
        tokens = frozenset(text.split())
        if tokens and tokens not in seen:
            seen.add(tokens)
            variants.append(tokens)
    index: dict[str, list[int]] = defaultdict(list)
    for row_id, tokens in enumerate(variants):
        for token in tokens:
            index[token].append(row_id)
    return variants, dict(index)


def wording_label(
    text: str,
    training_texts: set[str],
    variants: list[frozenset[str]],
    index: dict[str, list[int]],
) -> tuple[str, bool]:
    normalized = normalize_words(text)
    exact = normalized in training_texts
    tokens = frozenset(normalized.split())
    near = exact
    if tokens and not near:
        size = len(tokens)
        shortest = (4 * size + 4) // 5
        longest = (5 * size) // 4
        minimum_overlap = (4 * (size + shortest) + 8) // 9
        missing_limit = size - minimum_overlap
        frequencies = {token: len(index.get(token, ())) for token in tokens}
        absent = sum(1 for token in tokens if frequencies[token] == 0)
        candidates: set[int] = set()
        if absent <= missing_limit:
            probe_count = missing_limit - absent + 1
            present = sorted(
                (token for token in tokens if frequencies[token]),
                key=lambda token: (frequencies[token], token),
            )
            for token in present[:probe_count]:
                candidates.update(index[token])
        for candidate in candidates:
            other = variants[candidate]
            other_size = len(other)
            if other_size < shortest or other_size > longest:
                continue
            overlap = len(tokens & other)
            union = size + other_size - overlap
            if union and 5 * overlap >= 4 * union:
                near = True
                break
    return ("repeated" if exact else "new"), near


def wording_index(training_texts: set[str]) -> tuple[list[frozenset[str]], dict[str, list[int]]]:
    return unique_token_sets(training_texts)


def tm1_cai_rows(
    dialogues: list[dict[str, Any]],
    test_ids: set[str],
    training_texts: set[str],
) -> list[dict[str, Any]]:
    """Build the paper's second-utterance Taskmaster-1 evaluation slice."""
    variants, index = wording_index(training_texts)
    output = []
    test_index = 0
    for dialogue in dialogues:
        dialogue_id = str(dialogue.get("conversation_id", ""))
        if dialogue_id not in test_ids:
            continue
        test_index += 1
        utterances = [
            (str(turn.get("speaker", "")).upper(), " ".join(str(turn.get("text", "")).split()))
            for turn in dialogue.get("utterances", [])
            if str(turn.get("text", "")).strip()
        ]
        if len(utterances) < 2:
            continue
        context = utterances[0][1]
        target = first_sentence(utterances[1][1])
        letters = letters_for(target)
        if not context or not target or abbreviation_length(letters) > 10:
            continue
        wording, near_duplicate = wording_label(target, training_texts, variants, index)
        group = f"tm1-cai-{test_index:06d}"
        output.append(
            {
                "id": f"{group}-t01-clean",
                "messages": [
                    {"role": "user", "content": build_prompt([("A", context)], letters)},
                    {"role": "assistant", "content": target},
                ],
                "meta": {
                    "source": "taskmaster1",
                    "license": "CC-BY-4.0",
                    "group": group,
                    "split": "test",
                    "letters": letters,
                    "noise": "clean",
                    "wording": wording,
                    "panel": "tm1-cai",
                    "clean_letters": letters,
                    "dialogue_id": dialogue_id,
                    "turn_index": 1,
                    "speaker": utterances[1][0],
                    "scenario_group": f"taskmaster1:{dialogue.get('instruction_id', '')}",
                    "near_duplicate": near_duplicate,
                    "paper_rule": TM1_CAI_RULE,
                },
            }
        )
    return output


def tm1_cai_rows_from_files(
    self_dialogs_path: Path, test_csv_path: Path, training_texts: set[str]
) -> list[dict[str, Any]]:
    dialogues = json.loads(self_dialogs_path.read_text(encoding="utf-8"))
    with open(test_csv_path, encoding="utf-8", newline="") as handle:
        test_ids = {row[0].strip().rstrip(",") for row in csv.reader(handle) if row}
    return tm1_cai_rows(dialogues, test_ids, training_texts)


def turk_dialogue_rows(tsv_text: str, license_name: str) -> list[dict[str, Any]]:
    """Convert the original Turk Dialogues test rows to the paper's turn-two evaluation form."""
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    required = {"set", "id", *(f"turn{index}" for index in range(1, 7))}
    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise ValueError("Turk Dialogues input does not have the expected eight-column TSV header")
    output = []
    test_index = 0
    for source_row in reader:
        if source_row.get("set") != "test":
            continue
        first_turn = " ".join(str(source_row.get("turn1", "")).split())
        target = first_sentence(" ".join(str(source_row.get("turn2", "")).split()))
        letters = letters_for(target)
        if not first_turn or not target or abbreviation_length(letters) > 10:
            continue
        test_index += 1
        output.append(
            _turk_row(test_index, first_turn, target, letters, str(source_row.get("id", "")), license_name, "turk")
        )
    return output


def _turk_row(
    test_index: int,
    first_turn: str,
    target: str,
    letters: str,
    dialogue_id: str,
    license_name: str,
    panel: str,
) -> dict[str, Any]:
    group = f"turk-{test_index:06d}"
    return {
        "id": f"{group}-t01-paper-clean",
        "messages": [
            {"role": "user", "content": build_prompt([("A", first_turn)], letters)},
            {"role": "assistant", "content": target},
        ],
        "meta": {
            "source": "turk-dialogues",
            "license": license_name,
            "group": group,
            "split": "test",
            "letters": letters,
            "noise": "clean",
            "wording": "new",
            "panel": panel,
            "clean_letters": letters,
            "dialogue_id": dialogue_id,
            "turn_index": 1,
            "scenario_group": "turk-dialogues",
            "near_duplicate": False,
            "paper_rule": TURK_RULE,
        },
    }


def turk_corrected_rows(json_text: str, license_name: str = TURK_CORRECTED_LICENSE) -> list[dict[str, Any]]:
    """Convert the corrected 2025 Turk test release to the paper's turn-two form."""
    document = json.loads(json_text)
    if not isinstance(document, list):
        raise ValueError("corrected Turk test input must be a JSON list")
    output = []
    test_index = 0
    for dialogue in document:
        turns = dialogue.get("turns", []) if isinstance(dialogue, dict) else []
        if len(turns) < 2:
            continue
        test_index += 1
        first_turn = " ".join(str(turns[0].get("turn", "")).split())
        target = first_sentence(" ".join(str(turns[1].get("turn", "")).split()))
        letters = letters_for(target)
        if not first_turn or not target or abbreviation_length(letters) > 10:
            continue
        row = _turk_row(
            test_index,
            first_turn,
            target,
            letters,
            str(dialogue.get("dialog", "")),
            license_name,
            "turk-corrected",
        )
        row["meta"]["source"] = "turk-dialogues-corrected-2025"
        output.append(row)
    return output


def corrected_turk_test_text(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        return archive.read(TURK_CORRECTED_MEMBER).decode("utf-8")


def download_file(url: str, target: Path, expected_sha256: str) -> str:
    if target.is_file() and sha256_file(target) == expected_sha256:
        return "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "halo-evaluation-prepare/1.0"})
    with urllib.request.urlopen(request, timeout=120.0) as response, open(temporary, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    actual = sha256_file(temporary)
    if actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"hash mismatch for {url}: expected {expected_sha256}, got {actual}")
    os.replace(temporary, target)
    return "downloaded"


def build_turk_corrected_panel(cache: Path, output_path: Path) -> dict[str, Any]:
    zip_path = cache / "sources" / "turk-2025.zip"
    action = download_file(TURK_CORRECTED_URL, zip_path, TURK_CORRECTED_SHA256)
    rows = turk_corrected_rows(corrected_turk_test_text(zip_path))
    write_jsonl(output_path, rows)
    return {
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "bytes": output_path.stat().st_size,
        "rows": len(rows),
        "license": TURK_CORRECTED_LICENSE,
        "source": TURK_CORRECTED_URL,
        "source_sha256": TURK_CORRECTED_SHA256,
        "action": action,
    }


def changed_turk_targets(uncorrected: list[dict[str, Any]], corrected: list[dict[str, Any]]) -> dict[str, int]:
    corrected_by_id = {str((row.get("meta") or {}).get("group", "")): row for row in corrected}
    uncorrected_by_id = {str((row.get("meta") or {}).get("group", "")): row for row in uncorrected}
    common = sorted(set(uncorrected_by_id) & set(corrected_by_id))
    changed = 0
    for dialogue_id in common:
        left = str(uncorrected_by_id[dialogue_id].get("messages", [{}])[-1].get("content", ""))
        right = str(corrected_by_id[dialogue_id].get("messages", [{}])[-1].get("content", ""))
        changed += normalize_words(left) != normalize_words(right)
    return {
        "compared": len(common),
        "changed": changed,
        "uncorrected_rows": len(uncorrected),
        "corrected_rows": len(corrected),
        "uncorrected_only": len(set(uncorrected_by_id) - set(corrected_by_id)),
        "corrected_only": len(set(corrected_by_id) - set(uncorrected_by_id)),
    }


def stable_row_seed(seed: int, row_id: str, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}:{row_id}".encode()).hexdigest()
    return int(digest[:16], 16)
