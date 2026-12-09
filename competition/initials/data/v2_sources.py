"""Readers for the additional version-two training corpora."""

import csv
import gzip
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from .dialogues import Dialogue, clean_text

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _zip_json(path: Path, suffix: str) -> object:
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(suffix))
        if len(names) != 1:
            raise FileNotFoundError(f"{path} has {len(names)} files ending in {suffix}")
        with archive.open(names[0]) as handle:
            return json.load(handle)


def _zip_text(path: Path, suffix: str) -> str:
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(suffix))
        if len(names) != 1:
            raise FileNotFoundError(f"{path} has {len(names)} files ending in {suffix}")
        return archive.read(names[0]).decode("utf-8")


def zip_license_text(path: Path) -> str:
    return _zip_text(path, "LICENSE.txt")


def iter_vertanen_messages(path: Path, source: str, license_name: str, member_suffix: str) -> Iterator[Dialogue]:
    rows = _zip_json(path, member_suffix)
    for row in rows:
        text = clean_text(row.get("text", ""))
        if text:
            yield Dialogue(source, license_name, str(row["id"]), "single-message", (("writer", text),))


def iter_turk_dialogues(path: Path, license_name: str) -> Iterator[Dialogue]:
    rows = _zip_json(path, "en/turk_train.json")
    for row in rows:
        turns = []
        for turn in row.get("turns", []):
            text = clean_text(turn.get("turn", ""))
            if text:
                turns.append(("writer" if turn.get("id") == "A" else "other", text))
        if turns:
            yield Dialogue("aac-turk", license_name, str(row.get("dialog")), "aac-dialogue", tuple(turns))


def iter_sgd(zip_path: Path, license_name: str) -> Iterator[Dialogue]:
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(name for name in archive.namelist() if "/train/dialogues_" in name and name.endswith(".json"))
        for name in names:
            with archive.open(name) as handle:
                rows = json.load(handle)
            for row in rows:
                turns = []
                for turn in row.get("turns", []):
                    text = clean_text(turn.get("utterance", ""))
                    if text:
                        turns.append(("writer" if turn.get("speaker") == "USER" else "other", text))
                if turns:
                    yield Dialogue(
                        "sgd",
                        license_name,
                        str(row.get("dialogue_id")),
                        "+".join(sorted(row.get("services", []))) or "unknown",
                        tuple(turns),
                    )


def iter_abcd(gzip_path: Path, license_name: str) -> Iterator[Dialogue]:
    with gzip.open(gzip_path, "rt", encoding="utf-8") as handle:
        rows = json.load(handle)
    for row in rows["train"]:
        turns = []
        for role, text in row.get("original", []):
            if role not in {"customer", "agent"}:
                continue
            text = clean_text(text)
            if text:
                turns.append(("writer" if role == "customer" else "other", text))
        if turns:
            scenario = row.get("scenario") or {}
            scenario_name = f"{scenario.get('flow', 'unknown')}:{scenario.get('subflow', 'unknown')}"
            yield Dialogue("abcd", license_name, str(row.get("convo_id")), scenario_name, tuple(turns))


def iter_star(zip_path: Path, license_name: str) -> Iterator[Dialogue]:
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(
            (name for name in archive.namelist() if "/dialogues/" in name and name.endswith(".json")),
            key=lambda name: int(Path(name).stem),
        )
        for name in names:
            row = json.loads(archive.read(name).decode("utf-8"))
            turns = []
            for event in row.get("Events", []):
                text = clean_text(event.get("Text", ""))
                if not text:
                    continue
                action = event.get("Action")
                agent = event.get("Agent")
                if action == "utter" and agent == "User":
                    turns.append(("writer", text))
                elif agent == "Wizard" and action in {"utter", "pick_suggestion"}:
                    turns.append(("other", text))
            if turns:
                scenario = row.get("Scenario") or {}
                domains = "+".join(sorted(str(item) for item in scenario.get("Domains", [])))
                tasks = "+".join(
                    sorted(
                        str(item.get("Task")) for item in scenario.get("WizardCapabilities", []) if item.get("Task")
                    )
                )
                scenario_name = ":".join(part for part in (domains, tasks) if part) or "unknown"
                yield Dialogue("star", license_name, str(row.get("DialogueID")), scenario_name, tuple(turns))


def _conversation_uuid(conversation_id: str) -> str:
    match = _UUID_RE.search(conversation_id)
    return match.group(0) if match else conversation_id


def iter_multidogo(zip_path: Path, license_name: str) -> Iterator[Dialogue]:
    """Read train customer turns with their full unannotated conversation context."""
    with zipfile.ZipFile(zip_path) as archive:
        domains = sorted(
            {
                name.split("splits_annotated_at_turn_level/", 1)[1].split("/", 1)[0]
                for name in archive.namelist()
                if "splits_annotated_at_turn_level/" in name and name.endswith("/train.tsv")
            }
        )
        for domain in domains:
            annotated_name = next(
                name
                for name in archive.namelist()
                if name.endswith(f"splits_annotated_at_turn_level/{domain}/train.tsv")
            )
            full_name = next(name for name in archive.namelist() if name.endswith(f"data/unannotated/{domain}.tsv"))
            with archive.open(annotated_name) as handle:
                annotated = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t"))
            wanted = {row["conversationId"] for row in annotated}
            conversations: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)
            with archive.open(full_name) as handle:
                for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")):
                    uuid = _conversation_uuid(row["conversationId"])
                    if uuid not in wanted:
                        continue
                    turn_number = int(float(row["turnNumber"]))
                    role = "writer" if row["authorRole"] == "customer" else "other"
                    conversations[uuid][turn_number] = (role, clean_text(row["utterance"]))
            targets: dict[str, set[int]] = defaultdict(set)
            for row in annotated:
                targets[row["conversationId"]].add(int(float(row["turnNumber"])))
            for conversation_id in sorted(targets):
                turns_map = conversations.get(conversation_id)
                if not turns_map:
                    continue
                turns = tuple(turns_map[index] for index in sorted(turns_map))
                yield Dialogue(
                    "multidogo",
                    license_name,
                    conversation_id,
                    domain,
                    turns,
                )


def iter_empathetic(archive_path: Path, license_name: str) -> Iterator[Dialogue]:
    with tarfile.open(archive_path, "r:gz") as archive:
        handle = archive.extractfile("empatheticdialogues/train.csv")
        if handle is None:
            raise FileNotFoundError(f"{archive_path} does not contain empatheticdialogues/train.csv")
        rows = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            grouped[row["conv_id"]].append(row)
    for conversation_id in sorted(grouped):
        rows = sorted(grouped[conversation_id], key=lambda row: int(row["utterance_idx"]))
        turns = []
        for row in rows:
            text = clean_text(row.get("utterance", "").replace("_comma_", ","))
            if text:
                turns.append(("writer" if row.get("speaker_idx") == "1" else "other", text))
        if turns:
            yield Dialogue(
                "empatheticdialogues", license_name, conversation_id, str(rows[0].get("context")), tuple(turns)
            )


def iter_blended_skill_talk(archive_path: Path, license_name: str) -> Iterator[Dialogue]:
    with tarfile.open(archive_path, "r:gz") as archive:
        handle = archive.extractfile("train.json")
        if handle is None:
            raise FileNotFoundError(f"{archive_path} does not contain train.json")
        rows = json.load(io.TextIOWrapper(handle, encoding="utf-8"))
    for index, row in enumerate(rows):
        turns = []
        for speaker, text in row.get("dialog", []):
            text = clean_text(text)
            if text:
                turns.append(("writer" if int(speaker) == 0 else "other", text))
        if turns:
            yield Dialogue(
                "blendedskilltalk",
                license_name,
                f"train-{index:06d}",
                str(row.get("context_dataset") or "blended-skill-talk"),
                tuple(turns),
            )
