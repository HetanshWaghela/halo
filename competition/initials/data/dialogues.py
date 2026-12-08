"""Readers that normalize source dialogues into writer and partner turns."""

import hashlib
import json
import re
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from .noise import stable_int


@dataclass(frozen=True)
class Dialogue:
    source: str
    license: str
    dialogue_id: str
    scenario: str
    turns: tuple[tuple[str, str], ...]


def clean_text(text: str) -> str:
    return " ".join(str(text).split())


def clean_personachat_text(text: str) -> str:
    """Undo the tokenized casing of Persona-Chat without correcting its vocabulary."""
    text = clean_text(text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"(?<=[A-Za-z0-9])\s+'\s+(?=[A-Za-z0-9])", "'", text)
    text = re.sub(
        r"\b[iI]('m|'ll|'ve|'d)?\b",
        lambda match: "I" + (match.group(1) or ""),
        text,
    )
    chars = list(text)
    capitalize_next = True
    for index, char in enumerate(chars):
        if capitalize_next and char.isalpha():
            chars[index] = char.upper()
            capitalize_next = False
        if char in ".!?" and (index + 1 == len(chars) or chars[index + 1].isspace() or chars[index + 1] in "\"')]}»”"):
            capitalize_next = True
    return "".join(chars)


def _taskmaster_dialogue(obj: dict, source: str, license_name: str, scenario: str) -> Dialogue:
    conversation_id = str(obj.get("conversation_id") or obj.get("conversationId") or "")
    turns = []
    for utterance in sorted(obj.get("utterances", []), key=lambda item: item.get("index", 0)):
        text = clean_text(utterance.get("text", ""))
        if not text:
            continue
        speaker = "writer" if str(utterance.get("speaker", "")).upper() == "USER" else "other"
        turns.append((speaker, text))
    return Dialogue(source, license_name, conversation_id, scenario, tuple(turns))


def iter_taskmaster_file(path: Path, source: str, license_name: str, scenario_prefix: str = "") -> Iterator[Dialogue]:
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    for obj in rows:
        scenario = str(obj.get("instruction_id") or obj.get("instructionId") or obj.get("scenario") or "unknown")
        if scenario_prefix:
            scenario = f"{scenario_prefix}:{scenario}"
        yield _taskmaster_dialogue(obj, source, license_name, scenario)


def iter_multiwoz_file(path: Path, license_name: str) -> Iterator[Dialogue]:
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    for obj in rows:
        turns = []
        for turn in obj.get("turns", []):
            text = clean_text(turn.get("utterance", ""))
            if not text:
                continue
            speaker = "writer" if str(turn.get("speaker", "")).upper() == "USER" else "other"
            turns.append((speaker, text))
        scenario = "+".join(sorted(str(item) for item in obj.get("services", []))) or "unknown"
        dialogue_id = str(obj.get("dialogue_id", "")).removesuffix(".json")
        yield Dialogue("multiwoz22", license_name, dialogue_id, scenario, tuple(turns))


def _numbered_line(line: str) -> tuple[int, str] | None:
    number, separator, rest = line.partition(" ")
    if not separator or not number.isdigit():
        return None
    return int(number), rest


def iter_personachat(archive: Path, license_name: str) -> Iterator[Dialogue]:
    member = "personachat/train_both_original.txt"
    episode: list[tuple[str, str]] = []
    persona_lines: list[str] = []
    episode_number = 0

    def finish() -> Dialogue | None:
        nonlocal episode, persona_lines, episode_number
        if not episode:
            return None
        episode_number += 1
        persona_key = hashlib.sha256("\n".join(persona_lines).encode("utf-8")).hexdigest()[:16]
        dialogue = Dialogue(
            "personachat",
            license_name,
            f"episode-{episode_number:06d}",
            f"persona-{persona_key}",
            tuple(episode),
        )
        episode = []
        persona_lines = []
        return dialogue

    with tarfile.open(archive, "r:gz") as tar:
        handle = tar.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{archive} does not contain {member}")
        for raw in handle:
            line = raw.decode("utf-8").rstrip("\r\n")
            numbered = _numbered_line(line)
            if numbered is None:
                continue
            number, rest = numbered
            if number == 1 and episode:
                dialogue = finish()
                if dialogue is not None:
                    yield dialogue
            if "\t" not in rest:
                persona_lines.append(rest)
                continue
            parts = rest.split("\t")
            left = clean_personachat_text(parts[0])
            right = clean_personachat_text(parts[1] if len(parts) > 1 else "")
            if left:
                episode.append(("writer", left))
            if right:
                episode.append(("other", right))
    dialogue = finish()
    if dialogue is not None:
        yield dialogue


def iter_imagine(path: Path, license_name: str, split_name: str) -> Iterator[Dialogue]:
    with open(path, encoding="utf-8", newline=None) as handle:
        for number, line in enumerate(handle, 1):
            text = clean_text(line)
            if not text:
                continue
            yield Dialogue(
                "imagine",
                license_name,
                f"{split_name}-{number:06d}",
                f"single-message-{split_name}",
                (("writer", text),),
            )


def iter_soda(
    path: Path,
    license_name: str,
    seed: int,
    scan_limit: int = 100_000,
    keep_percent: int = 30,
) -> Iterator[Dialogue]:
    parquet = pq.ParquetFile(path)
    seen = 0
    columns = ["dialogue", "speakers", "original_index", "relation"]
    for batch in parquet.iter_batches(batch_size=1000, columns=columns):
        for row in batch.to_pylist():
            seen += 1
            if seen > scan_limit:
                return
            original_index = int(row.get("original_index") or seen)
            if stable_int(seed, "soda-dialogue", original_index) % 100 >= keep_percent:
                continue
            texts = [clean_text(text) for text in row.get("dialogue") or []]
            speakers = [str(name) for name in row.get("speakers") or []]
            if not texts or not speakers:
                continue
            writer_name = speakers[0]
            turns = []
            for speaker, text in zip(speakers, texts, strict=False):
                if text:
                    turns.append(("writer" if speaker == writer_name else "other", text))
            if turns:
                yield Dialogue(
                    "soda",
                    license_name,
                    f"atomic-{original_index}",
                    str(row.get("relation") or "unknown"),
                    tuple(turns),
                )
