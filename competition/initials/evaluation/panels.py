"""Builders for the evaluation panels that follow the published protocol."""

import csv
import io
import re
from typing import Any

from ._compat import build_prompt, letters_for, replace_prompt_letters

_FIRST_SENTENCE_END = re.compile(r"[.!?](?:[\"'”’)\]]+)?\s+")
TM1_PAPER_RULE = "writer-turn-1-first-sentence-abbreviation-lte-10-characters"
TURK_RULE = "turn2-first-sentence-abbreviation-lte-10-characters"


def first_sentence(text: str) -> str:
    match = _FIRST_SENTENCE_END.search(text)
    if match is None:
        return text.strip()
    return text[: match.end()].strip()


def abbreviation_length(letters: str) -> int:
    return len(letters.replace(" ", ""))


def tm1_paper_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
            row_id = row_id[: -len("-clean")] + "-paper-clean"
        else:
            row_id += "-paper"
        meta.update(
            {
                "letters": letters,
                "clean_letters": letters,
                "full_turn_letters": str(meta.get("letters", "")),
                "panel": "tm1-paper",
                "paper_rule": TM1_PAPER_RULE,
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
        test_index += 1
        first_turn = " ".join(str(source_row.get("turn1", "")).split())
        target = first_sentence(" ".join(str(source_row.get("turn2", "")).split()))
        letters = letters_for(target)
        if not first_turn or not target or abbreviation_length(letters) > 10:
            continue
        group = f"turk-{test_index:06d}"
        output.append(
            {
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
                    "panel": "turk",
                    "clean_letters": letters,
                    "dialogue_id": str(source_row.get("id", "")),
                    "turn_index": 1,
                    "scenario_group": "turk-dialogues",
                    "near_duplicate": False,
                    "paper_rule": TURK_RULE,
                },
            }
        )
    return output
