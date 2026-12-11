"""CPU tests for deterministic teacher-tranche selection helpers."""

import hashlib
import json
from dataclasses import replace

import pytest

from competition.initials.common.letters import letters_for
from competition.initials.data.build_v2 import V2Seed
from competition.initials.teacher.core import ReplySeed
from competition.initials.teacher.selection import (
    EVERYDAY_WEIGHTS,
    SERVICE_WEIGHTS,
    cap_dialogue_positions,
    ensure_teacher_source_files,
    generated_reply_quality_reason,
    select_teacher_seeds,
    write_selection_debug,
)


def make_seed(source: str, index: int) -> V2Seed:
    target = f"{source} target number {index} please"
    return V2Seed(
        source=source,
        license_name="test-license",
        group=f"{source}-{index:06d}",
        split="train",
        scenario_group=f"{source}:scenario",
        dialogue_id=f"{source}-dlg-{index}",
        turn_index=0,
        target=target,
        history=(("A", f"hello {index}"),),
        letters=letters_for(target),
        speaker_role="user" if source in SERVICE_WEIGHTS else "speaker1",
    )


def test_select_teacher_seeds_is_deterministic_and_drops_excluded_dialogues():
    pools = {}
    for source in [*EVERYDAY_WEIGHTS, *SERVICE_WEIGHTS]:
        rows = [make_seed(source, index) for index in range(6)]
        if source == "aac-turk":
            rows[0] = replace(rows[0], dialogue_id="held-out", group="aac-turk-held")
        pools[source] = rows
    selected_a, stats_a = select_teacher_seeds(
        pools,
        seed=42,
        total_rows=120,
        everyday_share=0.5,
        excluded_dialogue_ids={"aac-turk:held-out", "grp-never-used"},
    )
    selected_b, _stats_b = select_teacher_seeds(
        pools,
        seed=42,
        total_rows=120,
        everyday_share=0.5,
        excluded_dialogue_ids={"aac-turk:held-out", "grp-never-used"},
    )
    assert [row.key for row in selected_a] == [row.key for row in selected_b]
    unfiltered, _ = select_teacher_seeds(
        pools,
        seed=42,
        total_rows=120,
        everyday_share=0.5,
        excluded_dialogue_ids=set(),
    )
    assert any(row.dialogue_id == "held-out" for row in unfiltered)
    assert all(row.dialogue_id != "held-out" for row in selected_a)
    assert stats_a["excluded_dialogue_rows_dropped"] == 1
    assert stats_a["selected_rows"] == len(unfiltered) - 1
    assert stats_a["everyday"]["selected_rows"] + stats_a["service"]["selected_rows"] == stats_a["selected_rows"]


def test_dialogue_position_cap_is_stable_and_bounded():
    rows = [replace(make_seed("abcd", index), dialogue_id="shared-dialogue") for index in range(8)]
    kept_a, dropped_a = cap_dialogue_positions(rows, 42, "abcd", max_positions=3)
    kept_b, dropped_b = cap_dialogue_positions(rows, 42, "abcd", max_positions=3)
    assert [row.key for row in kept_a] == [row.key for row in kept_b]
    assert len(kept_a) == 3
    assert dropped_a == dropped_b == 5


def test_generated_reply_quality_uses_builder_safety_rules():
    seed = ReplySeed(
        source="aac-turk",
        license_name="test-license",
        group="grp",
        dialogue_id="dlg",
        turn_index=0,
        scenario_group="aac-turk:test",
        speaker_role="speaker1",
        history=(("A", "hello"),),
        original_target="hello there",
        key="grp-t00",
    )
    assert generated_reply_quality_reason(seed, "hello there") is None
    assert generated_reply_quality_reason(seed, " ".join(f"word{index}" for index in range(26))) == "over_25_words"


def test_source_file_verification(tmp_path):
    payload = b"source-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    lock = {"sources": {}}
    raw = tmp_path / "raw"
    for source in (
        "taskmaster2",
        "multiwoz22",
        "vertanen-aac",
        "abcd",
        "star",
        "personachat",
        "soda",
        "blendedskilltalk",
    ):
        path = raw / source / "file.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        lock["sources"][source] = {
            "files": [
                {
                    "path": f"{source}/file.bin",
                    "sha256": digest,
                    "bytes": len(payload),
                    "url": "https://example.invalid/file",
                }
            ]
        }
    assert ensure_teacher_source_files(lock, raw, download_missing=False) == {
        "checked_files": 8,
        "downloaded_files": 0,
    }
    bad = raw / "taskmaster2" / "file.bin"
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="source hash mismatch"):
        ensure_teacher_source_files(lock, raw, download_missing=False)


def test_selection_debug_file_is_hashed_and_deterministic(tmp_path):
    seed = ReplySeed(
        source="abcd",
        license_name="test-license",
        group="grp",
        dialogue_id="dlg",
        turn_index=3,
        scenario_group="abcd:test",
        speaker_role="agent",
        history=(),
        original_target="target",
        key="grp-t03",
    )
    path = tmp_path / "selected.jsonl"
    info = write_selection_debug(path, [seed])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "key": "grp-t03",
            "source": "abcd",
            "dialogue_id": "dlg",
            "turn_index": 3,
            "speaker_role": "agent",
        }
    ]
    assert info["rows"] == 1
    assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
