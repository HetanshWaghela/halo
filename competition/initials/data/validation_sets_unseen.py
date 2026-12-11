"""Build parent-unseen validation holdouts from the training-side pool."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from competition.initials.common.letters import slots_match
from competition.initials.data.build import sha256_file, word_count, write_json_document, write_rows
from competition.initials.data.build_v2 import (
    SEED,
    SERVICE_SOURCES,
    V2Seed,
    collect_v2_source_pools,
    ensure_v2_sources,
    load_evaluation_inputs,
    prepare_training_pools,
    vertanen_test_texts,
)
from competition.initials.data.contamination import normalize_words, unique_token_sets
from competition.initials.data.exclusions import dialogue_key, load_dialogue_exclusions, write_dialogue_exclusions
from competition.initials.data.validation_sets import (
    MAX_ROWS_PER_DIALOGUE,
    VALIDATION_DATA_VERSION,
    evaluation_dialogue_keys,
    length_bucket,
    load_ceiling_row_ids,
    ordered_dialogue_keys,
    ordered_rows,
    panel_stats,
    primary_rejection_reason,
    resolve_code_commit,
    validation_domain,
    validation_row_object,
    write_text_lines,
)

PINNED_V3_TRAIN_SHA256 = "58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438"
UNSEEN_VALIDATION_SETS = ("gate300u", "gate600u", "val-everyday-u", "val-long-u", "val-short-u")
OPEN_PANEL_SPECS = {
    "val-everyday-u": ("aac-everyday", 1, 25, 1_000),
    "val-long-u": ("any", 13, 25, 1_000),
    "val-short-u": ("any", 1, 12, 1_500),
}


@dataclass(frozen=True)
class GateLengthPlan:
    min_words: int
    max_words: int
    total: int
    aac_target: int
    aac_everyday_target: int

    @property
    def label(self) -> str:
        return f"{self.min_words}-{self.max_words}"


GATE_LENGTH_PLANS = (
    GateLengthPlan(1, 3, 75, 19, 38),
    GateLengthPlan(4, 9, 150, 38, 75),
    GateLengthPlan(10, 25, 75, 18, 37),
)


@dataclass(frozen=True)
class TrainOverlap:
    path: Path
    sha256: str
    rows: int
    dialogues: frozenset[tuple[str, str]]
    normalized_targets: frozenset[str]

    def info(self) -> dict:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "rows": self.rows,
            "dialogues": len(self.dialogues),
            "unique_normalized_targets": len(self.normalized_targets),
        }


@dataclass
class SelectionState:
    rows: list[V2Seed]
    row_keys: set[tuple[str, str]]
    dialogue_use: Counter

    @classmethod
    def empty(cls) -> "SelectionState":
        return cls([], set(), Counter())


def load_train_overlap(path: Path, expected_sha256: str | None = None) -> TrainOverlap:
    actual_sha256 = sha256_file(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"parent train hash mismatch: expected {expected_sha256}, got {actual_sha256}")
    dialogues = set()
    targets = set()
    rows = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta") or {}
            dialogues.add(dialogue_key(str(meta.get("source", "")), str(meta.get("dialogue_id", ""))))
            targets.add(normalize_words(row["messages"][-1]["content"]))
            rows += 1
    return TrainOverlap(path, actual_sha256, rows, frozenset(dialogues), frozenset(targets))


def load_target_texts(path: Path) -> set[str]:
    targets = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.rstrip("\n")
            if text and not text.startswith("#"):
                targets.add(text)
    return targets


def row_matches(row: V2Seed, domain: str, min_words: int, max_words: int) -> bool:
    words = word_count(row.target)
    if not min_words <= words <= max_words:
        return False
    row_domain = validation_domain(row.source)
    if domain == "any":
        return True
    if domain == "aac-everyday":
        return row_domain in {"aac", "everyday"}
    return row_domain == domain


def collect_unseen_candidate_groups(
    pools: dict[str, list[V2Seed]],
    forbidden_dialogues: set[tuple[str, str]],
    first_build_dialogues: set[tuple[str, str]],
    train_overlap: TrainOverlap,
    test_texts: set[str],
) -> tuple[dict[tuple[str, str], list[V2Seed]], dict]:
    """Collect quality-eligible rows whose dialogue and target are absent from the parent train file."""
    normalized_test_texts = {normalize_words(text) for text in test_texts if normalize_words(text)}
    test_variants, test_index = unique_token_sets(normalized_test_texts)
    groups: dict[tuple[str, str], list[V2Seed]] = defaultdict(list)
    rejection_counts: Counter = Counter()
    rows_by_source = Counter()
    eligible_by_source = Counter()
    eligible_by_domain_length = Counter()
    considered_dialogues = set()
    skip_counts: Counter = Counter()
    for source, rows in sorted(pools.items()):
        for row in rows:
            rows_by_source[source] += 1
            key = dialogue_key(row.source, row.dialogue_id)
            considered_dialogues.add(key)
            if key in forbidden_dialogues:
                skip_counts["rows_skipped_evaluation_dialogue"] += 1
                continue
            if key in train_overlap.dialogues:
                skip_counts["rows_skipped_parent_train_dialogue"] += 1
                continue
            if key in first_build_dialogues:
                skip_counts["rows_skipped_first_build_dialogue"] += 1
                continue
            reason = primary_rejection_reason(row, normalized_test_texts, test_variants, test_index)
            if reason is not None:
                rejection_counts[reason] += 1
                continue
            if normalize_words(row.target) in train_overlap.normalized_targets:
                skip_counts["rows_rejected_parent_train_target"] += 1
                continue
            groups[key].append(row)
            eligible_by_source[source] += 1
            eligible_by_domain_length[(validation_domain(source), length_bucket(word_count(row.target)))] += 1
    stats = {
        "rows_considered": sum(rows_by_source.values()),
        "rows_considered_by_source": dict(sorted(rows_by_source.items())),
        "dialogues_considered": len(considered_dialogues),
        "rows_rejected": sum(rejection_counts.values()),
        "rejections_by_reason": dict(sorted(rejection_counts.items())),
        "rows_eligible": sum(len(rows) for rows in groups.values()),
        "rows_eligible_by_source": dict(sorted(eligible_by_source.items())),
        "rows_eligible_by_domain_and_length_bucket": {
            f"{domain}:{bucket}": count for (domain, bucket), count in sorted(eligible_by_domain_length.items())
        },
        "dialogues_eligible": len(groups),
        "test_panel_unique_normalized_targets": len(normalized_test_texts),
        "filter_order": [
            "evaluation_dialogue",
            "parent_train_dialogue",
            "first_build_dialogue",
            "quality_gate",
            "parent_train_normalized_target",
        ],
    }
    stats.update(dict(sorted(skip_counts.items())))
    return dict(groups), stats


def choose_rows(
    groups: dict[tuple[str, str], list[V2Seed]],
    dialogue_order: list[tuple[str, str]],
    seed: int,
    set_name: str,
    domain: str,
    min_words: int,
    max_words: int,
    count: int,
    state: SelectionState,
    globally_used_dialogues: set[tuple[str, str]],
    max_rows_per_dialogue: int = MAX_ROWS_PER_DIALOGUE,
) -> list[V2Seed]:
    chosen = []
    if count <= 0:
        return chosen
    for key in dialogue_order:
        if key in globally_used_dialogues or state.dialogue_use[key] >= max_rows_per_dialogue:
            continue
        eligible = [
            row
            for row in groups[key]
            if row_matches(row, domain, min_words, max_words) and (row.source, row.key) not in state.row_keys
        ]
        if not eligible:
            continue
        capacity = min(max_rows_per_dialogue - state.dialogue_use[key], count - len(chosen), len(eligible))
        if capacity <= 0:
            continue
        picked = ordered_rows(eligible, seed, set_name)[:capacity]
        chosen.extend(picked)
        state.dialogue_use[key] += len(picked)
        for row in picked:
            state.row_keys.add((row.source, row.key))
        if len(chosen) == count:
            break
    state.rows.extend(chosen)
    return chosen


def select_gate_block(
    groups: dict[tuple[str, str], list[V2Seed]],
    seed: int,
    set_name: str,
    globally_used_dialogues: set[tuple[str, str]],
) -> tuple[list[V2Seed], dict]:
    state = SelectionState.empty()
    dialogue_order = ordered_dialogue_keys(groups, seed, set_name)
    length_stats = []
    for plan in GATE_LENGTH_PLANS:
        aac_first = choose_rows(
            groups,
            dialogue_order,
            seed,
            set_name,
            "aac",
            plan.min_words,
            plan.max_words,
            plan.aac_target,
            state,
            globally_used_dialogues,
        )
        everyday_needed = plan.aac_everyday_target - len(aac_first)
        everyday = choose_rows(
            groups,
            dialogue_order,
            seed,
            set_name,
            "everyday",
            plan.min_words,
            plan.max_words,
            everyday_needed,
            state,
            globally_used_dialogues,
        )
        aac_everyday_count = len(aac_first) + len(everyday)
        aac_extra = []
        if aac_everyday_count < plan.aac_everyday_target:
            aac_extra = choose_rows(
                groups,
                dialogue_order,
                seed,
                set_name,
                "aac",
                plan.min_words,
                plan.max_words,
                plan.aac_everyday_target - aac_everyday_count,
                state,
                globally_used_dialogues,
            )
            aac_everyday_count += len(aac_extra)
        service_needed = plan.total - aac_everyday_count
        service = choose_rows(
            groups,
            dialogue_order,
            seed,
            set_name,
            "service",
            plan.min_words,
            plan.max_words,
            service_needed,
            state,
            globally_used_dialogues,
        )
        total = aac_everyday_count + len(service)
        length_stats.append(
            {
                "length_bucket": plan.label,
                "target_rows": plan.total,
                "rows": total,
                "shortfall": plan.total - total,
                "aac_target": plan.aac_target,
                "aac_rows": len(aac_first) + len(aac_extra),
                "aac_extra_rows_after_everyday_shortfall": len(aac_extra),
                "everyday_rows": len(everyday),
                "aac_everyday_target": plan.aac_everyday_target,
                "aac_everyday_rows": aac_everyday_count,
                "service_rows": len(service),
            }
        )
    rows = list(state.rows)
    return rows, {
        "requested_rows": sum(plan.total for plan in GATE_LENGTH_PLANS),
        "rows": len(rows),
        "shortfall": sum(plan.total for plan in GATE_LENGTH_PLANS) - len(rows),
        "lengths": length_stats,
        "dialogues_used": len(state.dialogue_use),
        "rows_per_dialogue": dict(sorted(Counter(state.dialogue_use.values()).items())),
    }


def select_open_panel(
    groups: dict[tuple[str, str], list[V2Seed]],
    seed: int,
    set_name: str,
    domain: str,
    min_words: int,
    max_words: int,
    count: int,
    globally_used_dialogues: set[tuple[str, str]],
) -> tuple[list[V2Seed], dict]:
    state = SelectionState.empty()
    dialogue_order = ordered_dialogue_keys(groups, seed, set_name)
    choose_rows(
        groups,
        dialogue_order,
        seed,
        set_name,
        domain,
        min_words,
        max_words,
        count,
        state,
        globally_used_dialogues,
    )
    return list(state.rows), {
        "requested_rows": count,
        "rows": len(state.rows),
        "shortfall": count - len(state.rows),
        "domain": domain,
        "min_words": min_words,
        "max_words": max_words,
        "dialogues_used": len(state.dialogue_use),
        "rows_per_dialogue": dict(sorted(Counter(state.dialogue_use.values()).items())),
    }


def validation_rows_for_panel(selected: list[V2Seed], panel: str) -> list[dict]:
    rows = [validation_row_object(row, panel) for row in selected]
    rows.sort(key=lambda row: row["id"])
    return rows


def validate_written_validation_rows(path: Path) -> int:
    row_ids = set()
    rows = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            messages = row.get("messages")
            meta = row.get("meta") or {}
            if set(row) != {"id", "messages", "meta"}:
                raise ValueError(f"{path}: row keys differ from the evaluation panel format")
            if len(messages) != 2 or [message.get("role") for message in messages] != ["user", "assistant"]:
                raise ValueError(f"{path}: row messages differ from the evaluation panel format")
            if row["id"] in row_ids:
                raise ValueError(f"{path}: duplicate row id {row['id']}")
            if not meta.get("heldout_dialogue") or meta.get("split") != "validation":
                raise ValueError(f"{path}: row is not marked as a validation holdout")
            if not slots_match(messages[-1]["content"], meta["letters"]):
                raise ValueError(f"{path}: letters do not represent the target")
            if messages[0]["content"].splitlines()[0] == "Conversation so far: (none)":
                raise ValueError(f"{path}: row has empty context")
            row_ids.add(row["id"])
            rows += 1
    return rows


def row_dialogue_keys(rows: list[dict]) -> set[tuple[str, str]]:
    return {dialogue_key(str(row["meta"]["source"]), str(row["meta"]["dialogue_id"])) for row in rows}


def verify_unseen_rows(
    rows_by_set: dict[str, list[dict]],
    train_overlap: TrainOverlap,
    first_build_dialogues: set[tuple[str, str]],
) -> dict:
    verification = {}
    for name, rows in sorted(rows_by_set.items()):
        dialogue_hits = []
        target_hits = []
        first_build_hits = []
        for row in rows:
            key = dialogue_key(str(row["meta"]["source"]), str(row["meta"]["dialogue_id"]))
            target = normalize_words(row["messages"][-1]["content"])
            if key in train_overlap.dialogues:
                dialogue_hits.append(key)
            if target in train_overlap.normalized_targets:
                target_hits.append(target)
            if key in first_build_dialogues:
                first_build_hits.append(key)
        result = {
            "rows": len(rows),
            "rows_sharing_parent_train_dialogue": len(dialogue_hits),
            "distinct_parent_train_dialogues_shared": len(set(dialogue_hits)),
            "rows_sharing_parent_train_normalized_target": len(target_hits),
            "distinct_parent_train_normalized_targets_shared": len(set(target_hits)),
            "rows_sharing_first_build_dialogue": len(first_build_hits),
            "distinct_first_build_dialogues_shared": len(set(first_build_hits)),
        }
        verification[name] = result
        if any(result[key] for key in result if key != "rows"):
            raise RuntimeError(f"{name}: parent-unseen or first-build-disjoint verification failed: {result}")
    return verification


def verify_cross_set_dialogue_disjointness(rows_by_set: dict[str, list[dict]]) -> dict:
    gate300_keys = row_dialogue_keys(rows_by_set["gate300u"])
    gate600_keys = row_dialogue_keys(rows_by_set["gate600u"])
    if not gate300_keys <= gate600_keys:
        raise RuntimeError("gate600u does not contain the gate300u dialogues")
    seen = set()
    overlaps = {}
    for name in UNSEEN_VALIDATION_SETS:
        rows = rows_by_set[name]
        if name == "gate600u":
            rows = [row for row in rows if row["meta"].get("panel") == "gate600u"]
        keys = row_dialogue_keys(rows)
        overlap = seen & keys
        if overlap:
            raise RuntimeError(
                f"{name}: shares dialogues with an earlier unseen validation set: {sorted(overlap)[:3]}"
            )
        overlaps[name] = {"dialogues_checked": len(keys), "overlapping_dialogues": 0}
        seen.update(keys)
    overlaps["gate600u"]["note"] = (
        "the first 300 rows are gate300u by design; only its 300 additional rows are checked here"
    )
    return overlaps


def verify_nested_gate_bytes(output: Path) -> None:
    gate300_lines = (output / "gate300u.jsonl").read_bytes().splitlines(keepends=True)
    gate600_lines = (output / "gate600u.jsonl").read_bytes().splitlines(keepends=True)
    if gate600_lines[: len(gate300_lines)] != gate300_lines:
        raise RuntimeError("the first 300 lines of gate600u are not byte-identical to gate300u")


def build_unseen_validation_sets(
    cache: Path,
    output: Path,
    parent_train: Path,
    first_exclusion_dialogues: Path,
    first_exclusion_targets: Path,
    seed: int = SEED,
    ceiling_id_files: list[Path] | None = None,
    code_commit: str | None = None,
    parent_train_sha256: str | None = PINNED_V3_TRAIN_SHA256,
) -> dict:
    train_overlap = load_train_overlap(parent_train, parent_train_sha256)
    first_build_dialogues = load_dialogue_exclusions(first_exclusion_dialogues)
    first_build_targets = load_target_texts(first_exclusion_targets)
    first_build_info = {
        "dialogue_exclusion_file": {
            "path": str(first_exclusion_dialogues),
            "sha256": sha256_file(first_exclusion_dialogues),
            "dialogues": len(first_build_dialogues),
        },
        "target_exclusion_file": {
            "path": str(first_exclusion_targets),
            "sha256": sha256_file(first_exclusion_targets),
            "normalized_targets": len(first_build_targets),
        },
    }

    lock_path = Path(__file__).with_name("sources.lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw_dir = cache / "raw"
    checked = ensure_v2_sources(lock, raw_dir, False, include_abcd=True, include_star=True)
    evaluation_inputs = load_evaluation_inputs(raw_dir, lock, seed, VALIDATION_DATA_VERSION)
    counters: defaultdict[str, int] = defaultdict(int)
    pools = collect_v2_source_pools(
        raw_dir,
        lock,
        seed,
        evaluation_inputs.dev_scenarios,
        counters,
        include_abcd=True,
        include_star=True,
    )
    turk_test_texts, imagine_test_texts = vertanen_test_texts(raw_dir)
    prepared = prepare_training_pools(
        pools,
        seed,
        VALIDATION_DATA_VERSION,
        turk_test_texts | imagine_test_texts,
        evaluation_inputs.evaluation_target_panels,
    )
    forbidden_dialogues = evaluation_dialogue_keys(evaluation_inputs)
    test_texts = {target for targets in evaluation_inputs.evaluation_panel_targets.values() for target in targets}
    included_sources = sorted(prepared.pools)
    groups, candidate_stats = collect_unseen_candidate_groups(
        prepared.pools,
        forbidden_dialogues,
        first_build_dialogues,
        train_overlap,
        test_texts,
    )
    del pools, prepared
    ceiling_row_ids, ceiling_file_hashes = load_ceiling_row_ids(ceiling_id_files or [])

    output.mkdir(parents=True, exist_ok=True)
    globally_used_dialogues: set[tuple[str, str]] = set()
    rows_by_set = {}
    selection_by_set = {}

    gate300_selected, gate300_selection = select_gate_block(groups, seed, "gate300u", globally_used_dialogues)
    if len(gate300_selected) != 300:
        raise RuntimeError(f"gate300u has {len(gate300_selected)} rows, expected 300")
    gate300_rows = validation_rows_for_panel(gate300_selected, "gate300u")
    rows_by_set["gate300u"] = gate300_rows
    selection_by_set["gate300u"] = gate300_selection
    globally_used_dialogues.update(row_dialogue_keys(gate300_rows))

    gate600_extra_selected, gate600_extra_selection = select_gate_block(
        groups, seed, "gate600u", globally_used_dialogues
    )
    if len(gate600_extra_selected) != 300:
        raise RuntimeError(f"gate600u additional block has {len(gate600_extra_selected)} rows, expected 300")
    gate600_extra_rows = validation_rows_for_panel(gate600_extra_selected, "gate600u")
    rows_by_set["gate600u"] = [*gate300_rows, *gate600_extra_rows]
    selection_by_set["gate600u"] = {
        "nested_first_block": "gate300u rows are repeated byte-for-byte as the first block",
        "additional_block": gate600_extra_selection,
        "requested_rows": 300 + gate600_extra_selection["requested_rows"],
        "rows": 300 + gate600_extra_selection["rows"],
        "shortfall": gate600_extra_selection["shortfall"],
    }
    globally_used_dialogues.update(row_dialogue_keys(gate600_extra_rows))

    for name, (domain, min_words, max_words, count) in OPEN_PANEL_SPECS.items():
        selected, selection_stats = select_open_panel(
            groups,
            seed,
            name,
            domain,
            min_words,
            max_words,
            count,
            globally_used_dialogues,
        )
        rows = validation_rows_for_panel(selected, name)
        rows_by_set[name] = rows
        selection_by_set[name] = selection_stats
        globally_used_dialogues.update(row_dialogue_keys(rows))

    if any(
        dialogue_key(row["meta"]["source"], row["meta"]["dialogue_id"]) in forbidden_dialogues
        for rows in rows_by_set.values()
        for row in rows
    ):
        raise RuntimeError("selected a forbidden evaluation dialogue")
    if any(ceiling_row_ids & {row["id"] for row in rows} for rows in rows_by_set.values()):
        raise RuntimeError("selected a ceiling row id")

    train_verification = verify_unseen_rows(rows_by_set, train_overlap, first_build_dialogues)
    disjoint_verification = verify_cross_set_dialogue_disjointness(rows_by_set)

    file_infos = {}
    stats_by_set = {}
    for name in UNSEEN_VALIDATION_SETS:
        rows = rows_by_set[name]
        info = write_rows(output / f"{name}.jsonl", rows)
        written_rows = validate_written_validation_rows(output / f"{name}.jsonl")
        if written_rows != len(rows):
            raise RuntimeError(f"{name}: wrote {written_rows} rows, expected {len(rows)}")
        file_infos[f"{name}.jsonl"] = info
        stats = panel_stats(rows)
        stats["requested_rows"] = selection_by_set[name]["requested_rows"]
        stats["shortfall"] = selection_by_set[name]["shortfall"]
        stats_by_set[name] = stats
    verify_nested_gate_bytes(output)

    all_unseen_rows = [row for rows in rows_by_set.values() for row in rows]
    unseen_dialogues = sorted(
        {dialogue_key(str(row["meta"]["source"]), str(row["meta"]["dialogue_id"])) for row in all_unseen_rows}
    )
    combined_dialogues = sorted(set(first_build_dialogues) | set(unseen_dialogues))
    write_dialogue_exclusions(output / "exclude-dialogue-ids-u.txt", combined_dialogues)
    dialogue_payload = (output / "exclude-dialogue-ids-u.txt").read_bytes()
    dialogue_info = {
        "path": "exclude-dialogue-ids-u.txt",
        "rows": len(combined_dialogues),
        "sha256": hashlib.sha256(dialogue_payload).hexdigest(),
        "bytes": len(dialogue_payload),
    }
    unseen_targets = {normalize_words(row["messages"][-1]["content"]) for row in all_unseen_rows}
    combined_targets = sorted(first_build_targets | unseen_targets)
    target_info = write_text_lines(output / "exclude-target-texts-u.txt", combined_targets)
    file_infos["exclude-dialogue-ids-u.txt"] = dialogue_info
    file_infos["exclude-target-texts-u.txt"] = target_info

    manifest = {
        "schema": 1,
        "seed": seed,
        "code_commit": code_commit or resolve_code_commit(),
        "parent_train": {
            **train_overlap.info(),
            "selection_use": "rows from train dialogues and rows with a train normalized target are ineligible",
        },
        "first_build_exclusions": first_build_info,
        "source_data_version": {
            "builder_data_version": VALIDATION_DATA_VERSION,
            "sources_lock_sha256": sha256_file(lock_path),
            "source_files_verified": checked,
            "included_sources": included_sources,
        },
        "domain_definition": {
            "service": sorted(SERVICE_SOURCES),
            "aac": "sources beginning with aac-",
            "everyday": "training-side sources that are neither service nor AAC",
            "gate300u_rule": (
                "each length bucket first fills the original AAC allocation, then fills the AAC/everyday half "
                "with everyday rows, then uses service rows for the rest"
            ),
            "val_long_length": "13 to 25 words; 25 is the training-side pool cap",
            "val_short_length": "1 to 12 words",
        },
        "selection_rule": {
            "unit": "whole source-native dialogues",
            "sets_are_dialogue_disjoint": True,
            "nested_exception": "gate600u repeats gate300u as its first 300 rows; its additional 300 rows are disjoint",
            "max_rows_per_dialogue_per_set": MAX_ROWS_PER_DIALOGUE,
            "order": "sha256 ordering under the fixed seed",
            "selection_order": list(UNSEEN_VALIDATION_SETS),
            "first_build_dialogues_ineligible": True,
            "parent_train_dialogues_ineligible": True,
            "parent_train_normalized_targets_ineligible": True,
        },
        "candidate_pool": candidate_stats,
        "forbidden_inputs": {
            "evaluation_dialogue_keys": len(forbidden_dialogues),
            "ceiling_row_ids": len(ceiling_row_ids),
            "ceiling_id_file_sha256": dict(sorted(ceiling_file_hashes.items())),
        },
        "sets": stats_by_set,
        "selection": selection_by_set,
        "verification": {
            "parent_train_overlap": train_verification,
            "cross_set_dialogue_disjointness": disjoint_verification,
            "gate600_first_300_lines_byte_identical_to_gate300": True,
        },
        "exclusion_file_formats": {
            "exclude-dialogue-ids-u.txt": "source<TAB>dialogue_id, one per line, comment lines start with #",
            "exclude-target-texts-u.txt": "normalized target text, one per line",
            "coverage": "all parent-unseen sets plus all first-build sets",
        },
        "exclusion_coverage": {
            "unseen_dialogues": len(unseen_dialogues),
            "first_build_dialogues": len(first_build_dialogues),
            "combined_dialogues": len(combined_dialogues),
            "unseen_unique_normalized_targets": len(unseen_targets),
            "first_build_unique_normalized_targets": len(first_build_targets),
            "combined_unique_normalized_targets": len(combined_targets),
        },
        "files": file_infos,
    }
    manifest_info = write_json_document(output / "MANIFEST2.json", manifest)
    manifest["manifest_file"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build parent-unseen validation holdout panels")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent-train", required=True, type=Path)
    parser.add_argument("--parent-train-sha256", default=PINNED_V3_TRAIN_SHA256)
    parser.add_argument("--first-exclusion-dialogues", required=True, type=Path)
    parser.add_argument("--first-exclusion-targets", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--ceiling-id-file", type=Path, action="append", default=[])
    parser.add_argument("--code-commit", default=None)
    args = parser.parse_args()
    manifest = build_unseen_validation_sets(
        args.cache,
        args.output,
        args.parent_train,
        args.first_exclusion_dialogues,
        args.first_exclusion_targets,
        seed=args.seed,
        ceiling_id_files=args.ceiling_id_file,
        code_commit=args.code_commit,
        parent_train_sha256=args.parent_train_sha256,
    )
    print(
        "parent-train rows={rows} dialogues={dialogues} normalized-targets={targets}".format(
            rows=manifest["parent_train"]["rows"],
            dialogues=manifest["parent_train"]["dialogues"],
            targets=manifest["parent_train"]["unique_normalized_targets"],
        )
    )
    for name in UNSEEN_VALIDATION_SETS:
        stats = manifest["sets"][name]
        verification = manifest["verification"]["parent_train_overlap"][name]
        print(
            f"set {name} rows={stats['rows']} requested={stats['requested_rows']} "
            f"shortfall={stats['shortfall']} dialogues={stats['unique_dialogues']} "
            f"train-dialogue-overlap={verification['rows_sharing_parent_train_dialogue']} "
            f"train-target-overlap={verification['rows_sharing_parent_train_normalized_target']}"
        )
    print(f"combined-excluded-dialogues {manifest['files']['exclude-dialogue-ids-u.txt']['rows']}")
    print(f"combined-excluded-target-texts {manifest['files']['exclude-target-texts-u.txt']['rows']}")
    print(f"manifest {manifest['manifest_file']['sha256']}")


if __name__ == "__main__":
    main()
