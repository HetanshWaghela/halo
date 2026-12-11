"""Training-side dialogue selection for teacher-written replies."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from competition.initials.data.build import (
    TM2_DOMAINS,
    RowSeed,
    choose_dev_scenarios,
    count_tm2_scenarios,
    download,
    first_letter_drop_reason,
    sha256_file,
    source_license,
)
from competition.initials.data.build_v2 import (
    PREFIXES,
    cap_agent_rows,
    collect_v2_rows,
    filter_v2_rows,
    proportional_quotas,
    select_mixture,
)
from competition.initials.data.dialogues import (
    iter_multiwoz_file,
    iter_personachat,
    iter_soda,
    iter_taskmaster_file,
)
from competition.initials.data.noise import stable_int, stable_shuffle
from competition.initials.data.v2_sources import (
    iter_abcd,
    iter_blended_skill_talk,
    iter_star,
    iter_turk_dialogues,
    iter_vertanen_messages,
)
from competition.initials.teacher.core import ReplySeed, dialogue_is_excluded

TEACHER_SOURCE_NAMES = (
    "taskmaster2",
    "multiwoz22",
    "vertanen-aac",
    "abcd",
    "star",
    "personachat",
    "soda",
    "blendedskilltalk",
)
EVERYDAY_WEIGHTS = {
    "aac-turk": 35,
    "aac-comm2": 25,
    "aac-imagine": 20,
    "personachat": 10,
    "soda": 8,
    "blendedskilltalk": 2,
}
SERVICE_WEIGHTS = {
    "taskmaster2": 50,
    "multiwoz22": 25,
    "abcd": 30,
    "star": 20,
}
EVERYDAY_SOURCES = frozenset(EVERYDAY_WEIGHTS)
SERVICE_SOURCE_NAMES = frozenset(SERVICE_WEIGHTS)


def ensure_teacher_source_files(lock: dict[str, Any], raw_dir: Path, *, download_missing: bool) -> dict[str, int]:
    """Verify the locked source files used by the tranche selector, downloading only when asked."""
    checked = 0
    downloaded = 0
    for source in TEACHER_SOURCE_NAMES:
        for entry in lock["sources"][source]["files"]:
            path = raw_dir / entry["path"]
            if not path.is_file():
                if not download_missing:
                    raise FileNotFoundError(f"missing locked source file {path}; run with source download enabled")
                download(entry["url"], path)
                downloaded += 1
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise ValueError(f"source hash mismatch for {path}: expected {entry['sha256']}, got {actual}")
            if path.stat().st_size != entry["bytes"]:
                raise ValueError(f"source size mismatch for {path}")
            checked += 1
    return {"checked_files": checked, "downloaded_files": downloaded}


def _convert_seed(row: Any) -> ReplySeed:
    return ReplySeed(
        source=row.source,
        license_name=row.license_name,
        group=row.group,
        dialogue_id=row.dialogue_id,
        turn_index=row.turn_index,
        scenario_group=row.scenario_group,
        speaker_role=row.speaker_role,
        history=row.history,
        original_target=row.target,
        key=row.key,
    )


def collect_teacher_pools(
    lock: dict[str, Any], raw_dir: Path, seed: int
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Collect the same training-side dialogue positions the mixture builder exposes."""
    counters: defaultdict[str, int] = defaultdict(int)
    pools: dict[str, list[Any]] = {}
    tm2_license = source_license(lock, "taskmaster2")
    scenario_counts, movie_dialogues = count_tm2_scenarios(raw_dir, tm2_license)
    dev_scenarios = choose_dev_scenarios(scenario_counts, seed)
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

    pools["personachat"] = collect_v2_rows(
        iter_personachat(raw_dir / "personachat" / "personachat.tgz", source_license(lock, "personachat")),
        PREFIXES["personachat"],
        counters,
    )
    pools["soda"] = collect_v2_rows(
        iter_soda(
            raw_dir / "soda" / "train.parquet", source_license(lock, "soda"), seed, scan_limit=100_000, keep_percent=35
        ),
        PREFIXES["soda"],
        counters,
    )
    pools["blendedskilltalk"] = collect_v2_rows(
        iter_blended_skill_talk(raw_dir / "blendedskilltalk" / "bst.tgz", source_license(lock, "blendedskilltalk")),
        PREFIXES["blendedskilltalk"],
        counters,
    )
    pools["abcd"] = collect_v2_rows(
        iter_abcd(raw_dir / "abcd" / "abcd_v1.1.json.gz", source_license(lock, "abcd")),
        PREFIXES["abcd"],
        counters,
    )
    pools["star"] = collect_v2_rows(
        iter_star(raw_dir / "star" / "star.zip", source_license(lock, "star")), PREFIXES["star"], counters
    )
    stats = {
        "tm2_dev_scenarios": sorted(dev_scenarios),
        "tm2_movie_dialogues_not_read_for_training": movie_dialogues,
        "pool_rows_by_source": {source: len(rows) for source, rows in sorted(pools.items())},
    }
    return pools, stats


def cap_dialogue_positions(rows: list[Any], seed: int, source: str, max_positions: int = 3) -> tuple[list[Any], int]:
    """Keep a stable random subset of positions from one dialogue, bounding long-context repetition."""
    if max_positions <= 0:
        raise ValueError("max_positions must be positive")
    ordered = sorted(rows, key=lambda row: (stable_int(seed, "teacher-dialogue-cap", source, row.key), row.key))
    counts: defaultdict[str, int] = defaultdict(int)
    kept_keys = set()
    for row in ordered:
        if counts[row.dialogue_id] >= max_positions:
            continue
        counts[row.dialogue_id] += 1
        kept_keys.add(row.key)
    kept = [row for row in rows if row.key in kept_keys]
    return kept, len(rows) - len(kept)


def prepare_teacher_pools(pools: dict[str, list[Any]], seed: int) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Apply the builder's target-quality and service-agent caps to candidate positions."""
    prepared = {}
    stats: dict[str, Any] = {"quality": {}, "agent_cap_sources": []}
    for source, rows in sorted(pools.items()):
        rows, quality, _examples = filter_v2_rows(rows)
        if source in SERVICE_SOURCE_NAMES:
            before = len(rows)
            rows = cap_agent_rows(rows, seed, source)
            if len(rows) != before:
                stats["agent_cap_sources"].append(source)
        prepared[source] = rows
        stats["quality"][source] = quality
    return prepared, stats


def select_teacher_seeds(
    pools: dict[str, list[Any]],
    *,
    seed: int,
    total_rows: int,
    everyday_share: float,
    excluded_dialogue_ids: set[str],
) -> tuple[list[ReplySeed], dict[str, Any]]:
    """Select deterministic candidate positions, after dropping every excluded dialogue."""
    if total_rows <= 0:
        raise ValueError("total_rows must be positive")
    if not 0.0 < everyday_share < 1.0:
        raise ValueError("everyday_share must be between 0 and 1")
    unexcluded: dict[str, list[Any]] = {}
    excluded_counts: dict[str, int] = {}
    for source, rows in sorted(pools.items()):
        kept = []
        excluded = 0
        for row in rows:
            if dialogue_is_excluded(_convert_seed(row), excluded_dialogue_ids):
                excluded += 1
                continue
            kept.append(row)
        unexcluded[source] = kept
        excluded_counts[source] = excluded

    dialogue_cap_dropped: dict[str, int] = {}
    for source, rows in list(unexcluded.items()):
        capped, dropped = cap_dialogue_positions(rows, seed, source, max_positions=3)
        unexcluded[source] = capped
        dialogue_cap_dropped[source] = dropped

    everyday_total = round(total_rows * everyday_share)
    service_total = total_rows - everyday_total
    everyday_pools = {source: unexcluded.get(source, []) for source in sorted(EVERYDAY_SOURCES)}
    service_pools = {source: unexcluded.get(source, []) for source in sorted(SERVICE_SOURCE_NAMES)}
    everyday_quotas = proportional_quotas(EVERYDAY_WEIGHTS, everyday_total)
    service_quotas = proportional_quotas(SERVICE_WEIGHTS, service_total)
    everyday_rows, everyday_stats = select_mixture(
        everyday_pools,
        everyday_quotas,
        seed,
        everyday_total,
        sorted(EVERYDAY_SOURCES),
    )
    service_rows, service_stats = select_mixture(
        service_pools,
        service_quotas,
        seed + 1,
        service_total,
        sorted(SERVICE_SOURCE_NAMES),
    )
    selected = stable_shuffle(seed, [*everyday_rows, *service_rows], "teacher-tranche")
    converted = [_convert_seed(row) for row in selected]
    stats = {
        "target_rows": total_rows,
        "selected_rows": len(converted),
        "everyday": everyday_stats,
        "service": service_stats,
        "excluded_dialogue_rows_dropped_by_source": excluded_counts,
        "excluded_dialogue_rows_dropped": sum(excluded_counts.values()),
        "dialogue_cap_rows_dropped_by_source": dialogue_cap_dropped,
        "dialogue_cap_rows_dropped": sum(dialogue_cap_dropped.values()),
        "dialogue_cap_max_positions": 3,
        "everyday_share": everyday_share,
        "everyday_quota": everyday_total,
        "service_quota": service_total,
    }
    return converted, stats


def generated_reply_quality_reason(seed: ReplySeed, reply: str) -> str | None:
    """Apply the builder's first-letter safety and shape checks to a teacher-written reply."""
    probe = RowSeed(
        source=seed.source,
        license_name=seed.license_name,
        group=seed.group,
        split="train",
        scenario_group=seed.scenario_group,
        dialogue_id=seed.dialogue_id,
        turn_index=seed.turn_index,
        target=reply,
        history=seed.history,
        letters="",
    )
    return first_letter_drop_reason(probe)


def write_selection_debug(path: Path, seeds: list[ReplySeed]) -> dict[str, Any]:
    rows = [
        {
            "key": seed.key,
            "source": seed.source,
            "dialogue_id": seed.dialogue_id,
            "turn_index": seed.turn_index,
            "speaker_role": seed.speaker_role,
        }
        for seed in seeds
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8"
    )
    return {"path": path.name, "rows": len(rows), "sha256": sha256_file(path), "bytes": path.stat().st_size}
