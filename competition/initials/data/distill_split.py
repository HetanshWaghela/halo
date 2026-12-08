"""Deterministic stratified splits of base-model replay rows."""

from collections import Counter
from typing import Any

from competition.initials.data.noise import stable_int

SPLIT_SEED = 42
SPLIT_SIZES = {"pilot5": 263, "pilot20": 1250}


def stratified_counts(counts: dict[str, int], target: int) -> dict[str, int]:
    total = sum(counts.values())
    if target == 0:
        return {source: 0 for source in counts}
    if total < target:
        raise ValueError(f"only {total} rows are available for a split of {target}")
    quotas = {source: counts[source] * target / total for source in counts}
    result = {source: int(value) for source, value in quotas.items()}
    remaining = target - sum(result.values())
    order = sorted(quotas, key=lambda source: (-(quotas[source] - result[source]), source))
    for source in order[:remaining]:
        result[source] += 1
    return result


def stratified_split(rows: list[dict[str, Any]], seed: int, target: int) -> list[dict[str, Any]]:
    counts = Counter(str(row["meta"]["source"]) for row in rows)
    wanted = stratified_counts(dict(counts), target)
    selected_ids = set()
    for source, count in sorted(wanted.items()):
        subset = [row for row in rows if row["meta"]["source"] == source]
        subset.sort(key=lambda row: (stable_int(seed, "general-sd-split", source, row["id"]), row["id"]))
        selected_ids.update(str(row["id"]) for row in subset[:count])
    return [row for row in rows if str(row["id"]) in selected_ids]
