"""Stratified typing-row sampler with dialogue and normalized-target exclusions."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from competition.initials.data.contamination import normalize_words

ROWS = 14_336
SEED = 20261211
SERVICE_LONG_MIN_WORDS = 13


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def word_count(text: str) -> int:
    return len(normalize_words(text).split())


def target_text(row: dict) -> str:
    return row["messages"][-1]["content"]


def load_dialogue_exclusions(path: Path) -> set[tuple[str, str]]:
    excluded = set()
    with open(path, encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            source, separator, dialogue_id = line.partition("\t")
            if not separator or not source or not dialogue_id or "\t" in dialogue_id:
                raise ValueError(f"{path}:{line_number}: expected 'source<TAB>dialogue_id'")
            excluded.add((source, dialogue_id))
    return excluded


def load_target_texts(path: Path) -> set[str]:
    targets = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.rstrip("\n")
            if text and not text.startswith("#"):
                targets.add(text)
    return targets


def largest_remainder_counts(weights: dict[str, int], total: int) -> tuple[dict[str, int], dict[str, float]]:
    exact = {key: total * weight / sum(weights.values()) for key, weight in weights.items()}
    counts = {key: int(value) for key, value in exact.items()}
    remainder = total - sum(counts.values())
    order = sorted(weights, key=lambda key: (-(exact[key] - counts[key]), key))
    for key in order[:remainder]:
        counts[key] += 1
    return counts, exact


def integerize_long_quotas(
    ideal: dict[str, float], upper: dict[str, int], lower: dict[str, int], total: int
) -> dict[str, int]:
    if sum(lower.values()) > total or sum(upper.values()) < total:
        raise ValueError("no feasible long/input-form allocation")
    quotas = dict(lower)
    remaining = total - sum(quotas.values())
    while remaining:
        best = None
        best_score = None
        for key in sorted(ideal):
            if quotas[key] >= upper[key]:
                continue
            score = ideal[key] - quotas[key]
            if best is None or score > best_score or (score == best_score and key < best):
                best = key
                best_score = score
        if best is None:
            raise ValueError("no feasible long/input-form allocation")
        quotas[best] += 1
        remaining -= 1
    return quotas


def choose_cell_entries(entries: list[tuple[int, int, str]], count: int, seed: int, label: str):
    if count > len(entries):
        raise ValueError(f"not enough rows in {label}: need {count}, have {len(entries)}")
    chosen_positions = set(random.Random(seed).sample(range(len(entries)), count))
    return [entry for index, entry in enumerate(entries) if index in chosen_positions]


def exclusion_key(row: dict) -> tuple[str, str]:
    meta = row["meta"]
    return str(meta.get("source", "")), str(meta.get("dialogue_id", ""))


def count_output_overlaps(
    output_path: Path, dialogue_exclusions: set[tuple[str, str]], target_exclusions: set[str]
) -> dict:
    rows = 0
    dialogue_rows = 0
    target_rows = 0
    dialogues = set()
    targets = set()
    with open(output_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            key = exclusion_key(row)
            normalized_target = normalize_words(target_text(row))
            if key in dialogue_exclusions:
                dialogue_rows += 1
                dialogues.add(key)
            if normalized_target in target_exclusions:
                target_rows += 1
                targets.add(normalized_target)
    return {
        "rows": rows,
        "excluded_dialogue_rows": dialogue_rows,
        "excluded_distinct_dialogues": len(dialogues),
        "excluded_target_rows": target_rows,
        "excluded_distinct_targets": len(targets),
    }


def make_rows(
    train_path: Path,
    v3_manifest_path: Path,
    dialogue_exclusion_path: Path,
    target_exclusion_path: Path,
    output_path: Path,
    manifest_output_path: Path,
    rows: int = ROWS,
    seed: int = SEED,
) -> dict:
    train_path = Path(train_path)
    v3_manifest_path = Path(v3_manifest_path)
    dialogue_exclusion_path = Path(dialogue_exclusion_path)
    target_exclusion_path = Path(target_exclusion_path)
    output_path = Path(output_path)
    manifest_output_path = Path(manifest_output_path)
    dialogue_exclusions = load_dialogue_exclusions(dialogue_exclusion_path)
    target_exclusions = load_target_texts(target_exclusion_path)
    v3_manifest = json.loads(v3_manifest_path.read_text(encoding="utf-8"))
    v3_form_counts = v3_manifest["input_form_counts"]
    desired_form_counts, exact_form_counts = largest_remainder_counts(v3_form_counts, rows)

    cells = defaultdict(list)
    stats = Counter()
    offset = 0
    with open(train_path, "rb") as handle:
        for line in handle:
            stats["input_rows"] += 1
            row = json.loads(line)
            meta = row["meta"]
            text = target_text(row)
            normalized_target = normalize_words(text)
            long = word_count(text) >= SERVICE_LONG_MIN_WORDS
            stats["input_long_rows"] += long
            key = exclusion_key(row)
            dialogue_excluded = key in dialogue_exclusions
            target_excluded = normalized_target in target_exclusions
            stats["excluded_dialogue_rows"] += dialogue_excluded
            stats["excluded_target_rows"] += target_excluded
            stats["excluded_either_rows"] += dialogue_excluded or target_excluded
            stats["excluded_both_rows"] += dialogue_excluded and target_excluded
            stats["excluded_dialogue_long_rows"] += dialogue_excluded and long
            stats["excluded_target_long_rows"] += target_excluded and long
            stats["excluded_either_long_rows"] += (dialogue_excluded or target_excluded) and long
            offset += len(line)
            if dialogue_excluded or target_excluded:
                continue
            stats["eligible_rows"] += 1
            stats["eligible_long_rows"] += long
            cells[(meta["noise"], long)].append((offset - len(line), len(line), row["id"]))

    eligible_rows = stats["eligible_rows"]
    if not eligible_rows:
        raise ValueError("no eligible rows remain after exclusions")
    input_long_share = stats["input_long_rows"] / stats["input_rows"]
    eligible_long_share = stats["eligible_long_rows"] / eligible_rows
    desired_long = int(round(rows * input_long_share))
    upper_long = {}
    lower_long = {}
    weight_long = {}
    for form, desired_total in desired_form_counts.items():
        long_available = len(cells[(form, True)])
        short_available = len(cells[(form, False)])
        upper_long[form] = min(desired_total, long_available)
        lower_long[form] = max(0, desired_total - short_available)
        empirical_long_share = long_available / max(1, long_available + short_available)
        weight_long[form] = desired_total * empirical_long_share
    weight_total = sum(weight_long.values())
    if weight_total <= 0:
        raise ValueError("no eligible long rows remain after exclusions")
    ideal_long = {form: desired_long * weight / weight_total for form, weight in weight_long.items()}
    long_quotas = integerize_long_quotas(ideal_long, upper_long, lower_long, desired_long)

    selected = []
    cell_counts = {}
    for form in sorted(desired_form_counts):
        for long in (False, True):
            want = long_quotas[form] if long else desired_form_counts[form] - long_quotas[form]
            cell_entries = cells[(form, long)]
            label = f"{form}-seed-{seed}-{'long' if long else 'short'}"
            cell_seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
            picked = choose_cell_entries(cell_entries, want, cell_seed, label)
            cell_counts[f"{form}:{'13+' if long else '1-12'}"] = len(picked)
            selected.extend(picked)
    random.Random(seed).shuffle(selected)

    digest = hashlib.sha256()
    written = 0
    output_counts = Counter()
    output_long = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(train_path, "rb") as source, open(output_path, "wb") as output:
        for offset, _length, _row_id in selected:
            source.seek(offset)
            line = source.readline()
            row = json.loads(line)
            output_counts[row["meta"]["noise"]] += 1
            output_long += word_count(target_text(row)) >= SERVICE_LONG_MIN_WORDS
            output.write(line)
            digest.update(line)
            written += 1
    output_sha256 = digest.hexdigest()

    overlap = count_output_overlaps(output_path, dialogue_exclusions, target_exclusions)
    output_form_shares = {form: count / written for form, count in sorted(output_counts.items())}
    manifest = {
        "seed": seed,
        "rows_requested": rows,
        "rows_written": written,
        "sha256": output_sha256,
        "bytes": output_path.stat().st_size,
        "input_train": str(train_path),
        "input_train_sha256": sha256_file(train_path),
        "v3_manifest": str(v3_manifest_path),
        "dialogue_exclusion_file": str(dialogue_exclusion_path),
        "dialogue_exclusion_file_sha256": sha256_file(dialogue_exclusion_path),
        "target_exclusion_file": str(target_exclusion_path),
        "target_exclusion_file_sha256": sha256_file(target_exclusion_path),
        "excluded_dialogues": len(dialogue_exclusions),
        "excluded_target_texts": len(target_exclusions),
        "input_rows": stats["input_rows"],
        "excluded_dialogue_rows_in_input": stats["excluded_dialogue_rows"],
        "excluded_target_rows_in_input": stats["excluded_target_rows"],
        "excluded_either_rows_in_input": stats["excluded_either_rows"],
        "excluded_both_rows_in_input": stats["excluded_both_rows"],
        "excluded_dialogue_long_rows_in_input": stats["excluded_dialogue_long_rows"],
        "excluded_target_long_rows_in_input": stats["excluded_target_long_rows"],
        "excluded_either_long_rows_in_input": stats["excluded_either_long_rows"],
        "eligible_rows": eligible_rows,
        "eligible_long_rows": stats["eligible_long_rows"],
        "input_long_rows": stats["input_long_rows"],
        "input_long_share": input_long_share,
        "eligible_long_share": eligible_long_share,
        "target_long_rows": desired_long,
        "output_long_rows": output_long,
        "output_long_share": output_long / written,
        "v3_input_form_counts": dict(sorted(v3_form_counts.items())),
        "v3_input_form_exact_unrounded_counts_at_rows": dict(sorted(exact_form_counts.items())),
        "target_input_form_counts": dict(sorted(desired_form_counts.items())),
        "output_input_form_counts": dict(sorted(output_counts.items())),
        "output_input_form_shares": output_form_shares,
        "stratified_cell_counts": dict(sorted(cell_counts.items())),
        "excluded_dialogue_rows_in_output": overlap["excluded_dialogue_rows"],
        "excluded_distinct_dialogues_in_output": overlap["excluded_distinct_dialogues"],
        "excluded_target_rows_in_output": overlap["excluded_target_rows"],
        "excluded_distinct_targets_in_output": overlap["excluded_distinct_targets"],
        "ordering": "cell-stratified deterministic sample, then seed shuffle",
    }
    manifest_output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample stratified typing rows with combined validation exclusions")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--v3-manifest", required=True, type=Path)
    parser.add_argument("--exclude-dialogues", required=True, type=Path)
    parser.add_argument("--exclude-targets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = make_rows(
        args.train,
        args.v3_manifest,
        args.exclude_dialogues,
        args.exclude_targets,
        args.output,
        args.manifest,
        rows=args.rows,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
