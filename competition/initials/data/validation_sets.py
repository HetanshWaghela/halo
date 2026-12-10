"""Build seeded whole-dialogue validation holdouts from the training-side pool."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from competition.initials.common.letters import slots_match
from competition.initials.data.build import row_object, sha256_file, word_count, write_json_document, write_rows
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
from competition.initials.data.contamination import normalize_words, unique_token_sets, wording_label
from competition.initials.data.exclusions import dialogue_key, write_dialogue_exclusions
from competition.initials.data.noise import stable_int

VALIDATION_DATA_VERSION = 3
MAX_ROWS_PER_DIALOGUE = 2
VALIDATION_SETS = ("gate300", "val-everyday", "val-long", "val-short")
LENGTH_BUCKETS = ((1, 3), (4, 9), (10, 25))


@dataclass(frozen=True)
class ValidationQuota:
    name: str
    count: int
    domain: str
    min_words: int
    max_words: int


@dataclass(frozen=True)
class ValidationSpec:
    name: str
    quotas: tuple[ValidationQuota, ...]

    @property
    def rows(self) -> int:
        return sum(quota.count for quota in self.quotas)


def validation_domain(source: str) -> str:
    if source in SERVICE_SOURCES:
        return "service"
    if source.startswith("aac-"):
        return "aac"
    return "everyday"


def domain_matches(domain: str, wanted: str) -> bool:
    if wanted == "any":
        return True
    if wanted == "aac-everyday":
        return domain in {"aac", "everyday"}
    return domain == wanted


def quota_matches(row: V2Seed, quota: ValidationQuota) -> bool:
    words = word_count(row.target)
    return quota.min_words <= words <= quota.max_words and domain_matches(validation_domain(row.source), quota.domain)


def validation_specs() -> dict[str, ValidationSpec]:
    gate_quotas = []
    for domain, short, middle, long_count in (
        ("service", 37, 75, 38),
        ("aac", 19, 38, 19),
        ("everyday", 19, 37, 18),
    ):
        gate_quotas.extend(
            (
                ValidationQuota(f"{domain}:1-3", short, domain, 1, 3),
                ValidationQuota(f"{domain}:4-9", middle, domain, 4, 9),
                ValidationQuota(f"{domain}:10-25", long_count, domain, 10, 25),
            )
        )
    return {
        "gate300": ValidationSpec("gate300", tuple(gate_quotas)),
        "val-everyday": ValidationSpec(
            "val-everyday", (ValidationQuota("aac-everyday:1-25", 1_000, "aac-everyday", 1, 25),)
        ),
        "val-long": ValidationSpec("val-long", (ValidationQuota("any:13-25", 1_000, "any", 13, 25),)),
        "val-short": ValidationSpec("val-short", (ValidationQuota("any:1-12", 1_500, "any", 1, 12),)),
    }


def evaluation_dialogue_keys(evaluation_inputs) -> set[tuple[str, str]]:
    keys = set()
    for rows in (
        evaluation_inputs.tm2_dev,
        evaluation_inputs.dev_selected,
        evaluation_inputs.tm1_test,
        evaluation_inputs.tm3_test,
        evaluation_inputs.imagine_test,
    ):
        for row in rows:
            keys.add(dialogue_key(row.source, row.dialogue_id))
    for rows in (
        evaluation_inputs.turk_uncorrected_rows,
        evaluation_inputs.turk_corrected_rows,
        evaluation_inputs.tm1_cai_rows,
    ):
        for row in rows:
            meta = row.get("meta") or {}
            if meta.get("source") and meta.get("dialogue_id"):
                keys.add(dialogue_key(str(meta["source"]), str(meta["dialogue_id"])))
    return keys


def load_ceiling_row_ids(paths: list[Path]) -> tuple[set[str], dict[str, str]]:
    row_ids = set()
    file_hashes = {}
    for path in paths:
        file_hashes[path.name] = sha256_file(path)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row_ids.add(str(json.loads(line)["id"]))
    return row_ids, file_hashes


def contains_word_sequence(text: str, phrase: str) -> bool:
    words = text.split()
    needle = phrase.split()
    if not needle or len(needle) > len(words):
        return False
    return any(words[index : index + len(needle)] == needle for index in range(len(words) - len(needle) + 1))


def primary_rejection_reason(
    row: V2Seed,
    test_texts: set[str],
    test_variants: list[frozenset[str]],
    test_index: dict[str, list[int]],
) -> str | None:
    if not slots_match(row.target, row.letters) or not any(part.isalnum() for part in row.letters.split()):
        return "letter_checker_unrepresentable"
    if not row.history:
        return "empty_context"
    normalized_target = normalize_words(row.target)
    target_words = len(normalized_target.split())
    context_texts = [normalize_words(text) for _, text in row.history]
    if normalized_target and any(
        normalized_target == context or (target_words > 1 and contains_word_sequence(context, normalized_target))
        for context in context_texts
    ):
        return "target_copies_context"
    _wording, near = wording_label(row.target, test_texts, test_variants, test_index)
    if normalized_target in test_texts:
        return "test_panel_exact_target"
    if near:
        return "test_panel_near_duplicate"
    return None


def collect_candidate_groups(
    pools: dict[str, list[V2Seed]],
    forbidden_dialogues: set[tuple[str, str]],
    test_texts: set[str],
) -> tuple[dict[tuple[str, str], list[V2Seed]], dict]:
    normalized_test_texts = {normalize_words(text) for text in test_texts if normalize_words(text)}
    test_variants, test_index = unique_token_sets(normalized_test_texts)
    groups: dict[tuple[str, str], list[V2Seed]] = defaultdict(list)
    rejection_counts: Counter = Counter()
    rows_by_source = Counter()
    eligible_by_source = Counter()
    rows_rejected = 0
    forbidden_rows = 0
    considered_dialogues = set()
    for source, rows in sorted(pools.items()):
        for row in rows:
            rows_by_source[source] += 1
            key = dialogue_key(row.source, row.dialogue_id)
            considered_dialogues.add(key)
            if key in forbidden_dialogues:
                forbidden_rows += 1
                continue
            reason = primary_rejection_reason(row, normalized_test_texts, test_variants, test_index)
            if reason is not None:
                rejection_counts[reason] += 1
                rows_rejected += 1
                continue
            groups[key].append(row)
            eligible_by_source[source] += 1
    return dict(groups), {
        "rows_considered": sum(rows_by_source.values()),
        "rows_considered_by_source": dict(sorted(rows_by_source.items())),
        "dialogues_considered": len(considered_dialogues),
        "rows_skipped_forbidden_dialogue": forbidden_rows,
        "rows_rejected": rows_rejected,
        "rejections_by_reason": dict(sorted(rejection_counts.items())),
        "rows_eligible": sum(len(rows) for rows in groups.values()),
        "rows_eligible_by_source": dict(sorted(eligible_by_source.items())),
        "dialogues_eligible": len(groups),
        "test_panel_unique_normalized_targets": len(normalized_test_texts),
    }


def ordered_dialogue_keys(
    groups: dict[tuple[str, str], list[V2Seed]], seed: int, set_name: str
) -> list[tuple[str, str]]:
    return sorted(
        groups,
        key=lambda key: (stable_int(seed, "validation-dialogue", set_name, key[0], key[1]), key),
    )


def ordered_rows(rows: list[V2Seed], seed: int, set_name: str) -> list[V2Seed]:
    return sorted(
        rows,
        key=lambda row: (stable_int(seed, "validation-row", set_name, row.source, row.key), row.key),
    )


def select_rows_for_spec(
    groups: dict[tuple[str, str], list[V2Seed]],
    spec: ValidationSpec,
    seed: int,
    used_dialogues: set[tuple[str, str]],
    max_rows_per_dialogue: int = MAX_ROWS_PER_DIALOGUE,
) -> tuple[list[V2Seed], dict]:
    selected = []
    selected_row_keys = set()
    dialogue_use: Counter = Counter()
    quota_counts = {}
    dialogue_order = ordered_dialogue_keys(groups, seed, spec.name)
    for quota in spec.quotas:
        quota_rows = []
        for key in dialogue_order:
            if key in used_dialogues or dialogue_use[key] >= max_rows_per_dialogue:
                continue
            eligible = [
                row
                for row in groups[key]
                if quota_matches(row, quota) and (row.source, row.key) not in selected_row_keys
            ]
            if not eligible:
                continue
            capacity = min(
                max_rows_per_dialogue - dialogue_use[key],
                quota.count - len(quota_rows),
                len(eligible),
            )
            if capacity <= 0:
                continue
            chosen = ordered_rows(eligible, seed, spec.name)[:capacity]
            quota_rows.extend(chosen)
            dialogue_use[key] += len(chosen)
            for row in chosen:
                selected_row_keys.add((row.source, row.key))
            if len(quota_rows) == quota.count:
                break
        if len(quota_rows) != quota.count:
            raise RuntimeError(f"{spec.name} quota {quota.name} has {len(quota_rows)} rows, expected {quota.count}")
        quota_counts[quota.name] = len(quota_rows)
        selected.extend(quota_rows)
    used_dialogues.update(key for key, count in dialogue_use.items() if count)
    return selected, {
        "quota_counts": quota_counts,
        "dialogues_used": len(dialogue_use),
        "rows_per_dialogue": dict(sorted(Counter(dialogue_use.values()).items())),
    }


def validation_row_object(row: V2Seed, panel: str) -> dict:
    heldout = replace(row, split="validation")
    row_id = f"val-{panel}-{row.key}-clean"
    output = row_object(heldout, row.letters, "clean", row_id, panel, "new", False)
    output["meta"]["validation_domain"] = validation_domain(row.source)
    output["meta"]["validation_domain_group"] = (
        "service" if validation_domain(row.source) == "service" else "aac-everyday"
    )
    output["meta"]["heldout_dialogue"] = True
    output["meta"]["target_words"] = word_count(row.target)
    return output


def length_bucket(words: int) -> str:
    for start, end in LENGTH_BUCKETS:
        if start <= words <= end:
            return f"{start}-{end}"
    return "other"


def panel_stats(rows: list[dict]) -> dict:
    by_domain = Counter()
    by_domain_group = Counter()
    by_length = Counter()
    word_histogram = Counter()
    by_source = Counter()
    by_domain_length = defaultdict(Counter)
    dialogues = set()
    per_dialogue = Counter()
    for row in rows:
        meta = row["meta"]
        by_domain[str(meta["validation_domain"])] += 1
        by_domain_group[str(meta["validation_domain_group"])] += 1
        words = int(meta["target_words"])
        bucket = length_bucket(words)
        by_length[bucket] += 1
        by_domain_length[str(meta["validation_domain"])][bucket] += 1
        word_histogram[str(words)] += 1
        by_source[str(meta["source"])] += 1
        key = (str(meta["source"]), str(meta["dialogue_id"]))
        dialogues.add(key)
        per_dialogue[key] += 1
    return {
        "rows": len(rows),
        "unique_dialogues": len(dialogues),
        "max_rows_per_dialogue": max(per_dialogue.values(), default=0),
        "by_domain": dict(sorted(by_domain.items())),
        "by_domain_group": dict(sorted(by_domain_group.items())),
        "by_length_bucket": dict(sorted(by_length.items())),
        "by_domain_and_length_bucket": {
            domain: dict(sorted(counts.items())) for domain, counts in sorted(by_domain_length.items())
        },
        "rows_1_to_12_words": sum(count for words, count in word_histogram.items() if int(words) <= 12),
        "rows_13_plus_words": sum(count for words, count in word_histogram.items() if int(words) >= 13),
        "by_target_words": dict(sorted(word_histogram.items(), key=lambda item: int(item[0]))),
        "by_source": dict(sorted(by_source.items())),
    }


def write_text_lines(path: Path, lines: list[str]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(f"{line}\n" for line in lines).encode("utf-8")
    path.write_bytes(payload)
    return {
        "path": path.name,
        "rows": len(lines),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def quota_matches_meta(meta: dict, quota: ValidationQuota) -> bool:
    words = int(meta["target_words"])
    return quota.min_words <= words <= quota.max_words and domain_matches(str(meta["validation_domain"]), quota.domain)


def validate_rows_match_spec(rows: list[dict], spec: ValidationSpec) -> None:
    actual = Counter()
    for row in rows:
        matches = [quota.name for quota in spec.quotas if quota_matches_meta(row["meta"], quota)]
        if len(matches) != 1:
            raise ValueError(f"{spec.name}: row {row['id']} matches {len(matches)} quotas")
        actual[matches[0]] += 1
    expected = {quota.name: quota.count for quota in spec.quotas}
    if dict(actual) != expected:
        raise ValueError(f"{spec.name}: quota counts {dict(actual)} differ from expected {expected}")


def validate_written_panel(path: Path, spec: ValidationSpec) -> None:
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
    if rows != spec.rows:
        raise ValueError(f"{path}: wrote {rows} rows, expected {spec.rows}")


def resolve_code_commit() -> str:
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def build_validation_sets(
    cache: Path,
    output: Path,
    seed: int = SEED,
    ceiling_id_files: list[Path] | None = None,
    code_commit: str | None = None,
) -> dict:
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
    groups, candidate_stats = collect_candidate_groups(prepared.pools, forbidden_dialogues, test_texts)
    del pools, prepared
    ceiling_row_ids, ceiling_file_hashes = load_ceiling_row_ids(ceiling_id_files or [])

    output.mkdir(parents=True, exist_ok=True)
    specs = validation_specs()
    used_dialogues: set[tuple[str, str]] = set()
    file_infos = {}
    stats_by_set = {}
    selection_by_set = {}
    all_selected_rows = []
    rows_by_set = {}
    for name in VALIDATION_SETS:
        spec = specs[name]
        selected, selection_stats = select_rows_for_spec(groups, spec, seed, used_dialogues)
        rows = [validation_row_object(row, name) for row in selected]
        validate_rows_match_spec(rows, spec)
        if any(dialogue_key(row["meta"]["source"], row["meta"]["dialogue_id"]) in forbidden_dialogues for row in rows):
            raise RuntimeError(f"{name}: selected a forbidden evaluation dialogue")
        rows.sort(key=lambda row: row["id"])
        if ceiling_row_ids & {row["id"] for row in rows}:
            raise RuntimeError(f"{name}: selected a ceiling row id")
        info = write_rows(output / f"{name}.jsonl", rows)
        validate_written_panel(output / f"{name}.jsonl", spec)
        file_infos[f"{name}.jsonl"] = info
        stats_by_set[name] = panel_stats(rows)
        selection_by_set[name] = selection_stats
        rows_by_set[name] = rows
        all_selected_rows.extend(rows)

    seen_dialogues = set()
    for name in VALIDATION_SETS:
        keys = {dialogue_key(row["meta"]["source"], row["meta"]["dialogue_id"]) for row in rows_by_set[name]}
        overlap = seen_dialogues & keys
        if overlap:
            raise RuntimeError(f"{name}: shares dialogues with an earlier validation set: {sorted(overlap)[:3]}")
        seen_dialogues.update(keys)

    validation_dialogues = sorted(
        {dialogue_key(row["meta"]["source"], row["meta"]["dialogue_id"]) for row in all_selected_rows}
    )
    write_dialogue_exclusions(output / "exclude-dialogue-ids.txt", validation_dialogues)
    dialogue_payload = (output / "exclude-dialogue-ids.txt").read_bytes()
    dialogue_info = {
        "path": "exclude-dialogue-ids.txt",
        "rows": len(validation_dialogues),
        "sha256": hashlib.sha256(dialogue_payload).hexdigest(),
        "bytes": len(dialogue_payload),
    }
    target_texts = sorted({normalize_words(row["messages"][-1]["content"]) for row in all_selected_rows})
    target_info = write_text_lines(output / "exclude-target-texts.txt", target_texts)
    file_infos["exclude-dialogue-ids.txt"] = dialogue_info
    file_infos["exclude-target-texts.txt"] = target_info

    manifest = {
        "schema": 1,
        "seed": seed,
        "code_commit": code_commit or resolve_code_commit(),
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
            "gate300_aac_everyday_half": "76 AAC rows and 74 everyday rows, summing to the required 150",
            "val_short_length": "1 to 12 words",
        },
        "selection_rule": {
            "unit": "whole source-native dialogues",
            "sets_are_dialogue_disjoint": True,
            "max_rows_per_dialogue_per_set": MAX_ROWS_PER_DIALOGUE,
            "order": "sha256 ordering under the fixed seed",
        },
        "candidate_pool": candidate_stats,
        "forbidden_inputs": {
            "evaluation_dialogue_keys": len(forbidden_dialogues),
            "ceiling_row_ids": len(ceiling_row_ids),
            "ceiling_id_file_sha256": dict(sorted(ceiling_file_hashes.items())),
        },
        "sets": stats_by_set,
        "selection": selection_by_set,
        "exclusion_file_formats": {
            "exclude-dialogue-ids.txt": "source<TAB>dialogue_id, one per line, comment lines start with #",
            "exclude-target-texts.txt": "normalized target text, one per line",
        },
        "files": file_infos,
    }
    manifest_info = write_json_document(output / "MANIFEST.json", manifest)
    manifest["manifest_file"] = manifest_info
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen validation holdout panels")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--ceiling-id-file", type=Path, action="append", default=[])
    parser.add_argument("--code-commit", default=None)
    args = parser.parse_args()
    manifest = build_validation_sets(
        args.cache,
        args.output,
        seed=args.seed,
        ceiling_id_files=args.ceiling_id_file,
        code_commit=args.code_commit,
    )
    for name in VALIDATION_SETS:
        stats = manifest["sets"][name]
        print(f"set {name} rows={stats['rows']} dialogues={stats['unique_dialogues']}")
    print(f"excluded-dialogues {manifest['files']['exclude-dialogue-ids.txt']['rows']}")
    print(f"excluded-target-texts {manifest['files']['exclude-target-texts.txt']['rows']}")
    print(f"manifest {manifest['manifest_file']['sha256']}")


if __name__ == "__main__":
    main()
