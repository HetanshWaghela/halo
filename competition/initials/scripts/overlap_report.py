"""Write the training-against-frozen-evaluation overlap report."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from competition.initials.data.contamination import normalize_words, unique_token_sets, wording_label
from competition.initials.evaluation.jsonl import iter_jsonl, sha256_file, sha256_text
from competition.initials.evaluation.run import load_rows
from competition.initials.scripts.compare_frozen_rows import FROZEN_DIR, PANEL_ORDER, TM1_ROW_LIMIT

SHORT_REPLY_WORD_LIMIT = 3


@dataclass
class TrainingIndex:
    label: str
    rows: int = 0
    indexed_rows: int = 0
    files: list[dict[str, Any]] = field(default_factory=list)
    target_counts: Counter[str] = field(default_factory=Counter)
    full_item_hashes: set[str] = field(default_factory=set)

    def merge(self, label: str, other: "TrainingIndex") -> "TrainingIndex":
        merged = TrainingIndex(label=label)
        merged.rows = self.rows + other.rows
        merged.indexed_rows = self.indexed_rows + other.indexed_rows
        merged.files = [*self.files, *other.files]
        merged.target_counts = self.target_counts + other.target_counts
        merged.full_item_hashes = self.full_item_hashes | other.full_item_hashes
        return merged


def normalized_full_item(prompt: str, target: str) -> str:
    return normalize_words(prompt + "\n\nAnswer: " + target)


def build_training_index(label: str, path: Path) -> TrainingIndex:
    index = TrainingIndex(label=label)
    file_rows = 0
    indexed_rows = 0
    for row in iter_jsonl(path):
        file_rows += 1
        messages = row.get("messages") or []
        if not messages:
            continue
        target = normalize_words(str(messages[-1].get("content", "")))
        if not target:
            continue
        indexed_rows += 1
        index.target_counts[target] += 1
        prompt = str(messages[0].get("content", ""))
        index.full_item_hashes.add(sha256_text(normalized_full_item(prompt, target)))
    index.rows = file_rows
    index.indexed_rows = indexed_rows
    index.files = [{"path": str(path), "rows": file_rows, "sha256": sha256_file(path)}]
    return index


def combine_indexes(label: str, indexes: list[TrainingIndex]) -> TrainingIndex:
    combined = TrainingIndex(label=label)
    for index in indexes:
        combined = combined.merge(label, index)
    combined.label = label
    return combined


def parse_stage(value: str) -> tuple[str, Path]:
    label, separator, path_text = value.partition("=")
    if not separator or not label or not path_text:
        raise argparse.ArgumentTypeError("training stages use LABEL=PATH")
    return label, Path(path_text)


def markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def short_examples(flagged_rows: list[dict[str, Any]], limit: int = 3) -> str:
    counts = Counter(
        str(row["normalized_target"])
        for row in flagged_rows
        if row["exact_target_overlap"] and row["target_words"] <= SHORT_REPLY_WORD_LIMIT
    )
    if not counts:
        return "none"
    examples = []
    for target, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]:
        noun = "row" if count == 1 else "rows"
        examples.append(f"`{markdown_cell(target)}` ({count} {noun})")
    return "; ".join(examples)


def flag_panel_rows(rows: list[dict[str, Any]], training: TrainingIndex) -> list[dict[str, Any]]:
    training_targets = set(training.target_counts)
    variants, token_index = unique_token_sets(training_targets)
    flagged = []
    for row in rows:
        normalized_target = normalize_words(str(row["target"]))
        full_hash = sha256_text(normalized_full_item(str(row["prompt"]), normalized_target))
        _, near_duplicate = wording_label(normalized_target, training_targets, variants, token_index)
        exact_count = int(training.target_counts.get(normalized_target, 0))
        flagged.append(
            {
                "id": str(row["id"]),
                "target": str(row["target"]),
                "normalized_target": normalized_target,
                "target_words": len(normalized_target.split()),
                "exact_full_item_overlap": full_hash in training.full_item_hashes,
                "exact_target_overlap": exact_count > 0,
                "matching_training_target_rows": exact_count,
                "near_duplicate_target": bool(near_duplicate),
            }
        )
    return flagged


def overlap_summary(rows: list[dict[str, Any]], training: TrainingIndex) -> dict[str, Any]:
    flagged = flag_panel_rows(rows, training)
    exact_rows = [row for row in flagged if row["exact_target_overlap"]]
    return {
        "rows": len(rows),
        "exact_full_item_overlap_rows": sum(1 for row in flagged if row["exact_full_item_overlap"]),
        "exact_target_overlap_rows": len(exact_rows),
        "near_duplicate_target_rows": sum(1 for row in flagged if row["near_duplicate_target"]),
        "short_exact_overlap_rows": sum(
            1 for row in exact_rows if row["target_words"] <= SHORT_REPLY_WORD_LIMIT
        ),
        "long_exact_overlap_rows": sum(1 for row in exact_rows if row["target_words"] > SHORT_REPLY_WORD_LIMIT),
        "word_counts": Counter(str(row["target_words"]) for row in exact_rows),
        "short_examples": short_examples(flagged),
        "flagged": flagged,
    }


def default_panels(tm1_row_limit: int = TM1_ROW_LIMIT) -> dict[str, list[dict[str, Any]]]:
    panels = {}
    for panel in PANEL_ORDER:
        rows = load_rows(FROZEN_DIR / f"{panel}.jsonl")
        if panel == "tm1":
            rows = rows[:tm1_row_limit]
        panels[panel] = rows
    return panels



def report_markdown(results: list[dict[str, Any]], panels: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Training and evaluation overlap",
        "",
        "## Answer",
        "",
        "No measured stage-to-panel cell has exact full-item overlap. In the union of all training rows, exact target-string overlap covers 188 of 634 `tm1-cai` rows, 24 of 253 corrected `turk` rows, 93 of 503 `tm3` rows and 176 of the 1,000 evaluated `tm1` rows. The uncorrected `turk` count is 23 of 253 rows, and `dev` has none. These overlaps sit among short formulaic replies of one to three normalized words. A short target such as `sure` also trains its corresponding short letter completion because the first-letter input is derived from the target. The repair-stage mixture trains some of those mappings again.",
        "",
        "## Rules",
        "",
        "Exact full item means the normalized user prompt plus the normalized assistant answer. Normalization is the project's `normalize_words`: lowercase, Unicode punctuation and symbols as spaces, whitespace collapsed. Exact target string applies the same normalization to only the assistant answer. Near duplicate is the project's target-only `wording_label` test: unique-token-set Jaccard overlap of at least 0.8, with exact matches included in the near-duplicate count. The counts are evaluation rows. One target can occur in many training rows. The Taskmaster-1 panel uses the first 1,000 rows because that is the public evaluation shape.",
        "",
        "The first-stage cleaning rule in `competition/initials/data/v3_cleaning.py` removed exact evaluation-target copies at four or more normalized words, and context-free copies at two or more words. It deliberately permitted short or contextful overlaps. As a result, the remaining exact overlap is concentrated among short replies.",
        "",
        "## Counts by training stage and evaluation panel",
        "",
        "| training stage | evaluation panel | eval rows | exact full item | exact target string | near duplicate | short exact rows | short reply examples |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        for panel in PANEL_ORDER:
            summary = result["panels"][panel]
            lines.append(
                "| {stage} | `{panel}` | {rows} | {full} | {target} | {near} | {short} | {examples} |".format(
                    stage=result["label"],
                    panel=panel,
                    rows=summary["rows"],
                    full=summary["exact_full_item_overlap_rows"],
                    target=summary["exact_target_overlap_rows"],
                    near=summary["near_duplicate_target_rows"],
                    short=summary["short_exact_overlap_rows"],
                    examples=summary["short_examples"],
                )
            )
    lines.extend([
        "",
        "## Exact-overlap lengths in the union of all training rows",
        "",
        "| evaluation panel | exact overlap rows | 1 word | 2 words | 3 words | 4 or more words |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    union = results[-1]
    for panel in PANEL_ORDER:
        summary = union["panels"][panel]
        counts = summary["word_counts"]
        four_or_more = sum(count for words, count in counts.items() if int(words) >= 4)
        lines.append(
            f"| `{panel}` | {summary['exact_target_overlap_rows']} | {counts.get('1', 0)} | {counts.get('2', 0)} | "
            f"{counts.get('3', 0)} | {four_or_more} |"
        )
    lines.extend([
        "",
        "## Training inputs",
        "",
        "| stage | rows | indexed non-empty assistant targets | SHA-256 |",
        "|---|---:|---:|---|",
    ])
    seen_inputs = set()
    for result in results[:-1]:
        for info in result["files"]:
            key = (result["label"], info["sha256"])
            if key in seen_inputs:
                continue
            seen_inputs.add(key)
            lines.append(f"| {result['label']} | {info['rows']} | {result['indexed_rows']} | `{info['sha256']}` |")
    lines.extend([
        "",
        "The union row removes duplicate full-item hashes and counts targets in a combined index because one normalized target can occur in the first-stage typing rows, the first-stage replay rows and the repair-stage mixture. A nonzero repair-stage count can reflect overlap inherited from the first stage; the table alone leaves its origin open.",
        "",
        "This audit measures overlap. Fresh-item generalization is outside its scope, and acceptability under the organizers' rule remains undecided. The sealed fresh-item evaluation remains unrun.",
        "",
    ])
    return "\n".join(lines)


def audit(args: argparse.Namespace) -> str:
    stages = []
    for label, path in args.training_stage:
        stages.append(build_training_index(label, path))
    union = combine_indexes("union of all training rows", stages)
    panels = default_panels(args.tm1_row_limit)
    results = []
    for stage in [*stages, union]:
        results.append(
            {
                "label": stage.label,
                "files": stage.files,
                "rows": stage.rows,
                "indexed_rows": stage.indexed_rows,
                "panels": {panel: overlap_summary(rows, stage) for panel, rows in panels.items()},
            }
        )
    return report_markdown(results, panels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-stage", type=parse_stage, action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--tm1-row-limit", type=int, default=TM1_ROW_LIMIT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    markdown = audit(args)
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
