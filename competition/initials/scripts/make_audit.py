"""Write a human-readable sample of the rebuilt training data."""

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from competition.initials.data.noise import stable_shuffle

TERMINAL_RE = re.compile(r"[.!?…]")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]\d{4}(?!\d)")
PRIVATE_NAME_RE = re.compile(r"\b(?:my|dear|mr|mrs|ms|dr)\.?\s+[A-Z][a-z]{2,}\b")
PRIVATE_NUMBER_RE = re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b|\b\d{12,19}\b")
TOKENIZED_RE = re.compile(r"\s[,.!?;:]|\w\s+('\s+)\w")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def target(row: dict[str, Any]) -> str:
    messages = row.get("messages", [])
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages", [])
    return "\n\n".join(f"{message.get('role')}: {message.get('content', '')}" for message in messages[:-1])


def multiple_sentences(text: str) -> bool:
    core = text.strip().strip("\"'“”")
    return bool(TERMINAL_RE.search(core[:-1]))


def odd_characters(text: str) -> bool:
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("C") or category in {"Co", "Cs"}:
            return True
    return False


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, re.UNICODE))


def flag_reasons(row: dict[str, Any]) -> list[str]:
    meta = row.get("meta", {})
    text = target(row)
    reasons = []
    words = word_count(text)
    general = meta.get("panel") == "general" or row.get("id", "").startswith("oasst2-")
    if general:
        if words > 220:
            reasons.append("general row with a very long answer")
        return reasons
    if words > 22:
        reasons.append("very long target")
    if words <= 1:
        reasons.append("very short target")
    if multiple_sentences(text):
        reasons.append("multiple sentences")
    if (
        EMAIL_RE.search(text)
        or PHONE_RE.search(text)
        or PRIVATE_NUMBER_RE.search(text)
        or PRIVATE_NAME_RE.search(text)
    ):
        reasons.append("numbers or addresses that look private")
    if TOKENIZED_RE.search(text):
        reasons.append("leftover tokenization")
    if odd_characters(text):
        reasons.append("odd characters")
    letters = str(meta.get("letters", "")).split()
    clean = str(meta.get("clean_letters", "")).split()
    if clean and len(letters) < len(clean) and (len(clean) - len(letters)) / len(clean) > 0.4:
        reasons.append("noise removed more than 40% of letter tokens")
    return reasons


def audit_row(index: int, row: dict[str, Any], note: str | None = None) -> str:
    meta = row.get("meta", {})
    lines = [f"### Row {index}: `{row.get('id', 'missing-id')}`"]
    if note:
        lines.append(f"Flagged because: {note}.")
    lines.extend(
        [
            f"Source: `{meta.get('source', 'unknown')}`; noise: `{meta.get('noise', 'unknown')}`.",
            "",
            "Input exactly as rendered in the row:",
            "",
            "```text",
            prompt(row),
            "```",
            "",
            f"Target: **{target(row)}**",
            "",
        ]
    )
    return "\n".join(lines)


def make_audit(train_path: Path, general_path: Path, output: Path, seed: int) -> dict[str, int]:
    first_letter = read_jsonl(train_path)
    general = read_jsonl(general_path)
    combined = [("train", row) for row in first_letter] + [("general", row) for row in general]
    indices = stable_shuffle(seed, list(range(len(combined))), "audit-140-sample")[:100]
    sample = [combined[index][1] for index in sorted(indices)]

    flagged = []
    seen = set()
    for _, row in combined:
        reasons = flag_reasons(row)
        row_id = str(row.get("id"))
        if reasons and row_id not in seen:
            flagged.append((row, "; ".join(reasons)))
            seen.add(row_id)
        if len(flagged) >= 40:
            break

    parts = [
        "# Training-data audit, 140 rows",
        "",
        "The first 100 rows are a uniform random sample with fixed seed 42. The final block holds up to 40 rows selected only because an automatic check flagged them; the reason is printed above each row.",
        "",
        "## Uniform random sample",
        "",
    ]
    parts.extend(audit_row(index, row) for index, row in enumerate(sample, 1))
    parts.extend(["## Flagged rows", ""])
    parts.extend(audit_row(100 + index, row, note) for index, (row, note) in enumerate(flagged, 1))
    payload = "\n".join(parts).rstrip() + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    return {"sample_rows": len(sample), "flagged_rows": len(flagged), "total_rows": len(sample) + len(flagged)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the 140-row human data audit")
    parser.add_argument("--train", type=Path, default=Path("competition/initials/data/processed/train.jsonl"))
    parser.add_argument("--general", type=Path, default=Path("competition/initials/data/processed/general.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("/data/home/build/reports/audit-140.md"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = make_audit(args.train, args.general, args.output, args.seed)
    print(f"sample_rows={counts['sample_rows']}")
    print(f"flagged_rows={counts['flagged_rows']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
