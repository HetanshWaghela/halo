"""Check that submission prose repeats no numeric claim absent from the manifest."""

import argparse
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = REPO_ROOT / "competition" / "submission.yaml"
DEFAULT_SUBMISSION = REPO_ROOT / "competition" / "SUBMISSION.md"

MASK_PATTERNS = (
    re.compile(r"\b[0-9a-f]{40}\b"),
    re.compile(r"\b20\d\d-\d\d-\d\d(?:[T ][0-9:.]+Z?)?\b"),
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:,\s*(?:19|20)\d\d)?\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|UTC|PT|IST)?\b", re.IGNORECASE),
    re.compile(r"\bv?\d+(?:\.\d+){2,}(?:[-+][A-Za-z0-9.]+)*\b"),
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*-\d+(?:\.\d+)+\b"),
    re.compile(r"\b[A-Z][A-Za-z0-9]*\s+\d+(?:\.\d+)+\b"),
    re.compile(r"(?m)^\s*(?:[-*]\s+)?\d+[.)](?=\s)"),
    re.compile(r"\b(?:exact(?:_words)?@|top-)\d+\b", re.IGNORECASE),
)
NUMBER_RE = re.compile(
    r"(?<![\w])(?P<sign>[+-]?)(?P<body>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<percent>%?)"
)
YEAR_RE = re.compile(r"^(?:19|20)\d\d$")
ALLOWLIST = frozenset({"0"})


@dataclass(frozen=True)
class NumberUse:
    text: str
    value: Decimal
    decimal_places: int
    line: int


def mask_spans(text: str) -> str:
    chars = list(text)
    for pattern in MASK_PATTERNS:
        for match in pattern.finditer(text):
            for index in range(match.start(), match.end()):
                if chars[index] != "\n":
                    chars[index] = " "
    return "".join(chars)


def numeric_value(token: str) -> tuple[Decimal, int] | None:
    match = NUMBER_RE.fullmatch(token)
    if not match:
        return None
    body = match.group("body")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", body):
        body = body.replace(",", "")
    elif "," in body:
        return None
    try:
        value = Decimal(body)
    except InvalidOperation:
        return None
    if match.group("sign") == "-":
        value = -value
    decimal_places = len(body.rsplit(".", 1)[1]) if "." in body else 0
    return value, decimal_places


def extract_numbers(text: str) -> list[NumberUse]:
    masked = mask_spans(text)
    uses = []
    line_starts = [0]
    for match in re.finditer("\n", masked):
        line_starts.append(match.end())
    for match in NUMBER_RE.finditer(masked):
        token = match.group(0)
        parsed = numeric_value(token)
        if parsed is None:
            continue
        value, decimal_places = parsed
        if token in ALLOWLIST or (decimal_places == 0 and YEAR_RE.fullmatch(str(value))):
            continue
        line = 1
        for index, start in enumerate(line_starts):
            if start <= match.start():
                line = index + 1
            else:
                break
        uses.append(NumberUse(token, value, decimal_places, line))
    return uses


def manifest_scalars(document: Any) -> list[str]:
    scalars = []
    if isinstance(document, dict):
        for value in document.values():
            scalars.extend(manifest_scalars(value))
    elif isinstance(document, list):
        for value in document:
            scalars.extend(manifest_scalars(value))
    elif isinstance(document, bool) or document is None:
        return []
    elif isinstance(document, int | float):
        scalars.append(str(document))
    elif isinstance(document, str):
        scalars.append(document)
    return scalars


def manifest_numbers(path: Path) -> set[Decimal]:
    document = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    values = set()
    for scalar in manifest_scalars(document):
        if isinstance(scalar, str):
            for use in extract_numbers(scalar):
                values.add(use.value)
        else:
            try:
                values.add(Decimal(scalar))
            except InvalidOperation:
                pass
    return values


def covered(use: NumberUse, manifest_values: set[Decimal]) -> bool:
    if use.value in manifest_values:
        return True
    if use.decimal_places == 0:
        return False
    tolerance = Decimal(1).scaleb(-use.decimal_places) / 2
    return any(abs(value - use.value) <= tolerance for value in manifest_values)


def violations(submission_path: Path, manifest_path: Path) -> list[NumberUse]:
    values = manifest_numbers(manifest_path)
    return [use for use in extract_numbers(submission_path.read_text(encoding="utf-8")) if not covered(use, values)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    missing = violations(args.submission, args.manifest)
    if missing:
        print(f"{args.submission}: {len(missing)} numeric claims are absent from {args.manifest}")
        for use in missing:
            print(f"line {use.line}: {use.text}")
        return 1
    print(f"ok: every numeric claim in {args.submission} is represented in {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
