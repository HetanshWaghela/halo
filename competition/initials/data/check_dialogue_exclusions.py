"""Check that an emitted jsonl mixture contains no excluded dialogue."""

import argparse
from pathlib import Path

from competition.initials.data.exclusions import check_jsonl_dialogue_exclusions, load_dialogue_exclusions


def main() -> None:
    parser = argparse.ArgumentParser(description="Check emitted rows against a dialogue exclusion list")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--exclude-dialogues", required=True, type=Path)
    args = parser.parse_args()
    result = check_jsonl_dialogue_exclusions(args.train, load_dialogue_exclusions(args.exclude_dialogues))
    for key in sorted(result):
        print(f"{key} {result[key]}")
    if result["matching_rows"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
