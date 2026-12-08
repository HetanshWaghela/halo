import argparse
import json
import sys
from pathlib import Path

from competition.initials.common.prompt import TEMPLATE_MARKERS


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan rendered rows for reserved template markers")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows = 0
    found = 0
    examples = []
    for path in args.files:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                rows += 1
                row = json.loads(line)
                for message in row.get("messages", []):
                    text = str(message.get("content", ""))
                    hit = next((marker for marker in TEMPLATE_MARKERS if marker in text), None)
                    if hit is not None:
                        found += 1
                        if len(examples) < 5:
                            examples.append(f"{path}:{number}: {hit}")
                        break
    print(f"A6 {'PASS' if found == 0 else 'FAIL'}: {found} template markers in {rows} rendered rows")
    for example in examples:
        print(example)
    sys.exit(0 if found == 0 else 1)


if __name__ == "__main__":
    main()
