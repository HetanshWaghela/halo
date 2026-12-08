import argparse
import json
import sys
from pathlib import Path

KEYS = ("group", "worker_group", "scenario_group")


def read_split_keys(path: Path) -> dict[str, set[str]]:
    values = {key: set() for key in KEYS}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            meta = json.loads(line).get("meta", {})
            split = str(meta.get("split", "unknown"))
            for key in KEYS:
                if meta.get(key):
                    values[key].add((split, str(meta[key])))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Check split isolation for dialogue, worker and scenario groups")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--test", required=True, nargs="+", type=Path)
    args = parser.parse_args()
    split_keys = {"train": read_split_keys(args.train), "dev": read_split_keys(args.dev)}
    for path in args.test:
        split_keys[f"test:{path.stem}"] = read_split_keys(path)

    shared = 0
    details = []
    for key in KEYS:
        owner: dict[str, str] = {}
        for values in split_keys.values():
            for split, group in values[key]:
                if group in owner and owner[group] != split:
                    shared += 1
                    if len(details) < 5:
                        details.append(f"{key} {group}: {owner[group]} and {split}")
                else:
                    owner[group] = split
    print(f"A5 {'PASS' if shared == 0 else 'FAIL'}: {shared} shared groups across train, dev and test")
    for detail in details:
        print(detail)
    sys.exit(0 if shared == 0 else 1)


if __name__ == "__main__":
    main()
