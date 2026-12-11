"""Write the SHA-256 manifest for a staged initials-data upload tree."""

# ruff: noqa: T201

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_count(path: Path) -> int | None:
    if path.suffix != ".jsonl":
        return None
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python submission/write_dataset_manifest.py STAGED_DATASET_DIR", file=sys.stderr)
        return 2
    root = Path(sys.argv[1]).resolve()
    if not root.is_dir():
        print(f"staged dataset directory does not exist: {root}", file=sys.stderr)
        return 2
    files = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "manifest.json" or "/." in relative or relative.startswith("."):
            continue
        entry = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        rows = row_count(path)
        if rows is not None:
            entry["rows"] = rows
        files[relative] = entry
    required = {
        "README.md",
        "parent/train.jsonl",
        "parent/manifest.json",
        "replay/general-sd.jsonl",
        "tail/tail.jsonl",
        "eval/frozen/frozen-panels.manifest.json",
    }
    missing = sorted(required - files.keys())
    if missing:
        print("staged dataset is missing required files: " + ", ".join(missing), file=sys.stderr)
        return 1
    manifest = {"schema": 1, "dataset": "hetanshwaghela/initials-data", "files": files}
    output = root / "manifest.json"
    output.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} with {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
