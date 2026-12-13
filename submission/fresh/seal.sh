#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

ENTRIES=${1:-submission/fresh/ENTRIES.txt}
BUILD=${2:-submission/fresh/build}
SEAL=${3:-submission/fresh/SEAL.json}

for path in "$ENTRIES" "$BUILD/dialogs.jsonl" "$BUILD/context-diagnostic.jsonl" "$BUILD/context-pairs.json" "$BUILD/conversion-manifest.json"; do
  if [[ "$path" = /* ]]; then
    echo "seal: use repository-relative paths, got $path" >&2
    exit 1
  fi
  if [[ ! -f "$path" ]]; then
    echo "seal: missing $path" >&2
    exit 1
  fi
  if ! git ls-files --error-unmatch "$path" >/dev/null 2>&1; then
    echo "seal: $path is not committed; commit it before sealing" >&2
    exit 1
  fi
  if ! git diff --quiet -- "$path"; then
    echo "seal: $path has uncommitted changes; commit them before sealing" >&2
    exit 1
  fi
  if ! git diff --cached --quiet -- "$path"; then
    echo "seal: $path has staged changes; commit them before sealing" >&2
    exit 1
  fi
done

if [[ -e results/fresh ]]; then
  echo "seal: results/fresh already exists; the seal must precede every fresh model output" >&2
  exit 1
fi
if [[ -e "$SEAL" ]]; then
  echo "seal: $SEAL already exists; refusing to replace a seal" >&2
  exit 1
fi

export ENTRIES BUILD SEAL
python3 - <<'PY'
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

entries = os.environ["ENTRIES"]
build = Path(os.environ["BUILD"])
seal = Path(os.environ["SEAL"])
manifest_path = build / "conversion-manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
pairs = json.loads((build / "context-pairs.json").read_text(encoding="utf-8"))
rows = int(manifest["rows"])
pair_count = int(pairs["pair_count"])
if not 150 <= rows <= 200:
    raise SystemExit(f"seal: entries must contain 150 to 200 rows, got {rows}")
if not 30 <= pair_count <= 40:
    raise SystemExit(f"seal: entries must contain 30 to 40 context pairs, got {pair_count}")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
value = {
    "schema": 1,
    "sealed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": commit,
    "entries": {"path": entries, "sha256": sha256(entries)},
    "dialogs": {"path": str(build / "dialogs.jsonl"), "sha256": sha256(build / "dialogs.jsonl")},
    "context_diagnostic": {
        "path": str(build / "context-diagnostic.jsonl"),
        "sha256": sha256(build / "context-diagnostic.jsonl"),
    },
    "context_pairs_file": {"path": str(build / "context-pairs.json"), "sha256": sha256(build / "context-pairs.json")},
    "conversion_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
    "rows": int(manifest["rows"]),
    "context_rows": int(manifest["context_rows"]),
    "context_pairs": int(pairs["pair_count"]),
    "fresh_model_output_preexisting": False,
}
seal.parent.mkdir(parents=True, exist_ok=True)
temporary = seal.with_name(seal.name + ".tmp")
temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, seal)
print(f"sealed_at_utc={value['sealed_at_utc']}")
print(f"git_commit={commit}")
print(f"entries_sha256={value['entries']['sha256']}")
print(f"dialogs_sha256={value['dialogs']['sha256']}")
print(f"context_diagnostic_sha256={value['context_diagnostic']['sha256']}")
print(f"wrote {seal}")
PY
