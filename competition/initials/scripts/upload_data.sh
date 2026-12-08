#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: bash competition/initials/scripts/upload_data.sh <processed-dir>" >&2
  exit 2
fi

SOURCE_DIR=$(cd "$1" && pwd)
VOLUME_NAME=initials-halo-runs

if [ "$(basename "$SOURCE_DIR")" != "processed" ]; then
  echo "the local directory must be named processed" >&2
  exit 2
fi
for name in manifest.json train.jsonl pilot-5k.jsonl pilot-25k.jsonl dev.jsonl; do
  if [ ! -f "$SOURCE_DIR/$name" ]; then
    echo "missing $SOURCE_DIR/$name" >&2
    exit 1
  fi
done

modal volume create "$VOLUME_NAME" --version 2 2>/dev/null || true
modal volume put "$VOLUME_NAME" "$SOURCE_DIR" /data/ --force
printf 'uploaded %s to volume %s at data/processed/\n' "$SOURCE_DIR" "$VOLUME_NAME"
