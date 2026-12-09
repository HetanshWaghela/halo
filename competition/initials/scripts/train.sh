#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: bash competition/initials/scripts/train.sh <recipe.yaml>" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

printf 'commit=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
DATA_CACHE=${INITIALS_DATA_CACHE:-/tmp/initials-data-cache}
DATA_LAYOUT=$(python - "$1" <<'PY'
import re
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
paths = []
in_dataset = False
for line in lines:
    if not in_dataset:
        if re.match(r"^dataset:\s*(?:#.*)?$", line):
            in_dataset = True
        continue
    match = re.match(r"^\s*-\s*([^\s#]+)", line)
    if match:
        paths.append(match.group(1))
        continue
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    break
if not paths:
    raise SystemExit(f"no dataset list found in {sys.argv[1]}")
print("v2" if all("/processed-v2/" in path or path.startswith("processed-v2/") for path in paths) else "v1")
PY
)
if [ "$DATA_LAYOUT" = v2 ]; then
  BUILD_MODULE=competition.initials.data.build_v2
  PROCESSED_DIR=/tmp/initials-data/processed-v2
else
  BUILD_MODULE=competition.initials.data.build
  PROCESSED_DIR=/tmp/initials-data/processed
fi
printf 'processed=%s\n' "$PROCESSED_DIR"
printf 'data_builder=%s\n' "$BUILD_MODULE"
python -m "$BUILD_MODULE" \
  --cache "$DATA_CACHE" \
  --output "$PROCESSED_DIR"
python - <<'PY'
import halo
import torch

print(f"halo_import={halo.__file__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY
if ! HALO_CHECKOUT="$ROOT" python - <<'PY'
import os

import halo

checkout = os.environ["HALO_CHECKOUT"].rstrip("/") + "/"
raise SystemExit(0 if halo.__file__.startswith(("/workspace/", checkout)) else 1)
PY
then
  echo "halo import is not the checkout" >&2
  exit 1
fi

exec python scripts/training/sft.py "$1"
