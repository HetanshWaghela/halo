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
PROCESSED_DIR=/tmp/initials-data/processed
printf 'processed=%s\n' "$PROCESSED_DIR"
python -m competition.initials.data.build \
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
