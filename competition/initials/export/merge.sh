#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: bash competition/initials/export/merge.sh <adapter-dir> <merged-dir>" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$1" \
  --output_dir "$2" \
  --task causal_lm \
  --dtype bfloat16 \
  --device_map cuda \
  --base_revision a72c56a64fbff24246ca8ffb44e7e445c1d08631 \
  --streaming
