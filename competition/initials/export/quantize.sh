#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: bash competition/initials/export/quantize.sh <merged-dir> <output-dir>" >&2
  exit 2
fi

MERGED=$1
OUT=$2
LLAMA_CPP=${LLAMA_CPP_DIR:-/opt/llama.cpp}
mkdir -p "$OUT"
BASE_GGUF="$OUT/model-f16.gguf"
Q4="$OUT/model-q4_k_m.gguf"
Q5="$OUT/model-q5_k_m.gguf"

python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED" --outfile "$BASE_GGUF" --outtype f16
if "$LLAMA_CPP/build/bin/llama-quantize" "$BASE_GGUF" "$Q4" Q4_K_M; then
  printf 'gguf=%s\nquant=q4_k_m\n' "$Q4"
elif "$LLAMA_CPP/build/bin/llama-quantize" "$BASE_GGUF" "$Q5" Q5_K_M; then
  printf 'gguf=%s\nquant=q5_k_m_fallback\n' "$Q5"
else
  echo "quantization failed for Q4_K_M and Q5_K_M" >&2
  exit 1
fi
