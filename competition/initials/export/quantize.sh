#!/usr/bin/env bash
# Convert a merged HF checkpoint to GGUF f16, then quantize to Q4_K_M, Q5_K_M, Q6_K and Q8_0.
# Needs a llama.cpp checkout or release unpack at the pinned commit; see scripts/modal_export.py.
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
Q6="$OUT/model-q6_k.gguf"
Q8="$OUT/model-q8_0.gguf"

# The checkpoint save round-trips the model card YAML, and PyYAML reads the ISO language
# code "no" as boolean false. The mixed-type language array then crashes the GGUF writer.
python - "$MERGED" <<'PYEOF'
import sys
from pathlib import Path

readme = Path(sys.argv[1]) / "README.md"
if readme.is_file():
    text = readme.read_text(encoding="utf-8")
    fixed = text.replace("\n- false\n", "\n- no\n")
    if fixed != text:
        readme.write_text(fixed, encoding="utf-8")
        print("README.md: restored YAML-coerced language code 'no'")
PYEOF

if [ -x "$LLAMA_CPP/build/bin/llama-quantize" ]; then
  QUANTIZE="$LLAMA_CPP/build/bin/llama-quantize"
elif [ -x "$LLAMA_CPP/llama-quantize" ]; then
  # The prebuilt release archives unpack flat, with the shared libraries next to the binaries.
  QUANTIZE="$LLAMA_CPP/llama-quantize"
  export LD_LIBRARY_PATH="$LLAMA_CPP${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  echo "llama-quantize not found under $LLAMA_CPP (tried build/bin/ and flat layout)" >&2
  exit 1
fi

python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED" --outfile "$BASE_GGUF" --outtype f16
"$QUANTIZE" "$BASE_GGUF" "$Q4" Q4_K_M
"$QUANTIZE" "$BASE_GGUF" "$Q5" Q5_K_M
"$QUANTIZE" "$BASE_GGUF" "$Q6" Q6_K
"$QUANTIZE" "$BASE_GGUF" "$Q8" Q8_0
for file in "$BASE_GGUF" "$Q4" "$Q5" "$Q6" "$Q8"; do
  printf '%s  %s\n' "$(sha256sum "$file" | cut -d' ' -f1)" "$(basename "$file")"
done | tee "$OUT/sha256.txt"
for file in "$BASE_GGUF" "$Q4" "$Q5" "$Q6" "$Q8"; do
  printf '%s %s\n' "$(stat -c %s "$file")" "$(basename "$file")"
done | tee "$OUT/sizes.txt"
