#!/bin/sh
# Start a small GGUF server for local evaluation tests. Arguments: MODEL_GGUF [PORT].
set -eu
MODEL=${1:?model GGUF path required}
PORT=${2:-8899}
LOCK=${INITIALS_LLAMA_LOCK:-/data/home/r3-heavy.lock}
exec flock "$LOCK" llama-server \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --threads "${INITIALS_LLAMA_THREADS:-2}" \
  --ctx-size 8192 \
  --parallel 8
