#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: $0 MODEL.gguf" >&2
    exit 2
fi

MODEL=$1
PORT=${PORT:-8899}
THREADS=${THREADS:-4}
PARALLEL=${PARALLEL:-8}
CTX_SIZE=${CTX_SIZE:-8192}

if [ -n "${LOCK_FILE:-}" ]; then
    exec flock "$LOCK_FILE" llama-server \
        --model "$MODEL" --alias initials --host 127.0.0.1 --port "$PORT" \
        --threads "$THREADS" --ctx-size "$CTX_SIZE" --parallel "$PARALLEL" \
        --batch-size 128 --ubatch-size 64 --min-p 0.0 --no-webui
fi

exec llama-server \
    --model "$MODEL" --alias initials --host 127.0.0.1 --port "$PORT" \
    --threads "$THREADS" --ctx-size "$CTX_SIZE" --parallel "$PARALLEL" \
    --batch-size 128 --ubatch-size 64 --min-p 0.0 --no-webui
