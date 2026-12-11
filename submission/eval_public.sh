#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: bash submission/eval_public.sh MODEL_OR_ADAPTER SEED [PROMPT_VARIANT]

MODEL_OR_ADAPTER is either:
  - nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16, for the base-model run;
  - a local directory containing adapter_config.json;
  - the exact public adapter Hub ID, after PUBLIC_ADAPTER_REPO and
    PUBLIC_ADAPTER_REVISION are filled in at publication.

PROMPT_VARIANT is plain or instructed and defaults to plain. Use instructed
for the few-shot base row.

The default panel suite is frozen: tm1-cai, turk, turk-corrected, dev, tm3
and tm1 limited to 1,000 rows, with 128 draws, temperature 1.0, top-p 1.0,
filter decoding and seqlogprob ranking. Set INITIALS_PANEL_SUITE=validation
for the three validation panels at 32 draws.

Set VLLM_SERVER_URL to use an already running OpenAI-compatible server that
registers the adapter under the LoRA name "initials". Without it, this script
starts one vLLM server on 127.0.0.1 for all panels and stops it at exit.
USAGE
}

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  usage
  exit 2
fi

MODEL_OR_ADAPTER=$1
SEED=$2
PROMPT_VARIANT=${3:-${INITIALS_PROMPT_VARIANT:-plain}}
PANEL_SUITE=${INITIALS_PANEL_SUITE:-frozen}
BASE_MODEL=nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
BASE_REVISION=a72c56a64fbff24246ca8ffb44e7e445c1d08631
ADAPTER_ALIAS=initials
PUBLIC_ADAPTER_REPO=${PUBLIC_ADAPTER_REPO:-__PUBLIC_ADAPTER_REPO__}
PUBLIC_ADAPTER_REVISION=${PUBLIC_ADAPTER_REVISION:-__PUBLIC_ADAPTER_REVISION__}

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer" >&2
  usage
  exit 2
fi

case "$PROMPT_VARIANT" in
  plain|instructed) ;;
  *)
    echo "PROMPT_VARIANT must be plain or instructed" >&2
    usage
    exit 2
    ;;
esac

case "$PANEL_SUITE" in
  frozen|validation) ;;
  *)
    echo "INITIALS_PANEL_SUITE must be frozen or validation" >&2
    usage
    exit 2
    ;;
esac

IS_ADAPTER=false
if [ "$MODEL_OR_ADAPTER" = "$BASE_MODEL" ]; then
  SERVED_MODEL=$BASE_MODEL
elif [ -f "$MODEL_OR_ADAPTER/adapter_config.json" ]; then
  SERVED_MODEL=$ADAPTER_ALIAS
  IS_ADAPTER=true
elif [ "$MODEL_OR_ADAPTER" = "$PUBLIC_ADAPTER_REPO" ]; then
  SERVED_MODEL=$ADAPTER_ALIAS
  IS_ADAPTER=true
else
  echo "MODEL_OR_ADAPTER is neither the base model nor a readable LoRA adapter" >&2
  usage
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python}

MODEL_SLUG=${SERVED_MODEL//\//-}
WORK=${INITIALS_EVAL_ROOT:-/tmp/initials-eval-public}/$PANEL_SUITE-$PROMPT_VARIANT-$MODEL_SLUG-seed-$SEED
mkdir -p "$WORK"

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [ -z "${VLLM_SERVER_URL:-}" ]; then
  if ! command -v vllm >/dev/null 2>&1; then
    echo "vllm is not on PATH; run this command in the public Halo vLLM image or set VLLM_SERVER_URL" >&2
    exit 2
  fi

  ADAPTER_SERVING_PATH=""
  if [ "$IS_ADAPTER" = true ]; then
    if [ -f "$MODEL_OR_ADAPTER/adapter_config.json" ]; then
      ADAPTER_SERVING_PATH=$(cd "$MODEL_OR_ADAPTER" && pwd)
    else
      if [ "$PUBLIC_ADAPTER_REVISION" = "__PUBLIC_ADAPTER_REVISION__" ] || [ -z "$PUBLIC_ADAPTER_REVISION" ]; then
        echo "PUBLIC_ADAPTER_REVISION must name the immutable public adapter commit before the Hub adapter can be served reproducibly" >&2
        exit 2
      fi
      ADAPTER_SERVING_PATH="$WORK/adapter-snapshot"
      mkdir -p "$ADAPTER_SERVING_PATH"
      ADAPTER_REPO=$MODEL_OR_ADAPTER ADAPTER_REVISION=$PUBLIC_ADAPTER_REVISION ADAPTER_SNAPSHOT=$ADAPTER_SERVING_PATH "$PYTHON_BIN" - <<'PY'
import os
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id=os.environ["ADAPTER_REPO"],
    revision=os.environ["ADAPTER_REVISION"],
    local_dir=os.environ["ADAPTER_SNAPSHOT"],
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
)
print(f"adapter_snapshot={path}")
PY
    fi
  fi

  PORT=$("$PYTHON_BIN" - <<'PY'
import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
  VLLM_SERVER_URL="http://127.0.0.1:$PORT"
  SERVER_LOG="$WORK/vllm-server.log"
  SERVER_COMMAND=(
    vllm serve "$BASE_MODEL"
    --revision "$BASE_REVISION"
    --host 127.0.0.1
    --port "$PORT"
    --logprobs-mode raw_logprobs
  )
  if [ "$IS_ADAPTER" = true ]; then
    SERVER_COMMAND+=(
      --enable-lora
      --lora-modules "$ADAPTER_ALIAS=$ADAPTER_SERVING_PATH"
      --max-lora-rank 64
      --max-loras 1
    )
  fi
  printf 'server_command=' >&2
  printf '%q ' "${SERVER_COMMAND[@]}" >&2
  printf '\n' >&2
  "${SERVER_COMMAND[@]}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!

  SERVER_PID_ENV=$SERVER_PID VLLM_SERVER_URL=$VLLM_SERVER_URL "$PYTHON_BIN" - <<'PY'
import os
import time
import urllib.error
import urllib.request

url = os.environ["VLLM_SERVER_URL"].rstrip("/") + "/v1/models"
pid = int(os.environ["SERVER_PID_ENV"])
deadline = time.monotonic() + 900
last_error = "not attempted"
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit("vLLM exited before becoming ready; inspect vllm-server.log in the eval work directory")
    try:
        with urllib.request.urlopen(url, timeout=5):
            print("vllm_ready=1")
            break
    except (OSError, urllib.error.URLError) as error:
        last_error = str(error)
        time.sleep(2)
else:
    raise SystemExit(f"vLLM did not become ready within 900 seconds: {last_error}")
PY
fi

printf 'model_arg=%s\n' "$MODEL_OR_ADAPTER"
printf 'served_model=%s\n' "$SERVED_MODEL"
printf 'seed=%s\n' "$SEED"
printf 'prompt_variant=%s\n' "$PROMPT_VARIANT"
printf 'panel_suite=%s\n' "$PANEL_SUITE"
printf 'endpoint=%s\n' "$VLLM_SERVER_URL"

SUMMARIES=()
run_panel() {
  local panel=$1
  local input=$2
  local panel_sha=$3
  local max_items=${4:-}
  local output=$WORK/$panel
  mkdir -p "$output"
  local command=(
    "$PYTHON_BIN" -m competition.initials.evaluation.run
    --model "$SERVED_MODEL"
    --seed "$SEED"
    --split "$panel"
    --input-file "$input"
    --input-sha256 "$panel_sha"
    --output-dir "$output"
    --endpoint "$VLLM_SERVER_URL"
    --batch-size 32
    --workers 8
    --decode filter
    --temperature 1.0
    --top-p 1.0
    --min-p 0
    --server-logprobs-mode raw_logprobs
    --prompt-variant "$PROMPT_VARIANT"
    --repair-words 0
    --rank seqlogprob
    --mix-weight 1
    --repair-sim none
    --repair-max-steps 0
    --data-version v3
  )
  if [ "$PANEL_SUITE" = frozen ]; then
    command+=(--draws 128)
  else
    command+=(--draws 32)
  fi
  if [ -n "$max_items" ]; then
    command+=(--max-items "$max_items")
  fi
  "${command[@]}"
  SUMMARIES+=("$output/summary.json")
}

if [ "$PANEL_SUITE" = frozen ]; then
  run_panel tm1-cai competition/initials/evaluation/frozen/tm1-cai.jsonl a64e50ce31b7c7a003516d6f8db5f892b66d01d8496d70fbeecdbb8f0c3fb999
  run_panel turk competition/initials/evaluation/frozen/turk.jsonl 76c274128b26ed2f5e9d60ad571f2843f9112cae4ca80ba58c012280289ff2d8
  run_panel turk-corrected competition/initials/evaluation/frozen/turk-corrected.jsonl 5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79
  run_panel dev competition/initials/evaluation/frozen/dev.jsonl d2bf50271e177e101aed2ab581abef921ae32c249ab4958b6ad69f6443431745
  run_panel tm3 competition/initials/evaluation/frozen/tm3.jsonl 302e996df77d89660915268a9dabad81158445414ba5a601dd007e94c82cee2c
  run_panel tm1 competition/initials/evaluation/frozen/tm1.jsonl 5a79cf850f17bdd5c202230404ab8717895547427708022faa2e94413736074e 1000
else
  run_panel val-long-u competition/initials/evaluation/validation/val-long-u.jsonl 99804b5c3be5b71701f6735b454c248c0fa5ffa634188aa34ecde2684642f02a
  run_panel val-everyday-u competition/initials/evaluation/validation/val-everyday-u.jsonl e8522d5db88b951788ffeeaef3e04b31b2131378a381cc1d2d2253691a44349e
  run_panel val-short-u competition/initials/evaluation/validation/val-short-u.jsonl 71123cade3383892bbc5931d2cc0fad4cb343cd4f39aa5d962de58a806b8e6eb
fi

SUMMARY_FILES=$(printf '%s\n' "${SUMMARIES[@]}") "$PYTHON_BIN" - <<'PY'
import json
import os

print("panel\tall_exact_words@3\tnew_exact_words@3\tstrict_exact_words@3")
for name in os.environ["SUMMARY_FILES"].splitlines():
    with open(name, encoding="utf-8") as handle:
        summary = json.load(handle)
    scores = summary["scores"]
    values = []
    for bucket in ("all", "new", "strict"):
        if bucket == "new":
            metric = scores.get("by_wording", {}).get("new", {}).get("exact_words@3")
        else:
            metric = scores.get(bucket, {}).get("exact_words@3")
        values.append("n/a" if metric is None else f"{metric['hits']} ({100 * metric['rate']:.2f}%)")
    print(summary["split"] + "\t" + "\t".join(values))
PY

printf 'results=%s\n' "$WORK"
