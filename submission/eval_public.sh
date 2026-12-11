#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: bash submission/eval_public.sh MODEL_OR_ADAPTER SEED

MODEL_OR_ADAPTER is either:
  - nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16, for the base-model run;
  - a local directory containing adapter_config.json;
  - the exact public adapter Hub ID, after PUBLIC_ADAPTER_REPO is filled in at publication.

Set VLLM_SERVER_URL to the reachable OpenAI-compatible server endpoint. The
server must register the adapter under the LoRA name "initials". The command
scores val-long-u, val-everyday-u and val-short-u with the validation settings:
32 draws, temperature 1.0, top-p 1.0, filter decoding and seqlogprob ranking.
USAGE
}

if [ "$#" -ne 2 ]; then
  usage
  exit 2
fi

MODEL_OR_ADAPTER=$1
SEED=$2
BASE_MODEL=nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
ADAPTER_ALIAS=initials
PUBLIC_ADAPTER_REPO=${PUBLIC_ADAPTER_REPO:-__PUBLIC_ADAPTER_REPO__}

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "SEED must be a non-negative integer" >&2
  usage
  exit 2
fi

if [ "$MODEL_OR_ADAPTER" = "$BASE_MODEL" ]; then
  SERVED_MODEL=$BASE_MODEL
elif [ -f "$MODEL_OR_ADAPTER/adapter_config.json" ]; then
  SERVED_MODEL=$ADAPTER_ALIAS
elif [ "$MODEL_OR_ADAPTER" = "$PUBLIC_ADAPTER_REPO" ]; then
  SERVED_MODEL=$ADAPTER_ALIAS
else
  echo "MODEL_OR_ADAPTER is neither the base model nor a readable LoRA adapter" >&2
  usage
  exit 2
fi

if [ -z "${VLLM_SERVER_URL:-}" ]; then
  echo "set VLLM_SERVER_URL to the reachable vLLM server endpoint" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python}

MODEL_SLUG=${SERVED_MODEL//\//-}
WORK=${INITIALS_EVAL_ROOT:-/tmp/initials-eval-public}/$MODEL_SLUG-seed-$SEED
mkdir -p "$WORK"

printf 'model_arg=%s\n' "$MODEL_OR_ADAPTER"
printf 'served_model=%s\n' "$SERVED_MODEL"
printf 'seed=%s\n' "$SEED"
printf 'endpoint=%s\n' "$VLLM_SERVER_URL"

SUMMARIES=()
for panel in val-long-u val-everyday-u val-short-u; do
  case "$panel" in
    val-long-u)
      PANEL_SHA=99804b5c3be5b71701f6735b454c248c0fa5ffa634188aa34ecde2684642f02a
      ;;
    val-everyday-u)
      PANEL_SHA=e8522d5db88b951788ffeeaef3e04b31b2131378a381cc1d2d2253691a44349e
      ;;
    val-short-u)
      PANEL_SHA=71123cade3383892bbc5931d2cc0fad4cb343cd4f39aa5d962de58a806b8e6eb
      ;;
  esac
  INPUT=competition/initials/evaluation/validation/$panel.jsonl
  OUTPUT=$WORK/$panel
  mkdir -p "$OUTPUT"
  "$PYTHON_BIN" -m competition.initials.evaluation.run \
    --model "$SERVED_MODEL" \
    --seed "$SEED" \
    --split "$panel" \
    --input-file "$INPUT" \
    --input-sha256 "$PANEL_SHA" \
    --output-dir "$OUTPUT" \
    --endpoint "$VLLM_SERVER_URL" \
    --batch-size 32 \
    --workers 8 \
    --decode filter \
    --draws 32 \
    --temperature 1.0 \
    --top-p 1.0 \
    --min-p 0 \
    --server-logprobs-mode raw_logprobs \
    --prompt-variant plain \
    --repair-words 0 \
    --rank seqlogprob \
    --mix-weight 1 \
    --repair-sim none \
    --repair-max-steps 0 \
    --data-version v3
  SUMMARIES+=("$OUTPUT/summary.json")
done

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
