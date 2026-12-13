#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: bash submission/reproduce.sh

Reproduce the shipped checkpoint-1024 adapter from a clean checkout on one H100.
The script trains the v3 parent, validates and assembles the verified instruction
tail, trains 1,024 tail steps, and copies the final checkpoint.

Outputs stay under /tmp. Set INITIALS_REPRODUCE_ROOT to choose another work
directory. The default dataset revision is the publication placeholder
__PUBLIC_DATASET_REVISION__; replace it with the final immutable commit of
hetanshwaghela/initials-data before publication. INITIALS_DATA_REVISION can
override the revision for a pre-publication check. INITIALS_TAIL_ARTIFACT_DIR
can point at a local tail directory and INITIALS_PARENT_DATA_DIR at a local
processed v3 directory during that check. INITIALS_PREPARE_ONLY=1 stops after
validating and assembling the data. INITIALS_REBUILD_PARENT_DATA=1 rebuilds the
parent data from source instead of using the pinned processed files.
INITIALS_STAGE3=1 adds the optional ordinary-completion third stage;
INITIALS_STAGE3_RECIPE, INITIALS_STAGE3_DATA and INITIALS_STAGE3_DATA_SHA256
parameterize that stage without changing the first two stages.
INITIALS_CHAIN_PREPARE_ONLY=1 prints the hash-pinned chain plan and stops before
any data build, restore check or training inside train_chain.
USAGE
}

if [ "$#" -ne 0 ]; then
  usage
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python3}

WORK=${INITIALS_REPRODUCE_ROOT:-/tmp/initials-reproduce-checkpoint-1024}
CHAIN_OUT=$WORK/chain
DATA_REPO=${INITIALS_DATA_REPO:-hetanshwaghela/initials-data}
DATA_REVISION=${INITIALS_DATA_REVISION:-__PUBLIC_DATASET_REVISION__}
DATA_BASE_URL="https://huggingface.co/datasets/$DATA_REPO/resolve/$DATA_REVISION"
REPLAY_URL="$DATA_BASE_URL/replay/general-sd.jsonl"
BASE_URL="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631"
ORIGINAL_WEIGHT_SHA256=7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560
CONFIG_SHA256=d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410
STAGE3_ENABLED=${INITIALS_STAGE3:-0}
STAGE3_RECIPE=${INITIALS_STAGE3_RECIPE:-competition/initials/recipes/initials-v4-stage3-ce.yaml}
STAGE3_DATA_SHA256=${INITIALS_STAGE3_DATA_SHA256:-75f94646094bb1f2154bf51b1950b1ac2a3448ed17709a76b3f39b2ac4af5436}
CHAIN_PREPARE_ONLY=${INITIALS_CHAIN_PREPARE_ONLY:-0}

if [ "$DATA_REVISION" = "__PUBLIC_DATASET_REVISION__" ]; then
  echo "INITIALS_DATA_REVISION is still the publication placeholder; set it to the immutable public dataset commit" >&2
  exit 2
fi
if ! [[ "$DATA_REVISION" =~ ^[0-9a-f]{40}$ ]]; then
  echo "INITIALS_DATA_REVISION must be a 40-character lowercase immutable public dataset commit, not a branch or tag" >&2
  exit 2
fi

sha256_of() {
  "$PYTHON_BIN" -c 'import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(x) for x in iter(lambda:f.read(1024*1024),b"")]; print(h.hexdigest())' "$1"
}

check_sha256() {
  path=$1
  expected=$2
  label=$3
  actual=$(sha256_of "$path")
  if [ "$actual" != "$expected" ]; then
    echo "$label sha256 mismatch: expected $expected, got $actual" >&2
    exit 1
  fi
  printf '%s sha256=%s\n' "$label" "$actual"
}

fetch() {
  url=$1
  destination=$2
  expected=$3
  label=$4
  mkdir -p "$(dirname "$destination")"
  if [ -f "$destination" ]; then
    actual=$(sha256_of "$destination")
    if [ "$actual" = "$expected" ]; then
      printf '%s sha256=%s\n' "$label" "$actual"
      return 0
    fi
    echo "$label existing file hash mismatch; downloading again" >&2
  fi
  for attempt in 1 2 3; do
    temporary="$destination.download"
    rm -f "$temporary"
    if curl -fL --retry 2 --connect-timeout 30 -o "$temporary" "$url"; then
      actual=$(sha256_of "$temporary")
      if [ "$actual" = "$expected" ]; then
        mv "$temporary" "$destination"
        printf '%s sha256=%s\n' "$label" "$actual"
        return 0
      fi
      echo "$label attempt $attempt sha256 mismatch: expected $expected, got $actual" >&2
    else
      echo "$label attempt $attempt download failed" >&2
    fi
    rm -f "$temporary"
  done
  echo "$label could not be downloaded with the pinned hash after 3 attempts" >&2
  exit 1
}

mkdir -p "$WORK"
printf 'shipped_adapter=checkpoint-1024\n'
printf 'work=%s\n' "$WORK"

VOLUME=$WORK/volume-inputs
ANSWER_DIR=$VOLUME/instruction-replay/friday-replay-base
TOKENIZER_DIR=$WORK/nemotron-tokenizer
TYPING=$VOLUME/longdata/friday-typing-14336-u.jsonl
EXISTING_REPLAY=$VOLUME/distill/sd-v1/general-sd.jsonl

TAIL_ARTIFACT_DIR=${INITIALS_TAIL_ARTIFACT_DIR:-}
stage_tail_file() {
  name=$1
  destination=$2
  expected=$3
  label=$4
  if [ -n "$TAIL_ARTIFACT_DIR" ]; then
    mkdir -p "$(dirname "$destination")"
    cp "$TAIL_ARTIFACT_DIR/$name" "$destination"
    check_sha256 "$destination" "$expected" "$label"
  else
    fetch "$DATA_BASE_URL/tail/$name" "$destination" "$expected" "$label"
  fi
}

stage_tail_file friday-typing-14336-u.jsonl \
  "$TYPING" \
  e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5 \
  typing-input
stage_tail_file instruction-replay-answers.jsonl \
  "$ANSWER_DIR/instruction-replay-answers.jsonl" \
  f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529 \
  base-answers
stage_tail_file instruction-replay-answers-dropped.jsonl \
  "$ANSWER_DIR/instruction-replay-answers-dropped.jsonl" \
  21a6258b69a40ae568bf537087807698e7df4066e1546da76601624b6ae0c834 \
  dropped-answer-candidates
stage_tail_file instruction-replay-answers.manifest.json \
  "$ANSWER_DIR/instruction-replay-answers.manifest.json" \
  10c3f9ef1095bd93f543f4d331066e99caa1ba0f39ff024035557808cbda1374 \
  answer-manifest

copy_and_check() {
  source=$1
  destination=$2
  expected=$3
  label=$4
  if [ -e "$destination" ] && [ "$source" -ef "$destination" ]; then
    check_sha256 "$destination" "$expected" "$label"
    return 0
  fi
  cp "$source" "$destination"
  check_sha256 "$destination" "$expected" "$label"
}

fetch "$REPLAY_URL" \
  "$EXISTING_REPLAY" \
  af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232 \
  existing-replay
fetch "$BASE_URL/tokenizer.json" \
  "$TOKENIZER_DIR/tokenizer.json" \
  cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f \
  tokenizer-json
fetch "$BASE_URL/chat_template.jinja" \
  "$TOKENIZER_DIR/chat_template.jinja" \
  eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571 \
  chat-template
fetch "$BASE_URL/tokenizer_config.json" \
  "$TOKENIZER_DIR/tokenizer_config.json" \
  c18e76268a8eaaf3a0014531eeb294f7651272bc89a3941e7577af130b3ad7ee \
  tokenizer-config

PROMPT_BUILD=$WORK/prompt-build
mkdir -p "$PROMPT_BUILD"
"$PYTHON_BIN" -m competition.initials.data.instruction_replay \
  --general-check competition/initials/data/general_prompts.jsonl \
  --output-dir "$PROMPT_BUILD"
check_sha256 "$PROMPT_BUILD/instruction-replay-prompts.jsonl" \
  d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41 \
  regenerated-replay-prompts
cp "$PROMPT_BUILD/instruction-replay-prompts.jsonl" "$ANSWER_DIR/instruction-replay-prompts.jsonl"

"$PYTHON_BIN" -m competition.initials.data.tail_assembler \
  --typing "$TYPING" \
  --verified-answers "$ANSWER_DIR/instruction-replay-answers.jsonl" \
  --answer-manifest "$ANSWER_DIR/instruction-replay-answers.manifest.json" \
  --existing-replay "$EXISTING_REPLAY" \
  --general-check competition/initials/data/general_prompts.jsonl \
  --expected-prompt-sha256 d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41 \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir /tmp/initials-data/instruction-tail \
  --expected-typing-sha256 e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5 \
  --expected-existing-replay-sha256 af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232 \
  --expected-answer-sha256 f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529 \
  --expected-answer-rows 1528 \
  --volume-input-root "$VOLUME"
check_sha256 /tmp/initials-data/instruction-tail/tail.jsonl \
  cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73 \
  assembled-tail

PARENT_PROCESSED=/tmp/initials-data/processed-v3
PARENT_DATA_DIR=${INITIALS_PARENT_DATA_DIR:-}
mkdir -p "$PARENT_PROCESSED"
if [ "${INITIALS_REBUILD_PARENT_DATA:-0}" = 1 ]; then
  printf 'rebuild_parent_data=1; train_chain will rebuild the parent data from pinned sources\n'
elif [ -n "$PARENT_DATA_DIR" ]; then
  copy_and_check "$PARENT_DATA_DIR/train.jsonl" \
    "$PARENT_PROCESSED/train.jsonl" \
    58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438 \
    parent-train
  copy_and_check "$PARENT_DATA_DIR/manifest.json" \
    "$PARENT_PROCESSED/manifest.json" \
    699c41482015267e4f6323d205f9ec8ea25c8806e27ebd5f9650f05b3753fd56 \
    parent-data-manifest
  copy_and_check "$PARENT_DATA_DIR/general-sd.jsonl" \
    "$PARENT_PROCESSED/general-sd.jsonl" \
    af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232 \
    parent-replay
else
  fetch "$DATA_BASE_URL/parent/train.jsonl" \
    "$PARENT_PROCESSED/train.jsonl" \
    58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438 \
    parent-train
  fetch "$DATA_BASE_URL/parent/manifest.json" \
    "$PARENT_PROCESSED/manifest.json" \
    699c41482015267e4f6323d205f9ec8ea25c8806e27ebd5f9650f05b3753fd56 \
    parent-data-manifest
  cp "$EXISTING_REPLAY" "$PARENT_PROCESSED/general-sd.jsonl"
  check_sha256 "$PARENT_PROCESSED/general-sd.jsonl" \
    af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232 \
    parent-replay
fi


if [ "$STAGE3_ENABLED" = 1 ]; then
  if [ ! -f "$STAGE3_RECIPE" ]; then
    echo "stage-3 recipe is missing: $STAGE3_RECIPE" >&2
    exit 2
  fi
  STAGE3_DATASET_PATH=$("$PYTHON_BIN" - "$STAGE3_RECIPE" <<'PYDATA'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    recipe = yaml.safe_load(handle)
dataset = recipe.get("dataset")
if not isinstance(dataset, list) or len(dataset) != 1:
    raise SystemExit("stage-3 recipe must name exactly one dataset")
print(dataset[0])
PYDATA
)
  STAGE3_DATA_SOURCE=${INITIALS_STAGE3_DATA:-$DATA_BASE_URL/stage3/proposed.jsonl}
  mkdir -p "$(dirname "$STAGE3_DATASET_PATH")"
  if [[ "$STAGE3_DATA_SOURCE" =~ ^https?:// ]]; then
    fetch "$STAGE3_DATA_SOURCE" \
      "$STAGE3_DATASET_PATH" \
      "$STAGE3_DATA_SHA256" \
      stage3-data
  else
    copy_and_check "$STAGE3_DATA_SOURCE" \
      "$STAGE3_DATASET_PATH" \
      "$STAGE3_DATA_SHA256" \
      stage3-data
  fi
fi

if [ "${INITIALS_PREPARE_ONLY:-0}" = 1 ]; then
  printf 'prepare_only=1; stopping before GPU training\n'
  exit 0
fi

CHAIN_COMMAND=(
  "$PYTHON_BIN" competition/initials/scripts/train_chain.py
  --mode chain
  --parent-recipe competition/initials/recipes/initials-v3.yaml
  --tail-recipe competition/initials/recipes/initials-v3-instruction-tail.yaml
  --output-dir "$CHAIN_OUT"
  --repo-root "$ROOT"
)
if [ "${INITIALS_REBUILD_PARENT_DATA:-0}" != 1 ]; then
  CHAIN_COMMAND+=(--skip-parent-data-build)
fi
if [ "$STAGE3_ENABLED" = 1 ]; then
  CHAIN_COMMAND+=(--stage3-recipe "$STAGE3_RECIPE")
fi
if [ "$CHAIN_PREPARE_ONLY" = 1 ]; then
  CHAIN_COMMAND+=(--prepare-only)
fi
"${CHAIN_COMMAND[@]}"
if [ "$CHAIN_PREPARE_ONLY" = 1 ]; then
  printf 'chain_prepare_only=1; stopping before training\n'
  exit 0
fi

ADAPTER_SOURCE=$CHAIN_OUT/final-adapter
FINAL_DIR=$WORK/shipped-checkpoint-1024
mkdir -p "$FINAL_DIR"
for name in adapter_config.json adapter_model.safetensors trainer_state.json training_provenance.json; do
  if [ -f "$ADAPTER_SOURCE/$name" ]; then
    cp "$ADAPTER_SOURCE/$name" "$FINAL_DIR/$name"
  fi
done
check_sha256 "$FINAL_DIR/adapter_config.json" \
  "$CONFIG_SHA256" \
  shipped-config
if [ ! -f "$FINAL_DIR/trainer_state.json" ]; then
  echo "shipped adapter is missing trainer_state.json" >&2
  exit 1
fi
"$PYTHON_BIN" - "$FINAL_DIR/trainer_state.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    state = json.load(handle)
if state.get("global_step") != 1024 or state.get("max_steps") != 1024:
    raise SystemExit(
        f"checkpoint step mismatch: global_step={state.get('global_step')} max_steps={state.get('max_steps')}"
    )
print(f"checkpoint_step={state['global_step']}")
PY
printf 'shipped_adapter_dir=%s\n' "$FINAL_DIR"
printf 'original_checkpoint1024_weight_sha256=%s\n' "$ORIGINAL_WEIGHT_SHA256"
printf 'reproduced_checkpoint1024_weight_sha256=%s\n' "$(sha256_of "$FINAL_DIR/adapter_model.safetensors")"
if [ "$STAGE3_ENABLED" = 1 ]; then
  STAGE3_DIR=$CHAIN_OUT/stage3-adapter
  if [ ! -f "$STAGE3_DIR/adapter_config.json" ]; then
    echo "stage-3 adapter is missing adapter_config.json" >&2
    exit 1
  fi
  check_sha256 "$STAGE3_DIR/adapter_config.json" \
    "$CONFIG_SHA256" \
    stage3-config
  printf 'stage3_adapter_dir=%s\n' "$STAGE3_DIR"
  printf 'stage3_weight_sha256=%s\n' "$(sha256_of "$STAGE3_DIR/adapter_model.safetensors")"
fi
printf 'receipt=%s\n' "$CHAIN_OUT/receipt.json"
