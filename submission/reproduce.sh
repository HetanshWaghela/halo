#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: bash submission/reproduce.sh A|B

Reproduce one of the two candidate adapters from a clean checkout on one H100.
A trains the v3 parent, assembles the verified instruction tail, trains 1,024
tail steps, and selects checkpoint-512. B trains the v3 parent and scales its
LoRA B matrices uniformly by 0.85.

Outputs stay under /tmp. Set INITIALS_REPRODUCE_ROOT to choose another work
directory. Set INITIALS_DATA_REVISION to the final immutable commit of
hetanshwaghela/initials-data before using candidate A; the default is main
because the tail artifacts have not been published yet. INITIALS_TAIL_ARTIFACT_DIR
can point at a local staging directory during the pre-publication check, and
INITIALS_PREPARE_ONLY=1 stops after validating and assembling the data.
USAGE
}

if [ "$#" -ne 1 ]; then
  usage
  exit 2
fi

CANDIDATE=$1
case "$CANDIDATE" in
  A|a) CANDIDATE=A ;;
  B|b) CANDIDATE=B ;;
  *) usage; exit 2 ;;
esac

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python}

LOWER=$(printf '%s' "$CANDIDATE" | tr 'A-Z' 'a-z')
WORK=${INITIALS_REPRODUCE_ROOT:-/tmp/initials-reproduce-$LOWER}
CHAIN_OUT=$WORK/chain
DATA_REPO=${INITIALS_DATA_REPO:-hetanshwaghela/initials-data}
DATA_REVISION=${INITIALS_DATA_REVISION:-main}
DATA_BASE_URL="https://huggingface.co/datasets/$DATA_REPO/resolve/$DATA_REVISION"
REPLAY_URL="https://huggingface.co/datasets/hetanshwaghela/initials-data/resolve/14ad8d3ead15a3655a5fbe29ddbdead893006747/replay/general-sd.jsonl"
BASE_URL="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631"

if [ "$CANDIDATE" = A ] && [ "$DATA_REVISION" = main ]; then
  echo "warning: INITIALS_DATA_REVISION is main; set it to the final immutable dataset commit for a pinned reproduction" >&2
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
  if [ ! -f "$destination" ]; then
    temporary="$destination.download"
    rm -f "$temporary"
    curl -fL --retry 3 --connect-timeout 30 -o "$temporary" "$url"
    mv "$temporary" "$destination"
  fi
  check_sha256 "$destination" "$expected" "$label"
}

mkdir -p "$WORK"
printf 'candidate=%s\n' "$CANDIDATE"
printf 'work=%s\n' "$WORK"

if [ "$CANDIDATE" = A ]; then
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
      if [ ! -f "$destination" ]; then
        cp "$TAIL_ARTIFACT_DIR/$name" "$destination"
      fi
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

  if [ "${INITIALS_PREPARE_ONLY:-0}" = 1 ]; then
    printf 'prepare_only=1; stopping before GPU training\n'
    exit 0
  fi

  "$PYTHON_BIN" competition/initials/scripts/train_chain.py \
    --mode chain \
    --parent-recipe competition/initials/recipes/initials-v3.yaml \
    --tail-recipe competition/initials/recipes/initials-v3-instruction-tail.yaml \
    --output-dir "$CHAIN_OUT" \
    --repo-root "$ROOT"

  TAIL_CHECKPOINT=$CHAIN_OUT/training/tail/checkpoint-512
  FINAL_DIR=$WORK/candidate-a-checkpoint-512
  mkdir -p "$FINAL_DIR"
  for name in adapter_config.json adapter_model.safetensors trainer_state.json training_provenance.json; do
    if [ -f "$TAIL_CHECKPOINT/$name" ]; then
      cp "$TAIL_CHECKPOINT/$name" "$FINAL_DIR/$name"
    fi
  done
  check_sha256 "$FINAL_DIR/adapter_config.json" \
    d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410 \
    candidate-a-config
  printf 'candidate_a_adapter=%s\n' "$FINAL_DIR"
  printf 'original_candidate_a_weight_sha256=79c228f235a99b3ae5ef88dc07389d0992a0574a6d051708ae327934cd896d44\n'
  printf 'reproduced_candidate_a_weight_sha256=%s\n' "$(sha256_of "$FINAL_DIR/adapter_model.safetensors")"
  printf 'receipt=%s\n' "$CHAIN_OUT/receipt.json"
else
  "$PYTHON_BIN" competition/initials/scripts/train_chain.py \
    --mode parent \
    --parent-recipe competition/initials/recipes/initials-v3.yaml \
    --output-dir "$CHAIN_OUT" \
    --repo-root "$ROOT"

  SCALED_DIR=$WORK/candidate-b-uniform085
  "$PYTHON_BIN" competition/initials/scripts/scale_adapter.py \
    --input "$CHAIN_OUT/parent-adapter" \
    --output "$SCALED_DIR" \
    --lambda 0.85
  printf 'candidate_b_adapter=%s\n' "$SCALED_DIR"
  printf 'original_candidate_b_weight_sha256=5bbd598cc4512e552ecbd2a865b9793dffa2948338e7ee378d07630e86380d43\n'
  printf 'reproduced_candidate_b_weight_sha256=%s\n' "$(sha256_of "$SCALED_DIR/adapter_model.safetensors")"
  printf 'scale_receipt=%s\n' "$SCALED_DIR/scale-receipt.json"
  printf 'training_receipt=%s\n' "$CHAIN_OUT/receipt.json"
fi
