# First-letter completion

This package builds, trains and evaluates a LoRA-tuned Bolt-E2B model that expands word-initial letters into one sentence.

Rebuild the data inside the checkout:

```bash
python -m competition.initials.data.build \
  --cache /tmp/initials-data-cache \
  --output competition/initials/data/processed
```

The cache outside the checkout holds the pinned source downloads. The command writes `competition/initials/data/processed/`, including `train.jsonl`, `general.jsonl`, `pilot-5k.jsonl`, `general-pilot.jsonl`, `taskmaster1-test.jsonl` and a manifest of counts and SHA-256 hashes. That processed directory is git-ignored and rebuilt before training.

The full rebuild-and-train command is:

```bash
bash competition/initials/scripts/train.sh competition/initials/recipes/initials.yaml
```

Run the same training job on Modal with:

```bash
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/initials.yaml
```

The Modal job rebuilds the data inside the job, so it follows the same path as a clean checkout. It copies checkpoints from `/tmp/initials-checkpoints` into the run volume when training finishes.

Evaluate a served checkpoint:

```bash
python -m competition.initials.evaluation.prepare \
  --manifest competition/initials/data/processed/manifest.json \
  --cache /tmp/initials-eval-cache --split public-v1
VLLM_SERVER_URL=http://127.0.0.1:8000 python -m competition.initials.evaluation.run \
  --model <model-or-adapter> --seed 42 --split public-v1 --cache /tmp/initials-eval-cache \
  --output-dir /tmp/initials-eval-results
```

Rank the saved checkpoints on the locked dev panel and reject checkpoints whose general-skills drop exceeds 2 points:

```bash
python competition/initials/scripts/pick_checkpoint.py \
  --checkpoint-root /tmp/initials-checkpoints/initials-main \
  --dev-file competition/initials/data/processed/dev.jsonl \
  --general-file competition/initials/data/general_prompts.jsonl \
  --general-base-model <base-model-name>
```

`recipes/pilot.yaml` is the small pilot. `recipes/initials.yaml` is the main run. Both use the pinned Bolt-E2B revision, completion-only labels, LoRA rank 16, `sdpa`, no packing and seed 42. `tests/golden/run_golden.py` verifies the tokenizer, prompt parity and label masking on CPU. `scripts/preflight_gpu.py` runs the stage-B GPU checks in order. `export/merge.sh`, `export/quantize.sh` and `export/parity.py` produce and compare the merged and quantized exports.
