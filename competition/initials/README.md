# First-letter completion

This package builds, trains and evaluates a LoRA-tuned Bolt-E2B model that expands word-initial letters into one sentence.

Rebuild the data outside the checkout:

```bash
python -m competition.initials.data.build \
  --cache /tmp/initials-data-cache \
  --output /tmp/initials-data/processed
```

The cache outside the checkout holds the pinned source downloads. The command writes `/tmp/initials-data/processed/`, including `train.jsonl`, `general.jsonl`, `pilot-5k.jsonl`, `general-pilot.jsonl`, `taskmaster1-test.jsonl` and a manifest of counts and SHA-256 hashes. That processed directory is outside the repository and rebuilt before training.

The full rebuild-and-train command for the two-stage lr1 run is:

```bash
bash competition/initials/scripts/train.sh \
  competition/initials/recipes/initials-lr1.yaml \
  competition/initials/recipes/initials-cooldown.yaml
```

With one recipe `train.sh` keeps the single-stage behavior. With the cooldown recipe as its second argument it also builds `/tmp/initials-data/processed/cooldown-mix.jsonl`, a deterministic interleaved mix of 2,400 replay rows and 2,400 clean typing rows. After the main run it verifies that the newest checkpoint is a complete adapter checkpoint and runs 300 cooldown steps with a fresh optimizer and learning-rate schedule. The cooldown writes `/tmp/initials-checkpoints/initials-cooldown`.

Run a single-stage training job on Modal with:

```bash
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/initials.yaml
```

The Modal job rebuilds the data inside the job, so it follows the same path as a clean checkout. It copies checkpoints from `/tmp/initials-checkpoints` into the run volume when training finishes.

Evaluate a served checkpoint:

```bash
python -m competition.initials.evaluation.prepare \
  --manifest /tmp/initials-data/processed/manifest.json \
  --cache /tmp/initials-eval-cache --split public-v1
VLLM_SERVER_URL=http://127.0.0.1:8000 python -m competition.initials.evaluation.run \
  --model <model-or-adapter> --seed 42 --split public-v1 --cache /tmp/initials-eval-cache \
  --output-dir /tmp/initials-eval-results
```

Rank the saved checkpoints on the locked dev panel and reject checkpoints whose general-skills drop exceeds 2 points:

```bash
python competition/initials/scripts/pick_checkpoint.py \
  --checkpoint-root /tmp/initials-checkpoints/initials-main \
  --dev-file /tmp/initials-data/processed/dev.jsonl \
  --general-file competition/initials/data/general_prompts.jsonl \
  --general-base-model <base-model-name>
```

`recipes/pilot.yaml` is the small pilot. `recipes/initials.yaml` is the main run. Both use the pinned Bolt-E2B revision, completion-only labels, LoRA rank 16, `sdpa`, no packing and seed 42. `tests/golden/run_golden.py` verifies the tokenizer, prompt parity and label masking on CPU. `scripts/preflight_gpu.py` runs the stage-B GPU checks in order. `export/merge.sh`, `export/quantize.sh` and `export/parity.py` produce and compare the merged and quantized exports.
