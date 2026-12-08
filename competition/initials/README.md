# First-letter completion

This package builds, trains and evaluates a LoRA-tuned Bolt-E2B model that expands word-initial letters into one sentence.

Rebuild the data:

```bash
python competition/initials/data/build.py --cache /path/to/cache
```

It writes the training, dev and test files to `/path/to/cache/processed/`, with a manifest of counts and SHA-256 hashes.

Train the model on one H100:

```bash
bash competition/initials/scripts/train.sh competition/initials/recipes/initials.yaml
```

Evaluate a served checkpoint:

```bash
python competition/initials/evaluation/run.py --model <model-or-adapter> --seed 42 --split public-v1
```

`recipes/pilot.yaml` is the 5,000-row pilot. `recipes/initials.yaml` is the main run. Both use the pinned Bolt-E2B revision, completion-only labels, LoRA rank 16, `sdpa`, no packing and seed 42. `tests/golden/run_golden.py` verifies the tokenizer, prompt parity and label masking on CPU. `scripts/preflight_gpu.py` runs the stage-B GPU checks in order. `export/merge.sh`, `export/quantize.sh` and `export/parity.py` produce and compare the merged and quantized exports.
