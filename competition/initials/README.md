# First-letter completion

This package builds, trains and evaluates a LoRA-tuned Bolt-E2B model that expands word-initial letters into one sentence.

Rebuild the data:

```bash
python -m competition.initials.data.build --cache /mnt/halo/data
```

This writes `/mnt/halo/data/processed/`, including `train.jsonl`, `pilot-5k.jsonl`, `taskmaster1-test.jsonl` and a manifest of counts and SHA-256 hashes. The recipes read the training files from that fixed path.

The full rebuild-and-train command is:

```bash
python -m competition.initials.data.build --cache /mnt/halo/data && bash competition/initials/scripts/train.sh competition/initials/recipes/initials.yaml
```

To build the files outside the Modal machine, use a local cache directory and upload the processed folder to the run volume:

```bash
python -m competition.initials.data.build --cache /path/to/cache
bash competition/initials/scripts/upload_data.sh /path/to/cache/processed
```

The upload writes the same files under `data/processed/` in the `initials-halo-runs` volume, where they are visible to the training job as `/mnt/halo/data/processed/`. Run the Modal training job with:

```bash
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/initials.yaml
```

Train the model on a machine that already has the processed files:

```bash
bash competition/initials/scripts/train.sh competition/initials/recipes/initials.yaml
```

Evaluate a served checkpoint:

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python -m competition.initials.evaluation.run --model <model-or-adapter> --seed 42 --split public-v1 --input-file /mnt/halo/data/processed/taskmaster1-test.jsonl
```

`recipes/pilot.yaml` is the 5,000-row pilot. `recipes/initials.yaml` is the main run. Both use the pinned Bolt-E2B revision, completion-only labels, LoRA rank 16, `sdpa`, no packing and seed 42. `tests/golden/run_golden.py` verifies the tokenizer, prompt parity and label masking on CPU. `scripts/preflight_gpu.py` runs the stage-B GPU checks in order. `export/merge.sh`, `export/quantize.sh` and `export/parity.py` produce and compare the merged and quantized exports.
