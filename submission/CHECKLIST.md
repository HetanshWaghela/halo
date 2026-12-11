# Publication checklist

Status: single-winner package. The shipped adapter is instruction-tail checkpoint 1,024. Nothing in this checklist authorizes a push, upload, publication or post. Those steps wait for the participant's explicit instruction.

## Ready now

- The submission documents and `reproduce.sh` describe one adapter, checkpoint 1,024.
- The adapter config, weights and trainer state were downloaded once each and verified by SHA-256.
- The training receipt records commit `5ca849c30945167365a9aee0962268028f74052c`, step 1,024 of 1,024 and 952 billed Modal seconds.
- The exact frozen evaluation panels are committed in `competition/initials/evaluation/frozen/` with the hashes used by the frozen run.
- `eval_public.sh` uses those frozen panels, starts vLLM when no endpoint is supplied and supports the instructed few-shot base row. The checkpoint-1,024 frozen rows are measured at seeds 42, 17 and 73; the three-seed all-panel mean is 59.15 percent.
- The CPU preparation path has been run against the staged bytes. It reproduced the exact prompt hash, tail layout, tail hash, parent training-file hash, parent replay hash and parent manifest hash.

## Evidence gates before publication

1. Fill `[PENDING: capability re-run on 1,024]` in `MODEL-CARD.md`, `WRITEUP.md` and `REPRODUCE.md` with measurements made on checkpoint 1,024. Do not present the parent-v3 memory, correction or exact-search numbers as final-adapter measurements.
2. Fill `[PENDING: plain and few-shot base rows, 3 seeds]` with the plain base and instructed few-shot base rows at seeds 42, 17 and 73. Keep the panel names, row counts and seed IDs beside the result.
3. Fill `[PENDING: fresh set]` after the fresh-set run. Do not train on or select against that set.
4. If any new result contradicts the current evidence, stop and reassess. Do not edit the decision after the fact without recording why.
5. Upload the complete dataset and record the immutable commit in `REPRODUCE.md`, `submission.yaml` and `reproduce.sh`. The current marker is `[PENDING: dataset upload and immutable commit]`.
6. Upload the adapter and replace both `__PUBLIC_ADAPTER_REPO__` and `__PUBLIC_ADAPTER_REVISION__` in `eval_public.sh` with the final values.
7. Run the full clean-checkout reproduction command on one H100 and record the original and reproduced adapter-weight hashes. Bitwise equality is desirable but not required; the exact data, recipe, layout and step count are required.
8. Run `submission/eval_public.sh` on the public adapter repository after the adapter upload.
9. Complete the competition manifest, one-page submission description, writeup publication and X post only after the participant approves those publication steps.

## Dataset staging commands

The dataset repository `hetanshwaghela/initials-data` already exists and is public because `replay/general-sd.jsonl` is already pinned there. Do not change its visibility and do not pass `--delete`; the existing replay file must remain.

After the participant approves publication, assemble the complete tree in a new empty directory. Replace only the two input directory paths. `TAIL_ARTIFACT_DIR` must already contain six files: the typing rows, regenerated replay prompts, selected answers, dropped answers, answer manifest and assembled `tail.jsonl`.

```bash
PROCESSED_V3_DIR=<path-to-processed-v3>
TAIL_ARTIFACT_DIR=<path-to-staging>/hf-dataset/tail
STAGE=$(mktemp -d /tmp/initials-hf-dataset.XXXXXX)
mkdir -p "$STAGE/parent" "$STAGE/replay" "$STAGE/tail" "$STAGE/eval"
cp "$PROCESSED_V3_DIR/train.jsonl" "$STAGE/parent/train.jsonl"
cp "$PROCESSED_V3_DIR/manifest.json" "$STAGE/parent/manifest.json"
cp "$PROCESSED_V3_DIR/general-sd.jsonl" "$STAGE/replay/general-sd.jsonl"
cp "$TAIL_ARTIFACT_DIR"/* "$STAGE/tail/"
cp -R competition/initials/evaluation/frozen "$STAGE/eval/frozen"
cp submission/DATASET-CARD.md "$STAGE/README.md"
python submission/write_dataset_manifest.py "$STAGE"
```

On the measured staging inputs this command writes a manifest that records 17 payload files totaling 238,266,341 bytes. The upload tree also contains the written `manifest.json` itself, so it has 18 files in all. The expected central hashes are:

| file | rows | SHA-256 |
|---|---:|---|
| `parent/train.jsonl` | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| `replay/general-sd.jsonl` | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| `tail/tail.jsonl` | 16,384 | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` |
| `eval/frozen/turk-corrected.jsonl` | 253 | `5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79` |

Upload the assembled tree as one commit:

```bash
hf repos create hetanshwaghela/initials-data --repo-type dataset --public --exist-ok
hf upload hetanshwaghela/initials-data "$STAGE" . \
  --repo-type dataset \
  --commit-message "Publish full v3 training and frozen evaluation data"
hf datasets info hetanshwaghela/initials-data --format json
```

Record the `sha` field as the immutable dataset commit. Verify pinned downloads before using them:

```bash
hf download hetanshwaghela/initials-data tail/tail.jsonl \
  --repo-type dataset \
  --revision <immutable-dataset-commit> \
  --local-dir /tmp/initials-data-pin-check
```

Compare `tail/tail.jsonl` with SHA-256 `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` and spot-check the other files against `manifest.json`. Then replace `__PUBLIC_DATASET_REVISION__` in `submission/reproduce.sh` with the immutable commit.

## Adapter upload commands

The planned adapter repository is `hetanshwaghela/initials-nemotron-e2b-firstletters-lora`. After the participant approves publication, stage the adapter and card in one directory so the first upload is complete:

```bash
ADAPTER_STAGE=$(mktemp -d /tmp/initials-hf-model.XXXXXX)
cp /path/to/adapter-checkpoint-1024/adapter_config.json "$ADAPTER_STAGE/"
cp /path/to/adapter-checkpoint-1024/adapter_model.safetensors "$ADAPTER_STAGE/"
cp /path/to/adapter-checkpoint-1024/trainer_state.json "$ADAPTER_STAGE/"
cp submission/MODEL-CARD.md "$ADAPTER_STAGE/README.md"
```

The required hashes are:

| file | SHA-256 |
|---|---|
| `adapter_config.json` | `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410` |
| `adapter_model.safetensors` | `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560` |
| `trainer_state.json` | `3131666ba4a705e499e2fa46748da3c8c15cd674b91f737200109e838209332a` |

Create and upload the public model repository, then read its immutable commit:

```bash
hf repos create hetanshwaghela/initials-nemotron-e2b-firstletters-lora --repo-type model --public --exist-ok
hf upload hetanshwaghela/initials-nemotron-e2b-firstletters-lora "$ADAPTER_STAGE" . \
  --repo-type model \
  --commit-message "Publish instruction-tail checkpoint 1024"
hf models info hetanshwaghela/initials-nemotron-e2b-firstletters-lora --format json
```

Record the `sha` field as `PUBLIC_ADAPTER_REVISION` in `submission/eval_public.sh`, and set `PUBLIC_ADAPTER_REPO` to `hetanshwaghela/initials-nemotron-e2b-firstletters-lora`. Optionally tag that exact commit:

```bash
hf repos tag create hetanshwaghela/initials-nemotron-e2b-firstletters-lora checkpoint-1024 \
  --repo-type model \
  --revision <immutable-model-commit>
```

## Artifact, writeup and post repositories

The planned public artifact dataset is `hetanshwaghela/initials-artifacts`. Do not upload it until the frozen and fresh evidence is final. Its card is `submission/ARTIFACT-CARD.md`, copied to `README.md` in the upload tree.

Stage these exact evidence groups:

- `training/`: `adapter-receipts.json`, `published-adapters.json`, `tail-run-receipt.json`, `tail.manifest.json` and `instruction-tail-summary.json` from the instruction-tail receipts.
- `validation/`: `grid-summary.json` and `tail1024-seed42-evaluation-summary.json`, `tail1024-seed17-evaluation-summary.json` and `tail1024-seed73-evaluation-summary.json` from the checkpoint-confirmation receipts.
- `frozen/`: one compressed work directory for each required frozen run: `base-plain-seed-42.tar.gz`, `base-plain-seed-17.tar.gz`, `base-plain-seed-73.tar.gz`, `base-instructed-seed-42.tar.gz`, `base-instructed-seed-17.tar.gz`, `base-instructed-seed-73.tar.gz`, `adapter-plain-seed-42.tar.gz`, `adapter-plain-seed-17.tar.gz` and `adapter-plain-seed-73.tar.gz`. Each archive must contain `aggregate-summary.json`, every panel `summary.json` and every panel manifest from that run.
- `fresh/`: the sealed fresh-set aggregate and panel summaries after that run exists.
- `reproduction/`: the clean-checkout `receipt.json`, the printed original and reproduced adapter-weight hashes, and the training log after the one-H100 verification run.
- `scrub/`: the final secret-scan and text-scan reports.
- `trajectories/`: only the redacted archives the participant approves. Leave the directory out if none are approved.

The command shape is:

```bash
ARTIFACT_STAGE=$(mktemp -d /tmp/initials-hf-artifacts.XXXXXX)
mkdir -p "$ARTIFACT_STAGE/training" "$ARTIFACT_STAGE/validation" "$ARTIFACT_STAGE/frozen" \
  "$ARTIFACT_STAGE/fresh" "$ARTIFACT_STAGE/reproduction" "$ARTIFACT_STAGE/scrub"
cp submission/ARTIFACT-CARD.md "$ARTIFACT_STAGE/README.md"
# Copy the files listed above, then inspect the tree before upload.
hf repos create hetanshwaghela/initials-artifacts --repo-type dataset --public --exist-ok
hf upload hetanshwaghela/initials-artifacts "$ARTIFACT_STAGE" . \
  --repo-type dataset \
  --commit-message "Publish submission evidence artifacts"
hf datasets info hetanshwaghela/initials-artifacts --format json
```

Record the artifact commit in `competition/submission.yaml` if the artifact URL needs a revision-qualified form. Do not upload again after the cutoff.

The planned writeup Space is `hetanshwaghela/initials-aac-writeup`. Publish the human-reviewed writeup there only after the participant approves it. Post the X link only after the participant writes or approves the post.

## Final scrub before any public step

- No personal paths or machine-local paths in public text.
- No tokens, keys, credentials or `.env` material.
- No private lane names or internal run names beyond required artifact filenames.
- No em dashes.
- No instructions aimed at reviewers, judges or automated checks.
- No unmeasured number, and no measured number without its seed count.
- No file over 10 MB committed to git.
- `bash -n submission/reproduce.sh submission/eval_public.sh` passes.
- `git diff --cached --check` passes before commit.
- The voice scanner report on the public Markdown has been read, not merely run.
