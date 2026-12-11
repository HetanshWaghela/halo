# Publication checklist

Status: single-winner package. The shipped adapter is instruction-tail checkpoint 1,024. Nothing in this checklist authorizes a push, upload, publication or post. Those steps wait for the participant's explicit instruction.

## Ready now

- The submission documents and `reproduce.sh` describe one adapter, checkpoint 1,024.
- The adapter config, weights and trainer state were downloaded once each and verified by SHA-256.
- The training receipt records commit `5ca849c30945167365a9aee0962268028f74052c`, step 1,024 of 1,024 and 952 billed Modal seconds.
- The tail dataset staging tree has a dataset card and a manifest with byte counts, row counts and SHA-256 values.
- The updated preparation path has been run on CPU against the staged bytes. It reproduced the exact prompt hash, tail layout and tail hash.

## Evidence gates before publication

1. Fill `[PENDING: capability re-run on 1,024]` in `MODEL-CARD.md`, `WRITEUP.md` and `REPRODUCE.md` with measurements made on checkpoint 1,024. Do not present the parent-v3 memory, correction or exact-search numbers as final-adapter measurements.
2. Fill `[PENDING: frozen test, 3 seeds]` with exactly three frozen-test seeds. Keep the panel names, row counts and seed IDs beside the result.
3. Fill `[PENDING: fresh set]` after the fresh-set run. Do not train on or select against that set.
4. If any new result contradicts the current evidence, stop and reassess. Do not edit the decision after the fact without recording why.
5. Complete the public dataset artifact before pinning it. This package stages the tail inputs and exact assembled tail, not the complete 200,000-row parent `train.jsonl`. The parent training file still has to be staged and uploaded, and the treatment of the three validation panels in the dataset repository still has to be decided. The immutable commit must be read only after the final dataset content is present.
6. Upload the dataset and record the immutable commit in `REPRODUCE.md` and in the reproduction command. The current marker is `[PENDING: dataset upload and immutable commit]`.
7. Run the full clean-checkout reproduction command on one H100 and record the original and reproduced adapter-weight hashes. Bitwise equality is desirable but not required; the exact data, recipe, layout and step count are required.
8. Run `submission/eval_public.sh` on the public adapter repository after the adapter upload. The script's `__PUBLIC_ADAPTER_REPO__` placeholder is intentional until the model repository exists.
9. Complete the competition manifest, one-page submission description, writeup publication and X post only after the participant approves those publication steps.

## Dataset upload commands

The dataset repository `hetanshwaghela/initials-data` already exists and is public because `replay/general-sd.jsonl` is already pinned there. Do not create it again, do not change its visibility and do not pass `--delete`; the existing replay file must remain.

After the participant approves publication, upload the staged tree as one commit with this command, replacing only the local path if the tree is moved:

```bash
hf upload hetanshwaghela/initials-data /path/to/staging/hf-dataset . \
  --repo-type dataset \
  --commit-message "Add tail-stage training artifacts"
```

Read the resulting commit SHA:

```bash
hf datasets info hetanshwaghela/initials-data --expand sha --format json
```

Because the complete parent `train.jsonl` is not in this staged tree, the commit created by the tail upload is not the final dataset pin. It is only an intermediate public commit. Record the immutable dataset commit after the complete dataset content is present. Verify that a pinned download resolves before using it in reproduction, for example:

```bash
hf download hetanshwaghela/initials-data tail/tail.jsonl \
  --repo-type dataset \
  --revision <immutable-dataset-commit> \
  --local-dir /tmp/initials-data-pin-check
```

Then compare the downloaded file with SHA-256 `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`. Check the other staged files against `manifest.json` in the same way.

## Adapter upload commands

The final adapter repository name is not yet chosen, so `<ADAPTER_REPO>` is a placeholder. After the participant approves publication, the command shape is:

```bash
hf repos create hetanshwaghela/<ADAPTER_REPO> --repo-type model --private
hf upload hetanshwaghela/<ADAPTER_REPO> /path/to/adapter-checkpoint-1024 . \
  --repo-type model \
  --commit-message "Add instruction-tail checkpoint 1024"
hf upload hetanshwaghela/<ADAPTER_REPO> /path/to/MODEL-CARD.md README.md \
  --repo-type model \
  --commit-message "Add model card"
hf repos settings hetanshwaghela/<ADAPTER_REPO> --repo-type model --public
hf models info hetanshwaghela/<ADAPTER_REPO> --expand sha,private --format json
```

Before upload, compare the staged adapter files with the receipt values:

| file | SHA-256 |
|---|---|
| `adapter_config.json` | `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410` |
| `adapter_model.safetensors` | `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560` |
| `trainer_state.json` | `3131666ba4a705e499e2fa46748da3c8c15cd674b91f737200109e838209332a` |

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
