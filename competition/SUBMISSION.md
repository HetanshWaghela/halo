# Submission

## Track

- Track: ft-nemotron
- Model: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @HetanshWaghela
- Branch of the public fork that holds the final code: [PENDING: final public branch]

## What changed and why

This submission post-trains Nemotron 3.5 Bolt E2B for first-letter sentence expansion, a prediction task for augmentative and alternative communication. It adds the data builders, evaluation panels, constrained-decoding evaluation path and training receipts under `competition/initials/`, plus the public reproduction package under `submission/`. The shipped artifact is instruction-tail checkpoint 1,024: the v3 parent LoRA continued for 1,024 steps on a fixed typing-and-replay mixture. The tail exists because the parent improved typing but regressed instruction following; the replay tail reduced that regression while retaining the typing behavior.

## Result

The headline metric is exact words@3 across the frozen typing panels. The frozen three-seed base and adapter numbers are not filled yet, so this draft intentionally reports no unmeasured result. The measurement conditions are seeds 42, 17 and 73; 128 draws; temperature 1.0; top-p 1.0; filter decoding; sequence log-probability ranking; plain prompts; thinking disabled.

## How to reproduce

```bash
bash submission/reproduce.sh
```

The command trains on one H100. Before publication, `INITIALS_DATA_REVISION` inside the script must be set to the immutable public dataset commit. A clean chained re-run has not yet been measured, so the manifest leaves its minutes empty.

## What it builds on

- `munimtechnologies/fewkeys`, Apache-2.0, commit `9a86850e6f99fdaaa9b27076b4b9aa6934a54e80`
- Cai et al. 2022, first-letter sentence expansion for augmentative communication

## Limits

The adapter is a research text-prediction component, not a complete communication aid and not a medical device. It needs a constrained decoder to guarantee that suggestions fit the typed letters. Exact search costs about 1 to 8 seconds per sentence on one H100 and is not the default path. Frozen-test, fresh-item, checkpoint-1,024 capability, public-writeup, X-post, artifact-upload and offline-laptop evidence are still incomplete in this draft.

## Acknowledgment

- Rules read and accepted by: [PENDING: @github-handle, YYYY-MM-DD]
