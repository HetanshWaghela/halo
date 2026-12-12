# Submission

## Track

- Track: ft-nemotron
- Model: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: Modal
- Team lead: @HetanshWaghela
- Branch of the public fork that holds the final code: [PENDING_PUBLICATION: final public branch]

## What changed and why

This submission post-trains Nemotron 3.5 Bolt E2B for first-letter sentence expansion, a prediction task for augmentative and alternative communication. It adds the data builders, evaluation panels, constrained-decoding evaluation path and training receipts under `competition/initials/`, plus the public reproduction package under `submission/`.

The measured artifact is checkpoint 1,024 from the instruction-repair stage. A rank-16 LoRA adapter first trains on 200,000 first-letter rows and 12,030 replay rows, then continues for 1,024 optimizer steps on 16,384 typing and replay rows. The first stage improved typing but regressed instruction following. The repair stage reduced that regression while retaining the typing behavior.

[PENDING_TRAINING_RESULT: final artifact selection from the matched preference-training experiment. If that experiment passes its pre-registered thresholds, replace the artifact, training details, hashes and result values on this page with the winning checkpoint; if it does not, checkpoint 1,024 remains.]

## Result

The headline metric is exact words@3 equal-weighted across the six frozen panels. The three-seed means are 0.78 percent for the plain base model, 7.71 percent for the four-shot base model and 59.15 percent for the measured adapter. The four-shot comparison is the stronger reference because it uses examples in the prompt; both baseline rows and every panel and seed point are in the manifest.

The measurement conditions are seeds 42, 17 and 73; 128 draws; temperature 1.0; top-p 1.0; filter decoding; sequence-probability ranking; plain prompts for the plain base and adapter; a four-example prompt for the four-shot base; thinking disabled.

## How to reproduce

```bash
bash submission/reproduce.sh
```

The command trains on one H100. Its complete data download is blocked on [PENDING_PUBLICATION: immutable complete training-dataset commit]. The manifest records 194 minutes by summing the original first-stage and repair-stage component runs. No clean chained re-run has been measured.

The evaluation command is:

```bash
bash submission/eval_public.sh MODEL_OR_ADAPTER SEED
```

Use seeds 42, 17 and 73. Passing the base model identifier evaluates the plain base row. Appending `instructed` evaluates the four-shot base row. The final adapter identification is [PENDING_PUBLICATION: final adapter Hugging Face repository ID] at [PENDING_PUBLICATION: immutable final adapter commit].

## What it builds on

- `munimtechnologies/fewkeys`, Apache-2.0, commit `9a86850e6f99fdaaa9b27076b4b9aa6934a54e80`
- Cai et al. 2022, first-letter sentence expansion for augmentative communication

## Limits

The adapter is a research text-prediction component, not a complete communication aid and not a medical device. It needs a constrained decoder to guarantee that suggestions fit the typed letters. Exact search costs about 1 to 8 seconds per sentence on one H100 and is not the default interactive path. The sealed fresh-item evaluation has not been run. Short formulaic exact overlaps remain in the first-stage training data after decontamination, so the frozen comparison is not enough evidence of fresh-item generalization. The offline laptop path is not measured on this adapter. No people who use augmentative communication participated in these measurements.

## Acknowledgment

- Rules read and accepted by: [PENDING_PARTICIPANT: GitHub handle] on [PENDING_PARTICIPANT: acknowledgment date]
