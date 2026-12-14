# Submission

## Track

- Track: ft-nemotron
- Model: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: Modal
- Team lead: @HetanshWaghela
- Branch of the public fork that holds the final code: r10-final

## What changed and why

This submission post-trains Nemotron 3.5 Bolt E2B for first-letter sentence expansion, a prediction task for augmentative and alternative communication. It adds the data builders, evaluation panels, constrained-decoding evaluation path and training receipts under `competition/initials/`, plus the public reproduction package under `submission/`.

The measured artifact is checkpoint 1,024 from the instruction-repair stage. A rank-16 LoRA adapter first trains on 200,000 first-letter rows and 12,030 replay rows, then continues for 1,024 optimizer steps on 16,384 typing and replay rows. The first stage improved typing but regressed instruction following. The repair stage reduced that regression while retaining the typing behavior.

The First Lost Word experiment missed its pre-registered ship gate, so it is not part of the shipped artifact. The artifact identity and hashes are centralized in `submission/final-artifact.conf`.

## Result

The headline metric is exact words@3 equal-weighted across the six frozen panels. The three-seed means are 0.79 percent for the plain base model, 7.72 percent for the four-shot base model and 59.15 percent for the measured adapter. The four-shot comparison is the stronger reference because it uses examples in the prompt; both baseline rows and every panel and seed point are in the manifest.

On a sealed fresh set of 172 new turns, evaluated once, exact words@3 is 42.05 percent for the adapter, 1.36 percent for the four-shot base and 0.78 percent for the four-shot base with regex decoding for the initials. The adapter's first raw draw alone, 11.04 percent, is above the share of turns where any letter-valid base draw contained the intended sentence: 1.36 and 4.66 percent. All four registered comparisons passed. One person wrote the set, and there was no user study. Adapter rates here are rounded down and base rates up; the manifest holds the exact values.

Frozen comparisons use seeds 42, 17 and 73; 128 draws; temperature 1.0; top-p 1.0; filter decoding; sequence-probability ranking; plain prompts for the plain base and adapter; a four-example prompt for the four-shot base; thinking disabled.

## How to reproduce

```bash
bash submission/reproduce.sh
```

The command trains on one H100. It downloads the complete public dataset through `submission/reproduce.sh` at the immutable revision pinned there. A from-scratch rerun on one H100 took 238 minutes; its data, step, restore and configuration checks passed, and its weights differ from the shipped adapter. The rebuilt adapter scores 58.88 percent on the six frozen panels at the same three seeds, inside the pre-registered warning bands; that check started after its planned launch cutoff.

The evaluation command is:

```bash
bash submission/eval_public.sh MODEL_OR_ADAPTER SEED
```

Use seeds 42, 17 and 73. Passing the base model identifier evaluates the plain base row. Appending `instructed` evaluates the four-shot base row. The adapter repository is `hetanshwaghela/initials-nemotron-e2b-firstletters-lora`, pinned in `submission/eval_public.sh` at revision `88212fb6c2ea6ac55213c10bf23adeaa0b8972e9`.

## What it builds on

- `munimtechnologies/fewkeys`, Apache-2.0, commit `9a86850e6f99fdaaa9b27076b4b9aa6934a54e80`
- Cai et al. 2022, first-letter sentence expansion for augmentative communication

## Limits

The adapter is a research text-prediction component, not a complete communication aid and not a medical device. It needs a constrained decoder to guarantee that suggestions fit the typed letters. Exact search costs about 1 to 8 seconds per sentence on one H100 and is not the default interactive path. The sealed fresh set is 172 turns written by one person. Short formulaic exact overlaps remain in the first-stage training data after decontamination, so the frozen comparison is not enough evidence of fresh-item generalization. The offline laptop path is not measured on this adapter. No people who use augmentative communication participated in these measurements.

## Acknowledgment

- Rules read and accepted by: __ENTRANT_ACK_HANDLE__ on __ENTRANT_ACK_DATE__
