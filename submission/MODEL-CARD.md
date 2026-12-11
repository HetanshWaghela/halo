---
license: openmdw-1.1
base_model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
tags:
  - halo-competition
  - first-letter-typing
  - aac
  - peft
  - lora
---

# First-letter typing adapter for Nemotron 3.5 Bolt E2B

This model is for the White Circle Halo Competition and was trained with Halo.

Release status: this card documents one shipped adapter, instruction-tail checkpoint 1,024. The adapter bytes and training receipts are verified. The frozen typing test has run for the adapter at three seeds. The capability re-runs, plain-base comparison and fresh-set evidence are still pending and are marked exactly where they belong.

## What the model does

The adapter is a LoRA adapter for first-letter typing. The user enters the first letters of the words they mean, one or more letters at a time, and the system ranks likely continuations. The target users are people who use augmentative and alternative communication, where every key action has a cost. The adapter is trained to propose useful continuations while retaining enough general instruction following for corrective prompts such as replacing a wrong word.

The model is not a communication aid by itself. It is the text-prediction component behind a keyboard or scanning interface. The host interface must keep the typed letters authoritative and must not silently replace user text.

## Base model and adapter artifact

- Base model: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Base revision: `a72c56a64fbff24246ca8ffb44e7e445c1d08631`
- Adapter type: PEFT LoRA, rank 16, alpha 32, dropout 0
- Target modules: query, key, value, output, gate, up and down projections in the language model
- Adapter tensors: 410 bf16 tensors, 205 LoRA-A and 205 LoRA-B tensors
- Adapter weight file bytes: 48,377,240
- Adapter weight SHA-256: `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560`
- Adapter config bytes: 1,229
- Adapter config SHA-256: `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410`

The downloaded adapter files match the training run's published-adapter receipt byte for byte by SHA-256.

## Training

### Shared v3 parent

The shipped adapter starts from the v3 parent adapter, checkpoint 13,252. The parent trains for one epoch on 212,030 rows:

| data file | rows | SHA-256 |
|---|---:|---|
| `train.jsonl` | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| `general-sd.jsonl` | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |

The v3 recipe is completion-only LoRA training at maximum length 1,024, without packing. The batch shape is microbatch 8 with two accumulation microbatches, effective batch 16. The learning rate is `1e-4` with a cosine schedule, 500 warmup steps, weight decay 0.01, Adam beta2 0.95, seed 42 and data seed 42. The original checkpoint completed step 13,252 of 13,252 with train loss 0.4558 and 9,577 seconds of train runtime on one H100. The parent adapter weight SHA-256 is `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0`.

The unscaled parent was not acceptable for release. Across six full 1,428-item general-check reference runs at seeds 42, 17 and 73, its instruction drops ranged from 5.03 to 7.38 points, with mean about 6.2, and its cap-hit excess ranged from +10 to +16.

### Instruction tail and checkpoint 1,024

The shipped adapter continues the v3 parent for 1,024 additional optimizer steps on a fixed sequential tail. The tail file has 16,384 rows: 14,336 first-letter rows and 2,048 replay rows. Each update contains 14 typing rows and 2 replay rows. The replay block contains 1,300 verified rule-following rows, 127 plain instruction rows, 256 long general replay rows and 365 ordinary general replay rows. Of the 1,300 verified rule rows, 1,025 have binding rule metadata and 182 have unknown binding state; 93 are nonbinding. No rendered row exceeds 1,024 tokens.

The tail recipe uses learning rate `3.5e-5`, cosine schedule, 32 warmup steps, the same LoRA and batch shape as v3, seed 42 and sequential sampling. Checkpoints were written at steps 512 and 1,024. The tail SHA-256 is `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`.

The integrated training run used commit `5ca849c30945167365a9aee0962268028f74052c`, completed global step 1,024 of 1,024, and billed 952 Modal seconds. The final trainer log line records loss 0.2202 and mean token accuracy 0.9650. Checkpoint 512 also passed the shipping gate. Checkpoint 1,024 won the pre-registered tie-break because it had fewer length-cap hits, and it had the better long-panel typing result.

The fallback candidate was the same v3 parent scaled uniformly to 0.85. It also passed the pre-registered three-seed retention gate, but it is retired and is not part of this model repository.

## Typing results

These rows use the three unseen validation panels, filter decoding, 32 draws, temperature 1.0, top-p 1.0 and sequence log-probability ranking. They were measured once, at seed 42. They are not a three-seed typing result. The metric is exact words@3 over all rows in each panel.

| adapter, seed 42 | val-long-u exact@3 | val-everyday-u exact@3 | val-short-u exact@3 | equal-weight mean |
|---|---:|---:|---:|---:|
| v3 parent | 37.60% (197/524) | 62.00% (620/1,000) | 60.80% (912/1,500) | 53.47% |
| shipped tail checkpoint 1,024 | 38.74% (203/524) | 61.60% (616/1,000) | 60.47% (907/1,500) | 53.60% |

The shipped adapter is 0.13 points above the parent on the equal-weight mean and 1.14 points above it on the long panel in this one seed. It is slightly below the parent on the everyday and short panels.

The frozen test has run for checkpoint 1,024 at seeds 42, 17 and 73 with filter decoding, 128 draws, temperature 1.0, top-p 1.0 and sequence log-probability ranking. Exact words@3 equal-weighted across all six frozen panels was 58.94 at seed 42, 59.37 at seed 17 and 59.14 at seed 73. The three-seed mean is 59.15 percent. The previously quoted dev, tm1-cai and corrected-Turk subset mean is 62.62 percent, but the pre-measurement frozen grid defined all six panels, so the subset is diagnostic. The plain base model has not run under this exact frozen shape, so this is not yet a comparative result.

## General-capability results

The full 1,428-item general check was run at exactly three seeds: 42, 17 and 73. Positive drop means regression relative to the base model. Negative drop means improvement.

| seed | arithmetic drop | instruction drop | knowledge drop | tool-use drop | cap hits, base to tuned |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.00 | 2.01 | 0.75 | -0.77 | 12 to 13 |
| 17 | 0.17 | 1.34 | 0.50 | -0.77 | 9 to 13 |
| 73 | 0.33 | 1.34 | 1.00 | -0.77 | 10 to 11 |
| mean | 0.17 | 1.57 | 0.75 | -0.77 | mean increase +2.00 |

The pre-registered shipping gate passes: mean instruction drop 1.57, worst instruction drop 2.01, cap-hit excesses +1, +4 and +1, and worst other-category drop 1.00. The evaluation runner's stricter default 2.0-point instruction flag passes seeds 17 and 73 but not seed 42, whose measured drop is 2.0134 points.

On 154 checks in 135 held-out rule-family items at seed 42, the shipped checkpoint scored 3.90 points better than the v3 parent, with paired 95% interval -8.44 to 0.00 for tail-minus-parent. Negative means the tail is better. Its held-out-family drop against the base model was 0.0 points in that paired analysis. The held-out analysis used one seed.

## Capability extras measured on the parent v3

[PENDING: capability re-run on 1,024]

The following measurements used the unscaled v3 parent, not the shipped checkpoint. They were single runs at seed 42. They are evidence for the decoding and interaction machinery, but they are not yet measurements of checkpoint 1,024.

1. Private memory as prompt evidence, measured on the parent v3. On 100 synthetic name rows, exact@3 rose from 12% without memory to 53% with user-provided memory text in the prompt. On 50 intrusion controls, 25 Turk rows and 25 dev rows, no control was lost and two improved. This does not train a memory mechanism.
2. Non-regressing corrections, measured on the parent v3. With at most two correction searches, success rose from 72% on the first screen to 88% final on 50 Turk rows and from 50% on the first screen to 82% final on 50 dev rows. The measured runs had zero regressions and zero locked-word violations.
3. Exact search as a deep mode, measured on the parent v3. On paired first-100-row slices of dev, long-u, everyday-u and short-u, exact@3 was 45.0% for exact search against 39.0% for sampling, a paired gain of 6.00 points with 95% interval +2.82 to +9.14. On the 100 long-u rows the comparison was 43% against 32%, a gain of 11 points. These slices are harder than the full panels, so the absolute rates are not full-panel scores. Exact search cost 1 to 8 seconds per sentence on one H100 and is optional, not the default decoder.

## Remaining evaluation

[PENDING: plain and few-shot base rows]

[PENDING: fresh set]

The base rows are needed before the frozen typing result can show the adapter's gain. The fresh-set run is separate and tests generalization to items not used during development. Until those rows are filled, this card must not be read as claiming either result.

## Limitations

- The frozen typing evidence covers checkpoint 1,024 at three seeds, but the plain and few-shot base rows under the same frozen shape are missing.
- The capability extras were measured on the parent v3. They may transfer to checkpoint 1,024 because it is a continuation of that parent, but that transfer is not yet measured.
- One general-check seed, seed 42, is marginally above the evaluation runner's default 2.0-point instruction threshold even though the pre-registered three-seed gate passes.
- First-letter prediction can suggest the wrong word. The user interface must make correction easy and must not treat a prediction as user intent.
- The model is a research adapter. It has not been clinically evaluated, and it is not a medical device.

## Out of scope

This adapter does not implement a user interface, scan timing, access switch handling, personalization storage or a complete AAC application. Those belong in the host application.
