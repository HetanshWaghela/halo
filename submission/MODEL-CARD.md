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

**Draft status:** this card documents two candidate adapters before the final adapter is chosen. It is not yet a published model card. The final public repository must contain only the chosen adapter and must remove the other variant section. The published card must state that the model is for the White Circle Halo Competition.

This model is for the White Circle Halo Competition and was trained with Halo.

## What the model does

The adapter is a LoRA adapter for first-letter typing. The user enters the first letters of the words they mean, one or more letters at a time, and the system ranks likely continuations. The target users are people who use augmentative and alternative communication, where every key action has a cost. The adapter is trained to propose useful continuations while retaining enough general instruction following for corrective prompts such as replacing a wrong word.

The model is not a communication aid by itself. It is the text-prediction component behind a keyboard or scanning interface.

## Base model

- Base model: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Base revision: `a72c56a64fbff24246ca8ffb44e7e445c1d08631`
- Adapter type: PEFT LoRA, rank 16, alpha 32, dropout 0
- Target modules: query, key, value, output, gate, up and down projections in the language model
- Adapter config SHA-256: `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410`

## Shared v3 training recipe

Both candidates start from the same v3 parent adapter, checkpoint 13,252. The parent trains for one epoch on 212,030 rows:

| data file | rows | SHA-256 |
|---|---:|---|
| `train.jsonl` | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| `general-sd.jsonl` | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |

The v3 recipe is completion-only LoRA training at maximum length 1,024, without packing. The batch shape is microbatch 8 with two accumulation microbatches, effective batch 16. The learning rate is `1e-4` with a cosine schedule, 500 warmup steps, weight decay 0.01, Adam beta2 0.95, seed 42 and data seed 42. The original checkpoint completed step 13,252 of 13,252 with train loss 0.4558 and 9,577 seconds of train runtime on one H100. The parent adapter weight SHA-256 is `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0`.

The unscaled parent is not a ship candidate. On the full 1,428-item general check at seed 42, it lost 7.38 points of instruction following in one run and had 19 length-cap hits against 13 for the base model. That regression motivated both candidates below.

## Candidate A

Candidate A continues the v3 parent for 1,024 additional optimizer steps on a fixed sequential tail and ships checkpoint 512. Checkpoint 1,024 was also trained and screened, but candidate A is checkpoint 512.

The tail file has 16,384 rows: 14,336 first-letter rows and 2,048 replay rows. Each update contains 14 typing rows and 2 replay rows. The replay block contains 1,300 verified rule-following rows, 127 plain instruction rows, 256 long general replay rows and 365 ordinary general replay rows. Of the 1,300 verified rule rows, 1,025 have binding rule metadata and 182 have unknown binding state; 93 are nonbinding. No rendered row exceeds 1,024 tokens.

The tail recipe uses learning rate `3.5e-5`, cosine schedule, 32 warmup steps, the same LoRA and batch shape as v3, seed 42 and sequential sampling. Checkpoints are written at steps 512 and 1,024. The published artifact for checkpoint 512 has adapter weight SHA-256 `79c228f235a99b3ae5ef88dc07389d0992a0574a6d051708ae327934cd896d44` and the same adapter config hash as the parent. The integrated training run used commit `5ca849c30945167365a9aee0962268028f74052c`, billed 952 Modal seconds, and wrote a receipt that validates its inputs, layout and output hashes.

### Candidate A results

All typing rows below use the three unseen validation panels, filter decoding, 32 draws, temperature 1.0, top-p 1.0 and sequence log-probability ranking. They were measured once, at seed 42. They are not a three-seed typing result.

| adapter, seed 42 | val-long-u exact@3 | val-everyday-u exact@3 | val-short-u exact@3 | equal-weight mean |
|---|---:|---:|---:|---:|
| v3 parent | 37.60% (197/524) | 62.00% (620/1,000) | 60.80% (912/1,500) | 53.47% |
| candidate A, tail 512 | 38.55% (202/524) | 61.50% (615/1,000) | 60.13% (902/1,500) | 53.39% |

The candidate-A mean is 0.08 points below the parent mean in this single seed, within the measured run-to-run spread. The parent numbers in the later scaling confirmation were 37.60%, 61.70% and 60.27%, mean 53.19%, also seed 42. The difference shows that one-seed differences of a few tenths of a point are not stable evidence by themselves.

The 298-item instruction-only screen at seed 42 measured a 1.34-point instruction-following drop for candidate A. The full 1,428-item general check at seed 42 measured:

| category | base pass rate | candidate A pass rate | drop in points | paired 95% interval for tuned minus base |
|---|---:|---:|---:|---:|
| instruction | 89.60% | 88.59% | 1.01 | -3.69 to +1.34 |
| arithmetic | 35.50% | 35.67% | -0.17 | -1.67 to +1.83 |
| knowledge | 63.25% | 62.25% | 1.00 | -3.00 to +1.00 |
| tool use | 72.31% | 72.31% | 0.00 | -3.08 to +3.08 |

Negative drop means improvement. The full general check had 12 base cap hits and 13 candidate-A cap hits. The result is one seed; the three-seed confirmation is incomplete.

On 154 checks in 135 held-out rule-family items at seed 42, candidate A scored 3.90 points better than the v3 parent, with paired 95% interval -8.39 to +0.61 for tail-minus-parent. The paired statistic is meaningful because the shared base outputs cancel, but the strict decision script still rejects the pair because the two runs generated their own base outputs. Treat it as supporting evidence; the confirmation is incomplete. The family breakdown is heterogeneous: the sections family is worse by 9.09 points and the word-count family by 7.14 points in the full-coverage table.

## Candidate B

Candidate B does not train after checkpoint 13,252. It scales every LoRA-B tensor of the v3 parent by 0.85 at inference time. LoRA-A tensors and the adapter config are unchanged. For each scaled adapter tensor, the effective weight delta is 0.85 times the usual PEFT delta. The scaling receipt records 205 tensors scaled, selection kind `uniform`, lambda 0.85, input weight SHA-256 `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0`, output weight SHA-256 `5bbd598cc4512e552ecbd2a865b9793dffa2948338e7ee378d07630e86380d43`, and unchanged config SHA-256 `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410`.

### Candidate B results

The typing evaluation is one seed, seed 42, under the same decoding settings as candidate A:

| adapter, seed 42 | val-long-u exact@3 | val-everyday-u exact@3 | val-short-u exact@3 | equal-weight mean |
|---|---:|---:|---:|---:|
| v3 parent | 37.60% (197/524) | 61.70% (617/1,000) | 60.27% (904/1,500) | 53.19% |
| candidate B, scale 0.85 | 37.02% (194/524) | 60.80% (608/1,000) | 60.87% (913/1,500) | 52.90% |

The candidate-B mean is 0.29 points below the v3 parent mean in this single seed.

The full 1,428-item general check was run at exactly three seeds, 42, 17 and 73. Positive drop means regression:

| seed | arithmetic drop | instruction drop | knowledge drop | tool-use drop | cap hits, base to tuned |
|---:|---:|---:|---:|---:|---:|
| 42 | -0.33 | 2.35 | -0.25 | -0.77 | 11 to 16 |
| 17 | -0.33 | 3.36 | -0.25 | -0.77 | 11 to 14 |
| 73 | -0.50 | 3.69 | -0.25 | -0.77 | 13 to 13 |
| mean | -0.39 | 3.13 | -0.25 | -0.77 | mean increase +2.67 |

The instruction-following mean drop is 3.13 points and the worst seed is 3.69 points. The other category means are improvements or unchanged within rounding. Cap hits increase by 5, 3 and 0 across the three seeds. Under the round-specific rule of mean instruction drop at most 4.0, worst drop at most 4.5, other categories within 2.5 and mean cap-hit increase within +3, these three seeds pass. The evaluation runner still marks each seed as failing its stricter default 2.0-point threshold, and the seed-42 cap-hit increase alone is +5.

## Capability extras and what they were measured on

These extras were measured on the unscaled v3 parent unless stated otherwise. The recorded grid entries were single runs at seed 42. They have not yet been re-run on candidate A or candidate B.

1. **Private memory as prompt evidence.** On 100 synthetic name rows, exact@3 rose from 12% without memory to 53% with user-provided memory text in the prompt. On 50 intrusion controls, 25 Turk rows and 25 dev rows, no control was lost and two improved. This used exact search on the unscaled v3 parent. It is prompt evidence and does not train a memory mechanism.
2. **Non-regressing corrections.** With at most two correction searches, first-screen success rose from 72% to 88% on 50 Turk rows and from 50% to 82% on 50 dev rows. The measured runs had zero regressions and zero locked-word violations. The correction loop used exact search on the unscaled v3 parent.
3. **Exact search as an optional deep mode.** On paired first-100-row slices of dev, long-u, everyday-u and short-u, exact@3 was 45.0% for exact search against 39.0% for sampling, a paired gain of 6.00 points with 95% interval +2.82 to +9.14. On the 100 long-u rows the comparison was 43% against 32%. These slices are harder than the full panels, so the absolute rates are not full-panel scores. Exact search cost 1 to 8 seconds per sentence on one H100 and is optional, not the default decoder.
4. **Offline laptop application.** A laptop demonstration is planned, and no final claim is made here. The only completed export evidence is an E-series fallback adapter. It was not measured on candidate A or B. Measure this item on the shipped adapter before claiming it publicly.

## Limitations

- The typing scores for both candidates are single-seed measurements. No candidate has a completed three-seed typing confirmation on the final validation panels.
- Candidate B has exactly three general-check seeds. Candidate A has one full general-check seed and one additional screen seed; its planned three-seed confirmation did not complete.
- The Modal spend limit interrupted the planned confirmation and capability re-runs. It did not interrupt the already completed v3 training, tail training, adapter scaling or candidate-B general confirmation.
- The validation panels are unseen development panels; the sealed fresh test set remains separate. Fresh-set evaluation remains outstanding.
- The exact-search, memory and correction measurements used the unscaled v3 parent. They may transfer to the candidates because both derive from that parent, but that transfer is not yet measured.
- First-letter prediction can suggest the wrong word. The interface must keep the typed letters authoritative and must not silently replace user text.
- The model is a research adapter. It has not been clinically evaluated, and it is not a medical device.

## Out of scope

This adapter does not implement a user interface, scan timing, access switch handling, personalization storage or a complete AAC application. Those belong in the host application.
