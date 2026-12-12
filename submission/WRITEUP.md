# First-letter typing with Nemotron 3.5 Bolt E2B

Team lead: @HetanshWaghela

A laptop-sized 2B model recovers the intended sentence in three suggestions 59.15% of the time, where even perfect selection from the valid 128-guess pool of the four-shot base model could recover only 8.27%. The same frozen comparison shows that post-training raises raw letter-valid generation from 9.62% to 74.68% before ranking.

| Measurement | Plain base | Four-shot base | Shipped adapter |
|---|---:|---:|---:|
| Raw samples satisfying the initials | 2.37% | 9.62% | 74.68% |
| Intended sentence anywhere in the valid 128-sample pool | 0.78% | 8.27% | 68.14% |
| Exact@3 | 0.78% | 7.71% | 59.15% |
| Exact@3 on unseen, non-near-duplicate wording | 0.16% | 2.51% | 44.23% |

This entry post-trains `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`, revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631`, for first-letter sentence expansion in augmentative and alternative communication. The input is the conversation plus the first letter of each intended word. With constrained decoding, the output is a small ranked set of complete sentences that obey those letters. The shipped artifact is a LoRA adapter, not a decoding-only system.

## 1. Method

### Post-training

The first training stage fitted a rank-16 LoRA adapter on 200,000 first-letter rows and 12,030 general replay rows. Training used completion-only loss, maximum length 1,024, no packing, learning rate `1e-4`, cosine decay and seed 42. Replay answers came from the same base model, so the adapter was not distilled from another model's style. In the first-letter training file, 45,410 of 200,000 rows, or 22.705%, use partially spelled word slots; the rest are clean letters, keyboard-typo rows, doubled-letter rows or skipped-letter rows.

That first stage improved typing but damaged instruction following. A typing system still has to obey commands such as replacing one word, so this regression made the first-stage adapter unsuitable for release. The shipped repair stage continued that adapter for 1,024 optimizer steps on 16,384 rows: 14,336 first-letter rows and 2,048 replay rows. The replay portion mixed verified rule-following answers, plain instruction answers and general replay. The repair stage used learning rate `3.5e-5`, the same completion-only loss and the same adapter shape. Checkpoint 1,024 is shipped because it passed the pre-registered retention gate and won the registered tie-break on length-cap hits and long typing rows.

The training data was filtered against the evaluation targets. Exact overlaps of four or more normalized words, and contextless overlaps of two or more words, were removed. Short generic exact overlaps remain in the first-stage data, so the frozen score is evidence about the shipped artifact under the committed panels, while a sealed fresh-item test would be separate evidence.

The pinned first-letter training sources are Taskmaster-2 `d92cb6af`, Persona-Chat `a29567f7`, MultiWOZ 2.2 `fe0c8e65`, ABCD v1.1 `6b8700ce`, STAR `30589750`, the Vertanen AAC Zenodo record `23565608`, BlendedSkillTalk archive hash `5fbed006` and SODA `fdc848ab`. Taskmaster-1 and Taskmaster-3 use the same upstream Taskmaster revision and are evaluation-only; the development panel is drawn from Taskmaster-2 dev. Replay prompts come from OpenAssistant oasst2 `179dd21f` and GSM8K `740312ad`. Their licenses include CC BY 4.0, MIT and Apache 2.0. The dataset card gives the exact source mapping, row counts, filtering and hashes.

### Diagnostic preference training

The next training stage is designed around the model's own measured near misses. It mines new training turns that do not overlap the training or evaluation rows, decodes them with the shipped adapter, and turns the failure cases into preference pairs. The correct sentence is the chosen answer. The rejected answer is one of three measured kinds of mistake:

1. a minimal one-word rival, where the model's sentence differs from the intended sentence at one position; mining prioritizes cases where the intended sentence never appeared in any saved guess list;
2. a letter-breaking draw, the most probable model output that violates the typed letters;
3. a close valid rival, another high-scoring letter-valid wrong sentence.

The training objective is reference-free smooth-margin preference optimization: the model is trained to put the chosen answer above the rejected answer without keeping a frozen reference model in memory. Plain supervised training can teach the correct sentence, but it cannot by itself teach the model that its own near miss was wrong. The control arm therefore trains on the same chosen answers, the same row multiplicities, the same replay rows and the same number of updates. The only intended difference is the preference signal.

## 2. Discovery

The failure analysis used 3,024 saved validation rows and compared the shipped adapter's sampled guesses with its deeper exact-search candidates. Exact@3 means that at least one of the first three displayed sentences exactly matches the intended words after the evaluation normalization.

Most failure happens before ranking. In final exact@3 misses, the intended sentence is absent from every saved candidate pool in 83.7% of cases [81.6, 85.8]. Ranking cannot recover those rows because the right sentence was never generated. The strict oracle headroom from exact-search candidates already sitting at ranks 4 to 10 is only 3.02 equal-weighted panel points, or 4.30 points when every deeper candidate is counted. Pool-absent misses exactly one word away from a displayed sentence account for 15.55 points. That anatomy motivated training generation rather than adding another reranker.

The uncertainty result is a system capability of the trained adapter plus the constrained sampling stack, not a trained-against-base comparison. The system carries usable information about where it is uncertain. The agreement share of the most common sampled candidate predicts final exact@3 with an equal-weighted AUROC of 0.855. On 482 one-word-away misses where the wrong position is unambiguous, the most uncertain word position is the wrong one 58.1% of the time [53.9, 62.4], against 16.9% for a random position. For proper names the rate is 81.0% [72.2, 89.5]. The signal is not a calibrated probability, and it is much weaker on long turns, so it is evidence that the model localizes some of its own errors, not a stand-alone confidence score.

This capability result and the miss anatomy point to the same conclusion. The model often knows which word it cannot resolve, and in the pool-absent rows the needed word is not in any candidate list. Filtering, paging and reranking cannot create that word. The training stage in the Method section is the direct response.

## 3. Controlled experiment

The controlled experiment compares the preference-trained adapter with a matched plain-training control. Both arms start from the same shipped checkpoint, see the same correct answers, row multiplicities, replay rows, length mix and update count, and save checkpoints at the same steps. The attribution rule is strict: the preference method is credited only if it beats the matched control with a positive paired interval. A gain over the current checkpoint alone is only evidence that more training helped.

The pre-registered accuracy gate is at least +2.0 exact@3 points over the shipped adapter under identical 128-draw constrained decoding, with a dialogue-clustered lower bound above zero and no validation panel worse by more than 2.5 points. Exact@3 under the two-stage decoder, which takes 32 samples first and exact-searches low-confidence rows, must not regress. The general-behavior gate keeps the mean instruction drop to at most 3.0 points, the worst seed to at most 4.0, the length-cap excess to at most +3, and other categories within 2.5 points. Held-out rule families must be no more than 0.5 points worse than the first-stage adapter. If the accuracy gate fails, the negative result is reported instead of being tuned away.

[RESULT PENDING: filled after the matched experiment; if it fails the ship gate this section reports the negative]

## 4. Results

### Frozen comparison

The primary metric is exact words@3, equal-weighted across six frozen panels. Every row in this comparison used the same committed panels, 128 draws, temperature 1.0, top-p 1.0, constraint filtering and sequence-probability ranking. The few-shot base row receives four examples in its prompt; the plain base row and the shipped adapter use plain prompts. Panel values are three-seed means.

| Frozen panel | Plain base | Four-shot base | Shipped adapter |
|---|---:|---:|---:|
| Taskmaster-1 paper panel, 634 rows | 0.16% | 8.31% | 64.20% |
| Vertanen AAC panel, 253 rows | 0.00% | 9.62% | 69.96% |
| corrected Vertanen AAC panel, 253 rows | 0.00% | 10.67% | 72.33% |
| development panel, 500 rows | 0.20% | 0.80% | 51.33% |
| Taskmaster-3, 503 rows | 3.25% | 10.40% | 46.59% |
| Taskmaster-1 first 1,000 rows | 1.10% | 6.47% | 50.50% |
| Equal-weight mean | 0.78% | 7.71% | 59.15% |
| Micro mean | 0.93% | 7.16% | 56.09% |

Per-seed equal-weight means:

| Seed | Plain base | Four-shot base | Shipped adapter | Adapter minus four-shot |
|---:|---:|---:|---:|---:|
| 42 | 0.79% | 7.69% | 58.94% | +51.25 points |
| 17 | 0.74% | 7.70% | 59.37% | +51.67 points |
| 73 | 0.82% | 7.74% | 59.14% | +51.40 points |
| Mean | 0.78% | 7.71% | 59.15% | +51.44 points |

The gain over the plain base is +58.37 points. All three systems were recomputed independently from 54 row files, covering three systems, three seeds and six panels. The recomputation checked the frozen input hashes, counted valid draws from the raw samples, rebuilt the displayed ranking from each saved candidate pool and ranking contract, and compared exact@3 plus strict exact@3 with the saved summaries. All 54 summary checks matched. The comparison controls decoding and panels and does not measure fresh-item generalization.

### General behavior

The full 1,428-item general check ran at seeds 42, 17 and 73. Its arithmetic items come from GSM8K test `740312ad`, knowledge items from QASC validation `a34ba204`, instruction items from IFEval `966cd895`, and tool-use items from project-written prompts. Positive drop means regression relative to the base model.

| Seed | Instruction drop | Length-cap excess | Worst other-category drop |
|---:|---:|---:|---:|
| 42 | 2.01 | +1 | 0.75 |
| 17 | 1.34 | +4 | 0.50 |
| 73 | 1.34 | +1 | 1.00 |
| Mean | 1.57 | +2.00 | 0.75 |

The pre-registered three-seed gate passes. The margin is thin: seeds 17 and 73 are under the evaluation runner's separate 2.0-point warning level, while seed 42 is not, with a measured drop of 2.0134 points.

### Decoder check

The default public evaluation uses 128 constrained samples. A two-stage decoder uses 32 samples first and sends low-confidence rows to exact search. In a paired check on 900 calibration rows at seed 42, that two-stage decoder tied 128-sample filtering:

| Panel | Rows | 128-sample filtering | Two-stage exact search | Paired gain |
|---|---:|---:|---:|---:|
| long | 150 | 45.33% | 45.33% | 0.00 |
| everyday | 350 | 66.86% | 66.00% | -0.86 |
| short | 400 | 60.75% | 61.00% | +0.25 |

The equal-weight paired gain was -0.20 points [-1.76, +1.31]. The switch rule required at least +1.0 point with a positive lower bound, so the public command keeps 128-sample filtering. The interface implication is narrower: the two-stage path reaches the same accuracy with a quarter of the sampling guesses, at the cost of exact-search latency on the rows it selects. It is not an accuracy improvement.

## 5. Usefulness

The model is meant to sit behind a communication interface, so accuracy alone is not enough. The system was also measured for motor-action savings, correction safety, private memory and authorship guarantees. Memory, corrections, escalation and uncertainty are reported as system capabilities because the trained-against-base comparison for those interface features has not been run.

### Motor actions

The motor-action simulation charges initials, suggestion requests, selections, correction actions, retries and fallback typing. The sentence-side replay uses the stored two-stage decoder outputs. Strict acceptance requires exact capitalization and punctuation; normalized acceptance uses the evaluation's word normalization. The hybrid system starts with sentence suggestions and corrections, then falls back to a predictive word keyboard after a final miss. These are system capabilities of the adapter plus decoder and interface policy, not isolated evidence that training beat the base model on this interface task.

| System | Strict action saving | Normalized action saving | Strict list reads | Normalized list reads |
|---|---:|---:|---:|---:|
| Sentence suggestions plus corrections | 28.65% [26.67, 30.67] | 45.19% [43.40, 46.94] | 1.43 | 1.34 |
| Hybrid with keyboard fallback | 45.38% [44.18, 46.57] | 54.76% [53.70, 55.79] | 8.08 | 5.71 |
| N-gram word keyboard | not comparable | 44.34% [43.99, 44.69] | not comparable | 14.26 |

Actions, display cost and latency need separate readings. On actions, the hybrid saves 45.38% strict and 54.76% normalized. On display cost, it reads 8.08 slates per sentence strict and 5.71 normalized, against 14.26 for the keyboard. The simulation records slate reads, not the number of displayed words, so a word-level reading cost remains unmeasured. On latency, the earlier paired decoder analysis expected 0.67 to 0.77 seconds per sentence for sample-first escalation and 1.66 to 1.76 seconds for exact search on every row; those are server-side decoder measurements, not batch-one laptop latency.

Reading cost changes the ordering. When one slate read costs `r` motor actions, the hybrid's overall strict crossover against the keyboard is `r = 0.207` [0.094, 0.333]. On long turns it is `r = 1.056` [0.694, 1.530]. At zero reading cost the keyboard is cheaper in mean strict cost overall, 26.1 against 27.4 action units, even though the hybrid has the better row-normalized saving.

The keyboard still wins strict long-turn motor actions: it saves 51.47% [50.91, 52.02] and reads 21.76 slates, against the hybrid's 43.47% [41.14, 45.84] and 14.94 reads. The keyboard comparison is normalized-surface accounting, and the simulation uses an oracle-driven user and keyboard after fallback, so these are controlled motor-action estimates, not user-study timings.

### Memory and corrections

Private memory is prompt evidence supplied by the user; it does not change model weights. On 100 synthetic name rows, exact@3 rose from 7% without memory to 54% with memory under the 32-draw constrained sampled decoder. On 50 intrusion controls, no control fell out of the top three when memory was added. These rows are narrow and synthetic, but they show that useful personalization does not require deep search.

The correction loop treats accepted words as locked and changes only the disputed part. In exact-search correction tests, final success was 44 of 50 AAC dialogue rows after a 36-of-50 first screen and 40 of 50 development rows after a 22-of-50 first screen, using at most two correction searches. The measured runs had zero regressions, zero locked-word violations and zero typed-letter violations. The user model is simulated and the panels are small.

### Authorship guarantees

A communication system must not put words in the user's mouth. The stored-output and property tests give these counts:

| Guarantee tested | Measured count |
|---|---:|
| Letter violations in displayed two-stage decoder guesses | 0 in 8,629 |
| Letter violations in all stored ranked guesses | 0 in 48,745 |
| Locked-word changes in correction rows | 0 in 100 rows |
| Regression events in correct correction actions | 0 in 179 |
| Memory privacy leaks in random operations | 0 in 600 |

The zero counts are not a proof for every future input. They are measured evidence that the implemented display boundary, correction lock and memory isolation hold on the stored outputs and randomized property tests.

## 6. Negative results

- The two-stage exact-search decoder did not beat 128-sample filtering on the paired validation check. It remains useful only as a latency and interaction design, not as an accuracy claim.
- The predictive keyboard still wins strict long-turn motor actions. A sentence system is not uniformly better than a good word keyboard.
- A larger teacher model was tested for distillation and dropped because it could not reliably obey the first-letter constraint; on long rows only 0.7% of its guesses were letter-valid.
- Training with letter-breaking tokens masked out of the probability distribution was cut during design review, not after a failed training run. The concern was that masking removes the normalization pressure that keeps raw samples letter-valid. The planned experiment instead trains against actual letter-breaking draws.
- A standalone one-word editor path was dropped before training. The planned experiment instead uses the miss anatomy directly as preference data, so no editor result is claimed.
- Pinning earlier same-speaker phrases produced zero exact repeats in 3,024 validation rows and only three partial-match rows. The phrase shelf remains an interface feature, not an accuracy claim.
- The offline laptop path is not yet a measured claim. Export work exists, but there is no final batch-one latency measurement on the shipped adapter.
- The sealed fresh-item evaluation has not been run. Because short generic exact overlaps remain in first-stage training data, the frozen comparison is not sufficient evidence of fresh-item generalization.
- No people who use augmentative communication participated in these measurements. The motor-action results are simulations and need interface and user validation.

## 7. Modal showcase

Modal ran every GPU stage of the shipped chain on H100 capacity. The run log records the following principal runs.

| Run | GPU seconds | Cost | Cap, recovery or stop decision |
|---|---:|---:|---|
| First-stage training and cooldown branch | 10,603 | $12.64 | Both stages completed; the cooldown branch later failed its pre-registered instruction-recovery gate |
| 26-run candidate evaluation grid | 6,315 | about $7.50 | The registered decision selected the first-stage model, ruled out the cooldown and exposed the instruction-following regression |
| Replay answer generation | 509 | about $0.61 | Produced the pinned self-generated replay answers used by repair training |
| Exact-search smoke | 112 | about $0.13 | Its projected full-grid cost was $17.45, so the $4 smoke guard stopped that design |
| Scale-pool evaluation | 1,757 | about $2.09 | Ran under a $3.93 cap |
| Scale confirmation | 2,016 | about $2.40 | Confirmed the candidate ranking and pool behavior used by later checks |
| Lean exact-search evaluation | 1,816 | about $2.16 | Early stopping made most rows faster than the smoke projection |
| Instruction-repair training | 952 | part of about $1.13 at the H100 rate | Two failed launch attempts cost about $1.27; one client drop stopped step 968, after which the launcher was changed to a detached spawn plus safe wait and the same pinned recipe was rerun |
| Repair checkpoint screens | 1,149 | about $1.37 | Checkpoints 512 and 1,024 both advanced because the local decision artifact could not be downloaded through a degraded link |
| Three-seed repair confirmation | 1,346 | about $1.60 | An earlier partial run was killed by the workspace spend limit; the rerun confirmed both checkpoints, and the registered tie-break shipped checkpoint 1,024 |
| Frozen six-panel test | 4,023 | about $4.80 | A 67-minute hard cap fired during the non-shipped reference model's final Taskmaster-1 entry; the shipped model's three seeds and panels were complete, with the Taskmaster-1 rows recorded by the separate 1,000-row entries |
| Base-model frozen comparison | 4,375 | about $5.21 | Ran the plain and four-shot base rows at three seeds through the public evaluation command |
| Exact-search capability check | about 1,380 | about $1.65 at the H100 rate | The run ended at a serving failure after the capability entries; the four completed entry measurements sum to 1,134 task seconds |
| Sampling capability check | 616 | about $0.75 | Confirmed prompt memory under the fast decoder |
| Full-panel escalation check | 1,494 | about $1.80 | Measured sample-first escalation on the shipped adapter |
| Paired decoder check | 593 | about $0.71 | The pre-registered +1.0-point switch rule failed, so exact-search escalation did not replace 128-sample filtering |

The shipped training chain itself billed 11,555 Modal seconds: 10,603 for the first stage and 952 for the repair stage. The frozen adapter evaluation grid billed 4,023 seconds and the base comparison 4,375 seconds.

The experiment graph is small enough to audit:

```text
base model
  -> first-stage training
  -> candidate evaluation grid
       -> cooldown branch rejected by the registered gate
       -> first-stage parent selected
  -> replay answer generation
  -> instruction-repair training
       -> checkpoint 512 and checkpoint 1,024
       -> screens and three-seed confirmation
       -> checkpoint 1,024 shipped
  -> frozen six-panel evaluation
  -> capability and decoder checks
```

The matched preference-training experiment had not launched when this section was written, so it has no measured GPU seconds or cost yet. Its runbook fixes the stop points before launch: pilot mining at a 20-minute cap, full mining at 90 minutes, smoke training at 13 minutes, each training arm at 26 minutes, the first filter evaluation at 90 minutes, control-arm evaluation at 36 minutes, escalation evaluation at 30 minutes, general evaluation at 28 minutes and a post-decision probe at 20 minutes. It stops after a negative filter result, before control-arm evaluation, escalation, general evaluation and the probe. The midpoint plan is about $12.66 for that negative stop and about $18.14 if every stage continues; the worst-case cap total is $32.82. Those figures are budget plans, not measurements.

## 8. Reproducibility

The training reproduction command is:

```bash
bash submission/reproduce.sh
```

It verifies the training-file hashes, rebuilds and checks the 16,384-row repair-stage file, trains the first-stage adapter, continues it for exactly 1,024 repair steps and verifies the final adapter config and step count. It uses one H100 and writes outside the repository tree.

The evaluation command is:

```bash
bash submission/eval_public.sh MODEL_OR_ADAPTER SEED
```

It evaluates the six committed frozen panels with 128 draws, temperature 1.0, top-p 1.0, constraint filtering and sequence-probability ranking. Passing the base model identifier evaluates the plain base row; appending `instructed` evaluates the four-shot base row. The dataset card and artifact card record the exact training sources, hashes, adapter checksums and decontamination counts.

## Platforms used

Modal ran the Halo H100 training and GPU evaluation. The shipped first-stage plus repair-stage training chain billed 11,555 Modal seconds. The final frozen adapter evaluation grid billed 4,023 seconds, and the base comparison billed 4,375 seconds. Hugging Face hosted the base model and the public replay input. The complete dataset and adapter artifacts are still staged for publication. vLLM served the base model and adapters for evaluation. No other partner platform was used.
