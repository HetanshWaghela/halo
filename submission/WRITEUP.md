# First-letter typing with Nemotron 3.5 Bolt E2B

Team lead: @HetanshWaghela

After post-training, Nemotron 3.5 Bolt E2B recovers the intended sentence in three suggestions 59.15% of the time on the frozen panels, where even perfect selection from the letter-valid subset of 128 raw guesses of the four-shot base model could recover only 8.28%. The same frozen comparison shows that post-training raises raw letter-valid generation from 9.62% to 74.68% before ranking.

| Measurement | Plain base | Four-shot base | Shipped adapter |
|---|---:|---:|---:|
| Raw samples satisfying the initials | 2.37% | 9.62% | 74.68% |
| Intended sentence anywhere in the letter-valid subset of 128 raw samples | 0.79% | 8.28% | 68.13% |
| Exact@3 | 0.79% | 7.72% | 59.15% |
| Exact@3 on unseen, non-near-duplicate wording | 0.17% | 2.52% | 44.22% |

On 172 new conversational turns, sealed before the registered evaluation and evaluated once, the adapter put the intended sentence in its top three suggestions in 217 of 516 turn-seed cases (42.05%), against 7 (1.36%) for the four-shot base model. Its first raw draw alone matched in 57 cases (11.04%), more often than the base model's letter-valid draws contained the intended sentence at all: 7 cases with four examples, 24 with regex decoding. All four registered comparisons passed (Section 8). Reported accuracy gains and adapter rates are rounded down, comparison rates up and interval ends outward; exact counts, the manifest and the evidence hold the exact values.

This entry post-trains `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`, revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631`, for first-letter sentence expansion in augmentative and alternative communication (AAC). The input is the conversation plus the first letter of each intended word. With constrained decoding, the output is a small ranked set of complete sentences that obey those letters. The shipped artifact is a LoRA adapter; constrained decoding is part of the evaluation stack around it.

## 1. Method

### Post-training

The first training stage fitted a rank-16 LoRA adapter on 200,000 first-letter rows and 12,030 general replay rows. Training used completion-only loss, maximum length 1,024, no packing, learning rate `1e-4`, cosine decay and seed 42. Replay answers came from the same base model, so the adapter was not distilled from another model's style. In the first-letter training file, 45,410 of 200,000 rows, or 22.705%, use partially spelled word slots; the rest are clean letters, keyboard-typo rows, doubled-letter rows or skipped-letter rows.

That first stage improved typing but damaged instruction following. A typing system still has to obey commands such as replacing one word, so this regression made the first-stage adapter unsuitable for release. The shipped repair stage continued that adapter for 1,024 optimizer steps on 16,384 rows: 14,336 first-letter rows and 2,048 replay rows. The replay portion mixed verified rule-following answers, plain instruction answers and general replay. The repair stage used learning rate `3.5e-5`, the same completion-only loss and the same adapter shape. Checkpoint 1,024 is shipped because it passed the pre-registered retention gate and won the registered tie-break on length-cap hits and long typing rows.

The training data was filtered against the evaluation targets. Exact overlaps of four or more normalized words, and contextless overlaps of two or more words, were removed. Short generic exact overlaps remain in the first-stage data, so the frozen score is evidence about the shipped artifact under the committed panels, and Section 8 reports the separate sealed fresh-item evaluation.

The pinned first-letter training sources are Taskmaster-2 `d92cb6af`, Persona-Chat `a29567f7`, MultiWOZ 2.2 `fe0c8e65`, ABCD v1.1 `6b8700ce`, STAR `30589750`, the Vertanen AAC Zenodo record `23565608`, BlendedSkillTalk archive hash `5fbed006` and SODA `fdc848ab`. Taskmaster-1 and Taskmaster-3 use the same upstream Taskmaster revision and are evaluation-only; the development panel is drawn from Taskmaster-2 dev. Replay prompts come from OpenAssistant oasst2 `179dd21f` and GSM8K `740312ad`. Their licenses include CC BY 4.0, MIT and Apache 2.0. The dataset card gives the exact source mapping, row counts, filtering and hashes.

### First Lost Word diagnostic training

The next-stage diagnostic asked whether the model's first unresolved word could be trained directly. The first dropped word of a sentence vanished from independent samples far more often than a matched random word: 61.7% against 26.2%. That finding motivated a token-weighted cross-entropy experiment. One arm up-weighted the first lost word, one control used plain continued training on the same rows, and a second control up-weighted an equal-length random word. The comparison was designed to separate a causal signal from the effect of training longer.

## 2. Discovery

The failure analysis used 3,024 saved validation rows and compared the shipped adapter's sampled guesses with its deeper exact-search candidates. Exact@3 means that at least one of the first three displayed sentences exactly matches the intended words after the evaluation normalization.

Most failure happens before ranking. In final exact@3 misses, the intended sentence is absent from every saved candidate pool in 83.7% of cases [81.6, 85.8], averaging three validation panels equally (1,012 of 1,210 misses pooled). Ranking cannot recover those rows because the right sentence was never generated. The strict oracle headroom from exact-search candidates already sitting at ranks 4 to 10 is only 3.02 equal-weighted panel points, or 4.30 points when every deeper candidate is counted. Pool-absent misses exactly one word away from a displayed sentence account for 15.55 points. That anatomy motivated training generation directly.

The uncertainty result is a system capability of the trained adapter plus the constrained sampling stack. It does not compare training against the base model. The system carries usable information about where it is uncertain. The agreement share of the most common sampled candidate predicts final exact@3 with an equal-weighted AUROC of 0.855. On 482 one-word-away misses, with the wrong position taken from a reference draft and three panels averaged equally, the most uncertain word position is the wrong one 58.1% of the time (324 of 482 pooled) [53.9, 62.4], against 16.9% for a random position. For proper names the rate is 81.0% [72.2, 89.5]. The signal is uncalibrated, and it is much weaker on long turns. It is evidence that the model localizes some of its own errors; a stand-alone confidence score remains unmeasured.

This capability result and the miss anatomy point to the same conclusion. The model often knows which word it cannot resolve. Reranking cannot recover a sentence that was never generated, although another guess sometimes already holds the needed word in the right position. The training stage in the Method section is the direct response.

## 3. Controlled training experiments

The controlled experiment compared three training arms under one pre-registered contract. Every arm started from checkpoint 1,024, saw the same correct answers, row multiplicities, replay rows, length mix and update count, and saved checkpoints at the same steps. The First Lost Word arm up-weighted the measured first dropped word. The plain control trained ordinary completion cross-entropy. The random control up-weighted an equal-length random position. The attribution rule was strict: the method was credited only if it beat both controls.

The registered accuracy gate required at least +2.0 exact@3 points over the shipped adapter under identical decoding (128 raw draws followed by letter filtering), with a positive paired lower bound and no validation panel worse by more than 2.5 points. The method missed that bar. First Lost Word training gained 1.08 exact@3 points over the shipped adapter [+0.27, +1.91]. Plain continuation gained 1.49 [+0.75, +2.23], and random-word weighting gained 1.23 [+0.49, +1.98]. Directly against plain continuation, First Lost Word training was at -0.42 points [-0.89, +0.05]. On long sentences it was at -1.34 points [-2.57, -0.13].

The mechanism explains the sign. Against the controls, the method's ranking was neutral, but its coverage fell: more right answers dropped out of its 128 samples than entered. The weighted arm recovered fewer target sentences in its valid pools than both controls, the opposite of its aim. It missed the registered bar and stays outside the shipped artifact. Each arm was trained once and evaluated with three decoding seeds; the intervals quantify dialogue-sampling uncertainty, not variation across independent training runs.

Plain continuation's +1.50 points is a side finding. It was selected only after all three arms had been seen, and it had no general-skills check at the decision point.

### Further training candidates

Two further training candidates passed the first seed-42 selection test but failed the pre-registered confirmation on seeds 17 and 73, so the shipped adapter is unchanged. The full-replacement candidate replaced all 2,124 typing rows whose letters did not match their targets with new service and AAC rows. The half-replacement candidate repaired those letters but substituted 1,062 of the rows with service and AAC rows.

The confirmation rule required a positive corrected lower bound, a positive mean gain on seeds 17 and 73, no panel worse by more than 2.5 points, long-panel pool recall no worse than -1 point and a three-seed gain of at least 1.50 exact@3 points. The corrected lower bound is the registered conservative lower end of the gain interval. Pool recall is the share of turns with the intended sentence anywhere in the saved samples.

| Candidate | Seed-42 selection-test gain | Three-seed gain | Corrected lower bound | Mean gain on seeds 17 and 73 | Long-panel pool change |
|---|---:|---:|---:|---:|---:|
| Full replacement | +0.519 | +0.484 | -0.631 | +0.466 | -0.382 |
| Half replacement | +0.669 | +0.547 | -0.587 | +0.487 | -1.399 |

Both candidates missed the +1.50-point threshold and the positive lower bound. The half-replacement candidate also missed the pool-recall floor. The three panels are development data, each candidate was trained once, and the intervals do not measure variation across independent training runs. Neither replaced the shipped adapter. Using the repeated seed-42 reference run instead of the original, or averaging the two reference passes, gives three-seed gains of +0.357 and +0.420 for full replacement and +0.421 and +0.484 for half replacement. The candidates fail under all three reference treatments.

On long turns, the full-replacement candidate added 6.66 letter-valid guesses per 128 [5.95, 7.41], while its correct count changed by only +0.016 [-0.296, +0.325]. Its valid-but-wrong count therefore rose by 6.65 [5.93, 7.39]. Letter compliance rose without recovery.

With the same prompts, sampling settings and seed 42, re-running the shipped adapter changed 27 of 3,024 exact@3 outcomes (19 gains, 8 losses) and raised the equal-panel score by 0.380 points, while our reported intervals measure item variation conditional on the saved draws. One repeated sampling pass does not estimate a noise distribution, so 0.380 is not subtracted from other gains and is not a tolerance.

## 4. Mechanism of cue position use

This section reports single-step next-token score interventions only. The 126 held-out dialogues were chosen because two word positions shared one first letter: 84 had conflicting second letters and 42 had compatible ones. One position was the intended next word's slot and the other was a decoy. **Gold** means the intended next word. **Rival** means a plausible alternative with the same first letter. The margin is the model score for gold minus the model score for rival at the first token where those words differ. A nat is one unit of natural-log score difference, so a positive margin favors gold. Brackets are paired 95% intervals that resample whole dialogues.

A key is the stored address a later attention read uses to choose a position, and a value is the stored content read there. Blocks are numbered from zero. Full attention means a read that can inspect every earlier position. In the tested architecture, block 14 writes the shared full-attention entries and blocks 19, 24, 29 and 34 are the four later reading blocks tested.

The registered claim caption is verbatim:

> Swapping two cues changed the gold-versus-rival margin. In separate single-cue tests, replacing the stored key and value at four later reads reduced position sensitivity.

### Simultaneous two-cue exchange

The first experiment moved the true and rival second-letter cues between the intended and decoy positions while preserving the exact set of prompt tokens. It did not alter any stored internal values. The exchange changed the margin by a median of 6.78 nats [6.13, 7.25], positive in 126 of 126 dialogues. The preferred token reversed in 79 of 126 dialogues.

### Separate single-cue late-read replacement

The second experiment tested one cue at a time. Position sensitivity means the advantage of the true cue over the rival cue at the intended position, minus that same advantage at the decoy position. That sensitivity was 7.06 nats [6.30, 7.48], positive in 126 of 126 dialogues. Replacing the stored key and value at the four later reads with their unhinted versions reduced it by 6.06 nats [5.63, 6.81], also positive in 126 of 126 dialogues. Restoring the hinted entries while the position's internal representation entering block 14 stayed unhinted recovered 6.00 nats [5.56, 6.88].

Control checks that repeated the clean run, replaced a position with itself or tested one block after the shared write were exactly zero. The direct check that recomputed the full next-token distribution also matched exactly.

At least one of the four single-cue preferences reversed in 61 of 126 dialogues after the late-read replacement. The separate counts were 27 of 126 for the true cue at the intended position, 32 of 126 for the rival cue at the intended position, 3 of 126 for the true cue at the decoy position and 1 of 126 for the rival cue at the decoy position. No dialogue reversed in all four single-cue tests.

With the adapter disabled, the same late-read drop was 0.06 nats [0.00, 0.13]. The paired adapter-minus-disabled difference was 5.83 nats [5.23, 6.33], positive in 126 of 126 dialogues. This comparison used the plain prompt, where the base model is off-task. It shows that the adapter adds this late-read dependence on that prompt. It does not show that a base model prompted with four examples lacks the dependence.

The two experiments are separate. They do not show that the late reads explain the simultaneous exchange. A smaller roughly 0.8-nat path before block 14 remains when the four later reads are replaced, and a 0.25-nat decoy-position effect remains outside those reads.

### Exploratory mechanism analyses

The following analyses were registered as exploratory. They cannot revise the confirmatory results.

- The analysis separating the two input routes split the cue between the initial token representation and the repeated token input entering blocks 0 through 13. The repeated input had the larger late-read loss, 3.75 nats against 0.31 for the initial representation, and their interaction added 1.84 nats.
- The historical replication used 253 older dialogues as a separate receipt. A transplant copies the edited position's internal representation into the clean run at a specified block. The margin after the true-cue transplant was a median 6.25 nats higher than after the rival-cue transplant just before the shared full-attention write, while the same comparison one block later was exactly zero in this design.
- The analysis that replaced one read at a time, using intended-position cues, found the largest single-read reductions at blocks 24 and 29, with medians of 4.59 and 1.84 nats. Blocks 19 and 34 were near zero. Replacing only values across the four reads caused a 6.33-nat reduction, against 1.65 nats for keys alone. One comparison varies the block and the other varies the stored part, so these data do not isolate the value at block 24 alone.

### Registration, timing and cost

The study was preregistered before any score. Its first registered latest launch time, 03:00 IST, was missed. Before any result, the window was extended to a 04:30 IST latest launch and a 05:02 IST hard end. The run launched at 03:54 IST, within the extended window, ran once and cost about $1.07. One earlier mechanism run was invalid because its check that internal scores were read out correctly reached an error of 0.125, against a tolerance of 0.05; no claim here uses that run. The study had no role in model selection.

## 5. Results

### Frozen comparison

The primary metric is exact words@3, equal-weighted across six frozen panels. Every row in this comparison used the same committed panels, 128 draws, temperature 1.0, top-p 1.0, constraint filtering and sequence-probability ranking. The few-shot base row receives four examples in its prompt; the plain base row and the shipped adapter use plain prompts. Panel values are three-seed means.

| Frozen panel | Plain base | Four-shot base | Shipped adapter |
|---|---:|---:|---:|
| Taskmaster-1 paper panel, 634 rows | 0.16% | 8.31% | 64.19% |
| Vertanen AAC panel, 253 rows | 0.00% | 9.62% | 69.96% |
| corrected Vertanen AAC panel, 253 rows | 0.00% | 10.68% | 72.33% |
| development panel, 500 rows | 0.20% | 0.80% | 51.33% |
| Taskmaster-3, 503 rows | 3.25% | 10.41% | 46.58% |
| Taskmaster-1 first 1,000 rows | 1.10% | 6.47% | 50.50% |
| Equal-weight mean | 0.79% | 7.72% | 59.15% |
| Micro mean | 0.94% | 7.16% | 56.09% |

Per-seed equal-weight means:

| Seed | Plain base | Four-shot base | Shipped adapter | Adapter minus four-shot |
|---:|---:|---:|---:|---:|
| 42 | 0.79% | 7.70% | 58.94% | +51.25 points |
| 17 | 0.74% | 7.70% | 59.36% | +51.67 points |
| 73 | 0.83% | 7.75% | 59.14% | +51.39 points |
| Mean | 0.79% | 7.72% | 59.15% | +51.44 points |

The gain over the plain base is +58.36 points. All three systems were recomputed independently from 54 row files, covering three systems, three seeds and six panels. The recomputation checked the frozen input hashes, counted valid draws from the raw samples, rebuilt the displayed ranking from each saved candidate pool and ranking contract, and compared exact@3 plus strict exact@3 with the saved summaries. All 54 summary checks matched. The comparison controls decoding and panels and does not measure fresh-item generalization.

### General behavior

The full 1,428-item general check ran at seeds 42, 17 and 73. Its arithmetic items come from GSM8K test `740312ad`, knowledge items from QASC validation `a34ba204`, instruction items from IFEval `966cd895`, and tool-use items from project-written prompts. Positive drop means regression relative to the base model.

| Seed | Instruction drop | Length-cap excess | Worst other-category drop |
|---:|---:|---:|---:|
| 42 | 2.02 | +1 | 0.75 |
| 17 | 1.35 | +4 | 0.50 |
| 73 | 1.35 | +1 | 1.00 |
| Mean | 1.57 | +2.00 | 0.75 |

The pre-registered three-seed gate passes. The margin is thin: seeds 17 and 73 are under the evaluation runner's separate 2.0-point warning level, while seed 42 is not, with a measured drop of 2.0134 points.

### Decoder check

The default public evaluation draws 128 raw samples and keeps the letter-valid ones. A two-stage decoder draws 32 samples first and sends low-confidence rows to exact search. In a paired check on 900 calibration rows at seed 42, that two-stage decoder was compared with 128-sample filtering:

| Panel | Rows | 128-sample filtering | Two-stage exact search | Paired gain |
|---|---:|---:|---:|---:|
| long | 150 | 45.33% | 45.33% | 0.00 |
| everyday | 350 | 66.86% | 66.00% | -0.86 |
| short | 400 | 60.75% | 61.00% | +0.25 |

The equal-weight paired gain was -0.20 points [-1.76, +1.31]. The switch rule required at least +1.0 point with a positive lower bound, so the public command keeps 128-sample filtering. Neither interval end rules out a one-point difference, so this does not show equal accuracy. The two-stage path was not detectably worse with a quarter of the sampling guesses, at the cost of exact-search latency on the rows it selects. It is not an accuracy improvement.

## 6. Usefulness

The model is meant to sit behind a communication interface, so accuracy alone is not enough. The system was also measured for motor-action savings, correction safety, private memory and authorship guarantees. Memory, corrections, escalation and uncertainty are reported as system capabilities because the trained-against-base comparison for those interface features has not been run.

### Motor actions

The motor-action simulation charges initials, suggestion requests, selections, correction actions, retries and fallback typing. The sentence-side replay uses the stored two-stage decoder outputs. Strict acceptance requires exact capitalization and punctuation; normalized acceptance uses the evaluation's word normalization. The hybrid system starts with sentence suggestions and corrections, then falls back to a predictive word keyboard after a final miss. These are system capabilities of the adapter plus decoder and interface policy. They do not isolate the effect of training on this interface task.

| System | Strict action saving | Normalized action saving | Strict list reads | Normalized list reads |
|---|---:|---:|---:|---:|
| Sentence suggestions plus corrections | 28.65% [26.67, 30.67] | 45.19% [43.40, 46.94] | 1.43 | 1.34 |
| Hybrid with keyboard fallback | 45.38% [44.18, 46.57] | 54.76% [53.70, 55.79] | 8.08 | 5.71 |
| N-gram word keyboard | not comparable | 44.34% [43.99, 44.69] | not comparable | 14.26 |

Actions, display cost and latency need separate readings. On actions, the hybrid saves 45.38% strict and 54.76% normalized. On display cost, it reads 8.08 slates per sentence strict and 5.71 normalized, against 14.26 for the keyboard. The simulation records slate reads; displayed-word reading cost remains unmeasured. On latency, the earlier paired decoder analysis expected 0.67 to 0.77 seconds per sentence for sample-first escalation and 1.66 to 1.76 seconds for exact search on every row; those are server-side decoder measurements; batch-one laptop latency remains unmeasured.

As a mixed-accounting sensitivity only (strict hybrid against the normalized keyboard), reading cost changes the ordering. When one slate read costs `r` motor actions, the hybrid's overall strict crossover against the keyboard is `r = 0.207` [0.094, 0.333]. On long turns it is `r = 1.056` [0.694, 1.530]. At zero reading cost the keyboard is cheaper in mean strict cost overall, 26.1 against 27.4 action units, even though the hybrid has the better row-normalized saving.

On long turns the normalized keyboard saves 51.47% [50.91, 52.02] and reads 21.76 slates, against the strict hybrid's 43.47% [41.14, 45.84] and 14.94 reads; a strict keyboard baseline was not measured. The keyboard comparison is normalized-surface accounting, and the simulation uses an oracle-driven user and keyboard after fallback, so these are controlled motor-action estimates; user-study timings remain unmeasured.

### Memory and corrections

Private memory is prompt evidence supplied by the user; it does not change model weights. On 100 synthetic name rows, exact@3 rose from 7% without memory to 54% with memory with 32 raw draws followed by letter filtering. On 50 control rows that need no remembered name, top-three success went from 26 to 29 when memory was added: 4 controls gained and 1 lost its correct answer (row tm2d-000008-t05-clean), so memory can displace a correct guess. These rows are narrow and synthetic, but they show that useful personalization does not require deep search.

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

## 7. Negative results

- The two-stage exact-search decoder did not beat 128-sample filtering on the paired validation check. It remains useful only as a latency and interaction design.
- On long turns the normalized predictive keyboard saves more motor actions (51.47%) than the strict hybrid (43.47%); a strict keyboard baseline was not measured. A sentence system is not uniformly better than a good word keyboard.
- A larger teacher model was tested for distillation and dropped because it could not reliably obey the first-letter constraint; on long rows only 0.7% of its guesses were letter-valid.
- Training with letter-breaking tokens masked out of the probability distribution was cut during design review before any training run. The concern was that masking removes the normalization pressure that keeps raw samples letter-valid. The tested alternative used sample failures to choose a gold-word training weight and missed its registered ship gate.
- A standalone one-word editor path was dropped before training. The miss anatomy was tested directly through token weighting instead, so no editor result is claimed.
- Pinning earlier same-speaker phrases produced zero exact repeats in 3,024 validation rows and only three partial-match rows. The phrase shelf remains an interface feature.
- The offline laptop path is not measured. A 6-bit export exists, but there is no laptop accuracy or latency measurement on the shipped adapter.
- The sealed fresh evaluation is one set of 172 turns written by one person. All four registered comparisons passed, but the intervals are 8 to 16 points wide, and one writer cannot represent the people who use augmentative communication.
- No people who use augmentative communication participated in these measurements. The motor-action results are simulations and need interface and user validation.

## 8. Fresh evaluation, reproduction and laptop status

### Fresh held-out evaluation

The frozen panels were used during development, so they cannot show how the adapter does on sentences nobody tuned against. The entrant wrote 172 new conversational turns and committed them under a SHA-256 seal (`4bb677eb542013e0f0022f96a81d50eec08f293efd3960b17c10174e840c16d5`) before the registered evaluation; no training or selection used them. The comparisons, the analysis code and the decision rule were fixed in advance. The set holds 100 stand-alone turns and 36 pairs of turns that share the same typed initials but need different sentences, so only the conversation history tells the two apart. The evaluation ran once, on one H100, with the frozen-panel sampling settings: 128 raw draws per turn and seed, temperature 1.0, top-p 1.0, thinking disabled, seeds 42, 17 and 73. Before the analysis ran, every output file was checked byte for byte against hashes taken on the run's storage volume and against the hashes the generating process printed, and the record that the single permitted attempt had been used was confirmed.

Three systems ran in the same job on the same turns and seeds. The adapter used a plain prompt, kept only draws that fit the typed letters and ranked them by sequence probability. The four-example base model used four worked examples in its prompt and the same filter and ranking. The regex base model used the same four examples, requested regex-constrained decoding for the typed initials and ranked by frequency. Counts are out of 516 turn-seed cases (172 turns, three seeds). Percentages are rounded against the adapter: its rates down, the base rates up.

| System | Intended sentence in the top 3 suggestions | First raw draw is the intended sentence | Intended sentence among the letter-valid draws |
|---|---:|---:|---:|
| Adapter, checkpoint 1,024, plain prompt | 217 (42.05%) | 57 (11.04%) | 257 (49.80%) |
| Four-example base model | 7 (1.36%) | 0 (0.00%) | 7 (1.36%) |
| Regex base model | 4 (0.78%) | 1 (0.20%) | 24 (4.66%) |

The four registered comparisons were tested in a fixed order, each counting only if every earlier one passed. Intervals are 95% percentile intervals from 10,000 bootstrap resamples of the 136 clusters (each stand-alone turn or pair is one cluster), with the same resample applied to every system and seed. Differences are truncated to two decimals and interval ends are rounded outward.

| Step | Comparison | Difference, points | 95% interval |
|---|---|---:|---:|
| S1 | Adapter top 3 minus four-example base top 3 | +40.69 | [32.90, 48.54] |
| S2 | Adapter first raw draw minus four-example base, intended sentence among its letter-valid draws | +9.68 | [5.58, 14.18] |
| S3 | Adapter top 3 minus regex base top 3 | +41.27 | [33.13, 49.30] |
| S4 | Adapter first raw draw minus regex base, intended sentence among its letter-valid draws | +6.39 | [2.27, 10.56] |

All four comparisons pass. S2 and S4 are deliberately lopsided. Only the adapter's first raw draw counts, and a draw that breaks the typed letters is a miss. A base system is credited if any of its letter-valid draws matches the intended words, and invalid draws are never replaced. That is an upper bound for any selector working on the base model's fixed pool; it does not measure a working reranker, runtime or conversation speed. Every seed is positive on all four comparisons. In a sensitivity analysis on the 100 stand-alone turns alone, all four lower bounds also stay above zero; S4 there is +6.00 points, 95% interval [2.00, 10.34].

The fresh top-3 rate, 42.05%, is lower than the frozen-panel mean of 59.15%. Stand-alone fresh turns score 95 of 300 cases (31.66%) and paired turns 122 of 216 (56.48%). On the 168 fresh turns that are neither exact matches nor near-duplicates of the training text by the evaluation's matching rule, the adapter scores 211 of 504 cases (41.86%), close to the 44.22% the frozen panels give on unseen, non-near-duplicate wording.

A separate diagnostic on the 36 pairs scores both supplied replies under each conversation history instead of generating. The preference changed in the expected direction in 50 of 72 directional checks for the adapter and 30 of 72 for the four-example base model. The adapter responds to the conversation, but this is a scoring diagnostic, not a generation result, and its 72 checks come from 36 pairs.

Limits: one person wrote all 172 turns, so phrasing and topics reflect one writer, and the resampling measures turn-to-turn variation for that writer only. The intervals are about 8.3 to 16.2 points wide. The all-turns rate keeps four turns that overlap training text, one exact match and three near-duplicates by word set. No people who use augmentative communication took part. The fresh sentences stay private. The evidence repository's `fresh/` folder holds the aggregates, per-turn hit flags under opaque sequential identifiers, the panel summaries without text, the grid receipt, the file hashes and the pre-analysis verification log.

### From-scratch reproduction

On one H100, the training command `bash submission/reproduce.sh` completed from scratch from launcher revision `80da7abc`, with the public dataset revision `ab1aa9571719e15153a97bf4495f39bbeb0f8613` supplied through `INITIALS_DATA_REVISION`; the published script now pins that same revision by default. The wrapper script and recipe files matched this branch before that pinning; the training-chain script it calls was changed afterwards by a tested merge, so the rerun does not cover its final bytes. The container had no Git metadata, so the commit is the one the launcher reported. The rerun billed 14,265 seconds, about 238 minutes: 131 seconds of data preparation, 13,068 seconds of first-stage training, 1,056 seconds of repair training and 10 more billed seconds outside those phases. The training-file hashes, the 13,252 and 1,024 optimizer-step counts, the adapter restore check and the adapter configuration hash all matched the shipped run.

The resulting weights differ. The reproduced adapter has SHA-256 `9685d9eb93f922978dc21dfeaf5d5c71b294b646463e94a53c8ab41c6ac03fc4`; the shipped adapter has `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560`. Deterministic execution was not demonstrated: the recipes fix seed 42 and data seed 42 but do not switch on deterministic GPU kernels. Across the 205 adapted weight matrices, the median cosine similarity between the two LoRA updates is 0.924 (minimum 0.647). Over all matrices together, the Frobenius norm of the difference between the two updates is 36% of the shipped update's norm, while the two updates have almost the same total norm (ratio 0.999). These numbers describe the weights, not accuracy.

The rerun finished at 06:21 IST, six minutes after the planned cutoff for starting the follow-up check, and the check launched at 06:24 IST with the original score definition and warning thresholds. It evaluated the rebuilt adapter with `bash submission/eval_public.sh` on the six frozen panels, plain prompt, seeds 42, 17 and 73, from launcher revision `80da7abc`; the frozen-public option for a local adapter that it used lives at that revision. On the six frozen panels, equal-weight exact words@3 was 58.88% for the rebuilt adapter and 59.15% for the shipped adapter, a change of -0.27 percentage points across the same three decoding seeds (rebuilt seed means 58.79%, 59.07% and 58.78%). Panel changes were -0.43 on tm1-cai, 0.00 on turk, -0.80 on turk-corrected, -0.14 on dev, +0.20 on tm3 and -0.47 on the first 1,000 tm1 rows, each rounded away from zero. Neither the 1.0-point overall warning nor the 2.5-point per-panel warning was triggered. This check covers frozen typing only; it does not establish equivalent weights, fresh-set performance or general skills. It billed 2,795 seconds, about $3.33.

### Offline laptop test

Not measured. We produced a 6-bit llama.cpp file of the base model with this adapter merged (Q6_K GGUF, 3,840,483,648 bytes, SHA-256 `6b492cf4ce60837dc4dfc098384f7d6556b54dcda037163c2f86f2645f985b94`). NVIDIA describes the base model as 5 billion total and 2 billion effective parameters. We did not run the registered network-off test on an idle 16 GB laptop, so laptop accuracy, memory use and latency remain unmeasured, and no offline claim is made.

## 9. Modal showcase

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
| Cue-position mechanism study | 899 | about $1.07 | Preregistered; completed inside its amended launch window with no phase cut |
| Sealed fresh evaluation, one permitted attempt | 2,150 | about $2.56 | 75-minute cap; the single attempt was recorded before generation and checked before any number was read |
| From-scratch rerun of the training command | 14,265 | about $17.00 | 300-minute cap; completed, the data, step, restore and configuration checks passed, and the weights differ (Section 8) |
| Frozen-panel check of the rebuilt adapter | 2,795 | about $3.33 | 65-minute cap; launched at 06:24 IST, after its planned 06:15 IST cutoff, with unchanged thresholds; inside both warning bands |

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

The First Lost Word experiment is a completed negative result outside the shipped training stage. It does not change the shipped artifact or the reproduction command.

## 10. Reproducibility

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

Modal ran the Halo H100 training and GPU evaluation. The shipped first-stage plus repair-stage training chain billed 11,555 Modal seconds. Final-evidence bills include 4,023 seconds for the frozen adapter grid, 4,375 seconds for the plain and four-shot base comparison, 1,346 seconds for the general check, 593 seconds for the decoder check, 616 seconds for the sampled capability run, 899 seconds for the mechanism study, 2,150 seconds for the sealed fresh evaluation, 14,265 seconds for the from-scratch rerun of the training command and 2,795 seconds for the frozen-panel check of the rebuilt adapter. A 311-second CPU job exported the 6-bit file for the laptop path. Hugging Face hosts the base model, the complete dataset, the adapter and the evidence artifacts. vLLM served the base model and adapters for evaluation. No other partner platform was used.
