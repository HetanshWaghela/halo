# Reproduce the measured checkpoint-1024 adapter

## Status

This reproduction plan covers one artifact, checkpoint 1,024 from the instruction-repair stage. The data preparation path has been checked on CPU with the exact staged input bytes. The full one-H100 first-stage plus repair-stage training chain was rerun from a clean checkout; the result is below.

The complete training dataset is public on Hugging Face, including the 200,000-row first-stage `train.jsonl`. The immutable public dataset revision is `ab1aa9571719e15153a97bf4495f39bbeb0f8613`, pinned into `submission/reproduce.sh` as its default.

The First Lost Word experiment missed its pre-registered ship gate, and the two later training candidates failed confirmation, so checkpoint 1,024 remains the measured artifact. Its identity and hashes are centralized in `submission/final-artifact.conf`.

## Fresh evaluation, reproduction and laptop status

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

## One command

From a clean checkout of the submission branch on the public Halo image that matches `base_commit`, Halo 1.3.0, on one H100:

```bash
bash submission/reproduce.sh
```

The script's default dataset revision is the immutable public dataset commit `ab1aa9571719e15153a97bf4495f39bbeb0f8613`.

`INITIALS_REPRODUCE_ROOT` chooses the work directory. The default is `/tmp/initials-reproduce-checkpoint-1024`. Outputs stay outside the repository. The command needs no private token after the dataset and base model files are public. `INITIALS_DATA_REVISION`, `INITIALS_TAIL_ARTIFACT_DIR` and `INITIALS_PARENT_DATA_DIR` are audit overrides only; the final script must not depend on them.

In file and variable names, `tail` means the instruction-repair stage that produced checkpoint 1,024.

## What the script does

1. Downloads or copies the four repair-stage input artifacts and verifies their exact SHA-256 values.
2. Downloads the self-distilled replay file from the pinned dataset revision and the three tokenizer files from the pinned base-model revision, then verifies their exact SHA-256 values.
3. Regenerates the 1,528 instruction-replay prompts from the committed builder and checks the exact prompt hash.
4. Rebuilds the 16,384-row repair mixture. The assembler validates the input hashes, generated-answer manifest, row layout, exclusions, duplicate identifiers and rendered length. It must report 1,300 rule rows, 127 plain rows, 256 long existing replay rows, 365 ordinary existing replay rows, `layout_valid=True` and `over1024=0`. The answer manifest keeps the original `/mnt/halo` paths as provenance. The script stages the same relative paths under `volume-inputs` in the reproduction work directory, so the assembler verifies those public bytes and never reads `/mnt/halo`.
5. Checks the assembled repair-mixture SHA-256.
6. Downloads or copies the exact processed first-stage files and verifies their hashes. The default path does not rebuild the 200,000-row first-stage data from 1.7 GB of source archives. Set `INITIALS_REBUILD_PARENT_DATA=1` only for a source-build audit.
7. Trains the first-stage adapter, verifies the first-stage adapter copy and ordered data manifest, runs the adapter restore check and trains exactly 1,024 repair steps through `train_chain.py`.
8. Copies the final adapter, which is checkpoint 1,024 because 1,024 is the highest complete checkpoint. It verifies the exact adapter-config hash and the trainer state step count.
9. Prints the original and reproduced adapter-weight SHA-256 values. GPU and library nondeterminism can make the weights differ bit for bit; the config, tensor layout, data order, recipe and step count are exact. If the weights match bit for bit, the printed hashes are identical.

`INITIALS_PREPARE_ONLY=1` stops after step 6 and requires no GPU.

## Exact input pins

| input | rows | SHA-256 |
|---|---:|---|
| first-stage training rows | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| first-stage replay rows | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| first-stage processed-data manifest | not applicable | `699c41482015267e4f6323d205f9ec8ea25c8806e27ebd5f9650f05b3753fd56` |
| repair-stage typing rows | 14,336 | `e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5` |
| regenerated replay prompts | 1,528 | `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41` |
| verified replay answers | 1,447 | `f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529` |
| dropped answer records | 81 | `21a6258b69a40ae568bf537087807698e7df4066e1546da76601624b6ae0c834` |
| answer manifest | not applicable | `10c3f9ef1095bd93f543f4d331066e99caa1ba0f39ff024035557808cbda1374` |
| existing self-distilled replay | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| assembled repair mixture | 16,384 | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` |

The existing replay bytes are already public at dataset commit `14ad8d3ead15a3655a5fbe29ddbdead893006747`, which is why the pre-publication CPU check can use that revision. The final reproduction uses the same replay bytes through the complete dataset commit `ab1aa9571719e15153a97bf4495f39bbeb0f8613`, the script's default.

## Recipe and code pins

| artifact | SHA-256 or value |
|---|---|
| first-stage recipe | `d279767da2cf695a15979309a3103755eb544773240fa68a39717c9957d9464d` |
| instruction-repair recipe | `4d9cc3bb8dba11207e4ab82b289ad38b6c461258d8a657fbea4e8bb5370ddbc3` |
| ordered first-stage data manifest pin | `1eea182240847d457d2272d567f581c741855d1a6fcd55715af7ab6bb7056598` |
| ordered repair-stage data manifest pin | `5a8fcc8ca41cf28519311a8d6722c75c10c399961d7cdb40963b0f9391daf4f9` |
| base model | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` |
| base revision | `a72c56a64fbff24246ca8ffb44e7e445c1d08631` |
| original integrated repair training commit | `5ca849c30945167365a9aee0962268028f74052c` |
| original repair step count | 1,024 of 1,024 |
| original repair billed time | 952 Modal seconds |

The first-stage recipe trains one epoch over `train.jsonl` and `general-sd.jsonl`, in that order. The committed sidecar pins the ordered input files, and `train_chain.py` verifies them before training. The repair recipe uses exactly one assembled `tail.jsonl` file and is refused if it has any other row count or layout.

## Adapter receipts

The measured checkpoint-1,024 files were downloaded once each from the training volume and hashed after download.

| file | bytes | SHA-256 |
|---|---:|---|
| `adapter_config.json` | 1,229 | `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410` |
| `adapter_model.safetensors` | 48,377,240 | `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560` |
| `trainer_state.json` | 390,373 | `3131666ba4a705e499e2fa46748da3c8c15cd674b91f737200109e838209332a` |

The publication receipt for the training volume independently records the same adapter-config and adapter-weight hashes. Its recorded source checkpoint is the integrated training run at commit `5ca849c30945167365a9aee0962268028f74052c`.

The first-stage adapter weight hash is `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0`. The first-stage adapter is an intermediate artifact. It is not the measured final adapter.

## Validation already performed

The updated script's pre-publication preparation path was run on CPU with the staged repair-stage inputs. It completed with these exact checks:

- all four staged repair-stage input hashes matched;
- the public existing replay hash matched;
- all three tokenizer-file hashes matched;
- the regenerated prompt file had 1,528 rows, 1,400 rule rows and 128 plain rows;
- the prompt SHA-256 matched `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41`;
- the assembled repair mixture had 16,384 rows, 14,336 typing rows, 2,048 replay rows, 1,025 binding rule rows, `layout_valid=True` and `over1024=0`;
- the assembled repair-mixture SHA-256 matched `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`.

The preparation-only check ran on CPU; the separate end-to-end retrain ran on one H100. The original integrated training run's trainer state records global step 1,024 of 1,024, final logged loss 0.2202 and final mean token accuracy 0.9650.

The original first-stage run billed 10,603 Modal seconds and the repair stage billed 952 Modal seconds, for 11,555 seconds or 192.58 minutes in all. The manifest's run time, 238 minutes, comes instead from the from-scratch rerun of the full command, 14,265 billed seconds.

## Evaluation after reproduction

Evaluation measures the reproduced or published adapter. For the frozen typing benchmark, run `submission/eval_public.sh` once for each model and seed. The script starts one vLLM server itself when `VLLM_SERVER_URL` is unset. It uses the frozen panels committed in `competition/initials/evaluation/frozen/`; five panels use every row and the Taskmaster-1 panel is limited to the first 1,000 rows. A complete model and seed evaluates 3,143 rows with 128 draws. The rows carry the same wording and near-duplicate labels as a relabeling against the pinned first-stage training files, so evaluation does not need the 200,000-row training file. It writes one `aggregate-summary.json` per run with micro and equal-weight all, new and strict exact-words@3 aggregates beside the per-panel summaries. The primary aggregate is equal-weighted across every panel in the suite.

```bash
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42
bash submission/eval_public.sh MODEL_OR_ADAPTER 42
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42 instructed
```

The first command is the plain base row. The second command evaluates a local adapter directory or the public adapter repository. The third command is the four-shot instructed base row. Replace 42 with 17 and 73 for the other seeds. The adapter repository is `hetanshwaghela/initials-nemotron-e2b-firstletters-lora`, pinned in `submission/eval_public.sh` at revision `88212fb6c2ea6ac55213c10bf23adeaa0b8972e9`.

The frozen-panel hashes are:

| panel | rows used | SHA-256 |
|---|---:|---|
| `tm1-cai.jsonl` | 634 | `a64e50ce31b7c7a003516d6f8db5f892b66d01d8496d70fbeecdbb8f0c3fb999` |
| `turk.jsonl` | 253 | `76c274128b26ed2f5e9d60ad571f2843f9112cae4ca80ba58c012280289ff2d8` |
| `turk-corrected.jsonl` | 253 | `5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79` |
| `dev.jsonl` | 500 | `d2bf50271e177e101aed2ab581abef921ae32c249ab4958b6ad69f6443431745` |
| `tm3.jsonl` | 503 | `302e996df77d89660915268a9dabad81158445414ba5a601dd007e94c82cee2c` |
| `tm1.jsonl` | first 1,000 of 8,552 | `5a79cf850f17bdd5c202230404ab8717895547427708022faa2e94413736074e` |

### Frozen results

Panel values are means over seeds 42, 17 and 73. Every row uses 128 draws, temperature 1.0, top-p 1.0, filter decoding and sequence-probability ranking.

| frozen panel | plain base | four-shot base | measured adapter |
|---|---:|---:|---:|
| `tm1-cai` | 0.16% | 8.31% | 64.19% |
| `turk` | 0.00% | 9.62% | 69.96% |
| `turk-corrected` | 0.00% | 10.68% | 72.33% |
| `dev` | 0.20% | 0.80% | 51.33% |
| `tm3` | 3.25% | 10.41% | 46.58% |
| `tm1` first 1,000 | 1.10% | 6.47% | 50.50% |
| equal-weight mean | 0.79% | 7.72% | 59.15% |
| micro mean | 0.94% | 7.16% | 56.09% |

Per-seed equal-weight means:

| seed | plain base | four-shot base | measured adapter | adapter minus four-shot |
|---:|---:|---:|---:|---:|
| 42 | 0.79% | 7.70% | 58.94% | +51.25 points |
| 17 | 0.74% | 7.70% | 59.36% | +51.67 points |
| 73 | 0.83% | 7.75% | 59.14% | +51.39 points |
| mean | 0.79% | 7.72% | 59.15% | +51.44 points |

The adapter gain over the plain base is +58.36 points. An earlier comparison validator recomputed 18,858 base rows from their row files across the plain and four-shot runs. The adapter rows were validated from their summaries, with zero fallback rows and exact matches to the committed panel hashes, row counts, seeds, sampler, decoder and scorer.

### Evaluation cost

The measured evaluation time for this frozen panel shape on checkpoint 1,024 was 958.982, 945.431 and 964.407 seconds at seeds 42, 17 and 73, mean 956.273 seconds, excluding server startup. At the project ledger rate of $4.29 per H100-hour, the mean compute cost is about $1.14 per model and seed and $3.42 for three seeds.

Two measured server startups for the same serving image took 253.175 and 396.444 seconds, about $0.30 to $0.47 at the same rate. One standalone model and seed therefore costs about $1.43 to $1.62 including startup and stays far below the two-hour evaluation limit.

Selected measured Modal bills for the final evidence are 4,023 seconds, about $4.80, for the frozen adapter grid; 4,375 seconds, about $5.21, for the six plain and four-shot base evaluations in one warm server; 1,346 seconds, about $1.60, for the three-seed general check; 593 seconds, about $0.71, for the decoder check; and 616 seconds, about $0.75, for the sampled part of the final capability run.

### General capability check

The full 1,428-item general check ran at seeds 42, 17 and 73. Instruction drops were 2.02, 1.35 and 1.35 points, mean 1.57 and worst 2.02. Length-cap excesses were +1, +4 and +1, mean +2.00. The worst other-category drop was 1.00 point. On 154 checks in 135 held-out rule-family items at seed 42, the repair stage's regression minus the first-stage adapter's regression was -3.90 points [-8.44, 0.00], and the repair stage's drop against the base was 0.0 points.

### Decoder and interaction checks

On 900 paired calibration rows at seed 42, two-stage exact search changed exact@3 by -0.20 points [-1.76, +1.31] against 128-draw filtering, which does not rule out a one-point difference either way. The public evaluation command therefore keeps 128-draw filtering. The two-stage path can use a quarter of the sampling guesses, but exact search adds latency on selected rows.

A separate saved-pool replay diagnostic measured extra-letter value without running a product decoder. Exact@3 rose from 56.59 percent with no extra letters to 59.63 percent with one model-chosen extra letter, 61.18 percent with two, 61.76 percent with three and 62.85 percent after supplying the second letter at every eligible slot in the saved list. On rows selected for deep search, one model-chosen letter gained +1.69 points [+1.19, +2.24] at 0.275 extra letters per row. It does not measure a decoded feature, and no extra-letter feature is shipped in the measured artifact.

On 100 synthetic name rows, exact@3 rose from 7 percent without memory text to 54 percent with user-provided memory text with 32 raw draws followed by letter filtering. On 50 control rows that need no remembered name, top-three success went from 26 to 29 when memory was added: 4 controls gained and 1 lost its correct answer (row tm2d-000008-t05-clean), so memory can displace a correct guess. With at most two correction searches, final success was 44 of 50 augmentative and alternative communication (AAC) dialogue rows after a 36-of-50 first screen and 40 of 50 development rows after a 22-of-50 first screen. The measured correction runs had zero regressions, zero locked-word violations and zero typed-letter violations. The correction user is simulated.

The sealed fresh evaluation of the final artifact ran once; its result is at the top of this file. The fresh sentences stay private and were not used for training or selection.

## Additional measured training-candidate results

Two further training candidates passed the first seed-42 selection test but failed the pre-registered confirmation on seeds 17 and 73, so checkpoint 1,024 remains the shipped adapter. The full-replacement candidate replaced all 2,124 typing rows whose letters did not match their targets with new service and AAC rows. The half-replacement candidate repaired those letters but substituted 1,062 of the rows with service and AAC rows.

The confirmation rule required a positive corrected lower bound, a positive mean gain on seeds 17 and 73, no panel worse by more than 2.5 points, long-panel pool recall no worse than -1 point and a three-seed gain of at least 1.50 exact@3 points. The corrected lower bound is the registered conservative lower end of the gain interval. Pool recall is the share of turns with the intended sentence anywhere in the saved samples.

| Candidate | Seed-42 selection-test gain | Three-seed gain | Corrected lower bound | Mean gain on seeds 17 and 73 | Long-panel pool change |
|---|---:|---:|---:|---:|---:|
| Full replacement | +0.519 | +0.484 | -0.631 | +0.466 | -0.382 |
| Half replacement | +0.669 | +0.547 | -0.587 | +0.487 | -1.399 |

Both candidates missed the +1.50-point threshold and the positive lower bound. The half-replacement candidate also missed the pool-recall floor. The three panels are development data, each candidate was trained once, and the intervals do not measure variation across independent training runs. Neither replaced the shipped adapter. Using the repeated seed-42 reference run instead of the original, or averaging the two reference passes, gives three-seed gains of +0.357 and +0.420 for full replacement and +0.421 and +0.484 for half replacement. The candidates fail under all three reference treatments.

On long turns, the full-replacement candidate added 6.66 letter-valid guesses per 128 [5.95, 7.41], while its correct count changed by only +0.016 [-0.296, +0.325]. Its valid-but-wrong count therefore rose by 6.65 [5.93, 7.39]. Letter compliance rose without recovery.

With the same prompts, sampling settings and seed 42, re-running the shipped adapter changed 27 of 3,024 exact@3 outcomes (19 gains, 8 losses) and raised the equal-panel score by 0.380 points, while our reported intervals measure item variation conditional on the saved draws. One repeated sampling pass does not estimate a noise distribution, so 0.380 is not subtracted from other gains and is not a tolerance.

## Mechanism study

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

### Launch and analysis commands

The mechanism run used commit `2f0d9eaba8f65bf4c33a105ad0e8f8c5dda70ff8`, image digest `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`, base revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631` and one H100. The committed inputs are `competition/initials/data/mech_r50/pair49-test-rows.jsonl` with SHA-256 `987b776754b53a8d99fd2f479b33e26a54e806630678f3e4775170d56e892533`, `pair49-test-audit.jsonl` with SHA-256 `7906d8870347a0387b6091898228458bafe53ef4edd059ec185ba67041038002`, and `testmask49.json` with SHA-256 `d5f062443b8c5a01ffc2c7f8ccccb6ecf1c74b23be385fb80a28578564baa2d2`.

The run was launched from a clean checkout of that commit, from the repository root:

```bash
test "$(git rev-parse HEAD)" = 2f0d9eaba8f65bf4c33a105ad0e8f8c5dda70ff8
test -z "$(git status --porcelain)"
PYTHONPATH=. modal run --detach competition/initials/scripts/mech_probe.py \
  --mode mech-r50 \
  --output-dir /mnt/halo/mech-probe/results/r50-amend1-2f0d9eab
```

The launch went through a local wrapper that records the commit and stops an app whose containers crash at start-up more than twice. A separate wall-clock watchdog started at the same moment. It would have stopped the app 30 minutes after launch and accepted the stop only once the app list showed a recorded stop time for that app; neither stop was needed.

The remote job wrote eight receipt files under `/mnt/halo/mech-probe/results/r50-amend1-2f0d9eab` on the Modal volume. It stopped by itself after 897.351 seconds of wall time and 899 billed seconds. The external watchdog confirmed the stop. The receipts and their SHA-256 list are published with the evidence under `mechanism/`.

The registered analysis command, run from the repository root on the downloaded receipts, was:

```bash
PYTHONPATH=. python competition/initials/scripts/analyze_mech_reader.py \
  mechanism/r50-core.json \
  --output mechanism/r50-analysis.json
```

The analyzer validates the pinned inputs, commit, image digest, adapter hashes and score-reading and control checks before computing the pre-registered statistics. It uses 20,000 dialogue resamples with seed 5001.
