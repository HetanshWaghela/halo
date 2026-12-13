# First Lost Word pre-registration

This file freezes the First Lost Word experiment before any GPU run. Step 1,024 is the primary checkpoint for every arm. Step 512 is diagnostic only and cannot be selected as the shipped checkpoint.

## Arms and training

The experiment has exactly three arms: `ce`, `matched_random` and `flw`. DCO remains in the codebase but no arm uses it.

Every arm starts from `/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024`, trains LoRA rank 16 for 1,024 optimizer updates at peak learning rate 1.5e-5 with cosine decay, uses seed 42 and data seed 42, and saves checkpoints at steps 512 and 1,024. The three files contain the same rows in the same order: 14,336 typing rows and the tail's 2,048 replay rows, laid out as 8 typing rows in the first microbatch and 6 typing plus 2 replay rows in the second microbatch of every update. Replay rows have uniform weight 1 in every arm. The row-order and training-content digest after removing `weight_spans` must be identical across all three files.

`ce` trains ordinary completion cross-entropy. `matched_random` trains token-weighted cross-entropy with weight 3 on the exact-length random control position. `flw` trains token-weighted cross-entropy with weight 3 on the First Lost Word position. Rows without a registered weight are ordinary weight-1 rows in the weighted arms.

## Mining, eligibility and selection

The mining input is the reviewed 20,480-row `-u` file. A row whose intended target does not satisfy its own typed-letter sequence is ineligible before diagnosis, repeatability or sampling. Those 4,074 rows are not sampled. The remaining 16,406 letter-compatible rows are re-sharded into four balanced shards of 4,102, 4,102, 4,101 and 4,101 rows. Incompatible rows remain available to training only as unweighted rows.

Sampling uses the tail checkpoint, 16 unrestricted draws per row, temperature 1.0, top-p 1.0 and seed 42. Shard 1 must complete and pass summary, throughput, hash, adapter-identity and complete-ID verification before shards 2 to 4 run in parallel.

The First Lost Word is diagnosed in evaluator-aligned scorer units, including contraction, hyphen, digit and punctuation units, then mapped back to the whole orthographic word for the character span. Unsupported capitalized mid-sentence names are excluded. Sentence-initial capitalization, prompt-supported words, pronouns, contractions and possessives are not names. A control must be a non-name position different from the First Lost Word with exactly equal completion-token length under the pinned Nemotron tokenizer. If no exact control exists, both arms leave that row unweighted.

The registered row-selection rule is: take every row with both an FLW span and an exact-control span first, in deterministic seed-42 order; fill the remaining typing slots deterministically from all other mining rows, including incompatible rows as unweighted rows; then rerandomize the selected 14,336 rows deterministically with seed 42. The arm manifest must report the selected rows' typing-source, noise and target-length distributions.

## Evaluation and decision rule

Typing evaluation uses the judges' filter-128 command on `val-long-u`, `val-everyday-u` and `val-short-u`, with seqlogprob ranking, temperature 1.0, top-p 1.0 and data v3. Per-row pool@128 and exact@3 are retained. Paired dialogue-bootstrap comparisons are flw against ce, flw against matched_random, and each arm against the tail.

Stage A is the screen: tail, `flw@1024` and `flw@512`, seed 42 only. Stage B runs only if `flw@1024` is at least +1.0 exact@3 over the tail on that screen. Stage B evaluates `ce@1024` and `matched_random@1024` on seed 42, plus tail, flw and both controls on seeds 17 and 73.

The general gate is base-anchored and uses the existing 3-seed, 4-category gate code. Arithmetic, knowledge and tool drops must be at most 2.5 points below base, and the held-out instruction-family rules are the existing registered rules.

The ship gate at step 1,024 is: `flw` is at least +2.0 exact@3 over the tail, the paired dialogue-bootstrap lower bound over the tail is above 0, no `-u` panel is below −2.5, and the general gates pass. The method claim additionally requires positive paired lower bounds against both `ce` and `matched_random`.

The decision time is 09:00 Sunday IST. If the experiment is not through the registered gate by then, or the gate fails, the fallback is to ship the existing tail checkpoint 1,024.

## Costs and stops

Costs are planning estimates at $4.29 per H100-hour. Sampling is expected to cost about $3.44 for four parallel shards, with a 22-minute hard cap per shard and an outer-timeout worst case of about $8.58. The trainer parity gate is expected to cost about $0.01 and at most about $0.05 on the 2-core, 8-GiB Modal CPU shape. The 64-step smoke is expected to cost about $0.40, costs at most about $0.57 at its 8-minute cap, and has an outer-timeout worst case of about $1.14. Three full arms are expected to cost about $3.65 if they match the 17-minute anchor; their 24-minute caps cost about $5.15 and the outer-timeout worst case is about $6.86. Stage A is expected to cost about $4.07, Stage B about $12.83 if triggered, and the general gate about $1.50. The typing-plus-general evaluation total is expected to be about $18.40 if Stage B runs.

The hard stops are a failed zero-skip Linux parity gate, a failed or incomplete sampling shard, a non-finite smoke loss, a missing smoke checkpoint, a weighted step time that makes the 1,024-step arms miss their caps, a row-order or content hash mismatch, or any general-gate failure.
