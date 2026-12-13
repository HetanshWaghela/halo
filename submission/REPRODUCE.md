# Reproduce the measured checkpoint-1024 adapter

## Status

This reproduction plan covers one artifact, checkpoint 1,024 from the instruction-repair stage. The data preparation path has been checked on CPU with the exact staged input bytes. The full one-H100 first-stage plus repair-stage training chain has not yet been re-run from a clean public checkout.

The complete training dataset is staged locally, including the 200,000-row first-stage `train.jsonl`, but it has not been uploaded. The immutable public dataset revision therefore remains the explicit publication substitution value `__PUBLIC_DATASET_REVISION__` until `submission/pin_publication.sh` fills it.

The First Lost Word experiment missed its pre-registered ship gate, so checkpoint 1,024 remains the measured artifact. Its identity and hashes are centralized in `submission/final-artifact.conf`. If the approved overnight hill climb replaces the artifact, update that block, this document, the result evidence and the model card in the same commit.

## One command

From a clean checkout of the submission branch on the public Halo image that matches `base_commit`, Halo 1.3.0, on one H100:

```bash
bash submission/reproduce.sh
```

The script's default `__PUBLIC_DATASET_REVISION__` placeholder must be replaced with the immutable public dataset commit before publication.

`INITIALS_REPRODUCE_ROOT` chooses the work directory. The default is `/tmp/initials-reproduce-checkpoint-1024`. Outputs stay outside the repository. The command needs no private token after the dataset and base model files are public. `INITIALS_DATA_REVISION`, `INITIALS_TAIL_ARTIFACT_DIR` and `INITIALS_PARENT_DATA_DIR` are audit overrides only; the final script must not depend on them.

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

The existing replay bytes are already public at dataset commit `14ad8d3ead15a3655a5fbe29ddbdead893006747`, which is why the pre-publication CPU check can use that revision. The final reproduction uses the same replay bytes through the complete dataset commit; that commit must replace `__PUBLIC_DATASET_REVISION__` before publication.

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

No GPU training was run during this package preparation. The original integrated training run's trainer state records global step 1,024 of 1,024, final logged loss 0.2202 and final mean token accuracy 0.9650.

The original first-stage run billed 10,603 Modal seconds and the repair stage billed 952 Modal seconds, for 11,555 seconds or 192.58 minutes in all. The manifest leaves the run-time field empty because this component sum is not a clean chained re-run measurement.

## Evaluation after reproduction

Evaluation measures the reproduced or published adapter. For the frozen typing benchmark, run `submission/eval_public.sh` once for each model and seed. The script starts one vLLM server itself when `VLLM_SERVER_URL` is unset. It uses the frozen panels committed in `competition/initials/evaluation/frozen/`; five panels use every row and the Taskmaster-1 panel is limited to the first 1,000 rows. A complete model and seed evaluates 3,143 rows with 128 draws. The rows carry the same wording and near-duplicate labels as a relabeling against the pinned first-stage training files, so evaluation does not need the 200,000-row training file. It writes one `aggregate-summary.json` per run with micro and equal-weight all, new and strict exact-words@3 aggregates beside the per-panel summaries. The primary aggregate is equal-weighted across every panel in the suite.

```bash
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42
bash submission/eval_public.sh MODEL_OR_ADAPTER 42
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42 instructed
```

The first command is the plain base row. The second command evaluates a local adapter directory or, after publication, the final public adapter repository. The third command is the four-shot instructed base row. Replace 42 with 17 and 73 for the other seeds. The planned adapter repository is `hetanshwaghela/initials-nemotron-e2b-firstletters-lora`; `submission/pin_publication.sh` fills that repository and its immutable revision after upload.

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
| `tm1-cai` | 0.16% | 8.31% | 64.20% |
| `turk` | 0.00% | 9.62% | 69.96% |
| `turk-corrected` | 0.00% | 10.67% | 72.33% |
| `dev` | 0.20% | 0.80% | 51.33% |
| `tm3` | 3.25% | 10.40% | 46.59% |
| `tm1` first 1,000 | 1.10% | 6.47% | 50.50% |
| equal-weight mean | 0.78% | 7.71% | 59.15% |
| micro mean | 0.93% | 7.16% | 56.09% |

Per-seed equal-weight means:

| seed | plain base | four-shot base | measured adapter | adapter minus four-shot |
|---:|---:|---:|---:|---:|
| 42 | 0.79% | 7.69% | 58.94% | +51.25 points |
| 17 | 0.74% | 7.70% | 59.37% | +51.67 points |
| 73 | 0.82% | 7.74% | 59.14% | +51.40 points |
| mean | 0.78% | 7.71% | 59.15% | +51.44 points |

The adapter gain over the plain base is +58.37 points. The comparison validator recomputed 18,858 base rows from their row files across the plain and four-shot runs. The adapter rows were validated from their summaries, with zero fallback rows and exact matches to the committed panel hashes, row counts, seeds, sampler, decoder and scorer.

### Evaluation cost

The measured evaluation time for this frozen panel shape on checkpoint 1,024 was 958.982, 945.431 and 964.407 seconds at seeds 42, 17 and 73, mean 956.273 seconds, excluding server startup. At the project ledger rate of $4.29 per H100-hour, the mean compute cost is about $1.14 per model and seed and $3.42 for three seeds.

Two measured server startups for the same serving image took 253.175 and 396.444 seconds, about $0.30 to $0.47 at the same rate. One standalone model and seed therefore costs about $1.43 to $1.62 including startup and stays far below the two-hour evaluation limit.

Selected measured Modal bills for the final evidence are 4,023 seconds, about $4.80, for the frozen adapter grid; 4,375 seconds, about $5.21, for the six plain and four-shot base evaluations in one warm server; 1,346 seconds, about $1.60, for the three-seed general check; 593 seconds, about $0.71, for the decoder check; and 616 seconds, about $0.75, for the sampled part of the final capability run.

### General capability check

The full 1,428-item general check ran at seeds 42, 17 and 73. Instruction drops were 2.01, 1.34 and 1.34 points, mean 1.57 and worst 2.01. Length-cap excesses were +1, +4 and +1, mean +2.00. The worst other-category drop was 1.00 point. On 154 checks in 135 held-out rule-family items at seed 42, the repair stage's regression minus the first-stage adapter's regression was -3.90 points [-8.44, 0.00], and the repair stage's drop against the base was 0.0 points.

### Decoder and interaction checks

On 900 paired calibration rows at seed 42, two-stage exact search tied 128-draw filtering, with paired exact@3 gain -0.20 points [-1.76, +1.31]. The public evaluation command therefore keeps 128-draw filtering. The two-stage path can use a quarter of the sampling guesses, but exact search adds latency on selected rows.

A separate saved-pool replay diagnostic measured extra-letter value without running a product decoder. Exact@3 rose from 56.59 percent with no extra letters to 59.63 percent with one model-chosen extra letter, 61.18 percent with two, 61.76 percent with three and 62.86 percent with every word spelled. On rows selected for deep search, one model-chosen letter gained +1.69 points [+1.19, +2.24] at 0.275 extra letters per row. It does not measure a decoded feature, and no extra-letter feature is shipped in the measured artifact.

On 100 synthetic name rows, exact@3 rose from 7 percent without memory text to 54 percent with user-provided memory text under the 32-draw constrained sampled decoder. On 50 control rows that need no remembered name, top-three success went from 26 to 29 when memory was added: 4 controls gained and 1 lost its correct answer (row tm2d-000008-t05-clean), so memory can displace a correct guess. With at most two correction searches, final success was 44 of 50 AAC dialogue rows after a 36-of-50 first screen and 40 of 50 development rows after a 22-of-50 first screen. The measured correction runs had zero regressions, zero locked-word violations and zero typed-letter violations. The correction user is simulated.

The sealed fresh-item evaluation of the final artifact has not been run. Do not train on or select against the sealed fresh-item set.
