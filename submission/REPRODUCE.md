# Reproduce the shipped checkpoint-1024 adapter

## Status

This is the reproduction plan for one artifact, instruction-tail checkpoint 1,024. The data preparation path has been checked on CPU with the exact staged input bytes. The full one-H100 parent-plus-tail training chain has not yet been re-run from a clean public checkout.

The tail artifacts are staged but not uploaded, so there is no immutable public dataset commit yet. The staged tail tree also does not include the complete 200,000-row parent `train.jsonl`; that remains a separate dataset-publication gap.

[PENDING: dataset upload and immutable commit]

## One command

From a clean checkout of the submission branch on the public Halo image that matches `base_commit`, Halo 1.3.0, on one H100:

```bash
bash submission/reproduce.sh
```

The script's default `__PUBLIC_DATASET_REVISION__` placeholder must be replaced with the immutable public dataset commit before publication. Until then, a pre-publication data check can use the already published replay commit and local copies of the parent and tail files:

```bash
PYTHON_BIN=<python-with-the-checkout-dependencies> \
INITIALS_DATA_REVISION=14ad8d3ead15a3655a5fbe29ddbdead893006747 \
INITIALS_TAIL_ARTIFACT_DIR=<path-to-staging>/hf-dataset/tail \
INITIALS_PARENT_DATA_DIR=<path-to-processed-v3> \
INITIALS_PREPARE_ONLY=1 \
bash submission/reproduce.sh
```

`INITIALS_REPRODUCE_ROOT` chooses the work directory. The default is `/tmp/initials-reproduce-checkpoint-1024`. Outputs stay outside the repository. The command needs no private token after the dataset and base model files are public. `INITIALS_DATA_REVISION` remains available as an audit override, but the final script must not depend on it.

## What the script does

1. Downloads or copies the four tail input artifacts and verifies their exact SHA-256 values.
2. Downloads the self-distilled replay file from the pinned dataset revision and the three tokenizer files from the pinned base-model revision, then verifies their exact SHA-256 values.
3. Regenerates the 1,528 instruction-replay prompts from the committed builder and checks the exact prompt hash.
4. Rebuilds the 16,384-row tail. The assembler validates the input hashes, generated-answer manifest, row layout, exclusions, duplicate identifiers and rendered length. It must report 1,300 rule rows, 127 plain rows, 256 long existing replay rows, 365 ordinary existing replay rows, `layout_valid=True` and `over1024=0`. The answer manifest keeps the original `/mnt/halo` paths as provenance. The script stages the same relative paths under `volume-inputs` in the reproduction work directory, so the assembler verifies those public bytes and never reads `/mnt/halo`.
5. Checks the assembled tail SHA-256.
6. Downloads or copies the exact processed v3 parent files and verifies their hashes. The default path does not rebuild the 200,000-row parent data from 1.7 GB of source archives. Set `INITIALS_REBUILD_PARENT_DATA=1` only for a source-build audit.
7. Trains the v3 parent, verifies the parent adapter copy and ordered data manifest, runs the adapter restore check and trains exactly 1,024 tail steps through `train_chain.py`.
8. Copies the final adapter, which is checkpoint 1,024 because 1,024 is the highest complete checkpoint. It verifies the exact adapter-config hash and the trainer state step count.
9. Prints the original and reproduced adapter-weight SHA-256 values. GPU and library nondeterminism can make the weights differ bit for bit; the config, tensor layout, data order, recipe and step count are exact. If the weights match bit for bit, the printed hashes are identical.

`INITIALS_PREPARE_ONLY=1` stops after step 6 and requires no GPU.

## Exact input pins

| input | rows | SHA-256 |
|---|---:|---|
| parent training rows | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| parent replay rows | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| parent processed-data manifest | not applicable | `699c41482015267e4f6323d205f9ec8ea25c8806e27ebd5f9650f05b3753fd56` |
| typing rows | 14,336 | `e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5` |
| regenerated replay prompts | 1,528 | `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41` |
| verified replay answers | 1,447 | `f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529` |
| dropped answer records | 81 | `21a6258b69a40ae568bf537087807698e7df4066e1546da76601624b6ae0c834` |
| answer manifest | not applicable | `10c3f9ef1095bd93f543f4d331066e99caa1ba0f39ff024035557808cbda1374` |
| existing self-distilled replay | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| assembled tail | 16,384 | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` |

The existing replay bytes are already public at dataset commit `14ad8d3ead15a3655a5fbe29ddbdead893006747`, which is why the pre-publication CPU check can use that revision. The final reproduction uses the same replay bytes through the complete dataset commit; that commit must replace `__PUBLIC_DATASET_REVISION__` before publication.

## Recipe and code pins

| artifact | SHA-256 or value |
|---|---|
| v3 recipe | `d279767da2cf695a15979309a3103755eb544773240fa68a39717c9957d9464d` |
| tail recipe | `4d9cc3bb8dba11207e4ab82b289ad38b6c461258d8a657fbea4e8bb5370ddbc3` |
| ordered parent data manifest pin | `1eea182240847d457d2272d567f581c741855d1a6fcd55715af7ab6bb7056598` |
| ordered tail data manifest pin | `5a8fcc8ca41cf28519311a8d6722c75c10c399961d7cdb40963b0f9391daf4f9` |
| base model | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` |
| base revision | `a72c56a64fbff24246ca8ffb44e7e445c1d08631` |
| original integrated tail training commit | `5ca849c30945167365a9aee0962268028f74052c` |
| original tail step count | 1,024 of 1,024 |
| original tail billed time | 952 Modal seconds |

The parent recipe trains one epoch over `train.jsonl` and `general-sd.jsonl`, in that order. The committed sidecar pins the ordered input files, and `train_chain.py` verifies them before training. The tail recipe uses exactly one assembled `tail.jsonl` file and is refused if it has any other row count or layout.

## Adapter receipts

The shipped checkpoint-1,024 files were downloaded once each from the training volume and hashed after download.

| file | bytes | SHA-256 |
|---|---:|---|
| `adapter_config.json` | 1,229 | `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410` |
| `adapter_model.safetensors` | 48,377,240 | `7e8c17b0174984f89546de06d92321bf6c29f2ef606317065b1d6a0250cd8560` |
| `trainer_state.json` | 390,373 | `3131666ba4a705e499e2fa46748da3c8c15cd674b91f737200109e838209332a` |

The publication receipt for the training volume independently records the same adapter-config and adapter-weight hashes. Its recorded source checkpoint is the integrated training run at commit `5ca849c30945167365a9aee0962268028f74052c`.

The parent v3 adapter weight hash is `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0`. The parent adapter is an intermediate artifact. It is not the released adapter.

## Validation already performed

The updated script's pre-publication preparation path was run on CPU with the staged tail inputs. It completed with these exact checks:

- all four staged tail input hashes matched;
- the public existing replay hash matched;
- all three tokenizer-file hashes matched;
- the regenerated prompt file had 1,528 rows, 1,400 rule rows and 128 plain rows;
- the prompt SHA-256 matched `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41`;
- the assembled tail had 16,384 rows, 14,336 typing rows, 2,048 replay rows, 1,025 binding rule rows, `layout_valid=True` and `over1024=0`;
- the assembled tail SHA-256 matched `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`.

No GPU training was run during this package preparation. The original integrated training run's trainer state records global step 1,024 of 1,024, final logged loss 0.2202 and final mean token accuracy 0.9650.

## Evaluation after reproduction

Do not use evaluation to decide which adapter to ship. The decision is already made and checkpoint 1,024 is the only production artifact. Evaluation measures the reproduced or published adapter.

For the frozen typing benchmark, run `submission/eval_public.sh` once for each model and seed. The script starts one vLLM server itself when `VLLM_SERVER_URL` is unset. It uses the frozen panels committed in `competition/initials/evaluation/frozen/`; the first five panels use every row and the Taskmaster-1 panel is limited to the first 1,000 rows. A complete model and seed evaluates 3,143 rows with 128 draws. The rows carry the same wording and near-duplicate labels as a relabeling against the pinned parent training files, so evaluation does not need the 200,000-row training file. It writes one `aggregate-summary.json` per run with micro and equal-weight all, new and strict exact-words@3 aggregates beside the per-panel summaries. The headline subset is equal-weighted across dev, tm1-cai and turk-corrected.

```bash
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42
bash submission/eval_public.sh <public-adapter-repo> 42
bash submission/eval_public.sh nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 42 instructed
```

The first command is the plain base row. The third command is the few-shot instructed base row. Replace 42 with 17 and 73 for the other seeds. The measured Modal evaluation time for this frozen panel shape on checkpoint 1,024 was 958.982, 945.431 and 964.407 seconds at seeds 42, 17 and 73, mean 956.273 seconds, excluding server startup. At the project ledger rate of $4.29 per H100-hour, the mean compute cost is about $1.14 per model and seed and $3.42 for three seeds.

The few-shot row has no frozen-panel measurement yet. Its rows, draw count and maximum-token bounds are identical and its shared example prefix is cacheable, so the planning estimate is the same measured shape cost, about $1.14 per seed. That figure is an estimate, not a measurement. Two measured server startups for the same serving image took 253.175 and 396.444 seconds, about $0.30 to $0.47 at the same rate. The planning total for one standalone model and seed is therefore about $1.43 to $1.62 including startup. One model and seed stays far below the two-hour evaluation limit.

The frozen-panel hashes are:

| panel | rows used | SHA-256 |
|---|---:|---|
| `tm1-cai.jsonl` | 634 | `a64e50ce31b7c7a003516d6f8db5f892b66d01d8496d70fbeecdbb8f0c3fb999` |
| `turk.jsonl` | 253 | `76c274128b26ed2f5e9d60ad571f2843f9112cae4ca80ba58c012280289ff2d8` |
| `turk-corrected.jsonl` | 253 | `5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79` |
| `dev.jsonl` | 500 | `d2bf50271e177e101aed2ab581abef921ae32c249ab4958b6ad69f6443431745` |
| `tm3.jsonl` | 503 | `302e996df77d89660915268a9dabad81158445414ba5a601dd007e94c82cee2c` |
| `tm1.jsonl` | first 1,000 of 8,552 | `5a79cf850f17bdd5c202230404ab8717895547427708022faa2e94413736074e` |

The checkpoint-1,024 plain rows are measured at seeds 42, 17 and 73. Exact words@3 equal-weighted across dev, tm1-cai and corrected Turk was 62.19, 63.01 and 62.66, mean 62.62 percent.

[PENDING: plain and few-shot base rows, 3 seeds]

For the independent general check, serve the base model with the adapter and use the exact data-seed list 42, 17, 73. Compare the adapter with the unadapted base under the same serving settings. Do not train or select on the fresh set.

[PENDING: fresh set]

The capability re-runs must use checkpoint 1,024, not the parent. Until they are complete, the memory, correction and exact-search numbers remain parent-only evidence.

[PENDING: capability re-run on 1,024]
