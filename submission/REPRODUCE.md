# Reproduction instructions

**Draft status:** these instructions are prepared before the final adapter and public artifact locations are chosen. Candidate B can already be reproduced from public inputs because its only large data input, `general-sd.jsonl`, is public. Candidate A also needs four tail input artifacts uploaded to the public dataset repository. Until that upload is made, the candidate-A script is validated logic but cannot download those four files from the public URL.

## One command

From a clean checkout of the final code branch, on the public Halo image with one H100:

```bash
bash submission/reproduce.sh A
```

or:

```bash
bash submission/reproduce.sh B
```

`A` trains the v3 parent, validates and assembles the instruction tail, trains the 1,024-step tail, and copies checkpoint 512 as the candidate adapter. `B` trains the v3 parent and writes the uniform-0.85 scaled adapter. Outputs are written under `/tmp/initials-reproduce-a` or `/tmp/initials-reproduce-b` by default. Set `INITIALS_REPRODUCE_ROOT` to another absolute directory if needed.

Before candidate A is published, set the immutable dataset commit explicitly:

```bash
INITIALS_DATA_REVISION=<final-dataset-commit-sha> bash submission/reproduce.sh A
```

The script defaults to `main` only because the tail artifacts have not been uploaded yet. That default is marked **unverifiable as a permanent pin** until the coordinator replaces it with the final dataset commit.

## What the script does

### Candidate A

1. Downloads these public inputs and checks their SHA-256 values:
   - first-letter tail input `friday-typing-14336-u.jsonl`;
   - verified base answers `instruction-replay-answers.jsonl`;
   - dropped answer records `instruction-replay-answers-dropped.jsonl`;
   - answer manifest `instruction-replay-answers.manifest.json`;
   - existing general replay `general-sd.jsonl`;
   - the three pinned tokenizer files.
2. Rebuilds the 1,528 instruction replay prompts locally with `competition.initials.data.instruction_replay`. No answer-generation server is needed because the 1,447 verified base answers are pinned data.
3. Validates the answer manifest, prompt hashes, drop accounting, tokenizer lengths, held-out overlap, sequential layout and all input hashes with `competition.initials.data.tail_assembler`.
4. Requires the assembled tail file to hash to `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`.
5. Builds the v3 training data and runs `competition.initials.scripts.train_chain` in chain mode.
6. Copies `checkpoint-512` from the tail output. The full tail still runs to step 1,024, matching the original run.

### Candidate B

1. Builds the v3 training data and runs `competition.initials.scripts.train_chain` in parent-only mode.
2. Runs `competition.initials.scripts.scale_adapter` with `--lambda 0.85` on the reproduced parent adapter.
3. Writes `scale-receipt.json` beside the scaled adapter.

The original scaling artifacts were produced through `modal_scale_adapters.py`, a thin Modal-volume wrapper around the same scaling operation. The reproduction does not use Modal and does not require access to the private Modal volume.

## Exact pins

### Model and recipes

| item | value |
|---|---|
| base model | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` |
| base revision | `a72c56a64fbff24246ca8ffb44e7e445c1d08631` |
| v3 recipe | `competition/initials/recipes/initials-v3.yaml` |
| v3 recipe SHA-256 | `d279767da2cf695a15979309a3103755eb544773240fa68a39717c9957d9464d` |
| tail recipe | `competition/initials/recipes/initials-v3-instruction-tail.yaml` |
| tail recipe SHA-256 | `4d9cc3bb8dba11207e4ab82b289ad38b6c461258d8a657fbea4e8bb5370ddbc3` |
| adapter config SHA-256 | `d2c239523cb0ab5078e6471693dacc006b721c01f434493d7e1fa30c49557410` |

### Shared v3 data

| file | rows | SHA-256 | status |
|---|---:|---|---|
| `train.jsonl` | 200,000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` | rebuilt deterministically by the script; public copy still to upload |
| `general-sd.jsonl` | 12,030 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` | public at immutable dataset commit `14ad8d3ead15a3655a5fbe29ddbdead893006747` |

The v3 data sidecar and ordered-manifest pins are committed as `initials-v3.data-sha256.json` and `initials-v3.data-manifest-sha256`. The sidecars added for the tail are `initials-v3-instruction-tail.data-sha256.json` and `initials-v3-instruction-tail.data-manifest-sha256`.

### Candidate A tail inputs

| file | rows or meaning | SHA-256 | status |
|---|---:|---|---|
| `friday-typing-14336-u.jsonl` | 14,336 | `e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5` | local artifact verified; public upload missing |
| `instruction-replay-prompts.jsonl` | 1,528 | `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41` | regenerated locally and hash-checked |
| `instruction-replay-answers.jsonl` | 1,447 | `f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529` | local artifact verified; public upload missing |
| `instruction-replay-answers-dropped.jsonl` | 81 | `21a6258b69a40ae568bf537087807698e7df4066e1546da76601624b6ae0c834` | local artifact verified; public upload missing |
| `instruction-replay-answers.manifest.json` | answer manifest | `10c3f9ef1095bd93f543f4d331066e99caa1ba0f39ff024035557808cbda1374` | local artifact verified; public upload missing |
| `tail.jsonl` | 16,384 | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` | assembled and hash-checked before training |
| tokenizer `tokenizer.json` | tokenizer | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` | downloaded from pinned base revision |
| tokenizer `chat_template.jinja` | template | `eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571` | downloaded from pinned base revision |
| tokenizer `tokenizer_config.json` | tokenizer config | `c18e76268a8eaaf3a0014531eeb294f7651272bc89a3941e7577af130b3ad7ee` | downloaded from pinned base revision |

The answer manifest accounts for all 1,528 prompts: 1,447 answers plus 81 dropped records. The tail layout proof requires 14,336 typing rows, 2,048 replay rows, no duplicate row IDs, no row over 1,024 rendered tokens, and the fixed 8-then-8 row microbatch layout.

### Candidate artifact hashes

| artifact | weight SHA-256 | status |
|---|---|---|
| original v3 parent checkpoint 13,252 | `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0` | receipt-backed volume artifact |
| candidate A tail checkpoint 512 | `79c228f235a99b3ae5ef88dc07389d0992a0574a6d051708ae327934cd896d44` | receipt-backed volume artifact |
| candidate B uniform 0.85 | `5bbd598cc4512e552ecbd2a865b9793dffa2948338e7ee378d07630e86380d43` | local scale receipts verified; volume copy is referenced by evaluation summaries but the volume copy itself is not independently rehashed here |

GPU floating-point execution is not expected to make every reproduced weight file byte-identical across machines. The script prints the reproduced weight hash beside the original hash rather than hiding a difference. A reproduced adapter must instead be judged by the same evaluation commands and by the receipt checks on data, recipe, adapter layout and scaling.

## Validation already performed on this package

On a CPU-only host, with the project virtual environment and local copies of the tail input artifacts, the candidate-A preparation path completed with `INITIALS_PREPARE_ONLY=1`. It regenerated the 1,528 prompts with the exact pinned hash, assembled 16,384 tail rows, found `layout_valid=True`, found `over1024=0`, and reproduced the tail SHA-256 `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`. The committed tail ordered-manifest pin was also verified against that file.

The package also passed 19 `test_train_chain.py` tests and 14 tail-assembler/integrated-tail tests on the CPU-only host. No GPU training was run in this preparation pass. The full one-command training path therefore remains untested end to end. The original artifact used commit `5ca849c30945167365a9aee0962268028f74052c` for the integrated tail run. The runbook also names `3c2447e617c9976f7a706904ef933bcc81dd4a4e` as the planned source commit; the actual run receipt is the authoritative record.

## Evaluation commands

The evaluation needs a reachable vLLM server. Start one on the GPU host, for example:

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 \
  --revision a72c56a64fbff24246ca8ffb44e7e445c1d08631 \
  --enable-lora \
  --max-lora-rank 64 \
  --lora-modules initials=/path/to/adapter-directory \
  --port 8000
```

For a base-only server, omit `--enable-lora`, `--max-lora-rank` and `--lora-modules`.

Set the endpoint as seen by the evaluation host:

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000
```

The typing evaluation command is:

```bash
bash submission/eval_public.sh MODEL_OR_ADAPTER SEED
```

Use seed 42 for comparison with the recorded validation-panel runs. Run it once per seed when a multi-seed evaluation is required. The script scores these committed files:

| panel | rows | SHA-256 |
|---|---:|---|
| `val-long-u.jsonl` | 524 | `99804b5c3be5b71701f6735b454c248c0fa5ffa634188aa34ecde2684642f02a` |
| `val-everyday-u.jsonl` | 1,000 | `e8522d5db88b951788ffeeaef3e04b31b2131378a381cc1d2d2253691a44349e` |
| `val-short-u.jsonl` | 1,500 | `71123cade3383892bbc5931d2cc0fad4cb343cd4f39aa5d962de58a806b8e6eb` |

The decoding settings are filter decoding, 32 draws, temperature 1.0, top-p 1.0, sequence log-probability ranking, plain prompt and no repair simulation. These are the settings of the round-10 validation screens and scaling confirmation.

The full general regression command is:

```bash
python -m competition.initials.evaluation.general \
  --input competition/initials/data/general_prompts.jsonl \
  --base-model nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 \
  --tuned-model initials \
  --output-dir /tmp/initials-general-check \
  --seed 42 \
  --endpoint "$VLLM_SERVER_URL"
```

The full input has 1,428 rows and SHA-256 `33956f08f40a5c3dccda9e9583aab7d22187f9cb7757b8407262206402113d28`. The 298-row instruction-only subset has SHA-256 `b6dc4a76cf02953a14c4ad770750de6a4554b54a84a112f64b44e38b0fbe10de` and is in `competition/initials/data/general_instruction_prompts.jsonl`.

## Missing verification before publication

1. Upload the four candidate-A tail inputs and the processed training files to the public dataset repository, then replace `main` with the immutable dataset commit in the documented command.
2. Run `bash submission/reproduce.sh A` and `bash submission/reproduce.sh B` from a clean checkout on one H100. Only the data preparation half of A has been CPU-validated here.
3. Rehash the scaled artifact actually copied to the volume or public model repository. The local scale receipt proves the scaling output hash, while the volume copy is currently proven only indirectly by evaluation summaries.
4. Run the public evaluation script against the final public adapter repository. The script still contains `__PUBLIC_ADAPTER_REPO__` as the unset publication placeholder.
5. Run the clean-checkout tail rerun and fresh-set evaluation listed in the project plan. Neither was possible after the Modal spend limit interrupted the remaining GPU runs.
