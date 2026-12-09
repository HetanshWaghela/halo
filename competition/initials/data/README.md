# First-letter data build

Rebuild the locked datasets and panels:

```bash
python -m competition.initials.data.build --cache /path/to/cache --output /tmp/initials-data/processed --audit-copy /path/to/data-audit-200.jsonl
```

The command downloads missing source files, verifies every SHA-256 hash in `sources.lock`, and writes JSONL rows plus `manifest.json` under `--output`, or `<cache>/processed` when `--output` is omitted. It requires the `pyarrow` package already present in the Halo image. Two runs with the same inputs and seed write identical files.

Build the fixed general-skills prompts:

```bash
python -m competition.initials.data.build_general_prompts --cache /path/to/cache
```

Fill their answers from a running OpenAI-compatible endpoint:

```bash
VLLM_SERVER_URL=http://localhost:8000 python -m competition.initials.data.fill_general_answers \
  --input competition/initials/data/general_prompts.jsonl \
  --output /path/to/general_answers.jsonl --model MODEL
```

Build the replay prompt pool used for self-distilled general rows:

```bash
python -m competition.initials.data.distill_prompts --cache /path/to/cache --output-dir /path/to/distill
```

This writes `distill-prompts.jsonl` and its manifest. With a pinned base model served on an OpenAI-compatible endpoint, write the replay rows and deterministic pilot splits:

```bash
python -m competition.initials.scripts.self_distill \
  --input /path/to/distill/distill-prompts.jsonl \
  --output-dir /path/to/distill \
  --endpoint http://localhost:8000 \
  --tokenizer-dir /path/to/cache/raw/nemotron-tokenizer
```

The main build requires the generated `general-sd.jsonl` replay file. Its public URL and SHA-256 are pinned in exactly one place, `sources.lock` under `generated_replay`; while those two values are empty the build stops with an explicit error. Until the public pin exists, a Modal run can use `/mnt/halo/distill/sd-v1/general-sd.jsonl` when its sidecar manifest hash verifies. For a manual override, pass `--generated-url <url> --generated-sha256 <sha256>` together. The build verifies the raw replay hash, removes replay answers that explicitly refer to a missing earlier answer, writes the filtered training file, and writes the deterministic `general-sd-pilot5.jsonl` and `general-sd-pilot20.jsonl` splits into the processed output.

The filtered first-letter build drops rows with abuse or threats in the target or context, target profanity, one-word targets, immediately repeated phrases, overlong concatenated context tokens, leftover speaker prefixes, malformed contractions, medical directives, graphic or coercive content, bracketed text, empty targets and targets over 25 words. The same removal rules apply to every noisy variant because filtering happens before noise expansion. Replay prompts and answers are included in the contamination reference used for `wording` and `near_duplicate` labels.

Current deterministic output, built with seed 42 and the reviewed replay payload `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232`:

- `train.jsonl`: 199,842 rows, SHA-256 `2f8f1acf583ff7be1023c49dfeb208ab1700e579e4fee1bdae52743fb3c8a2de`
- `general-sd.jsonl`: 12,030 rows, SHA-256 `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232`
- `manifest.json` SHA-256: `20a10d10329ccb34e047f0fdb3ee4efd5ebcb884c9eb49f60e9388667129e11f`

The training hash changed from the earlier recorded `68535013...` value first because MultiWOZ licence metadata changed the row bytes, and then because the quality filters above remove rows and the replay rows now take part in contamination labelling. Hash values are output properties, not inputs; `manifest.json` is the authoritative record for each rebuild.
