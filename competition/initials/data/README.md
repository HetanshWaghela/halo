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

The main build requires the generated `general-sd.jsonl` replay file. Its public URL and SHA-256 are pinned in exactly one place, `sources.lock` under `generated_replay`; while those two values are empty the build stops with an explicit error. Until the public pin exists, a Modal run can use `/mnt/halo/distill/sd-v1/general-sd.jsonl` when its sidecar manifest hash verifies. For a manual override, pass `--generated-url <url> --generated-sha256 <sha256>` together. The build verifies the hash, copies the rows byte-for-byte, and writes the deterministic `general-sd-pilot5.jsonl` and `general-sd-pilot20.jsonl` splits into the processed output.
