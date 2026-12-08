# First-letter data build

Rebuild the locked datasets and panels:

```bash
python -m competition.initials.data.build --cache /path/to/cache --output competition/initials/data/processed --audit-copy /path/to/data-audit-200.jsonl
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
