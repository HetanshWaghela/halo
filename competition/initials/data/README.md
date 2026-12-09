# First-letter data build


Build the version-two mixture:

```bash
python -m competition.initials.data.build_v2 --cache /path/to/cache --output /tmp/initials-data/processed-v2
```

Build the cleaned version-three mixture:

```bash
python -m competition.initials.data.build_v2 --cache /path/to/cache --output /tmp/initials-data/processed-v3 --data-version 3
```

Version three keeps the version-two source mixture and replay file, repairs punctuation spacing and repeated adjacent function words outside AAC sources, strips leading field labels and trailing backslashes, drops rows with contact-number-like secrets, markup, impossible clock minutes, unmatched quotes, repeated context turns, narrow safety terms, strong profanity or slurs in context, production comments, context-dependent turn-zero reactions outside AAC sources, caps how much word slots reveal, and renders impossible count-noise rows as clean. A crowd-typo filter exists but is off: about half of what it dropped were valid rare words and names. `manifest.json` records the counts and examples.

The default version-two mixture uses ABCD and STAR and excludes EmpatheticDialogues, MultiDoGO and SGD. Add `--include-empathetic`, `--include-multidogo` or `--include-sgd` to enable those sources; `--no-include-abcd` and `--no-include-star` disable the default service corpora. MultiDoGO rows are dropped when the target or context contains a run of nine or more digits, an SSN-like or card-like digit pattern, or an email address. `--short-repeat-cap N` changes the cap for normalized targets of at most four words (default 15). Input-form shares can be changed with `--input-form-shares clean=0.62,slots=0.23,keyboard=0.12,count=0.03`; the four values must sum to one. The version-two command writes `train.jsonl`, the pinned byte-identical `general-sd.jsonl`, unchanged evaluation panels, deterministic noisy panel copies, a 200-row audit sample, dropped-row examples and `manifest.json`.

Version-two targets use both speakers of service dialogues, with agent rows capped at 35% of each service-corpus pool. Seventy percent of targets are first sentences; context always keeps whole turns. The default mixture is 62% clean letters, 23% word slots, 12% Gaussian keyboard typos and 3% skipped or doubled letters. Service rows not taken by fixed social and AAC quotas are distributed across the enabled service corpora in proportion to their locked weights.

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

The filtered first-letter build drops rows with abuse or threats in the target or context, target profanity, contextless one-word targets and disfluencies, immediately repeated phrases, overlong concatenated context tokens, leftover speaker prefixes, malformed contractions, medical directives, graphic or coercive content, bracketed text, empty targets and targets over 25 words. The same removal rules apply to every noisy variant because filtering happens before noise expansion. Replay prompts and answers are included in the contamination reference used for `wording` and `near_duplicate` labels.

Hash values are output properties, not inputs; `manifest.json` is the authoritative record for each rebuild.
