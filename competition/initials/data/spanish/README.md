# Spanish test card

Build the originally Spanish transfer card:

```bash
python -m competition.initials.data.spanish.build --cache /path/to/cache
```

The build requires the `pyarrow` package already present in the Halo image. The command downloads two pinned parquet files when missing, verifies their SHA-256 hashes and sizes, and writes `spanish-original-test.jsonl`, `spanish-trigram-train.txt` and `manifest.json` under `/path/to/cache/spanish/`. The test file has 320 rows. No translated rows are written.

Source: OpenAssistant/oasst1, revision `fdf72ae0827c1cda404aff25b6603abec9e3399b`, Apache-2.0. Rows are Spanish (`lang: es`), not marked synthetic or deleted, review-passed, and filtered for majority negative labels. Test rows come from validation trees first, with the remainder drawn deterministically from train trees; every tree used in the test card is excluded from the trigram training text.

Letter choices:

- The shared rule treats opening `¿` and `¡` as punctuation units, so they remain separate letter tokens.
- Text is normalized to NFC before letters are derived; accented initials keep their accent in lower case, so `Ésta` starts with `é`.

Run the trigram reference system:

```bash
python -m competition.initials.evaluation.baselines.trigram train \
  --input /path/to/cache/spanish/spanish-trigram-train.txt \
  --output /path/to/cache/spanish/trigram-spanish.json.gz
python -m competition.initials.evaluation.baselines.trigram evaluate \
  --model /path/to/cache/spanish/trigram-spanish.json.gz \
  --items /path/to/cache/spanish/spanish-original-test.jsonl \
  --output-dir /path/to/cache/spanish/trigram-eval \
  --label trigram-spanish-train --workers 4 \
  --beam-width 32 --max-per-symbol 200
```
