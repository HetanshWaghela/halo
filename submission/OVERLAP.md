# Training and evaluation overlap

## Answer

No measured stage-to-panel cell has exact full-item overlap. In the union of all training rows, exact target-string overlap covers 188 of 634 `tm1-cai` rows, 24 of 253 corrected `turk` rows, 93 of 503 `tm3` rows and 176 of the 1,000 evaluated `tm1` rows. The uncorrected `turk` count is 23 of 253 rows, and `dev` has none. These overlaps sit among short formulaic replies of one to three normalized words. A short target such as `sure` also trains its corresponding short letter completion because the first-letter input is derived from the target. The repair-stage mixture trains some of those mappings again.

## Rules

Exact full item means the normalized user prompt plus the normalized assistant answer. Normalization is the project's `normalize_words`: lowercase, Unicode punctuation and symbols as spaces, whitespace collapsed. Exact target string applies the same normalization to only the assistant answer. Near duplicate is the project's target-only `wording_label` test: unique-token-set Jaccard overlap of at least 0.8, with exact matches included in the near-duplicate count. The counts are evaluation rows. One target can occur in many training rows. The Taskmaster-1 panel uses the first 1,000 rows because that is the public evaluation shape.

The first-stage cleaning rule in `competition/initials/data/v3_cleaning.py` removed exact evaluation-target copies at four or more normalized words, and context-free copies at two or more words. It deliberately permitted short or contextful overlaps. As a result, the remaining exact overlap is concentrated among short replies.

## Counts by training stage and evaluation panel

| training stage | evaluation panel | eval rows | exact full item | exact target string | near duplicate | short exact rows | short reply examples |
|---|---|---:|---:|---:|---:|---:|---|
| first-stage typing rows | `tm1-cai` | 634 | 0 | 187 | 294 | 187 | `sure` (46 rows); `okay` (19 rows); `absolutely` (10 rows) |
| first-stage typing rows | `turk` | 253 | 0 | 23 | 47 | 23 | `no` (4 rows); `sure` (2 rows); `depends` (1 row) |
| first-stage typing rows | `turk-corrected` | 253 | 0 | 24 | 48 | 24 | `no` (5 rows); `sure` (2 rows); `depends` (1 row) |
| first-stage typing rows | `dev` | 500 | 0 | 0 | 58 | 0 | none |
| first-stage typing rows | `tm3` | 503 | 0 | 93 | 125 | 93 | `yes` (14 rows); `yes please` (11 rows); `ok` (6 rows) |
| first-stage typing rows | `tm1` | 1000 | 0 | 176 | 276 | 176 | `thank you` (26 rows); `yes` (11 rows); `thanks` (9 rows) |
| first-stage replay rows | `tm1-cai` | 634 | 0 | 13 | 13 | 13 | `hello` (8 rows); `yes` (4 rows); `good morning sir` (1 row) |
| first-stage replay rows | `turk` | 253 | 0 | 1 | 1 | 1 | `yes` (1 row) |
| first-stage replay rows | `turk-corrected` | 253 | 0 | 1 | 1 | 1 | `yes` (1 row) |
| first-stage replay rows | `dev` | 500 | 0 | 0 | 0 | 0 | none |
| first-stage replay rows | `tm3` | 503 | 0 | 20 | 20 | 20 | `yes` (14 rows); `2` (3 rows); `4` (2 rows) |
| first-stage replay rows | `tm1` | 1000 | 0 | 13 | 13 | 13 | `yes` (11 rows); `19` (1 row); `6` (1 row) |
| repair-stage mixture | `tm1-cai` | 634 | 0 | 129 | 159 | 129 | `sure` (46 rows); `okay` (19 rows); `ok` (10 rows) |
| repair-stage mixture | `turk` | 253 | 0 | 12 | 20 | 12 | `no` (4 rows); `sure` (2 rows); `no not really` (1 row) |
| repair-stage mixture | `turk-corrected` | 253 | 0 | 13 | 21 | 13 | `no` (5 rows); `sure` (2 rows); `no not really` (1 row) |
| repair-stage mixture | `dev` | 500 | 0 | 0 | 11 | 0 | none |
| repair-stage mixture | `tm3` | 503 | 0 | 62 | 71 | 62 | `yes` (14 rows); `ok` (6 rows); `thanks` (5 rows) |
| repair-stage mixture | `tm1` | 1000 | 0 | 102 | 130 | 102 | `yes` (11 rows); `thanks` (9 rows); `great` (6 rows) |
| union of all training rows | `tm1-cai` | 634 | 0 | 188 | 295 | 188 | `sure` (46 rows); `okay` (19 rows); `absolutely` (10 rows) |
| union of all training rows | `turk` | 253 | 0 | 23 | 47 | 23 | `no` (4 rows); `sure` (2 rows); `depends` (1 row) |
| union of all training rows | `turk-corrected` | 253 | 0 | 24 | 48 | 24 | `no` (5 rows); `sure` (2 rows); `depends` (1 row) |
| union of all training rows | `dev` | 500 | 0 | 0 | 58 | 0 | none |
| union of all training rows | `tm3` | 503 | 0 | 93 | 125 | 93 | `yes` (14 rows); `yes please` (11 rows); `ok` (6 rows) |
| union of all training rows | `tm1` | 1000 | 0 | 176 | 276 | 176 | `thank you` (26 rows); `yes` (11 rows); `thanks` (9 rows) |

## Exact-overlap lengths in the union of all training rows

| evaluation panel | exact overlap rows | 1 word | 2 words | 3 words | 4 or more words |
|---|---:|---:|---:|---:|---:|
| `tm1-cai` | 188 | 116 | 46 | 26 | 0 |
| `turk` | 23 | 11 | 3 | 9 | 0 |
| `turk-corrected` | 24 | 11 | 4 | 9 | 0 |
| `dev` | 0 | 0 | 0 | 0 | 0 |
| `tm3` | 93 | 47 | 27 | 19 | 0 |
| `tm1` | 176 | 67 | 70 | 39 | 0 |

## Training inputs

| stage | rows | indexed non-empty assistant targets | SHA-256 |
|---|---:|---:|---|
| first-stage typing rows | 200000 | 200000 | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| first-stage replay rows | 12030 | 12027 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| repair-stage mixture | 16384 | 16383 | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` |

The union row removes duplicate full-item hashes and counts targets in a combined index because one normalized target can occur in the first-stage typing rows, the first-stage replay rows and the repair-stage mixture. A nonzero repair-stage count can reflect overlap inherited from the first stage; the table alone leaves its origin open.

This audit measures overlap. Fresh-item generalization is outside its scope, and acceptability under the organizers' rule remains undecided. The sealed fresh-item evaluation remains unrun.
