---
license: other
license_name: mixed
language:
  - en
pretty_name: Initials training and evaluation data
size_categories:
  - 100K<n<1M
configs:
  - config_name: parent
    data_files:
      - split: train
        path: parent/train.jsonl
      - split: replay
        path: replay/general-sd.jsonl
  - config_name: tail
    data_files:
      - split: train
        path: tail/tail.jsonl
  - config_name: frozen-eval
    data_files:
      - split: dev
        path: eval/frozen/dev.jsonl
      - split: tm1
        path: eval/frozen/tm1.jsonl
      - split: tm3
        path: eval/frozen/tm3.jsonl
      - split: tm1-cai
        path: eval/frozen/tm1-cai.jsonl
      - split: turk
        path: eval/frozen/turk.jsonl
      - split: turk-corrected
        path: eval/frozen/turk-corrected.jsonl
tags:
  - halo-competition
  - first-letter-typing
  - aac
  - dialogue
---

# Initials training and evaluation data

This dataset is for the White Circle Halo Competition. Public writeup: [First-letter typing with Nemotron](https://huggingface.co/spaces/hetanshwaghela/initials-aac-writeup). It contains the complete public training data for the first-letter typing LoRA adapter on `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`, the tail inputs needed to audit that data, and the frozen evaluation panels. The adapter is a text-prediction component for augmentative and alternative communication interfaces.

The training data has two parts. The v3 parent trained on `parent/train.jsonl` and `replay/general-sd.jsonl`, in that order. The instruction tail then trained on `tail/tail.jsonl` alone. The exact input order matters because the parent recipe concatenates its two files in recipe order.

## Files

| path | rows | role |
|---|---:|---|
| `parent/train.jsonl` | 200,000 | exact v3 parent typing-training file |
| `replay/general-sd.jsonl` | 12,030 | exact v3 parent self-distilled general replay file |
| `parent/manifest.json` | not applicable | processed-v3 build manifest and split hashes |
| `tail/friday-typing-14336-u.jsonl` | 14,336 | first-letter typing rows used as tail input |
| `tail/instruction-replay-prompts.jsonl` | 1,528 | project-written replay prompts |
| `tail/instruction-replay-answers.jsonl` | 1,447 | verified base-model answers selected for replay |
| `tail/instruction-replay-answers-dropped.jsonl` | 81 | prompt records with no acceptable answer |
| `tail/instruction-replay-answers.manifest.json` | not applicable | generation and verification counts for the answers |
| `tail/tail.jsonl` | 16,384 | exact assembled sequential tail mixture |
| `eval/frozen/dev.jsonl` | 500 | frozen dev typing panel |
| `eval/frozen/tm1.jsonl` | 8,552 | frozen Taskmaster-1 typing panel; evaluation selects the first 1,000 rows |
| `eval/frozen/tm3.jsonl` | 503 | frozen Taskmaster-3 typing panel |
| `eval/frozen/tm1-cai.jsonl` | 634 | frozen first-two-utterance Taskmaster-1 paper panel |
| `eval/frozen/turk.jsonl` | 253 | frozen uncorrected Turk paper panel |
| `eval/frozen/turk-corrected.jsonl` | 253 | frozen corrected Turk panel |
| `eval/frozen/frozen-panels.manifest.json` | not applicable | panel row counts, hashes and training-label provenance |
| `manifest.json` | not applicable | byte counts, row counts and SHA-256 values for the other repository files and card |

`tail.jsonl` is assembled from the typing rows, selected verified instruction answers and existing general replay rows. It is included so a reader can inspect the exact row order seen by the trainer. The reproduction script can also rebuild it from the input files and the public code.

## Existing self-distilled replay

`replay/general-sd.jsonl` has 12,030 rows. Its prompts are 8,044 English prompts from OpenAssistant 2 and 3,986 prompts built from GSM8K training problems: 2,000 asking for the number only and 1,986 free-form. The answers were written by the pinned base model with greedy decoding and thinking disabled. Answers are kept as generated, including wrong arithmetic answers, because the file exists to keep the adapter close to the base model's own behavior.

The replay SHA-256 is `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232`. The prompts keep their source licenses, Apache 2.0 for OpenAssistant and MIT for GSM8K. The answers are outputs of the pinned base model and are governed by its model license.

## Sources and licenses

The license field inside each row describes the source text or prompt. This dataset card does not relicense upstream data. The main pins are listed here so the versions are visible without reading the lock file.

| source | version or pin | license | use in these files |
|---|---|---|---|
| Taskmaster-2 | commit `d92cb6af` | CC BY 4.0 | service dialogue turns |
| MultiWOZ 2.2 | commit `fe0c8e65` | MIT license in the pinned upstream repository | service dialogue turns |
| ABCD | v1.1, commit `6b8700ce` | MIT | customer-service dialogue turns |
| STAR | commit `30589750` | MIT | dialogue turns and wizard-style replies |
| Persona-Chat | upstream archive with license pin `a29567f7` | CC BY 4.0 | social dialogue turns |
| SODA | commit `fdc848ab` | CC BY 4.0 | short social dialogue turns |
| BlendedSkillTalk | pinned archive SHA-256 starting `5fbed006` | CC BY 4.0 | short social dialogue turns |
| Vertanen 2025 AAC release | Zenodo record 23565608 | CC BY 4.0 | corrected Turk, COMM2 and IMaGine training messages |
| GSM8K train | commit `740312ad` | MIT | replay prompts in existing general replay rows |
| OpenAssistant oasst2 | commit `179dd21f` | Apache 2.0 | replay prompts in existing general replay rows |
| project-written instruction replay prompts | revision 2 rule prompts and revision 1 plain prompts | CC0 1.0 | rule, spelling, acronym and letter-list prompts |
| base model outputs | revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631` | OpenMDW 1.1 for the model | generated replay and instruction answers |
| OpenAI `text-davinci-002` | upstream SODA generation | upstream source terms | generated some upstream SODA source text before this project downloaded it |
| Ollama `llama4:maverick` | upstream Vertanen 2025 corrections and concise rewrites | upstream source terms | generated corrected or concise upstream AAC text before this project downloaded it |

The last two rows are upstream generation facts that predate this project. This project used the pinned base model through vLLM for its own replay and instruction answers.

The typing file's measured source counts are 4,356 Taskmaster-2 rows, 2,666 ABCD rows, 2,250 MultiWOZ rows, 1,770 STAR rows, 1,316 Persona-Chat rows, 928 SODA rows, 324 IMaGine rows, 307 Turk rows, 214 BlendedSkillTalk rows and 205 COMM2 rows.

## Filtering and construction

The typing rows were sampled from a 200,000-row intermediate build made with data version 3, long-target restoration, a 0.28 long-target share and rejection of manually labeled bad readmitted long rows. The intermediate build's SHA-256 was `475dee54c6a16929aadfb50e961c6b34e787c2767ac5bcf864f81976760d4436`. The sampler used seed 20261211 and deterministic cell-stratified sampling, then a seeded shuffle.

The output typing file has 4,013 rows with targets of at least 13 words, a long-row share of 27.9925 percent. Its input-form counts are 8,928 clean rows, 3,255 word-slot rows, 1,730 keyboard-typo rows, 216 doubled-letter rows and 207 skipped-letter rows.

The instruction replay prompts are project-written synthetic prompts: 1,400 rule prompts, 44 letter-list prompts, 42 acronym prompts and 42 spelling prompts. The base model answered rule prompts up to three times and plain prompts up to two times at temperatures 0.0 and 0.7, with thinking disabled and at most 1,024 new tokens. Answers were kept only when deterministic checks passed. Generation dropped candidates for rule failure, length-cap truncation, excessive rendered length or repeated 8-gram loops. The final accounting is 1,447 kept answer rows and 81 dropped prompt records.

The assembled tail has 14,336 typing rows and 2,048 replay rows. The replay block contains 1,300 verified rule rows, 127 plain rows, 256 long existing replay rows and 365 ordinary existing replay rows. Every optimizer update is laid out as 8 typing rows in the first microbatch and 6 typing rows plus 2 replay rows in the second microbatch. No rendered row exceeds 1,024 tokens.

## Contamination exclusions

The typing sampler applied two exclusion files before sampling: 4,784 dialogue keys and 7,190 normalized target texts. Those lists cover the parent-unseen validation sets and the earlier validation construction. Target normalization lowercases text, turns Unicode punctuation and symbols into spaces, and collapses whitespace. An independent checker found zero overlapping dialogue keys, zero overlapping normalized targets and zero duplicate row IDs in the typing file.

The v3 parent mixture used test-aware decontamination. Its comparison set held 9,001 normalized evaluation target strings from dev, Taskmaster-1 test, Taskmaster-3 test, IMaGine test, uncorrected Turk, corrected Turk and the reconstructed Taskmaster-1 comparison slice. The build removed an exact normalized target copy when the target had at least four words, or when a contextless row had a target of at least two words. That rule left short formulaic exact overlaps in the parent file. A remaining overlap below means that an evaluation row's normalized target exactly matches at least one parent training row:

| panel | evaluation rows with remaining exact target overlap | unique normalized targets | composition by normalized word count |
|---|---:|---:|---|
| dev | 0 of 500 | 0 | none |
| Taskmaster-1 test | 1,609 of 8,552 | 358 | 703 one-word, 906 contextual two-to-three-word |
| Taskmaster-3 test | 93 of 503 | 42 | 47 one-word, 46 contextual two-to-three-word |
| IMaGine test | 57 of 566 | 44 | 19 one-word, 38 contextual two-to-three-word |
| uncorrected Turk | 23 of 253 | 19 | 11 one-word, 12 contextual two-to-three-word |
| corrected Turk | 24 of 253 | 19 | 11 one-word, 13 contextual two-to-three-word |
| reconstructed tm1-cai | 187 of 634 | 54 | 116 one-word, 71 contextual two-to-three-word |

These counts measure exact overlap only and leave near duplication unmeasured. They are a limitation of the parent mixture and mean the test was not untouched.

The tail assembler applied the same exclusions to typing candidates, generated replay candidates and existing replay candidates. It removed 113 existing-replay candidates through those exclusions, 182 degenerate-loop rows, 59 nonfinal-loop rows and 29 rows in the general-check overlap review set. The final independent scan of all 16,384 assembled rows found zero dialogue overlaps and zero normalized target-text overlaps against those lists.

AAC test splits, the model-augmented Turk variant, DailyDialog, Enron and the two imagine language-model test files excluded by the upstream license grant are not training sources. SGD, MultiDoGO and EmpatheticDialogues are not present in the measured typing-file source distribution.

## Integrity

`manifest.json` is the authoritative index for the repository files and this card. It lists each file's byte count, row count where applicable and SHA-256. Check hashes before use. JSONL files are UTF-8 encoded, one JSON object per line.

The central training-file hashes are:

| file | SHA-256 |
|---|---|
| `parent/train.jsonl` | `58db44304b5758eddb76caff94508bac88ba1c521ab8b00b39b0f230985f7438` |
| `replay/general-sd.jsonl` | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| `tail/tail.jsonl` | `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73` |

The corrected Turk panel is labelled against the v3 parent training files. Its SHA-256 is `5ad71d1dea54044d5767813de8c12431946ac6027a0bf015a2a8cc42b5c76e79`. Rebuilding the same target rows without training labels gives a different file hash because only the wording and near-duplicate labels change.

## Limitations

This dataset does not include the evaluation servers, model weights or interface code. Rows are research data for training and auditing a text-prediction adapter. They are not clinical guidance, and the resulting model is not a medical device.
