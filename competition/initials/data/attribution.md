# Data sources and changes

This directory builds training and evaluation rows from public dialogue and message corpora. The exact URLs, revisions, file sizes and SHA-256 hashes are in `sources.lock`.

## Training text

- **Taskmaster-2**, Google, CC BY 4.0. Used for service dialogue turns outside the movie-ticket domain. The movie-ticket file is excluded so Taskmaster-3 remains a fresh domain; the excluded dialogue count is printed in the manifest. Turns are normalized only by collapsing whitespace. Dialogue identifiers, instructions and turn order are retained in metadata.
- **Persona-Chat**, ParlAI upstream, CC BY 4.0. The file `train_both_original.txt` inside the pinned archive is used. Numbered exchange lines are converted to alternating turns. Persona description lines are not written as conversation turns.
- **MultiWOZ 2.2**, Apache 2.0 by the dataset card; the upstream repository also carries an MIT license file. Both readings are recorded in `sources.lock`. The upstream train shards are used. User turns are the writer turns; service combinations are retained as scenario metadata.
- **Vertanen and Kristensson "imagine" corpus**, CC BY 4.0. Only `sent_train_aac.txt` is used for training. Each message has no conversation history.
- **SODA**, AllenAI, CC BY 4.0. A deterministic subset of the train split is used and capped at one quarter of the final training rows. Speaker names are reduced to writer and partner roles. Rows with targets over 35 scorer-normalized words are excluded.
- **OpenAssistant oasst1**, Apache 2.0. English, non-deleted, human-written rank-0 assistant replies to root prompter messages are written to `general.jsonl` for general-skills training. Replies are limited to about 300 whitespace-delimited words. Rows are checked against the held-out general prompts and the Spanish evaluation trees.

## Evaluation-only text

- **Taskmaster-1 self-dialogues**, Google, CC BY 4.0. Only dialogue identifiers in the upstream test file are used.
- **Taskmaster-3**, Google, CC BY 4.0. A deterministic set of whole dialogues supplies at least 500 sealed user turns.
- **"imagine" official test**, CC BY 4.0. `sent_test_aac.txt` is used. The two files excluded from the site's CC BY grant, `lm_test_switch.txt` and `lm_test_comm.txt`, are not downloaded or used.
- **EdAcc**, CC BY-SA 4.0. Not assembled in this build: the available distribution packages large audio shards rather than a small text-only artifact, and turn order could not be verified within the cache limit.

## General-skills prompts

- **HuggingFaceH4 instruction dataset**, Apache 2.0. One hundred human-written instruction prompts are used. The reference completions distributed with that evaluation file are not copied.
- **QASC**, AllenAI, CC BY 4.0. One hundred train questions are reformatted as short-knowledge prompts. Answer keys and supporting facts are not copied.
- **GSM8K**, MIT. One hundred training questions are reformatted as arithmetic prompts.
- **Function-argument prompts**, written for this project and dedicated with CC0 1.0. One hundred fixed prompts ask for JSON arguments. Their reference answers are intentionally blank until filled by the model-serving script.

## Transformations

The target text is otherwise unchanged. Each first-letter row stores the source, licence, dialogue group, split, clean letters, applied input noise, wording label and panel. Training input noise is deterministic: 65% clean, 20% one neighbouring-key, skipped-letter or doubled-letter error, and 15% an extra letter or one spelled-out word. Test copies at 3%, 7% and 13% per-letter error rates are separate files. Punctuation and casing are not corrected. Exact prompt-target duplicates are removed and each scorer-normalized target is limited to five copies in the training build.

Rows marked `repeated` exactly match training text after lowercasing, punctuation removal and whitespace collapsing. Rows marked `new` do not. Near duplicates use token Jaccard similarity of at least 0.8 against training text.

## Excluded sources

Turk Dialogues, COMM2, DailyDialog, EmpatheticDialogues and the Enron validation set are not used in training. The first two have unclear derivative terms for this use, DailyDialog and EmpatheticDialogues carry non-commercial terms, and Enron is reserved for separate evaluation work.
