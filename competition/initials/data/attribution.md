# Data sources and changes

This directory builds training and evaluation rows from public dialogue and message corpora. The exact URLs, revisions, file sizes and SHA-256 hashes are in `sources.lock`.

## Base model and tokenizer

- **NVIDIA Nemotron 3.5 Bolt-E2B BF16**, NVIDIA, OpenMDW-1.1, revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631`. Use of the model is governed by the OpenMDW License Agreement, version 1.1. The model was post-trained on Google Gemma 4, and use of the Google Gemma 4 model is governed by the Apache License, Version 2.0. The tokenizer files are used only to measure rendered row length and validate the chat template.

## Training text

- **Taskmaster-2**, Google, CC BY 4.0. Used for service dialogue turns outside the movie-ticket domain. The movie-ticket file is excluded so Taskmaster-3 remains a fresh domain; the excluded dialogue count is printed in the manifest. Turns are normalized only by collapsing whitespace. Dialogue identifiers, instructions and turn order are retained in metadata.
- **Persona-Chat**, ParlAI upstream, CC BY 4.0. The file `train_both_original.txt` inside the pinned archive is used. Numbered exchange lines are converted to alternating turns. Persona description lines are not written as conversation turns.
- **MultiWOZ 2.2**, MIT. The pinned upstream repository carries the license file and the pinned MultiWOZ 2.2 readme states no separate dataset licence. The upstream train shards are used. Both user and system turns can be targets; service combinations are retained as scenario metadata.
- **ABCD**, ASAPP Research, MIT. Only the train split is used. Customer and agent text turns can be targets; action events are not dialogue turns.
- **STAR**, Rasa Technologies, MIT. User utterances, wizard utterances and wizard-selected suggestions can be targets; instructions and database events are not dialogue turns.
- **Schema-Guided Dialogue (SGD)**, Google, CC BY-SA 4.0. Used only when the version-two build is run with `--include-sgd`. Both user and system turns can be targets. Because this source is share-alike, publishing derived SGD training rows requires the same licence terms for those rows.
- **MultiDoGO**, AWS, CDLA-Permissive 1.0. Used only when the version-two build is run with `--include-multidogo`. Annotated train customer turns are joined back to their full unannotated conversations by conversation UUID and turn number; only conversations that join are used. Rows are dropped when the target or context contains a run of nine or more digits, an SSN-like or card-like digit pattern, or an email address.
- **Vertanen 2025 AAC release**, Keith Vertanen, CC BY 4.0, Zenodo record 23565608. The corrected Turk train dialogues, corrected and concise COMM2 sets and corrected IMaGine train messages are used. The upstream release used `llama4:maverick` for corrections and concise rewrites before this project downloaded it. Turk test dialogues and IMaGine test sentences are excluded and checked in the manifest. The model-augmented Turk variant is not used. `daily.zip` is not used because DailyDialog remains CC BY-NC-SA.
- **EmpatheticDialogues**, ParlAI upstream, CC BY 4.0. Used only when the version-two build is run with `--include-empathetic`; it is off by default because the older standalone copy carries a conflicting CC BY-NC 4.0 license.
- **BlendedSkillTalk**, ParlAI upstream, CC BY 4.0. Short train turns are used.
- **Vertanen and Kristensson "imagine" corpus**, CC BY 4.0. The original `sent_train_aac.txt` remains the evaluation comparison and is superseded in version-two training by the corrected 2025 IMaGine train release. Test sentences are evaluation-only.
- **SODA**, AllenAI, CC BY 4.0. A deterministic subset of the train split is used, limited to turns of at most ten words. SODA was machine-generated upstream with OpenAI `text-davinci-002` before this project downloaded it. Speaker names are reduced to writer and partner roles.
- **OpenAssistant oasst2**, Apache 2.0. English, non-deleted, human-written, review-passed messages are written to `general.jsonl` for general-skills training. Rank-0 first replies are selected first, then rank-0 second-turn replies with their earlier turns as context, then rank-1 first replies. Replies are limited to 300 whitespace-delimited words. Rows are dropped when any message in the chain has a detoxify score of at least 0.5 or the rendered conversation exceeds the recipe length of 1024 tokens. Rows are checked against the held-out general prompts and the Spanish evaluation trees. The pinned oasst1 files are read only to reproduce that Spanish tree exclusion; oasst1 is not a training source.

## Replay prompts and generated rows

- **OpenAssistant oasst2**, Apache 2.0. `distill_prompts.py` reuses the same selected conversations as `general.jsonl` but writes only the turns before the selected reply. Those prompts carry no human-written answer.
- **GSM8K train**, MIT. Two thousand train questions carry the same numeric-only instruction as the arithmetic evaluation prompts, and two thousand disjoint train questions carry no format instruction. GSM8K test rows remain evaluation-only.

`self_distill.py` answers this prompt pool with the pinned base model at temperature zero and thinking disabled. It drops truncated, empty, thinking-tagged and over-length answers. The resulting `general-sd.jsonl` rows are generated model text, not human-written source text; their metadata keeps the prompt source licences: oasst2 Apache 2.0 and GSM8K MIT. When a generated file is supplied to the main build by pinned URL and SHA-256, the build copies it byte-for-byte as `general-sd.jsonl`, derives the deterministic pilot5 and pilot20 splits, and records the URL in the manifest.

## Evaluation-only text

- **Taskmaster-1 self-dialogues**, Google, CC BY 4.0. Only dialogue identifiers in the upstream test file are used.
- **Taskmaster-3**, Google, CC BY 4.0. A deterministic set of whole dialogues supplies at least 500 sealed user turns.
- **"imagine" official test**, CC BY 4.0. `sent_test_aac.txt` is used. The two files excluded from the site's CC BY grant, `lm_test_switch.txt` and `lm_test_comm.txt`, are not downloaded or used.
- **EdAcc**, CC BY-SA 4.0. Not assembled in this build: the available distribution packages large audio shards rather than a small text-only artifact, and turn order could not be verified within the cache limit.

## General-skills prompts

- **GSM8K**, MIT. Four hundred test questions are arithmetic prompts with gold final numbers. Two hundred more omit the numeric-only instruction and are scored on the last number in the reply.
- **QASC**, AllenAI, CC BY 4.0. Four hundred validation questions are short-knowledge prompts with gold answer text.
- **IFEval**, Google, Apache 2.0. Two hundred ninety-eight prompts whose constraints are implemented exactly by the deterministic checker are used for instruction following.
- **Function-argument prompts**, written for this project and dedicated with CC0 1.0. One hundred fixed prompts ask for JSON arguments and carry hand-written gold objects. Thirty native tool-call prompts carry gold function names and arguments.

## Transformations

The target text is otherwise unchanged. Version-two training rows use turns from both speakers for service corpora, with the target speaker always rendered as B in the prompt. Seventy percent of rows use the first sentence of the turn as the target; the remaining rows use the whole turn. Earlier context always retains whole turns. Service-corpus agent rows are capped at 35% of each corpus pool by stable hash. One-word targets are kept when they have context, except disfluencies; contextless one-word rows are dropped. Exact prompt-target duplicates are removed. Scorer-normalized targets are limited to five copies when longer than four words and fifteen copies at four words or fewer by default; `--short-repeat-cap` changes the short-target limit.

Version-two input forms are deterministic: 62% clean letters, 23% word slots, 12% Gaussian keyboard typos and 3% skipped or doubled letters. Gaussian keyboard typos use the 30-key layout from Cai et al. 2022 with sigma 0.3 and preserve token count. Test panels keep their original whole-turn targets and clean or per-letter-error inputs.

Rows marked `repeated` exactly match training or replay text after lowercasing, punctuation removal and whitespace collapsing. Rows marked `new` do not. Near duplicates use token containment against training and replay text.

## Excluded sources

DailyDialog and the Enron validation set are not used in training. DailyDialog carries non-commercial terms, and Enron is reserved for separate evaluation work. The model-augmented Turk variant and all AAC test splits are excluded.
