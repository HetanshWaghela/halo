# Evaluation

Offline evaluation and reference systems for first-letter typing. The runner uses only prepared, hash-checked input files. It does not download data.

## Prepare inputs

`prepare.py` reads the data build manifest. Training files in that manifest are ignored; test and dev files are copied into the evaluation cache and their SHA-256 hashes are checked. The Taskmaster-1 test file is published inside the cache as the `public-v1` split.

```bash
python -m evaluation.prepare \
  --manifest /path/to/processed/manifest.json \
  --cache /path/to/evaluation-cache
```

The command writes `<cache>/prepared.json` and `<cache>/inputs/<split>.jsonl`. Turk Dialogues is deliberately separate as `turk-optional` when that input exists.

## Run a model

With a server already running:

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 \
python -m evaluation.run --model MODEL_OR_ADAPTER --seed 42 --split public-v1 \
  --cache /path/to/evaluation-cache
```

Without `VLLM_SERVER_URL`, the runner starts `vllm serve` itself. For a LoRA adapter:

```bash
python -m evaluation.run --model /path/to/adapter --base-model BASE_MODEL \
  --seed 42 --split public-v1 --cache /path/to/evaluation-cache
```

The equivalent documented server launch is:

```bash
vllm serve BASE_MODEL --revision a72c56a64fbff24246ca8ffb44e7e445c1d08631 \
  --tokenizer-revision a72c56a64fbff24246ca8ffb44e7e445c1d08631 \
  --host 127.0.0.1 --port 8000 \
  --enable-lora --max-lora-rank 64 --lora-modules initials=/path/to/adapter \
  --logprobs-mode raw_logprobs
```

Every request uses 8 draws, temperature 0.7, top-p 0.9, and `chat_template_kwargs={"enable_thinking": False}`. The token cap is row-dependent: `max(40, letter symbols + extra digit characters + 16)`, and each row's value is stored in `per-item.jsonl` while `summary.json` records the rule with the minimum, median and maximum used.

Candidate scoring under the adapter is opt-in: it runs when `--rank` is `logprob`, `logprob-norm`, `freq-logprob` or `mix`, or when `--score-candidates` is passed (`--score-base` implies it). A candidate log-probability is the log-probability of the canonical candidate string exactly as it appears in `per-item.jsonl`, tokenized after the rendered prompt; it is not a sum over the draws that produced the candidate.

`--rank seqlogprob` does not use that second pass. The sampling request asks for the sampled token ids and per-token log-probabilities, sums them for each draw, deduplicates draws by token ids, and log-sum-exps the distinct sequences that normalize to one candidate. The end-of-turn token is part of a sequence when generation stops on it. `per-item.jsonl` stores the result as `seqlogprob` and the distinct-sequence count as `sequence_count`. `--rank seqlogprob-mix` orders by `log(count / total) + mix_weight * seqlogprob`.

`scripts/rerank_offline.py` reranks saved `scored-items.jsonl` files. It refuses input in which no row has any collected log-probability score, excludes and counts rows missing the score family being ranked, and reads both second-pass `logprob` fields and single-pass `seqlogprob` fields.

These modes require vLLM's `raw_logprobs` mode, so raw model log-probabilities are still used when temperature, top-p, top-k or `--min-p` change sampling. The runner checks `/server_info` unless the mode is declared; because that is a vLLM development endpoint, an externally launched server can instead be declared with `--server-logprobs-mode raw_logprobs`. Any other logprobs mode is refused. `decode=regex` is refused with these modes because vLLM applies structured-output masks to the logits before the sampler computes raw log-probabilities. `--min-p` is also accepted as a sampler option.

Wording and near-duplicate labels are recomputed row by row against the training files passed with `--training-file` (repeatable), and `panel-manifest.json` in the output directory records those files with their SHA-256 hashes, plus the recipe passed with `--training-recipe` or an explicit unknown-recipe note.

The runner writes `per-item.jsonl` before scoring, then `scored-items.jsonl` and `summary.json` under `results/<split>/<model>/seed-<seed>/` unless `--output-dir` is given.

## Repair evaluation

`--repair-sim strategy1` types one more letter of the leftmost wrong word at each step. The model input renders that partial spelling as one word-slot token, matching the training data. `--repair-words` instead reveals the whole wrong word in one step. It remains available as a generalization probe, but a revealed alphabetic word longer than 4 letters is outside the training distribution because training slots cap a partial spelling at 4 letters.

## Fresh items

Input JSONL rows have `id`, `history` and `sentence`. History turns are `[speaker, text]` pairs already labelled `A` and `B`; the writer is `B`.

```bash
python -m evaluation.fresh --dialogs NEW.jsonl --seed 24
```

This writes `results/fresh/seed-24/model-input.jsonl`, `hidden-answers.jsonl` and `manifest.json`. Score the input with `--answers results/fresh/seed-24/hidden-answers.jsonl`.

## Reference systems

Train the trigram system, then evaluate it:

```bash
python -m evaluation.baselines.trigram train \
  --input TRAIN.jsonl --output trigram.json.gz
python -m evaluation.baselines.trigram evaluate \
  --model trigram.json.gz --items ITEMS.jsonl --output-dir OUT --label trigram-training-pool
```

The word keyboard has the same two commands in `evaluation.baselines.word_keyboard`. It reports actions and suggestions read. `evaluation.baselines.literal` measures full-text typing effort. `evaluation.baselines.phrase_list` scores the fixed saved-phrase list. `evaluation.interaction` applies the first-letter effort rules to stored predictions. A hit in the visible three costs the letter keys, one request and one selection. On a miss, those letters and the request are already spent and every remaining character is completed in place; the simulator does not assume an unrecorded second model reply.

## Aggregation and general skills

```bash
python -m evaluation.aggregate \
  --results RESULT_DIR_OR_JSONL [...] --output-dir OUT \
  --tuned TUNED_SYSTEM_NAME --reference BASE_SYSTEM_NAME
python -m evaluation.general \
  --input GENERAL.jsonl --base-model BASE --tuned-model TUNED --output-dir OUT
```

Aggregation averages seeds within an item and uses a fixed-seed bootstrap over whole conversations. For first-letter systems, pass the interaction output (`interaction-items.jsonl`) so the table carries both exact metrics and effort. The general check is greedy and fails when any category drops by more than 2 points.

## Stand-in servers

Unit tests use the deterministic standard-library server:

```bash
python -m evaluation.mock_server --port 8765
```

A small local GGUF can be served for end-to-end tests with:

```bash
flock /data/home/r3-heavy.lock llama-server \
  --model /path/to/model.gguf --host 127.0.0.1 --port 8899 \
  --threads 2 --ctx-size 8192 --parallel 8
```

`--parallel 8` is required because one evaluation request asks for 8 draws.
