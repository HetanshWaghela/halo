# fewkeys integration

This integration connects fewkeys to the first-letter model through a local OpenAI-compatible `llama-server`. fewkeys is upstream `munimtechnologies/fewkeys` at commit `9a86850e6f99fdaaa9b27076b4b9aa6934a54e80`, licensed Apache-2.0. The licence permits this published patch; upstream copyright and licence notices must stay with the patched file.

The patch keeps the local safety behaviour explicit:

- choosing a suggestion only fills an editable preview; speech happens only after the Speak button;
- if the letters change while a request is running, the late reply is discarded instead of replacing the visible list;
- the preview box is always editable, so literal typing is always available;
- urgent and everyday phrases remain fewkeys' local built-in list and do not use the model.

The model request uses `common.prompt.build_prompt`, one user message, temperature 0.7, top-p 0.9, at most 40 new tokens, seed 42, and thinking disabled. `--draws` sets the batched draw count. The batched draws replace fewkeys' repeated sampling rounds, so the integration makes one server request per expansion by default. At most three suggestions are shown. Compact input such as `iwsw` is sent as `i w s w`; compact digit runs stay together, apostrophes are ignored, and punctuation tokens are preserved. Model candidates are checked against the shared letter rule, including split contractions and punctuation tokens. fewkeys' local phrase lookup keeps its upstream matching behaviour.

## Apply the patch

From a directory outside the Halo checkout:

```bash
git clone https://github.com/munimtechnologies/fewkeys.git
cd fewkeys
git checkout 9a86850e6f99fdaaa9b27076b4b9aa6934a54e80
git apply /path/to/halo/competition/initials/integrations/fewkeys/fewkeys-openai.patch
```

The patched program imports `competition.initials.integrations.fewkeys.initials_client`, so run it with the Halo checkout on `PYTHONPATH`:

```bash
cd /path/to/halo
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Run the model and the app

Put `llama-server` on `PATH`, then serve a GGUF file:

```bash
bash /path/to/halo/competition/initials/integrations/fewkeys/serve-model.sh /path/to/model.gguf
```

The script listens on port 8899 with 4 threads, an 8192-token context and 8 parallel slots. llama.cpp divides the context across slots, so the defaults give 1024 tokens per slot. `PORT`, `THREADS`, `PARALLEL` and `CTX_SIZE` override those values. Set `LOCK_FILE` to run through `flock` on a shared machine:

```bash
LOCK_FILE=/data/home/r3-heavy.lock bash /path/to/halo/competition/initials/integrations/fewkeys/serve-model.sh /path/to/model.gguf
```

Start fewkeys from the patched checkout:

```bash
python3 fewkeys.py \
  --openai-url http://127.0.0.1:8899 \
  --model initials --draws 4 --bank /tmp/fewkeys-phrases.json \
  serve --port 8765
```

Open `http://127.0.0.1:8765/`. For eight draws, start it with `--draws 8`; the server must have at least eight parallel slots.

## Checks and timing

From the Halo checkout:

```bash
python3 -m unittest competition.initials.integrations.fewkeys.test_integration
```

From the patched fewkeys checkout:

```bash
python3 -m unittest test_fewkeys.py test_turkbench.py test_release.py test_correct_turk.py test_tdc_results.py
```

Measure last-key-to-list time through the running fewkeys HTTP interface:

```bash
python3 -m competition.initials.integrations.fewkeys.measure_latency \
  --url http://127.0.0.1:8765 --repetitions 12 \
  --output /path/to/latency.json
```

The script writes the fixed request rows, per-request seconds, median, interpolated p95, suggestion counts and the CPU name. It performs two uncounted warm-up requests first.
