# Friday runbook

This runbook is the exact Friday operating sequence for branch `r10-friday`. No GPU job has been launched while preparing it. Every cost figure is a planning cap or an estimate; the billing JSON under `/mnt/halo/billing/` is the measurement.

One integration limit is explicit: the merged code cannot put the base-answer job and the scale/pool grid in one vLLM server process. The scale and pool entries do share one warm vLLM session inside `friday-gpu1-scale-pools`; the base answers use the separate warm session inside `modal_replay_answers.py`.

## Fixed names and hashes

Run every command from the repository root:

```bash
cd /Users/Hetansh/halo-comp/research-r10/integrate/repo
```

Use this Python for local validation because the host `python3` does not have the Modal or test dependencies:

```bash
PY=/Users/Hetansh/halo-comp/research-r10/fsa-merge/.venv/bin/python
```

| name | value |
|---|---|
| parent adapter | `/mnt/halo/checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252` |
| parent adapter weight sha256 | `5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0` |
| replay prompt sha256 | `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41` |
| typing file sha256 | `e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5` |
| existing replay sha256 | `af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232` |
| base-answer run | `friday-replay-base` |
| GPU 1 grid run | `friday-gpu1-scale-pools` |
| GPU 2 smoke run | `friday-gpu2-beam-smoke` |
| GPU 2 merged run | `friday-gpu2-beam` |
| tail training run | `friday-instruction-tail` |
| tail screen run | `friday-tail-screens` |
| arm-A training source commit | `3c2447e617c9976f7a706904ef933bcc81dd4a4e` (`r10-friday-tail`) |
| GPU 1 and GPU 2 launch source commit | `8bd3d26824eeb5407e269bce218633e65b8efa1e` (`r10-friday-gpu`) |
| teacher gate run | `teacher-gate-r10-v1` |

The pool artifact tag is:

```text
initials-v3-checkpoint-13252-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3
```

The exact-search gate artifact tag is:

```text
initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3
```

The tail screen tags are:

```text
initials-v3-checkpoint-13252-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3
friday-instruction-tail-checkpoint-512-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3
friday-instruction-tail-checkpoint-1024-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3
```

## 08:00 CPU checks and volume bootstrap

The worktree must be clean before the KL-rescue launcher will run. The Friday training launchers also read the committed checkout, so commit the runbook and grid changes before the first Modal command.

```bash
git status --porcelain
```

Run the static grid checks. They parse every grid, expand duplicate-sensitive output tags, resolve repository paths, verify every validation-panel sha256 against `validation-panels.manifest.json`, check that the first 300 rows of `gate600u` are byte-identical to `gate300u`, and check the Friday entry shapes.

```bash
mkdir -p ../out/friday-static-checks
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/adapter-scale-round10.grid.json \
  --kind scale \
  --json-out ../out/friday-static-checks/adapter-scale-round10.check.json
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/friday-beam-smoke-round10.grid.json \
  --kind beam-smoke \
  --json-out ../out/friday-static-checks/friday-beam-smoke-round10.check.json
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/friday-beam-merged-round10.grid.json \
  --kind beam-merged \
  --json-out ../out/friday-static-checks/friday-beam-merged-round10.check.json
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/friday-tail-screen-round10.grid.json \
  --kind tail-screen \
  --json-out ../out/friday-static-checks/friday-tail-screen-round10.check.json
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/friday-tail-confirm-512-round11.grid.json \
  --kind tail-confirm \
  --json-out ../out/friday-static-checks/friday-tail-confirm-512-round11.check.json
$PY -m competition.initials.scripts.check_friday_grids \
  --grid competition/initials/evaluation/grids/friday-tail-confirm-1024-round11.grid.json \
  --kind tail-confirm \
  --json-out ../out/friday-static-checks/friday-tail-confirm-1024-round11.check.json
```

The accepted output lines are:

```text
valid grid=competition/initials/evaluation/grids/adapter-scale-round10.grid.json kind=scale entries=11 covered_rows=3175 search_upper_bound=None
valid grid=competition/initials/evaluation/grids/friday-beam-smoke-round10.grid.json kind=beam-smoke entries=1 covered_rows=5 search_upper_bound=5
valid grid=competition/initials/evaluation/grids/friday-beam-merged-round10.grid.json kind=beam-merged entries=11 covered_rows=3053 search_upper_bound=3955
capability_search_upper_bound=2655
valid grid=competition/initials/evaluation/grids/friday-tail-screen-round10.grid.json kind=tail-screen entries=3 covered_rows=9072 search_upper_bound=None
valid grid=competition/initials/evaluation/grids/friday-tail-confirm-512-round11.grid.json kind=tail-confirm entries=6 covered_rows=0 search_upper_bound=None
valid grid=competition/initials/evaluation/grids/friday-tail-confirm-1024-round11.grid.json kind=tail-confirm entries=6 covered_rows=0 search_upper_bound=None
```

The confirmation grids report zero covered rows because the static row count covers typing panels only. Each confirmation entry still runs the full 1,428-row general panel.

Upload the pinned typing file. The `/longdata` directory does not exist before this command; Modal creates it.

```bash
modal volume put initials-halo-runs \
  /Users/Hetansh/halo-comp/data-friday/friday-typing-14336-u.jsonl \
  /longdata/friday-typing-14336-u.jsonl
mkdir -p ../out/friday-volume-checks
modal volume get initials-halo-runs \
  /longdata/friday-typing-14336-u.jsonl \
  ../out/friday-volume-checks/friday-typing-14336-u.jsonl
shasum -a 256 ../out/friday-volume-checks/friday-typing-14336-u.jsonl
```

The hash command must print `e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5`. Do not pipe stdout from `modal volume get` into `shasum`; download the file first and hash the downloaded bytes.

A person must read `/Users/Hetansh/halo-comp/research-r10/replayfix/out2/prompt-sample-30.jsonl` before the 09:00 answer spend. A wrong-speaker prompt, a rule that cannot be satisfied, or evaluation wording in a prompt blocks GPU 1.

Materialize the four scaled adapters in the shared volume. The CPU Modal helper reads only the pinned parent adapter and writes `/mnt/halo/adapters/round10/scale-adapters.manifest.json` plus the four adapter directories.

```bash
mkdir -p ../out/friday-guarded
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/scale-adapters.log \
  run competition/initials/scripts/modal_scale_adapters.py \
  --expected-input-weight-sha256 5f10b98083f5491228872d306c53e8152a34a576d58b224130c532b094e8a8b0
```

Stop condition: a parent-hash mismatch, an incomplete existing output, or a differing existing output stops the command. Do not delete an existing scaled adapter unless its receipt and input hash have been inspected.

## GPU 1 at 09:00

### Base answers for the replay prompts

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/base-answers.log \
  run --detach competition/initials/scripts/modal_replay_answers.py \
  --run-name friday-replay-base \
  --prompt-sha256 d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41
```

Reads:

- the regenerated rule and plain prompts, rebuilt in the Modal container and required to hash to `d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41` before the server starts;
- `/mnt/halo/data-cache/raw/nemotron-tokenizer/`;
- the base model `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` at revision `a72c56a64fbff24246ca8ffb44e7e445c1d08631`.

Writes under `/mnt/halo/instruction-replay/friday-replay-base/`:

- `instruction-replay-answers.jsonl`;
- `instruction-replay-answers-dropped.jsonl`;
- `instruction-replay-answers.manifest.json`;
- `replay-answers-summary.json`;
- prompt-build, server and answer logs.

Cost: the estimate is 15 to 20 minutes, $1.12 to $1.47. The Modal timeout is 90 minutes, a hard cost ceiling of about $6.44 at $4.29 per H100-hour.

Stop conditions:

- the rebuilt prompt hash differs from the pinned value;
- more than 10 percent of answer candidates hit the length cap in `instruction-replay-answers.manifest.json` under `verification.candidate_drops.length_cap` divided by `verification.candidates`;
- the full run does not write 1,528 answer rows plus dropped rows accounting for all 1,528 prompts.

### Scaling screens and student pools

Launch this grid after the adapter materialization command has finished. It can run in parallel with the base-answer job if Modal capacity allows; it does not read the answers.

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/gpu1-scale-pools.log \
  run --detach competition/initials/scripts/modal_serve.py \
  --mode grid \
  --grid competition/initials/evaluation/grids/adapter-scale-round10.grid.json \
  --run-name friday-gpu1-scale-pools \
  --hard-cap-minutes 55
```

Reads:

- the parent adapter and the four materialized adapters;
- the v3 processed-data cache;
- the pinned validation files `gate600u.jsonl` and `gate300-aac.jsonl` from the repository copy mounted at `/workspace`.

Writes `/mnt/halo/results/friday-gpu1-scale-pools/grid-summary.json`, one output directory per grid entry, and a `grid-friday-gpu1-scale-pools-*.json` billing record. The teacher-pool artifact is:

```text
/mnt/halo/results/friday-gpu1-scale-pools/initials-v3-checkpoint-13252-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl
```

The seen-AAC pool artifact is:

```text
/mnt/halo/results/friday-gpu1-scale-pools/initials-v3-checkpoint-13252-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3/gate300-aac/scored-items.jsonl
```

Cost: the cold-cache first-run planning case is 1,628.28 seconds, 27.14 GPU-minutes and $1.94. The warm-cache comparison is 997.19 seconds, 16.62 GPU-minutes and $1.188 when the data and vLLM fixed costs are not paid. Do not treat 997 seconds as the expected first-run cost. The GPU 1 planning cap is $3.50. The launch passes `--hard-cap-minutes 55`: inside the job the loop stops before the next row, panel or entry once 55 minutes have elapsed, kills an in-flight panel command, writes completed entries plus `grid-stopped.json`, and exits nonzero. Keep the human stop near 49 minutes as the earlier operating stop, and stop if any scale adapter fails `adapter_config.json` validation; do not substitute a new scale point during the run.

Decision use: the best scale point is only a floor measurement. It is adopted alone only if its instruction drop is at most 3.0 points and dev typing loss is at most 1.0 point.

## Tail arm A as soon as the base answers exist

Arm A trains from `r10-friday-tail` commit `3c2447e617c9976f7a706904ef933bcc81dd4a4e`. Do not change the tail assembler, its inputs, its recipe or its entrypoint in a way that changes the tail bytes. If arm A has already started from that commit, do not launch a duplicate; the command below is the pinned launch shape.

First confirm that the answer manifest is complete:

```bash
modal volume get initials-halo-runs \
  /instruction-replay/friday-replay-base/instruction-replay-answers.manifest.json -
```

Then launch the integrated validate-assemble-hash-train job:

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/tail-train.log \
  run --detach competition/initials/scripts/modal_instruction_tail.py \
  --run-name friday-instruction-tail \
  --answer-run-name friday-replay-base \
  --initial-adapter /mnt/halo/checkpoints/a31c3df9b3e1/initials-v3/checkpoint-13252 \
  --prompt-sha256 d24361f853ee83519398e415f1fb3d968630fe2e820f5d5689efc16ce837ba41 \
  --typing-path /mnt/halo/longdata/friday-typing-14336-u.jsonl \
  --existing-replay-path /mnt/halo/distill/sd-v1/general-sd.jsonl \
  --answer-sha256 f2abc0c6f3b8efb9a040ba4744036e3d274390c37885680f09b081ceefd80529 \
  --typing-sha256 e842424e70adaba81b4aeb2be75be0567729726f2fde941befb0b1cc17a99ee5 \
  --existing-replay-sha256 af40d15af19bb5617cd05d499eabdfa25990bdae9564b2520d4631c2eaab1232 \
  --expected-tail-sha256 cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73
```

Reads the answer manifest and answers, the uploaded typing file, the existing replay, `competition/initials/data/general_prompts.jsonl`, the committed unseen-validation dialogue and target exclusion files, the Nemotron tokenizer, the recipe `competition/initials/recipes/initials-v3-instruction-tail.yaml`, and the parent adapter. The recipe is 1,024 steps at learning rate `3.5e-5`, with checkpoints at 512 and 1,024. Input hashes and the dry-run tail hash are checked before training starts.

Writes:

- training checkpoints under `/mnt/halo/checkpoints/<commit-prefix>/initials-v3-instruction-tail/`;
- stable published adapters at `/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-512` and `/mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/tail.jsonl`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/tail-replay.jsonl`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/tail-loop-review.jsonl`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/tail-run-receipt.json`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/tail.manifest.json`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/published-adapters.json`;
- `/mnt/halo/instruction-tail/friday-instruction-tail/instruction-tail-summary.json`;
- complete checkpoint copies under `/mnt/halo/instruction-tail/friday-instruction-tail/checkpoints/`;
- an `instruction-tail-friday-instruction-tail-*.json` billing record.

Cost: the Modal timeout is 90 minutes, a hard cost ceiling of about $6.44. The GPU 4 planning cap for tail training, screens and one three-repeat confirmation is $8.00. Stop the arm if input validation fails, if the assembled tail hash differs from `cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73`, if `tail.manifest.json` does not report literal `over1024: 0`, or if either published adapter is missing or hash-mismatched.

### 512 and 1,024 checkpoint screens

Run the three-entry screen grid after the tail job publishes both adapters. Entry 1 is the v3-main reference needed by `decide_tail.py`; entries 2 and 3 are the two tail checkpoints.

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/tail-screens.log \
  run --detach competition/initials/scripts/modal_serve.py \
  --mode grid \
  --grid competition/initials/evaluation/grids/friday-tail-screen-round10.grid.json \
  --run-name friday-tail-screens
```

Each entry screens `val-long-u`, `val-everyday-u` and `val-short-u` at 32 draws, temperature 1.0, top-p 1.0, `filter` decode and `seqlogprob` ranking, and also runs the one-seed 298-item instruction screen. The output root is `/mnt/halo/results/friday-tail-screens/`.

Cost: GPU 4 is planned at $6.50 to $7.50 including tail training, the screens and one confirmation, with a hard planning stop at $8.00. There is no checkpoint-512 kill that saves GPU: both checkpoints come from one training job and both checkpoint screens are already in the same grid. The 512 result is a candidate, not an early-stop trigger. Kill the whole screen only for artifact failure or the billing stop.

Download the three entry artifacts for the local decision:

```bash
mkdir -p ../out/friday-tail-decision
modal volume get initials-halo-runs \
  /results/friday-tail-screens/initials-v3-checkpoint-13252-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3 \
  ../out/friday-tail-decision/reference
modal volume get initials-halo-runs \
  /results/friday-tail-screens/friday-instruction-tail-checkpoint-512-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3 \
  ../out/friday-tail-decision/tail-512
modal volume get initials-halo-runs \
  /results/friday-tail-screens/friday-instruction-tail-checkpoint-1024-filter-draws32-temperature1-topp1-rank-seqlogprob-general-instruction-data-v3 \
  ../out/friday-tail-decision/tail-1024
```

Run one screen decision over both checkpoints:

```bash
set +e
$PY -m competition.initials.scripts.decide_tail \
  --tail-entry ../out/friday-tail-decision/tail-512 \
  --tail-entry ../out/friday-tail-decision/tail-1024 \
  --reference-entry ../out/friday-tail-decision/reference \
  --general-input competition/initials/data/general_instruction_prompts.jsonl \
  --json-out ../out/friday-tail-decision/screen-decision.json \
  --text-out ../out/friday-tail-decision/screen-decision.md
code_screen=$?
set -e
```

Exit 0 means **advance to the three-repeat full general check**; it does not mean adopt. The screen passes a checkpoint only when its one-seed instruction drop is at most 4.8 points, its paired held-out-family drop is no more than v3 main's plus 1.5 points, the equal-weight typing mean is -1.0 points or better, the typing lower bound is above -2.5 points, and no typing panel is below -2.5 points. A drop of 4.01 to 4.8 is therefore not a kill; it still goes to the three-repeat check. If both checkpoints pass, the decision selects the passing checkpoint with the lower instruction drop. The long-sentence win claim requires +4.0 or more on `val-long-u` with the lower bound above zero. The claim is descriptive and stays outside the screen. `val-long-u` has 524 service rows, so treat it as a guard; it does not prove transfer to long everyday sentences.

### Three-repeat full general confirmation

If the screen exits nonzero, stop the tail. If it exits 0, read `selected_checkpoint.label` from `screen-decision.json` and launch only the matching confirmation grid. For checkpoint 512:

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/tail-confirm-512.log \
  run --detach competition/initials/scripts/modal_serve.py \
  --mode grid \
  --grid competition/initials/evaluation/grids/friday-tail-confirm-512-round11.grid.json \
  --run-name friday-tail-confirm-512
```

For checkpoint 1,024:

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/tail-confirm-1024.log \
  run --detach competition/initials/scripts/modal_serve.py \
  --mode grid \
  --grid competition/initials/evaluation/grids/friday-tail-confirm-1024-round11.grid.json \
  --run-name friday-tail-confirm-1024
```

The chosen grid evaluates the v3-main reference and the selected tail checkpoint on the full general panel at seeds 42, 17 and 73. Download the grid output, then run the shipping decision. The checkpoint-512 paths are shown; for checkpoint 1,024 replace every `confirm-512` and `checkpoint-512` string with `confirm-1024` and `checkpoint-1024`.

```bash
mkdir -p ../out/friday-tail-confirmation
modal volume get initials-halo-runs \
  /results/friday-tail-confirm-512 \
  ../out/friday-tail-confirmation/grid-512

set +e
$PY -m competition.initials.scripts.decide_tail \
  --three-repeat \
  --tail-entry ../out/friday-tail-confirmation/grid-512/friday-instruction-tail-checkpoint-512-filter-draws32-temperature1-topp1-rank-seqlogprob-data-v3 \
  --tail-entry ../out/friday-tail-confirmation/grid-512/friday-instruction-tail-checkpoint-512-filter-draws32-temperature1-topp1-rank-seqlogprob-seed17-data-v3 \
  --tail-entry ../out/friday-tail-confirmation/grid-512/friday-instruction-tail-checkpoint-512-filter-draws32-temperature1-topp1-rank-seqlogprob-seed73-data-v3 \
  --reference-entry ../out/friday-tail-confirmation/grid-512/initials-v3-checkpoint-13252-filter-draws32-temperature1-topp1-rank-seqlogprob-data-v3 \
  --reference-entry ../out/friday-tail-confirmation/grid-512/initials-v3-checkpoint-13252-filter-draws32-temperature1-topp1-rank-seqlogprob-seed17-data-v3 \
  --reference-entry ../out/friday-tail-confirmation/grid-512/initials-v3-checkpoint-13252-filter-draws32-temperature1-topp1-rank-seqlogprob-seed73-data-v3 \
  --general-input competition/initials/data/general_prompts.jsonl \
  --json-out ../out/friday-tail-confirmation/shipping-decision-512.json \
  --text-out ../out/friday-tail-confirmation/shipping-decision-512.md
code_ship=$?
set -e
```

In the three-repeat mode, exit 0 means the shipping gates pass and the tail may be adopted. The gates are three-repeat instruction mean drop at most 4.0 points, worst repeat at most 4.5 points, arithmetic, knowledge and tool-use mean drops at most 2.5 points, tuned cap hits within 3 of base in every repeat, and the paired held-out-family drop no more than v3 main's plus 0.5 point across all 462 check evaluations. The decision asserts identical base outputs before pairing each repeat's 154 held-out-family checks.

## GPU 2 at 10:00

Run the five-row real-adapter smoke in the foreground, verify that its guarded log records `modal exit=0`, and only then launch the merged grid. The guard intentionally writes the Modal status into the log; do not rely on the wrapper's shell exit status. The smoke uses the merged grid as its cost grid, measures base-prior candidate rescoring on the smoke rows, adds that measured per-candidate cost at the merged grid's candidate-count upper bound, and raises before the full grid when its extrapolation exceeds the internal $4 beam budget.

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/gpu2-beam-smoke.log \
  run competition/initials/scripts/modal_serve.py \
  --mode beam-smoke \
  --grid competition/initials/evaluation/grids/friday-beam-smoke-round10.grid.json \
  --cost-grid competition/initials/evaluation/grids/friday-beam-merged-round10.grid.json \
  --run-name friday-gpu2-beam-smoke

grep -q 'modal exit=0' ../out/friday-guarded/gpu2-beam-smoke.log

/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/gpu2-beam-merged.log \
  run --detach competition/initials/scripts/modal_serve.py \
  --mode grid \
  --grid competition/initials/evaluation/grids/friday-beam-merged-round10.grid.json \
  --run-name friday-gpu2-beam \
  --hard-cap-minutes 75
```

The merged grid is one Modal job with 11 entries:

1. exact search, beam 32, first 50 rows of dev and the three typing validation panels;
2. the same exact search at beam 16;
3. full-row exact search, beam 32, on `gate600u` and seen `gate300`;
4. base-prior 0.15 sweep;
5. base-prior 0.25 sweep;
6. monotone correction, at most 2 actions, on 50 Turk plus 50 dev rows;
7. monotone correction, at most 2 actions, on the 351 name rows;
8. private memory as prompt evidence on 50 Turk plus 50 dev rows;
9. private memory as bonus 2.0 evidence on 50 Turk plus 50 dev rows;
10. private memory as prompt evidence on the 351 name rows;
11. private memory as bonus 2.0 evidence on the 351 name rows.

The slip tier is absent because its GPU test is Saturday work. The drop order is the two base-prior entries, then the name-row correction entry, then the slip tier. Since the slip tier is already absent, an over-budget grid after the first two drops means the capability evidence is reduced rather than reordered.

Writes:

- smoke summary `/mnt/halo/results/friday-gpu2-beam-smoke/smoke-summary.json`;
- merged-grid summary `/mnt/halo/results/friday-gpu2-beam/grid-summary.json`;
- per-entry `per-item.jsonl` and `scored-items.jsonl` artifacts.

The teacher exact artifact is the full `gate600u` file from entry 3:

```text
/mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl
```

The seen-gate diagnostic artifact is:

```text
/mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate300/scored-items.jsonl
```

Every beam artifact stores the full `candidates` list with sequence scores where the search returned them. Use those artifacts for the later CPU calibration fit; Friday schedules no calibration GPU job.

Cost: the static planning range in `friday-beam-merged-round10.cost.json` is $0.65 to $3.39. The smoke's measured extrapolation now includes the measured base-prior rescoring term at the candidate-count upper bound; it is the launch projection, not a billing measurement. The hard planning caps are $5.00 for GPU 2 and $3.00 for the marginal capability entries. Stop before launch if the smoke fails or projects over budget. The merged launch passes `--hard-cap-minutes 75`: inside the job the loop stops before the next row or entry once 75 minutes have elapsed, writes completed entries plus `grid-stopped.json`, and exits nonzero. Keep the human stop near 70 H100-minutes as the earlier operating stop. If `gate600u` or seen `gate300` has a nonzero `failed_rows.count`, the merged entry stops before teacher use and the teacher validator rejects those artifacts; do not use them as teacher inputs.

## GPU 3 at 11:30

**The teacher is skipped on Friday.** Do not launch the prefetch, gate, repair or tranche in this Friday sequence. The commands in this section are kept only as the guarded reference shape for a later branch that merges the teacher changes.

Warm the teacher snapshot on CPU before attaching the H100:

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-prefetch.log \
  run competition/initials/scripts/modal_teacher_prefetch.py
```

Run the five-row smoke first. It loads the real teacher, searches five real rows, writes `/mnt/halo/teacher-gate/teacher-gate-r10-smoke/verdict.json` with status `smoke_complete`, and exits nonzero on an error or cap. The smoke verdict is operational evidence only; it cannot be finalized into a teacher pass.

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-gate-smoke.log \
  run competition/initials/scripts/modal_teacher_gate.py \
  --gate-rows competition/initials/evaluation/validation/gate300u.jsonl \
  --student-exact /mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl \
  --student-pools /mnt/halo/results/friday-gpu1-scale-pools/initials-v3-checkpoint-13252-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl \
  --fallback-rows competition/initials/evaluation/validation/gate600u.jsonl \
  --diagnostic-rows competition/initials/evaluation/validation/gate300.jsonl \
  --diagnostic-student-exact /mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate300/scored-items.jsonl \
  --run-name teacher-gate-r10-smoke \
  --smoke \
  --smoke-rows 5 \
  --max-seconds 900 \
  --max-cost-usd 1.07
```

Run the full gate against the real GPU 1 and GPU 2 artifacts only after the smoke exits 0:

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-gate-full.log \
  run --detach competition/initials/scripts/modal_teacher_gate.py \
  --gate-rows competition/initials/evaluation/validation/gate300u.jsonl \
  --student-exact /mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl \
  --student-pools /mnt/halo/results/friday-gpu1-scale-pools/initials-v3-checkpoint-13252-filter-draws128-temperature1-topp1-rank-seqlogprob-data-v3/gate600u/scored-items.jsonl \
  --fallback-rows competition/initials/evaluation/validation/gate600u.jsonl \
  --diagnostic-rows competition/initials/evaluation/validation/gate300.jsonl \
  --diagnostic-student-exact /mnt/halo/results/friday-gpu2-beam/initials-v3-checkpoint-13252-beam-rank-seqlogprob-data-v3/gate300/scored-items.jsonl \
  --run-name teacher-gate-r10-v1 \
  --max-seconds 3776 \
  --max-cost-usd 4.50
```

The 600-row exact artifact is valid for the 300-row comparison because the first 300 ids of `gate600u` are the `gate300u` ids in the same order. The pool artifact must cover all 600 fallback ids.

Writes under `/mnt/halo/teacher-gate/teacher-gate-r10-v1/`:

- `teacher-blind-top3-predictions.jsonl`;
- `teacher-rerank-scoring-predictions.jsonl` when the fallback runs;
- `teacher-aac-diagnostic-predictions.jsonl`;
- copied input manifests;
- `verdict.json`.

The blind pass rule is +30 net hits with exact McNemar p below 0.05, at least +8 net on everyday and service, non-negative net on the 40 human-written everyday rows, at least +10 net on the 190 non-SODA rows, at least 15 teacher hits absent from the student's 128-draw pool, and at most 5 bad style rows in 50. The `gate600u` rerank is a scoring test with the +72 bar. Seen `gate300` and its 75 AAC rows are diagnostic only.

Cost: the cap is 3,776 seconds, 62.93 H100-minutes, $4.50. Stop at the cap, at the 25-row exact-search projection over 35 minutes, or when the artifact pairing validation fails. Do not launch a second teacher on Friday.

The H100 run ends in `style_review_required` after the exact generation and diagnostics. It does not generate the decisional style sample. Generate the 50 primary replies through the pinned HF Inference Providers route (`deepinfra`, approved model revision verified before the first request):

```bash
HFSTYLE=/Users/Hetansh/halo-comp/data-friday/teacher-style
mkdir -p "$HFSTYLE"
$PY -m competition.initials.scripts.teacher_hosted_style \
  --gate-rows competition/initials/evaluation/validation/gate300u.jsonl \
  --output "$HFSTYLE/style-primary.jsonl" \
  --review-template "$HFSTYLE/review-primary-template.json" \
  --max-cost-usd 0.50
```

The command writes the sample and a review template, prints token use and the estimated provider cost, and refuses if the provider estimate crosses $0.50. Stop if the provider is not live, the Hub revision differs from `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, any row fails, or the cost cap trips. Copy the template to `review-primary.json`, keep its `sample_sha256` unchanged, fill `bad_count`, `bad_row_ids` drawn only from the 50 sampled row ids, `reviewer` and `notes`, then finalize the primary read:

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-finalize-primary.log \
  run competition/initials/scripts/modal_teacher_gate.py \
  --finalize-only \
  --run-name teacher-gate-r10-v1 \
  --style-sample "$HFSTYLE/style-primary.jsonl" \
  --style-review "$HFSTYLE/review-primary.json"
```

Finalization copies the hosted sample into the run directory, validates its 50 row ids, messages, model, revision, provider, seeds and decoding metadata against the sealed panel, and refuses a partial or changed generation. If the finalized verdict passes, the teacher branch may continue. If it fails for accuracy, stop; no repair is allowed.

If every accuracy check passed and only the style check failed, reopen the one repair slot. This is a CPU bookkeeping call, not another H100 generation:

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-repair-open.log \
  run competition/initials/scripts/modal_teacher_gate.py \
  --repair-style-only \
  --run-name teacher-gate-r10-v1
```

Then generate and read the one repaired hosted sample:

```bash
$PY -m competition.initials.scripts.teacher_hosted_style \
  --gate-rows competition/initials/evaluation/validation/gate300u.jsonl \
  --output "$HFSTYLE/style-repair.jsonl" \
  --review-template "$HFSTYLE/review-repair-template.json" \
  --prompt-repair \
  --max-cost-usd 0.50
```

Copy the repair template to `review-repair.json`, fill it under the same hash and row-id rules, and finalize the repaired sample:

```bash
PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-finalize-repair.log \
  run competition/initials/scripts/modal_teacher_gate.py \
  --finalize-only \
  --run-name teacher-gate-r10-v1 \
  --style-prompt-repair \
  --style-sample "$HFSTYLE/style-repair.jsonl" \
  --style-review "$HFSTYLE/review-repair.json"
```

No second repair is allowed. The 11:15 IST rule is absolute: if the hardened gate has not passed its re-review by then, skip every teacher spend on Friday.

## Hosted teacher tranche after a finalized pass

Do not start this step from a `style_review_required` verdict. First download the finalized verdict and require both top-level fields to be true:

```bash
modal volume get initials-halo-runs /teacher-gate/teacher-gate-r10-v1/verdict.json - \
  | python3 -c 'import json,sys; v=json.load(sys.stdin); print(v["status"], v["pass"])'
```

The output must be `complete True`. Upload the unseen-validation dialogue exclusions once, then run the default hosted route. It is a Modal CPU job only; generation is performed by the pinned `deepinfra` HF Inference Providers route and paid from HF credits, not by an H100.

```bash
modal volume put initials-halo-runs \
  /Users/Hetansh/halo-comp/data-friday/exclude-dialogue-ids-u.txt \
  /teacher-inputs/exclude-dialogue-ids-u.txt

PYTHONPATH=. /Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/teacher-tranche.log \
  run --detach competition/initials/scripts/modal_teacher_tranche.py \
  --route hosted \
  --gate-verdict /mnt/halo/teacher-gate/teacher-gate-r10-v1/verdict.json \
  --exclude-dialogue-ids /mnt/halo/teacher-inputs/exclude-dialogue-ids-u.txt \
  --eval-panels competition/initials/evaluation/validation/gate300u.jsonl,competition/initials/evaluation/validation/gate600u.jsonl,competition/initials/evaluation/validation/gate300.jsonl,competition/initials/evaluation/validation/val-everyday-u.jsonl,competition/initials/evaluation/validation/val-long-u.jsonl,competition/initials/evaluation/validation/val-short-u.jsonl \
  --run-name teacher-tranche-r10-v1 \
  --row-target 16000 \
  --hosted-max-cost-usd 40 \
  --hosted-concurrency 8
```

The entry refuses before any paid request unless the finalized verdict passes the strict schema-2 check. It verifies the approved Hub revision, the live `deepinfra` conversational mapping and the router's reasoning-off, seed, max-token, temperature and top-p support before generation. Requests use the same messages and sampling as the 50-row hosted style read: max tokens 80, temperature 0.7, top-p 0.95, seeded nonzero generation. Concurrency is bounded at 8; HTTP 429 and 5xx responses retry with exponential backoff.

Rows land under `/mnt/halo/teacher-tranche/teacher-tranche-r10-v1/`:

- `teacher-tranche.jsonl`: accepted training rows;
- `generation-attempts.jsonl`: every completed provider row, keyed by stable row id and prompt hash;
- `hosted-spend.json`: the running token-count and HF-credit estimate;
- `audit-100.jsonl`, `selected-seeds.jsonl`, `MANIFEST.json` and copied inputs.

The hard spend cap is **$40 of HF credits**. The job records the running estimate after every row and admits no row whose conservative worst-case token charge would cross the cap. The pre-run estimate is about $0.47 to $0.96 for 16,000 accepted rows, so hitting the cap is a failure mode, not a normal finish. Stop conditions are `gate_refused`, `cap_exceeded`, `error` in `MANIFEST.json`, repeated provider failure after the retry budget, or a running estimate approaching $40. If the job stops, rerun the identical command and run name: completed rows are not requested again. A row-id or prompt-hash mismatch refuses the resume rather than mixing prompts.

The old vLLM H100 implementation remains only as an explicit fallback with `--route self-hosted` (and its own `--max-cost-usd 2.00` GPU cap). Do not use it while the hosted provider route is healthy; using it means the hosted style read no longer measures the bulk serving stack.

## Conditional KL rescue

Use the round-10 trigger, not the older lane wording: run the rescue only if the best tail's instruction drop is above 4.0 points, or above 3.5 points when Friday still has at least $8.00 of slack. Adopt it only if the same evaluation puts instruction drop at 3.5 or less, it beats the tail by at least 1.0 instruction point, and typing loss is at most 1.5 points. The older `research-r10/klrescue/report.md` says trigger above 3.5 and adopt at 3.0 or less; the newer plan overrides those numbers. The operational sequence below is the report's sequence: build the block, smoke, then run.

### Build and freeze the block

Download the inputs locally:

```bash
KLB=/Users/Hetansh/halo-comp/data-friday/kl-block
mkdir -p "$KLB/inputs" "$KLB/build"
modal volume get initials-halo-runs \
  /instruction-replay/friday-replay-base/instruction-replay-answers.jsonl \
  "$KLB/inputs/instruction-replay-answers.jsonl"
modal volume get initials-halo-runs \
  /distill/sd-v1/general-sd.jsonl \
  "$KLB/inputs/general-sd.jsonl"
modal volume get initials-halo-runs \
  /data-cache/raw/nemotron-tokenizer \
  "$KLB/inputs/nemotron-tokenizer"
```

Build exactly 4,800 rows and write the recipe hash sidecar:

```bash
$PY -m competition.initials.data.build_kl_block \
  --verified-answers "$KLB/inputs/instruction-replay-answers.jsonl" \
  --existing-replay "$KLB/inputs/general-sd.jsonl" \
  --general-check competition/initials/data/general_prompts.jsonl \
  --tokenizer-dir "$KLB/inputs/nemotron-tokenizer" \
  --output-dir "$KLB/build" \
  --recipe competition/initials/recipes/initials-v4-klrescue.yaml
```

Expected output starts with `rows=4800`. The builder accepts 120 or more plain rows and uses up to 128 of them; Friday's verified input has 127. The builder also rewrites `competition/initials/recipes/initials-v4-klrescue.data-sha256.json` from its placeholder to the real block hash. Commit that freeze before launch because the Modal launcher refuses a dirty checkout:

```bash
git add competition/initials/recipes/initials-v4-klrescue.data-sha256.json
git commit -m "Freeze the KL rescue replay block"
```

Upload the block and verify its hash:

```bash
modal volume put initials-halo-runs \
  "$KLB/build/replay-block.jsonl" \
  /data/processed-v4/replay-block.jsonl
modal volume get initials-halo-runs \
  /data/processed-v4/replay-block.jsonl \
  "$KLB/build/replay-block.downloaded.jsonl"
shasum -a 256 "$KLB/build/replay-block.downloaded.jsonl"
```

The printed hash must equal the value in `competition/initials/recipes/initials-v4-klrescue.data-sha256.json` and in `$KLB/build/kl-block.manifest.json`. Do not pipe stdout from `modal volume get` into `shasum`; download the file first and hash the downloaded bytes.

### Run the 5-step smoke

Read the published checkpoint-1024 adapter hash and launch the smoke. If the decision selected checkpoint 512 instead, replace both occurrences of `checkpoint-1024` with `checkpoint-512` and read that hash.

```bash
mkdir -p ../out/friday-tail-decision
modal volume get initials-halo-runs \
  /instruction-tail/friday-instruction-tail/published-adapters.json \
  ../out/friday-tail-decision/published-adapters.json
TAIL_ADAPTER_SHA=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(next(x["sha256"]["adapter_model.safetensors"] for x in d["checkpoints"] if x["path"].endswith("checkpoint-1024")))' \
  ../out/friday-tail-decision/published-adapters.json)
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/kl-rescue-smoke.log \
  run --detach competition/initials/scripts/modal_app.py \
  --mode klrescue-smoke \
  --recipe competition/initials/recipes/initials-v4-klrescue.yaml \
  --initial-adapter /mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024 \
  --expected-adapter-hash "$TAIL_ADAPTER_SHA"
```

The smoke consumes the first 80 rows at batch 8 by accumulation 2 and writes a timestamped `initials-v4-klrescue-smoke-<timestamp>` directory under `/mnt/halo/checkpoints/<commit-prefix>/`. Its hard timeout is 30 minutes, about $2.15.

Stop conditions: the first `distillation_loss` must be finite and positive; the receipt must be complete; there must be no adapter hash mismatch, row-count failure or rendered-length failure. If the smoke OOMs, retry it once with `--gradient-checkpointing` appended, and use the same flag for the full run.

### Run the full rescue

```bash
/Users/Hetansh/halo-comp/bin/modal_guarded.sh ../out/friday-guarded/kl-rescue-full.log \
  run --detach competition/initials/scripts/modal_app.py \
  --mode klrescue \
  --recipe competition/initials/recipes/initials-v4-klrescue.yaml \
  --initial-adapter /mnt/halo/adapters/round10/friday-instruction-tail/checkpoint-1024 \
  --expected-adapter-hash "$TAIL_ADAPTER_SHA"
```

The full run is 300 steps. Its output is `checkpoint-300` under `/mnt/halo/checkpoints/<commit-prefix>/initials-v4-klrescue-<timestamp>/`, with `klrescue-receipt.json` in the same directory. The timeout is 55 minutes, about $3.93. Use only the `checkpoint-300` named by a completed receipt.

The rescue adapter still needs the same validation and instruction screen before adoption. Do not treat a completed training receipt as a quality pass.

## Artifact checks before handoff

At the end of Friday, download the small summaries needed for the report:

```bash
mkdir -p ../out/friday-summaries
modal volume get initials-halo-runs /results/friday-gpu1-scale-pools/grid-summary.json ../out/friday-summaries/gpu1-grid-summary.json
modal volume get initials-halo-runs /results/friday-gpu2-beam-smoke/smoke-summary.json ../out/friday-summaries/gpu2-smoke-summary.json
modal volume get initials-halo-runs /results/friday-gpu2-beam/grid-summary.json ../out/friday-summaries/gpu2-grid-summary.json
modal volume get initials-halo-runs /instruction-tail/friday-instruction-tail/instruction-tail-summary.json ../out/friday-summaries/instruction-tail-summary.json
```

The teacher verdict is absent when the teacher is skipped; do not treat its absence as a failed Friday artifact. If a later branch does run the teacher, download it with:

```bash
modal volume get initials-halo-runs /teacher-gate/teacher-gate-r10-v1/verdict.json ../out/friday-summaries/teacher-verdict.json
```

A Friday artifact is not evidence unless its summary or manifest exists, its input hashes match the pinned values above, and its billing record exists under `/mnt/halo/billing/`.
