# Round-10 Friday integration report

## Answer

All six phase-1 lanes are merged on `r10-friday`, in the requested order, and the round-9 and round-10 integration changes are committed. The integration commit before this report is `cf3f9c7c`; this report is the final commit. The full initials suite passes with 501 passed, 1 skipped, 1 warning and 186 subtests passed in 38.11 seconds. The starting-tip baseline was 388 passed, 1 warning and 186 subtests passed, so the integrated branch adds 113 passing tests with the same subtest count. Ruff check passes, and Ruff format reports 163 files already formatted. No GPU or Modal job was run.

The one skip is `competition/initials/tests/test_train_stage2_distill.py` on macOS. Triton publishes no macOS arm64 wheel, and importing the distillation trainer reaches Halo's Triton kernel modules before the CPU tests can run. The module skips only on Darwin when Triton is absent; it still imports and runs where the Linux training image provides Triton.

The phase-2 branches are not merged: `r10-teacher-fix`, `r10-teacher-gate` and `r10-caps-slip` are not ancestors of `HEAD`. `r10-caps-correct` was already an ancestor of the starting branch and remains so. Nothing requested for phase 1 was left unmerged.

## Merge state and authors

The merges used `--no-ff` in this order:

1. `8c41aaff` merged `r10-valsets`, held-out validation builders and exclusion support.
2. `198542fa` merged `r10-longdata`, long-target restoration, selective filtering and exclusion-aware typing-row sampling.
3. `0a9c8ae6` merged `r10-instr`, adapter scaling and the scaling-grid machinery.
4. `ad95fdc1` merged `r10-chain`, the verified parent-tail retrain wrapper.
5. `047377f2` merged `r10-replay`, replay prompt construction, verifiers, base-answer support, tail assembly and the tail recipe.
6. `2e0861ef` merged `r10-klrescue`, the conditional KL rescue stage.

Before merging, each lane's commits were rewritten on temporary copies so the author was the repository user. I audited the 28 branch commits after the merges: no commit uses `noreply@example.invalid`, and no commit has a co-author trailer.

## Conflicts

`r10-valsets` and `r10-instr` merged without conflicts. The other four merges had these conflicts, each resolved by keeping both behaviors:

- `competition/initials/data/build_v2.py` in the longdata merge. The validation lane had just factored source-pool loading and added dialogue exclusions, while the longdata lane added restoration options, selective bad-long-row filtering, long-share steering and renderer changes. The resolution keeps the factored exclusion-aware pipeline and threads the long-target options through it. Exclusions still apply before selection, and the restoration flags still validate as v3-only options.
- `competition/initials/scripts/modal_app.py` in the chain merge. The existing beam evaluation entry and the chain lane's `chain`, `parent` and `tail` modes both edited the local entrypoint. The resolution keeps beam, adds the chain modes, keeps beam's `/mnt/halo/beam-results` default at the point of use, and makes the mode error name every supported mode.
- `competition/initials/scripts/train.sh` in the chain merge. The longdata side made cooldown class rows and typing-per-replay ratios configurable; the chain side added skip switches for prebuilt data. The resolution keeps both, with the cooldown build inside the skip guard and the ratio environment variables inside that block.
- `competition/initials/tests/test_recipes.py` and `competition/initials/tests/test_train_script.py` in the chain merge. The resolutions keep the longdata pilot/cooldown assertions and the chain tail-contract and skip-build assertions in the same tests.
- `competition/initials/data/instruction_replay.py` and its test in the replay merge. The instruction lane had targeted constraint, acronym and long-form prompt generation; the replay lane had decontamination, source overlap checks and the larger prompt assembly. The resolution combines both pipelines in one module rather than choosing one implementation. The targeted acronym constant is renamed to `TARGETED_ACRONYM_ROWS` where both lanes needed distinct names, and the tests cover targeted construction plus contamination rejection.
- `competition/initials/scripts/modal_app.py` and `competition/initials/tests/test_modal_app.py` in the KL-rescue merge. The chain side already had beam and chain launch modes, while the rescue side added clean-worktree enforcement, stable adapter path resolution, timestamped recipe materialization and a 55-minute H100 `klrescue` mode. The resolution keeps all launch modes and both sets of guards. The tests cover beam command construction, chain command construction, adapter path rejection, recipe materialization, clean-worktree enforcement and billing records.

The mechanical Ruff format pass later touched nine already-merged files. It changed line wrapping and import ordering only.

## Round-10 integration changes

### Tail validator

`competition/initials/scripts/train_chain.py` now validates the exact round-10 tail against the real replay-lane recipe `competition/initials/recipes/initials-v3-instruction-tail.yaml`, not a placeholder. The enforced contract is 16,384 rows made of 14,336 typing rows and 2,048 replay rows, per-device batch 8, accumulation 2, 1,024 optimizer steps, peak learning rate 3.5e-5, 32 warmup steps, cosine decay, sequential sampling, no packing, maximum length 1,024, last-assistant-only labels, LoRA rank 16 with the parent's targets, and checkpoints at steps 512 and 1,024.

### Scaling screen

`competition/initials/scripts/scale_adapter.py` now supports `--upper-mlp-layers`, either one layer number or an inclusive range such as `15-34`. A selective run scales only `lora_B` tensors for `gate_proj`, `up_proj` and `down_proj` in that layer range. Attention tensors, other layers, every `lora_A` tensor and the adapter configuration are unchanged. The receipt records the selection, selected tensor count and total `lora_B` tensor count. Uniform scaling is unchanged when no range is passed.

The committed round-10 grid is `competition/initials/evaluation/grids/adapter-scale-round10.grid.json`, with cost details in `adapter-scale-round10.cost.json`. It covers the 1.0 control, uniform scales 0.75 and 0.85, and upper-MLP layers 15 to 34 at scales 0.6 and 0.75. Each scale has one dev-500 entry with 32 draws and one instruction-screen entry with one seed over the pinned 298 instruction rows. The grid has 11 entries in all because the final entry is the separate student-pool run.

The committed pre-run estimate is 997.19 wall seconds, or 16.62 minutes, and $1.188 at the repository's $4.29 per H100-hour rate. It is a wall-clock estimate only; no GPU job ran in this phase. The instruction subset is `competition/initials/data/general_instruction_prompts.jsonl`: 298 rows, 205,786 bytes, sha256 `b6dc4a76cf02953a14c4ad770750de6a4554b54a84a112f64b44e38b0fbe10de`, pinned against the full general prompt file by its manifest.

### Student pools and validation panels

The grid's student-pool entry writes v3 main's 128-draw pools on `gate600u` and on the 75 AAC rows of seen `gate300`, in the scored-grid artifact format consumed by the teacher gate. Since `gate300u` is byte-identical to the first 300 rows of `gate600u`, one `gate600u` artifact can serve both the 600-row fallback and the first-300 gate.

The validation panels and their hashes are committed under `competition/initials/evaluation/validation/`, with `validation-panels.manifest.json` as the pin. The manifest covers `gate300`, `gate300u`, `gate600u`, `val-everyday-u`, `val-long-u`, `val-short-u` and the derived `gate300-aac` file. `competition/initials/scripts/modal_serve.py` accepts the new panel names and reads them from the repository-pinned validation files inside the Modal workspace. Tests verify file bytes, hashes, row counts, the nested gate prefix relation and the exact AAC subset.

### Tail adoption decision

`competition/initials/scripts/decide_tail.py` implements the CPU decision over paired evaluation entries. It pairs rows by id and validates prompt and target hashes where present. Typing uses an equal-weight mean of the three panel means for `val-long-u`, `val-everyday-u` and `val-short-u`, rather than pooling unequal row counts. Uncertainty intervals use dialogue-clustered bootstrap resampling within each panel.

The adoption checks are the round-10 gates: overall instruction drop at most 4.0 points, held-out-family instruction drop no worse than v3 main's drop over the 154 heldout-family checks in 135 items, typing no worse than -1.0 point, and the typing lower bound above -2.0 points. The report also computes the separate long-panel rule for a long-sentence win claim: at least +4.0 points with the lower bound above zero. The script writes JSON and Markdown and exits nonzero when the tail is not adopted. Synthetic CPU tests cover pairing, equal-weight panel aggregation, dialogue bootstrap behavior, each gate and the long-panel reporting rule.

## Verification

I ran the required suite through `heavy-slot` from the branch worktree:

```bash
heavy-slot run "r10 integrate initials final" -- env PYTHONDONTWRITEBYTECODE=1 \
  /Users/Hetansh/halo-comp/research-r10/fsa-merge/.venv/bin/python \
  -m pytest competition/initials/evaluation competition/initials/tests -q
```

Result: 501 passed, 1 skipped, 1 warning, 186 subtests passed in 38.11 seconds. The warning is the existing PEFT `Conv1D` `fan_in_fan_out` warning in `test_beam_eval.py`. The starting-tip baseline was 388 passed, 1 warning and 186 subtests passed. The branch therefore has 113 more passing tests, no additional warnings, no failures and the same subtest count, plus the one platform-gated Triton skip described above.

Ruff results on the final committed tree:

```text
uvx --from ruff==0.9.10 ruff check competition/initials
All checks passed!

uvx --from ruff==0.9.10 ruff format --check competition/initials
163 files already formatted
```

The worktree was clean after the final integration commits. No GPU or Modal spend occurred in this phase.
