# Public artifact checklist

This checklist is a draft control sheet. Nothing in it has been published, pushed, posted or uploaded by this preparation pass. The winner between candidate A and candidate B is still undecided.

## State by required artifact

| artifact | required state | current state | owner of the remaining step |
|---|---|---|---|
| final code branch | public fork of `whitecircle/halo`, final branch pushed before the cutoff, manifest and `SUBMISSION.md` complete | not started here; this package is only local preparation | coordinator and entrant |
| model repository | public Hugging Face model repo containing the chosen adapter, `adapter_config.json`, weights, card and enough metadata to serve it | no public adapter repo exists; candidate artifact bytes exist only in the private run volume and local receipts | coordinator after winner selection |
| training and evaluation datasets | public Hugging Face dataset repo containing the full training data and evaluation artifacts | only `replay/general-sd.jsonl` is already public; v3 `train.jsonl`, candidate-A tail inputs and assembled tail are not public | coordinator |
| reproduction | one command from a clean checkout | `submission/reproduce.sh` is drafted; candidate-A data preparation was CPU-validated; no full GPU clean-checkout run has been done | coordinator, using GPU capacity |
| public evaluation | one command that scores base and trained models | `submission/eval_public.sh` is drafted; it has not been run against a public adapter because no public adapter exists | coordinator |
| writeup | public Hugging Face Space or Lovable page, with team lead, platforms used, results, methods and limits | `submission/WRITEUP.md` is drafted at about 1,250 words; not published | entrant, with coordinator supplying final facts |
| X post | public post linking the writeup, URL copied into `finetune.post` | not written or posted | entrant only |
| trajectories | required only if the final track rules judge agent use | not assembled or scanned here | entrant and coordinator |
| submission manifest | exact template keys, complete result fields, correct adapter and artifact links, `final_review` only for the final submission | not updated; this preparation pass did not choose a winner and did not touch the manifest | coordinator and entrant |
| compact description | `competition/SUBMISSION.md` matching the manifest and naming the final public branch | not updated | coordinator and entrant |

## Dataset staging layout

Use one local staging directory named `./artifact-staging/dataset` with this layout before upload:

```text
artifact-staging/dataset/
  README.md
  train-v3/train.jsonl
  train-v3/general-sd.jsonl
  tail/friday-typing-14336-u.jsonl
  tail/tail.jsonl
  tail/instruction-replay-answers.jsonl
  tail/instruction-replay-answers-dropped.jsonl
  tail/instruction-replay-answers.manifest.json
  eval/val-long-u.jsonl
  eval/val-everyday-u.jsonl
  eval/val-short-u.jsonl
```

The dataset README must say that the dataset is for the White Circle Halo Competition and must list the row counts and SHA-256 values from `submission/REPRODUCE.md`. `train.jsonl` and `general-sd.jsonl` are the v3 training data. `tail.jsonl` is the exact assembled continuation mixture for candidate A. The three validation panels are also committed in the code repository, but copying them into the dataset repo makes the evaluation data explicit.

## Hugging Face commands, not run

These are the exact command shapes to run only after the winner and repository names are confirmed. They are text for the coordinator, not actions already taken.

Create or reuse the public dataset repository:

```bash
hf repos create hetanshwaghela/initials-data --type dataset --exist-ok
hf upload hetanshwaghela/initials-data ./artifact-staging/dataset . --type dataset --commit-message "Add first-letter typing training and evaluation data"
hf repos settings hetanshwaghela/initials-data --type dataset --public
hf datasets info hetanshwaghela/initials-data
```

The `hf datasets info` output must be inspected for the immutable commit SHA. That SHA replaces `INITIALS_DATA_REVISION=main` in `submission/REPRODUCE.md` and in the final reproduction command.

If candidate A is chosen, stage `./artifact-staging/model-a` with `README.md`, `adapter_config.json`, `adapter_model.safetensors`, the tail receipt and the training receipt. Then run:

```bash
hf repos create hetanshwaghela/initials-nemotron-tail512 --type model --private
hf upload hetanshwaghela/initials-nemotron-tail512 ./artifact-staging/model-a . --type model --commit-message "Add first-letter typing adapter"
hf repos settings hetanshwaghela/initials-nemotron-tail512 --type model --public
hf models info hetanshwaghela/initials-nemotron-tail512
```

If candidate B is chosen, stage `./artifact-staging/model-b` with `README.md`, `adapter_config.json`, `adapter_model.safetensors` and `scale-receipt.json`. Then run:

```bash
hf repos create hetanshwaghela/initials-nemotron-uniform085 --type model --private
hf upload hetanshwaghela/initials-nemotron-uniform085 ./artifact-staging/model-b . --type model --commit-message "Add scaled first-letter typing adapter"
hf repos settings hetanshwaghela/initials-nemotron-uniform085 --type model --public
hf models info hetanshwaghela/initials-nemotron-uniform085
```

Only one model repository should be linked as the final submission artifact. The other may remain private or be deleted by the entrant; do not present both as final.

For a static Hugging Face Space writeup, after the entrant approves the final text and HTML:

```bash
hf repos create hetanshwaghela/initials-writeup --type space --sdk static --private
hf upload hetanshwaghela/initials-writeup ./artifact-staging/writeup . --type space --commit-message "Publish first-letter typing writeup"
hf repos settings hetanshwaghela/initials-writeup --type space --public
hf spaces info hetanshwaghela/initials-writeup
```

## Steps blocked by the Modal spend limit

The spend limit interrupted planned confirmation work. These items need the limit raised or replacement GPU capacity:

1. candidate-A full three-seed general confirmation;
2. three-seed typing evaluation on the final validation panels for the chosen adapter;
3. capability re-runs for memory, corrections and exact search on the chosen adapter;
4. a clean-checkout GPU reproduction run;
5. sealed fresh-set evaluation;
6. offline laptop measurement on the final adapter, if the laptop export path needs GPU generation or validation.

The completed v3 training, candidate-A tail training, candidate-B scaling and candidate-B three-seed general confirmation were not interrupted.

## Scrub gates before publishing

- Remove the losing candidate section from `MODEL-CARD.md` and `WRITEUP.md`.
- Replace `__PUBLIC_ADAPTER_REPO__` in `eval_public.sh` with the chosen public model repository.
- Replace the draft dataset revision `main` with the immutable dataset commit SHA.
- Confirm the model and dataset cards both say they are for the White Circle Halo Competition.
- Confirm that the model repository is public without sign-in.
- Confirm that the dataset repository is public without sign-in.
- Confirm that the writeup is public without sign-in and that the X post links it.
- Scan the final repository and trajectories for secrets before pushing.
- Confirm no file added to git is over 10 MB and no symlinks or vendored repositories are introduced.
- Fill `competition/submission.yaml` and `competition/SUBMISSION.md` together, with exact seed counts and no unmeasured numbers.
- Push the final code branch to the public fork only when the entrant explicitly approves publication.
