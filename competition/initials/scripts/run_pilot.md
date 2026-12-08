# Pilot sweep on Modal

Run these commands from the repository root on a Mac with Modal configured. Set the two shell variables once:

```bash
COMMIT12=$(git rev-parse --short=12 HEAD)
RUN=pilot-sweep
```

The training jobs write checkpoints under `/mnt/halo/checkpoints/$COMMIT12/` on the `initials-halo-runs` volume. The recipe output names are `initials-pilot-a`, `initials-pilot-b` and `initials-pilot-c`.

## 1. Train a, b and c

```bash
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/pilot-a.yaml
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/pilot-b.yaml
modal run competition/initials/scripts/modal_app.py --mode train --recipe competition/initials/recipes/pilot-c.yaml
```

The three jobs can run in parallel in separate terminals once the data cache is warm. Their output directories are distinct. On a cold cache, start pilot a first and let its data rebuild finish; pilot b and pilot c can then run together. A cold parallel start can make two jobs download the same source file into one cache path, and the loser fails its hash check. Parallel execution shortens wall time but not GPU billing.

## 2. Pick the best checkpoint of each recipe on dev

```bash
modal run competition/initials/scripts/modal_serve.py --mode pick --checkpoints /mnt/halo/checkpoints/${COMMIT12}/initials-pilot-a --run-name ${RUN}
modal run competition/initials/scripts/modal_serve.py --mode pick --checkpoints /mnt/halo/checkpoints/${COMMIT12}/initials-pilot-b --run-name ${RUN}
modal run competition/initials/scripts/modal_serve.py --mode pick --checkpoints /mnt/halo/checkpoints/${COMMIT12}/initials-pilot-c --run-name ${RUN}
```

Each pick job prints its ranking and writes `results/${RUN}/pick/<recipe>/pick.json` on the volume. Pull the pick files and read the selected checkpoint paths:

```bash
mkdir -p results/${RUN}
modal volume get initials-halo-runs results/${RUN}/pick results/${RUN} --force

BEST_A=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["best"]["checkpoint"])' "results/${RUN}/pick/initials-pilot-a/pick.json")
BEST_B=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["best"]["checkpoint"])' "results/${RUN}/pick/initials-pilot-b/pick.json")
BEST_C=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["best"]["checkpoint"])' "results/${RUN}/pick/initials-pilot-c/pick.json")
echo "a=${BEST_A} b=${BEST_B} c=${BEST_C}"
```

## 3. Evaluate base and the three selected adapters

The evaluation command always runs the general-skills check after the listed panels. The base run compares the base with itself there; the adapter runs compare the pinned base with the adapter.

```bash
modal run competition/initials/scripts/modal_serve.py --mode eval --model base --panels dev,tm1 --run-name ${RUN}
modal run competition/initials/scripts/modal_serve.py --mode eval --model "${BEST_A}" --panels dev,tm1 --run-name ${RUN}
modal run competition/initials/scripts/modal_serve.py --mode eval --model "${BEST_B}" --panels dev,tm1 --run-name ${RUN}
modal run competition/initials/scripts/modal_serve.py --mode eval --model "${BEST_C}" --panels dev,tm1 --run-name ${RUN}
```

Once the training cache is warm, these four jobs can run in parallel. Each writes `evaluation-summary.json`, `summary.txt`, the panel outputs and the general-check outputs under `results/${RUN}/<model-tag>/`. If `spanish` is added to `--panels` on a cold cache, run one job first so it warms the Spanish source cache before starting parallel jobs.

## 4. Pull the results and run gate 1

```bash
mkdir -p results
modal volume get initials-halo-runs results/${RUN} results --force

TAG_A="initials-pilot-a-$(basename "${BEST_A}")"
TAG_B="initials-pilot-b-$(basename "${BEST_B}")"
TAG_C="initials-pilot-c-$(basename "${BEST_C}")"

python3 competition/initials/scripts/gate1.py \
  --base results/${RUN}/base/evaluation-summary.json \
  --tuned results/${RUN}/${TAG_A}/evaluation-summary.json
python3 competition/initials/scripts/gate1.py \
  --base results/${RUN}/base/evaluation-summary.json \
  --tuned results/${RUN}/${TAG_B}/evaluation-summary.json
python3 competition/initials/scripts/gate1.py \
  --base results/${RUN}/base/evaluation-summary.json \
  --tuned results/${RUN}/${TAG_C}/evaluation-summary.json
```

`gate1.py` exits 0 on PASS and 1 on FAIL. A recipe passes gate 1 when its selected checkpoint has all of these:

- at least 19% exact@3 on Taskmaster-1 new wording;
- at least 8 points above the base on the same score;
- no general-skills category drop over 2 points.

## Cost estimate

These are planning estimates, not measurements. They assume 329 optimizer steps per training job from 5,263 pilot rows at global batch 16, five saved checkpoints per recipe, about 9,052 dev plus Taskmaster-1 rows per evaluation, 8 draws per row, a warm source cache after the first job, and 5,000 to 10,000 output tokens per second for serving. Model download, job startup, data rebuild, checkpoint writing and server startup are included as overhead. At $4.29 per H100 hour, one GPU minute costs $0.0715.

| Step | GPU minutes | Cost |
|---|---:|---:|
| train one recipe | 12 to 18 | $0.86 to $1.29 |
| train a, b and c | 36 to 54 | $2.57 to $3.86 |
| pick checkpoints for one recipe | 8 to 15 | $0.57 to $1.07 |
| pick a, b and c | 24 to 45 | $1.72 to $3.22 |
| evaluate one model on dev, tm1 and general | 8 to 15 | $0.57 to $1.07 |
| evaluate base and three adapters | 32 to 60 | $2.29 to $4.29 |
| pilot total | 92 to 159 | $6.58 to $11.37 |

Keep a cold-cache and retry reserve of 20 to 40 GPU minutes ($1.43 to $2.86). The expected pilot total with that reserve is 112 to 199 GPU minutes, or $8.01 to $14.22, inside the stage-C cumulative cap of $40.
