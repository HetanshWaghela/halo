---
license: other
license_name: mixed
pretty_name: Initials submission evidence artifacts
tags:
  - halo-competition
  - first-letter-typing
  - aac
---

# Initials submission evidence artifacts

This dataset is for the White Circle Halo Competition. Public writeup: [First-letter typing with Nemotron](https://huggingface.co/spaces/hetanshwaghela/initials-aac-writeup). It contains evidence artifacts for the first-letter typing LoRA adapter on `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`: training receipts, adapter hashes, evaluation summaries, result manifests and publication scrub outputs. It is evidence storage.

## Layout

- `training/`: instruction-repair training receipts, adapter publication receipts, trainer-state hashes and the original repair-stage manifest. Historical file names that use `tail` refer to the same instruction-repair stage.
- `validation/`: checkpoint-selection and three-seed general-capability summaries used when checkpoint 1,024 was selected.
- `frozen/`: the recomputed frozen-result manifest, base-model aggregate summaries and a compressed archive of the 54 scored row files.
- `capabilities/`: exact-search, sampling, memory and correction evaluation summaries.
- `flw/` (the First Lost Word experiment): evaluation grid, verification and analysis receipts for its negative result.
- `mechanism/`: byte-identical receipts and the registered analysis for the cue-position mechanism study, with a local checksum file for the copied files.
- `fresh/`: the single sealed fresh evaluation. `fresh-aggregates.json` holds the registered comparisons, per-system rates, subsets and diagnostic counts; `per-turn-hits.jsonl` holds 0 or 1 hit flags per system, seed and turn under opaque sequential turn and cluster identifiers, in the order the registered bootstrap resamples them; `panels/` holds each panel summary with every text, row and candidate field removed; `grid-summary.json` is the run's own receipt, byte-identical; `source-map.json` lists every run file's size and SHA-256 as hashed on the run's storage volume; `pre-unblinding-verification.txt` is the provenance check that passed before any number was read. The 172 fresh sentences stay private; their SHA-256 seal is `4bb677eb542013e0f0022f96a81d50eec08f293efd3960b17c10174e840c16d5`.
- `reproduction/`: the from-scratch rerun of `bash submission/reproduce.sh` on one H100. `run/` keeps the run's own layout: its receipts, the compressed training log and the reproduced adapter under `shipped-checkpoint-1024/`, the name the reproduction script gives its final checkpoint. `python reproduction/postflight.py reproduction/run <directory holding the published adapter> r10-reproduce-final-20261213T205319Z` reruns the receipt audit whose output is `postflight.log`; `weight-compare.txt` compares the two adapters' weight updates. `behaviour/` holds the three-seed frozen-panel evaluation of the rebuilt adapter, run from launcher revision `80da7abc`, and its panel-by-panel comparison with the shipped adapter.
- `scrub/`: secret-scan and text-scan outputs from 13 December, before the fresh, reproduction and behaviour folders were added; the later checks are described in the writeup.
- `REDACTIONS.md`: the path redactions applied before publication.

Offline laptop evidence is absent because that test was not run. The agent session logs are published separately as `hetanshwaghela/initials-trajectories`.

## Integrity

Every JSON file is UTF-8 encoded. The upload commit is the immutable revision for the evidence set. Unmeasured files are absent.

## Limitations

These artifacts do not replace the model or dataset cards. Apart from the reproduced LoRA adapter in `reproduction/` (48 MB, adapter weights only), they include no model weights, no access tokens and no unredacted session logs.
