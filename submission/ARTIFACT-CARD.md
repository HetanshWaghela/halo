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

This dataset is for the White Circle Halo Competition. It contains evidence artifacts for the first-letter typing LoRA adapter on `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`: training receipts, adapter hashes, evaluation summaries, result manifests and publication scrub outputs. It is evidence storage.

## Layout

- `training/`: instruction-tail training receipts, adapter publication receipts, trainer-state hashes and the original tail manifest.
- `validation/`: checkpoint-selection and three-seed general-capability summaries used when checkpoint 1,024 was selected.
- `frozen/`: the recomputed frozen-result manifest, base-model aggregate summaries and a compressed archive of the 54 scored row files.
- `capabilities/`: exact-search, sampling, memory and correction evaluation summaries.
- `flw/`: evaluation grid, verification and analysis receipts for the First Lost Word negative result.
- `scrub/`: final secret-scan and text-scan outputs for the public package.
- `REDACTIONS.md`: the path redactions applied before publication.

Fresh-item and clean-checkout reproduction evidence are absent because those runs have not happened. Trajectory archives are published separately only if the participant approves them.

## Integrity

Every JSON file is UTF-8 encoded. The upload commit is the immutable revision for the evidence set. Unmeasured files are absent. The upload has no placeholders.

## Limitations

These artifacts do not replace the model or dataset cards. They do not include model weights, private Modal volume paths, access tokens or unredacted session logs.
