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

- `training/`: parent and instruction-tail training receipts, adapter publication receipts, trainer-state hashes and the original tail manifest.
- `validation/`: checkpoint-selection and three-seed general-capability summaries used when checkpoint 1,024 was selected.
- `frozen/`: frozen-panel aggregate and panel summaries for the base model, the instructed few-shot base model and checkpoint 1,024.
- `fresh/`: fresh-item evaluation summaries after the sealed run is complete.
- `reproduction/`: the clean-checkout reproduction receipt and the printed original and reproduced adapter hashes after the one-H100 verification run.
- `scrub/`: secret-scan and text-scan outputs for the public package.
- `trajectories/`: redacted agent session archives only if the participant approves their publication.

## Integrity

Every JSON file is UTF-8 encoded. The upload commit is the immutable revision for the evidence set. Unmeasured files are absent. The upload has no placeholders.

## Limitations

These artifacts do not replace the model or dataset cards. They do not include model weights, private Modal volume paths, access tokens or unredacted session logs.
