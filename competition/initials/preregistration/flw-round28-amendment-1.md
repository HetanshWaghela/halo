# Amendment 1 to the First Lost Word pre-registration (`flw-round28.md`)

Written on 13 December 2026, after the three training runs finished and Stage A started, and **before any First Lost
Word general-skills result or Stage A result existed**. Thresholds, items, seeds, models and the ship rule are
unchanged. Every change below is either an operational guard or a measurement fix forced by a fact found on existing
artifacts.

## 1. General gate: a shared base for the held-out-family check

**Registered rule (unchanged thresholds):** the candidate passes the three-repeat general gate against the v3 main
reference, including "held-out-family drop within 0.5 point of v3 main", computed by `decide_three_repeat`.

**Problem found on existing artifacts:** `decide_three_repeat` requires the candidate and reference entries to carry
identical base-model outputs on every held-out-family row. Separate runs do not reproduce them. Between the
reference run (commit `261e4432`) and the shipped tail's rerun (commit `643ab95c`, same image, unchanged
`general.py`), base outputs differ on 291, 287 and 291 of 1,428 items (seeds 42, 17, 73). Even entries of one grid
differ (182 of 298 instruction items, seed 42, in an earlier screen). The registered call would therefore raise and
could not decide the gate.

**Amended computation:** on the 135 held-out-family rows (154 checks), both drops use the **candidate run's** base
output, so `(base - candidate) - (base - reference) = reference - candidate`, a direct comparison of the two tuned
models. Separate bases do not cancel; a shared base does. Every other general check keeps each side's own measured
base. Implementation: derived copies of the reference entries with `base_output` replaced on those rows only, then
the unchanged `decide_three_repeat` with the final analysis's parameters (bootstrap draws 10,000, seed 102). The
derived copies are labelled, the raw entries are hash-checked and untouched, each seed's paired difference is
asserted equal to the direct tuned difference, and the separate-base result is reported as a sensitivity analysis
only. Validated on historical artifacts: tail against v3 gives -3.90, -5.19 and -4.55 points (seeds 42, 17, 73);
seed 42 reproduces the 11 December analysis.

**Disclosure:** the shipped tail itself fails one registered general check, `cap_hits_within_3_of_base_in_every_repeat`
(seed 17: base 9, tail 13). This check is noisy (base alone ranges 9 to 12 across seeds) and is kept unchanged.

## 2. Operational guards added before results

- **Repeatability build gate:** hard stop below +5 points FLW-minus-control second-half absence, warning below +10,
  with a positive paired lower bound and at least 2,000 pairs. The registration set no number. Measured: +35.51,
  lower bound +34.17, 7,397 pairs.
- **Arm time cap:** recomputed from the chronological training progress bar with the runbook's formula (32 minutes);
  the generated receipt (30 minutes) mixed in data-loading progress bars and is kept unchanged.
- **Stage B shape:** the registered 10 entries run as two parallel 5-entry grids whose tags, models, seeds and options
  equal the registered grid exactly; results are merged before the unchanged analysis.
- **Evidence checks:** frozen grid hashes, full panel row-ID coverage, model, commit and settings checks on every
  downloaded entry, and authentication of the v3 reference entries (run, commit, model, base revision, settings,
  input hash, 1,428 ids and categories).
