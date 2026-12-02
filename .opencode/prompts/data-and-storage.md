# Data & Storage — 參與者資料模型與治理

Applies to `data/`, storage schemas, and any metadata written by the pipeline.
If a rule blocks you, stop and ask rather than breaking it.

## Core Entities

Model the domain explicitly:

- **Participant** — pseudonymous ID, cohort metadata, consent reference. No
  names, medical record numbers, emails, or faces in the repository.
- **Session** — one recording event: participant, date/time, camera view,
  device, walking condition, assistive device, and operator notes.
- **Recording** — immutable source video plus checksum, frame rate, resolution,
  duration, and storage location.
- **AnalysisRun** — code commit, config, model versions, start/end time, and
  status.
- **PoseSequence** — per-frame keypoints, confidence, track IDs, and coordinate
  frame; references its run.
- **GaitCycle** — event boundaries, side, and detection method.
- **MetricSet** — named values with units, uncertainty, and quality flags.
- **Report** — human-facing summary that references the run and its flags.

## Keys & Identity

- Use pseudonymous participant IDs (for example `P0007`) and opaque session IDs.
- Never use names, initials, dates of birth, or hospital IDs as keys or path
  segments.
- The identity mapping lives outside the repository, access-controlled.
- A session belongs to exactly one participant; a participant may have many
  sessions.

## Raw vs Derived

- Raw recordings are immutable and read-only. Never edit, re-encode, or
  overwrite a raw file in place.
- Derived artefacts are regenerable from raw + code + config. Store the run
  manifest beside them.
- If a derived artefact cannot be regenerated, treat it as raw data and document
  why.
- Do not commit raw or derived participant data. `data/` is git-ignored except
  for its README.

## Units, Missing Values & Provenance

- Store units explicitly in field names or a units column; never rely on an
  undocumented convention.
- Missing values are null plus a reason; never sentinel values.
- Every metric row carries `run_id` and, where applicable, `cycle_id` and
  `side` (`left`/`right`/`unknown`).
- Record calibration status (`calibrated`, `normalized_only`, `pixels_only`,
  `not_applicable`, `unknown`) with every metric set. Use `not_applicable` only
  when the metric is temporal and does not depend on pixel-to-metre scaling.
- Record the camera view (`sagittal`, `frontal`, `oblique`) with every session.

## Splits & Leakage

- Split by participant, never by frame, window, or cycle.
- Freeze the test set before modelling and record its participant IDs.
- Report the split file/hash with every experiment.
- Do not tune on the test set. If a participant appears in more than one split,
  the split is invalid.

## Retention & Access

- Raw video follows the consent/IRB retention period; delete or anonymize on
  schedule.
- Share aggregate or de-identified derivatives only, and check re-identification
  risk before publishing.
- Model checkpoints trained on identifiable data follow the same access rules as
  the source data.
