# Analysis Pipeline — 視覺步態分析管線契約

Applies to `src/gait_analysis/` and the scripts that call it. These are HARD
rules for every pipeline change. If a rule blocks you, stop and ask rather than
breaking it.

## Stage Boundaries

The pipeline is a sequence of explicit stages. Each stage has a typed input,
a typed output, and a named owner module:

1. **Ingest** — resolve recording metadata, consent reference, camera view,
   frame rate, and calibration status.
2. **Decode** — sample frames with a recorded timestamp mapping; never assume
   constant frame timing.
3. **Pose** — produce per-frame keypoints with confidence and a model/version.
4. **Track** — assign stable person tracks; reject or flag ambiguous tracks.
5. **Calibrate** — map pixels to real-world units, or declare normalized units.
6. **Segment** — detect gait events and cycles; record the method and its
   parameters.
7. **Measure** — compute spatiotemporal and kinematic parameters with units.
8. **Quality** — attach machine-readable flags for confidence, occlusion,
   coverage, frame rate, and calibration.
9. **Report** — render human-facing summaries without hiding quality flags.

Stages communicate through typed models (dataclasses or Pydantic models), not
raw dicts. No stage reads another stage's private files or global state.

## Determinism & Provenance

- Every stage takes an explicit config object; no hidden defaults read from the
  environment or the current working directory.
- Record the code commit, config hash, model name/version, and input hash in the
  run manifest.
- Fix random seeds where randomness is unavoidable and record the seed.
- A rerun with the same inputs and config must produce the same measurements
  within a documented tolerance.

## Units & Coordinates

- Name units in identifiers when ambiguity is possible: `speed_m_s`,
  `cadence_steps_min`, `stride_length_m`, `step_width_m`.
- State the coordinate frame and camera view for every kinematic value.
- Timestamps are seconds from the start of the recording unless a field says
  otherwise.
- Never mix pixel and metre values in one metric. If calibration is missing,
  return normalized units and set a `calibration_missing` quality flag.

## Missing Data & Failure

- Missing values are explicit (`None` / null plus a reason), never sentinel
  numbers like `-1` or `0`.
- Fail closed on unusable input (unreadable video, no person track, frame rate
  below the configured minimum); return a typed error with the stage name.
- Do not silently interpolate, smooth, or drop frames. If smoothing is part of
  the method, make it configurable and record its parameters.
- Low-confidence results are still results, but they carry flags and must not
  be presented as clean measurements.

## Testing Seams

- Pure geometry, unit conversion, event detection, and metric aggregation are
  tested directly through their public functions.
- End-to-end changes use a small golden clip or synthetic pose sequence with
  known expected values. Expected values come from an independent source
  (hand calculation, published formula, or a reviewed fixture), not from
  re-running the implementation.
- Do not test private helpers or mock internal stages; test at the stage
  interface.

## Performance

- Batch video decoding and pose inference where the backend supports it.
- Keep GPU/CPU model loading out of per-frame loops; load once per run.
- Log throughput and dropped frames; a fast run that silently skips frames is a
  bug.
