# Gotchas — Gait-Analysis 避坑指南

Hard-won pitfalls. Internalize these before touching related code.

## Data & Privacy

- Raw video is identifiable even after the face is cropped: gait, clothing,
  tattoos, and background can re-identify a person. Treat all raw recordings as
  sensitive.
- Do not commit videos, frames, pose dumps, embeddings, or model checkpoints
  trained on identifiable data. `data/` is git-ignored for a reason.
- Participant IDs are pseudonymous; the identity mapping stays outside the repo.
- Do not put names, dates of birth, hospital IDs, or session dates in file paths.

## Splits & Evaluation

- Split by participant, never by frame/window/cycle. Frame-level splits leak
  identity and inflate results.
- Freeze the test set before modelling; do not tune on it.
- Report the split file/hash and the number of participants per split.
- A single participant with many frames is not a large sample. Report both
  frame-level and participant-level counts.

## Camera & Measurement

- Frontal and sagittal views measure different things. Never pool them into one
  metric without saying so.
- Pixel distances are not centimetres. Without calibration, report normalized
  units and set `calibration_missing`.
- Perspective, lens distortion, and camera height bias stride/step width. Record
  the camera setup with the session.
- Frame rate limits event detection: a 15fps clip cannot resolve the same heel
  strike precision as 60fps. Record fps and the event-detection method.
- Left/right labels flip with mirroring and camera side. Do not infer side from
  image position alone.

## Older Adults & Real-World Conditions

- Shuffling gait, assistive devices (canes, walkers), loose clothing, and
  furniture occlusion are normal, not edge cases.
- Models trained on young, healthy adults may fail on older adults. Report
  performance by age band and assistive-device use when data allows.
- Do not treat slow gait as pathology by itself; context (pain, fear,
  environment) matters and is outside the video.
- A walking aid can be mistaken for a leg or create a second track. Flag
  ambiguous tracks instead of forcing a skeleton.

## Pipeline & Reproducibility

- No hidden globals or environment-derived defaults in stage functions. Pass a
  config object.
- Do not silently interpolate missing frames or smooth trajectories. If the
  method smooths, make it explicit and record the parameters.
- A fast run that drops frames is a bug. Log decoded vs expected frame counts.
- Notebooks are for exploration; anything that produces a reported number must
  live in `src/` and run headless.
- Reruns must record the code commit, config, model version, and input hash.
- Do not hand-edit result files. Rerun the pipeline.

## Clinical Claims

- This is not a diagnostic device. Say "measurement", "estimate", or "screening
  signal", not "diagnosis".
- Do not claim fall prediction or treatment effect without a validated study.
- Show uncertainty and quality flags next to every clinical-looking number.
- When a metric is outside the validated range, say so instead of clipping it.
