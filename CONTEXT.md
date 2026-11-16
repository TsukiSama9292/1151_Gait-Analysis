# CONTEXT — Gait-Analysis Domain Glossary

## Purpose

Vision-based gait analysis for older adults: extract observable, reproducible
gait measurements from walking video, with explicit quality and uncertainty.

This project produces measurement and decision-support artefacts. It does not
diagnose, predict falls, or prescribe treatment.

## Core terms

- **Participant** — a person recorded in a session. Use "participant" in
  research contexts; "patient" only when a clinical relationship is explicit.
- **Session** — one recording event for one participant, with a date, camera
  setup, walking condition, and consent reference.
- **Recording** — the raw video and its metadata. Immutable.
- **Analysis run** — code version + config + model version applied to a
  recording. Reproducible.
- **Pose sequence** — per-frame keypoints with confidence, tracking IDs, and
  coordinate frame.
- **Gait cycle** — one heel strike to the next heel strike on the same foot.
- **Step** — one footfall to the opposite footfall.
- **Stride** — one full gait cycle, usually left heel strike to left heel
  strike.
- **Spatiotemporal parameters** — cadence, speed, stride/step length, step
  width, stance/swing/double-support proportions.
- **Kinematic parameters** — joint angles and their trajectories over a cycle.
- **Calibration** — the mapping from pixels to real-world units, or an explicit
  statement that only normalized units are reported.
- **View** — sagittal (side), frontal (front/back), or oblique. Metrics are
  view-dependent; never mix views silently.
- **Quality flag** — a machine-readable warning about pose confidence,
  occlusion, frame rate, calibration, or coverage.
- **Report** — the human-facing summary for a session or cohort.

## Vocabulary rules

- Say **measurement** or **estimate**, not **diagnosis**.
- Say **participant**, not **subject** or **patient**, unless quoting a source.
- Say **recording**, not **video**, when you mean the immutable source plus
  metadata.
- Say **analysis run**, not **result**, when you mean the computed artefact.
- Name units in the identifier when ambiguity is possible (`speed_m_s`,
  `cadence_steps_min`).

## Open questions

Record unresolved domain decisions in `.scratch/<feature>/spec.md` or an ADR
under `docs/adr/`; do not silently invent a definition here.
