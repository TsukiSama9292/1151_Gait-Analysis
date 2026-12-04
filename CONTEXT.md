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

## Evaluation terms

- **Participant-level split** — every clip from a held-out participant is test
  data; no frame, window, or clip from that participant enters training.
- **Cross-camera transport** — applying the frozen cadence-trust scheme from one
  camera view to another within the same dataset. It tests view shift, not a new
  population, reference system, or recording protocol.
- **External transport** — applying the whole frozen scheme to a dataset that was
  not used to build it, through an external dataset adapter. A successful run is
  testability evidence, not external validation.
- **External dataset adapter** — the typed entry point for an external dataset.
  It supplies clips, models, reference cadence, fps, view, timestamps, keypoints,
  and confidence, or source video plus a pose runner.
- **Single-model portability check** — applying one frozen pose model's cadence
  pipeline to another dataset where only that model is released. The effective
  sample size is 1, so fusion, ESS abstention, and common-mode are not executed;
  it does not answer RQ4 and is not L4 evidence.
- **Reference cadence** — the per-clip reference cadence in steps/min used as the
  target for error, coverage, and calibration.
- **Testable / not_testable** — dataset readiness states. `not_testable` carries
  a named reason (for example `insufficient_models`) and produces no fusion, ESS,
  common-mode, accuracy, coverage, calibration, or transport numbers.
- **Fail closed** — reject the run with a typed reason instead of silently
  dropping clips or degrading the scheme.
- **Frozen config** — the pre-registered config applied unchanged to held-out
  participants. Thresholds, features, models, and participants are not chosen
  after seeing evaluation results.
- **ESS** — effective sample size. The abstention rule retains a clip only when
  `ESS >= 2`.
- **Common-mode failure** — a failure where multiple pose models err in the same
  direction or magnitude, so cross-model disagreement does not warn.
- **T1 / T2** — the pre-registered transport checks: T1 is the ranking check
  between predicted and observed error; T2 is the 80% coverage target. Their
  statuses are reported as defined in `docs/external-transport-protocol.md`.
- **Manifest** — the provenance record written beside an artefact: code commit,
  config hash, package versions, input/output hashes, and run notes.

Operational definitions and gates live in `docs/external-transport-protocol.md`.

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
