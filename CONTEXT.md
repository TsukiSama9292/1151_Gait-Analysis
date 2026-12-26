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
- **Conformal calibration (participant-level)** — for the fixed primary
  estimator, each held-out participant's interval is built from the other
  participants' leave-one-out residuals (`m = n-1`); 80% and 90% targets are
  reported separately (hits, coverage with Clopper–Pearson intervals, mean
  width with bootstrap CI) and never pooled. Evaluation intervals (LOO) and
  deployment intervals (all participants, for a future participant) are
  reported side by side, not mixed.
- **Decision statuses** — `supported` (hits and width gates pass),
  `supported_too_wide` (hits pass, width exceeds the pre-registered cap),
  `coverage_below_target`, `not_estimable`. Judge by hit count, not by the
  coverage-interval lower bound.
- **Fixed-weight exploration** — non-negative model weights (grid search,
  genetic algorithm, budget-aligned GA) evaluated by nested
  leave-one-participant-out; the fitted-weight calibration uses true
  jackknife+ (guarantee at least `1-2α`, weaker than the fixed-model case).
  Exploratory secondary only: a negative result (CI includes zero / no
  pre-registered advantage) is reported as no evidence of improvement, never
  promoted to a primary claim.
- **Risk-conditional calibration** — descriptive coverage/width split by the
  reliability model's predicted-error score (LOSO sigma-hat); the grouping
  rule is pre-registered, the score itself is model output. Not a validated
  decision rule.
- **Deck numbers** — `results/deck_numbers.json` is the single number source
  for the deck, speaker script, and paper; every spoken/printed measurement is
  rendered through the report's `number_text`, never hand-typed.

## Image-robustness terms

- **Degradation** — noise, darkening, or motion blur added to a recording's
  frames by code, each at a moderate and a severe strength. A stand-in for poor
  recordings, not a sample of real ones.
- **Restoration** — turning degraded frames back toward clean ones before
  measuring. Either **classical** (one chosen image-processing method per
  degradation, told which degradation it faces) or the **restoration network**
  (one network for all degradations, not told which).
- **Motion objective** — the training term that makes the restored motion match
  the clean motion. The **no-motion network** is the same network trained
  without it.
- **Skeleton cadence** — cadence from ankle keypoints of a pose model.
- **Flow cadence** — cadence from optical flow in the leg region, without
  keypoints.
- **Rejected walk** — a walk for which a method returns no cadence, with a
  reason. Not the same as a wrong cadence.
- **Severe error** — a cadence more than 20 steps/min from the reference.
- **Cadence loss** — absolute error in steps/min, with 20 for a rejected walk
  and 40 for a severe error. A penalty score, not a measured error.
- **Second judge** — a second measurement compared with a skeleton cadence to
  warn that it may be wrong: flow cadence, another pose model, or a constant
  guess.
- **S1–S4** — the four success criteria frozen on 2026-12-24 before any result:
  flow accuracy, the motion objective on general video, cadence after
  restoration, and catching severe errors.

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
