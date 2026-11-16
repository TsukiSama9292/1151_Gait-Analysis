# Component Ownership — 元件所有權與共用規則

Applies only when a web UI exists in this repo. Skip for pure library/CLI work.

## Shared Primitives

Live in one shared UI module (for example `web/app/components` once the UI
lands):

- `Field`, `TextInput`, `SearchBox`
- `SubmitButton`
- `EmptyState`, `ErrorState`, `LoadingState`
- `QualityBadge`, `UnitLabel`, `Timestamp`

## Gait Review Components

Live near the review route or feature module:

- `VideoReviewPlayer` — frame-accurate playback, overlay toggle, playback speed,
  frame stepping, and timestamp display.
- `PoseOverlay` — skeleton/keypoint overlay with confidence styling.
- `MetricTimeline` — metrics aligned to the video timeline; synchronized
  scrubbing.
- `GaitCycleChart` — cycle-normalized traces with left/right separation.
- `SessionTable` — participant, session date, view, quality, coverage, status.
- `RunManifestPanel` — code commit, config, model version, input hash.
- `ReportPanel` — human-facing summary with quality flags and uncertainty.

## Extraction Rules

Extract a shared component when:

- A pattern appears twice.
- It needs keyboard/focus behavior.
- It owns loading/empty/error states.
- It encodes gait or measurement semantics (units, quality, left/right).

## Data & Access Boundary

Keep data fetching and authorization out of low-level UI primitives. Shared
components render states; routes/services decide access and data. The UI must
not hide quality flags or recompute clinical thresholds in the client.
