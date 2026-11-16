# UI/UX Quality Bar — 2026 UI/UX 品質標準

Applies only when a web UI exists in this repo. Skip for pure library/CLI work.
UI/UX work must improve task completion, readability, and trust. Do not treat
"deep UI/UX optimization" as cosmetic restyling.

## General Principles

- Start from the workflow: who is acting, what decision they need, what data
  they trust, what can go wrong, and what the next action is.
- Preserve a single primary action per section unless the workflow truly needs
  multiple peer actions.
- Prefer progressive disclosure over large persistent explanation blocks.
  Microcopy should be short, specific, and in natural Traditional Chinese.
- Every important state needs a designed surface: loading, empty, error,
  disabled, offline or unavailable, permission denied, submitting, success, and
  partial/quality-flagged results.

## Participant-Facing UX

- Mobile-first and calm. The first viewport must make the task, the time
  expected, and the next action clear.
- Large text, high contrast, generous spacing, and no time pressure.
- Consent and data-use screens use plain language, a visible summary, and a
  way to ask questions.
- Do not show a clinical score without its meaning, uncertainty, and what the
  participant should do next.

## Clinician / Researcher Review UX

- Put the video and the metrics side by side when screen width allows; on
  mobile, use a clear tab or stacked order that keeps the timestamp in sync.
- Show quality flags, coverage, calibration status, and run manifest next to
  the results, not buried in a settings page.
- Make left/right, units, and camera view visible without hovering.
- Support frame stepping, slow motion, overlay toggle, and timestamp jump.
- Tables need clear toolbar grouping, consistent row density, sticky controls
  when useful, empty/error/loading states, pagination, and bulk actions where
  repeated row work exists.
- Row selection and opening details must remain distinct interactions unless
  the user explicitly asks otherwise.
- Do not hide low-quality sessions behind a clean aggregate score.

## Dataset / Admin UX

- Quiet, dense, and scannable. Prioritize provenance, filters, tables, audit
  rows, and error recovery over decorative hero layouts.
- Show participant/session counts, split membership, and retention status.
- Destructive actions need confirmation and a visible consequence summary.
- Permission-denied states explain who can grant access.

## Responsive Rules

- Verify at least 375px, 768px, 1024px, and 1440px for meaningful UI changes.
- Mobile must not have accidental horizontal scroll. The only acceptable
  horizontal scroll is an intentional data-table viewport with clear affordance
  or an alternate card/list layout.
- Reserve image and media dimensions with `width`/`height`, `aspect-ratio`, or
  stable layout containers. Avoid CLS from late-loading video, charts, and
  tables.
- Lazy-load below-the-fold media and heavy non-critical views. Virtualize or
  paginate large tables when the row count affects interaction.
