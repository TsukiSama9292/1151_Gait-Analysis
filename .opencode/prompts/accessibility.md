# Accessibility — 無障礙與互動規範

Applies to any participant-facing or clinician-facing web surface. Skip for
pure library/CLI work.

## Standards

- Target WCAG 2.2 AA.
- Use semantic HTML first; add ARIA only when native semantics are insufficient.

## Older-adult defaults

- Body text starts at 16px; prefer 18px for participant-facing screens.
- High contrast: body text at least 4.5:1, large text at least 3:1. Never rely
  on color alone to convey a gait quality flag.
- Interactive targets at least 44px with generous spacing.
- Avoid thin/light font weights and long line lengths; keep paragraphs short.
- No time-limited consent or task screens without a pause/extension control.
- Motion is short and optional; respect `prefers-reduced-motion`.

## Interactive Targets

- At least 44px on web and comfortably spaced.
- Icon-only controls need accessible labels and visible focus.
- Keyboard-only use must work for primary flows. Do not remove focus rings.

## Forms

- Persistent labels, field-level errors, `aria-describedby` where useful.
- Semantic `type`/`inputMode`.
- Duplicate-submit protection.
- Inline validation after blur rather than noisy keystroke validation.
- Consent and data-use choices use plain language and a visible summary before
  submission.

## Charts, video, and gait data

- Every chart has a text summary and a data-table alternative.
- Video review controls are keyboard reachable and labelled; playback speed and
  frame stepping are announced.
- Quality flags have text labels, not only color or icons.
- Do not autoplay participant video with sound; provide captions/transcripts
  when speech is present.

## Motion

- Motion should clarify cause and hierarchy.
- Use short transitions, prefer transform/opacity.
- Respect `prefers-reduced-motion`.

## Feedback Timing

- Provide feedback within 100ms for taps/clicks.
- Visible progress for async waits over roughly 300ms.
