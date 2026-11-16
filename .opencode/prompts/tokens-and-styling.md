# Tokens & Styling — 設計語意系統與樣式規範

Applies only when a web UI exists in this repo. Skip for pure library/CLI work.

## File Ownership

- Keep one token source (for example `web/app/styles/00-tokens.css` once the UI
  lands). Do not scatter color, spacing, or type values across components.
- Map semantic tokens to framework utilities in one theme file.
- Base reset, typography, focus, and keyframes live in one base stylesheet.

## Usage Rules

- Use semantic tokens: `text-*`, `bg-*`, `border-*`, `shadow-*`.
- Do not add raw random hex, `rgb()`, `rgba()`, arbitrary utility colors, or
  pure black in business components when a token exists.
- Do not add inline styles for color, spacing, typography, radius, or shadow.
  Inline styles are only acceptable for measured runtime values (for example a
  timeline playhead position) that cannot be represented with classes or CSS
  variables.
- Default radius is `8px` unless an existing component requires another token.
- Avoid nested cards, floating section cards, decorative orbs, bokeh blobs,
  random gradients, and one-note palettes.

## Typography

- Do not import new fonts without explicit approval. Use a system stack with
  reliable Traditional Chinese coverage.
- Use tabular numbers for metrics, timestamps, and table values.
- Body text starts at 16px; participant-facing screens prefer 18px.

## Data Visualization

- Use one color scale per meaning; do not reuse the quality-flag color for
  left/right series.
- Pair color with a label, pattern, or direct annotation.
- Show units on axes and in tooltips.
- Do not truncate axes to exaggerate a difference without saying so.

## Icons

- Use one icon library when a UI exists. Do not use emoji as functional icons.
