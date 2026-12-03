# Gait-Analysis

Vision-based gait analysis for older adults.

This repository is the working scaffold for a research pipeline that turns
walking video into reproducible gait measurements. It is not a medical device
and does not provide diagnosis.

## Status

Typed pipeline through pose ingest, preprocessing, events/cadence, pilot parity,
reliability prediction, fusion/abstain, and internal gates. The current pilot is
a negative/neutral result: reliability predicts error (G4), but P2 does not beat
Median3 or Detectron and the 80% coverage point is not estimable.

The 2026-11-18 proposal/pilot line is archived. The work is being replanned
from a fresh consensus, so there is no active public deliverable right now.

The cadence-trustworthiness line now includes a fail-closed external transport
harness and protocol. It runs the whole frozen scheme only when a dataset
supplies at least two pose models per clip (or source video plus a pose runner);
otherwise it reports `not_testable` instead of a single-model transport number.
A successful run is testability evidence, not external validation. See
`docs/external-transport-protocol.md`.

- archive note: `.scratch/archive/proposal-rewrite/ARCHIVE.md`
- archived proposal, consensus document, and decks: `docs/proposal-2026-11-18/`
- archived final-report builder and external-pilot snapshot:
  `.scratch/archive/proposal-rewrite/wip/`

Stress and external validation were not executed. Read the archive note before
quoting any number from the old deck or results.

## Quick start

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Layout

```
.opencode/prompts/   source fragments for the generated AGENTS.md
.agents/skills/      agent skills
.scratch/            local specs and tickets
src/gait_analysis/   library code
scripts/             one-off entry points and agent tooling
tests/               unit and golden-clip/synthetic fixtures
data/                git-ignored raw and derived data
docs/                external transport protocol; agent rules under docs/agents/
CONTEXT.md           domain glossary
```

## Working with agents

Read `AGENTS.md`. It is generated from `.opencode/prompts/`; edit the fragments,
then run:

```bash
node scripts/build-agents-md.cjs
```

## Data & privacy

Raw participant video is never committed. See `data/README.md` and
`.opencode/prompts/privacy-and-ethics.md`.
