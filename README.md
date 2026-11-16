# Gait-Analysis

Vision-based gait analysis for older adults.

This repository is the working scaffold for a research pipeline that turns
walking video into reproducible gait measurements. It is not a medical device
and does not provide diagnosis.

## Status

Scaffolding only: agent workflow, local specs/tickets, and a minimal Python
package. The vision pipeline will land behind typed stage boundaries.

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
docs/agents/         issue-tracker and domain-doc rules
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
