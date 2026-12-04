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

## Reproduce

The canonical artefacts are rebuilt from committed results, not edited by hand.
Run these from a clean checkout. The speaker-script and deck builders refuse a
dirty tree; the report builder records `git_dirty` in its manifest, and a
canonical release requires it to be false.

```bash
# 1. Rebuild the typed report from the canonical result artefacts.
uv run python scripts/build_report_data.py
# Commit deck_numbers.json + its manifest before step 2: later builders
# require a clean tree outside their own outputs.

# 2. Rebuild charts and the visual registry from deck_numbers.json.
uv run python scripts/build_visuals.py
# Commit visual_assets.json + results/visuals/ before step 3.

# 3. Rebuild the speaker script and its Markdown docs.
# Omit --rehearsal-seconds until a human rehearsal is measured: the artefact
# stays a draft with rehearsal.status=pending_human. A measured 446–480 s
# rehearsal makes it canonical. Commit the generated script and docs before
# step 4, because the deck builder requires a clean tree.
uv run python scripts/build_speaker_script.py
uv run python scripts/build_speaker_script.py --rehearsal-seconds <seconds>
# Commit speaker_script.json + manifest and docs/speaker-script.md + docs/qa.md.

# 4. Rebuild the deck; it fails closed if the report, visuals, script, or
# script manifest is missing or stale. It reads the canonical report, visuals,
# and the speaker script claims, and records the script hash in its manifest.
uv run python scripts/build_deck.py

# 5. Rebuild the optional Health&Gait single-model appendix. This is an
# AlphaPose-only portability check, not full-scheme transport and not L4
# evidence. It also requires a clean tree; a dirty run writes *.failed.json.
uv run python scripts/run_health_gait_appendix.py
# Commit results/health_gait_appendix.json + manifest + pose manifest +
# participant CSV and docs/health-gait-appendix.md.
```

Every canonical run writes a manifest beside its output with the git commit,
config hash, input hashes, `uv.lock` hash, run id, and output hashes.
`results/deck_numbers.json` is the single number source for both the deck and
the speaker script; do not add measurements to either from another source.

The deck and speaker-script checks in `tests/` also fail if a committed
artefact references a different report run or hash than `deck_numbers.json`.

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
