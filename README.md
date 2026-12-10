# Gait-Analysis

Vision-based gait analysis for older adults.

This repository is the working scaffold for a research pipeline that turns
walking video into reproducible gait measurements. It is not a medical device
and does not provide diagnosis.

## Status

Typed pipeline through pose ingest, preprocessing, events/cadence, pilot parity,
reliability prediction, fusion/abstain, internal gates, participant-level
conformal calibration, fixed-weight exploration, risk-conditional calibration,
and typed report data. The current cadence-calibration line is complete:
the primary Detectron estimate at 80% hits 9/11 with mean width 5.49 steps/min
(`supported_too_wide` — calibrated in form, too wide for the pre-registered
gate); 90% hits 10/11 at width 5.91 steps/min. Weight exploration is a
negative exploratory result (grid/GA do not beat the fixed estimate out of
sample) and is never promoted to a primary claim.

Public deliverables are exactly two decks: the archived 2026-11-18 proposal
under `docs/proposal-2026-11-18/`, and the canonical 25-page final report
built from `results/deck_numbers.json` (PPTX/PDF are git-ignored; the auditable
artefact is `results/deck_manifest.json` plus `results/visual_assets.json`).
The 2026-12-02 final-report files under `docs/proposal-2026-11-18/` are
historical only: not merged, not revived, and not current commitments.

The cadence-trustworthiness line includes a fail-closed external transport
harness and protocol. It runs the whole frozen scheme only when a dataset
supplies at least two pose models per clip (or source video plus a pose runner);
otherwise it reports `not_testable` instead of a single-model transport number.
A successful run is testability evidence, not external validation. See
`docs/external-transport-protocol.md`.

- archive note: `.scratch/archive/proposal-rewrite/ARCHIVE.md`
- archived proposal, consensus document, and decks: `docs/proposal-2026-11-18/`
- archived final-report builder and external-pilot snapshot:
  `.scratch/archive/proposal-rewrite/wip/`

Read the archive note before quoting any number from an old deck or result.

## Quick start

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Reproduce

The canonical artefacts are rebuilt from committed results, not edited by hand.
Run these from a clean checkout (`git status` clean outside each step's own
outputs). The speaker-script and deck builders refuse a dirty tree; the report
builder records `git_dirty` in its manifest, and a canonical release requires
it to be false. Full chain, in order:

All operations are also reachable through the single ``gait`` entry point
(see `uv run gait --help` for the full list; the old per-script paths remain as
thin forwarding shims). The whole main chain can be run in dependency order
with one command, stopping at the first failure:

```bash
uv run gait canonical --toaga-root <path> --pilot-results <path> --pose-root <path>
# local reproduction on a dirty tree (manifests still record git_dirty):
uv run gait canonical --toaga-root <path> --pilot-results <path> --pose-root <path> --allow-dirty
# main chain plus auxiliary analyses:
uv run gait all --toaga-root <path> --pilot-results <path> --pose-root <path> --allow-dirty
```

```bash
# 0. Upstream measurements (only when inputs or code changed; each writes
#    its artefact + manifest and must be committed before the next step).
uv run gait calibration
# Commit results/calibration.json + manifest now: run_weights refuses a
# dirty tree, so an uncommitted calibration artefact fails it closed.
uv run gait weights
# Commit results/weight_exploration.json + manifest.

# 1. Rebuild the typed report from the canonical result artefacts.
uv run gait report
# Commit deck_numbers.json + its manifest before step 2: later builders
# require a clean tree outside their own outputs.

# 2. Rebuild charts and the visual registry from deck_numbers.json.
uv run gait visuals
# Commit visual_assets.json + results/visuals/ before step 3.

# 3. Rebuild the 570-second speaker script (30 s buffer) and its Markdown docs.
# Omit --rehearsal-seconds until a human rehearsal is measured: the artefact
# stays a draft with rehearsal.status=pending_human. A measured 570–600 s
# rehearsal makes it canonical. Commit the generated script and docs before
# step 4, because the deck builder requires a clean tree.
uv run gait speaker-script
# (alternative, after a measured rehearsal: add --rehearsal-seconds <seconds>)
# Commit speaker_script.json + manifest and docs/speaker-script.md + docs/qa.md.

# 4. Rebuild the canonical 25-page deck; it fails closed if the report,
# visuals, script, or script manifest is missing or stale. It reads the
# canonical report, visuals, and the speaker script claims, and records the
# script hash in its manifest. PPTX/PDF land in results/deck/ (git-ignored);
# commit only results/deck_manifest.json.
uv run gait deck

# 5. Rebuild the optional Health&Gait single-model appendix. This is an
# AlphaPose-only portability check, not full-scheme transport and not a
# validated transport claim. It also requires a clean tree; a dirty run
# writes *.failed.json.
uv run gait health-gait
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
scripts/             backward-compatible shims and agent tooling (canonical entry: `uv run gait`)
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
