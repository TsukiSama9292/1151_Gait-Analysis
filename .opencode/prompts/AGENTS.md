# AGENTS.md — Gait-Analysis AI Instructions

> Source header for the generated root `AGENTS.md`. Do not edit the root
> directly — edit files in `.opencode/prompts/` and run
> `node scripts/build-agents-md.cjs` (the pre-commit hook does this and
> stages the result automatically).

## Project

Vision-based gait analysis for older adults. The repo turns walking video into
observable, reproducible gait measurements with explicit quality and
uncertainty. It is a research/engineering workspace, not a medical device:
outputs are measurement and decision support, never diagnosis, fall prediction,
or treatment advice.

## Quick Reference

- **Language**: Traditional Chinese for user-facing content; English for code,
  identifiers, commit subjects, and technical documents unless asked otherwise.
- **Python**: 3.12 managed with `uv`. `pyproject.toml` + `uv.lock` are the only
  dependency sources; do not add pip, poetry, conda, or a second lockfile.
- **Layout**:
  - `src/gait_analysis/` — library code; typed stage boundaries.
  - `scripts/` — one-off runs and data preparation; thin wrappers over the library.
  - `tests/` — unit tests and golden-clip/synthetic fixtures.
  - `data/` — git-ignored raw and derived data; `data/README.md` explains the layout.
  - `.opencode/prompts/` — source fragments for this file.
  - `.agents/skills/` — agent skills.
  - `.scratch/` — local specs and tickets.
- **Always verify**: `git status --short` before editing; never read `.env`
  files; never stage participant video, frames, pose dumps, or identifiers.

### Commands

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run --group vision pytest
node scripts/build-agents-md.cjs       # rebuild this file
node scripts/check-tracked-secrets.cjs # secrets scan
```

Pre-commit install once per clone:

```bash
uvx pre-commit install
cp scripts/git-hooks/post-commit.sh .git/hooks/post-commit
```

## Quality gates

- **Python**: `uv run ruff check .` and `uv run ruff format --check .` must be
  clean; `uv run --group vision pytest` must be green.
- **Reproducibility**: every result must name the code commit, config, model
  version, and input recording hash that produced it.
- **Data**: raw recordings are immutable; derived artefacts are regenerable.
  Participant-level splits are frozen before modelling.
- **Secrets**: `node scripts/check-tracked-secrets.cjs` always runs. Never
  commit credentials or participant data.

## Research integrity (hard rule)

- Every reported number must be reproducible from a committed code state, a
  recorded config, and a versioned input. No hand-edited results.
- Raw data is immutable. If a derived file cannot be regenerated, it is not a
  result.
- Dataset splits are participant-level and frozen before modelling. Never put
  frames or windows from the same participant in both train and test.
- Report units, coordinate frame, camera view, frame rate, calibration status,
  and missing-data coverage with every metric.
- Do not claim diagnosis, fall prediction, or treatment effect. Flag when a
  measurement is outside the validated scope instead of stretching it.

## Process management

- **Never** use `pkill -f` — the `-f` flag matches the full command line and
  can kill the shell/tool's own process.
- Use `pkill -x <exact-process-name>` instead. Kill background jobs by their
  exact binary name.

## Agent skills

Skills are authored directly in `.agents/skills/` — there is no mirror
directory and no sync step; edit the skill files in place.

### Issue tracker

Local markdown in `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`; the glossary lives in
`CONTEXT.md`.
