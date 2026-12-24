# Rules & Conventions — Gait-Analysis 強制性規範

You are working in a vision-based gait analysis research repository for older
adults. These are HARD rules that must be followed on every change. Do not
deviate; if a rule blocks you, stop and ask rather than breaking it.

## Project Context

- Language policy (spec D10): Traditional Chinese (Taiwan) for anything a
  person reads — slides, docs, charts, captions, comments, docstrings —
  unless the user asks otherwise. English for code identifiers, APIs, file
  names, field names, and commit subjects. Historical documents are not
  retroactively translated.
- This is a Python 3.12 project managed with `uv`. `pyproject.toml` +
  `uv.lock` are the only dependency sources; do not introduce pip, poetry,
  conda, or a second lockfile.
- `src/gait_analysis/` is the library. `scripts/` contains thin entry points.
  Reported numbers must come from `src/`, not from a notebook cell that only
  exists on one machine.
- The product is measurement and decision support, not a diagnostic device.

## Research Integrity

- Every reported number must be reproducible from a committed code state, a
  recorded config, and a versioned input. No hand-edited results.
- Raw recordings are immutable. Derived artefacts are regenerable; if a derived
  file cannot be regenerated, it is not a result.
- Split by participant, never by frame/window/cycle. Freeze the test set before
  modelling.
- Report units, coordinate frame, camera view, frame rate, calibration status,
  and missing-data coverage with every metric.
- Do not claim diagnosis, fall prediction, or treatment effect. Flag when a
  measurement is outside the validated scope.

## Privacy & Data

- Do not read or print `.env`, credentials, private keys, tokens, or participant
  data. `.env.example` is allowed when it only contains placeholders.
- Never commit raw video, frames, pose dumps, embeddings, or identifiers.
- Use pseudonymous participant IDs; the identity mapping stays outside the repo.
- Do not paste participant data into prompts, issues, or chat.

## Coding Style

- Before changing a stage, read the closest existing stage, its tests, and its
  config. Prefer extending existing patterns over creating a parallel pipeline.
- Public stage boundaries use typed models (dataclasses or Pydantic), not raw
  dicts.
- Pure functions for geometry, unit conversion, event detection, and metric
  aggregation. I/O at the edges.
- No hidden globals, environment-derived defaults, or current-working-directory
  assumptions inside stage functions.
- Missing values are explicit; never use sentinel numbers.
- Add a dependency only when it earns its place; record the model/library
  version when it affects results.
- Do not rewrite the whole pipeline or UI unless the user explicitly requests a
  broad redesign.

## Verification

- Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run --group vision pytest`
  for code changes.
- For pipeline/metric changes, run at least one smoke test on a small clip or
  synthetic fixture.
- Do not claim work is complete without either running the applicable checks or
  clearly stating which checks were not run.
- Before handing back, confirm no participant data or secrets are staged.
