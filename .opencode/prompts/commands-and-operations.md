# Commands & Operations — 操作流程與指令

Use the narrowest command set that matches the touched surface.

## Environment

```bash
uv sync                 # create/refresh .venv from pyproject.toml + uv.lock
uv run python --version # 3.12.x
```

Never use `pip install`, `poetry`, or a second lockfile. Add dependencies with
`uv add` and commit `pyproject.toml` + `uv.lock`.

## Quality gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run --group vision pytest
```

## Data & analysis runs

```bash
# All research operations go through the unified gait entry point
# (old per-script paths under scripts/ remain as thin forwarding shims).
uv run gait --help
uv run gait <command> --help
uv run gait <command> [args...]

# Equivalent module entry point
uv run python -m gait_analysis <command> [args...]
```

Rules:

- Raw recordings under `data/raw/` are read-only. Write derived artefacts under
  `data/derived/` or `outputs/`.
- Record the run manifest (code commit, config, model version, input hash) next
  to every output.
- Never delete or overwrite raw data. If a derived artefact is stale, rerun it.
- Use a disposable subset for smoke tests; do not run full-dataset jobs on a
  laptop by default.

## Docs & agent files

```bash
node scripts/build-agents-md.cjs        # rebuild root AGENTS.md
node scripts/check-tracked-secrets.cjs  # secrets scan
git status --short
```

## Verification Before Final Response

After edited-file tasks:

- Run `git status --short` and inspect the relevant non-secret diff.
- For docs-only instruction edits, no build is required; still inspect the diff.
- For pipeline, geometry, or metric changes, run the relevant tests and at least
  one smoke run on a small clip or synthetic fixture.
- For UI changes, run the web typecheck/lint and verify 375px, 768px, 1024px,
  and 1440px layouts. Check for overlap, clipped text, accidental horizontal
  scroll, unreadable contrast, and keyboard traps.
- If a data schema or output contract changed, update the affected docs and
  fixtures in the same change.
- Before handing back, confirm no participant video, frames, identifiers, or
  secrets are staged.
