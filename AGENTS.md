<!-- GENERATED — do not edit directly. -->
<!-- Source: .opencode/prompts/AGENTS.md plus every other -->
<!-- .opencode/prompts/*.md (alphabetical). Rebuild with -->
<!-- `node scripts/build-agents-md.cjs`; the pre-commit hook -->
<!-- rebuilds and stages AGENTS.md automatically. -->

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

---

<!-- source: .opencode/prompts/accessibility.md -->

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

---

<!-- source: .opencode/prompts/analysis-pipeline.md -->

# Analysis Pipeline — 視覺步態分析管線契約

Applies to `src/gait_analysis/` and the scripts that call it. These are HARD
rules for every pipeline change. If a rule blocks you, stop and ask rather than
breaking it.

## Stage Boundaries

The pipeline is a sequence of explicit stages. Each stage has a typed input,
a typed output, and a named owner module:

1. **Ingest** — resolve recording metadata, consent reference, camera view,
   frame rate, and calibration status.
2. **Decode** — sample frames with a recorded timestamp mapping; never assume
   constant frame timing.
3. **Pose** — produce per-frame keypoints with confidence and a model/version.
4. **Track** — assign stable person tracks; reject or flag ambiguous tracks.
5. **Calibrate** — map pixels to real-world units, or declare normalized units.
6. **Segment** — detect gait events and cycles; record the method and its
   parameters.
7. **Measure** — compute spatiotemporal and kinematic parameters with units.
8. **Quality** — attach machine-readable flags for confidence, occlusion,
   coverage, frame rate, and calibration.
9. **Report** — render human-facing summaries without hiding quality flags.

Stages communicate through typed models (dataclasses or Pydantic models), not
raw dicts. No stage reads another stage's private files or global state.

## Determinism & Provenance

- Every stage takes an explicit config object; no hidden defaults read from the
  environment or the current working directory.
- Record the code commit, config hash, model name/version, and input hash in the
  run manifest.
- Fix random seeds where randomness is unavoidable and record the seed.
- A rerun with the same inputs and config must produce the same measurements
  within a documented tolerance.

## Units & Coordinates

- Name units in identifiers when ambiguity is possible: `speed_m_s`,
  `cadence_steps_min`, `stride_length_m`, `step_width_m`.
- State the coordinate frame and camera view for every kinematic value.
- Timestamps are seconds from the start of the recording unless a field says
  otherwise.
- Never mix pixel and metre values in one metric. If calibration is missing,
  return normalized units and set a `calibration_missing` quality flag.

## Missing Data & Failure

- Missing values are explicit (`None` / null plus a reason), never sentinel
  numbers like `-1` or `0`.
- Fail closed on unusable input (unreadable video, no person track, frame rate
  below the configured minimum); return a typed error with the stage name.
- Do not silently interpolate, smooth, or drop frames. If smoothing is part of
  the method, make it configurable and record its parameters.
- Low-confidence results are still results, but they carry flags and must not
  be presented as clean measurements.

## Testing Seams

- Pure geometry, unit conversion, event detection, and metric aggregation are
  tested directly through their public functions.
- End-to-end changes use a small golden clip or synthetic pose sequence with
  known expected values. Expected values come from an independent source
  (hand calculation, published formula, or a reviewed fixture), not from
  re-running the implementation.
- Do not test private helpers or mock internal stages; test at the stage
  interface.

## Performance

- Batch video decoding and pose inference where the backend supports it.
- Keep GPU/CPU model loading out of per-frame loops; load once per run.
- Log throughput and dropped frames; a fast run that silently skips frames is a
  bug.

---

<!-- source: .opencode/prompts/commands-and-operations.md -->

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

---

<!-- source: .opencode/prompts/components.md -->

# Component Ownership — 元件所有權與共用規則

Applies only when a web UI exists in this repo. Skip for pure library/CLI work.

## Shared Primitives

Live in one shared UI module (for example `web/app/components` once the UI
lands):

- `Field`, `TextInput`, `SearchBox`
- `SubmitButton`
- `EmptyState`, `ErrorState`, `LoadingState`
- `QualityBadge`, `UnitLabel`, `Timestamp`

## Gait Review Components

Live near the review route or feature module:

- `VideoReviewPlayer` — frame-accurate playback, overlay toggle, playback speed,
  frame stepping, and timestamp display.
- `PoseOverlay` — skeleton/keypoint overlay with confidence styling.
- `MetricTimeline` — metrics aligned to the video timeline; synchronized
  scrubbing.
- `GaitCycleChart` — cycle-normalized traces with left/right separation.
- `SessionTable` — participant, session date, view, quality, coverage, status.
- `RunManifestPanel` — code commit, config, model version, input hash.
- `ReportPanel` — human-facing summary with quality flags and uncertainty.

## Extraction Rules

Extract a shared component when:

- A pattern appears twice.
- It needs keyboard/focus behavior.
- It owns loading/empty/error states.
- It encodes gait or measurement semantics (units, quality, left/right).

## Data & Access Boundary

Keep data fetching and authorization out of low-level UI primitives. Shared
components render states; routes/services decide access and data. The UI must
not hide quality flags or recompute clinical thresholds in the client.

---

<!-- source: .opencode/prompts/data-and-storage.md -->

# Data & Storage — 參與者資料模型與治理

Applies to `data/`, storage schemas, and any metadata written by the pipeline.
If a rule blocks you, stop and ask rather than breaking it.

## Core Entities

Model the domain explicitly:

- **Participant** — pseudonymous ID, cohort metadata, consent reference. No
  names, medical record numbers, emails, or faces in the repository.
- **Session** — one recording event: participant, date/time, camera view,
  device, walking condition, assistive device, and operator notes.
- **Recording** — immutable source video plus checksum, frame rate, resolution,
  duration, and storage location.
- **AnalysisRun** — code commit, config, model versions, start/end time, and
  status.
- **PoseSequence** — per-frame keypoints, confidence, track IDs, and coordinate
  frame; references its run.
- **GaitCycle** — event boundaries, side, and detection method.
- **MetricSet** — named values with units, uncertainty, and quality flags.
- **Report** — human-facing summary that references the run and its flags.

## Keys & Identity

- Use pseudonymous participant IDs (for example `P0007`) and opaque session IDs.
- Never use names, initials, dates of birth, or hospital IDs as keys or path
  segments.
- The identity mapping lives outside the repository, access-controlled.
- A session belongs to exactly one participant; a participant may have many
  sessions.

## Raw vs Derived

- Raw recordings are immutable and read-only. Never edit, re-encode, or
  overwrite a raw file in place.
- Derived artefacts are regenerable from raw + code + config. Store the run
  manifest beside them.
- If a derived artefact cannot be regenerated, treat it as raw data and document
  why.
- Do not commit raw or derived participant data. `data/` is git-ignored except
  for its README.

## Units, Missing Values & Provenance

- Store units explicitly in field names or a units column; never rely on an
  undocumented convention.
- Missing values are null plus a reason; never sentinel values.
- Every metric row carries `run_id` and, where applicable, `cycle_id` and
  `side` (`left`/`right`/`unknown`).
- Record calibration status (`calibrated`, `normalized_only`, `pixels_only`,
  `not_applicable`, `unknown`) with every metric set. Use `not_applicable` only
  when the metric is temporal and does not depend on pixel-to-metre scaling.
- Record the camera view (`sagittal`, `frontal`, `oblique`) with every session.

## Splits & Leakage

- Split by participant, never by frame, window, or cycle.
- Freeze the test set before modelling and record its participant IDs.
- Report the split file/hash with every experiment.
- Do not tune on the test set. If a participant appears in more than one split,
  the split is invalid.

## Retention & Access

- Raw video follows the consent/IRB retention period; delete or anonymize on
  schedule.
- Share aggregate or de-identified derivatives only, and check re-identification
  risk before publishing.
- Model checkpoints trained on identifiable data follow the same access rules as
  the source data.

---

<!-- source: .opencode/prompts/dev-workflow.md -->

# Dev Workflow — Gait-Analysis 六階段開發管線

New work flows through six stages, each a skill. A stage starts only when the
previous one is explicitly agreed/published — do not skip ahead or combine.

Prerequisite: repo already configured (issue tracker, triage labels, domain
docs); `setup-matt-pocock-skills` bootstrap already run.

1. **grilling** — Clarify the problem. One question at a time, walk each branch
   of the decision tree, resolve dependencies. Look facts up in the environment
   rather than asking; the user owns the DECISIONS. Stop when AI + user share a
   mental model.
2. **to-spec** — No further interview. Distill into `.scratch/<feature-slug>/
   spec.md`, apply `ready-for-agent` label. Spec = conceptual consensus, NOT
   code: Problem Statement, Solution, numbered User Stories, Implementation
   Decisions, Testing Decisions (pre-agreed seams — prefer existing, ideal is
   one), Out of Scope, Further Notes. No file paths or code snippets.
3. **to-tickets** — Split spec into vertical-slice tickets, ONE file each:
   `.scratch/<feature-slug>/issues/<NN>-<slug>.md` (numbered from 01). No
   combined tickets file, no data/analysis/report layer split. Present, iterate
   until approved, then publish.
4. **implement & tdd** — TDD is the default for pipeline, geometry, and metric
   code; exploratory notebooks and one-off scripts may skip new tests. Each
   ticket runs its own review-then-commit loop before the next ticket starts:
   - Write or update tests FIRST that encode the expected behavior.
   - Implement the minimum code to make tests pass.
   - Keep running the full test suite continuously. When tests fail, fix
     whichever side is wrong — the test may have a bad assumption, or the
     implementation may have a bug. Both are valid fixes.
   - Repeat until the ticket's tests are green and the implementation is
     complete.
   - **code-review BEFORE commit** — launch TWO parallel subagents on the
     ticket's work (see stage 5 for the axes). Fix findings, re-run as needed.
   - Only after review is clean, commit the ticket to the current branch. Then
     move to the next ticket.
5. **code-review** — Runs at the end of EVERY ticket (before its commit), not
   just once per feature. Launch TWO parallel subagents, one per axis:
   - Standards agent: repo conventions (typed stage boundaries, units,
     deterministic runs, privacy) + functional overlap with existing code.
   - Spec agent: does the work fulfill its `issues/NN-*.md`, is spec accurate?
   Fix findings, re-run as needed, then commit the ticket. When the FINAL ticket
   is done, also sync docs (spec + issues finalized, update README, CONTEXT.md,
   and CHANGELOG when present), then commit the docs.
6. **archive** — Only after stage 5 finalized spec AND every issue file
   (`Status:` → `completed`): flip spec `Status:` to `completed`, then
   `git mv .scratch/<feature-slug>/ .scratch/archive/<feature-slug>/`.

Pipeline is a loop: stage-5 findings can bounce back to grilling/spec/tickets.

---

<!-- source: .opencode/prompts/git-hooks.md -->

# Git Hooks — commit → gate → push 流程

每次 `git commit` 都會跑 gate，`git push` 由 post-commit hook 在全量通過後
自動做。不要用 `--no-verify` 繞過：post-commit 的全量檢查一樣會擋下自動
推送，只會留下一個推不出去的 commit。

## pre-commit（`.pre-commit-config.yaml`，追蹤中）

1. **`build-agents-md`**：用 `node scripts/build-agents-md.cjs` 把
   `.opencode/prompts/AGENTS.md`（頭）＋其餘 `*.md`（字母排序）組合成根目錄
   `AGENTS.md`，並 `git add` 暫存。根目錄檔是生成物，手改會被覆蓋——只改
   fragments。hook 暫存新內容時本次提交會被擋下（`files were modified`），
   直接再 `commit` 一次即含新版。
2. **Python gates**：改 `src/`、`tests/` 或 `pyproject.toml` 時跑
   `uv run ruff check .`、`uv run ruff format --check .`、`uv run --group vision pytest`。
3. **secrets**：無 `files:` 過濾，每次提交必跑。

新 clone 安裝一次：`uvx pre-commit install`（或 `pre-commit install`）。

## post-commit（自動推送，local-only＋追蹤備份）

- 實際生效檔是 `.git/hooks/post-commit`（各 clone 本地，不進版控）；
  追蹤中的 source of truth 是 `scripts/git-hooks/post-commit.sh`，
  兩邊內容保持一致，新 clone 裝一次：
  `cp scripts/git-hooks/post-commit.sh .git/hooks/post-commit`。
- 行為：跑 `pre-commit run --all-files` 全量 gate，exit 0 才 `git push`；
  失敗只跳過推送，不會撤銷 commit。
- 不推送測試：`AUTO_PUSH_DRY_RUN=1 sh .git/hooks/post-commit`。

## 常用手動指令

```bash
node scripts/build-agents-md.cjs   # 重建根 AGENTS.md（冪等）
node scripts/check-tracked-secrets.cjs
uv run --group vision pytest
git status --short
```

---

<!-- source: .opencode/prompts/gotchas.md -->

# Gotchas — Gait-Analysis 避坑指南

Hard-won pitfalls. Internalize these before touching related code.

## Data & Privacy

- Raw video is identifiable even after the face is cropped: gait, clothing,
  tattoos, and background can re-identify a person. Treat all raw recordings as
  sensitive.
- Do not commit videos, frames, pose dumps, embeddings, or model checkpoints
  trained on identifiable data. `data/` is git-ignored for a reason.
- Participant IDs are pseudonymous; the identity mapping stays outside the repo.
- Do not put names, dates of birth, hospital IDs, or session dates in file paths.

## Splits & Evaluation

- Split by participant, never by frame/window/cycle. Frame-level splits leak
  identity and inflate results.
- Freeze the test set before modelling; do not tune on it.
- Report the split file/hash and the number of participants per split.
- A single participant with many frames is not a large sample. Report both
  frame-level and participant-level counts.

## Camera & Measurement

- Frontal and sagittal views measure different things. Never pool them into one
  metric without saying so.
- Pixel distances are not centimetres. Without calibration, report normalized
  units and set `calibration_missing`.
- Perspective, lens distortion, and camera height bias stride/step width. Record
  the camera setup with the session.
- Frame rate limits event detection: a 15fps clip cannot resolve the same heel
  strike precision as 60fps. Record fps and the event-detection method.
- Left/right labels flip with mirroring and camera side. Do not infer side from
  image position alone.

## Older Adults & Real-World Conditions

- Shuffling gait, assistive devices (canes, walkers), loose clothing, and
  furniture occlusion are normal, not edge cases.
- Models trained on young, healthy adults may fail on older adults. Report
  performance by age band and assistive-device use when data allows.
- Do not treat slow gait as pathology by itself; context (pain, fear,
  environment) matters and is outside the video.
- A walking aid can be mistaken for a leg or create a second track. Flag
  ambiguous tracks instead of forcing a skeleton.

## Pipeline & Reproducibility

- No hidden globals or environment-derived defaults in stage functions. Pass a
  config object.
- Do not silently interpolate missing frames or smooth trajectories. If the
  method smooths, make it explicit and record the parameters.
- A fast run that drops frames is a bug. Log decoded vs expected frame counts.
- Notebooks are for exploration; anything that produces a reported number must
  live in `src/` and run headless.
- Reruns must record the code commit, config, model version, and input hash.
- Do not hand-edit result files. Rerun the pipeline.

## Clinical Claims

- This is not a diagnostic device. Say "measurement", "estimate", or "screening
  signal", not "diagnosis".
- Do not claim fall prediction or treatment effect without a validated study.
- Show uncertainty and quality flags next to every clinical-looking number.
- When a metric is outside the validated range, say so instead of clipping it.

---

<!-- source: .opencode/prompts/privacy-and-ethics.md -->

# Privacy & Ethics — 參與者資料與臨床安全

Applies to every recording, derived artefact, model, report, and demo. If a rule
blocks you, stop and ask rather than breaking it.

## Consent & Purpose

- Every recording has a consent/IRB reference and an allowed-use scope. If the
  reference is missing, do not process the recording.
- Use data only for the purpose stated in the consent. A new research question
  may need a new approval.
- Participants can withdraw; record the withdrawal and remove or anonymize the
  affected data according to the approved policy.
- Do not reuse a clinical dataset for a demo or a public example without
  explicit permission.

## Identifiability

- Video is identifiable. Face blurring alone is not sufficient; gait, body
  shape, clothing, and background can re-identify.
- Store raw video in an access-controlled location, not in the repo.
- Use pseudonymous IDs in code, filenames, logs, and reports.
- Keep the identity mapping outside the repository and restrict access.
- Derived pose data can still be sensitive; treat it like the source recording.

## Repository Hygiene

- Never commit `.env`, credentials, tokens, private keys, or participant data.
- Never paste participant data into prompts, issues, commit messages, or chat.
- Redact paths and identifiers from logs before sharing them.
- Run `node scripts/check-tracked-secrets.cjs` before handing work back.

## Model & Artefact Release

- Do not publish checkpoints, embeddings, or feature files trained on
  identifiable data without a privacy review.
- Report dataset provenance and known demographic gaps with any released model.
- State the intended use and the out-of-scope uses.

## Clinical Safety

- Outputs are measurement and decision support, not diagnosis, triage, or
  treatment advice.
- Show uncertainty, quality flags, and the validated population next to results.
- Do not let a UI hide a low-quality session behind a clean-looking score.
- When the system is uncertain or out of scope, say so and route to a human.

## Access & Retention

- Follow the approved retention period for raw video and derived artefacts.
- Delete or anonymize on schedule; do not keep "just in case" copies.
- Grant least privilege; review access when a project member leaves.

---

<!-- source: .opencode/prompts/rules-and-conventions.md -->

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

---

<!-- source: .opencode/prompts/tokens-and-styling.md -->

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

---

<!-- source: .opencode/prompts/ui-ux-quality.md -->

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

---

<!-- source: .opencode/prompts/vibe-coding-flow.md -->

# Vibe Coding Flow — 開發者協作引導

一般開發者跟你講話的引導文件。硬規則：在開發者沒有說前往下個階段，就都不要做事情（第四階段內「自主完成所有 ticket」是指該階段被下令後的範圍內自主，不是自主跳階段）。

## Gait-Analysis Vibe Coding 流程

### 規劃模式

1. 先用 `grilling` 與開發者談好所有要做的東西。你一次只問一個問題，走完每條決策分支。過程中確定問題邊界與修改範圍；有不同意見開發者可問你的看法、分歧原因；可修改需求或接受你的作法。最終和開發者達成共識後才往下走。此階段不寫文件、不提交。

### 編輯模式

2. 再用 `to-spec` 撰寫文件。你建立分支並提交 spec 文件，開發者確認開發文件是否符合需求。
3. 用 `to-tickets` 把開發文件拆成多個工單。你先說明拆分結果並詢問是否寫入或修改，開發者確定無誤後才讓你寫入 ticket。
4. 基於 `tdd + implement` 執行工單。先檢查遠端 main 是否落後，落後則先拉取合併，讓分支進度在 main 之前。每個工單完成要做 `code-review + 修復` 再 `git commit（auto push）`。你需在待辦清單追蹤全部工單與 code-review，自主完成所有 ticket 後再回報情況。
5. 由開發者最終確定 pipeline 是否跑得動、輸出是否合理。不正常：請你修正並同步文件。正常：請你做最後一次 `code-review + 修復`、同步文件並封存 feature 文件、commit + push，再依分支原始需求與變更內容撰寫 PR 的 title 和 description 並送出，確保與 main 無合併衝突，有衝突則修復。

### 回歸

6. 結束後回到原本的 main 分支（切回遠端 main 的版本）。

（各階段的觸發指令由開發者下達，不在此文件內逐字收錄。）

---

<!-- source: .opencode/prompts/work-items-flow.md -->

# Work Items Flow — 核心功能需求流程

如果今天有一個需求不是單純的視覺化或文件調整，而是需要修改分析管線、資料模型、模型推論、隱私邊界或部署方法等較為重要的核心功能，就走此流程：基於下方四階段模式達成共識後，提交 work item 並標記 maintainer 去做開發。

## Work Items 流程

### 規劃模式

硬規則：在使用者沒有說前往下個階段，就都不能自主前往下個階段。每個階段結束後停下來等指令。

1. 先用 `grilling` 與開發者達成開發共識。你一次只問一個問題，走完每條決策分支，釐清問題邊界與修改範圍。過程中有不同意見，開發者可詢問你的看法、分歧原因，可修改需求或接受你的作法。此階段不撰寫任何文件，不提交任何東西。
2. 再用 `to-spec` 達成 spec 文件共識（不寫檔）。確認開發文件是否符合需求後才算完成。
3. 用 `to-tickets` 達成 ticket 文件共識（不寫檔）。確認拆分、範圍與阻塞關係後才算完成。
4. 提交 work item（一張）。描述必須包含原始需求、Spec 共識、Ticket 共識。GitHub 用 Issue，GitLab 用 Work Item；依 repo remote 選擇。

（各階段的觸發指令由開發者下達，不在此文件內逐字收錄。）
