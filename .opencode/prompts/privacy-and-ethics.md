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
