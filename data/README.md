# Data directory

`data/` is git-ignored except for this file.

## Suggested layout

```
data/
├── raw/<participant>/<session>/video.mp4
├── raw/<participant>/<session>/metadata.json
├── processed/<participant>/<session>/...
└── derived/<participant>/<session>/<run_id>/...
```

## Rules

- Raw recordings are immutable. Never edit, re-encode, or overwrite a raw file
  in place.
- Use pseudonymous participant IDs. Never use names, dates of birth, hospital
  IDs, emails, or faces in paths.
- Keep the identity mapping outside the repository and access-controlled.
- Every derived artefact records the code commit, config, model version, and
  source recording hash that produced it.
- Do not commit videos, frames, pose dumps, embeddings, or model checkpoints
  trained on identifiable data.
- Follow the consent/IRB retention period and delete or anonymize on schedule.
