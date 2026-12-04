# Data directory

`data/` is git-ignored except for this file.

## Layout

```
data/
├── raw/<participant>/<session>/video.mp4
├── raw/<participant>/<session>/metadata.json
├── external/<dataset>/...              # downloaded public datasets
├── processed/<participant>/<session>/...
└── derived/<stage>/<input-stem>/<run_id>/...
```

`data/external/health_and_gait/` holds the Health&Gait archive. TOAGA pose
CSVs may be staged in a scratch location during analysis; the run manifest
records the resolved input path and input SHA256, and the notes record the
dataset identifier and source.

## External transport harness

External transport adapters read datasets from `data/external/<dataset>/`.
Those files are read-only inputs, and every source path is hashed in the run
manifest. A real run must pass `--expected-participants` and `--expected-clips`
to be canonical. Artefacts are written under `results/`, never back into
`data/`. See `docs/external-transport-protocol.md` for the contract.

## Download manifest

`data/external/health_and_gait/download_manifest.json` records the Zenodo
record `14039922`, its DOI and title, the 27 archive files (25 split volumes
`Health_Gait.z01`–`z25` plus `Health_Gait.zip` and `dataset_samples.zip`),
Zenodo MD5 checksums, download status, and the local SHA256 of completed
files. Re-running `scripts/fetch_health_and_gait.py` resumes partial files,
verifies checksums, and skips completed files.

## Rules

- Raw recordings are immutable. Never edit, re-encode, or overwrite a raw file
  in place.
- Downloaded archives are read-only inputs by convention; extract into
  `data/derived/` or a scratch location instead of editing the archive.
- Use pseudonymous participant IDs. Never use names, dates of birth, hospital
  IDs, emails, or faces in paths.
- Keep the identity mapping outside the repository and access-controlled.
- Every derived artefact is accompanied by a run manifest recording the code
  commit, config hash, package versions, input hashes, and output hashes.
- Do not commit videos, frames, pose dumps, embeddings, or model checkpoints
  trained on identifiable data.
- Follow the consent/IRB retention period and delete or anonymize on schedule.
