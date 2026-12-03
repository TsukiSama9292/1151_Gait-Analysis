# External Transport Protocol

This protocol defines the minimum contract for testing the **whole** cadence-trust
scheme on a dataset that was not used to build it. It is deliberately narrower
than "external validation": a successful run shows that the frozen scheme can be
executed and measured on that dataset; it does not prove clinical validity or
generalisation beyond the tested population, reference system, camera setup, and
recording protocol.

The research rationale and pre-registered gates live in
`.scratch/cadence-trustworthiness/spec.md`; domain vocabulary is in `CONTEXT.md`.
This document is the operational contract.

The typed evaluator lives in `src/gait_analysis/external.py`; the artefact and
claim-scope assembly lives in `src/gait_analysis/external_report.py`. The
command-line entry point is `scripts/run_external_transport.py`.

## 1. What the harness tests

A run applies all four parts of the scheme with one participant-level split:

1. reliability features and the ridge error model,
2. P2 reliability-weighted fusion,
3. ESS abstention (`ESS >= 2`),
4. common-mode risk flags.

The harness never reduces the test to one model. A dataset that supplies only one
pose model per clip is reported as `not_testable` with
`reason="insufficient_models"` and no fusion, ESS, common-mode, accuracy,
coverage, calibration, or transport numbers.

The check is per clip and fails closed for the whole run. If any clip cannot
resolve to at least `min_models` after source-video extraction, the run is
`not_testable` (`insufficient_models` or `pose_extraction_unavailable`) rather
than silently dropping that clip and reporting a smaller transport result.

## 2. Minimal data contract

An adapter is any object that satisfies `ExternalDatasetAdapter`:

```python
class ExternalDatasetAdapter(Protocol):
    def load(self) -> ExternalDataset: ...
    def source_paths(self) -> Sequence[Path]: ...
```

`load()` returns one `ExternalDataset`. `source_paths()` returns every file whose
content affects the result, so the manifest can hash them. Adapters may construct
the dataclasses directly or call `external_dataset_from_payload()` with a
JSON-like mapping. `external_dataset_from_payload()` names the first missing or
malformed field in a `StageError("transport", ...)`.

### Dataset level

| Field | Required | Meaning |
|---|---|---|
| `dataset_id` | yes | Stable identifier used in the artefact and manifest |
| `reference_system` | yes | Name of the reference measurement (for example `Xsens`, `OptoGait`) |
| `clips` | yes | One or more `ExternalClip` records |
| `contract_version` | recommended | Contract version; defaults to `1.0`, any other value is rejected |
| `adapter_name` | recommended | Human-readable adapter identity |
| `is_synthetic` | recommended | `true` only for a fixture; never for a real dataset |
| `pose_runner` | optional | `ExternalPoseRunner` used when a clip has source video but no generated models |
| `metadata` | optional | Adapter-specific provenance; not used for computation, except `metadata.hand_calculated=true` enables the hand-calculated synthetic claim |

### Clip level

| Field | Required | Meaning |
|---|---|---|
| `clip_id` | yes | Unique recording identifier; not a path containing participant identifiers |
| `clip_key` | yes | Unique analysis key; also used for clip-level reference lookup |
| `participant_id` | yes | Pseudonymous participant identifier |
| `reference_cadence_steps_min` | yes | Positive reference cadence for this clip |
| `fps` | yes | Positive source frame rate |
| `view` | yes | `sagittal`, `frontal`, `oblique`, or `unknown` |
| `models` | yes unless source video + runner | At least the configured `min_models` (default two); three preferred |
| `source_video` | yes when `models` is empty | Source video identifier or path for a pose runner |
| `sharpness_laplacian_variance` | optional | Video-level sharpness; `None` sets the usual unavailable flag |

`fps` is the source frame rate. Pose timing comes from `timestamps_s`, so a pose
track may legitimately be sampled below the source rate; a mismatch above 5%
between the declared `fps` and the median timestamp spacing is reported as a
`timestamp_fps_mismatch` warning instead of being accepted silently.

### Pose model level

| Field | Required | Meaning |
|---|---|---|
| `model` | yes | Unique model name within the clip |
| `cadence_steps_min` | yes | Positive cadence produced by this model |
| `timestamps_s` | yes | Strictly increasing timestamps in seconds |
| `joints` | yes | Six common-mode joints: `LHip`, `RHip`, `LKnee`, `RKnee`, `LAnkle`, `RAnkle` |
| `acf_peak` | optional | Precomputed periodicity peak; otherwise the harness computes a fallback |

When `acf_peak` is absent, the harness computes the per-side autocorrelation
peak from the ankle `y_px` signal over the `EventConfig` lag window
(`acf_min_lag_s` to `acf_max_lag_s`) and reduces the two sides with `min`, the
same definition used by the event stage. The fallback cannot reproduce the
event stage's band-pass filter, so adapters that already computed the frozen
feature should supply `acf_peak` directly. A clip too short for the lag window
has no estimable periodicity peak: the harness returns `None` and flags the
feature as `acf_unavailable` rather than inventing `0.0`. (The event stage uses
`0.0` as its no-periodicity value; the external contract keeps missingness
explicit.)

A fallback run is explicitly **not canonical**. The clip row records
`acf_fallback_models`, the artefact records `acf_fallback=true`, and the claim
scope removes the "frozen scheme" claim. A real run that uses the fallback is
written as `failed_debug` even when the worktree is clean and the expected
counts match. Supply `acf_peak` for any run intended to support the frozen
reliability feature.

Each joint supplies `x_px`, `y_px`, and `confidence`. The three arrays must have
the same length as `timestamps_s`; finite values are required where present;
confidence must be non-negative. Missing keypoints are represented by `NaN`, not
by sentinel coordinates. Every clip must contain at least two finite keypoints
per joint track, and every clip needs at least `min_models` models unless a pose
runner produces them from source video.

Validation rejects duplicate `clip_id` or `clip_key`, non-positive reference
cadence, non-positive fps, unknown views, duplicate model names, non-increasing
timestamps, mismatched array lengths, negative confidence, empty source-video
strings, and out-of-range `acf_peak` values. The payload
parser and validation name the clip and field rather than surfacing a bare
`KeyError`; adapters that construct the dataclasses directly get the dataclass
error instead. Contract-shape problems are errors; readiness problems such as a
single-model clip or a missing pose runner are warnings so the evaluator can
still return a typed `not_testable` report instead of crashing. Mixed views are
also only a warning: a run that proceeds pools the views and `claim_scope`
removes any view-specific claim. Mixed views never by themselves make a dataset
`not_testable`.

## 3. Participant-level split

The split is leave-one-participant-out, with no exception:

- For held-out participant `p`, training uses every clip from every other
  participant.
- All of `p`'s clips are test clips, regardless of view or condition.
- Reliability standardisation, imputation, ridge coefficients, and common-mode
  quartile thresholds are fitted on the training participants only.
- Fusion weights, ESS abstention, and common-mode rules are frozen and applied
  unchanged to the held-out participant.
- No frame, window, or clip from `p` enters training.

The harness refuses to run when fewer than two participants remain, or when a
fold would have fewer than four training clips (the minimum needed to fit the
common-mode thresholds). It reports `not_testable` with a named reason instead
of silently changing the split.

Accuracy is aggregated to one value per participant before any mean or
interval: the participant cadence is the **median** of that participant's
accepted clip cadences, and the participant reference is the median of the
corresponding clip references. Participant-level MAE, bias, bootstrap CI, and
worst-participant MAE are computed from those rows. Clip-level errors remain
descriptive and feed coverage, ESS, common-mode, calibration, and ranking; they
must not be treated as independent participant samples.

The external `missing_rate` feature is recomputed from the supplied keypoints
and the frozen low-confidence threshold. It is not a replay of the preprocessing
stage's internal missingness mask, so a preprocessing variant that imputes or
drops frames earlier can produce a different value. The raw keypoint inputs are
hashed in the manifest, and the frozen low-confidence threshold is recorded in
the config block.

## 4. Frozen config and no tuning

`ExternalTransportConfig` inherits the pre-registered `TransportConfig` gates
unchanged and adds only:

| Field | Default | Purpose |
|---|---|---|
| `calibration_bins` | `5` | Quantile bins for the calibration report |
| `confidence_error_threshold_steps_min` | `5.0` | Error threshold used to define a silent failure |
| `min_models` | `2` | Minimum models per clip for the full scheme |
| `event` | `EventConfig()` | Event/ACF lag window used only by the ACF fallback |

The reliability, fusion, and gate settings come from the inherited config. The
seed, config hash, package versions, code commit, and input hashes are written to
the run manifest. A run must not choose thresholds, features, models, or
participants after looking at the external results. If a dataset needs a
different contract or a different gate, that is a new pre-registration, not a
tuning step.

## 5. Reported outputs

A tested run writes one JSON artefact with:

| Block | Contents |
|---|---|
| `design` | Expected/observed participants and clips, fold count, completeness, excluded clips |
| `folds` | Held-out participant, training participants, training/test clip keys, fold MAE, fitted common-mode thresholds |
| `clips` | FPS, camera view, frame count, model cadences, per-model sigma, P2 weights, missing rates, ACF peaks, fused cadence, reference, absolute error, predicted error, ESS, flags, common-mode worst signals, ACF-fallback models, retention reason |
| `participants` | Median estimated cadence, median reference, participant MAE and bias |
| `accuracy` | Participant-level MAE (primary endpoint) with bootstrap CI and worst participant, clip-level MAE, bias, Pearson r, retained and primary-set accuracy, per-model descriptive accuracy |
| `coverage_80` | Pre-registered 80% coverage selection, retained clips, exclusions |
| `false_confidence` | Clips where every model exceeds the error threshold, and how many still pass ESS/common-mode |
| `calibration` | Spearman rho, within-participant rho, subject-clustered intervals, and quantile bins |
| `t1` | Ranking check: predicted error vs absolute error, threshold 0.30 |
| `t2` | Coverage check: retained clips vs `floor(0.8 * n)` and participant count |
| `claim_scope` | Supported and unsupported statements for this run |

Accuracy is participant-level. The primary endpoint is the mean of participant
MAEs after median aggregation within each participant; `accuracy` also carries
the participant-clustered bootstrap interval and the worst participant MAE.
The report keeps three separate points: the full set (`n_clips`), the retained
selective set (`retained_n_clips`), and the primary set after subject exclusion
(`primary_n_clips`). `primary_*` is the pre-registered selective statistic and
is not labelled as 80% coverage when the retained target was missed.
Clip-level rows are descriptive and feed coverage, ESS, common-mode,
calibration, and ranking. Intervals resample participants, not clips. Per-model
accuracy is clip-level and descriptive; it is not the transport endpoint.

### False-confidence definition

The denominator is the set of clips where **every** model is more than
`confidence_error_threshold_steps_min` away from the reference. The numerator is
the subset that still has `ESS >= min_ess` and no common-mode risk flag. A high
rate means the scheme is confidently wrong; it is a failure signal, not a
success metric.

### T1 and T2

T1 is the pre-registered rank check: Spearman rho between predicted absolute
error and observed absolute error, with a participant-clustered interval. The
four-way rule is: `supported` when the point estimate is at least `0.30` and
the lower CI is above `0`; `not_supported` when the upper CI is below `0.30`;
`not_estimable` when the rho or either interval bound cannot be computed (for
example too few participants or no rank variation); otherwise `inconclusive`.
A result is never called supported just because the point estimate clears the
threshold.

T2 uses the pre-registered clip target `floor(0.8 * n_clips)` and requires at
least the configured number of primary participants. Its status is `reached` or
`not_estimable`; there is no `not_supported` state. Actual coverage is reported
separately (for example, `35/44 = 79.5%`) and is not rounded up to "80%".

## 6. Manifest fields

`TransportEvaluator.evaluate()` returns a typed report; it does not write files.
The CLI (`scripts/run_external_transport.py`) owns the manifest, artefact
routing, and hashing. Every CLI run writes `<artefact>.manifest.json` next to
the artefact. It records:

- `run_id`, `created_at_utc`, `finished_at_utc`
- `git_commit`, `git_dirty`, `uv_lock_sha256`
- full `config` and `config_sha256`; the artefact's `config` block is the same
  mapping, so `config_hash(artefact["config"]) == artefact["config_sha256"]`
- `seed`, `python_version`, machine, and package versions
- every input path with SHA256 and byte count
- every output path with SHA256 and byte count
- notes: dataset ID, reference system, adapter, synthetic flag, stage, fold
  participants, and `acf_fallback` (whether any clip used the raw-signal ACF
  fallback)

An artefact is canonical only when the dataset was tested, the design was
complete (including no excluded incomplete clips), the worktree was clean, and
no clip used the ACF fallback. A real dataset must pass explicit
`--expected-participants` and `--expected-clips`; omitting them can never
produce a canonical artefact.
Synthetic fixtures use `artifact_role="synthetic_fixture"` even when the
worktree is dirty; a real tested run that is dirty or design-incomplete uses
`artifact_role="failed_debug"`; a rejected dataset uses
`artifact_role="not_testable"`. Neither a synthetic nor a failed artefact may be
cited as external validation.

For a real dataset, the default output is `results/external_transport.json`.
When the run is not canonical, the default target is
`results/external_transport.failed.json`, so a failed or not-testable run cannot
overwrite the canonical artefact. Passing `--out` explicitly overrides this
routing; use it only for a deliberate destination.

## 7. Dataset readiness matrix

| Dataset | Multi-model pose | Source RGB | Reference cadence | Full scheme testable | What it can answer |
|---|---|---|---|---|---|
| TOAGA | 3 models (AlphaPose, Detectron, OpenPose) | Yes (`Videos.zip`) | Xsens | Yes, through the cross-camera transport design | RQ1–RQ3; RQ4 camera transport; not a new population or protocol |
| Health&Gait | 1 model (AlphaPose) | No, silhouettes only | OptoGait | No: `ESS=1`, cross-model deviation is undefined | Single-model portability only; cannot test fusion, ESS, common-mode, or transport |
| Future external | At least 2 models, or source RGB plus a pose runner | Required when models are not supplied | Required per clip | Yes, once an adapter exists | External validation of the frozen scheme; not yet executed |

The matrix is a statement about what the data can support, not a claim that every
row has been run. TOAGA is used for the internal and cross-camera analyses, not
as an external dataset. Health&Gait remains an appendix caution.

## 8. Supported and unsupported claims

A tested run may support:

- the frozen scheme was applied to held-out participants without tuning
  (removed when `acf_fallback=true`, because the reliability feature was then
  computed by the documented raw-signal fallback);
- participant-level accuracy, coverage, false-confidence, calibration, and
  T1/T2 are reported with their pre-registered statuses;
- the dataset's adapter met the minimum contract, or failed with a named reason.

A synthetic run additionally supports only that the harness executed end to end
on that fixture. The hand-calculated cadence/T1/T2 claim is emitted only when the
adapter marks the fixture with `metadata={"hand_calculated": true}`; other
synthetic datasets do not inherit it.

A run does **not** support:

- clinical validation, diagnosis, fall prediction, or treatment effect;
- external validity beyond the tested population, reference system, camera
  setup, and recording protocol;
- deployment when T1 or T2 is not supported;
- the frozen ACF reliability feature when `acf_fallback=true`; that run used the
  documented raw-signal approximation;
- any claim that a synthetic fixture demonstrates real-world performance.

## 9. Synthetic contract fixture

`tests/external_fixtures.py` contains a hand-calculable end-to-end fixture:

- 10 participants, 2 clips each (one `easy`, one `hard`), 3 models.
- Easy: all models are reference + 1.
- Hard: models are reference + 1, + 2, and + 4; the fused value is reference + 2.
- Expected participant MAE is 1.5. The retained and primary clip-level MAE is
  1.375; the primary participant-level MAE is 1.3.
- Expected T1 rho is 1.0 (`supported`).
- Expected T2 target is `floor(0.8 * 20) = 16`, and 16 clips are retained
  (`reached`).

The fixture also includes:

- a single-model dataset and a mixed-model dataset, both of which fail closed
  instead of dropping clips;
- a source-video dataset without a runner and one with a runner that supplies
  two models, covering pose-extraction failure and success;
- a three-clip participant whose mean and median disagree, proving the
  participant aggregation uses the median;
- a participant retained on one of three clips, proving the primary set excludes
  that subject while the retained set still reaches the target;
- a raw periodic ankle fixture without precomputed ACF peaks, including a flat
  right ankle that makes the per-side `min` reduction exactly zero.
- an ACF-fallback dataset with no precomputed peaks, which is marked
  non-canonical and narrows the claim scope;
- a non-synthetic, real-shaped adapter used only to exercise canonical,
  `failed_debug`, and `not_testable` output routing.

None of them is a substitute for a real external dataset.

## 10. Running the harness

```bash
# Synthetic contract test
uv run python scripts/run_external_transport.py \
  --adapter tests/external_fixtures.py:SYNTHETIC_ADAPTER

# A real adapter
uv run python scripts/run_external_transport.py \
  --adapter path/to/adapter.py:ADAPTER \
  --expected-participants 20 \
  --expected-clips 60
```

The output defaults to `results/external_transport_synthetic.json` for a
synthetic dataset and `results/external_transport.json` for a real dataset. A
real run that is dirty, design-incomplete, or not testable is written to the
corresponding `.failed.json` path unless `--out` is given explicitly. Always
pass `--out` for experiments so a synthetic or exploratory run cannot overwrite
a canonical result.
