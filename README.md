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

## 參考文獻
所有人類可讀交付物共用同一份 IEEE 格式書目（共 26 條，來源為 `src/gait_analysis/bibliography.py`）。期末簡報只列前 12 條核心文獻，以下為論文與 README 共用的完整清單；識別碼核對紀錄見 `docs/references-verification.md`。

[1] S. Mehdizadeh, H. Nabavi, A. Sabo, T. Arora, A. Iaboni, and B. Taati, "Concurrent validity of human pose tracking in video for measuring gait parameters in older adults: a preliminary analysis with multiple trackers, viewing angles, and walking directions," Journal of NeuroEngineering and Rehabilitation, vol. 18, no. 1, Art. no. 139, 2021, doi: 10.1186/s12984-021-00933-0.
[2] S. Mehdizadeh, H. Nabavi, A. Sabo, T. Arora, A. Iaboni, and B. Taati, "The Toronto Older Adults Gait Archive: video and 3D inertial motion capture data of older adults' walking," Scientific Data, vol. 9, no. 1, Art. no. 398, 2022, doi: 10.1038/s41597-022-01495-z.
[3] K.-D. Ng, S. Mehdizadeh, A. Iaboni, A. Mansfield, A. J. Flint, and B. Taati, "Measuring gait variables using computer vision to assess mobility and fall risk in older adults with dementia," IEEE Journal of Translational Engineering in Health and Medicine, vol. 8, Art. no. 2100609, 2020, doi: 10.1109/JTEHM.2020.2998326.
[4] Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei, and Y. Sheikh, "OpenPose: realtime multi-person 2D pose estimation using part affinity fields," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 43, no. 1, pp. 172–186, 2021, doi: 10.1109/TPAMI.2019.2929257.
[5] K. Iskakov, E. Burkov, V. Lempitsky, and Y. Malkov, "Learnable triangulation of human pose," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 7717–7726, doi: 10.1109/ICCV.2019.00781.
[6] D. Regev and E. B. Bamani, "Confidence filtering in video-based gait assessment: measurement error versus selection shift," arXiv:2610.39704, 2026. [Online]. Available: https://arxiv.org/abs/2610.39704.
[7] S. Donahue, I. Djuraskovic, K. Shah, F. Sinz, R. Chafetz, and R. J. Cotton, "EMBC Special Issue: Calibrated uncertainty for trustworthy clinical gait analysis using probabilistic multiview markerless motion capture," IEEE Transactions on Biomedical Engineering, vol. 73, no. 8, pp. 2889–2898, 2026, doi: 10.1109/TBME.2026.3691128.
[8] R. J. Cotton and F. H. Sinz, "Biomechanical reconstruction with confidence intervals from multiview markerless motion capture," in Proc. Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC), 2025, pp. 1–7, doi: 10.1109/EMBC58623.2025.11253412.
[9] C. D. Pace, A. M. De Nunzio, C. De Stefano, F. Fontanella, and M. Molinara, "Uncertainty-aware mapping from 3D keypoints to anatomical landmarks for markerless biomechanics," arXiv:2603.26844, 2026. [Online]. Available: https://arxiv.org/abs/2603.26844.
[10] Z. Li, Z. Li, J. Gao, and Y. Gao, "Boundary-aware uncertainty-calibrated markerless multiview lower-limb pose-to-quality modeling for sports technique assessment," Image and Vision Computing, vol. 178, Art. no. 106324, 2027, doi: 10.1016/j.imavis.2026.106324.
[11] Y. Geifman and R. El-Yaniv, "SelectiveNet: a deep neural network with an integrated reject option," in Proc. 36th Int. Conf. Mach. Learn. (ICML), vol. 97, 2019, pp. 2151–2159. [Online]. Available: https://proceedings.mlr.press/v97/geifman19a.html.
[12] A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," arXiv:2107.07511, 2021. [Online]. Available: https://arxiv.org/abs/2107.07511.
[13] J. Zafra-Palma, N. Marín-Jiménez, J. Castro-Piñero, M. Cuenca-García, R. Muñoz-Salinas, and M. J. Marín-Jiménez, "Health & Gait: a dataset for gait-based analysis," Scientific Data, vol. 12, no. 1, Art. no. 44, 2025, doi: 10.1038/s41597-024-04327-4.
[14] H.-S. Fang, J. Li, H. Tang, C. Xu, H. Zhu, Y. Xiu, Y.-L. Li, and C. Lu, "AlphaPose: whole-body regional multi-person pose estimation and tracking in real time," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 6, pp. 7157–7173, 2023, doi: 10.1109/TPAMI.2022.3222784.
[15] J. Stenum, C. Rossi, and R. T. Roemmich, "Two-dimensional video-based analysis of human gait using pose estimation," PLOS Computational Biology, vol. 17, no. 4, Art. no. e1008935, 2021, doi: 10.1371/journal.pcbi.1008935.
[16] Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, and R. Girshick, "Detectron2," 2019. [Online]. Available: https://github.com/facebookresearch/detectron2.
[17] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4878–4887, arXiv:1705.08500. [Online]. Available: https://arxiv.org/abs/1705.08500.
[18] V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World. New York, NY, USA: Springer, 2005, doi: 10.1007/b106715.
[19] R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, "Predictive inference with the jackknife+," Annals of Statistics, vol. 49, no. 1, pp. 486–507, 2021, doi: 10.1214/20-AOS1965.
[20] C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," Biometrika, vol. 26, no. 4, pp. 404–413, 1934, doi: 10.1093/biomet/26.4.404.
[21] J. M. Bland and D. G. Altman, "Statistical methods for assessing agreement between two methods of clinical measurement," The Lancet, vol. 327, no. 8476, pp. 307–310, 1986, doi: 10.1016/S0140-6736(86)90837-8.
[22] G. S. Collins, J. B. Reitsma, D. G. Altman, and K. G. M. Moons, "Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement," BMJ, vol. 350, Art. no. g7594, 2015, doi: 10.1136/bmj.g7594.
[23] E. W. Steyerberg and Y. Vergouwe, "Towards better clinical prediction models: seven steps for development and an ABCD for validation," European Heart Journal, vol. 35, no. 29, pp. 1925–1931, 2014, doi: 10.1093/eurheartj/ehu207.
[24] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall/CRC, 1993, doi: 10.1007/978-1-4899-4541-9.
[25] R. Caruana, A. Niculescu-Mizil, G. Crew, and A. Ksikes, "Ensemble selection from libraries of models," in Proc. 21st Int. Conf. Mach. Learn. (ICML), 2004, p. 18, doi: 10.1145/1015330.1015432.
[26] J. H. Holland, Adaptation in Natural and Artificial Systems. Ann Arbor, MI, USA: University of Michigan Press, 1975. [Online]. Available: https://openlibrary.org/books/OL5070129M.
