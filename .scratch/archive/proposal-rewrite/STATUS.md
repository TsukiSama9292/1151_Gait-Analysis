# Proposal Rewrite — Rescue Status

**Date:** 2026-11-17 19:55  
**Branch:** `feat/proposal-rewrite-v2`  
**Scope decision:** deliverable reset from a 12-ticket full validation package to a
20-page pilot-results + three-week proposal deck.

## Delivered

- Tickets 01–05 are completed and committed.
- Ticket 06 harness is committed in `fa41f7b`; status is `blocked` because this
  machine has no TOAGA pose root. The harness and its tests are green, but there
  is no `results/stress_pose.json` and none is claimed.
- 20-page deck: `docs/proposal-2026-11-18/先導提案_2026-11-18.pptx` and `.pdf`.
- Deck builder: `docs/proposal-2026-11-18/build_pilot_deck.py`.
- Deck check: `docs/proposal-2026-11-18/check_pilot_deck.py`.
- Literature support: page 15 maps each design choice to prior work; full
  citations and DOIs are in `docs/proposal-2026-11-18/references.md` and in the
  page-15 speaker notes. The page explicitly separates "prior work says this is
  feasible" from "this pilot proved it".
- Timeline synced to three weeks: the consensus document, deck, speaker script,
  and run checklist now use the same W1–W3 validation plan. No active document
  promises a 12-week build.
- New figures: `docs/proposal-2026-11-18/pilot/figures/pilot/`.
- All headline numbers are read from `results/internal.json`; prose numbers are
  guarded by assertions against the same run.

## Explicitly not done

| Item | Reason |
|---|---|
| Ticket 06 stress results | TOAGA pose root unavailable on this machine |
| Tickets 07–08 external validation | Health&Gait archive is 21/27 parts; `dataset_samples.zip` returned HTTP 503; inference not run |
| Ticket 09 image stress | Blocked by 07–08; no source video |
| Tickets 10–12 full 23-page assets and docs sync | Deferred; the 20-page deck reuses existing figures and does not claim a full spec build |

No synthetic substitute is presented as a TOAGA stress result. No AlphaPose-only
result is presented as multi-model external validation. No prior-work citation
is presented as a result of this pilot.

## Pilot verdict carried into the deck

- G1 fail: P2 MAE 1.311 vs threshold 1.20.
- G3 fail: false-confidence 1/1; denominator retained as required.
- G4 pass: overall Spearman rho 0.366; within-subject 0.606.
- G2 / S1 / S2 not estimable: 53/100 clips retained, `primary_coverage=0.53`.
- P2 is effectively tied with Median3 (delta -0.014, Wilcoxon p=1.0) and loses to
  Detectron (0 wins, 10 ties, 1 loss).

## Next actions

1. Mount the TOAGA pose corpus and run:

   ```bash
   uv run python scripts/run_stress_pose.py --pose-root <TOAGA_ROOT>/pose
   ```

2. Complete the Health&Gait archive and run tickets 07–08.
3. Only after those are green, decide whether to rebuild the full 23-page
   technical-spec deck (tickets 10–12) or keep this 20-page pilot/proposal deck.
