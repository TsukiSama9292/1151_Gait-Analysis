"""Run participant-level conformal calibration for Detectron cadence.

Inputs are the canonical internal, fusion, and reliability artefacts. The
internal artefact supplies the 88 complete-case clip keys and the published
Detectron subject errors used as a parity check; fusion and reliability supply
the clip cadences, references, and the 97-clip Detectron sensitivity set. The
library owns the conformal intervals, coverage summaries, and decisions.

Usage:
    uv run gait calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.calibration import (
    ConformalCalibrationConfig,
    build_calibration_analysis,
    build_risk_conditional_analysis,
    compare_subject_estimates,
    design_is_complete,
    internal_detectron_subjects,
    load_detectron_subjects,
    risk_scores_from_reliability,
)
from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    source_artefact_record,
    write_json_atomic,
)
from gait_analysis.source_chain import require_canonical_sources

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INTERNAL = REPO_ROOT / "results" / "internal.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_OUT = REPO_ROOT / "results" / "calibration.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-results", type=Path, default=DEFAULT_INTERNAL)
    parser.add_argument("--internal-manifest", type=Path, default=None)
    parser.add_argument("--fusion-results", type=Path, default=DEFAULT_FUSION)
    parser.add_argument("--fusion-manifest", type=Path, default=None)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow dirty-tree source artefacts for local reproduction; "
        "manifests still record git_dirty",
    )
    add_ignore_dirty_path_argument(parser)
    args = parser.parse_args(argv)
    ignored_paths = parse_ignore_dirty_paths(
        parser,
        args.ignore_dirty_path,
        repo_root=args.repo_root,
        results_dir=Path(args.out).resolve().parent,
    )

    internal_manifest_path = args.internal_manifest or args.internal_results.with_suffix(
        ".manifest.json"
    )
    fusion_manifest_path = args.fusion_manifest or args.fusion_results.with_suffix(".manifest.json")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    for path, label in (
        (args.internal_results, "internal artefact"),
        (internal_manifest_path, "internal manifest"),
        (args.fusion_results, "fusion artefact"),
        (fusion_manifest_path, "fusion manifest"),
        (args.reliability_results, "reliability artefact"),
        (reliability_manifest_path, "reliability manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    internal_payload = _load(args.internal_results)
    internal_manifest = _load(internal_manifest_path)
    fusion_payload = _load(args.fusion_results)
    fusion_manifest = _load(fusion_manifest_path)
    reliability_payload = _load(args.reliability_results)
    reliability_manifest = _load(reliability_manifest_path)
    require_canonical_sources(
        parser,
        internal_path=args.internal_results,
        internal_payload=internal_payload,
        internal_manifest=internal_manifest,
        fusion_path=args.fusion_results,
        fusion_payload=fusion_payload,
        fusion_manifest=fusion_manifest,
        reliability_path=args.reliability_results,
        reliability_payload=reliability_payload,
        reliability_manifest=reliability_manifest,
        require_clean=not args.allow_dirty,
    )

    config = ConformalCalibrationConfig()
    primary_set = load_detectron_subjects(
        fusion_payload, reliability_payload, complete_case_only=True
    )
    sensitivity_set = load_detectron_subjects(
        fusion_payload, reliability_payload, complete_case_only=False
    )
    expected_universe = {
        "internal": internal_payload.get("n_clips_all"),
        "fusion": fusion_payload.get("n_clips"),
    }
    for label, value in expected_universe.items():
        if value != primary_set.summary.n_unique_clips:
            parser.error(
                f"{label} artefact clip universe ({value}) does not match fusion clips "
                f"({primary_set.summary.n_unique_clips})"
            )
    expected_primary_keys = tuple(
        sorted(str(key) for key in internal_payload["complete_case_clip_keys"])
    )
    if primary_set.clip_keys != expected_primary_keys:
        parser.error("complete-case Detectron clip set does not match the internal artefact")
    expected_missing = {
        str(model): int(count)
        for model, count in dict(internal_payload.get("missing_by_model", {})).items()
    }
    if dict(primary_set.summary.missing_by_model) != expected_missing:
        parser.error("missing-model counts do not match the internal artefact")
    parity = compare_subject_estimates(
        primary_set.subjects,
        internal_detectron_subjects(internal_payload),
        reference="internal.json coverage_100 B3 subject_errors",
    )
    if not parity.match:
        parser.error(
            "Detectron subject estimates disagree with internal.json: "
            + "; ".join(parity.mismatches)
        )

    primary = build_calibration_analysis(
        primary_set.subjects,
        label="primary",
        n_clips=len(primary_set.clip_keys),
        clip_keys=primary_set.clip_keys,
        clip_set=primary_set.summary,
        config=config,
    )
    sensitivity = build_calibration_analysis(
        sensitivity_set.subjects,
        label="sensitivity",
        n_clips=len(sensitivity_set.clip_keys),
        clip_keys=sensitivity_set.clip_keys,
        clip_set=sensitivity_set.summary,
        config=config,
    )
    design_complete = design_is_complete(primary, sensitivity, config)
    expected_risk_clips = {
        str(row["clip_key"]): str(row["participant_id"])
        for row in fusion_payload["clips"]
        if "Detectron" in row["models"]
    }
    risk_conditional = None
    risk_conditional_error = None
    if design_complete:
        try:
            risk_scores = risk_scores_from_reliability(
                reliability_payload,
                participant_ids=primary.participants,
                expected_clip_participants=expected_risk_clips,
            )
            n_score_clips = sum(score.n_clips for score in risk_scores)
            risk_conditional = build_risk_conditional_analysis(
                primary_set.subjects,
                risk_scores,
                config=config,
                score_clip_set=(
                    f"all {n_score_clips} Detectron clips in the reliability artefact; "
                    f"primary calibration uses {primary.n_clips} complete-case clips"
                ),
            )
        except StageError as exc:
            risk_conditional_error = str(exc)
    else:
        risk_conditional_error = "design incomplete; risk-conditional panel skipped"

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config=asdict(config),
        input_paths=[
            args.internal_results,
            internal_manifest_path,
            args.fusion_results,
            fusion_manifest_path,
            args.reliability_results,
            reliability_manifest_path,
        ],
        seed=config.bootstrap_seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "stage": "calibration",
            "primary_estimator": "Detectron",
            "analysis_unit": "participant median of accepted clip cadences",
            "risk_conditional_role": "secondary_descriptive",
            "risk_score_source": (
                "reliability.json predictions[model=Detectron].sigma_hat_steps_min "
                "(leave-one-subject-out out-of-fold)"
            ),
            "source_internal": display_path(args.internal_results, args.repo_root),
            "source_fusion": display_path(args.fusion_results, args.repo_root),
            "source_reliability": display_path(args.reliability_results, args.repo_root),
        },
    )

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "primary_estimator": "Detectron",
            "analysis_unit": "participant median of accepted clip cadences",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "source_internal": source_artefact_record(
            args.internal_results, internal_manifest_path, internal_payload, args.repo_root
        ),
        "source_fusion": source_artefact_record(
            args.fusion_results, fusion_manifest_path, fusion_payload, args.repo_root
        ),
        "source_reliability": source_artefact_record(
            args.reliability_results,
            reliability_manifest_path,
            reliability_payload,
            args.repo_root,
        ),
        "design": {
            "expected_participants": config.expected_participants,
            "expected_primary_clips": config.expected_primary_clips,
            "expected_sensitivity_clips": config.expected_sensitivity_clips,
            "observed_primary_clips": primary.n_clips,
            "observed_sensitivity_clips": sensitivity.n_clips,
            "observed_participants": primary.n_participants,
            "complete": design_complete,
        },
        "parity": asdict(parity),
        "primary": asdict(primary),
        "sensitivity": asdict(sensitivity),
        "risk_conditional": (asdict(risk_conditional) if risk_conditional is not None else None),
        "risk_conditional_error": risk_conditional_error,
        "artifact_role": (
            "canonical"
            if design_complete and (not manifest.git_dirty or args.allow_dirty)
            else "failed_debug"
        ),
    }

    target = canonical_out if payload["artifact_role"] == "canonical" else failed_out
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest.write(target.with_suffix(".manifest.json"))

    summary = {
        "run_id": manifest.run_id,
        "git_dirty": manifest.git_dirty,
        "artifact_role": payload["artifact_role"],
        "design_complete": design_complete,
        "parity_match": parity.match,
        "primary": {
            "n_clips": primary.n_clips,
            "n_participants": primary.n_participants,
            "targets": [
                {
                    "coverage_target": target_row.coverage_target,
                    "hits": target_row.hits,
                    "n": target_row.n_participants,
                    "mean_width_steps_min": target_row.mean_width_steps_min,
                    "status": target_row.decision.status,
                }
                for target_row in primary.targets
            ],
        },
        "sensitivity": {
            "n_clips": sensitivity.n_clips,
            "n_participants": sensitivity.n_participants,
            "targets": [
                {
                    "coverage_target": target_row.coverage_target,
                    "hits": target_row.hits,
                    "n": target_row.n_participants,
                    "mean_width_steps_min": target_row.mean_width_steps_min,
                    "status": target_row.decision.status,
                }
                for target_row in sensitivity.targets
            ],
        },
        "risk_conditional": (
            {
                "role": risk_conditional.role,
                "n_participants": risk_conditional.n_participants,
                "n_score_clips": risk_conditional.n_score_clips,
                "score_clip_set": risk_conditional.score_clip_set,
                "low_n": risk_conditional.low.n_participants,
                "high_n": risk_conditional.high.n_participants,
                "size_gate_passed": risk_conditional.size_gate_passed,
                "targets": [
                    {
                        "group": group.label,
                        "coverage_target": target_row.coverage_target,
                        "estimable": target_row.summary.estimable,
                        "hits": target_row.summary.hits,
                        "n": target_row.summary.n_participants,
                        "mean_width_steps_min": target_row.summary.mean_width_steps_min,
                    }
                    for group in (risk_conditional.low, risk_conditional.high)
                    for target_row in group.targets
                ],
            }
            if risk_conditional is not None
            else None
        ),
        "risk_conditional_error": risk_conditional_error,
        "out": str(target),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
