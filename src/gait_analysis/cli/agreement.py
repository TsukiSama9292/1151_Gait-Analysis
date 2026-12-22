"""Run the cross-model agreement and common-mode analysis.

The runner joins the canonical reliability predictions with the canonical
fusion clips, keeps complete three-model clips, and reports the between-model
cadence range against the largest true error. Intervals are participant
clustered. The common-mode failure count reuses the fusion gate definition; the
heuristic risk flags are reported separately as rule-based warnings.

Usage:
    uv run gait agreement
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.agreement import (
    AgreementInterval,
    AgreementObservation,
    analyze_agreement,
    build_agreement_observations,
    common_mode_failure_rate,
    summarize_heuristic_flags,
)
from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.evaluation import EvaluationConfig, load_fusion_clips
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    source_artefact_record,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.reliability import load_reliability_predictions

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_OUT = REPO_ROOT / "results" / "agreement.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--fusion-results", type=Path, default=DEFAULT_FUSION)
    parser.add_argument("--fusion-manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--expected-clips", type=int, default=88)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help=(
            "write a failed run to --out instead of the .failed artefact; "
            "the artifact_role stays failed_debug"
        ),
    )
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

    for path, label in (
        (args.reliability_results, "reliability artefact"),
        (args.fusion_results, "fusion artefact"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    fusion_manifest_path = args.fusion_manifest or args.fusion_results.with_suffix(".manifest.json")
    for path, label in (
        (reliability_manifest_path, "reliability manifest"),
        (fusion_manifest_path, "fusion manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    fusion_payload = json.loads(args.fusion_results.read_text(encoding="utf-8"))
    fusion_manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))

    problems = validate_source_artefact(
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        label="reliability",
        design_complete=reliability_payload.get("design_complete") is True,
        require_clean=not args.allow_dirty,
    )
    fusion_design = fusion_payload.get("design")
    problems += validate_source_artefact(
        fusion_payload,
        fusion_manifest,
        args.fusion_results,
        label="fusion",
        design_complete=(isinstance(fusion_design, dict) and fusion_design.get("complete") is True),
        require_clean=not args.allow_dirty,
    )
    if problems:
        parser.error("; ".join(problems))

    fusion_reliability = fusion_payload.get("source_reliability")
    if not isinstance(fusion_reliability, dict):
        parser.error("fusion artefact has no source_reliability block")
    if fusion_reliability.get("sha256") != sha256_file(args.reliability_results):
        parser.error("fusion artefact was not built from the supplied reliability artefact")
    if fusion_reliability.get("run_id") != reliability_payload.get("run_id"):
        parser.error("fusion artefact reliability run_id does not match the supplied artefact")

    config = EvaluationConfig(
        expected_participants=args.expected_participants,
        expected_complete_case_clips=args.expected_clips,
        bootstrap_seed=args.seed,
    )
    fusion_config = fusion_payload.get("config")
    if not isinstance(fusion_config, dict):
        parser.error("fusion artefact has no config block")
    fusion_min_ess = _payload_number(fusion_config, "min_ess", "fusion config", parser)
    if not math.isclose(fusion_min_ess, config.min_ess, rel_tol=0.0, abs_tol=1e-12):
        parser.error(
            f"fusion artefact uses min_ess={fusion_min_ess}, "
            f"but the agreement gate is configured with min_ess={config.min_ess}"
        )

    models_per_clip = fusion_payload.get("n_models_per_clip")
    if not isinstance(models_per_clip, dict):
        parser.error("fusion artefact has no n_models_per_clip block")
    source_complete = _payload_int(models_per_clip, "3", "n_models_per_clip", parser)
    if source_complete != args.expected_clips:
        parser.error(
            f"fusion artefact records {source_complete} complete three-model clips, "
            f"but --expected-clips is {args.expected_clips}"
        )
    source_participants = _payload_int(fusion_payload, "n_participants", "fusion artefact", parser)
    if source_participants != args.expected_participants:
        parser.error(
            f"fusion artefact records {source_participants} participants, "
            f"but --expected-participants is {args.expected_participants}"
        )

    predictions = load_reliability_predictions(reliability_payload)
    clips = load_fusion_clips(fusion_payload)
    fusion_n_clips = _payload_int(fusion_payload, "n_clips", "fusion artefact", parser)
    if fusion_n_clips != len(clips):
        parser.error(
            f"fusion artefact records {fusion_n_clips} clips, but its clip rows are {len(clips)}"
        )
    observations = build_agreement_observations(predictions, clips, config)
    report = analyze_agreement(observations, config)
    if report.n_clips != source_complete:
        parser.error(
            f"agreement join produced {report.n_clips} complete-case clips, "
            f"but the fusion artefact records {source_complete}"
        )
    heuristic = summarize_heuristic_flags(clips)
    flag_counts = fusion_payload.get("clip_flag_counts")
    if not isinstance(flag_counts, dict):
        parser.error("fusion artefact has no clip_flag_counts block")
    source_risk_flags = _payload_int(flag_counts, "common_mode_risk", "clip_flag_counts", parser)
    if source_risk_flags != heuristic.n_flagged_total:
        parser.error(
            f"fusion artefact records {source_risk_flags} common_mode_risk flags, "
            f"but the clip rows carry {heuristic.n_flagged_total}"
        )
    failure_rate, failure_rate_reason = common_mode_failure_rate(
        report.n_common_mode_failures, report.n_clips
    )
    if failure_rate is None:
        rate_sentence = f"A failure rate is not reported: {failure_rate_reason}."
    else:
        rate_sentence = f"The observed failure rate is {failure_rate:.3f}."

    participants = sorted({row.participant_id for row in observations})
    participants_complete = len(participants) == args.expected_participants
    clips_complete = report.n_clips == args.expected_clips
    overall_estimable = report.overall.estimate is not None and report.overall.ci_low is not None
    within_estimable = (
        report.within_subject.estimate is not None and report.within_subject.ci_low is not None
    )
    design_complete = (
        participants_complete and clips_complete and overall_estimable and within_estimable
    )

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    run_config = {
        "evaluation": asdict(config),
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
        },
    }
    manifest = new_run_manifest(
        config=run_config,
        input_paths=[
            args.reliability_results,
            reliability_manifest_path,
            args.fusion_results,
            fusion_manifest_path,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_reliability": display_path(args.reliability_results, args.repo_root),
            "source_fusion": display_path(args.fusion_results, args.repo_root),
            "stage": "agreement",
        },
    )
    canonical = design_complete and (not manifest.git_dirty or args.allow_dirty)

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": run_config,
        "evaluation_config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "analysis_unit": "complete-case unique clip with all three pose models",
            "subject_aggregation": (
                "not applicable; rank association is clip-level with "
                "participant-clustered intervals"
            ),
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "scope": {
            "analysis_role": "secondary_descriptive",
            "claim_scope": {
                "supported": (
                    "descriptive corpus-specific association between cross-model cadence "
                    "disagreement and maximum absolute cadence error, plus the observed "
                    "common-mode case count"
                ),
                "not_supported": (
                    "agreement as proof of correctness, a validated common-mode detector, "
                    "a universal abstention rule, clinical use, diagnosis, fall prediction, "
                    "treatment effect or treatment advice, external validation, or "
                    "cross-camera transport"
                ),
            },
            "camera_view": "top/bottom dual-camera; cameras are not hardware-synchronised",
            "frame_rate_hz": 30,
            "frame_rate_note": (
                "TOAGA corpus nominal 30 fps; cadence is aggregated upstream and is not "
                "re-derived from frames in this analysis"
            ),
            "coordinate_frame": "not_applicable; cadence is a temporal measure",
            "calibration_status": "not_applicable",
            "calibration_note": (
                "cadence is a temporal measure; the released pose CSVs carry no "
                "camera calibration and no metric stride length is reported"
            ),
            "missing_data": {
                "n_fusion_clips": len(clips),
                "n_complete_case_clips": report.n_clips,
                "n_participants": report.n_participants,
                "n_incomplete_clips": len(clips) - report.n_clips,
            },
        },
        "source_reliability": source_artefact_record(
            args.reliability_results,
            reliability_manifest_path,
            reliability_payload,
            args.repo_root,
        ),
        "source_fusion": source_artefact_record(
            args.fusion_results,
            fusion_manifest_path,
            fusion_payload,
            args.repo_root,
        ),
        "bootstrap": {
            "method": "participant-clustered percentile bootstrap",
            "replicates": config.bootstrap_replicates,
            "seed": config.bootstrap_seed,
            "confidence": config.bootstrap_confidence,
        },
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "observed_participants": len(participants),
            "observed_clips": report.n_clips,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "overall_estimable": overall_estimable,
            "within_subject_estimable": within_estimable,
            "n_common_mode_failures": report.n_common_mode_failures,
            "n_heuristic_flags_total": heuristic.n_flagged_total,
            "complete": design_complete,
        },
        "summary": {
            "n_clips": report.n_clips,
            "n_participants": report.n_participants,
            "median_cadence_range_steps_min": report.median_cadence_range_steps_min,
            "median_max_abs_error_steps_min": report.median_max_abs_error_steps_min,
            "overall": asdict(report.overall),
            "within_subject": asdict(report.within_subject),
        },
        "common_mode": {
            "definition": {
                "all_models_above_error_threshold": True,
                "error_threshold_steps_min": config.confidence_error_threshold_steps_min,
                "min_ess": config.min_ess,
                "comparison": (
                    "every model absolute error > error_threshold_steps_min and ESS >= min_ess"
                ),
                "source": (
                    "D10 definition: the false-confidence error threshold plus the fusion ESS gate"
                ),
            },
            "n_cases": report.n_common_mode_failures,
            "n_complete_case_clips": report.n_clips,
            "failure_rate": failure_rate,
            "failure_rate_reason": failure_rate_reason,
            "detection_status": "not_validated",
            "cases": [_case(row) for row in report.common_mode_cases],
            "limitation": (
                f"Observed common-mode cases: n={report.n_common_mode_failures}. "
                "The count is an existence observation, not a failure-rate estimate or a "
                "validated detector; do not generalise it or claim that abstention works."
            ),
        },
        "heuristic_flags": {
            **asdict(heuristic),
            "rule_based": True,
            "validated_detector": False,
            "note": (
                "common_mode_risk is a rule-based fusion flag based on pose signals; it "
                "is not a validated common-mode detector and must not be read as one."
            ),
        },
        "rows": [_row(row) for row in report.observations],
        "conclusion": {
            "supported": (
                "Cross-model disagreement is a warning signal, not proof of correctness: "
                "the observed overall Spearman rho is "
                f"{_format_interval(report.overall, config.bootstrap_confidence)}. "
                "Models can agree and still be wrong together."
            ),
            "not_supported": (
                "Correctness from agreement, a validated common-mode detector, a universal "
                "abstention threshold, diagnosis, fall prediction, treatment effect or "
                "treatment advice, external validation, or cross-camera transport."
            ),
            "common_mode_evidence": (
                f"Observed common-mode failures: n={report.n_common_mode_failures} out of "
                f"{report.n_clips} complete-case clips. {rate_sentence} The count is "
                "reported with its n and must not be generalised."
            ),
        },
    }

    target = canonical_out if (canonical or args.allow_failed) else failed_out
    payload["artifact_role"] = "canonical" if canonical else "failed_debug"
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest_path = target.with_suffix(".manifest.json")
    manifest.write(manifest_path)

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "artifact_role": payload["artifact_role"],
                "design_complete": design_complete,
                "n_clips": report.n_clips,
                "n_participants": report.n_participants,
                "overall_spearman": report.overall.estimate,
                "within_subject_spearman": report.within_subject.estimate,
                "common_mode_failures": report.n_common_mode_failures,
                "heuristic_flags_total": heuristic.n_flagged_total,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0 if (canonical or args.allow_failed) else 1


def _payload_int(
    payload: dict,
    key: str,
    label: str,
    parser: argparse.ArgumentParser,
) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        parser.error(f"{label} has no integer {key}")
    return value


def _payload_number(
    payload: dict,
    key: str,
    label: str,
    parser: argparse.ArgumentParser,
) -> float:
    value = payload.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        parser.error(f"{label} has no finite numeric {key}")
    return float(value)


def _format_interval(interval: AgreementInterval, confidence: float) -> str:
    if interval.estimate is None:
        return "not estimable"
    if interval.ci_low is None or interval.ci_high is None:
        return f"{interval.estimate:.3f} (interval not estimable)"
    level = round(confidence * 100)
    return f"{interval.estimate:.3f} ({level}% CI {interval.ci_low:.3f} to {interval.ci_high:.3f})"


def _row(row: AgreementObservation) -> dict[str, object]:
    return {
        "clip_key": row.clip_key,
        "participant_id": row.participant_id,
        "reference_cadence_steps_min": row.reference_cadence_steps_min,
        "models": list(row.models),
        "cadence_steps_min": list(row.cadence_steps_min),
        "abs_errors_steps_min": list(row.abs_errors_steps_min),
        "cadence_range_steps_min": row.cadence_range_steps_min,
        "max_abs_error_steps_min": row.max_abs_error_steps_min,
        "ess": row.ess,
        "common_mode_risk": row.common_mode_risk,
        "common_mode_failure": row.common_mode_failure,
    }


def _case(row: AgreementObservation) -> dict[str, object]:
    return {
        "clip_key": row.clip_key,
        "participant_id": row.participant_id,
        "reference_cadence_steps_min": row.reference_cadence_steps_min,
        "cadence_steps_min": list(row.cadence_steps_min),
        "abs_errors_steps_min": list(row.abs_errors_steps_min),
        "cadence_range_steps_min": row.cadence_range_steps_min,
        "max_abs_error_steps_min": row.max_abs_error_steps_min,
        "ess": row.ess,
        "common_mode_risk": row.common_mode_risk,
    }


if __name__ == "__main__":
    sys.exit(main())
