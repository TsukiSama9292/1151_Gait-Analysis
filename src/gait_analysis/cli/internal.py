"""Run the internal TOAGA baselines, gates, bootstrap, and paired tests.

Inputs are the canonical reliability and fusion artefacts. The reliability
artefact supplies out-of-fold ``sigma_hat`` values, cadences, confidence
features, and the Xsens reference. The fusion artefact supplies the fused
cadence, ESS, common-mode flags, and the frozen coverage plan. This script
resolves paths, validates provenance, and writes the result JSON; the library
owns every comparison and gate.

Usage:
    uv run gait internal
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.evaluation import (
    EvaluationConfig,
    evaluate_internal,
    load_coverage_plan,
    load_fusion_clips,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.reliability import load_reliability_predictions

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_OUT = REPO_ROOT / "results" / "internal.json"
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

    if not args.reliability_results.is_file():
        parser.error(f"reliability artefact not found: {args.reliability_results}")
    if not args.fusion_results.is_file():
        parser.error(f"fusion artefact not found: {args.fusion_results}")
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

    config = EvaluationConfig(bootstrap_seed=args.seed)
    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    fusion_payload = json.loads(args.fusion_results.read_text(encoding="utf-8"))
    fusion_manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))

    validate_source_artefact(
        parser,
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        label="reliability",
        design_complete=reliability_payload.get("design_complete") is True,
        require_clean=not args.allow_dirty,
    )
    fusion_design = fusion_payload.get("design")
    validate_source_artefact(
        parser,
        fusion_payload,
        fusion_manifest,
        args.fusion_results,
        label="fusion",
        design_complete=(isinstance(fusion_design, dict) and fusion_design.get("complete") is True),
        require_clean=not args.allow_dirty,
    )
    source_reliability = fusion_payload.get("source_reliability")
    if not isinstance(source_reliability, dict):
        parser.error("fusion artefact has no source_reliability object")
    if source_reliability.get("sha256") != sha256_file(args.reliability_results):
        parser.error("fusion artefact was not built from the supplied reliability artefact")
    if source_reliability.get("run_id") != reliability_payload.get("run_id"):
        parser.error("fusion artefact reliability run_id does not match the supplied artefact")

    predictions = load_reliability_predictions(reliability_payload)
    fusion_clips = load_fusion_clips(fusion_payload)
    coverage = load_coverage_plan(fusion_payload)

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config={
            "evaluation": asdict(config),
            "design": {
                "expected_participants": config.expected_participants,
                "expected_complete_case_clips": config.expected_complete_case_clips,
            },
        },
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
            "stage": "evaluation",
        },
    )

    report = evaluate_internal(
        fusion_clips,
        coverage,
        predictions,
        run_id=manifest.run_id,
        config=config,
    )
    participants_complete = report.n_complete_case_subjects == config.expected_participants
    clips_complete = report.n_complete_case_clips == config.expected_complete_case_clips
    design_complete = participants_complete and clips_complete
    canonical = design_complete and (not manifest.git_dirty or args.allow_dirty)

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
            "analysis_unit": "complete-case unique clip",
            "subject_aggregation": "median of clip cadences within subject",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "source_reliability": {
            "path": display_path(args.reliability_results, args.repo_root),
            "sha256": sha256_file(args.reliability_results),
            "manifest_path": display_path(reliability_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(reliability_manifest_path),
            "run_id": reliability_payload["run_id"],
            "git_commit": reliability_payload["git_commit"],
            "git_dirty": reliability_payload["git_dirty"],
            "artifact_role": reliability_payload["artifact_role"],
        },
        "source_fusion": {
            "path": display_path(args.fusion_results, args.repo_root),
            "sha256": sha256_file(args.fusion_results),
            "manifest_path": display_path(fusion_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(fusion_manifest_path),
            "run_id": fusion_payload["run_id"],
            "git_commit": fusion_payload["git_commit"],
            "git_dirty": fusion_payload["git_dirty"],
            "artifact_role": fusion_payload["artifact_role"],
        },
        "design": {
            "expected_participants": config.expected_participants,
            "expected_complete_case_clips": config.expected_complete_case_clips,
            "observed_participants": report.n_complete_case_subjects,
            "observed_complete_case_clips": report.n_complete_case_clips,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "complete": design_complete,
        },
        "n_clips_all": report.n_clips_all,
        "n_complete_case_clips": report.n_complete_case_clips,
        "n_complete_case_subjects": report.n_complete_case_subjects,
        "complete_case_clip_keys": list(report.complete_case_clip_keys),
        "complete_case_participants": list(report.complete_case_participants),
        "missing_by_model": dict(report.missing_by_model),
        "coverage_100": [asdict(row) for row in report.coverage_100],
        "coverage_80": [asdict(row) for row in report.coverage_80],
        "coverage_80_available": report.coverage_80_available,
        "coverage_80_reason": report.coverage_80_reason,
        "comparisons_100": [asdict(row) for row in report.comparisons_100],
        "comparisons_80": [asdict(row) for row in report.comparisons_80],
        "head_to_head": [asdict(row) for row in report.head_to_head],
        "bootstrap": {
            "replicates": config.bootstrap_replicates,
            "seed": config.bootstrap_seed,
            "confidence": config.bootstrap_confidence,
            "method": "subject-level percentile bootstrap",
            "coverage_100": {
                "methods": [asdict(row) for row in report.method_bootstrap_100],
                "comparisons_vs_median3": [
                    asdict(row)
                    for row in report.comparison_bootstrap_100
                    if row.reference_method == "B5"
                ],
                "comparisons_vs_detectron": [
                    asdict(row)
                    for row in report.comparison_bootstrap_100
                    if row.reference_method == "B3"
                ],
            },
            "coverage_80": {
                "methods": [asdict(row) for row in report.method_bootstrap_80],
                "comparisons_vs_median3": [
                    asdict(row)
                    for row in report.comparison_bootstrap_80
                    if row.reference_method == "B5"
                ],
                "comparisons_vs_detectron": [
                    asdict(row)
                    for row in report.comparison_bootstrap_80
                    if row.reference_method == "B3"
                ],
            },
        },
        "confidence_weighting": asdict(report.confidence_weighting),
        "false_confidence": asdict(report.false_confidence),
        "calibration": asdict(report.calibration),
        "gates": [asdict(row) for row in report.gates],
        "coverage_curve": asdict(report.coverage_curve),
        "coverage_plan": asdict(report.coverage_plan),
        "coverage_80_unstable": report.coverage_80_unstable,
        "primary_presentation": report.primary_presentation,
        "decision": asdict(report.decision),
        "oracle_policy": report.oracle_policy,
    }

    target = canonical_out if (canonical or args.allow_failed) else failed_out
    payload["artifact_role"] = "canonical" if canonical else "failed_debug"
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest_path = target.with_suffix(".manifest.json")
    manifest.write(manifest_path)

    gate_summary = {
        row.gate: {"status": row.status, "value": row.value, "threshold": row.threshold}
        for row in report.gates
    }
    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "artifact_role": payload["artifact_role"],
                "design_complete": design_complete,
                "n_complete_case_clips": report.n_complete_case_clips,
                "n_complete_case_subjects": report.n_complete_case_subjects,
                "coverage_80_available": report.coverage_80_available,
                "p2_mae_100": next(
                    row.mae_steps_min for row in report.coverage_100 if row.method == "P2"
                ),
                "p2_mae_80": next(
                    row.mae_steps_min for row in report.coverage_80 if row.method == "P2"
                ),
                "primary_presentation": report.primary_presentation,
                "gates": gate_summary,
                "decision": report.decision.code,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


def validate_source_artefact(
    parser: argparse.ArgumentParser,
    payload: dict,
    manifest: dict,
    path: Path,
    *,
    label: str,
    design_complete: bool,
    require_clean: bool = True,
) -> None:
    """Reject a source artefact that is not a finished canonical run."""

    if payload.get("artifact_role") != "canonical":
        parser.error(f"{label} artefact is not canonical: {path}")
    if not design_complete:
        parser.error(f"{label} artefact is not design-complete: {path}")
    if require_clean and payload.get("git_dirty") is not False:
        parser.error(f"{label} artefact was produced from a dirty tree: {path}")
    if payload.get("run_id") != manifest.get("run_id"):
        parser.error(f"{label} artefact run_id does not match its manifest")
    if payload.get("git_commit") != manifest.get("git_commit"):
        parser.error(f"{label} artefact git_commit does not match its manifest")
    if payload.get("config_sha256") != manifest.get("config_sha256"):
        parser.error(f"{label} artefact config hash does not match its manifest")
    if payload.get("uv_lock_sha256") != manifest.get("uv_lock_sha256"):
        parser.error(f"{label} artefact uv.lock hash does not match its manifest")
    if not payload.get("run_id"):
        parser.error(f"{label} artefact has no run_id")
    if not manifest.get("finished_at_utc"):
        parser.error(f"{label} manifest has no finished_at_utc")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        parser.error(f"{label} manifest has no outputs list")
    actual_sha256 = sha256_file(path)
    recorded = any(isinstance(row, dict) and row.get("sha256") == actual_sha256 for row in outputs)
    if not recorded:
        parser.error(f"{label} artefact SHA256 is not recorded in its manifest: {path}")


if __name__ == "__main__":
    sys.exit(main())
