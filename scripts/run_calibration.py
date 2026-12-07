"""Run participant-level conformal calibration for Detectron cadence.

Inputs are the canonical internal, fusion, and reliability artefacts. The
internal artefact supplies the 88 complete-case clip keys and the published
Detectron subject errors used as a parity check; fusion and reliability supply
the clip cadences, references, and the 97-clip Detectron sensitivity set. The
library owns the conformal intervals, coverage summaries, and decisions.

Usage:
    uv run python scripts/run_calibration.py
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
    compare_subject_estimates,
    design_is_complete,
    internal_detectron_subjects,
    load_detectron_subjects,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    source_artefact_record,
    validate_source_artefact,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def _require_sources(
    parser: argparse.ArgumentParser,
    *,
    internal_path: Path,
    internal_payload: dict,
    internal_manifest: dict,
    fusion_path: Path,
    fusion_payload: dict,
    fusion_manifest: dict,
    reliability_path: Path,
    reliability_payload: dict,
    reliability_manifest: dict,
) -> None:
    fusion_design = fusion_payload.get("design")
    checks = (
        (
            "internal",
            internal_path,
            internal_payload,
            internal_manifest,
            isinstance(internal_payload.get("design"), dict)
            and internal_payload["design"].get("complete") is True,
        ),
        (
            "fusion",
            fusion_path,
            fusion_payload,
            fusion_manifest,
            isinstance(fusion_design, dict) and fusion_design.get("complete") is True,
        ),
        (
            "reliability",
            reliability_path,
            reliability_payload,
            reliability_manifest,
            reliability_payload.get("design_complete") is True,
        ),
    )
    problems: list[str] = []
    for label, path, payload, manifest, complete in checks:
        problems.extend(
            validate_source_artefact(
                payload,
                manifest,
                path,
                label=label,
                design_complete=complete,
            )
        )
    if problems:
        parser.error("; ".join(problems))

    reliability_sha = sha256_file(reliability_path)
    for label, payload in (("fusion", fusion_payload), ("internal", internal_payload)):
        source = payload.get("source_reliability")
        if not isinstance(source, dict):
            parser.error(f"{label} artefact has no source_reliability object")
        if source.get("sha256") != reliability_sha:
            parser.error(f"{label} artefact was not built from the supplied reliability artefact")
        if source.get("run_id") != reliability_payload.get("run_id"):
            parser.error(f"{label} reliability run_id does not match the supplied artefact")

    source_fusion = internal_payload.get("source_fusion")
    if not isinstance(source_fusion, dict):
        parser.error("internal artefact has no source_fusion object")
    if source_fusion.get("sha256") != sha256_file(fusion_path):
        parser.error("internal artefact was not built from the supplied fusion artefact")
    if source_fusion.get("run_id") != fusion_payload.get("run_id"):
        parser.error("internal fusion run_id does not match the supplied artefact")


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
    args = parser.parse_args(argv)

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
    _require_sources(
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
        ignore_paths=ignored_outputs,
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "stage": "calibration",
            "primary_estimator": "Detectron",
            "analysis_unit": "participant median of accepted clip cadences",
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
        "artifact_role": (
            "canonical" if design_complete and not manifest.git_dirty else "failed_debug"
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
        "out": str(target),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
