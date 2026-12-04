"""Build the typed report data and the canonical ``deck_numbers.json``.

The runner loads every canonical artefact with its manifest, refuses dirty or
incomplete runs, and writes the single data source the deck builder may read.
It never computes a measurement; it only assembles and validates provenance.

Usage:
    uv run python scripts/build_report_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.report import (
    SHOULD_ARTIFACTS,
    Artifact,
    ReadinessSource,
    build_report_data,
    report_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUT = DEFAULT_RESULTS_DIR / "deck_numbers.json"
DEFAULT_PAGE_PLAN = REPO_ROOT / "configs" / "deck_page_plan.json"
READINESS_SOURCE = REPO_ROOT / "docs" / "external-transport-protocol.md"
ARTIFACTS = {
    "internal": "internal.json",
    "reliability": "reliability.json",
    "fusion": "fusion.json",
    "stress_pose": "stress_pose.json",
    "transport": "transport.json",
    "window_sweep": "window_sweep.json",
    "camera_stratified": "camera_stratified.json",
    "agreement": "agreement.json",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--page-plan",
        type=Path,
        default=DEFAULT_PAGE_PLAN,
        help="JSON mapping of each deck section to its final slide count",
    )
    parser.add_argument(
        "--readiness-source",
        type=Path,
        default=READINESS_SOURCE,
        help="dataset readiness matrix document used by the report",
    )
    parser.add_argument(
        "--disable-panel",
        action="append",
        choices=sorted(SHOULD_ARTIFACTS),
        default=[],
        help="explicitly disable a Should panel; repeat for multiple panels",
    )
    parser.add_argument(
        "--generated-at-utc",
        default=None,
        help="override the report timestamp for tests; canonical runs use now",
    )
    args = parser.parse_args(argv)

    if not args.page_plan.is_file():
        parser.error(f"page plan not found: {args.page_plan}")
    page_plan = json.loads(args.page_plan.read_text(encoding="utf-8"))
    if not isinstance(page_plan, dict) or not page_plan:
        parser.error(f"page plan must be a non-empty object: {args.page_plan}")
    for section, count in page_plan.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            parser.error(f"page plan for {section} must be a positive integer")
    if not args.readiness_source.is_file():
        parser.error(f"readiness source not found: {args.readiness_source}")
    readiness_sha256 = sha256_file(args.readiness_source)
    readiness_source = ReadinessSource(
        path=display_path(args.readiness_source, args.repo_root),
        sha256=readiness_sha256,
        text=args.readiness_source.read_text(encoding="utf-8"),
    )

    panel_config = {panel: panel not in set(args.disable_panel) for panel in SHOULD_ARTIFACTS}
    artifacts: dict[str, Artifact] = {}
    input_paths: list[Path] = []
    for name, filename in ARTIFACTS.items():
        panel = next(
            (key for key, artifact_name in SHOULD_ARTIFACTS.items() if artifact_name == name),
            None,
        )
        if panel is not None and not panel_config[panel]:
            continue
        path = args.results_dir / filename
        manifest_path = path.with_suffix(".manifest.json")
        for required, label in ((path, f"{name} artefact"), (manifest_path, f"{name} manifest")):
            if not required.is_file():
                parser.error(f"{label} not found: {required}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        problems = validate_source_artefact(
            payload,
            manifest,
            path,
            label=name,
            design_complete=_design_complete(name, payload),
        )
        if problems:
            parser.error("; ".join(problems))
        artifacts[name] = Artifact(
            name=name,
            payload=payload,
            manifest=manifest,
            path=display_path(path, args.repo_root),
            sha256=sha256_file(path),
            manifest_sha256=sha256_file(manifest_path),
        )
        input_paths.extend((path, manifest_path))
    input_paths.extend((args.page_plan, args.readiness_source))

    generated_at = args.generated_at_utc or datetime.now(UTC).isoformat()
    run_config = {
        "panels": panel_config,
        "report": "deck_numbers",
        "schema_version": 1,
        "page_plan": page_plan,
        "readiness_source_sha256": readiness_sha256,
    }
    canonical_out = Path(args.out)
    ignored_outputs = [
        canonical_out,
        canonical_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config=run_config,
        input_paths=input_paths,
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=ignored_outputs,
        notes={
            "stage": "report_data",
            "panels": panel_config,
            "generated_at_utc": generated_at,
        },
    )
    artifact_role = "canonical"
    try:
        report = build_report_data(
            artifacts,
            run_id=manifest.run_id,
            generated_at_utc=generated_at,
            code_commit=manifest.git_commit,
            config_sha256=manifest.config_sha256,
            uv_lock_sha256=manifest.uv_lock_sha256,
            readiness_source=readiness_source,
            panel_config=panel_config,
            section_page_counts=page_plan,
            git_dirty=manifest.git_dirty,
        )
    except StageError as exc:
        parser.error(str(exc))

    payload: dict[str, Any] = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": run_config,
        "config_sha256": manifest.config_sha256,
        **report_to_payload(report),
    }
    target = canonical_out
    payload["artifact_role"] = artifact_role
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest.write(target.with_suffix(".manifest.json"))

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "artifact_role": payload["artifact_role"],
                "n_numbers": len(report.numbers),
                "n_sections": len(report.sections),
                "panels": {panel.panel: panel.enabled for panel in report.panels},
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


def _design_complete(name: str, payload: dict[str, Any]) -> bool:
    if name == "reliability":
        return payload.get("design_complete") is True
    design = payload.get("design")
    return isinstance(design, dict) and design.get("complete") is True


if __name__ == "__main__":
    sys.exit(main())
