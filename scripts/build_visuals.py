"""Build the deck visual assets and ``visual_assets.json``.

The runner reads the canonical ``deck_numbers.json`` payload, rehydrates the
typed report, renders every chart/diagram, and validates the resulting registry.
It never reads a raw result file or participant media.

Usage:
    uv run python scripts/build_visuals.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    git_commit,
    git_dirty,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.report import report_from_payload
from gait_analysis.visuals import (
    build_visual_assets,
    validate_visual_registry,
    visual_registry_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = REPO_ROOT / "results" / "deck_numbers.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "visuals"
DEFAULT_REGISTRY = REPO_ROOT / "results" / "visual_assets.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--generated-at-utc",
        default=None,
        help="override the visual build timestamp for tests; canonical runs use now",
    )
    args = parser.parse_args(argv)

    if not args.report.is_file():
        parser.error(f"report payload not found: {args.report}")
    payload = json.loads(args.report.read_text(encoding="utf-8"))
    try:
        report = report_from_payload(payload)
    except StageError as exc:
        parser.error(str(exc))
    if report.provenance.git_dirty:
        parser.error("report payload was produced from a dirty tree")
    if payload.get("run_id") != report.provenance.run_id:
        parser.error("report envelope run_id disagrees with provenance")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    visuals_root = (args.repo_root / "results" / "visuals").resolve()
    out_dir = args.out_dir.resolve()
    if out_dir != visuals_root and visuals_root not in out_dir.parents:
        parser.error("--out-dir must be under results/visuals")
    if args.registry.resolve().parent != (args.repo_root / "results").resolve():
        parser.error("--registry must live in results/")
    dirty = git_dirty(args.repo_root, ignore_paths=(args.out_dir, args.registry))
    if dirty:
        parser.error("visual build requires a clean tree outside its own outputs")

    generated_at = args.generated_at_utc or datetime.now(UTC).isoformat()
    expected_visual_ids = [
        visual_id for section in report.sections for visual_id in section.visual_ids
    ]
    expected_visual_sections = {
        visual_id: tuple(
            section.name for section in report.sections if visual_id in section.visual_ids
        )
        for visual_id in expected_visual_ids
    }
    try:
        registry = build_visual_assets(
            report,
            out_dir=args.out_dir,
            repo_root=args.repo_root,
            generated_at_utc=generated_at,
            source_report_sha256=sha256_file(args.report),
            source_report_path=args.report,
            visuals_git_commit=git_commit(args.repo_root),
            visuals_git_dirty=dirty,
            uv_lock_sha256=sha256_file(args.repo_root / "uv.lock"),
        )
        registry_payload = visual_registry_to_payload(registry)
        validate_visual_registry(
            registry_payload,
            repo_root=args.repo_root,
            asset_root=args.out_dir,
            expected_source_run_id=report.provenance.run_id,
            expected_source_report_sha256=sha256_file(args.report),
            expected_source_report_path=args.report,
            expected_visual_ids=expected_visual_ids,
            expected_visual_sections=expected_visual_sections,
        )
    except StageError as exc:
        parser.error(str(exc))

    write_json_atomic(args.registry, registry_payload)
    print(
        json.dumps(
            {
                "visuals_git_commit": registry.visuals_git_commit,
                "source_report_run_id": registry.source_report_run_id,
                "n_assets": len(registry.assets),
                "sections": sorted({asset.section for asset in registry.assets}),
                "out_dir": str(args.out_dir),
                "registry": str(args.registry),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
