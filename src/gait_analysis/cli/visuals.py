"""Build the deck visual assets and ``visual_assets.json``.

The runner reads the canonical ``deck_numbers.json`` payload, rehydrates the
typed report, renders every chart/diagram, and validates the resulting registry.
It never reads a raw result file or participant media.

Usage:
    uv run gait visuals
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    git_commit,
    git_dirty,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.report import report_from_payload
from gait_analysis.visuals import (
    build_visual_assets,
    validate_registry_for_report,
    visual_registry_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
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
        results_dir=args.registry.resolve().parent,
    )

    if not args.report.is_file():
        parser.error(f"report payload not found: {args.report}")
    payload = json.loads(args.report.read_text(encoding="utf-8"))
    try:
        report = report_from_payload(payload)
    except StageError as exc:
        parser.error(str(exc))
    if report.provenance.git_dirty and not args.allow_dirty:
        parser.error(
            "report payload was produced from a dirty tree; rebuild the report on a clean "
            "tree or pass --allow-dirty"
        )
    if payload.get("run_id") != report.provenance.run_id:
        parser.error("report envelope run_id disagrees with provenance")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    visuals_root = (args.repo_root / "results" / "visuals").resolve()
    out_dir = args.out_dir.resolve()
    if out_dir != visuals_root and visuals_root not in out_dir.parents:
        parser.error("--out-dir must be under results/visuals")
    if args.registry.resolve().parent != (args.repo_root / "results").resolve():
        parser.error("--registry must live in results/")
    ignore_paths = (args.out_dir, args.registry, *ignored_paths)
    dirty = git_dirty(args.repo_root, ignore_paths=ignore_paths)
    if dirty and not args.allow_dirty:
        parser.error(
            "visual build requires a clean tree outside its own outputs; commit or stash "
            "changes, or pass --allow-dirty for local reproduction (manifest will record "
            "git_dirty=true)"
        )

    generated_at = args.generated_at_utc or datetime.now(UTC).isoformat()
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
            allow_dirty=args.allow_dirty,
            uv_lock_sha256=sha256_file(args.repo_root / "uv.lock"),
            dirty_check_ignored_paths=sorted(
                {display_path(path, args.repo_root) for path in ignore_paths}
            ),
        )
        registry_payload = visual_registry_to_payload(registry)
        validate_registry_for_report(
            registry_payload,
            report,
            repo_root=args.repo_root,
            asset_root=args.out_dir,
            source_report_path=args.report,
            source_report_sha256=sha256_file(args.report),
            require_clean=not args.allow_dirty,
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
