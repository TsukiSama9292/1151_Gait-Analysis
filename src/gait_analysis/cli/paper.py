"""Build the five-page Traditional Chinese paper (DOCX + PDF) and manifest.

The runner validates the canonical report and its manifest, validates the
visual registry against that exact report, builds the paper in a staging
directory, converts it with LibreOffice, and fails unless the PDF is five
pages. Outputs are installed atomically and the default filename is
``成果報告書_YYYY-MM-DD.docx``; a failed validation or build leaves no stale
DOCX, PDF, or manifest behind. Canonical runs also require a clean worktree
outside the runner's own outputs.

Usage:
    uv run gait paper
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, NoReturn

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    libreoffice_version,
    new_run_manifest,
    sha256_file,
    source_artefact_record,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.paper import (
    BODY_FONT,
    HEADING_FONT,
    PAPER_FIGURE_IDS,
    PAPER_KEYWORDS,
    PAPER_MAX_PAGES,
    PAPER_SCHEMA_VERSION,
    PAPER_TARGET_PAGES,
    PAPER_TITLE,
    build_paper,
)
from gait_analysis.report import ReportData, report_from_payload
from gait_analysis.visuals import (
    VisualRegistry,
    registry_from_payload,
    validate_registry_for_report,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT = REPO_ROOT / "results" / "deck_numbers.json"
DEFAULT_VISUALS = REPO_ROOT / "results" / "visual_assets.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "paper"
DEFAULT_MANIFEST = REPO_ROOT / "results" / "paper_manifest.json"
DEFAULT_BASENAME = "成果報告書_2026-12-16"


def _report_manifest(path: Path) -> Path:
    return path.with_suffix(".manifest.json")


def _is_ancestor(commit: str, repo_root: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StageError("paper", f"cannot check report commit ancestry: {exc}") from exc
    if result.returncode not in (0, 1):
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise StageError("paper", f"git merge-base failed: {detail}")
    return result.returncode == 0


def _clear_target_outputs(out_dir: Path, basename: str, manifest_path: Path) -> None:
    for path in (
        out_dir / f"{basename}.docx",
        out_dir / f"{basename}.pdf",
        manifest_path,
    ):
        with contextlib.suppress(OSError):
            # Keep the original validation/build error instead of masking it.
            path.unlink(missing_ok=True)


def load_validated_inputs(
    *,
    report_path: Path,
    report_manifest_path: Path,
    visuals_path: Path,
    repo_root: Path,
    allow_dirty: bool = False,
) -> tuple[ReportData, dict[str, Any], VisualRegistry]:
    """Load the canonical report and visuals, failing closed on stale provenance."""

    for path, label in (
        (report_path, "report"),
        (report_manifest_path, "report manifest"),
        (visuals_path, "visual registry"),
    ):
        if not path.is_file():
            raise StageError("paper", f"{label} not found: {path}")
    try:
        report_payload = json.loads(report_path.read_text(encoding="utf-8"))
        report_manifest = json.loads(report_manifest_path.read_text(encoding="utf-8"))
        visual_payload = json.loads(visuals_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError("paper", f"cannot read paper inputs: {exc}") from exc

    problems = validate_source_artefact(
        report_payload,
        report_manifest,
        report_path,
        label="report",
        design_complete=True,
        require_clean=not allow_dirty,
    )
    if problems:
        raise StageError("paper", "; ".join(problems))
    commit = str(report_payload.get("git_commit", ""))
    if not _is_ancestor(commit, repo_root):
        raise StageError("paper", "report commit is not an ancestor of HEAD")
    try:
        report = report_from_payload(report_payload)
    except StageError as exc:
        raise StageError("paper", f"cannot read canonical report: {exc}") from exc
    if report.provenance.artifact_role != "canonical":
        raise StageError("paper", "paper requires a canonical report")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError(
            "paper",
            "paper cannot use a report produced from a dirty tree; rebuild the report "
            "on a clean tree or pass --allow-dirty",
        )

    validate_registry_for_report(
        visual_payload,
        report,
        repo_root=repo_root,
        asset_root=visuals_path.parent / "visuals",
        source_report_path=report_path,
        source_report_sha256=sha256_file(report_path),
        require_clean=not allow_dirty,
    )
    registry = registry_from_payload(visual_payload)
    return report, report_payload, registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--report-manifest", type=Path, default=None)
    parser.add_argument("--visuals", type=Path, default=DEFAULT_VISUALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--basename",
        default=DEFAULT_BASENAME,
        help=(
            "output basename without extension "
            "(default: 成果報告書_2026-12-16, the frozen report date)"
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
        results_dir=args.manifest.resolve().parent,
    )
    report_manifest_path = args.report_manifest or _report_manifest(args.report)

    def fail(message: str) -> NoReturn:
        _clear_target_outputs(args.out_dir, args.basename, args.manifest)
        parser.error(message)

    try:
        report, report_payload, registry = load_validated_inputs(
            report_path=args.report,
            report_manifest_path=report_manifest_path,
            visuals_path=args.visuals,
            repo_root=args.repo_root,
            allow_dirty=args.allow_dirty,
        )
    except StageError as exc:
        fail(str(exc))

    input_paths = [
        args.report,
        report_manifest_path,
        args.visuals,
    ]
    try:
        manifest = new_run_manifest(
            config={
                "schema_version": PAPER_SCHEMA_VERSION,
                "title": PAPER_TITLE,
                "report": display_path(args.report, args.repo_root),
                "report_sha256": sha256_file(args.report),
                "report_run_id": report.provenance.run_id,
                "report_git_commit": report.provenance.code_commit,
                "report_config_sha256": report.provenance.config_sha256,
                "report_uv_lock_sha256": report.provenance.uv_lock_sha256,
                "visuals": display_path(args.visuals, args.repo_root),
                "visuals_sha256": sha256_file(args.visuals),
                "figures": list(PAPER_FIGURE_IDS),
                "fonts": [BODY_FONT, HEADING_FONT],
                "keywords": list(PAPER_KEYWORDS),
                "page_limit": PAPER_MAX_PAGES,
                "target_pages": PAPER_TARGET_PAGES,
                "basename": args.basename,
                "pdf_renderer": "libreoffice",
                "pdf_renderer_version": libreoffice_version(),
            },
            input_paths=input_paths,
            seed=0,
            repo_root=args.repo_root,
            ignore_paths=[args.out_dir, args.manifest, *ignored_paths],
            notes={"stage": "paper"},
        )
        if manifest.git_dirty and not args.allow_dirty:
            raise StageError(
                "paper",
                "paper build requires a clean worktree outside its own outputs; "
                "commit or stash changes, or pass --allow-dirty for local reproduction "
                "(manifest will record git_dirty=true)",
            )
        build = build_paper(
            report,
            registry,
            out_dir=args.out_dir,
            repo_root=args.repo_root,
            basename=args.basename,
            source_report_sha256=sha256_file(args.report),
            source_report_path=display_path(args.report, args.repo_root),
            source_visuals_sha256=sha256_file(args.visuals),
            source_visuals_path=display_path(args.visuals, args.repo_root),
            allow_dirty=args.allow_dirty,
        )
        manifest.record_output(
            build.docx_path,
            display_path=display_path(build.docx_path, args.repo_root),
        )
        manifest.record_output(
            build.pdf_path,
            display_path=display_path(build.pdf_path, args.repo_root),
        )
        manifest.notes.update(
            {
                "schema_version": PAPER_SCHEMA_VERSION,
                "page_count": build.page_count,
                "target_pages": PAPER_TARGET_PAGES,
                "figure_ids": list(build.figure_ids),
                "references": list(build.references),
                "checks": [asdict(check) for check in build.checks],
                "numbers_used": dict(build.numbers_used),
                "source_report": {
                    **source_artefact_record(
                        args.report,
                        report_manifest_path,
                        report_payload,
                        args.repo_root,
                    ),
                    "config_sha256": report.provenance.config_sha256,
                    "uv_lock_sha256": report.provenance.uv_lock_sha256,
                },
                "source_visuals": {
                    "path": display_path(args.visuals, args.repo_root),
                    "sha256": sha256_file(args.visuals),
                    "visuals_git_commit": registry.visuals_git_commit,
                },
            }
        )
        manifest.mark_finished()
        write_json_atomic(args.manifest, manifest.to_dict())
    except StageError as exc:
        fail(str(exc))
    except OSError as exc:
        fail(f"cannot write paper outputs or manifest: {exc}")
    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "pages": build.page_count,
                "docx": str(build.docx_path),
                "pdf": str(build.pdf_path),
                "manifest": str(args.manifest),
                "checks": [check.name for check in build.checks if check.ok],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
