"""Build the canonical themed deck (PPTX + PDF) and its QA manifest.

The runner reads only ``deck_numbers.json`` and ``visual_assets.json``, refuses
dirty or mismatched provenance, renders the deck, converts it to PDF with
LibreOffice, and writes a run manifest beside the outputs. The PPTX/PDF are
git-ignored; the manifest and its QA checks are the auditable artefact.

Usage:
    uv run python scripts/build_deck.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gait_analysis.deck import (
    DECK_SCHEMA_VERSION,
    DEFAULT_IDENTITY,
    DeckIdentity,
    build_deck,
    deck_manifest_notes,
    registry_from_payload,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    libreoffice_version,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.report import CANONICAL_PAGE_PLAN, report_from_payload
from gait_analysis.visuals import validate_registry_for_report

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = REPO_ROOT / "results" / "deck_numbers.json"
DEFAULT_VISUALS = REPO_ROOT / "results" / "visual_assets.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "deck"
DEFAULT_MANIFEST = REPO_ROOT / "results" / "deck_manifest.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--visuals", type=Path, default=DEFAULT_VISUALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--basename", default="期末報告_2026-12-09")
    parser.add_argument("--presenter", default=DEFAULT_IDENTITY.presenter)
    parser.add_argument("--presentation-date", default=DEFAULT_IDENTITY.presentation_date)
    parser.add_argument("--contact-url", default=DEFAULT_IDENTITY.contact_url)
    parser.add_argument(
        "--generated-at-utc",
        default=None,
        help="override the manifest timestamp for tests; canonical runs use now",
    )
    args = parser.parse_args(argv)
    identity = DeckIdentity(
        presenter=args.presenter,
        presentation_date=args.presentation_date,
        contact_url=args.contact_url,
    )

    for path, label in (
        (args.report, "report"),
        (args.visuals, "visual registry"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")
    try:
        report_payload = json.loads(args.report.read_text(encoding="utf-8"))
        visual_payload = json.loads(args.visuals.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read deck inputs: {exc}")

    try:
        report = report_from_payload(report_payload)
    except StageError as exc:
        parser.error(str(exc))
    try:
        validate_registry_for_report(
            visual_payload,
            report,
            repo_root=args.repo_root,
            asset_root=args.visuals.parent / "visuals",
            source_report_path=args.report,
            source_report_sha256=sha256_file(args.report),
        )
    except StageError as exc:
        parser.error(str(exc))
    registry = registry_from_payload(visual_payload)

    manifest = new_run_manifest(
        config={
            "schema_version": DECK_SCHEMA_VERSION,
            "report": display_path(args.report, args.repo_root),
            "report_sha256": sha256_file(args.report),
            "report_run_id": report.provenance.run_id,
            "report_git_commit": report.provenance.code_commit,
            "report_config_sha256": report.provenance.config_sha256,
            "report_uv_lock_sha256": report.provenance.uv_lock_sha256,
            "visuals": display_path(args.visuals, args.repo_root),
            "visuals_sha256": sha256_file(args.visuals),
            "page_plan": CANONICAL_PAGE_PLAN.counts(),
            "identity": {
                "presenter": identity.presenter,
                "presentation_date": identity.presentation_date,
                "contact_url": identity.contact_url,
            },
            "basename": args.basename,
            "pdf_renderer": "libreoffice",
            "pdf_renderer_version": libreoffice_version(),
        },
        input_paths=[args.report, args.visuals],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out_dir, args.manifest],
        notes={"stage": "deck"},
    )
    try:
        build = build_deck(
            report,
            registry,
            CANONICAL_PAGE_PLAN,
            out_dir=args.out_dir,
            repo_root=args.repo_root,
            generated_at_utc=args.generated_at_utc or manifest.created_at_utc,
            deck_git_commit=manifest.git_commit,
            deck_git_dirty=manifest.git_dirty,
            uv_lock_sha256=manifest.uv_lock_sha256,
            source_report_sha256=sha256_file(args.report),
            source_report_path=display_path(args.report, args.repo_root),
            source_visuals_sha256=sha256_file(args.visuals),
            source_visuals_path=display_path(args.visuals, args.repo_root),
            identity=identity,
            basename=args.basename,
        )
    except StageError as exc:
        parser.error(str(exc))

    manifest.record_output(
        build.pptx_path,
        display_path=display_path(build.pptx_path, args.repo_root),
    )
    manifest.record_output(
        build.pdf_path,
        display_path=display_path(build.pdf_path, args.repo_root),
    )
    manifest.notes.update(deck_manifest_notes(build))
    manifest.notes["source_report"] = {
        "path": display_path(args.report, args.repo_root),
        "sha256": sha256_file(args.report),
        "run_id": report.provenance.run_id,
        "git_commit": report.provenance.code_commit,
        "config_sha256": report.provenance.config_sha256,
        "uv_lock_sha256": report.provenance.uv_lock_sha256,
        "artifact_role": report.provenance.artifact_role,
    }
    manifest.notes["source_visuals"] = {
        "path": display_path(args.visuals, args.repo_root),
        "sha256": sha256_file(args.visuals),
        "visuals_git_commit": registry.visuals_git_commit,
    }
    manifest.mark_finished()
    write_json_atomic(args.manifest, manifest.to_dict())
    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "slides": len(build.plan),
                "pdf_pages": build.pdf_page_count,
                "qa": [check.name for check in build.qa if check.ok],
                "pptx": str(build.pptx_path),
                "pdf": str(build.pdf_path) if build.pdf_path else None,
                "manifest": str(args.manifest),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
