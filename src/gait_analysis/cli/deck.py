"""Build the canonical 22-page, 20-minute deck (PPTX + PDF) and its QA manifest.

The runner reads ``deck_numbers.json``, ``visual_assets.json``, and the
canonical ``speaker_script.json`` plus its manifest, refuses dirty or mismatched
provenance, renders the 22-page deck, converts it to PDF with LibreOffice, and
writes a run manifest beside the outputs. The default output filename is
``期末報告_20分鐘_YYYY-MM-DD.pptx`` plus a matching PDF. The PPTX/PDF are
git-ignored; the manifest and its QA checks are the auditable artefact. A
missing or stale speaker script is a hard error: canonical speaker notes must
not be generated from a fallback. A failed validation or build leaves no stale
PPTX, PDF, or manifest behind.

Usage:
    uv run gait deck
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NoReturn

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.deck import (
    DECK_SCHEMA_VERSION,
    DEFAULT_IDENTITY,
    DeckIdentity,
    build_deck,
    deck_manifest_notes,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    libreoffice_version,
    new_run_manifest,
    sha256_file,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.report import CANONICAL_PAGE_PLAN, ReportData, report_from_payload
from gait_analysis.speaker_script import (
    audit_script,
    build_speaker_script,
    script_section_lines,
)
from gait_analysis.visuals import registry_from_payload, validate_registry_for_report

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT = REPO_ROOT / "results" / "deck_numbers.json"
DEFAULT_VISUALS = REPO_ROOT / "results" / "visual_assets.json"
DEFAULT_SCRIPT = REPO_ROOT / "results" / "speaker_script.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "deck"
DEFAULT_MANIFEST = REPO_ROOT / "results" / "deck_manifest.json"
DEFAULT_BASENAME = "期末報告_20分鐘_2026-12-16"


def _source_manifest(path: Path) -> Path:
    return path.with_suffix(".manifest.json")


def _clear_target_outputs(out_dir: Path, basename: str, manifest_path: Path) -> None:
    for path in (
        out_dir / f"{basename}.pptx",
        out_dir / f"{basename}.pdf",
        manifest_path,
    ):
        with contextlib.suppress(OSError):
            # Keep the original validation/build error instead of masking it.
            path.unlink(missing_ok=True)


@dataclass(frozen=True)
class ValidatedSpeakerScript:
    payload: dict[str, Any]
    script_lines: dict[str, tuple[str, ...]]


def load_validated_script(
    script_path: Path,
    script_manifest_path: Path,
    *,
    report_path: Path,
    report: ReportData,
    require_clean: bool = True,
) -> ValidatedSpeakerScript:
    """Load the canonical script lines and fail closed on stale or edited data.

    The speaker script may be a ``draft`` while a human rehearsal is pending,
    but it must still be a finished, clean run whose manifest records the exact
    bytes. Every section and Q&A answer is re-derived from ``deck_numbers.json``
    and must match the script file; a hand-edited line or number fails the
    build.
    """

    for path, label in (
        (script_path, "speaker script"),
        (script_manifest_path, "speaker script manifest"),
    ):
        if not path.is_file():
            raise StageError("deck", f"{label} not found: {path}")
    try:
        script_payload = json.loads(script_path.read_text(encoding="utf-8"))
        script_manifest = json.loads(script_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError("deck", f"cannot read speaker script: {exc}") from exc

    problems = validate_source_artefact(
        script_payload,
        script_manifest,
        script_path,
        label="speaker script",
        design_complete=True,
        allowed_roles=("canonical", "draft"),
        require_clean=require_clean,
    )
    if problems:
        raise StageError("deck", "; ".join(problems))

    script_report = script_payload.get("report")
    if not isinstance(script_report, dict):
        raise StageError("deck", "speaker script has no report provenance")
    if script_report.get("sha256") != sha256_file(report_path):
        raise StageError("deck", "speaker script was built from a different report")
    if script_report.get("run_id") != report.provenance.run_id:
        raise StageError("deck", "speaker script report run_id does not match the deck report")

    checks = script_payload.get("checks")
    if not isinstance(checks, list) or not checks:
        raise StageError("deck", "speaker script has no audit checks")
    failed = [check for check in checks if not isinstance(check, dict) or not check.get("ok")]
    if failed:
        raise StageError("deck", "speaker script audit checks are not all passing")

    numbers_used = script_payload.get("numbers_used")
    if not isinstance(numbers_used, dict) or not numbers_used:
        raise StageError("deck", "speaker script has no rendered numbers")

    expected = build_speaker_script(
        report,
        report_run_id=report.provenance.run_id,
        report_sha256=sha256_file(report_path),
    )
    expected_checks = [asdict(check) for check in audit_script(expected, report)]
    failed_expected = [check for check in expected_checks if not check["ok"]]
    if failed_expected:
        raise StageError(
            "deck",
            "canonical speaker script does not pass its audit: "
            + "; ".join(str(check["name"]) for check in failed_expected),
        )
    checks = script_payload.get("checks")
    if checks != expected_checks:
        raise StageError("deck", "speaker script audit checks do not match the canonical report")
    if numbers_used != expected.numbers_used:
        raise StageError("deck", "speaker script numbers do not match the canonical report")

    def json_safe(value: Any) -> Any:
        return json.loads(json.dumps(value, ensure_ascii=False))

    sections = script_payload.get("sections")
    if sections != json_safe([asdict(section) for section in expected.sections]):
        raise StageError("deck", "speaker script sections do not match the canonical report")
    qa = script_payload.get("qa")
    if qa != json_safe([asdict(item) for item in expected.qa]):
        raise StageError("deck", "speaker script Q&A does not match the canonical report")
    for field, value in (
        ("script_seconds", expected.total_seconds),
        ("buffer_seconds", expected.buffer_seconds),
        ("speaking_rate_cpm", expected.speaking_rate_cpm),
        ("character_count", expected.character_count),
        ("estimated_seconds", expected.estimated_seconds),
    ):
        if script_payload.get(field) != value:
            raise StageError("deck", f"speaker script {field} does not match the canonical report")
    script_lines = {section.key: tuple(section.lines) for section in expected.sections}
    if script_section_lines(report) != script_lines:
        raise StageError("deck", "speaker script lines do not match the script generator")
    return ValidatedSpeakerScript(payload=script_payload, script_lines=script_lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--visuals", type=Path, default=DEFAULT_VISUALS)
    parser.add_argument("--speaker-script", type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--basename",
        default=DEFAULT_BASENAME,
        help=(
            "output basename without extension "
            "(default: 期末報告_20分鐘_2026-12-16, the frozen presentation date)"
        ),
    )
    parser.add_argument("--presenter", default=DEFAULT_IDENTITY.presenter)
    parser.add_argument("--presentation-date", default=DEFAULT_IDENTITY.presentation_date)
    parser.add_argument("--contact-url", default=DEFAULT_IDENTITY.contact_url)
    parser.add_argument(
        "--generated-at-utc",
        default=None,
        help="override the manifest timestamp for tests; canonical runs use now",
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

    def fail(message: str) -> NoReturn:
        _clear_target_outputs(args.out_dir, args.basename, args.manifest)
        parser.error(message)

    if CANONICAL_PAGE_PLAN.total_pages != 22:
        fail(f"canonical deck must have exactly 22 pages, got {CANONICAL_PAGE_PLAN.total_pages}")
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
            fail(f"{label} not found: {path}")
    try:
        report_payload = json.loads(args.report.read_text(encoding="utf-8"))
        visual_payload = json.loads(args.visuals.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"cannot read deck inputs: {exc}")

    try:
        report = report_from_payload(report_payload)
    except StageError as exc:
        fail(str(exc))
    try:
        validate_registry_for_report(
            visual_payload,
            report,
            repo_root=args.repo_root,
            asset_root=args.visuals.parent / "visuals",
            source_report_path=args.report,
            source_report_sha256=sha256_file(args.report),
            require_clean=not args.allow_dirty,
        )
    except StageError as exc:
        fail(str(exc))
    registry = registry_from_payload(visual_payload)

    script_manifest_path = _source_manifest(args.speaker_script)
    try:
        script_source = load_validated_script(
            args.speaker_script,
            script_manifest_path,
            report_path=args.report,
            report=report,
            require_clean=not args.allow_dirty,
        )
    except StageError as exc:
        fail(str(exc))
    script_payload, script_line_map = script_source.payload, script_source.script_lines

    input_paths = [args.report, args.visuals, args.speaker_script, script_manifest_path]

    try:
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
                "speaker_script": display_path(args.speaker_script, args.repo_root),
                "speaker_script_sha256": sha256_file(args.speaker_script),
                "speaker_script_manifest": display_path(script_manifest_path, args.repo_root),
                "speaker_script_manifest_sha256": sha256_file(script_manifest_path),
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
            input_paths=input_paths,
            seed=0,
            repo_root=args.repo_root,
            ignore_paths=[args.out_dir, args.manifest, *ignored_paths],
            notes={"stage": "deck"},
        )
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
            script_lines=script_line_map,
            allow_dirty=args.allow_dirty,
        )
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
        manifest.notes["source_speaker_script"] = {
            "path": display_path(args.speaker_script, args.repo_root),
            "sha256": sha256_file(args.speaker_script),
            "manifest_path": display_path(script_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(script_manifest_path),
            "artifact_role": script_payload.get("artifact_role"),
            "run_id": script_payload.get("run_id"),
            "report_run_id": script_payload.get("report", {}).get("run_id"),
            "rehearsal_status": script_payload.get("rehearsal", {}).get("status"),
        }
        manifest.mark_finished()
        write_json_atomic(args.manifest, manifest.to_dict())
    except StageError as exc:
        fail(str(exc))
    except OSError as exc:
        fail(f"cannot write deck outputs or manifest: {exc}")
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
