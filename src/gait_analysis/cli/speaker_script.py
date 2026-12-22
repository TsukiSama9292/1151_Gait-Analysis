"""Build the 990-second speaker script, Q&A, and timing record.

The runner reads only ``results/deck_numbers.json`` and its manifest. It
validates the report against that manifest, refuses a non-canonical or dirty
report, renders every measurement through the report, runs the timing, number,
Q&A, and terminology audits, and writes the script artefact plus the
human-facing Markdown.

A measured human rehearsal is optional at build time but is recorded explicitly:
the artefact is a ``draft`` while the rehearsal is ``pending_human`` and only
becomes ``canonical`` when a measured 990–1200 second rehearsal is recorded. An
out-of-range measurement fails closed.

Usage:
    uv run gait speaker-script
    uv run gait speaker-script --rehearsal-seconds 1000
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    source_artefact_record,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.report import ReportData, report_from_payload
from gait_analysis.speaker_script import (
    BUFFER_SECONDS,
    SCRIPT_SECONDS,
    SPEAKING_RATE_CPM,
    audit_script,
    build_speaker_script,
    rehearsal_record,
    render_markdown,
    render_qa_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT = REPO_ROOT / "results" / "deck_numbers.json"
DEFAULT_OUT = REPO_ROOT / "results" / "speaker_script.json"
DEFAULT_SCRIPT_DOC = REPO_ROOT / "docs" / "speaker-script.md"
DEFAULT_QA_DOC = REPO_ROOT / "docs" / "qa.md"
SCHEMA_VERSION = "speaker-script/1"


def _report_manifest(path: Path) -> Path:
    return path.with_suffix(".manifest.json")


def _is_ancestor(commit: str, repo_root: Path) -> bool:
    """Whether ``commit`` is reachable from HEAD in ``repo_root``."""

    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


@dataclass(frozen=True)
class ValidatedReport:
    payload: dict[str, Any]
    report: ReportData


def _stage_text(path: Path, text: str, staging: Path) -> Path:
    staged = staging / path.name
    staged.write_text(text, encoding="utf-8")
    return staged


def _install(staged: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staged), target)


def load_validated_report(
    report_path: Path,
    report_manifest_path: Path,
    repo_root: Path,
    allow_dirty: bool = False,
) -> ValidatedReport:
    """Load and fail-closed validate the canonical report and its manifest."""

    for path, label in (
        (report_path, "report"),
        (report_manifest_path, "report manifest"),
    ):
        if not path.is_file():
            raise StageError("speaker-script", f"{label} not found: {path}")
    try:
        report_payload = json.loads(report_path.read_text(encoding="utf-8"))
        report_manifest = json.loads(report_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError("speaker-script", f"cannot read canonical report: {exc}") from exc

    problems = validate_source_artefact(
        report_payload,
        report_manifest,
        report_path,
        label="report",
        design_complete=True,
        require_clean=not allow_dirty,
    )
    if problems:
        raise StageError("speaker-script", "; ".join(problems))
    commit = str(report_payload.get("git_commit", ""))
    if not _is_ancestor(commit, repo_root):
        raise StageError("speaker-script", "report commit is not an ancestor of HEAD")
    try:
        report = report_from_payload(report_payload)
    except StageError as exc:
        raise StageError("speaker-script", f"cannot read canonical report: {exc}") from exc
    if report.provenance.artifact_role != "canonical":
        raise StageError("speaker-script", "speaker script requires a canonical report")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError(
            "speaker-script",
            "speaker script cannot use a report produced from a dirty tree; rebuild the "
            "report on a clean tree or pass --allow-dirty",
        )
    return ValidatedReport(payload=report_payload, report=report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--report-manifest",
        type=Path,
        default=None,
        help="manifest for the report; defaults to <report>.manifest.json",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--script-doc", type=Path, default=DEFAULT_SCRIPT_DOC)
    parser.add_argument("--qa-doc", type=Path, default=DEFAULT_QA_DOC)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--rehearsal-seconds",
        type=float,
        default=None,
        help="measured rehearsal duration; omit until a human rehearsal exists",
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
    report_manifest_path = args.report_manifest or _report_manifest(args.report)
    repo_root = args.repo_root.resolve()

    try:
        source = load_validated_report(
            args.report,
            report_manifest_path,
            repo_root,
            allow_dirty=args.allow_dirty,
        )
    except StageError as exc:
        parser.error(str(exc))
    report_payload, report = source.payload, source.report

    try:
        rehearsal = rehearsal_record(args.rehearsal_seconds)
    except StageError as exc:
        parser.error(str(exc))
    if rehearsal.recorded and not rehearsal.ok:
        parser.error(f"rehearsal rejected: {rehearsal.detail}")
    artifact_role = "canonical" if rehearsal.recorded else "draft"

    report_sha256 = sha256_file(args.report)
    script = build_speaker_script(
        report,
        report_run_id=report.provenance.run_id,
        report_sha256=report_sha256,
    )
    checks = audit_script(script, report)
    failed = [check for check in checks if not check.ok]
    if failed:
        parser.error("; ".join(f"{check.name}: {check.detail}" for check in failed))

    run_config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report": display_path(args.report, repo_root),
        "report_manifest": display_path(report_manifest_path, repo_root),
        "report_sha256": report_sha256,
        "report_manifest_sha256": sha256_file(report_manifest_path),
        "report_run_id": report.provenance.run_id,
        "speaking_rate_cpm": SPEAKING_RATE_CPM,
        "script_seconds": SCRIPT_SECONDS,
        "buffer_seconds": BUFFER_SECONDS,
        "rehearsal_status": rehearsal.status,
        "rehearsal_seconds": rehearsal.measured_seconds,
        "rehearsal_detail": rehearsal.detail,
        "artifact_role": artifact_role,
        "outputs": {
            "script": display_path(args.out, repo_root),
            "script_doc": display_path(args.script_doc, repo_root),
            "qa_doc": display_path(args.qa_doc, repo_root),
        },
    }
    ignored_outputs = [
        args.out,
        _report_manifest(args.out),
        args.script_doc,
        args.qa_doc,
    ]
    manifest = new_run_manifest(
        config=run_config,
        input_paths=[args.report, report_manifest_path],
        seed=0,
        repo_root=repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "stage": "speaker_script",
            "rehearsal": {**asdict(rehearsal), "status": rehearsal.status},
        },
    )
    if manifest.git_dirty and not args.allow_dirty:
        parser.error(
            "a speaker script artefact requires a clean tree; commit or stash changes, or "
            "pass --allow-dirty for local reproduction (manifest will record git_dirty=true)"
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_role": artifact_role,
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config_sha256": manifest.config_sha256,
        "report": source_artefact_record(
            args.report,
            report_manifest_path,
            report_payload,
            repo_root,
        ),
        "speaking_rate_cpm": script.speaking_rate_cpm,
        "script_seconds": script.total_seconds,
        "buffer_seconds": script.buffer_seconds,
        "character_count": script.character_count,
        "estimated_seconds": script.estimated_seconds,
        "rehearsal": {**asdict(rehearsal), "status": rehearsal.status},
        "sections": [asdict(section) for section in script.sections],
        "qa": [asdict(item) for item in script.qa],
        "numbers_used": script.numbers_used,
        "checks": [asdict(check) for check in checks],
    }

    staging = Path(tempfile.mkdtemp(prefix=".speaker-script-", dir=repo_root))
    try:
        staged_json = staging / args.out.name
        write_json_atomic(staged_json, payload)
        staged_script = _stage_text(args.script_doc, render_markdown(script, rehearsal), staging)
        staged_qa = _stage_text(args.qa_doc, render_qa_markdown(script), staging)
        _install(staged_json, args.out)
        _install(staged_script, args.script_doc)
        _install(staged_qa, args.qa_doc)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    for path in (args.out, args.script_doc, args.qa_doc):
        manifest.record_output(path, display_path=display_path(path, repo_root))
    manifest.mark_finished()
    manifest.write(_report_manifest(args.out))

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "artifact_role": artifact_role,
                "git_dirty": manifest.git_dirty,
                "rehearsal": rehearsal.status,
                "characters": script.character_count,
                "estimated_seconds": script.estimated_seconds,
                "sections": len(script.sections),
                "qa": len(script.qa),
                "numbers": len(script.number_keys),
                "out": str(args.out),
                "script_doc": str(args.script_doc),
                "qa_doc": str(args.qa_doc),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
