"""Build a typed report from the committed canonical artefacts for tests.

Some deck and speaker-script tests need a real report surface rather than a
hand-written stub. Building it through the production assembler keeps the
fixture honest: every number, section, and visual id comes from the same
artefacts the canonical runner reads. The helper never writes an artefact and
never relaxes the canonical design gates.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from gait_analysis.manifest import sha256_file
from gait_analysis.report import (
    CANONICAL_PAGE_PLAN,
    SHOULD_ARTIFACTS,
    Artifact,
    ReadinessSource,
    ReportData,
    build_report_data,
    report_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
READINESS_PATH = REPO_ROOT / "docs" / "external-transport-protocol.md"
ARTEFACT_FILES = {
    "internal": "internal.json",
    "reliability": "reliability.json",
    "fusion": "fusion.json",
    "stress_pose": "stress_pose.json",
    "transport": "transport.json",
    "calibration": "calibration.json",
    "weights": "weight_exploration.json",
    "window_sweep": "window_sweep.json",
    "camera_stratified": "camera_stratified.json",
    "agreement": "agreement.json",
}

TEST_RUN_ID = "run-canonical-fixture"
TEST_GENERATED_AT = "2026-12-04T00:00:00+00:00"
TEST_CODE_COMMIT = "a" * 40
TEST_CONFIG_SHA256 = "b" * 64
TEST_UV_LOCK_SHA256 = "c" * 64


def _artifact(name: str, filename: str) -> Artifact:
    path = RESULTS_DIR / filename
    manifest_path = path.with_suffix(".manifest.json")
    return Artifact(
        name=name,
        payload=json.loads(path.read_text(encoding="utf-8")),
        manifest=json.loads(manifest_path.read_text(encoding="utf-8")),
        path=f"results/{filename}",
        sha256=sha256_file(path),
        manifest_sha256=sha256_file(manifest_path),
    )


@lru_cache(maxsize=1)
def canonical_report() -> ReportData:
    """Assemble the report exactly as ``scripts/build_report_data.py`` does."""

    artifacts = {name: _artifact(name, filename) for name, filename in ARTEFACT_FILES.items()}
    readiness_source = ReadinessSource(
        path="docs/external-transport-protocol.md",
        sha256=sha256_file(READINESS_PATH),
        text=READINESS_PATH.read_text(encoding="utf-8"),
    )
    return build_report_data(
        artifacts,
        run_id=TEST_RUN_ID,
        generated_at_utc=TEST_GENERATED_AT,
        code_commit=TEST_CODE_COMMIT,
        config_sha256=TEST_CONFIG_SHA256,
        uv_lock_sha256=TEST_UV_LOCK_SHA256,
        readiness_source=readiness_source,
        panel_config={panel: True for panel in SHOULD_ARTIFACTS},
        page_plan=CANONICAL_PAGE_PLAN,
        git_dirty=False,
    )


@lru_cache(maxsize=1)
def canonical_report_payload() -> dict[str, Any]:
    """Return the JSON-safe payload for tests that need to write a report file."""

    return report_to_payload(canonical_report())
