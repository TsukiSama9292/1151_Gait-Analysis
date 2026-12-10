from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from gait_analysis.source_chain import (
    SourceArtefact,
    validate_internal_fusion_reliability_chain,
)


def write_source(
    directory: Path,
    name: str,
    *,
    record: dict | None = None,
    role: str = "canonical",
) -> tuple[SourceArtefact, dict]:
    payload = {
        "run_id": f"{name}-run",
        "git_commit": "a" * 40,
        "git_dirty": False,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
        "artifact_role": role,
        "source_reliability": record,
    }
    path = directory / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = {
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "uv_lock_sha256": payload["uv_lock_sha256"],
        "finished_at_utc": "2026-12-07T00:00:00Z",
        "outputs": [
            {
                "path": f"{name}.json",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        ],
    }
    manifest_path = directory / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return (
        SourceArtefact(
            label=name,
            path=path,
            payload=payload,
            manifest=manifest,
            design_complete=True,
        ),
        payload,
    )


def build_chain(directory: Path) -> tuple[SourceArtefact, SourceArtefact, SourceArtefact]:
    reliability, reliability_payload = write_source(directory, "reliability")
    reliability_sha = hashlib.sha256(reliability.path.read_bytes()).hexdigest()
    reference = {
        "sha256": reliability_sha,
        "run_id": reliability_payload["run_id"],
    }
    fusion, fusion_payload = write_source(directory, "fusion", record=reference)
    fusion_sha = hashlib.sha256(fusion.path.read_bytes()).hexdigest()
    internal, _ = write_source(
        directory,
        "internal",
        record=reference,
    )
    internal.payload["source_fusion"] = {
        "sha256": fusion_sha,
        "run_id": fusion_payload["run_id"],
    }
    # The mutation above changes the bytes, so refresh the manifest hash.
    internal.path.write_text(json.dumps(internal.payload), encoding="utf-8")
    internal.manifest["outputs"][0]["sha256"] = hashlib.sha256(
        internal.path.read_bytes()
    ).hexdigest()
    (directory / "internal.manifest.json").write_text(
        json.dumps(internal.manifest), encoding="utf-8"
    )
    return internal, fusion, reliability


def test_clean_chain_has_no_problems(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    assert (
        validate_internal_fusion_reliability_chain(
            internal=internal, fusion=fusion, reliability=reliability
        )
        == []
    )


def test_design_incomplete_can_be_deferred_to_the_consumer(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    internal = replace(internal, design_complete=False)

    problems = validate_internal_fusion_reliability_chain(
        internal=internal,
        fusion=fusion,
        reliability=reliability,
        require_design_complete=False,
    )

    assert problems == []


def test_non_canonical_source_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    fusion.payload["artifact_role"] = "failed_debug"
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any("fusion artefact role 'failed_debug' is not canonical" in row for row in problems)


def test_non_canonical_internal_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    internal.payload["artifact_role"] = "failed_debug"
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any("internal artefact role 'failed_debug' is not canonical" in row for row in problems)


def test_missing_source_reliability_object_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    fusion.payload.pop("source_reliability")
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any("fusion artefact has no source_reliability object" in row for row in problems)


def test_missing_source_fusion_object_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    internal.payload.pop("source_fusion")
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any("internal artefact has no source_fusion object" in row for row in problems)


def test_wrong_reliability_hash_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    fusion.payload["source_reliability"]["sha256"] = "0" * 64
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any(
        "fusion artefact was not built from the supplied reliability artefact" in row
        for row in problems
    )


def test_wrong_fusion_run_id_is_rejected(tmp_path: Path) -> None:
    internal, fusion, reliability = build_chain(tmp_path)
    internal.payload["source_fusion"]["run_id"] = "another-run"
    problems = validate_internal_fusion_reliability_chain(
        internal=internal, fusion=fusion, reliability=reliability
    )
    assert any("internal fusion run_id does not match" in row for row in problems)
