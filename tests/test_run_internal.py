from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_internal",
    REPO_ROOT / "scripts" / "run_internal.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_internal = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_internal)


def make_source(tmp_path: Path):
    path = tmp_path / "fusion.json"
    path.write_bytes(b'{"run_id": "source"}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        "artifact_role": "canonical",
        "git_dirty": False,
        "run_id": "20261117T000000000000Z-abcdef12-345678",
        "git_commit": "a" * 40,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
    }
    manifest = {
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "uv_lock_sha256": payload["uv_lock_sha256"],
        "finished_at_utc": "2026-11-17T00:01:00+00:00",
        "outputs": [
            {
                "path": "results/fusion.json",
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        ],
    }
    return path, payload, manifest


def validate(path: Path, payload: dict, manifest: dict) -> None:
    run_internal.validate_source_artefact(
        argparse.ArgumentParser(),
        payload,
        manifest,
        path,
        label="fusion",
        design_complete=True,
    )


def test_validate_source_artefact_accepts_a_recorded_hash(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)

    validate(path, payload, manifest)


def test_validate_source_artefact_rejects_an_unrecorded_hash(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    manifest["outputs"][0]["sha256"] = "0" * 64

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_requires_a_finished_source_run(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    manifest["finished_at_utc"] = None

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_rejects_a_dirty_source_run(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    payload["git_dirty"] = True

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_rejects_an_incomplete_design(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)

    with pytest.raises(SystemExit):
        run_internal.validate_source_artefact(
            argparse.ArgumentParser(),
            payload,
            manifest,
            path,
            label="fusion",
            design_complete=False,
        )
