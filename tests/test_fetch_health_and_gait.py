from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "fetch_health_and_gait",
    REPO_ROOT / "scripts" / "fetch_health_and_gait.py",
)
assert _SPEC is not None and _SPEC.loader is not None
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)


def item(key: str = "Health_Gait.z01", *, size: int = 10, md5: str = "a" * 32) -> dict:
    return {
        "key": key,
        "size": size,
        "checksum": f"md5:{md5}",
        "links": {"self": f"https://example.invalid/{key}"},
    }


def test_safe_target_accepts_plain_archive_key(tmp_path: Path) -> None:
    assert fetch.safe_target(tmp_path, "Health_Gait.z01") == tmp_path / "Health_Gait.z01"


@pytest.mark.parametrize("key", ["", ".", "..", "../evil.zip", "sub/evil.zip", "/etc/passwd"])
def test_safe_target_rejects_traversal(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError):
        fetch.safe_target(tmp_path, key)


def test_build_entry_preserves_matching_previous_state() -> None:
    previous = {
        "key": "Health_Gait.z01",
        "bytes": 10,
        "md5": "a" * 32,
        "status": "complete",
        "bytes_downloaded": 10,
        "sha256": "b" * 64,
        "completed_at_utc": "2026-01-01T00:00:00+00:00",
    }

    entry = fetch.build_entry(item(), previous)

    assert entry["status"] == "complete"
    assert entry["bytes_downloaded"] == 10
    assert entry["sha256"] == "b" * 64
    assert entry["completed_at_utc"] == previous["completed_at_utc"]


def test_build_entry_resets_state_when_checksum_changes() -> None:
    previous = {
        "key": "Health_Gait.z01",
        "bytes": 10,
        "md5": "c" * 32,
        "status": "complete",
        "bytes_downloaded": 10,
        "sha256": "b" * 64,
    }

    entry = fetch.build_entry(item(), previous)

    assert entry["status"] == "pending"
    assert entry["bytes_downloaded"] == 0
    assert entry["sha256"] is None


def test_build_entry_marks_unsupported_checksum_without_md5() -> None:
    payload = item()
    payload["checksum"] = "sha256:" + "d" * 64

    entry = fetch.build_entry(payload, {})

    assert entry["md5"] is None
    assert entry["checksum"].startswith("sha256:")


def test_write_manifest_sums_only_complete_files(tmp_path: Path) -> None:
    path = tmp_path / "download_manifest.json"
    payload = {
        "files": [
            {"key": "a", "bytes": 10, "status": "complete"},
            {"key": "b", "bytes": 20, "status": "in_progress"},
            {"key": "c", "bytes": 30, "status": "failed"},
        ]
    }

    fetch.write_manifest(path, payload)

    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["completed_bytes"] == 10
    assert stored["updated_at_utc"]
