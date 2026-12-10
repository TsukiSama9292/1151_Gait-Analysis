"""Download the Health&Gait split archive from Zenodo.

Raw data lands under ``data/external/health_and_gait/`` (git-ignored). The
script resumes partial files, verifies the Zenodo MD5, records progress, and
writes ``download_manifest.json`` with file sizes, checksums, and local
SHA256 values. A failed file is marked ``failed`` and does not block the rest
of the archive. Re-running merges the previous manifest so ``--only`` runs do
not erase the record of other files.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RECORD_API = "https://zenodo.org/api/records/14039922"
CHUNK = 1024 * 1024
PROGRESS_SECONDS = 3.0
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO_ROOT / "data" / "external" / "health_and_gait"


def fetch_record(api: str) -> dict[str, Any]:
    with urllib.request.urlopen(api, timeout=60) as response:
        return json.load(response)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()  # dataset checksum, not a security primitive
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_target(root: Path, key: str) -> Path:
    if not key or Path(key).name != key or key in {".", ".."}:
        raise ValueError(f"unsafe archive key: {key!r}")
    target = (root / key).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"archive key escapes destination: {key!r}")
    return target


def download(
    url: str,
    target: Path,
    expected_size: int,
    on_progress: Callable[[int], None] | None = None,
) -> None:
    part = target.with_suffix(target.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected_size:
        part.unlink()
        offset = 0
    if offset == expected_size:
        part.replace(target)
        return

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        content_range = response.headers.get("Content-Range", "")
        if offset and (response.status != 206 or not content_range.startswith(f"bytes {offset}-")):
            offset = 0
        mode = "ab" if offset else "wb"
        written = offset
        last_report = time.monotonic()
        with part.open(mode) as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if on_progress is not None and now - last_report >= PROGRESS_SECONDS:
                    on_progress(written)
                    last_report = now
        if on_progress is not None:
            on_progress(written)

    if part.stat().st_size != expected_size:
        raise RuntimeError(
            f"size mismatch for {target.name}: {part.stat().st_size} != {expected_size}"
        )
    part.replace(target)


def download_with_retries(
    url: str,
    target: Path,
    expected_size: int,
    expected_md5: str,
    on_progress: Callable[[int], None],
    attempts: int = 5,
) -> None:
    for attempt in range(1, attempts + 1):
        try:
            download(url, target, expected_size, on_progress)
            actual_md5 = md5_file(target)
            if actual_md5 != expected_md5:
                target.unlink(missing_ok=True)
                raise RuntimeError(
                    f"MD5 mismatch for {target.name}: {actual_md5} != {expected_md5}"
                )
            return
        except (OSError, http.client.HTTPException, RuntimeError) as exc:
            if attempt == attempts:
                raise
            print(f"retry {attempt}/{attempts} for {target.name}: {exc}", flush=True)
            time.sleep(5 * attempt)


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    payload["completed_bytes"] = sum(
        entry["bytes"] for entry in payload["files"] if entry["status"] == "complete"
    )
    payload["updated_at_utc"] = datetime.now(UTC).isoformat()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_previous(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def build_entry(item: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    checksum = str(item.get("checksum", ""))
    md5 = checksum.removeprefix("md5:") if checksum.startswith("md5:") else None
    entry: dict[str, Any] = {
        "key": item["key"],
        "bytes": item["size"],
        "url": item["links"]["self"],
        "checksum": checksum or None,
        "md5": md5,
        "status": "pending",
        "bytes_downloaded": 0,
        "started_at_utc": None,
        "completed_at_utc": None,
        "md5_verified": False,
        "sha256": None,
    }
    same_file = (
        previous.get("bytes") == item["size"]
        and previous.get("md5") == md5
        and previous.get("key") == item["key"]
    )
    if same_file:
        for field in (
            "status",
            "bytes_downloaded",
            "started_at_utc",
            "completed_at_utc",
            "md5_verified",
            "sha256",
        ):
            if field in previous:
                entry[field] = previous[field]
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="destination directory for the split archive",
    )
    parser.add_argument("--api", default=RECORD_API)
    parser.add_argument(
        "--only",
        nargs="*",
        help="download only these file keys; split archives are not usable alone",
    )
    args = parser.parse_args(argv)

    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    record = fetch_record(args.api)
    all_files = sorted(record["files"], key=lambda item: item["key"])
    selected = all_files
    if args.only:
        wanted = set(args.only)
        selected = [item for item in all_files if item["key"] in wanted]

    manifest_path = args.root / "download_manifest.json"
    previous_payload = load_previous(manifest_path)
    previous_entries = {
        entry.get("key"): entry
        for entry in previous_payload.get("files", [])
        if isinstance(entry, dict) and entry.get("key")
    }
    metadata = record.get("metadata", {})
    manifest: dict[str, Any] = {
        "record": args.api,
        "record_id": record.get("id"),
        "record_doi": record.get("doi"),
        "record_title": metadata.get("title"),
        "record_version": metadata.get("version"),
        "script_sha256": sha256_file(Path(__file__)),
        "overall_started_at_utc": previous_payload.get(
            "overall_started_at_utc", datetime.now(UTC).isoformat()
        ),
        "total_bytes": sum(item["size"] for item in all_files),
        "selected_bytes": sum(item["size"] for item in selected),
        "completed_bytes": 0,
        "current_file": None,
        "files": [build_entry(item, previous_entries.get(item["key"], {})) for item in all_files],
    }
    write_manifest(manifest_path, manifest)
    by_key = {entry["key"]: entry for entry in manifest["files"]}

    failures = 0
    for item in selected:
        key = item["key"]
        entry = by_key[key]
        try:
            target = safe_target(args.root, key)
        except ValueError as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            failures += 1
            write_manifest(manifest_path, manifest)
            print(f"skip {key}: {exc}", flush=True)
            continue

        if entry["md5"] is None:
            entry["status"] = "failed"
            entry["error"] = f"unsupported checksum: {entry['checksum']!r}"
            failures += 1
            write_manifest(manifest_path, manifest)
            print(f"skip {key}: unsupported checksum", flush=True)
            continue

        if target.exists() and target.stat().st_size == item["size"]:
            actual_md5 = md5_file(target)
            if actual_md5 != entry["md5"]:
                target.unlink()
            else:
                entry["status"] = "complete"
                entry["bytes_downloaded"] = item["size"]
                entry["md5_verified"] = True
                entry["sha256"] = sha256_file(target)
                if entry["completed_at_utc"] is None:
                    entry["completed_at_utc"] = datetime.now(UTC).isoformat()
                write_manifest(manifest_path, manifest)
                print(f"skip {key} (complete)", flush=True)
                continue

        entry["status"] = "in_progress"
        entry["started_at_utc"] = datetime.now(UTC).isoformat()
        manifest["current_file"] = key
        write_manifest(manifest_path, manifest)
        print(f"start {key} ({item['size'] / 2**30:.2f} GiB)", flush=True)

        def on_progress(written: int, entry: dict[str, Any] = entry) -> None:
            entry["bytes_downloaded"] = written
            write_manifest(manifest_path, manifest)

        try:
            download_with_retries(
                item["links"]["self"],
                target,
                item["size"],
                entry["md5"],
                on_progress,
            )
        except (OSError, http.client.HTTPException, RuntimeError) as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            manifest["current_file"] = None
            failures += 1
            write_manifest(manifest_path, manifest)
            print(f"failed {key}: {exc}", flush=True)
            continue

        entry["status"] = "complete"
        entry["bytes_downloaded"] = item["size"]
        entry["md5_verified"] = True
        entry["sha256"] = sha256_file(target)
        entry["completed_at_utc"] = datetime.now(UTC).isoformat()
        manifest["current_file"] = None
        write_manifest(manifest_path, manifest)
        print(f"done {key}", flush=True)

    write_manifest(manifest_path, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
