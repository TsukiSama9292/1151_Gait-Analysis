from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .errors import StageError

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class InputRecord:
    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class OutputRecord:
    path: str
    sha256: str
    bytes: int


@dataclass
class RunManifest:
    run_id: str
    created_at_utc: str
    finished_at_utc: str | None
    git_commit: str
    git_dirty: bool
    uv_lock_sha256: str
    config: dict[str, Any]
    config_sha256: str
    seed: int
    python_version: str
    machine: dict[str, str]
    packages: dict[str, str]
    inputs: list[InputRecord]
    outputs: list[OutputRecord] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def record_output(
        self,
        path: str | Path,
        *,
        display_path: str | None = None,
    ) -> OutputRecord:
        try:
            output = OutputRecord(
                path=display_path or str(path),
                sha256=sha256_file(path),
                bytes=Path(path).stat().st_size,
            )
        except OSError as exc:
            raise StageError("manifest", f"cannot hash output {path}: {exc}") from exc
        self.outputs.append(output)
        return output

    def mark_finished(self) -> None:
        self.finished_at_utc = datetime.now(UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temp.replace(target)
        return target


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config: Any) -> str:
    payload = json.dumps(
        _jsonable(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def package_versions(
    names: Sequence[str] = ("numpy", "scipy", "pandas", "matplotlib", "python-pptx"),
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def machine_info() -> dict[str, str]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }


def git_commit(repo_root: str | Path) -> str:
    result = _git(["rev-parse", "HEAD"], repo_root)
    commit = result.stdout.strip()
    if result.returncode != 0 or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise StageError("manifest", f"cannot resolve git commit in {repo_root}")
    return commit


def git_dirty(repo_root: str | Path) -> bool:
    result = _git(["status", "--porcelain"], repo_root)
    if result.returncode != 0:
        raise StageError("manifest", f"cannot read git status in {repo_root}")
    return bool(result.stdout.strip())


def new_run_manifest(
    *,
    config: Any,
    input_paths: Sequence[str | Path],
    seed: int,
    repo_root: str | Path,
    notes: Mapping[str, Any] | None = None,
) -> RunManifest:
    root = Path(repo_root)
    config_dict = _jsonable(config)
    digest = config_hash(config_dict)
    created_at = datetime.now(UTC)
    input_records = [_input_record(path, root) for path in input_paths]
    lock_path = _uv_lock_path(root)
    return RunManifest(
        run_id=f"{created_at.strftime('%Y%m%dT%H%M%S%fZ')}-{digest[:8]}-{uuid4().hex[:6]}",
        created_at_utc=created_at.isoformat(),
        finished_at_utc=None,
        git_commit=git_commit(root),
        git_dirty=git_dirty(root),
        uv_lock_sha256=sha256_file(lock_path),
        config=config_dict,
        config_sha256=digest,
        seed=seed,
        python_version=platform.python_version(),
        machine=machine_info(),
        packages=package_versions(),
        inputs=input_records,
        notes=dict(notes or {}),
    )


def _git(arguments: list[str], repo_root: str | Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=Path(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise StageError("manifest", f"cannot run git in {repo_root}: {exc}") from exc


def _input_record(path: str | Path, repo_root: Path) -> InputRecord:
    try:
        return InputRecord(
            path=_display_path(path, repo_root),
            sha256=sha256_file(path),
            bytes=Path(path).stat().st_size,
        )
    except OSError as exc:
        raise StageError("manifest", f"cannot hash input {path}: {exc}") from exc


def _uv_lock_path(repo_root: Path) -> Path:
    direct = repo_root / "uv.lock"
    if direct.is_file():
        return direct
    result = _git(["rev-parse", "--show-toplevel"], repo_root)
    if result.returncode == 0:
        candidate = Path(result.stdout.strip()) / "uv.lock"
        if candidate.is_file():
            return candidate
    raise StageError("manifest", f"uv.lock not found under {repo_root}")


def _display_path(path: str | Path, repo_root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(repo_root.resolve()))
    except ValueError:
        return str(resolved)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
