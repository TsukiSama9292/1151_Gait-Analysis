from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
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
        return write_json_atomic(path, self.to_dict())


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Write strict JSON through a temporary file in the same directory.

    ``allow_nan=False`` makes a non-finite measurement a failure instead of a
    JSON ``NaN`` token that some parsers accept and others reject.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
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
    names: Sequence[str] = ("numpy", "scipy", "pandas", "matplotlib", "python-pptx", "python-docx"),
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def libreoffice_version() -> str:
    """Record the PDF renderer version so deck output stays reproducible."""

    executable = shutil.which("soffice") or shutil.which("libreoffice")
    if executable is None:
        return "not-installed"
    try:
        completed = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    output = (completed.stdout or completed.stderr).strip()
    first_line = output.splitlines()[0].strip() if output else ""
    if completed.returncode != 0 or not first_line:
        return "unknown"
    return first_line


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


def add_ignore_dirty_path_argument(parser: Any) -> None:
    """Add the repeatable canonical-chain output ignore option to a CLI parser."""

    parser.add_argument(
        "--ignore-dirty-path",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help=(
            "additional output path produced by the same canonical run to ignore "
            "when checking worktree cleanliness; repeatable"
        ),
    )


def git_dirty(
    repo_root: str | Path,
    ignore_paths: Sequence[str | Path] = (),
) -> bool:
    """Whether the worktree has changes outside the run's own output paths.

    ``ignore_paths`` names files the current run is allowed to create or
    rewrite, usually its own artefact and manifest. Without it a rerun would
    always report a dirty tree because it is about to overwrite its tracked
    output, and the clean-tree gate could never pass. Unrelated changes still
    make the tree dirty.
    """

    result = _git(
        [
            "-c",
            "core.quotePath=false",
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        repo_root,
    )
    if result.returncode != 0:
        raise StageError("manifest", f"cannot read git status in {repo_root}")
    root = Path(repo_root).resolve()
    ignored = {display_path(path, root) for path in ignore_paths}
    ignored_dirs = {path for path in ignored if (root / path).is_dir()}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        if path in ignored or any(
            path == directory or path.startswith(f"{directory}/") for directory in ignored_dirs
        ):
            continue
        return True
    return False


def new_run_manifest(
    *,
    config: Any,
    input_paths: Sequence[str | Path],
    seed: int,
    repo_root: str | Path,
    notes: Mapping[str, Any] | None = None,
    ignore_paths: Sequence[str | Path] = (),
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
        git_dirty=git_dirty(root, ignore_paths),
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
            path=display_path(path, repo_root),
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


def display_path(path: str | Path, repo_root: Path) -> str:
    """Repo-relative path, or ``external/<name>`` for inputs outside the repo.

    Absolute workstation paths leak the environment into the manifest without
    adding provenance; the SHA256 is the stable identity. External inputs keep
    their file name so two inputs are still distinguishable.
    """

    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(repo_root.resolve()))
    except ValueError:
        return f"external/{resolved.name}"


def source_artefact_record(
    path: str | Path,
    manifest_path: str | Path,
    payload: Mapping[str, Any],
    repo_root: str | Path,
) -> dict[str, Any]:
    """Provenance block for an upstream artefact consumed by a run.

    The source has already passed :func:`validate_source_artefact`; this record
    freezes the exact bytes, manifest, and run identity used by the new run.
    """

    return {
        "path": display_path(path, repo_root),
        "sha256": sha256_file(path),
        "manifest_path": display_path(manifest_path, repo_root),
        "manifest_sha256": sha256_file(manifest_path),
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "git_dirty": payload["git_dirty"],
        "artifact_role": payload["artifact_role"],
    }


def validate_source_artefact(
    payload: Mapping[str, Any],
    manifest: Mapping[str, Any],
    path: str | Path,
    *,
    label: str,
    design_complete: bool,
    allowed_roles: Sequence[str] = ("canonical",),
    require_clean: bool = True,
) -> list[str]:
    """Return provenance problems for a source artefact.

    An empty list means the artefact is a finished run whose payload agrees
    with its manifest and whose SHA256 is recorded there. ``allowed_roles``
    lets a consumer accept a documented draft (for example a speaker script
    awaiting human rehearsal) without weakening the default canonical gate.
    Callers turn the messages into their own user-facing error.
    """

    problems: list[str] = []
    role = payload.get("artifact_role")
    if role not in allowed_roles:
        problems.append(f"{label} artefact role {role!r} is not canonical: {path}")
    if not design_complete:
        problems.append(f"{label} artefact is not design-complete: {path}")
    if require_clean and payload.get("git_dirty") is not False:
        problems.append(f"{label} artefact was produced from a dirty tree: {path}")
    if payload.get("run_id") != manifest.get("run_id"):
        problems.append(f"{label} artefact run_id does not match its manifest")
    if payload.get("git_commit") != manifest.get("git_commit"):
        problems.append(f"{label} artefact git_commit does not match its manifest")
    if payload.get("config_sha256") != manifest.get("config_sha256"):
        problems.append(f"{label} artefact config hash does not match its manifest")
    if payload.get("uv_lock_sha256") != manifest.get("uv_lock_sha256"):
        problems.append(f"{label} artefact uv.lock hash does not match its manifest")
    if not payload.get("run_id"):
        problems.append(f"{label} artefact has no run_id")
    if not manifest.get("finished_at_utc"):
        problems.append(f"{label} manifest has no finished_at_utc")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        problems.append(f"{label} manifest has no outputs list")
    else:
        actual_sha256 = sha256_file(path)
        recorded = any(
            isinstance(row, Mapping) and row.get("sha256") == actual_sha256 for row in outputs
        )
        if not recorded:
            problems.append(f"{label} artefact SHA256 is not recorded in its manifest: {path}")
    return problems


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
