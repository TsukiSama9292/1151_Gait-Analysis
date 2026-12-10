"""Provenance checks shared by artefacts that consume the frozen trio.

Calibration and the weight exploration both read ``internal``, ``fusion``, and
``reliability``. Those three files form a chain: internal was built from fusion,
fusion from reliability, and internal records the reliability hash too. Each
consumer must reject a source that is dirty, non-canonical, design-incomplete,
or built from a different upstream file. Keeping the checks in one place keeps
the two runners from drifting apart.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import sha256_file, validate_source_artefact


@dataclass(frozen=True)
class SourceArtefact:
    label: str
    path: Path
    payload: Mapping[str, Any]
    manifest: Mapping[str, Any]
    design_complete: bool

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("source label must not be empty")


def validate_internal_fusion_reliability_chain(
    *,
    internal: SourceArtefact,
    fusion: SourceArtefact,
    reliability: SourceArtefact,
    require_design_complete: bool = True,
    require_clean: bool = True,
) -> list[str]:
    """Return every provenance problem in the canonical source trio.

    ``require_design_complete=False`` is for consumers that can still produce a
    typed failed artefact from an incomplete design. Canonicality, dirty state,
    hashes, and run ids are still enforced.
    """

    problems: list[str] = []
    for source in (internal, fusion, reliability):
        problems.extend(
            validate_source_artefact(
                source.payload,
                source.manifest,
                source.path,
                label=source.label,
                design_complete=(source.design_complete if require_design_complete else True),
                require_clean=require_clean,
            )
        )
    if problems:
        return problems

    reliability_sha = sha256_file(reliability.path)
    for source in (internal, fusion):
        record = source.payload.get("source_reliability")
        if not isinstance(record, Mapping):
            problems.append(f"{source.label} artefact has no source_reliability object")
            continue
        if record.get("sha256") != reliability_sha:
            problems.append(
                f"{source.label} artefact was not built from the supplied reliability artefact"
            )
        if record.get("run_id") != reliability.payload.get("run_id"):
            problems.append(
                f"{source.label} reliability run_id does not match the supplied artefact"
            )

    fusion_record = internal.payload.get("source_fusion")
    if not isinstance(fusion_record, Mapping):
        problems.append("internal artefact has no source_fusion object")
    else:
        if fusion_record.get("sha256") != sha256_file(fusion.path):
            problems.append("internal artefact was not built from the supplied fusion artefact")
        if fusion_record.get("run_id") != fusion.payload.get("run_id"):
            problems.append("internal fusion run_id does not match the supplied artefact")
    return problems


def require_canonical_sources(
    parser: argparse.ArgumentParser,
    *,
    internal_path: Path,
    internal_payload: Mapping[str, Any],
    internal_manifest: Mapping[str, Any],
    fusion_path: Path,
    fusion_payload: Mapping[str, Any],
    fusion_manifest: Mapping[str, Any],
    reliability_path: Path,
    reliability_payload: Mapping[str, Any],
    reliability_manifest: Mapping[str, Any],
    require_design_complete: bool = True,
    require_clean: bool = True,
) -> None:
    """Abort with a parser error unless the canonical trio is consistent."""

    internal_design = internal_payload.get("design")
    fusion_design = fusion_payload.get("design")
    problems = validate_internal_fusion_reliability_chain(
        internal=SourceArtefact(
            label="internal",
            path=internal_path,
            payload=internal_payload,
            manifest=internal_manifest,
            design_complete=isinstance(internal_design, Mapping)
            and internal_design.get("complete") is True,
        ),
        fusion=SourceArtefact(
            label="fusion",
            path=fusion_path,
            payload=fusion_payload,
            manifest=fusion_manifest,
            design_complete=isinstance(fusion_design, Mapping)
            and fusion_design.get("complete") is True,
        ),
        reliability=SourceArtefact(
            label="reliability",
            path=reliability_path,
            payload=reliability_payload,
            manifest=reliability_manifest,
            design_complete=reliability_payload.get("design_complete") is True,
        ),
        require_design_complete=require_design_complete,
        require_clean=require_clean,
    )
    if problems:
        parser.error("; ".join(problems))
