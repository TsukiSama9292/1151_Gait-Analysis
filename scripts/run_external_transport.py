"""Run the dataset-agnostic external transport harness.

The harness applies the frozen cadence-trust scheme to a dataset supplied by an
adapter: reliability fitting, P2 fusion, ESS abstention, and common-mode flags
are all fitted on the training participants and applied to the held-out
participant. The adapter is named as ``path/to/module.py:ATTRIBUTE`` or
``package.module:ATTRIBUTE`` and must expose ``load()`` and ``source_paths()``.

The synthetic fixture is the end-to-end contract test, not external validation:

    uv run python scripts/run_external_transport.py \
        --adapter tests/external_fixtures.py:SYNTHETIC_ADAPTER

A real dataset must provide at least two generated pose models per clip (three
preferred) or source video plus an ``ExternalPoseRunner``. A dataset with only
one model per clip is written as a ``not_testable`` artefact; the script never
falls back to a single-model transport.

Usage:
    uv run python scripts/run_external_transport.py --adapter <adapter>
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

from gait_analysis.errors import StageError
from gait_analysis.external import (
    ExternalDataset,
    ExternalDatasetAdapter,
    ExternalTransportConfig,
    TransportEvaluator,
    validate_external_dataset,
)
from gait_analysis.external_report import artifact_role, external_payload
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL_OUT = REPO_ROOT / "results" / "external_transport.json"
DEFAULT_SYNTHETIC_OUT = REPO_ROOT / "results" / "external_transport_synthetic.json"


def _load_adapter(reference: str) -> ExternalDatasetAdapter:
    """Load ``module:attribute`` from a file path or an importable module."""

    module_ref, separator, attribute = reference.partition(":")
    if not separator or not module_ref or not attribute:
        raise ValueError("adapter must be written as <module-or-path>:<attribute>")
    if module_ref.endswith(".py") or Path(module_ref).is_file():
        path = Path(module_ref)
        if not path.is_file():
            raise FileNotFoundError(f"adapter module not found: {path}")
        spec = importlib.util.spec_from_file_location(
            f"_external_adapter_{abs(hash(path.resolve()))}",
            path,
        )
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot import adapter module: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_ref)
    candidate = getattr(module, attribute, None)
    if candidate is None:
        raise ValueError(f"adapter attribute not found: {attribute}")
    if not isinstance(candidate, ExternalDatasetAdapter):
        raise TypeError(
            "adapter must expose load() and source_paths(); "
            f"{reference} does not satisfy ExternalDatasetAdapter"
        )
    return candidate


def _adapter_path(reference: str) -> Path | None:
    module_ref = reference.partition(":")[0]
    if module_ref.endswith(".py") or Path(module_ref).is_file():
        return Path(module_ref).resolve()
    try:
        module: ModuleType = importlib.import_module(module_ref)
    except ImportError:
        return None
    module_file = getattr(module, "__file__", None)
    return Path(module_file).resolve() if module_file else None


def _source_paths(reference: str, adapter: ExternalDatasetAdapter) -> list[Path]:
    paths = [Path(path) for path in adapter.source_paths()]
    adapter_path = _adapter_path(reference)
    if adapter_path is not None:
        paths.append(adapter_path)
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in unique:
            unique.append(resolved)
    missing = [path for path in unique if not path.is_file()]
    if missing:
        raise FileNotFoundError("adapter source path not found: " + ", ".join(map(str, missing)))
    return unique


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        required=True,
        help="adapter reference as path/to/module.py:ATTRIBUTE or package.module:ATTRIBUTE",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "output artefact; defaults to results/external_transport_synthetic.json "
            "for a synthetic dataset and results/external_transport.json otherwise"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=None)
    parser.add_argument("--expected-clips", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args(argv)

    try:
        adapter = _load_adapter(args.adapter)
        dataset = adapter.load()
        source_paths = _source_paths(args.adapter, adapter)
    except StageError as exc:
        parser.error(f"{exc.stage}: {exc.reason}")
    except (ImportError, FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if not isinstance(dataset, ExternalDataset):
        parser.error(f"adapter did not return an ExternalDataset: {type(dataset).__name__}")
    config = ExternalTransportConfig(bootstrap_seed=args.seed)
    validation = validate_external_dataset(dataset, min_models=config.min_models)
    if validation.errors:
        parser.error(
            "external dataset contract: " + "; ".join(issue.message for issue in validation.errors)
        )

    participants = dataset.participant_ids
    if dataset.is_synthetic:
        participants_complete = (
            args.expected_participants is None or len(participants) == args.expected_participants
        )
        clips_complete = args.expected_clips is None or len(dataset.clips) == args.expected_clips
    else:
        participants_complete = (
            args.expected_participants is not None
            and len(participants) == args.expected_participants
        )
        clips_complete = (
            args.expected_clips is not None and len(dataset.clips) == args.expected_clips
        )
    design_inputs = {
        "expected_participants": args.expected_participants,
        "expected_clips": args.expected_clips,
        "observed_participants": len(participants),
        "observed_clips": len(dataset.clips),
        "participants_complete": participants_complete,
        "clips_complete": clips_complete,
    }

    default_out = DEFAULT_SYNTHETIC_OUT if dataset.is_synthetic else DEFAULT_REAL_OUT
    requested_out = Path(args.out) if args.out is not None else default_out
    failed_out = requested_out.with_name(f"{requested_out.stem}.failed{requested_out.suffix}")
    ignored_outputs = [
        requested_out,
        failed_out,
        requested_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config={"external_transport": asdict(config), "design": design_inputs},
        input_paths=source_paths,
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=ignored_outputs,
        notes={
            "dataset": dataset.dataset_id,
            "reference_system": dataset.reference_system,
            "adapter": dataset.adapter_name or args.adapter,
            "synthetic": dataset.is_synthetic,
            "stage": "external_transport",
        },
    )
    try:
        report = TransportEvaluator(config).evaluate(dataset, run_id=manifest.run_id)
    except StageError as exc:
        parser.error(f"{exc.stage}: {exc.reason}")
    design_complete = (
        report.status == "tested"
        and participants_complete
        and clips_complete
        and report.n_excluded_incomplete == 0
    )
    acf_fallback = any(row.acf_fallback_models for row in report.clips)
    design = {
        **design_inputs,
        "n_excluded_incomplete": report.n_excluded_incomplete,
        "excluded_clip_keys": list(report.excluded_clip_keys),
        "n_folds": len(report.folds),
        "acf_fallback": acf_fallback,
    }
    canonical = (
        report.status == "tested"
        and design_complete
        and not manifest.git_dirty
        and not acf_fallback
    )
    role = artifact_role(report, dataset, canonical=canonical)
    if args.out is not None:
        target = Path(args.out)
    elif dataset.is_synthetic:
        target = DEFAULT_SYNTHETIC_OUT
    elif canonical:
        target = DEFAULT_REAL_OUT
    else:
        target = failed_out
    manifest.notes.update(
        {
            "fold_participants": [fold.test_participant_id for fold in report.folds],
            "acf_fallback": acf_fallback,
        }
    )
    payload = external_payload(
        report=report,
        dataset=dataset,
        adapter_reference=args.adapter,
        manifest=manifest,
        design_complete=design_complete,
        design=design,
        validation_warnings=[
            {"code": issue.code, "message": issue.message, "clip_key": issue.clip_key}
            for issue in validation.warnings
        ],
    )
    payload["artifact_role"] = role
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest_path = target.with_suffix(".manifest.json")
    manifest.write(manifest_path)

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "artifact_role": role,
                "dataset": dataset.dataset_id,
                "synthetic": dataset.is_synthetic,
                "design_complete": design_complete,
                "acf_fallback": acf_fallback,
                "status": report.status,
                "reason": report.reason,
                "n_clips": report.n_clips,
                "n_participants": report.n_participants,
                "n_folds": len(report.folds),
                "t1": None if report.t1 is None else report.t1.status,
                "t2": None if report.t2 is None else report.t2.status,
                "overall_external_status": report.overall_status,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
