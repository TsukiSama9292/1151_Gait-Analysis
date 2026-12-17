"""Canonical and full-chain (``all``) orchestration over the unified ``gait`` entry points.

``canonical`` runs the full chain in dependency order, from upstream analyses
through report data, visuals, speaker script, deck, and paper. The report step
validates that every analysis artefact links to the fresh upstream run ids,
so the auxiliary analyses (agreement, transport, camera-stratified, stress,
window-sweep) are part of both presets; ``all`` is the explicit full-chain
alias. Data download, external transport, and the single-model appendix are
deliberately not part of either preset chain.
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from gait_analysis.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEED = 20261118
_CHAIN_RESULT_STEMS = (
    "pipeline_parity",
    "reliability",
    "fusion",
    "internal",
    "calibration",
    "weight_exploration",
    "agreement",
    "transport",
    "camera_stratified",
    "stress_pose",
    "window_sweep",
    "deck_numbers",
)


@dataclass(frozen=True)
class _Options:
    toaga_root: Path
    pilot_results: Path
    pose_root: Path
    repo_root: Path
    results_dir: Path
    seed: int
    allow_dirty: bool
    rehearsal_seconds: int | None


@dataclass(frozen=True)
class _Step:
    name: str
    module: str
    build_argv: Callable[[], list[str]]
    allow_dirty: bool = False
    seed: bool = False


def _chain_output_paths(opts: _Options) -> tuple[Path, ...]:
    """Every tracked artefact a canonical run rewrites in its own worktree."""

    results = opts.results_dir
    repo = opts.repo_root
    paths: list[Path] = []
    for stem in _CHAIN_RESULT_STEMS:
        payload = results / f"{stem}.json"
        paths.extend((payload, payload.with_suffix(".manifest.json")))
    paths.extend(
        (
            results / "visuals",
            results / "visual_assets.json",
            results / "speaker_script.json",
            results / "speaker_script.manifest.json",
            repo / "docs" / "speaker-script.md",
            repo / "docs" / "qa.md",
            results / "deck",
            results / "deck_manifest.json",
            results / "paper",
            results / "paper_manifest.json",
        )
    )
    return tuple(dict.fromkeys(paths))


def _ignore_dirty_args(opts: _Options) -> list[str]:
    argv: list[str] = []
    for path in _chain_output_paths(opts):
        argv.extend(("--ignore-dirty-path", str(path)))
    return argv


def _steps(opts: _Options) -> list[_Step]:
    results = opts.results_dir
    repo = opts.repo_root

    def parity() -> list[str]:
        argv = [
            "--toaga-root",
            str(opts.toaga_root),
            "--pilot-results",
            str(opts.pilot_results),
            "--out",
            str(results / "pipeline_parity.json"),
            "--repo-root",
            str(repo),
        ]
        return argv

    def reliability() -> list[str]:
        return [
            "--parity-results",
            str(results / "pipeline_parity.json"),
            "--pilot-results",
            str(opts.pilot_results),
            "--out",
            str(results / "reliability.json"),
            "--repo-root",
            str(repo),
        ]

    def fusion() -> list[str]:
        return [
            "--pose-root",
            str(opts.pose_root),
            "--reliability-results",
            str(results / "reliability.json"),
            "--out",
            str(results / "fusion.json"),
            "--repo-root",
            str(repo),
        ]

    def internal() -> list[str]:
        return [
            "--reliability-results",
            str(results / "reliability.json"),
            "--fusion-results",
            str(results / "fusion.json"),
            "--out",
            str(results / "internal.json"),
            "--repo-root",
            str(repo),
        ]

    def trio(out_name: str) -> list[str]:
        return [
            "--internal-results",
            str(results / "internal.json"),
            "--fusion-results",
            str(results / "fusion.json"),
            "--reliability-results",
            str(results / "reliability.json"),
            "--out",
            str(results / out_name),
            "--repo-root",
            str(repo),
        ]

    def reliability_fusion(out_name: str) -> list[str]:
        return [
            "--reliability-results",
            str(results / "reliability.json"),
            "--fusion-results",
            str(results / "fusion.json"),
            "--out",
            str(results / out_name),
            "--repo-root",
            str(repo),
        ]

    def report() -> list[str]:
        return [
            "--results-dir",
            str(results),
            "--out",
            str(results / "deck_numbers.json"),
            "--repo-root",
            str(repo),
        ]

    def visuals() -> list[str]:
        return [
            "--report",
            str(results / "deck_numbers.json"),
            "--out-dir",
            str(results / "visuals"),
            "--registry",
            str(results / "visual_assets.json"),
            "--repo-root",
            str(repo),
        ]

    def speaker_script() -> list[str]:
        argv = [
            "--report",
            str(results / "deck_numbers.json"),
            "--out",
            str(results / "speaker_script.json"),
            "--script-doc",
            str(repo / "docs" / "speaker-script.md"),
            "--qa-doc",
            str(repo / "docs" / "qa.md"),
            "--repo-root",
            str(repo),
        ]
        if opts.rehearsal_seconds is not None:
            argv += ["--rehearsal-seconds", str(opts.rehearsal_seconds)]
        return argv

    def deck() -> list[str]:
        return [
            "--report",
            str(results / "deck_numbers.json"),
            "--visuals",
            str(results / "visual_assets.json"),
            "--speaker-script",
            str(results / "speaker_script.json"),
            "--out-dir",
            str(results / "deck"),
            "--manifest",
            str(results / "deck_manifest.json"),
            "--repo-root",
            str(repo),
        ]

    def paper() -> list[str]:
        return [
            "--report",
            str(results / "deck_numbers.json"),
            "--visuals",
            str(results / "visual_assets.json"),
            "--out-dir",
            str(results / "paper"),
            "--manifest",
            str(results / "paper_manifest.json"),
            "--repo-root",
            str(repo),
        ]

    # (name, module, builder, allow_dirty, seed)
    spec: list[tuple[str, str, Callable[[], list[str]], bool, bool]] = [
        ("parity", "gait_analysis.cli.pipeline_parity", parity, False, True),
        ("reliability", "gait_analysis.cli.reliability", reliability, True, True),
        ("fusion", "gait_analysis.cli.fusion", fusion, True, True),
        ("internal", "gait_analysis.cli.internal", internal, True, True),
        (
            "calibration",
            "gait_analysis.cli.calibration",
            lambda: trio("calibration.json"),
            True,
            False,
        ),
        (
            "weights",
            "gait_analysis.cli.weights",
            lambda: trio("weight_exploration.json"),
            True,
            False,
        ),
    ]
    # The report step requires every analysis artefact to link-match the fresh
    # upstream run ids, so both presets run the full analysis set.
    spec += [
        (
            "agreement",
            "gait_analysis.cli.agreement",
            lambda: reliability_fusion("agreement.json"),
            True,
            True,
        ),
        (
            "transport",
            "gait_analysis.cli.transport",
            lambda: reliability_fusion("transport.json"),
            True,
            False,  # transport freezes its own seed default; never forwarded
        ),
        (
            "camera-stratified",
            "gait_analysis.cli.camera_stratified",
            lambda: trio("camera_stratified.json"),
            True,
            True,
        ),
        (
            "stress",
            "gait_analysis.cli.stress_pose",
            lambda: [
                "--reliability-results",
                str(results / "reliability.json"),
                "--internal-results",
                str(results / "internal.json"),
                "--pose-root",
                str(opts.pose_root),
                "--out",
                str(results / "stress_pose.json"),
                "--repo-root",
                str(repo),
            ],
            True,
            True,
        ),
        (
            "window-sweep",
            "gait_analysis.cli.window_sweep",
            lambda: [
                "--reliability-results",
                str(results / "reliability.json"),
                "--pose-root",
                str(opts.pose_root),
                "--out",
                str(results / "window_sweep.json"),
                "--repo-root",
                str(repo),
            ],
            True,
            True,
        ),
    ]
    spec += [
        ("report", "gait_analysis.cli.report_data", report, True, False),
        ("visuals", "gait_analysis.cli.visuals", visuals, True, False),
        ("speaker-script", "gait_analysis.cli.speaker_script", speaker_script, True, False),
        ("deck", "gait_analysis.cli.deck", deck, True, False),
        ("paper", "gait_analysis.cli.paper", paper, True, False),
    ]
    return [
        _Step(name=name, module=module, build_argv=builder, allow_dirty=dirty, seed=seed)
        for name, module, builder, dirty, seed in spec
    ]


_OUTPUT_FLAGS = ("--out", "--registry", "--manifest")


def _output_path(argv: list[str]) -> Path | None:
    """The single artefact path a step writes (from its --out-style flag)."""
    for flag, value in zip(argv, argv[1:], strict=False):
        if flag in _OUTPUT_FLAGS:
            return Path(value)
    return None


def _digest(path: Path | None) -> str | None:
    return sha256_file(path) if path is not None and path.is_file() else None


def _stale_or_failed(output_path: Path | None, before: str | None) -> bool:
    """True when a step left no fresh canonical artefact at its output path."""
    if output_path is None:
        return True
    after = _digest(output_path)
    if after is None or after == before:
        return True
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    return isinstance(payload, dict) and payload.get("artifact_role") == "failed_debug"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toaga-root", type=Path, required=True, help="TOAGA dataset root")
    parser.add_argument(
        "--pilot-results", type=Path, required=True, help="frozen pilot reference results"
    )
    parser.add_argument("--pose-root", type=Path, required=True, help="TOAGA pose CSV root")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="artefact directory (default: <repo-root>/results)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow dirty-tree artefacts for local reproduction; manifests still record git_dirty",
    )
    parser.add_argument(
        "--rehearsal-seconds",
        type=int,
        default=None,
        help="measured speaker rehearsal duration forwarded to the speaker-script step",
    )
    return parser


def _run(argv: list[str] | None, *, include_auxiliary: bool) -> int:
    label = "all" if include_auxiliary else "canonical"
    args = _build_parser().parse_args(argv)
    opts = _Options(
        toaga_root=args.toaga_root,
        pilot_results=args.pilot_results,
        pose_root=args.pose_root,
        repo_root=args.repo_root,
        results_dir=args.results_dir or args.repo_root / "results",
        seed=args.seed,
        allow_dirty=args.allow_dirty,
        rehearsal_seconds=args.rehearsal_seconds,
    )
    steps = _steps(opts)
    ignore_args = _ignore_dirty_args(opts)
    completed: list[str] = []
    for index, step in enumerate(steps, start=1):
        print(f"[{label}] {index}/{len(steps)} {step.name} ...", flush=True)
        step_argv: list[str] = [*step.build_argv(), *ignore_args]
        if step.seed:
            step_argv += ["--seed", str(opts.seed)]
        if opts.allow_dirty and step.allow_dirty:
            step_argv += ["--allow-dirty"]
        output_path = _output_path(step_argv)
        before = _digest(output_path)
        try:
            module: ModuleType = importlib.import_module(step.module)
            code = int(module.main(step_argv))
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (1 if exc.code else 0)
        except Exception as exc:  # fail closed with the step summary intact
            print(
                f"[{label}] {step.name} fail ({type(exc).__name__}: {exc}); "
                f"completed: {completed or 'none'}"
            )
            return 1
        if code == 0 and _stale_or_failed(output_path, before):
            code = 1
        if code != 0:
            print(f"[{label}] {step.name} fail (exit {code}); completed: {completed or 'none'}")
            return code
        completed.append(step.name)
        print(f"[{label}] {step.name} ok")
    print(f"[{label}] complete: {', '.join(completed)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the canonical main chain (parity through paper)."""
    return _run(argv, include_auxiliary=False)


def main_all(argv: list[str] | None = None) -> int:
    """Run the full chain (same composition as canonical; explicit alias)."""
    return _run(argv, include_auxiliary=True)
