"""Shared declaration of canonical-chain outputs and dirty-check ignores.

The canonical chain rewrites a fixed set of tracked artefacts. Downstream
commands may ignore those paths when checking whether the worktree is clean,
but only paths that really belong to the chain may be ignored: an arbitrary
source path must never be hidden from the provenance check.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHAIN_RESULT_STEMS = (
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
class ChainOutputs:
    """Every tracked artefact a canonical run may rewrite in its worktree."""

    repo_root: Path
    results_dir: Path

    def result(self, stem: str) -> Path:
        return self.results_dir / f"{stem}.json"

    def result_manifest(self, stem: str) -> Path:
        return self.results_dir / f"{stem}.manifest.json"

    @property
    def pipeline_parity(self) -> Path:
        return self.result("pipeline_parity")

    @property
    def reliability(self) -> Path:
        return self.result("reliability")

    @property
    def fusion(self) -> Path:
        return self.result("fusion")

    @property
    def internal(self) -> Path:
        return self.result("internal")

    @property
    def calibration(self) -> Path:
        return self.result("calibration")

    @property
    def weight_exploration(self) -> Path:
        return self.result("weight_exploration")

    @property
    def agreement(self) -> Path:
        return self.result("agreement")

    @property
    def transport(self) -> Path:
        return self.result("transport")

    @property
    def camera_stratified(self) -> Path:
        return self.result("camera_stratified")

    @property
    def stress_pose(self) -> Path:
        return self.result("stress_pose")

    @property
    def window_sweep(self) -> Path:
        return self.result("window_sweep")

    @property
    def deck_numbers(self) -> Path:
        return self.result("deck_numbers")

    @property
    def visuals_dir(self) -> Path:
        return self.results_dir / "visuals"

    @property
    def visual_assets(self) -> Path:
        return self.results_dir / "visual_assets.json"

    @property
    def speaker_script(self) -> Path:
        return self.results_dir / "speaker_script.json"

    @property
    def speaker_script_manifest(self) -> Path:
        return self.results_dir / "speaker_script.manifest.json"

    @property
    def speaker_script_doc(self) -> Path:
        return self.repo_root / "docs" / "speaker-script.md"

    @property
    def qa_doc(self) -> Path:
        return self.repo_root / "docs" / "qa.md"

    @property
    def deck_dir(self) -> Path:
        return self.results_dir / "deck"

    @property
    def deck_manifest(self) -> Path:
        return self.results_dir / "deck_manifest.json"

    @property
    def paper_dir(self) -> Path:
        return self.results_dir / "paper"

    @property
    def paper_manifest(self) -> Path:
        return self.results_dir / "paper_manifest.json"

    @property
    def all_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for stem in CHAIN_RESULT_STEMS:
            paths.extend((self.result(stem), self.result_manifest(stem)))
        paths.extend(
            (
                self.visuals_dir,
                self.visual_assets,
                self.speaker_script,
                self.speaker_script_manifest,
                self.speaker_script_doc,
                self.qa_doc,
                self.deck_dir,
                self.deck_manifest,
                self.paper_dir,
                self.paper_manifest,
            )
        )
        return tuple(dict.fromkeys(paths))

    def is_declared(self, path: str | Path) -> bool:
        """Whether ``path`` is a declared chain output or inside an output directory."""

        resolved = Path(path).resolve()
        declared = {candidate.resolve() for candidate in self.all_paths}
        if resolved in declared:
            return True
        for directory in (self.visuals_dir, self.deck_dir, self.paper_dir):
            root = directory.resolve()
            if resolved == root or root in resolved.parents:
                return True
        return False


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


def parse_ignore_dirty_paths(
    parser: argparse.ArgumentParser,
    raw_paths: list[Path] | tuple[Path, ...],
    *,
    repo_root: str | Path,
    results_dir: str | Path,
) -> tuple[Path, ...]:
    """Validate and de-duplicate ``--ignore-dirty-path`` values.

    Every ignored path must resolve inside the repository and name a declared
    canonical-chain output. Arbitrary source or scratch files are rejected so
    the dirty-tree check cannot be weakened by command-line flags.
    """

    repo = Path(repo_root).resolve()
    chain = ChainOutputs(repo_root=repo, results_dir=Path(results_dir).resolve())
    validated: list[Path] = []
    for raw in raw_paths:
        resolved = Path(raw).resolve()
        try:
            resolved.relative_to(repo)
        except ValueError:
            parser.error(f"--ignore-dirty-path must resolve inside the repository root: {raw}")
        if not chain.is_declared(resolved):
            parser.error(f"--ignore-dirty-path is not a declared canonical chain output: {raw}")
        if resolved not in validated:
            validated.append(resolved)
    return tuple(validated)
