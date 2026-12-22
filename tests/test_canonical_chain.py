"""Tests for the shared canonical-chain output declaration and dirty checks."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from gait_analysis.canonical_chain import (
    CHAIN_RESULT_STEMS,
    ChainOutputs,
    parse_ignore_dirty_paths,
)
from gait_analysis.cli import report_data
from gait_analysis.manifest import new_run_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("clean\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")


def test_chain_outputs_declares_every_canonical_artefact_once(tmp_path: Path) -> None:
    chain = ChainOutputs(repo_root=tmp_path, results_dir=tmp_path / "results")
    paths = chain.all_paths

    assert len(paths) == len(set(paths))
    for stem in CHAIN_RESULT_STEMS:
        assert chain.result(stem) == tmp_path / "results" / f"{stem}.json"
        assert chain.result_manifest(stem) == tmp_path / "results" / f"{stem}.manifest.json"
        assert chain.result(stem) in paths
        assert chain.result_manifest(stem) in paths
    for path in (
        chain.visuals_dir,
        chain.visual_assets,
        chain.speaker_script,
        chain.speaker_script_manifest,
        chain.speaker_script_doc,
        chain.qa_doc,
        chain.deck_dir,
        chain.deck_manifest,
        chain.paper_dir,
        chain.paper_manifest,
    ):
        assert path in paths
    assert chain.visuals_dir == tmp_path / "results" / "visuals"
    assert chain.speaker_script_doc == tmp_path / "docs" / "speaker-script.md"
    assert chain.qa_doc == tmp_path / "docs" / "qa.md"


def test_chain_outputs_is_declared_accepts_only_chain_paths(tmp_path: Path) -> None:
    chain = ChainOutputs(repo_root=tmp_path, results_dir=tmp_path / "results")

    assert chain.is_declared(chain.pipeline_parity)
    assert chain.is_declared(chain.deck_dir)
    assert chain.is_declared(tmp_path / "results" / "visual_assets.json")
    assert not chain.is_declared(tmp_path / "src" / "gait_analysis" / "manifest.py")
    assert not chain.is_declared(tmp_path / "results" / "unrelated.json")
    assert not chain.is_declared(tmp_path / "uv.lock")


def test_parse_ignore_dirty_paths_accepts_deduplicated_chain_outputs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    chain = ChainOutputs(repo_root=repo, results_dir=repo / "results")
    parser = argparse.ArgumentParser()

    parsed = parse_ignore_dirty_paths(
        parser,
        [chain.pipeline_parity, chain.pipeline_parity, chain.visuals_dir],
        repo_root=repo,
        results_dir=repo / "results",
    )

    assert parsed == (chain.pipeline_parity.resolve(), chain.visuals_dir.resolve())


def test_parse_ignore_dirty_paths_rejects_source_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "gait_analysis").mkdir(parents=True)
    source = repo / "src" / "gait_analysis" / "manifest.py"
    source.write_text("x = 1\n", encoding="utf-8")
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        parse_ignore_dirty_paths(
            parser,
            [source],
            repo_root=repo,
            results_dir=repo / "results",
        )

    err = capsys.readouterr().err
    assert "not a declared canonical chain output" in err


def test_parse_ignore_dirty_paths_rejects_undeclared_results_and_outside_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        parse_ignore_dirty_paths(
            parser,
            [repo / "results" / "scratch.json"],
            repo_root=repo,
            results_dir=repo / "results",
        )
    assert "not a declared canonical chain output" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        parse_ignore_dirty_paths(
            parser,
            [tmp_path / "outside.txt"],
            repo_root=repo,
            results_dir=repo / "results",
        )
    assert "inside the repository" in capsys.readouterr().err


def test_new_run_manifest_records_sorted_repo_relative_ignored_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    input_path = repo / "tracked.txt"
    output = repo / "results" / "deck_numbers.json"
    manifest = new_run_manifest(
        config={"stage": "test"},
        input_paths=[input_path],
        seed=0,
        repo_root=repo,
        ignore_paths=[
            repo / "results" / "visuals",
            repo / "results" / "deck_numbers.json",
            repo / "docs" / "qa.md",
        ],
    )

    assert manifest.notes["dirty_check_ignored_paths"] == [
        "docs/qa.md",
        "results/deck_numbers.json",
        "results/visuals",
    ]
    assert manifest.git_dirty is False
    assert output.exists() is False


def _copy_report_inputs(repo: Path) -> None:
    results = repo / "results"
    results.mkdir(parents=True)
    for name in report_data.ARTIFACTS.values():
        shutil.copy(REPO_ROOT / "results" / name, results / name)
        manifest_name = Path(name).with_suffix(".manifest.json").name
        shutil.copy(REPO_ROOT / "results" / manifest_name, results / manifest_name)
    (repo / "docs").mkdir()
    shutil.copy(
        REPO_ROOT / "docs" / "external-transport-protocol.md",
        repo / "docs" / "external-transport-protocol.md",
    )
    (repo / "results" / "visual_assets.json").write_text("{}\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "source.py").write_text("value = 1\n", encoding="utf-8")


def test_report_cli_accepts_declared_ignore_path_and_records_it(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _copy_report_inputs(repo)
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "inputs")
    # Modify a declared chain output that report_data does not write itself.
    (repo / "results" / "visual_assets.json").write_text('{"stale": true}\n', encoding="utf-8")

    argv = [
        "--results-dir",
        str(repo / "results"),
        "--out",
        str(repo / "results" / "deck_numbers.json"),
        "--repo-root",
        str(repo),
        "--readiness-source",
        str(repo / "docs" / "external-transport-protocol.md"),
        "--generated-at-utc",
        "2026-12-17T00:00:00+00:00",
        "--ignore-dirty-path",
        str(repo / "results" / "visual_assets.json"),
    ]
    assert report_data.main(argv) == 0
    manifest = json.loads(
        (repo / "results" / "deck_numbers.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["git_dirty"] is False
    assert "results/visual_assets.json" in manifest["notes"]["dirty_check_ignored_paths"]
    assert "results/deck_numbers.json" in manifest["notes"]["dirty_check_ignored_paths"]

    with pytest.raises(SystemExit):
        report_data.main(
            [
                *argv[:-2],
                "--ignore-dirty-path",
                str(repo / "src" / "source.py"),
            ]
        )


def test_report_cli_rejects_dirty_source_even_with_ignore_attempt(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _copy_report_inputs(repo)
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "inputs")
    (repo / "src" / "source.py").write_text("value = 2\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        report_data.main(
            [
                "--results-dir",
                str(repo / "results"),
                "--out",
                str(repo / "results" / "deck_numbers.json"),
                "--repo-root",
                str(repo),
                "--readiness-source",
                str(repo / "docs" / "external-transport-protocol.md"),
                "--ignore-dirty-path",
                str(repo / "src" / "source.py"),
            ]
        )
