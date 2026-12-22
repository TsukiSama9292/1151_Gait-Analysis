"""Tests for the canonical/all orchestration entry points (ticket 11)."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from gait_analysis.canonical_chain import ChainOutputs
from gait_analysis.cli import orchestrate

# command name -> cli module whose ``main`` the orchestrator dispatches to
STEP_MODULES = {
    "parity": "gait_analysis.cli.pipeline_parity",
    "reliability": "gait_analysis.cli.reliability",
    "fusion": "gait_analysis.cli.fusion",
    "internal": "gait_analysis.cli.internal",
    "calibration": "gait_analysis.cli.calibration",
    "weights": "gait_analysis.cli.weights",
    "agreement": "gait_analysis.cli.agreement",
    "transport": "gait_analysis.cli.transport",
    "camera-stratified": "gait_analysis.cli.camera_stratified",
    "stress": "gait_analysis.cli.stress_pose",
    "window-sweep": "gait_analysis.cli.window_sweep",
    "report": "gait_analysis.cli.report_data",
    "visuals": "gait_analysis.cli.visuals",
    "speaker-script": "gait_analysis.cli.speaker_script",
    "deck": "gait_analysis.cli.deck",
    "paper": "gait_analysis.cli.paper",
}

CANONICAL_ORDER = [
    "parity",
    "reliability",
    "fusion",
    "internal",
    "calibration",
    "weights",
    "agreement",
    "transport",
    "camera-stratified",
    "stress",
    "window-sweep",
    "report",
    "visuals",
    "speaker-script",
    "deck",
    "paper",
]

AUXILIARY = ["agreement", "transport", "camera-stratified", "stress", "window-sweep"]


class Recorder:
    """Fake step mains recording (command, argv) and returning a chosen code."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fail_at: str | None = None,
        soft_fail_at: str | None = None,
    ) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.fail_at = fail_at
        self.soft_fail_at = soft_fail_at
        for name, module_path in STEP_MODULES.items():
            monkeypatch.setattr(module_path + ".main", self._fake(name))

    def _fake(self, name: str):
        def fake(argv: list[str] | None = None) -> int:
            resolved = list(argv or [])
            self.calls.append((name, resolved))
            role = "failed_debug" if name == self.soft_fail_at else "canonical"
            for flag in orchestrate._OUTPUT_FLAGS:
                if flag in resolved:
                    out = Path(resolved[resolved.index(flag) + 1])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    payload = {"artifact_role": role, "call": uuid.uuid4().hex}
                    out.write_text(json.dumps(payload), encoding="utf-8")
                    break
            return 1 if name == self.fail_at else 0

        return fake

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def argv_for(self, name: str) -> list[str]:
        return dict(self.calls)[name]


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("results/\ndocs/\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "init",
        ],
        cwd=repo,
        check=True,
    )


def _base_args(tmp_path: Path) -> list[str]:
    _init_repo(tmp_path)
    return [
        "--toaga-root",
        str(tmp_path / "toaga"),
        "--pilot-results",
        str(tmp_path / "pilot.json"),
        "--pose-root",
        str(tmp_path / "pose"),
        "--repo-root",
        str(tmp_path),
    ]


def test_canonical_runs_main_chain_in_dependency_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main(_base_args(tmp_path)) == 0
    assert recorder.names == CANONICAL_ORDER
    out = capsys.readouterr().out
    assert "deck" in out and "paper" in out and "ok" in out


def test_canonical_runs_paper_after_deck_from_the_same_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main(_base_args(tmp_path)) == 0
    assert recorder.names.index("report") < recorder.names.index("visuals")
    assert recorder.names.index("visuals") < recorder.names.index("speaker-script")
    assert recorder.names.index("speaker-script") < recorder.names.index("deck")
    assert recorder.names.index("deck") < recorder.names.index("paper")

    def flag_value(argv: list[str], flag: str) -> str:
        return argv[argv.index(flag) + 1]

    report_arg = str(tmp_path / "results" / "deck_numbers.json")
    paper_argv = recorder.argv_for("paper")
    assert flag_value(paper_argv, "--report") == report_arg
    assert flag_value(recorder.argv_for("deck"), "--report") == report_arg
    assert flag_value(paper_argv, "--visuals") == str(tmp_path / "results" / "visual_assets.json")
    assert flag_value(paper_argv, "--out-dir") == str(tmp_path / "results" / "paper")
    assert flag_value(paper_argv, "--manifest") == str(tmp_path / "results" / "paper_manifest.json")


def test_canonical_forwards_required_upstream_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main(_base_args(tmp_path)) == 0
    assert str(tmp_path / "toaga") in recorder.argv_for("parity")
    pilot_argv = recorder.argv_for("reliability")
    assert str(tmp_path / "pilot.json") in pilot_argv
    assert str(tmp_path / "pose") in recorder.argv_for("fusion")
    # downstream steps read the upstream artefacts the chain just wrote
    assert "pipeline_parity.json" in " ".join(pilot_argv)


def test_canonical_stops_on_first_failure_without_running_downstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder(monkeypatch, fail_at="reliability")
    assert orchestrate.main(_base_args(tmp_path)) == 1
    assert recorder.names == ["parity", "reliability"]
    out = capsys.readouterr().out
    assert "reliability" in out and "fail" in out


def test_canonical_passes_chain_output_ignores_to_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main(_base_args(tmp_path)) == 0
    expected = {
        str(path)
        for path in ChainOutputs(
            repo_root=tmp_path,
            results_dir=tmp_path / "results",
        ).all_paths
    }
    for name, argv in recorder.calls:
        values = {
            argv[index + 1] for index, flag in enumerate(argv) if flag == "--ignore-dirty-path"
        }
        assert values == expected, name
        assert len(values) == len(expected), name


def test_allow_dirty_forwarded_only_when_explicitly_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "dirty-run"
    recorder = Recorder(monkeypatch)
    assert orchestrate.main([*_base_args(first), "--allow-dirty"]) == 0
    assert "--allow-dirty" in recorder.argv_for("speaker-script")
    assert "--allow-dirty" in recorder.argv_for("deck")
    assert "--allow-dirty" in recorder.argv_for("paper")

    second = tmp_path / "clean-run"
    recorder2 = Recorder(monkeypatch)
    assert orchestrate.main(_base_args(second)) == 0
    assert "--allow-dirty" not in recorder2.argv_for("speaker-script")
    assert "--allow-dirty" not in recorder2.argv_for("paper")


def test_canonical_refuses_dirty_worktree_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _base_args(tmp_path)
    (tmp_path / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    recorder = Recorder(monkeypatch)

    assert orchestrate.main(args) == 1

    assert recorder.calls == []
    out = capsys.readouterr().out
    assert "dirty" in out.lower() and "startup" in out.lower()
    assert "--allow-dirty" in out


def test_canonical_allow_dirty_bypasses_startup_clean_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _base_args(tmp_path)
    (tmp_path / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    recorder = Recorder(monkeypatch)

    assert orchestrate.main([*args, "--allow-dirty"]) == 0
    assert recorder.names == CANONICAL_ORDER


def test_rehearsal_seconds_forwarded_to_speaker_script_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main([*_base_args(tmp_path), "--rehearsal-seconds", "570"]) == 0
    assert "570" in recorder.argv_for("speaker-script")
    assert all("570" not in argv for name, argv in recorder.calls if name != "speaker-script")


def test_all_adds_auxiliary_analyses_before_report_and_excludes_fetch_external_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder(monkeypatch)
    assert orchestrate.main_all(_base_args(tmp_path)) == 0
    for name in AUXILIARY:
        assert name in recorder.names
    assert recorder.names.index("weights") < recorder.names.index("agreement")
    assert recorder.names.index("window-sweep") < recorder.names.index("report")
    assert recorder.names.index("report") < recorder.names.index("deck")
    assert recorder.names.index("deck") < recorder.names.index("paper")
    for excluded in ("fetch", "external-transport", "health-gait", "preprocess"):
        assert excluded not in recorder.names
    # transport freezes its own seed default; the orchestrator must not override it
    assert "--seed" not in recorder.argv_for("transport")


def test_canonical_detects_failed_debug_artefact_despite_zero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder(monkeypatch, soft_fail_at="fusion")
    assert orchestrate.main(_base_args(tmp_path)) == 1
    assert recorder.names == ["parity", "reliability", "fusion"]
    assert "fusion fail" in capsys.readouterr().out


def test_canonical_stops_when_paper_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder(monkeypatch, fail_at="paper")
    assert orchestrate.main(_base_args(tmp_path)) == 1
    assert recorder.names[-1] == "paper"
    assert recorder.names.count("paper") == 1
    out = capsys.readouterr().out
    assert "paper fail" in out
    assert "completed:" in out and "deck" in out


def test_canonical_treats_non_canonical_paper_manifest_as_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = Recorder(monkeypatch, soft_fail_at="paper")
    assert orchestrate.main(_base_args(tmp_path)) == 1
    assert recorder.names[-1] == "paper"
    assert "paper fail" in capsys.readouterr().out
