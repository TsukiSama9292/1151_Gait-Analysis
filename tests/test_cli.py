"""Tests for the unified ``gait`` command dispatcher (ticket 01)."""

from __future__ import annotations

import re

import pytest

from gait_analysis import cli

EXPECTED_COMMANDS = {
    "align-clips",
    "degrade",
    "fetch",
    "flow-cadence",
    "flow-clips",
    "flow-validate",
    "choose-restoration",
    "train-restoration",
    "evaluate-restoration",
    "choose-motion-weight",
    "choose-training-steps",
    "treated-clips",
    "cross-check",
    "compare-restorations",
    "degradation-gate",
    "compare-models",
    "pose-cadence",
    "preprocess",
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
    "video-poses",
    "window-sweep",
    "external-transport",
    "health-gait",
    "compare-anomaly-networks",
    "repair-labels",
    "clinical-trends",
    "compare-frame-sizes",
    "publish-results",
    "health-gait-plan",
    "health-gait-flow",
    "report",
    "visuals",
    "speaker-script",
    "deck",
    "paper",
    "research-figures",
    "research-paper",
    "canonical",
    "all",
}


def test_inventory_matches_authoritative_command_list() -> None:
    assert set(cli.COMMANDS) == EXPECTED_COMMANDS
    for name, command in cli.COMMANDS.items():
        assert command.description, name
        assert command.module, name


def test_no_arguments_shows_inventory_and_returns_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    out = capsys.readouterr().out
    for name in EXPECTED_COMMANDS:
        assert name in out


def test_help_returns_zero_and_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "calibration" in out
    assert "canonical" in out


def test_help_describes_the_22_page_deck_and_canonical_paper_step(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "22 頁、20 分鐘" in out
    assert "含簡報與論文" in out

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["deck", "--help"])
    assert excinfo.value.code == 0
    deck_help = capsys.readouterr().out
    assert "22-page" in deck_help
    assert "20-minute" in deck_help
    assert "期末報告_20分鐘_YYYY-MM-DD.pptx" in deck_help

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["paper", "--help"])
    assert excinfo.value.code == 0
    paper_help = capsys.readouterr().out
    assert "five-page" in paper_help
    compact_help = re.sub(r"\s+", "", paper_help)
    assert "成果報告書_YYYY-MM-DD.docx" in compact_help
    assert "--allow-dirty" in paper_help

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["canonical", "--help"])
    assert excinfo.value.code == 0
    assert "paper" in capsys.readouterr().out


@pytest.mark.parametrize("name", sorted(EXPECTED_COMMANDS))
def test_each_command_help_exits_zero(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([name, "--help"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip()


def test_unknown_command_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["no-such-command"]) == 2
    err = capsys.readouterr().err
    assert "no-such-command" in err
