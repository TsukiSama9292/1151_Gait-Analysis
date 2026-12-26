"""發布結果：由指令進入點檢查逐段資料都被移除，彙總數字保持不變。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gait_analysis import cli


def publish(tmp_path: Path, result: dict, manifest: dict | None = None) -> tuple[dict, dict]:
    source = tmp_path / "full" / "study.json"
    source.parent.mkdir()
    source.write_text(json.dumps(result))
    source.with_suffix(".manifest.json").write_text(json.dumps(manifest or {"inputs": []}))
    out = tmp_path / "public"
    assert cli.main(["publish-results", "--results", str(source), "--out-dir", str(out)]) == 0
    return (
        json.loads((out / "study.json").read_text()),
        json.loads((out / "study.manifest.json").read_text()),
    )


def test_rows_about_people_are_replaced_by_a_count_and_a_hash(tmp_path: Path) -> None:
    rows = [{"clip_key": "OAW01|top|front|1", "cadence": 100.0}, {"clip_key": "OAW02|top|back|1"}]
    public, manifest = publish(
        tmp_path,
        {
            "mae_steps_min": 2.5,
            "clips": rows,
            "by_person": {"OAW01": 1, "OAW02": 0, "OAW03": 0},
            "groups": {"front": {"n": 1, "worst": "PA012"}},
        },
        {"seed": 0, "inputs": [{"path": "videos/OAW01-top.mp4", "sha256": "aa"}]},
    )

    assert public["mae_steps_min"] == 2.5
    assert public["clips"]["withheld_rows"] == 2
    assert public["by_person"]["withheld_rows"] == 3
    assert public["groups"]["front"] == {"n": 1, "worst": {"withheld_rows": 1, "sha256": None}}
    assert manifest["inputs"]["withheld_rows"] == 1
    assert manifest["seed"] == 0


def test_a_number_that_comes_from_one_person_is_withheld(tmp_path: Path) -> None:
    interval = {"mean": 1.1, "low": None, "n_participants": 1, "confidence": 0.95}
    everyone = {"mean": 14.6, "n_participants": 11, "confidence": 0.95}
    arm = {
        "n_measured": 1,
        "n_participants": 1,
        "mae_steps_min": 1.1,
        "participant_mae_interval": interval,
        "loss_change": everyone,
        "cadence_shift": {"n_measured_both": 1, "median_abs_shift_steps_min": 0.4},
    }

    public, _ = publish(tmp_path, {"flow": arm, "rtmpose": {**arm, "n_participants": 2}})

    assert public["flow"]["mae_steps_min"] is None
    assert public["flow"]["withheld_reason"] == "only_one_participant"
    assert public["flow"]["n_measured"] == 1
    assert public["flow"]["participant_mae_interval"]["mean"] is None
    assert public["flow"]["cadence_shift"]["median_abs_shift_steps_min"] is None
    assert public["flow"]["loss_change"] == everyone
    assert public["rtmpose"]["mae_steps_min"] == 1.1


def test_the_public_copy_names_the_full_result_it_came_from(tmp_path: Path) -> None:
    public, _ = publish(tmp_path, {"clips": [{"participant_id": "PA001"}], "mae": 1.0})

    full = (tmp_path / "full" / "study.json").read_bytes()
    assert public["full_result_sha256"] == hashlib.sha256(full).hexdigest()


def test_a_result_without_a_manifest_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "study.json"
    source.write_text("{}")

    with pytest.raises(SystemExit):
        cli.main(["publish-results", "--results", str(source), "--out-dir", str(tmp_path / "out")])
