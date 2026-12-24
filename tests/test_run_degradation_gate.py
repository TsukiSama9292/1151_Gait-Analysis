"""劣化關卡：由指令進入點檢查判定規則、成對變化與同時算錯的走路。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli

REFERENCE = 100.0
CONDITIONS = (
    "clean",
    "noise-moderate",
    "noise-severe",
    "dark-moderate",
    "dark-severe",
    "blur-moderate",
    "blur-severe",
)
MODELS = ("rtmpose", "vitpose", "yolov8", "yolo26")
KEYS = [f"OAW0{p}|top|{d}|{n}" for p in (1, 2) for d in ("front", "back") for n in (1, 2)]


def result(cadence: float | None) -> dict:
    return {
        "cadence_steps_min": cadence,
        "reason": "no_periodicity" if cadence is None else None,
        "flags": [],
    }


def gate(
    tmp_path: Path,
    errors: dict[tuple[str, str, str], float | None],
    conditions: tuple[str, ...] = CONDITIONS,
    changed: dict[str, dict] | None = None,
) -> tuple[int, Path]:
    """``errors``：（條件, 模型, 走路）的誤差；沒列出的誤差是 1 步/分，None 表示拒絕。"""

    paths = []
    for condition in conditions:

        def cadence(arm: str, key: str, condition: str = condition) -> dict:
            error = errors.get((condition, arm, key), 1.0)
            return result(None if error is None else REFERENCE + error)

        rows = [
            {
                "clip_key": key,
                "flow": cadence("flow", key),
                "n_frames": 100,
                "quality": {"full_frame": None, "legs": None, "reason": "nobody_walking"},
                "pose": {arm: cadence(arm, key) for arm in MODELS},
            }
            for key in KEYS
        ]
        paths.append(tmp_path / f"{condition}.json")
        run = {"condition": condition, "clips": rows}
        run |= {"run_id": condition, "alignment_run_id": "one", "measurement": {}}
        run |= {"git_dirty": False, "not_aligned": []} | (changed or {}).get(condition, {})
        paths[-1].write_text(json.dumps(run))
    references = tmp_path / "references.json"
    rows = [{"clip_key": key, "reference_cadence_steps_min": REFERENCE} for key in KEYS]
    references.write_text(json.dumps({"predictions": rows}))
    out = tmp_path / "gate.json"
    argv = ["degradation-gate", "--runs", *map(str, paths), "--references", str(references)]
    return cli.main([*argv, "--out", str(out)]), out


def read(outcome: tuple[int, Path]) -> dict:
    code, out = outcome
    assert code == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_small_errors_everywhere_mean_no_effect(tmp_path: Path) -> None:
    payload = read(gate(tmp_path, {}))

    assert payload["frozen_rule"]["degradation_affects_cadence"] is False
    assert payload["primary_loss_change"]["mean"] == 0.0
    assert payload["conditions"]["dark-severe"]["arms"]["rtmpose"]["s1_thresholds"] == "passed"


def test_one_failing_pose_model_is_enough_but_flow_does_not_count(tmp_path: Path) -> None:
    flow_only = read(gate(tmp_path, {("noise-severe", "flow", key): 30.0 for key in KEYS}))
    one_model = read(gate(tmp_path, {("noise-severe", "yolov8", KEYS[0]): 30.0}))

    assert flow_only["frozen_rule"]["degradation_affects_cadence"] is False
    # 8 趟中 1 趟嚴重算錯是 12.5%。
    assert one_model["frozen_rule"]["degradation_affects_cadence"] is True


def test_errors_already_present_in_clean_video_are_not_blamed_on_degradation(
    tmp_path: Path,
) -> None:
    payload = read(gate(tmp_path, {(c, "yolov8", KEYS[0]): 30.0 for c in CONDITIONS}))

    assert payload["frozen_rule"]["degradation_affects_cadence"] is True
    assert payload["frozen_rule"]["clean_video_meets_thresholds"] == {
        "rtmpose": True,
        "vitpose": True,
        "yolov8": False,
        "yolo26": True,
    }
    assert payload["primary_loss_change"]["mean"] == 0.0
    shared = payload["conditions"]["blur-severe"]["severe_in_two_or_more_pose_models"]
    assert shared == {"clips": [], "new_since_clean": []}


def test_loss_change_is_paired_and_averaged_by_person(tmp_path: Path) -> None:
    errors = {("blur-severe", "rtmpose", key): 4.0 for key in KEYS if key.startswith("OAW01")}
    errors[("blur-severe", "rtmpose", KEYS[-1])] = None
    errors[("blur-severe", "rtmpose", KEYS[-2])] = 25.0

    payload = read(gate(tmp_path, errors))

    # 第一人四趟都差 3；第二人是 0、0、嚴重算錯 40 - 1、被拒絕 20 - 1，平均 14.5。
    condition = payload["conditions"]["blur-severe"]
    arm = condition["arms"]["rtmpose"]
    assert arm["loss_change"]["mean"] == pytest.approx((3 + 14.5) / 2)
    assert arm["loss_change"]["n_participants"] == 2
    assert arm["cadence_shift"] == {
        "n_measured_both": 7,
        "n_newly_rejected": 1,
        "n_newly_measured": 0,
        "median_abs_shift_steps_min": 3.0,
    }
    # 其他三個模型沒有變化；再和其他五種條件平均。
    assert condition["loss_change_over_pose_models"]["mean"] == pytest.approx(8.75 / 4)
    assert payload["primary_loss_change"]["mean"] == pytest.approx(8.75 / 24)


def test_walks_wrong_in_two_models_at_once_are_listed(tmp_path: Path) -> None:
    errors = {("dark-severe", arm, KEYS[2]): -35.0 for arm in ("rtmpose", "yolov8")}
    errors[("dark-severe", "rtmpose", KEYS[3])] = 35.0

    condition = read(gate(tmp_path, errors))["conditions"]["dark-severe"]

    assert condition["severe_in_two_or_more_pose_models"] == {
        "clips": [KEYS[2]],
        "new_since_clean": [KEYS[2]],
    }


def test_a_missing_condition_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        gate(tmp_path, {}, conditions=CONDITIONS[:-1])


@pytest.mark.parametrize(
    "different",
    [
        {"git_dirty": True},
        {"alignment_run_id": "two"},
        {"measurement": {"flow": "other"}},
        {"not_aligned": [KEYS[0]]},
        {"clips": []},
        {"clips": [{"clip_key": k, "flow": {}, "pose": {"rtmpose": {}}} for k in KEYS]},
    ],
)
def test_runs_that_cannot_be_compared_are_refused(tmp_path: Path, different: dict) -> None:
    with pytest.raises(SystemExit):
        gate(tmp_path, {}, changed={"dark-moderate": different})
