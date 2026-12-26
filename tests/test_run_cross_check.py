"""抓量測異常：由指令進入點以手算例子檢查抓取率、誤報率與 S4。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli
from gait_analysis.conditions import CONDITIONS, DEGRADED_CONDITIONS, NEW_POSE_MODELS
from gait_analysis.cross_check import Check, Judgement, alarm_threshold, judge_s4
from gait_analysis.participant_stats import sign_flip_p

REFERENCE = 100.0
# 三位參與者，每人四趟走路。
KEYS = [f"OAW0{p}|top|front|{n}" for p in (1, 2, 3) for n in range(4)]

Errors = dict[tuple[str, str, str], float | None]


def check(tmp_path: Path, errors: Errors) -> dict:
    """``errors``：（條件, 模型或 flow, 走路）的誤差；沒列出的誤差是 1 步/分，None 表示拒絕。"""

    paths = []
    for condition in CONDITIONS:

        def result(arm: str, key: str, condition: str = condition) -> dict:
            error = errors.get((condition, arm, key), 1.0)
            cadence = None if error is None else REFERENCE + error
            reason = "no_periodicity" if error is None else None
            return {"cadence_steps_min": cadence, "reason": reason, "flags": []}

        rows = [
            {
                "clip_key": key,
                "flow": result("flow", key),
                "pose": {arm: result(arm, key) for arm in NEW_POSE_MODELS},
                "n_frames": 10,
                "quality": {"full_frame": None, "legs": None, "reason": "nobody_walking"},
            }
            for key in KEYS
        ]
        run = {"condition": condition, "clips": rows, "run_id": condition, "git_dirty": False}
        run |= {"alignment_run_id": "one", "measurement": {}, "not_aligned": []}
        paths.append(tmp_path / f"{condition}.json")
        paths[-1].write_text(json.dumps(run))
    references = tmp_path / "references.json"
    rows = [{"clip_key": key, "reference_cadence_steps_min": REFERENCE} for key in KEYS]
    references.write_text(json.dumps({"predictions": rows}))
    out = tmp_path / "out.json"
    argv = ["cross-check", "--runs", *map(str, paths), "--references", str(references)]
    assert cli.main([*argv, "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_flow_catches_an_error_that_two_skeletons_share(tmp_path: Path) -> None:
    # 嚴重模糊時，所有骨架在同一趟都多算 40；光流正確。
    shared = {("blur-severe", model, KEYS[0]): 40.0 for model in NEW_POSE_MODELS}

    result = check(tmp_path, shared)

    s4 = result["s4"]
    assert s4["verdict"] == "passed"
    assert s4["caught"] == {"flow": 4, "second_skeleton": 0, "constant_guess": 4}
    assert list(s4["extra_caught_by_participant"].values()) == [4, 0, 0]
    # 差距是 4、0、0：換掉正負號後總和一樣極端，沒有統計證據；猜固定步頻也一樣好。
    assert s4["participant_sign_flip_p"] == 1.0
    assert (s4["more_than_constant_guess"], s4["claim_supported"]) == (False, False)
    skeleton = result["degraded_video"]["0.1"]["second_skeleton"]
    assert (skeleton["n_severe_judge_agrees"], skeleton["n_false_alarms"]) == (4, 0)
    assert (skeleton["n_severe"], skeleton["n_severe_clips"]) == (4, 1)
    outcomes = {
        judge: own["outcome"] for judge, own in result["severe_errors"][0]["judges"].items()
    }
    assert outcomes == {"flow": "alarm", "second_skeleton": "agrees", "constant_guess": "alarm"}


def test_a_judge_that_refuses_catches_nothing(tmp_path: Path) -> None:
    errors: Errors = {("dark-severe", "rtmpose", KEYS[0]): 40.0}
    errors[("dark-severe", "flow", KEYS[0])] = None

    result = check(tmp_path, errors)

    assert result["s4"]["verdict"] == "failed"
    assert result["s4"]["caught"] == {"flow": 0, "second_skeleton": 1, "constant_guess": 1}
    flow = result["degraded_video"]["0.1"]["flow"]
    # 光流對這趟的四個模型都拒絕，其中一個是嚴重錯誤。
    assert (flow["n_severe_judge_refused"], flow["n_judge_refused"]) == (1, 4)


def test_thresholds_come_from_other_people(tmp_path: Path) -> None:
    # 第一個人的光流每趟都差 9；其他人差距是 0，門檻因此是 0，這個人的每趟都被誤報。
    errors: Errors = {
        (condition, "flow", key): 10.0
        for condition in DEGRADED_CONDITIONS
        for key in KEYS
        if key.startswith("OAW01")
    }
    errors[("dark-severe", "rtmpose", KEYS[-1])] = 40.0

    flow = check(tmp_path, errors)["degraded_video"]["0.1"]["flow"]

    # 6 種條件 × 4 個模型 × 12 趟 = 288 次檢查，1 次是嚴重錯誤；第一個人有 6 × 4 × 4 = 96 次。
    assert (flow["n_checked"], flow["n_severe"], flow["n_false_alarms"]) == (288, 1, 96)
    assert flow["false_alarm_rate"] == pytest.approx(96 / 287)


def test_the_second_skeleton_is_the_best_other_model_on_clean_video(tmp_path: Path) -> None:
    errors: Errors = {("clean", "yolov8", key): 0.0 for key in KEYS}
    errors |= {("clean", "vitpose", key): 0.5 for key in KEYS}

    result = check(tmp_path, errors)

    assert result["second_skeleton_for"] == {
        "rtmpose": "yolov8",
        "vitpose": "yolov8",
        "yolov8": "vitpose",
        "yolo26": "yolov8",
    }


def test_clean_video_errors_stay_out_of_the_verdict(tmp_path: Path) -> None:
    result = check(tmp_path, {("clean", "rtmpose", KEYS[0]): 40.0})
    assert result["s4"]["verdict"] == "not_testable"
    assert result["clean_video"]["judges"]["flow"]["n_caught"] == 1


def test_s4_needs_degradation_that_matters(tmp_path: Path) -> None:
    # 12 趟中 1 趟嚴重錯誤超過 5%，所以關卡成立；沒有嚴重錯誤時，關卡就不成立。
    assert check(tmp_path, {})["s4"]["reason"] == "degradation_does_not_affect_cadence"
    small = {
        (condition, model, key): 6.0
        for condition in DEGRADED_CONDITIONS
        for model in NEW_POSE_MODELS
        for key in KEYS
    }
    # 平均誤差 6 超過 5，關卡成立，但沒有任何嚴重錯誤可抓。
    assert check(tmp_path, small)["s4"]["reason"] == "no_severe_errors"


def test_the_threshold_leaves_the_allowed_share_of_false_alarms() -> None:
    def make(score: float | None, error: float = 0.0) -> Check:
        return Check("P1", "clip", "clean", "model", error, score)

    # 十筆可接受：兩筆被裁判拒絕，其餘差距 1 到 8。10% 容許一筆超過，所以門檻是 7。
    checks = [make(None), make(None), *(make(float(value)) for value in range(1, 9))]
    # 嚴重錯誤不參與決定門檻。
    checks.append(make(90.0, error=40.0))
    assert alarm_threshold(checks, 0.10) == 7.0
    assert alarm_threshold(checks, 0.20) == 6.0
    # 不到一筆的額度等於一筆都不容許。
    assert alarm_threshold(checks, 0.05) == 8.0


def test_a_claim_needs_evidence_from_enough_people() -> None:
    def judged(people: int, *, guess: str) -> dict:
        """每人一個嚴重錯誤：光流都抓到，第二個骨架都沒抓到。"""

        scores = {"flow": 40.0, "second_skeleton": 0.0}
        scores["constant_guess"] = 40.0 if guess == "good" else 0.0
        return {
            judge: [
                Judgement(Check(f"P{index}", f"clip{index}", "blur-severe", "m", 40.0, score), 5.0)
                for index in range(people)
            ]
            for judge, score in scores.items()
        }

    # 五個人全部同方向時，精確 p 值是 2 / 32，仍大於 0.05；六個人是 2 / 64。
    five = judge_s4(judged(5, guess="bad"), degradation_matters=True)
    assert (five.verdict, five.claim_supported) == ("passed", False)
    assert judge_s4(judged(6, guess="bad"), degradation_matters=True).claim_supported
    assert not judge_s4(judged(6, guess="good"), degradation_matters=True).claim_supported


def test_sign_flip_counts_all_equally_extreme_signs() -> None:
    # 四個人都是正 1：16 種組合中，只有全正與全負一樣極端。
    assert sign_flip_p([1.0, 1.0, 1.0, 1.0]) == pytest.approx(2 / 16)
    assert sign_flip_p([1.0, -1.0]) == 1.0
