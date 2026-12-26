"""修復比較：由指令進入點檢查救回多少、副作用與結果是否齊全。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli
from gait_analysis.conditions import CLEAN, CONDITIONS, DEGRADED_CONDITIONS, NEW_POSE_MODELS

REFERENCE = 100.0
KEYS = [f"OAW0{p}|top|front|{n}" for p in (1, 2) for n in (1, 2)]


def treated(
    condition: str, error: float, *, restoration: str = "none", restored_as: str | None = None
) -> dict:
    """每個模型在每趟走路的誤差都相同；光流永遠正確。"""

    def result(cadence: float) -> dict:
        return {"cadence_steps_min": cadence, "reason": None, "flags": []}

    quality = {
        "psnr_db": 30.0 - error,
        "ssim": 0.9,
        "n_frames": 10,
        "n_unchanged_frames": 1,
    }
    unmeasured = {"psnr_db": None, "ssim": None, "n_frames": 0, "n_unchanged_frames": 0}
    rows = [
        {
            "clip_key": key,
            "flow": result(REFERENCE),
            "pose": {model: result(REFERENCE + error) for model in NEW_POSE_MODELS},
            "n_frames": 100,
            "n_frames_not_restored": None if restoration == "none" else 25,
            "quality": {"full_frame": quality, "legs": unmeasured, "reason": None},
        }
        for key in KEYS
    ]
    return {
        "condition": condition,
        "restoration": restoration,
        "restored_as": restored_as,
        "restoration_source": None if restoration == "none" else "choice",
        "run_id": f"{condition}-{restoration}",
        "git_dirty": False,
        "alignment_run_id": "one",
        "measurement": {},
        "not_aligned": [],
        "clips": rows,
    }


def compare(tmp_path: Path, runs: list[dict], *extra: str) -> dict:
    paths = []
    for index, run in enumerate(runs):
        paths.append(tmp_path / f"run{index}.json")
        paths[-1].write_text(json.dumps(run))
    references = tmp_path / "references.json"
    rows = [{"clip_key": key, "reference_cadence_steps_min": REFERENCE} for key in KEYS]
    references.write_text(json.dumps({"predictions": rows}))
    out = tmp_path / "out.json"
    argv = ["compare-restorations", "--runs", *map(str, paths), "--references", str(references)]
    assert cli.main([*argv, "--out", str(out), *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def untreated_runs() -> list[dict]:
    """原始影片誤差 2，劣化後誤差 10。"""

    return [treated(name, 2.0 if name == CLEAN else 10.0) for name in CONDITIONS]


def classical_runs() -> list[dict]:
    """五種條件修復後誤差 4；嚴重模糊反而變成嚴重錯誤（損失 40）。原始影片只有去雜訊有副作用。"""

    on_clean = [
        treated(CLEAN, 2.0 + extra, restoration="classical", restored_as=kind)
        for kind, extra in (("noise", 1.0), ("dark", 0.0), ("blur", 0.0))
    ]
    return on_clean + [
        treated(
            name,
            30.0 if name == "blur-severe" else 4.0,
            restoration="classical",
            restored_as=name.split("-")[0],
        )
        for name in DEGRADED_CONDITIONS
    ]


def test_gain_and_remaining_loss_are_averaged_over_the_six_conditions(tmp_path: Path) -> None:
    result = compare(tmp_path, [*untreated_runs(), *classical_runs()])

    # 五種條件由 10 降到 4，一種由 10 升到 40。
    own = result["restorations"]["classical"]
    assert own["loss_change_from_unrestored"]["mean"] == pytest.approx((5 * -6 + 30) / 6)
    assert own["loss_change_from_clean"]["mean"] == pytest.approx((5 * 2 + 38) / 6)
    severe = result["results"]["blur-severe/classical/blur"]["arms"]
    assert severe["vitpose"]["n_severe"] == 4
    assert severe["flow"]["loss_change"]["mean"] == 0.0


def test_side_effects_on_clean_video_are_listed_separately(tmp_path: Path) -> None:
    result = compare(tmp_path, [*untreated_runs(), *classical_runs()])

    change = result["results"]["clean/classical/noise"]["loss_change_over_pose_models"]
    assert change["mean"] == pytest.approx(1.0)
    assert result["quality"]["clean/classical/noise"] == {
        "full_frame_psnr_db": 27.0,
        "full_frame_ssim": pytest.approx(0.9),
        "legs_psnr_db": None,
        "legs_ssim": None,
        "full_frame_n_clips": 4,
        "legs_n_clips": 0,
        "full_frame_identical_frac": pytest.approx(0.1),
        "legs_identical_frac": None,
        "not_restored_frac": pytest.approx(0.25),
    }
    # 原始影片的副作用不混進六種劣化的平均。
    assert result["restorations"]["classical"]["loss_change_from_unrestored"]["mean"] == 0.0


@pytest.mark.parametrize(
    "dropped",
    ["none/clean", "none/noise-severe", "classical/clean", "classical/dark-severe", "classical"],
)
def test_incomplete_comparisons_are_refused(tmp_path: Path, dropped: str) -> None:
    runs = [*untreated_runs(), *classical_runs()]
    runs = [
        run
        for run in runs
        if dropped not in (f"{run['restoration']}/{run['condition']}", run["restoration"])
    ]
    with pytest.raises(SystemExit):
        compare(tmp_path, runs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("git_dirty", True),
        ("alignment_run_id", "another"),
        ("measurement", {"flow": "other"}),
        ("restoration_source", "another choice"),
    ],
)
def test_runs_made_in_different_ways_are_refused(tmp_path: Path, field: str, value: object) -> None:
    runs = [*untreated_runs(), *classical_runs()]
    runs[-1][field] = value
    with pytest.raises(SystemExit):
        compare(tmp_path, runs)


def test_two_restorations_are_compared_within_the_same_people(tmp_path: Path) -> None:
    # 網路不分劣化，所以沒有 ``restored_as``；每種條件都比傳統方法少 1。
    network = [
        run | {"restoration": "network", "restored_as": None, "restoration_source": "trained"}
        for run in (treated(name, 3.0) for name in CONDITIONS)
    ]

    result = compare(tmp_path, [*untreated_runs(), *classical_runs(), *network])

    differences = result["restoration_differences"]
    assert differences["network_minus_classical"]["mean"] == pytest.approx((5 * -1 + 3 - 40) / 6)
    assert differences["classical_minus_network"]["mean"] == pytest.approx((5 + 40 - 3) / 6)


def network_runs(name: str, errors: dict[int, float], conditions=CONDITIONS) -> list[dict]:
    """``errors`` 是每位參與者的誤差。"""

    runs = []
    for condition in conditions:
        run = treated(condition, 0.0, restoration=name)
        for row in run["clips"]:
            for result in row["pose"].values():
                result["cadence_steps_min"] = REFERENCE + errors[int(row["clip_key"][4])]
        runs.append(run)
    return runs


@pytest.mark.parametrize(("no_motion", "passed"), [({1: 3.0, 2: 3.1}, True), ({1: 5, 2: 1}, False)])
def test_s3_needs_both_intervals_below_zero(
    tmp_path: Path, no_motion: dict[int, float], passed: bool
) -> None:
    classical = [
        treated(c, 9.0, restoration="classical", restored_as=c.split("-")[0])
        for c in DEGRADED_CONDITIONS
    ]
    classical += [run for run in classical_runs() if run["condition"] == CLEAN]
    full = network_runs("network-seed-0", {1: 2.0, 2: 2.0})
    ablation = network_runs("network-no-motion-seed-0", no_motion)

    result = compare(tmp_path, [*untreated_runs(), *classical, *full, *ablation])

    # 和傳統方法相比每人都少 7；和拿掉動作目標的版本相比，每人少 1 與 1.1，或少 3 與多 1。
    differences = result["s3"]["differences"]
    assert differences["network-seed-0_minus_classical"]["mean"] == pytest.approx(-7.0)
    own = differences["network-seed-0_minus_network-no-motion-seed-0"]
    assert own["mean"] == pytest.approx(-1.05 if passed else -1.0)
    assert result["s3"]["passed"] is passed


@pytest.mark.parametrize("changed", [{"steps": 10}, {"other_settings_sha256": "b"}])
def test_networks_trained_differently_are_refused(tmp_path: Path, changed: dict) -> None:
    same = {"steps": 30000, "other_settings_sha256": "a"}
    full = network_runs("network-seed-0", {1: 2.0, 2: 2.0})
    ablation = network_runs("network-no-motion-seed-0", {1: 3.0, 2: 3.0})
    for run in full:
        run["restoration_config"] = same | {"motion_weight": 0.003}
    for run in ablation:
        run["restoration_config"] = same | {"motion_weight": 0.0}
    assert compare(tmp_path, [*untreated_runs(), *full, *ablation])["restorations"]

    for run in ablation:
        run["restoration_config"] |= changed
    with pytest.raises(SystemExit):
        compare(tmp_path, [*untreated_runs(), *full, *ablation])


def test_s3_is_not_judged_without_the_networks(tmp_path: Path) -> None:
    assert compare(tmp_path, [*untreated_runs(), *classical_runs()])["s3"] is None


def test_another_seed_may_cover_only_some_conditions(tmp_path: Path) -> None:
    runs = [*untreated_runs(), *network_runs("network-seed-0", {1: 4.0, 2: 4.0})]
    severe = network_runs("network-seed-1", {1: 7.0, 2: 7.0}, ("noise-severe", "blur-severe"))
    with pytest.raises(SystemExit):
        compare(tmp_path, [*runs, *severe])

    result = compare(tmp_path, [*runs, *severe], "--allow-partial", "network-seed-1")

    assert list(result["restorations"]) == ["network-seed-0"]
    own = result["partial_restorations"]["network-seed-1"]
    assert own["conditions"] == ["blur-severe", "noise-severe"]
    # 劣化影片的誤差是 10，修復後 7；另一個種子是 4。
    assert own["loss_change_from_unrestored"]["mean"] == pytest.approx(-3.0)
    assert own["minus_full_restorations"]["network-seed-0"]["mean"] == pytest.approx(3.0)


def test_two_networks_of_the_other_seed_are_compared_on_the_same_conditions(
    tmp_path: Path,
) -> None:
    severe = ("noise-severe", "blur-severe")
    runs = [
        *untreated_runs(),
        *network_runs("network-seed-0", {1: 4.0, 2: 4.0}),
        *network_runs("network-seed-1", {1: 7.0, 2: 7.0}, severe),
        *network_runs("network-no-motion-seed-1", {1: 5.0, 2: 6.0}, severe),
        *network_runs("network-seed-2", {1: 5.0, 2: 6.0}, severe[:1]),
    ]
    names = ["network-seed-1", "network-no-motion-seed-1", "network-seed-2"]

    result = compare(tmp_path, runs, "--allow-partial", *names)

    # 條件不同的 seed-2 不能拿來比。
    differences = result["partial_restorations"]["network-seed-1"]["minus_partial_restorations"]
    assert list(differences) == ["network-no-motion-seed-1"]
    assert differences["network-no-motion-seed-1"]["mean"] == pytest.approx(1.5)
