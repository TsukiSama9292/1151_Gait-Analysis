"""從來源影片到光流步頻：由指令進入點檢查外部行為。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

from walking_video_fixtures import (  # noqa: E402
    HEIGHT_PX,
    WIDTH_PX,
    write_bouncing_video,
    write_empty_scene_video,
    write_gliding_video,
    write_partly_visible_video,
    write_resolution_change_video,
    write_sideways_walking_video,
    write_standing_video,
    write_two_walkers_video,
    write_walking_video,
)

from gait_analysis import cli  # noqa: E402

TOLERANCE_STEPS_MIN = 5.0


def run(video: Path, out: Path, *extra: str) -> tuple[int, dict]:
    code = cli.main(["flow-cadence", "--video", str(video), "--out", str(out), *extra])
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_command_measures_known_cadence_from_a_walking_video(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 108.0)

    code, payload = run(video, tmp_path / "flow.json")

    assert code == 0
    assert payload["result"]["status"] == "ok"
    assert payload["result"]["cadence_steps_min"] == pytest.approx(108.0, abs=TOLERANCE_STEPS_MIN)


@pytest.mark.parametrize("fps", [25.0, 30.0])
@pytest.mark.parametrize("cadence", [72.0, 96.0, 126.0])
def test_known_cadences_at_both_frame_rates(tmp_path: Path, cadence: float, fps: float) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", cadence, fps=fps)

    _, payload = run(video, tmp_path / "flow.json")

    assert payload["result"]["cadence_steps_min"] == pytest.approx(cadence, abs=TOLERANCE_STEPS_MIN)


def test_walking_away_from_the_camera_is_measured(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "away.mp4", 100.0, approaching=False)

    _, payload = run(video, tmp_path / "flow.json")

    assert payload["result"]["cadence_steps_min"] == pytest.approx(100.0, abs=TOLERANCE_STEPS_MIN)


def test_uses_real_timestamps_when_frame_spacing_changes(tmp_path: Path) -> None:
    # 前 4 秒 30 fps、後 4 秒 15 fps；若假設間隔固定，後半段的步頻會變成兩倍。
    times = [i / 30 for i in range(120)] + [4 + i / 15 for i in range(60)]
    video = write_walking_video(tmp_path / "uneven.mp4", 100.0, times_s=times)

    _, payload = run(video, tmp_path / "flow.json")

    assert payload["result"]["cadence_steps_min"] == pytest.approx(100.0, abs=TOLERANCE_STEPS_MIN)


@pytest.mark.parametrize(
    ("writer", "stage", "reason"),
    [
        (write_standing_video, "flow", "no_moving_person"),
        (write_empty_scene_video, "flow", "no_moving_person"),
        (write_gliding_video, "flow", "no_periodicity"),
        (write_bouncing_video, "flow", "no_periodicity"),
        (
            lambda path: write_partly_visible_video(path, visible_until_s=4.5),
            "flow",
            "no_moving_person",
        ),
        (lambda path: write_walking_video(path, 44.0), "flow", "cadence_at_search_limit"),
        (lambda path: write_walking_video(path, 100.0, duration_s=2.0), "decode", "too_short"),
        (lambda path: write_walking_video(path, 100.0, fps=6.0), "decode", "frame_rate_too_low"),
    ],
)
def test_unusable_video_is_rejected_with_stage_and_reason(
    tmp_path: Path, writer, stage: str, reason: str
) -> None:
    code, payload = run(writer(tmp_path / "bad.mp4"), tmp_path / "flow.json")

    assert code == 1
    assert payload["result"]["status"] == "rejected"
    assert payload["result"]["cadence_steps_min"] is None
    assert payload["result"]["rejected_stage"] == stage
    assert payload["result"]["reason"] == reason


def test_unreadable_file_is_rejected_at_decode(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    code, payload = run(broken, tmp_path / "flow.json")

    assert code == 1
    assert payload["result"]["rejected_stage"] == "decode"
    assert payload["result"]["reason"] == "unreadable_video"


def test_frame_counts_are_kept_when_decode_rejects(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "short.mp4", 100.0, duration_s=2.0)

    _, payload = run(video, tmp_path / "flow.json")

    assert payload["result"]["n_expected_frames"] == 60
    assert payload["result"]["n_decoded_frames"] == 60


def test_changing_frame_size_is_rejected_not_a_crash(tmp_path: Path) -> None:
    code, payload = run(write_resolution_change_video(tmp_path / "mixed.ts"), tmp_path / "o.json")

    assert code == 1
    assert payload["result"]["reason"] == "frame_size_changed"


def test_person_leaving_early_is_flagged_and_counted(tmp_path: Path) -> None:
    video = write_partly_visible_video(tmp_path / "leaves.mp4", visible_until_s=6.0)

    _, payload = run(video, tmp_path / "flow.json", "--view", "frontal")

    assert payload["result"]["cadence_steps_min"] == pytest.approx(100.0, abs=TOLERANCE_STEPS_MIN)
    assert payload["result"]["n_person_frames"] == pytest.approx(180, abs=5)
    assert payload["result"]["flags"] == ["person_partly_missing"]


def test_two_walkers_are_flagged_as_ambiguous(tmp_path: Path) -> None:
    _, payload = run(write_two_walkers_video(tmp_path / "two.mp4"), tmp_path / "flow.json")

    assert "multiple_moving_regions" in payload["result"]["flags"]


def test_missing_stretch_of_video_is_flagged(tmp_path: Path) -> None:
    times = [i / 30 for i in range(240) if not 90 <= i < 120]
    video = write_walking_video(tmp_path / "gap.mp4", 100.0, times_s=times)

    _, payload = run(video, tmp_path / "flow.json", "--view", "frontal")

    assert payload["result"]["flags"] == ["timestamp_gap"]
    assert payload["result"]["max_gap_s"] == pytest.approx(31 / 30, abs=0.01)


@pytest.mark.parametrize(
    ("view", "flags"),
    [
        ("frontal", []),
        ("unknown", ["view_unknown"]),
        ("sagittal", ["view_outside_validated_scope"]),
    ],
)
def test_view_outside_the_validated_scope_is_flagged(
    tmp_path: Path, view: str, flags: list[str]
) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 100.0)

    _, payload = run(video, tmp_path / "flow.json", "--view", view)

    assert payload["result"]["flags"] == flags


@pytest.mark.parametrize("out_name", ["walk.manifest.json", "walk.json"])
def test_output_never_overwrites_the_source_video(tmp_path: Path, out_name: str) -> None:
    # 第二個例子：結果檔不同名，但執行清單會落在來源影片上。
    video = tmp_path / "walk.manifest.json"
    video.write_bytes(b"raw recording")

    with pytest.raises(SystemExit) as excinfo:
        run(video, tmp_path / out_name)

    assert excinfo.value.code == 2
    assert video.read_bytes() == b"raw recording"


def test_manifest_records_frames_versions_and_input_hash(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 108.0, fps=25.0, duration_s=8.0)

    _, payload = run(video, tmp_path / "flow.json")

    manifest = json.loads((tmp_path / "flow.manifest.json").read_text(encoding="utf-8"))
    assert manifest["notes"]["frames"] == {"expected": 200, "decoded": 200, "flow_pairs": 199}
    assert manifest["run_id"] == payload["run_id"]
    assert manifest["inputs"][0]["sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert manifest["packages"]["opencv-python-headless"] != "not-installed"
    assert manifest["outputs"][0]["bytes"] > 0


def test_repeated_runs_give_the_same_result(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 108.0)

    _, first = run(video, tmp_path / "a.json")
    _, second = run(video, tmp_path / "b.json")

    assert first["result"] == second["result"]


def test_phone_video_with_a_rotation_tag_is_read_upright(tmp_path: Path) -> None:
    video = write_sideways_walking_video(tmp_path / "phone.mp4", 108.0)

    code, payload = run(video, tmp_path / "result.json")

    result = payload["result"]
    assert code == 0
    assert result["cadence_steps_min"] == pytest.approx(108.0, abs=2.0)
    assert (result["source_width_px"], result["source_height_px"]) == (WIDTH_PX, HEIGHT_PX)
