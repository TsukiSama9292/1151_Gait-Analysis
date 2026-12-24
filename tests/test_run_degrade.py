"""把來源影片變差：由指令進入點與公開的影格介面檢查外部行為。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402
from walking_video_fixtures import write_walking_video  # noqa: E402

from gait_analysis import cli  # noqa: E402
from gait_analysis.degradation import (  # noqa: E402
    FROZEN_CONDITIONS,
    DegradationConfig,
    degrade_frames,
)
from gait_analysis.image_quality import psnr_db, ssim  # noqa: E402
from gait_analysis.video import read_frames, write_lossless_video  # noqa: E402

CONDITIONS = (
    "noise-moderate",
    "noise-severe",
    "dark-moderate",
    "dark-severe",
    "blur-moderate",
    "blur-severe",
)

SSIM_GOLD = 0.82047


def flat_frames(level: int, count: int = 5) -> list[np.ndarray]:
    return [np.full((96, 128, 3), level, dtype=np.uint8) for _ in range(count)]


def light_dot(count: int = 6) -> list[np.ndarray]:
    """960 像素高的黑畫面，正中央一個亮點；模糊後亮點會變成一條線。"""

    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    frame[480, 270] = 255
    return [frame] * count


def textured_frames(count: int = 5) -> list[np.ndarray]:
    image = np.random.default_rng(1).integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
    return [image] * count


def streak(image: np.ndarray) -> tuple[float, float]:
    """亮線的長度（像素）與方向（弧度）。"""

    rows, columns = np.nonzero(image[..., 0] > 0)
    points = np.column_stack((columns, rows)).astype(float)
    centred = points - points.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    along = centred @ axis
    return float(np.ptp(along)) + 1.0, float(np.arctan2(axis[1], axis[0]) % np.pi)


def run(video: Path, condition: str, out: Path) -> dict:
    argv = ["degrade", "--video", str(video), "--condition", condition, "--out", str(out)]
    assert cli.main(argv) == 0
    return json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))


def test_six_conditions_are_frozen() -> None:
    assert tuple(FROZEN_CONDITIONS) == CONDITIONS
    frozen = {name: spec.amount for name, spec in FROZEN_CONDITIONS.items()}
    assert frozen == {
        "noise-moderate": 25.0,
        "noise-severe": 50.0,
        "dark-moderate": 0.60,
        "dark-severe": 0.85,
        "blur-moderate": 9.0,
        "blur-severe": 21.0,
    }


@pytest.mark.parametrize("condition", CONDITIONS)
def test_degraded_video_keeps_count_size_and_timestamps(tmp_path: Path, condition: str) -> None:
    times = [0.0, 0.03, 0.07, 0.10, 0.14, 0.2, 0.23, 0.27]
    video = write_walking_video(tmp_path / "walk.mp4", 100.0, times_s=times)

    payload = run(video, condition, tmp_path / "worse.mp4")

    before, after = (list(read_frames(p)) for p in (video, tmp_path / "worse.mp4"))
    assert [f.image.shape for f in after] == [f.image.shape for f in before]
    assert [f.time_s for f in after] == pytest.approx([f.time_s for f in before], abs=1e-4)
    assert payload["n_frames"] == 8
    assert payload["quality"]["psnr_db"] < 45.0
    assert payload["quality"]["ssim"] < 1.0


@pytest.mark.parametrize("kind", ["noise", "dark", "blur"])
def test_zero_strength_returns_the_original(kind: str) -> None:
    frames = textured_frames()

    result = list(degrade_frames(frames, DegradationConfig(kind=kind, amount=0.0), seed=1))

    assert all(np.array_equal(a, b) for a, b in zip(frames, result, strict=True))


@pytest.mark.parametrize("condition", CONDITIONS)
def test_same_seed_repeats_exactly(condition: str) -> None:
    spec = FROZEN_CONDITIONS[condition]
    frames = textured_frames()

    first, second = (np.stack(list(degrade_frames(frames, spec, seed=5))) for _ in range(2))

    assert first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_noise_has_the_requested_spread_and_differs_between_frames() -> None:
    spec = DegradationConfig(kind="noise", amount=25.0)

    first, second, *_ = degrade_frames(flat_frames(128), spec, seed=5)

    assert float(np.std(first)) == pytest.approx(25.0, rel=0.03)
    assert float(np.corrcoef(first.ravel(), second.ravel())[0, 1]) == pytest.approx(0.0, abs=0.03)


def test_noise_at_the_brightest_level_stays_in_range() -> None:
    noisy = next(degrade_frames(flat_frames(250), DegradationConfig("noise", 50.0), seed=5))

    # 沒有截斷時會繞回接近 0 的值。
    assert float(np.mean(noisy < 60)) < 0.001


def test_dark_keeps_the_stated_brightness_and_adds_sensor_noise() -> None:
    dark = next(degrade_frames(flat_frames(200), DegradationConfig("dark", 0.60), seed=5))

    assert float(np.mean(dark)) == pytest.approx(0.40 * 200, abs=1.5)
    assert float(np.std(dark)) > 1.0


@pytest.mark.parametrize("length_px", [9.0, 21.0])
def test_blur_length_matches_the_setting(length_px: float) -> None:
    blurred = list(degrade_frames(light_dot(), DegradationConfig("blur", length_px), seed=1))

    assert [streak(image)[0] for image in blurred] == pytest.approx([length_px] * 6, abs=2.0)


def test_blur_direction_changes_between_frames() -> None:
    blurred = degrade_frames(light_dot(), DegradationConfig("blur", 21.0), seed=1)

    directions = [streak(image)[1] for image in blurred]

    assert float(np.std(directions)) > 0.3


def test_blur_length_scales_with_the_frame_height() -> None:
    small = [frame[240:720, 135:405] for frame in light_dot()]

    blurred = next(degrade_frames(small, DegradationConfig("blur", 20.0), seed=1))

    # 畫面高度減半，同樣的晃動只佔一半像素。
    assert streak(blurred)[0] == pytest.approx(10.0, abs=2.0)


def test_blur_keeps_flat_areas_unchanged() -> None:
    blurred = next(degrade_frames(flat_frames(180), DegradationConfig("blur", 21.0), seed=1))

    assert np.all(np.abs(blurred.astype(int) - 180) <= 1)


def test_quality_measures_match_known_values() -> None:
    a = np.full((64, 64, 3), 100, dtype=np.uint8)

    # 每個像素差 10：20 × log10(255 / 10) = 28.13 dB。
    assert psnr_db(a, a + 10) == pytest.approx(28.13, abs=0.01)
    assert ssim(a, a) == pytest.approx(1.0)
    # 兩張均勻影像只剩亮度項：(2·100·110 + C1) / (100² + 110² + C1)，C1 = 6.5025。
    assert ssim(a, a + 10) == pytest.approx(22006.5025 / 22106.5025, abs=1e-4)


def test_output_never_overwrites_the_source_video(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 100.0, duration_s=0.5)
    original = video.read_bytes()

    with pytest.raises(SystemExit):
        cli.main(
            ["degrade", "--video", str(video), "--condition", "noise-severe", "--out", str(video)]
        )

    assert video.read_bytes() == original


def test_ssim_agrees_with_an_independent_implementation() -> None:
    y, x = np.mgrid[0:96, 0:96].astype(float)
    a, b = (
        np.clip(np.round(128 + size * np.sin(x / 5 + shift) + 40 * np.cos(y / 7)), 0, 255)
        for size, shift in ((60, 0.0), (30, 0.4))
    )

    # scikit-image（高斯窗、標準差 1.5）算出 SSIM_GOLD；它不含邊界，因此容許小差距。
    assert ssim(a.astype(np.uint8), b.astype(np.uint8)) == pytest.approx(SSIM_GOLD, abs=0.004)


def test_dark_noise_follows_the_reduced_light() -> None:
    first, second, *_ = degrade_frames(flat_frames(200), DegradationConfig("dark", 0.60), seed=5)

    # 線性光 0.0781、雜訊標準差 0.00633，換回顯示值約 2.96。
    assert float(np.std(first)) == pytest.approx(2.96, abs=0.15)
    assert float(np.corrcoef(first.ravel(), second.ravel())[0, 1]) == pytest.approx(0.0, abs=0.03)


def test_dark_black_areas_still_show_read_noise() -> None:
    dark = next(degrade_frames(flat_frames(0), DegradationConfig("dark", 0.85), seed=5))

    # 截斷常態分布的手算期望值：255 × E[max(0, n)^(1/2.2)] = 4.59。
    assert float(np.mean(dark)) == pytest.approx(4.59, abs=0.2)


def test_blur_averages_light_not_display_values_and_stays_centred() -> None:
    blurred = next(degrade_frames(light_dot(), DegradationConfig("blur", 9.0), seed=1))[..., 0]
    rows, columns = np.nonzero(blurred)

    # 亮點約分給 9 個像素：線性光平均後顯示值約 94，直接平均顯示值只有 28。
    assert int(blurred.max()) > 60
    assert (rows.mean(), columns.mean()) == pytest.approx((480.0, 270.0), abs=0.5)


def test_written_video_is_lossless(tmp_path: Path) -> None:
    images = [np.random.default_rng(i).integers(0, 256, (64, 48, 3), np.uint8) for i in range(4)]

    times = [0.0, 0.1, 0.25, 0.3]
    write_lossless_video(tmp_path / "exact.mp4", zip(times, images, strict=True))

    restored = [frame.image for frame in read_frames(tmp_path / "exact.mp4")]
    assert all(np.array_equal(a, b) for a, b in zip(images, restored, strict=True))


def test_noise_depends_on_seed_clip_and_condition(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.3)
    twin = tmp_path / "b.mp4"
    twin.write_bytes(video.read_bytes())

    def pixels(source: Path, *extra: str) -> np.ndarray:
        out = tmp_path / "worse.mp4"
        argv = ["degrade", "--video", str(source), "--condition", "noise-moderate"]
        assert cli.main([*argv, "--out", str(out), *extra]) == 0
        return next(read_frames(out)).image

    first = pixels(video)
    assert np.array_equal(first, pixels(video))
    assert not np.array_equal(first, pixels(twin))
    assert not np.array_equal(first, pixels(video, "--seed", "7"))


def test_tall_video_is_reduced_to_the_working_height_before_degrading(tmp_path: Path) -> None:
    image = np.full((1200, 300, 3), 128, dtype=np.uint8)
    write_lossless_video(tmp_path / "tall.mp4", [(0.0, image), (0.1, image)])

    run(tmp_path / "tall.mp4", "noise-moderate", tmp_path / "worse.mp4")

    worse = next(read_frames(tmp_path / "worse.mp4")).image
    assert worse.shape == (960, 240, 3)
    assert float(np.std(worse)) == pytest.approx(25.0, rel=0.03)


def test_time_range_keeps_the_source_time_mapping(tmp_path: Path) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 100.0, times_s=[0, 0.1, 0.2, 0.3, 0.4])
    out = tmp_path / "part.mp4"
    argv = ["degrade", "--video", str(video), "--condition", "dark-severe", "--out", str(out)]

    assert cli.main([*argv, "--start-s", "0.1", "--end-s", "0.35"]) == 0

    payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert payload["source_start_s"] == pytest.approx(0.1, abs=1e-3)
    assert [f.time_s for f in read_frames(out)] == pytest.approx([0.0, 0.1, 0.2], abs=1e-3)
    assert manifest["notes"]["frames"] == {"source_expected": 5, "written": 3}
    assert len(manifest["outputs"]) == 2


def test_unchanged_black_frames_are_reported_not_a_crash(tmp_path: Path) -> None:
    black = np.zeros((96, 64, 3), dtype=np.uint8)
    write_lossless_video(tmp_path / "black.mp4", [(0.0, black), (0.1, black)])

    payload = run(tmp_path / "black.mp4", "blur-severe", tmp_path / "worse.mp4")

    assert payload["quality"]["psnr_db"] is None
    assert payload["quality"]["n_unchanged_frames"] == 2


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        (["--start-s", "99"], 1),
        (["--start-s", "-1"], 2),
        (["--start-s", "0.2", "--end-s", "0.1"], 2),
        (["--height", "0"], 2),
    ],
)
def test_unusable_request_leaves_no_output(
    tmp_path: Path, extra: list[str], code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    video = write_walking_video(tmp_path / "walk.mp4", 100.0, duration_s=0.3)
    out = tmp_path / "new" / "worse.mp4"
    argv = ["degrade", "--video", str(video), "--condition", "dark-severe", "--out", str(out)]

    try:
        result = cli.main([*argv, *extra])
    except SystemExit as exc:
        result = exc.code

    assert result == code
    assert not list(tmp_path.glob("new/*"))
    if code == 1:
        assert "[decode] no_frames_in_range: walk.mp4" in capsys.readouterr().err
