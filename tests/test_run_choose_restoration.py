"""傳統修復：由指令進入點檢查選擇規則，並檢查每種方法真的改善影像。"""

from __future__ import annotations

import json
import zipfile

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gait_analysis import cli  # noqa: E402
from gait_analysis.degradation import (  # noqa: E402
    DegradationConfig,
    degrade_frames,
    line_kernel,
)
from gait_analysis.restoration import (  # noqa: E402
    RestorationConfig,
    estimate_blur,
    restore_frames,
)
from gait_analysis.restoration_choice import QualityScore, choose_by_rank  # noqa: E402


def scene(seed: int) -> np.ndarray:
    """有大小不同色塊與細線的畫面，亮度範圍接近一般照片。"""

    rng = np.random.default_rng(seed)
    image = np.full((360, 480, 3), 120, np.uint8)
    for _ in range(140):
        x, y = rng.integers(0, 480), rng.integers(0, 360)
        w, h = rng.integers(6, 90, size=2)
        colour = tuple(int(v) for v in rng.integers(20, 235, size=3))
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), colour, -1)
    return image


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> dict:
    folder = tmp_path_factory.mktemp("reds")
    with zipfile.ZipFile(folder / "val.zip", "w") as bundle:
        for index in range(4):
            encoded = cv2.imencode(".png", scene(index))[1].tobytes()
            bundle.writestr(f"val/val_sharp/{index // 2:03d}/{index % 2:08d}.png", encoded)
    out = folder / "choice.json"
    argv = ["choose-restoration", "--reds-zip", str(folder / "val.zip"), "--out", str(out)]
    assert cli.main([*argv, "--frame-step", "1", "--workers", "2"]) == 0
    assert (folder / "choice.manifest.json").is_file()
    return json.loads(out.read_text(encoding="utf-8"))


def test_every_chosen_method_improves_its_degradation(result: dict) -> None:
    assert result["n_videos"] == 2
    for condition in ("noise-severe", "dark-moderate", "dark-severe", "blur-severe"):
        own = result["quality"][condition]
        best = result["chosen"][condition.split("-")[0]]["name"]
        assert own[best]["psnr_db"] > own["none"]["psnr_db"] + 1.0


def test_clean_video_passes_the_blur_method_untouched(result: dict) -> None:
    # 看不出模糊就不處理，所以和原圖完全相同，沒有有限的 PSNR；中值濾波則會改變清晰影格。
    untouched = result["quality"]["clean"]["wiener-0.01"]
    assert (untouched["psnr_db"], untouched["n_unchanged_frames"]) == (None, 4)
    assert result["quality"]["clean"]["median-5"]["psnr_db"] < 40.0


def test_multiplying_undoes_underexposure_better_than_a_power_curve(result: dict) -> None:
    # 曝光不足是顯示值乘上一個比例，所以還原也應該是乘法。
    ranking = result["chosen"]["dark"]["ranking"]
    best = {
        method: max(own["psnr_db"] for name, own in ranking.items() if name.startswith(method))
        for method in ("gain", "gamma")
    }
    assert best["gain"] > best["gamma"] + 2.0


@pytest.mark.parametrize(("length_px", "angle_deg"), [(9.0, 30.0), (14.0, 0.0), (21.0, 117.0)])
def test_blur_length_and_direction_are_found_from_the_frame(
    length_px: float, angle_deg: float
) -> None:
    kernel = line_kernel(length_px, np.deg2rad(angle_deg))
    blurred = cv2.filter2D(scene(0), -1, kernel, borderType=cv2.BORDER_REPLICATE)

    # 顯示值直接模糊，所以線性光轉換設為 1。
    config = RestorationConfig("wiener", 0.01, display_gamma=1.0)
    found = estimate_blur(blurred, config)

    turn = abs(np.rad2deg(found.angle_rad) - angle_deg)
    assert found.length_px == pytest.approx(length_px, abs=1.0)
    assert min(turn, 180.0 - turn) <= 6.0


def test_a_few_unclear_frames_do_not_stop_the_blur_method() -> None:
    config = RestorationConfig("wiener", 0.01)
    degradation = DegradationConfig("blur", 21.0, blur_reference_height_px=360)
    blurred = list(degrade_frames([scene(index) for index in range(5)], degradation, seed=0))
    flat = np.full_like(blurred[0], 120)

    restored = list(restore_frames([flat, *blurred], config))

    assert all(not np.array_equal(a, b) for a, b in zip(blurred, restored[1:], strict=True))


@pytest.mark.parametrize(
    "settings", [("gamma", 1.0), ("gain", 1.0), ("median", 4), ("nlm", 0.0), ("sharpen", 1.0)]
)
def test_impossible_settings_are_refused(settings: tuple) -> None:
    with pytest.raises(ValueError):
        RestorationConfig(*settings)


def test_the_choice_adds_both_ranks_and_breaks_ties_by_psnr() -> None:
    scores = {
        "bright": QualityScore(20.0, 0.50),
        "even": QualityScore(19.0, 0.70),
        "sharp": QualityScore(15.0, 0.80),
        "poor": QualityScore(14.0, 0.40),
    }
    # 名次和：bright 1 + 3、even 2 + 2、sharp 3 + 1 都是 4；PSNR 最高的是 bright。
    assert choose_by_rank(scores) == "bright"
    assert choose_by_rank(scores | {"best": QualityScore(19.5, 0.90)}) == "best"
