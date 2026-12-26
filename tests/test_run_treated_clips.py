"""劣化後的走路影片：以替身姿態模型檢查影格範圍、劣化是否一致、光流與影像品質。"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402
from walking_video_fixtures import HEIGHT_PX, WIDTH_PX, write_walking_video  # noqa: E402

from gait_analysis import cli, pose_models  # noqa: E402
from gait_analysis.conditions import DEGRADATION_KINDS, DEGRADED_CONDITIONS  # noqa: E402
from gait_analysis.degradation import FROZEN_CONDITIONS  # noqa: E402
from gait_analysis.flow_cadence import settings_grid  # noqa: E402
from gait_analysis.restoration import CANDIDATES  # noqa: E402
from gait_analysis.video_poses import (  # noqa: E402
    COCO_KEYPOINTS,
    VideoPoses,
    load_video_poses,
    save_video_poses,
)

SETTING = "leg0.55-per0.25"
FPS = 30.0


def skeleton(time_s: float) -> np.ndarray:
    """往下走的人，左右腳踝輪流抬起，100 步/分；座標是影格像素。"""

    points = np.zeros((17, 2))
    levels = {"Shoulder": 120.0, "Hip": 240.0, "Knee": 300.0, "Ankle": 360.0}
    phase = 2 * np.pi * 100.0 / 120.0 * time_s
    for index, name in enumerate(COCO_KEYPOINTS):
        side, joint = (-1.0 if name[0] == "L" else 1.0), name[1:]
        lift = 10.0 * side * np.sin(phase) if joint == "Ankle" else 0.0
        points[index] = (WIDTH_PX / 2 + 15.0 * side, levels.get(joint, 100.0) + lift)
    return points + (0.0, 30.0 * time_s)


class StandInModels:
    """依序回報走路的人，並記下看到的影格。"""

    seen: dict[str, list[str]] = {}
    loads = 0
    packages = {"stand-in": "1.0"}

    def __init__(self, config, weights_dir) -> None:
        type(self).loads += 1
        self._own = type(self).seen.setdefault(config.key, [])
        self._own.clear()

    def people(self, image):
        points = skeleton(len(self._own) / FPS)
        self._own.append(hashlib.sha256(image.tobytes()).hexdigest())
        return points[None], np.full((1, 17), 0.9)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class StandInConfig:
    key: str
    frame_height_px: int = 960
    min_fps: float = 10.0


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    StandInModels.seen, StandInModels.loads = {}, 0
    for key, model in list(pose_models.POSE_MODELS.items()):
        stand_in = replace(
            model, load=StandInModels, config=StandInConfig(key), keypoint_names=COCO_KEYPOINTS
        )
        monkeypatch.setitem(pose_models.POSE_MODELS, key, stand_in)
    monkeypatch.setattr(pose_models.PoseModel, "record", lambda self: {"name": self.name})
    monkeypatch.setattr(pose_models, "pose_model", lambda key, device: pose_models.POSE_MODELS[key])


def walking_poses(path: Path, n_frames: int) -> None:
    """原始影片的姿態檔。"""

    times = np.arange(n_frames) / FPS
    path.parent.mkdir(parents=True)
    save_video_poses(
        path,
        VideoPoses(
            model="RTMPose",
            keypoint_names=COCO_KEYPOINTS,
            frame_time_s=times,
            frame_width_px=WIDTH_PX,
            frame_height_px=HEIGHT_PX,
            source_height_px=HEIGHT_PX,
            person_frame=np.arange(n_frames),
            keypoints_px=np.stack([skeleton(t) for t in times]),
            confidence=np.ones((n_frames, 17)),
        ),
    )


def run(tmp_path: Path, condition: str, *extra: str, end_s: float = 7.0) -> dict:
    if not (tmp_path / "videos").exists():
        (tmp_path / "videos").mkdir()
        write_walking_video(tmp_path / "videos" / "walk.mp4", 100.0, duration_s=8.0)
        walking_poses(tmp_path / "poses" / "walk.npz", 240)
        clip = {
            "clip_key": "OAW01|top|front|1",
            "video": "walk",
            "aligned": True,
            "in_report_analysis": True,
            "start_s": 1.0,
            "end_s": end_s,
            "clock": {"video_s": [0.0, 1.0], "real_s": [0.0, 1.0]},
        }
        unused = clip | {"clip_key": "OAW01|top|back|1", "in_report_analysis": False}
        lost = clip | {"clip_key": "OAW01|top|back|2", "aligned": False, "start_s": None}
        (tmp_path / "alignment.json").write_text(
            json.dumps({"run_id": "align", "clips": [clip, unused, lost]})
        )
        frozen = {
            "name": f"dis:{SETTING}",
            "method": "dis",
            "setting": SETTING,
            "method_settings": {"preset": "medium"},
            "config": asdict(settings_grid()[SETTING]),
        }
        (tmp_path / "flow.json").write_text(
            json.dumps({"alignment_run_id": "align", "frozen_choice": frozen})
        )
    out = tmp_path / condition
    argv = ["treated-clips", "--condition", condition, "--out-dir", str(out)]
    argv += ["--alignment", str(tmp_path / "alignment.json")]
    argv += ["--videos-dir", str(tmp_path / "videos")]
    argv += ["--clean-poses-dir", str(tmp_path / "poses")]
    argv += ["--flow-choice", str(tmp_path / "flow.json")]
    assert cli.main([*argv, *extra]) == 0
    return json.loads((out / "treated.json").read_text(encoding="utf-8"))


def test_clean_condition_measures_only_the_walk_and_keeps_video_time(tmp_path: Path) -> None:
    result = run(tmp_path, "clean")

    (clip,) = result["clips"]
    poses = load_video_poses(tmp_path / "clean" / "vitpose" / "walk.npz")
    # 第 1 到 7 秒、兩端都含：181 格。
    assert clip["n_frames"] == poses.n_frames == 181
    assert clip["flow"]["n_expected_frames"] == 181
    assert clip["flow"]["flags"] == []
    assert poses.frame_time_s[[0, -1]] == pytest.approx([1.0, 7.0], abs=1e-3)
    assert result["not_aligned"] == ["OAW01|top|back|2"]
    assert clip["flow"]["cadence_steps_min"] == pytest.approx(100.0, abs=3.0)
    assert set(clip["pose"]) == {"rtmpose", "vitpose", "yolov8", "yolo26"}
    assert clip["pose"]["yolo26"]["cadence_steps_min"] == pytest.approx(100.0, abs=2.0)
    assert clip["quality"]["full_frame"]["psnr_db"] is None
    assert clip["quality"]["legs"]["ssim"] == pytest.approx(1.0)
    # 181 格每 10 格取 1 格：第 0、10、…、180 格。
    assert clip["quality"]["legs"]["n_frames"] == 19


def test_frame_just_after_the_walk_is_not_measured(tmp_path: Path) -> None:
    # 對時結果的時間只留到毫秒；7.0 秒那格在結束之後 0.4 毫秒，其他流程都不讀它。
    (clip,) = run(tmp_path, "clean", end_s=6.9996)["clips"]

    assert (clip["n_frames"], clip["flow"]["n_expected_frames"]) == (180, 180)
    assert clip["quality"]["legs"]["n_frames"] == 18


def test_every_model_sees_the_same_noise_which_never_changes(tmp_path: Path) -> None:
    run(tmp_path, "clean")
    clean = [*StandInModels.seen["vitpose"]]
    result = run(tmp_path, "noise-moderate")
    noisy = [*StandInModels.seen["vitpose"]]

    assert all(seen == noisy for seen in StandInModels.seen.values())
    assert not set(noisy) & set(clean)
    shutil.rmtree(tmp_path / "noise-moderate")
    run(tmp_path, "noise-moderate")
    assert StandInModels.seen["vitpose"] == noisy
    # 標準差 25 的雜訊：20 log10(255 / 25) = 20.2 dB；截到 0–255 會讓數值略高。
    quality = result["clips"][0]["quality"]
    assert quality["full_frame"]["psnr_db"] == pytest.approx(20.4, abs=0.4)
    assert quality["legs"]["psnr_db"] == pytest.approx(20.4, abs=1.2)


def test_rerun_continues_from_finished_videos_unless_they_changed(tmp_path: Path) -> None:
    first = run(tmp_path, "blur-moderate")
    loads = StandInModels.loads

    again = run(tmp_path, "blur-moderate")
    assert StandInModels.loads == loads
    assert again["clips"] == first["clips"]

    (tmp_path / "blur-moderate" / "yolov8" / "walk.npz").write_bytes(b"damaged")
    assert run(tmp_path, "blur-moderate")["clips"] == first["clips"]
    assert StandInModels.loads > loads


def test_unreadable_video_rejects_its_walks_instead_of_stopping(tmp_path: Path) -> None:
    run(tmp_path, "clean")
    video = tmp_path / "videos" / "walk.mp4"
    video.write_bytes(video.read_bytes()[:2000])

    (clip,) = run(tmp_path, "dark-severe")["clips"]

    assert clip["flow"]["status"] == "rejected"
    assert clip["pose"]["rtmpose"]["cadence_steps_min"] is None
    assert "unreadable_video" in clip["pose"]["rtmpose"]["reason"]


def choice(tmp_path: Path) -> str:
    configs = {
        "noise": {"method": "median", "strength": 5},
        "blur": {"method": "wiener", "strength": 0.01},
    }
    chosen = {"run_id": "choice", "git_dirty": False}
    chosen["chosen"] = {k: {"config": c} for k, c in configs.items()}
    path = tmp_path / "restoration.json"
    path.write_text(json.dumps(chosen))
    return str(path)


def test_restoration_starts_from_the_same_degraded_frames(tmp_path: Path) -> None:
    noisy = run(tmp_path, "noise-moderate")["clips"][0]
    shutil.move(tmp_path / "noise-moderate", tmp_path / "noisy")

    result = run(tmp_path, "noise-moderate", "--restoration-choice", choice(tmp_path))

    (restored,) = result["clips"]
    assert (result["restoration"], result["restored_as"]) == ("classical", "noise")
    assert restored["n_frames"] == noisy["n_frames"]
    assert restored["flow"]["duration_s"] == noisy["flow"]["duration_s"]
    gain = [c["quality"]["full_frame"]["psnr_db"] for c in (noisy, restored)]
    assert gain[1] > gain[0] + 3.0
    assert result["restoration_source"] == "choice"
    assert (noisy["n_frames_not_restored"], restored["n_frames_not_restored"]) == (None, 0)


def test_restoring_clean_video_needs_a_named_method(tmp_path: Path) -> None:
    run(tmp_path, "clean")
    with pytest.raises(SystemExit):
        run(tmp_path, "clean", "--restoration-choice", choice(tmp_path))
    with pytest.raises(SystemExit):
        run(
            tmp_path,
            "dark-severe",
            *("--restoration-choice", choice(tmp_path), "--restore-as", "blur"),
        )

    result = run(
        tmp_path, "clean", "--restoration-choice", choice(tmp_path), "--restore-as", "noise"
    )

    # 中值濾波會改變乾淨影格，所以 PSNR 有限。
    assert result["clips"][0]["quality"]["full_frame"]["psnr_db"] < 60.0


def trained_network(folder: Path, *, motion_weight: float, dirty: bool = False) -> str:
    """只把畫面調亮 1.25 倍的網路，附上訓練紀錄。"""

    torch = pytest.importorskip("torch", reason="需要光流套件：uv run --group flow pytest")
    from gait_analysis.restoration_net import NetworkConfig, RestorationNet, save_network

    config = NetworkConfig(width=4)
    network = RestorationNet(config)
    with torch.no_grad():
        network.gain[-1].bias.fill_(float(np.log(1.25)))
    folder.mkdir()
    save_network(folder / "network.pt", network, config)
    digest = hashlib.sha256((folder / "network.pt").read_bytes()).hexdigest()
    record = {
        "run_id": folder.name,
        "git_dirty": dirty,
        "finished_at_utc": "done",
        "config": {
            "training": {
                "motion_weight": motion_weight,
                "seed": 1,
                "steps": 30000,
                "samples": {"crop_px": 192, "seed": 1},
            },
            "videos": {"000": "hash"},
            "device": "cpu",
        },
        "git_commit": "trained-with",
        "packages": {},
        "outputs": [{"path": f"{folder.name}/network.pt", "sha256": digest}],
    }
    (folder / "training.manifest.json").write_text(json.dumps(record))
    return str(folder)


def test_network_restores_every_frame_before_all_models(tmp_path: Path) -> None:
    folder = trained_network(tmp_path / "trained", motion_weight=0.003)
    cpu = ("--device", "cpu")
    degraded = run(tmp_path, "noise-moderate", *cpu)
    before = [*StandInModels.seen["vitpose"]]
    shutil.move(tmp_path / "noise-moderate", tmp_path / "noisy")

    result = run(tmp_path, "noise-moderate", "--network", folder, *cpu)

    assert result["restoration"] == "network-seed-1"
    assert result["restoration_source"] == "trained"
    assert result["measurement"] == degraded["measurement"]
    (clip,) = result["clips"]
    assert (clip["n_frames"], clip["n_frames_not_restored"]) == (181, 0)
    assert not set(StandInModels.seen["vitpose"]) & set(before)
    assert all(seen == StandInModels.seen["vitpose"] for seen in StandInModels.seen.values())


def test_version_without_motion_goal_has_its_own_name(tmp_path: Path) -> None:
    folder = trained_network(tmp_path / "trained", motion_weight=0.0)

    result = run(tmp_path, "clean", "--network", folder, "--device", "cpu")

    assert result["restoration"] == "network-no-motion-seed-1"
    # 只差動作目標與種子的網路，其他設定的雜湊必須相同才能比較。
    folder = trained_network(tmp_path / "full", motion_weight=0.003)
    shutil.rmtree(tmp_path / "clean")
    full = run(tmp_path, "clean", "--network", folder, "--device", "cpu")
    settings = [own["restoration_config"] for own in (result, full)]
    assert settings[0]["other_settings_sha256"] == settings[1]["other_settings_sha256"]
    assert [own["motion_weight"] for own in settings] == [0.0, 0.003]


def test_networks_from_uncommitted_code_or_with_other_methods_are_refused(tmp_path: Path) -> None:
    cpu = ("--device", "cpu")
    dirty = trained_network(tmp_path / "dirty", motion_weight=0.0, dirty=True)
    with pytest.raises(SystemExit):
        run(tmp_path, "clean", "--network", dirty, *cpu)
    fine = trained_network(tmp_path / "fine", motion_weight=0.0)
    with pytest.raises(SystemExit):
        run(
            tmp_path,
            "blur-severe",
            "--network",
            fine,
            "--restoration-choice",
            choice(tmp_path),
            *cpu,
        )
    (tmp_path / "fine" / "network.pt").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        run(tmp_path, "clean", "--network", fine, *cpu)
    (tmp_path / "fine" / "training.manifest.json").write_text("not json")
    with pytest.raises(SystemExit):
        run(tmp_path, "clean", "--network", fine, *cpu)


def test_condition_names_match_the_frozen_settings() -> None:
    assert tuple(FROZEN_CONDITIONS) == DEGRADED_CONDITIONS
    assert tuple(CANDIDATES) == DEGRADATION_KINDS
