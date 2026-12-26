"""自有網路：由指令進入點檢查訓練、接續、公平比較與評估。"""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
torch = pytest.importorskip("torch", reason="需要光流套件：uv run --group flow pytest")

import cv2  # noqa: E402

from gait_analysis import cli, restoration_training  # noqa: E402
from gait_analysis.errors import StageError  # noqa: E402
from gait_analysis.manifest import sha256_file  # noqa: E402
from gait_analysis.reds import RedsVideos  # noqa: E402
from gait_analysis.restoration_data import (  # noqa: E402
    SAMPLE_KINDS,
    RestorationSamples,
    SampleConfig,
)
from gait_analysis.restoration_net import (  # noqa: E402
    NetworkConfig,
    RestorationNet,
    load_network,
    restore_with_network,
    save_network,
)
from gait_analysis.restoration_training import Training, TrainingConfig  # noqa: E402

STEPS = 4


@pytest.fixture(scope="module")
def reds(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """三支影片，每支 14 格；背景每格往右移 2 像素。"""

    path = tmp_path_factory.mktemp("reds") / "reds.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        for video in range(3):
            noise = np.random.default_rng(video).integers(0, 256, (150, 230, 3)).astype(np.float32)
            smooth = cv2.GaussianBlur(noise, (0, 0), 2.0)
            scene = cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            for frame in range(14):
                image = scene[:, 30 - 2 * frame : 230 - 2 * frame]
                encoded = cv2.imencode(".png", image)[1].tobytes()
                bundle.writestr(f"train/train_sharp/{video:03d}/{frame:08d}.png", encoded)
    return path


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """已提交、沒有修改的專案；評估拒絕來自未提交程式碼的網路。"""

    root = tmp_path_factory.mktemp("repo")
    (root / "uv.lock").write_text("lock\n", encoding="utf-8")
    commit(root, "first")
    return root


def commit(root: Path, message: str) -> None:
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
    for arguments in (
        ["init", "-q"],
        ["add", "."],
        [*identity, "commit", "-q", "--allow-empty", "-m", message],
    ):
        subprocess.run(["git", *arguments], cwd=root, check=True)


@pytest.fixture(autouse=True)
def fake_motion(monkeypatch: pytest.MonkeyPatch) -> None:
    """代替 RAFT：以兩格的差當成「移動量」，可微分又不必下載權重。"""

    def load(weights_dir: Path, *, device: str, updates: int):
        return lambda first, second: (second - first)[:, :2] * 10.0

    monkeypatch.setattr(restoration_training, "load_motion_estimator", load)


def train(reds: Path, repo: Path, out: Path, *extra: str, weight: float = 0.1) -> Path:
    argv = ["train-restoration", "--reds-zip", str(reds), "--steps", str(STEPS)]
    argv += ["--motion-weight", str(weight), "--out-dir", str(out), "--device", "cpu"]
    argv += ["--crop-px", "64", "--workers", "0", "--save-every", "2", "--videos", "000", "001"]
    argv += ["--repo-root", str(repo)]
    assert cli.main([*argv, *extra]) == 0
    return out


def weights(folder: Path) -> dict:
    return torch.load(folder / "network.pt", weights_only=True)["weights"]


def test_training_resumed_halfway_gives_the_same_network(
    reds: Path, repo: Path, tmp_path: Path
) -> None:
    whole = train(reds, repo, tmp_path / "whole")
    train(reds, repo, tmp_path / "halves", "--stop-after", "2")
    assert not (tmp_path / "halves" / "network.pt").exists()
    halves = train(reds, repo, tmp_path / "halves")

    first, second = weights(whole), weights(halves)
    assert all(torch.equal(first[name], second[name]) for name in first)
    log = json.loads((halves / "training.json").read_text(encoding="utf-8"))["log"]
    assert [row["step"] for row in log] == [2, 4]
    assert all(row["motion_loss_px"] is not None for row in log)
    assert all(row["image_loss_by_kind"] and row["gradient_norm"] > 0.0 for row in log)


def test_changed_settings_cannot_continue_a_checkpoint(
    reds: Path, repo: Path, tmp_path: Path
) -> None:
    train(reds, repo, tmp_path / "run", "--stop-after", "2")
    with pytest.raises(SystemExit):
        train(reds, repo, tmp_path / "run", "--seed", "1")
    commit(repo, "another version of the code")
    with pytest.raises(SystemExit):
        train(reds, repo, tmp_path / "run")
    (tmp_path / "run" / "checkpoint.pt").write_bytes(b"damaged")
    with pytest.raises(SystemExit):
        train(reds, repo, tmp_path / "run")


def test_a_finished_training_is_never_rewritten(reds: Path, repo: Path, tmp_path: Path) -> None:
    out = train(reds, repo, tmp_path / "run")
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    commit(repo, "another version of the code")
    train(reds, repo, out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_one_small_batch_can_be_learned(reds: Path) -> None:
    config = TrainingConfig(
        steps=300,
        motion_weight=0.0,
        warmup_steps=5,
        learning_rate=2e-3,
        network=NetworkConfig(width=8),
        samples=SampleConfig(crop_px=64, clean_frac=0.0),
    )
    sample = RestorationSamples(RedsVideos(reds), config.samples)[0]
    assert "clean" not in [SAMPLE_KINDS[kind] for kind in sample[2]]
    batch = tuple(one[None] for one in sample)
    training = Training(config, device="cpu", motion=None)

    losses = [loss.image for loss in training.run([batch] * 300)]

    # 訓練細節時亮度已調到正確，所以第一步的誤差是調亮之後剩下的誤差。
    degraded, clean = sample[0].float(), sample[1].float()
    errors = []
    for window, centre in ((slice(0, 5), 2), (slice(1, 6), 3)):
        gain = clean[:, window].mean(dim=(1, 2, 3, 4)) / degraded[:, window].mean(dim=(1, 2, 3, 4))
        errors.append((gain[:, None, None, None] * degraded[:, centre] - clean[:, centre]).abs())
    assert losses[0] == pytest.approx(float(torch.stack(errors).mean()) / 255.0, rel=0.03)
    assert losses[-1] < 0.7 * losses[0]


def test_dimmed_video_is_brightened_without_being_told_the_gain(reds: Path) -> None:
    config = TrainingConfig(
        steps=200,
        motion_weight=0.0,
        warmup_steps=5,
        learning_rate=5e-3,
        network=NetworkConfig(width=8),
        samples=SampleConfig(crop_px=64),
    )
    clean = RestorationSamples(RedsVideos(reds), config.samples)[0][1]
    dimmed = (clean.float() * 0.25).round().byte()
    # 一半的樣本調暗到四分之一、一半不變，網路必須自己分辨。
    batch = (torch.cat([dimmed, clean])[None], torch.cat([clean, clean])[None])
    training = Training(config, device="cpu", motion=None)
    list(training.run([(*batch, torch.zeros(1, 2 * len(clean), dtype=torch.long))] * 200))

    with torch.inference_mode():
        restored = training.network.eval()(batch[0][0][:, :5].float() / 255.0) * 255.0

    ratio = restored.mean(dim=(1, 2, 3)) / batch[1][0][:, 2].float().mean(dim=(1, 2, 3))
    assert ratio.numpy() == pytest.approx(1.0, abs=0.25)


def test_training_that_never_becomes_finite_stops(reds: Path) -> None:
    config = TrainingConfig(
        steps=60,
        motion_weight=0.1,
        network=NetworkConfig(width=8),
        samples=SampleConfig(crop_px=64),
    )
    batch = tuple(one[None] for one in RestorationSamples(RedsVideos(reds), config.samples)[0])
    training = Training(config, device="cpu", motion=lambda a, b: (b - a)[:, :2] * float("nan"))
    before = [value.clone() for value in training.network.state_dict().values()]

    with pytest.raises(StageError, match="diverged"):
        list(training.run([batch] * 60))

    after = training.network.state_dict().values()
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_samples_depend_only_on_the_seed_and_number(reds: Path) -> None:
    videos = RedsVideos(reds)
    first = RestorationSamples(videos, SampleConfig(crop_px=64))
    again = RestorationSamples(videos, SampleConfig(crop_px=64))
    other = RestorationSamples(videos, SampleConfig(crop_px=64, seed=1))

    assert all(torch.equal(a, b) for a, b in zip(first[5], again[5], strict=True))
    assert not torch.equal(first[5][1], other[5][1])
    assert first[5][0].shape == (4, 6, 3, 64, 64)


def test_saved_network_restores_the_same_frames(tmp_path: Path) -> None:
    config = NetworkConfig(width=8)
    torch.manual_seed(0)
    network = RestorationNet(config).eval()
    with torch.no_grad():
        network.leave[-1].weight.normal_(0.0, 0.1)
    save_network(tmp_path / "network.pt", network, config)
    # 尺寸不是 4 的倍數；格數由一格到多於一個視窗。
    video = list(np.random.default_rng(0).integers(0, 256, (7, 50, 71, 3), dtype=np.uint8))

    for count in (1, 2, 7):
        expected = list(restore_with_network(video[:count], network))
        loaded = load_network(tmp_path / "network.pt", device="cpu")
        result = list(restore_with_network(iter(video[:count]), loaded))
        assert [frame.shape for frame in result] == [(50, 71, 3)] * count
        # 載入後換了記憶體排列，捨入可能差 1 個灰階。
        for a, b in zip(expected, result, strict=True):
            assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


class PickFrame(torch.nn.Module):
    """輸出視窗中固定的一格，用來檢查每個視窗裝了哪些影格。"""

    def __init__(self, position: int) -> None:
        super().__init__()
        self.position = position
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return frames[:, self.position]


# 四格影片；頭尾缺少的影格以最近的一格補齊。
@pytest.mark.parametrize(
    ("position", "expected"),
    [(0, [0, 0, 0, 1]), (1, [0, 0, 1, 2]), (2, [0, 1, 2, 3]), (3, [1, 2, 3, 3]), (4, [2, 3, 3, 3])],
)
def test_each_window_holds_the_right_neighbours(position: int, expected: list[int]) -> None:
    video = [np.full((8, 8, 3), 10 * index, np.uint8) for index in range(4)]
    result = [frame[0, 0, 0] // 10 for frame in restore_with_network(video, PickFrame(position))]
    assert result == expected


def test_an_untrained_network_returns_its_input_in_order() -> None:
    video = [np.full((16, 16, 3), 10 * index, np.uint8) for index in range(8)]
    network = RestorationNet(NetworkConfig(width=8)).eval()
    result = list(restore_with_network(video, network))
    assert all(np.array_equal(a, b) for a, b in zip(video, result, strict=True))


def evaluate(
    reds: Path, repo: Path, out: Path, full: list[Path], ablation: list[Path], *extra: str
) -> dict:
    argv = ["evaluate-restoration", "--reds-zip", str(reds), "--videos", "002"]
    argv += ["--full", *map(str, full), "--ablation", *map(str, ablation)]
    argv += ["--out", str(out), "--device", "cpu", "--pairs-per-video", "2"]
    assert cli.main([*argv, "--repo-root", str(repo), *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def make_visible(folder: Path, seed: int) -> None:
    """只練幾步的網路幾乎不改變影像；換成會改變影像的權重，並更新紀錄的雜湊。"""

    path, record = folder / "network.pt", folder / "training.manifest.json"
    network = load_network(path, device="cpu")
    torch.manual_seed(seed)
    with torch.no_grad():
        network.leave[-1].weight.normal_(0.0, 0.1)
    before = sha256_file(path)
    save_network(path, network, NetworkConfig())
    text = record.read_text(encoding="utf-8")
    assert before in text
    record.write_text(text.replace(before, sha256_file(path)), encoding="utf-8")


def test_evaluating_videos_at_the_same_time_changes_nothing(
    reds: Path, repo: Path, tmp_path: Path
) -> None:
    full = train(reds, repo, tmp_path / "full", "--videos", "000")
    ablation = train(reds, repo, tmp_path / "ablation", "--videos", "000", weight=0.0)
    for seed, folder in enumerate((full, ablation)):
        make_visible(folder, seed)
    videos = ("--videos", "001", "002")

    one, two = (
        evaluate(
            reds, repo, tmp_path / f"{n}.json", [full], [ablation], *videos, "--workers", str(n)
        )
        for n in (1, 2)
    )

    assert [row["video"] for row in two["videos"]] == ["001", "002"]
    noisy = two["videos"][0]["conditions"]["noise-severe"]
    assert len({own["psnr_db"] for own in noisy.values()}) == 3  # 三種做法的結果都不同
    assert one.pop("run_id") != two.pop("run_id")
    assert one == two


def test_evaluation_separates_the_motion_term_from_the_seed(
    reds: Path, repo: Path, tmp_path: Path
) -> None:
    full, ablation = (
        [
            train(reds, repo, tmp_path / f"{name}-{seed}", "--seed", seed, weight=weight)
            for seed in ("0", "1")
        ]
        for name, weight in (("full", 0.1), ("ablation", 0.0))
    )
    out = tmp_path / "evaluation.json"

    result = evaluate(reds, repo, out, full, ablation)

    (row,) = result["videos"]
    # 清晰影片和自己比較沒有動作誤差；加了雜訊就有。
    assert row["conditions"]["clean"]["none"]["dis_all_px"] == 0.0
    # 調暗的影片只要把平均亮度調回來就接近原圖，而且兩格的倍率相同。
    dark = row["conditions"]["dark-severe"]["none"]
    assert dark["brightness_aligned_psnr_db"] > dark["psnr_db"] + 5.0
    assert dark["brightness_step"] < 0.02
    assert dark["brightness_error"] > 1.0
    assert row["conditions"]["clean"]["none"]["brightness_step"] == 0.0
    noisy = row["conditions"]["noise-severe"]
    assert noisy["none"]["dis_all_px"] > 0.1
    assert set(noisy) == {
        "none", "full/seed-0", "full/seed-1", "no_motion/seed-0", "no_motion/seed-1"
    }  # fmt: skip
    # 影片只有一支，沒有信賴區間，所以不能判定達標；兩個種子則可以比較方向。
    assert result["s2"]["passed"] is False
    assert isinstance(result["s2"]["larger_than_seed_gaps"], bool)
    by_hand = [
        noisy[f"full/seed-{seed}"]["psnr_db"] - noisy[f"no_motion/seed-{seed}"]["psnr_db"]
        for seed in (0, 1)
    ]
    measured = result["comparisons"]["full_minus_no_motion"]["noise-severe"]["psnr_db"]["mean"]
    assert measured == pytest.approx(sum(by_hand) / 2)

    with pytest.raises(SystemExit):  # 對照組也有動作目標
        evaluate(reds, repo, out, ablation, full)
    with pytest.raises(SystemExit):  # 種子不成對
        evaluate(reds, repo, out, full[:1], ablation[1:])
    with pytest.raises(SystemExit):  # 同一個網路重複使用
        evaluate(reds, repo, out, full[:1] * 2, ablation[:1] * 2)


def test_evaluation_refuses_videos_seen_in_training(reds: Path, repo: Path, tmp_path: Path) -> None:
    full = train(reds, repo, tmp_path / "full")
    ablation = train(reds, repo, tmp_path / "ablation", weight=0.0)
    # 同一支影片換了壓縮檔與編號，內容仍然相同。
    renamed = tmp_path / "renamed.zip"
    with zipfile.ZipFile(reds) as source, zipfile.ZipFile(renamed, "w") as target:
        for name in source.namelist():
            if "/000/" in name:
                target.writestr(name.replace("/000/", "/002/"), source.read(name))
    with pytest.raises(SystemExit):
        evaluate(renamed, repo, tmp_path / "out.json", [full], [ablation])


def test_a_failed_evaluation_names_the_cause(
    reds: Path, repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full = train(reds, repo, tmp_path / "full")
    ablation = train(reds, repo, tmp_path / "ablation", weight=0.0)
    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(reds) as source, zipfile.ZipFile(damaged, "w") as target:
        for name in source.namelist():
            broken = name.endswith("002/00000000.png")
            target.writestr(name, b"not an image" if broken else source.read(name))

    for video_file, workers, cause in ((damaged, "2", "[decode]"), (reds, "0", "--workers")):
        capsys.readouterr()
        with pytest.raises(SystemExit):
            evaluate(
                video_file, repo, tmp_path / "o.json", [full], [ablation], "--workers", workers
            )
        assert cause in capsys.readouterr().err.splitlines()[-1]


def test_the_gain_from_more_training_is_measured_fairly(
    reds: Path, repo: Path, tmp_path: Path
) -> None:
    short = train(reds, repo, tmp_path / "short", weight=0.0)
    long = train(reds, repo, tmp_path / "long", "--steps", "6", weight=0.0)
    out = tmp_path / "steps.json"

    def choose(first: Path, second: Path, video: str = "002") -> dict:
        argv = ["choose-training-steps", "--reds-zip", str(reds), "--videos", video]
        argv += ["--short", str(first), "--long", str(second), "--out", str(out)]
        argv += ["--device", "cpu", "--pairs-per-video", "1", "--repo-root", str(repo)]
        assert cli.main(argv) == 0
        return json.loads(out.read_text(encoding="utf-8"))

    result = choose(short, long)

    assert result["compared_steps"] == [4, 6]
    (row,) = result["videos"]
    conditions = [own for name, own in row["conditions"].items() if name != "clean"]
    metric = "brightness_aligned_psnr_db"
    by_hand = [own["long"][metric] - own["short"][metric] for own in conditions]
    assert result["psnr_gain_db"]["mean"] == pytest.approx(sum(by_hand) / 6)
    noisy = result["psnr_gain_db_by_condition"]["noise-severe"]["mean"]
    own = row["conditions"]["noise-severe"]
    assert noisy == pytest.approx(own["long"][metric] - own["short"][metric])
    # 規則只寫了 10,000 步對 30,000 步，其他步數不能選出答案。
    assert result["training_steps"] is None

    with pytest.raises(SystemExit):  # 順序相反
        choose(long, short)
    with pytest.raises(SystemExit):  # 訓練時看過的影片
        choose(short, long, "000")
    other_seed = train(reds, repo, tmp_path / "seed", "--steps", "6", "--seed", "1", weight=0.0)
    with pytest.raises(SystemExit):  # 不只差步數
        choose(short, other_seed)
    with_motion = [
        train(reds, repo, tmp_path / name, "--steps", steps)
        for name, steps in (("a", "4"), ("b", "6"))
    ]
    with pytest.raises(SystemExit):  # 規則只看沒有動作目標的網路
        choose(*with_motion)
