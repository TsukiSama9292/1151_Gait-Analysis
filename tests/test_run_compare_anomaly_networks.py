"""脈衝網路比較：手算的指標、共用的結構，以及只能測一次的完整流程。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="需要光流套件：uv run --group flow pytest")
pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")

from test_run_health_gait_flow import (  # noqa: E402
    make_plan,
    run_flow,
    write_metadata,
    write_pose,
    write_walk,
)

from gait_analysis import cli  # noqa: E402
from gait_analysis.anomaly_networks import (  # noqa: E402
    LabelledClip,
    NetworkComparisonConfig,
    RecurrentNet,
    alarm_threshold,
    auc,
    choose_on_training,
    compare_on_test,
    network_input,
    trained_adequately,
)
from gait_analysis.participant_stats import BootstrapConfig  # noqa: E402

FEW = BootstrapConfig(n_resamples=200)


def test_auc_and_threshold_match_hand_counts() -> None:
    scores = np.array([5.0, 3.0, 1.0, 4.0, 3.0, 0.0])
    truth = np.array([True, True, False, False, False, False])

    # 8 對中：5 贏 4 個；3 贏兩個、輸一個、和一個同分。(4 + 2.5) / 8。
    assert auc(scores, truth) == pytest.approx(6.5 / 8)
    # 4 段正常的走路最多允許 1 段誤報，所以門檻是第二高的正常分數。
    assert alarm_threshold(scores, truth, 0.25) == 3.0
    assert alarm_threshold(scores, truth, 0.05) == 4.0


def test_input_keeps_time_and_marks_missing_frames() -> None:
    flow = np.column_stack([np.arange(3, 13) / 30.0, *np.random.default_rng(0).random((3, 10))])
    ankles = np.random.default_rng(1).random((15, 2))
    ankles[4] = np.nan

    signals = network_input(flow, ankles, np.arange(15) / 30.0, 120.0, 30.0)

    assert signals.shape == (15, 8)
    assert np.flatnonzero(signals[:, 5]).tolist() == list(range(3, 13))
    assert np.flatnonzero(signals[:, 6] == 0).tolist() == [4]
    assert (signals[[0, 1, 2, 13, 14], :3] == 0).all()
    assert signals[3:13, 0].std() == pytest.approx(1.0, abs=0.01)
    assert (signals[:, 7] == np.float32(1.2)).all()

    # 骨架檔少了第 5、6 格時，後面的格要留在原本的時間。
    kept = np.setdiff1d(np.arange(15), [5, 6])
    fewer = network_input(flow, ankles[kept], kept / 30.0, 120.0, 30.0)
    assert np.flatnonzero(fewer[:, 6] == 0).tolist() == [4, 5, 6]


def test_a_spiking_unit_matches_a_hand_calculation() -> None:
    network = RecurrentNet(NetworkComparisonConfig(n_neurons=1, decay=0.9), spiking=True)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.enter.weight[0, 0] = network.leave.weight[0, 0] = 1.0
    signals = torch.zeros(1, 4, 8)
    signals[..., 0] = 0.6

    # 累積值 0.6、1.14（脈衝，剩 0.14）、0.726、1.253（脈衝）：四格中有兩次脈衝。
    assert network(signals, torch.tensor([4])).item() == pytest.approx(0.5)


def test_threshold_and_rates_use_the_training_group() -> None:
    def walks(first: int, gaps: list[float | None], n_wrong: int) -> list[LabelledClip]:
        return [
            LabelledClip(
                f"PA{first + index:03d}",
                np.random.default_rng(index).normal(size=(30, 8)).astype(np.float32),
                skeleton_steps_min=100.0,
                flow_steps_min=None if gap is None else 100.0 + gap,
                anomalous=index < n_wrong,
            )
            for index, gap in enumerate(gaps)
        ]

    config = NetworkComparisonConfig(
        epochs=(1,), n_folds=2, n_seeds=2, n_neurons=4, max_false_alarm_rate=0.25
    )
    training = walks(0, [30, 25, 9, 7, 3, 1], n_wrong=2)
    test = walks(100, [40, None, 5, 8, 6, 2, 1], n_wrong=3)

    choices = choose_on_training(training, config)
    result = compare_on_test(training, test, choices, config, FEW)

    # 訓練組 4 段正常的差距是 9、7、3、1，允許一段誤報，門檻是 7。
    assert choices["threshold"].threshold == 7.0
    # 測試組：量錯的 40、量不出來、5 只抓到 40；正常的 8、6、2、1 只有 8 誤報。
    measured = result.methods["threshold"]
    assert measured.caught_rate == pytest.approx((1 / 3,))
    assert measured.false_alarm_rate == (0.25,)
    ordinary, spiking = (result.clip_scores[n] for n in ("ordinary_network", "spiking_network"))
    assert len({*ordinary, *spiking}) == 4


def test_cross_validation_never_scores_people_it_trained_on() -> None:
    # 每人的訊號與標籤都是亂數：只有背下這個人才會猜對。
    rng = np.random.default_rng(5)
    clips = [
        LabelledClip(
            f"PA{person:03d}",
            np.tile(rng.normal(size=8), (30, 1)).astype(np.float32),
            100.0,
            100.0,
            bool(person % 2),
        )
        for person in range(40)
        for _ in range(3)
    ]
    config = NetworkComparisonConfig(epochs=(80,), n_folds=4, n_seeds=1, learning_rate=0.01)

    choices = choose_on_training(clips, config)

    assert choices["ordinary_network"].auc < 0.75
    assert choices["spiking_network"].auc < 0.75


def test_the_two_networks_differ_only_in_their_output() -> None:
    config = NetworkComparisonConfig(n_neurons=16)
    networks = []
    for spiking in (False, True):
        torch.manual_seed(3)
        networks.append(RecurrentNet(config, spiking=spiking))
    pairs = zip(networks[0].parameters(), networks[1].parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
    # 輸入 8 × 16 + 16、遞迴 16 × 16、輸出 16 + 1。
    assert sum(p.numel() for p in networks[0].parameters()) == 417
    signals = torch.randn(2, 30, 8)
    lengths = torch.tensor([30, 20])
    longer = torch.cat([signals, torch.randn(2, 5, 8)], dim=1)
    for network in networks:
        # 超過片段長度的影格不影響結果。
        assert torch.allclose(network(signals, lengths), network(longer, lengths))
    assert not torch.allclose(networks[0](signals, lengths), networks[1](signals, lengths))


def group(first: int, n_people: int) -> list[LabelledClip]:
    """量錯的走路，光流訊號的節奏是正常的兩倍；光流步頻故意給相同數字。"""

    rng = np.random.default_rng(first)
    clips = []
    for person in range(first, first + n_people):
        for anomalous in (False, True):
            time = np.arange(60) / 30.0
            wave = np.sin(2 * np.pi * (4.0 if anomalous else 2.0) * time + rng.uniform(0, 6))
            signals = np.zeros((60, 8), dtype=np.float32)
            signals[:, :3] = wave[:, None] + rng.normal(0, 0.1, (60, 3))
            clips.append(LabelledClip(f"PA{person:03d}", signals, 120.0, 120.0, anomalous))
    return clips


def test_both_networks_learn_a_difference_the_threshold_cannot_see() -> None:
    config = NetworkComparisonConfig(epochs=(5, 60), n_folds=2, n_seeds=2, n_neurons=24)

    choices = choose_on_training(group(0, 24), config)
    result = compare_on_test(group(0, 24), group(100, 12), choices, config, FEW)

    assert trained_adequately(choices)
    # 每段的骨架步頻與光流步頻都相同，兩種簡單方法等於亂猜。
    for name in ("threshold", "skeleton_cadence_only"):
        assert (choices[name].auc, result.methods[name].auc) == (0.5, (0.5,))
    for name in ("ordinary_network", "spiking_network"):
        assert min(result.methods[name].auc) > 0.85
        assert len(result.methods[name].auc) == 2
        assert choices[name].epochs == 60
    gap = result.spiking_minus["threshold"]
    assert gap.interval[0] > 0.0
    assert gap.difference == pytest.approx(np.mean(result.methods["spiking_network"].auc) - 0.5)
    assert len(set(result.n_parameters.values())) == 1


def test_skeleton_cadence_alone_can_reveal_the_error() -> None:
    clips = [
        LabelledClip(
            f"PA{index:03d}",
            np.zeros((40, 8), dtype=np.float32),
            skeleton_steps_min=180.0 if index % 2 else 110.0,
            flow_steps_min=None,
            anomalous=bool(index % 2),
        )
        for index in range(12)
    ]
    config = NetworkComparisonConfig(epochs=(1,), n_folds=2, n_seeds=1, n_neurons=4)

    choices = choose_on_training(clips, config)

    # 光流都量不出來，步頻差距沒有證據；骨架步頻本身就能完全分開。
    assert (choices["threshold"].auc, choices["skeleton_cadence_only"].auc) == (0.5, 1.0)
    assert not trained_adequately(choices)


def test_a_person_in_both_groups_is_refused() -> None:
    config = NetworkComparisonConfig(epochs=(1,), n_folds=2, n_seeds=1, n_neurons=4)
    choices = choose_on_training(group(0, 4), config)
    with pytest.raises(ValueError, match="both"):
        compare_on_test(group(0, 4), group(3, 4), choices, config, FEW)


def test_the_test_group_is_used_only_once(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    people = [f"PA{index:03d}" for index in range(1, 21)]
    # 參考值 160 步/分的人，骨架卻量到約 120，屬於嚴重錯誤；支撐時間要和參考值相符。
    wrong = {"Cadence_UGS": 160.0, "MonoSP_UGS": 0.275, "BiSP_UGS": 0.2}
    metadata = write_metadata(
        tmp_path / "meta",
        {who: wrong if index % 2 else {} for index, who in enumerate(["PA900", *people])},
    )
    for who in people:
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)
        write_pose(
            tmp_path / "pose" / who / "UGS" / "WoJ_1_AlphaPose.json",
            120.0,
            seconds=5.0,
            lift_px=10.0,
        )
    plan = make_plan(tmp_path, metadata, ["PA900"])
    flow = run_flow(tmp_path, metadata)
    assert all(clip["frozen_skeleton_steps_min"] for clip in flow["clips"])
    argv = ["compare-anomaly-networks", "--plan", str(tmp_path / "plan.json")]
    argv += ["--flow", str(tmp_path / "result.json"), "--flow-root", str(tmp_path / "flow")]
    argv += ["--pose-root", str(tmp_path / "pose"), "--repo-root", str(tmp_path / "repo")]
    training, out = tmp_path / "training.json", tmp_path / "networks.json"
    fewer = ["--epochs", "1", "--folds", "2", "--seeds", "1"]
    # 訓練步驟不需要測試組的資料。
    for who in plan["split"]["test"]:
        (tmp_path / "flow" / who).rename(tmp_path / f"hidden_{who}")
    assert cli.main([*argv, "--people", "train", *fewer, "--out", str(training)]) == 0
    for who in plan["split"]["test"]:
        (tmp_path / f"hidden_{who}").rename(tmp_path / "flow" / who)

    test = [*argv, "--people", "test", "--choices", str(training), "--out", str(out)]
    chosen = json.loads(training.read_text())
    assert list(chosen["groups"]) == ["train"]

    # 沒有訓練好就不能打開測試組，也不能留下「已用過」的記號。
    for auc_of_networks, message in ((0.1, "不打開測試組"), (0.99, "")):
        for name in ("ordinary_network", "spiking_network"):
            chosen["choices"][name]["auc"] = auc_of_networks
        chosen["choices"]["skeleton_cadence_only"]["auc"] = 0.5
        training.write_text(json.dumps(chosen))
        if message:
            with pytest.raises(SystemExit):
                cli.main(test)
            assert message in capsys.readouterr().err
    assert cli.main(test) == 0

    result = json.loads(out.read_text())
    n_clips = sum(own["n_clips"] for own in result["groups"].values())
    n_anomalous = sum(own["n_anomalous"] for own in result["groups"].values())
    assert (n_clips, n_anomalous) == (20, 10)
    # 逐段分數留在完整結果，公開前由 publish-results 移除。
    assert len(result["clip_scores"]) == result["groups"]["test"]["n_clips"]
    assert "PA0" not in training.read_text()
    for path in (training, out):
        assert path.with_suffix(".manifest.json").is_file()
    with pytest.raises(SystemExit):
        cli.main(test)
    assert "已經測過了" in capsys.readouterr().err
