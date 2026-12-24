"""比較脈衝網路與一般網路能不能看出骨架步頻量錯了（工單 18，規格 D8）。

兩種網路的結構、參數量、初始權重與訓練方式完全相同。一般網路的神經元輸出連續數值；脈衝網路的
神經元累積到門檻時輸出 1 並扣掉門檻值，否則輸出 0。脈衝的梯度以平滑函數代替，這是已發表的做法。
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from .config_checks import require_positive
from .participant_stats import BootstrapConfig, resample_participants

THRESHOLD, SKELETON_ONLY = SIMPLE = ("threshold", "skeleton_cadence_only")
ORDINARY, SPIKING = NETWORKS = ("ordinary_network", "spiking_network")
METHODS = (*SIMPLE, *NETWORKS)
N_CHANNELS = 8
_MAX_ABS_SIGNAL = 4.0
# 骨架步頻除以它，數值才和其他訊號差不多大。
_CADENCE_SCALE = 100.0


@dataclass(frozen=True)
class NetworkComparisonConfig:
    """``epochs`` 是候選的訓練輪數，由訓練組的交叉驗證挑選；其餘設定固定，不調整。"""

    epochs: tuple[int, ...] = (10, 20, 40, 80, 160)
    n_folds: int = 5
    n_seeds: int = 5
    max_false_alarm_rate: float = 0.05
    n_neurons: int = 64
    decay: float = 0.9
    learning_rate: float = 1e-3
    gradient_limit: float = 1.0
    batch_size: int = 64
    surrogate_slope: float = 5.0

    def __post_init__(self) -> None:
        require_positive(
            self,
            "n_seeds",
            "n_neurons",
            "learning_rate",
            "gradient_limit",
            "batch_size",
            "surrogate_slope",
        )
        if self.n_folds < 2 or not self.epochs or min(self.epochs) < 1:
            raise ValueError("at least two folds and one positive epoch count are needed")
        if not 0.0 < self.max_false_alarm_rate < 1.0 or not 0.0 < self.decay < 1.0:
            raise ValueError("max_false_alarm_rate and decay must be within (0, 1)")


@dataclass(frozen=True, eq=False)
class LabelledClip:
    """一段走路。``signals`` 每列一格、每欄一個輸入；``anomalous`` 是骨架步頻的嚴重錯誤。"""

    participant_id: str
    signals: np.ndarray
    skeleton_steps_min: float
    flow_steps_min: float | None
    anomalous: bool


@dataclass(frozen=True)
class MethodChoice:
    """只由訓練組決定。``auc`` 是交叉驗證的結果；簡單方法沒有訓練輪數。"""

    auc: float
    threshold: float
    epochs: int | None = None
    auc_by_epochs: Mapping[int, float] | None = None


@dataclass(frozen=True)
class MethodResult:
    """測試組的結果，每個種子一個數值；簡單方法沒有隨機性，只有一個。"""

    auc: tuple[float, ...]
    caught_rate: tuple[float, ...]
    false_alarm_rate: tuple[float, ...]


@dataclass(frozen=True)
class AucDifference:
    """脈衝網路減去另一種方法；信賴區間以參與者為單位重抽，不含重新訓練的差異。"""

    difference: float
    interval: tuple[float, float] | None


@dataclass(frozen=True)
class NetworkComparison:
    """``clip_scores`` 是每種方法、每個種子對測試組每段走路的分數，順序和輸入相同。"""

    methods: Mapping[str, MethodResult]
    spiking_minus: Mapping[str, AucDifference]
    n_parameters: Mapping[str, int]
    worth_further_study: bool
    clip_scores: Mapping[str, tuple[tuple[float, ...], ...]]


def network_input(
    flow_signals: np.ndarray,
    ankle_height_px: np.ndarray,
    ankle_time_s: np.ndarray,
    skeleton_steps_min: float,
    frame_rate_hz: float,
) -> np.ndarray:
    """三個光流訊號、兩個腳踝高度、兩個「有沒有資料」與骨架步頻，共 8 欄。

    ``flow_signals`` 第一欄是秒；``ankle_height_px`` 每列一格，缺值是 NaN。兩者的 0 秒都是影片
    第 0 格，依時間放到同一列。除了骨架步頻，每欄都去掉
    緩慢變化並標準化，缺值補 0 並由「有沒有資料」標明。
    """

    flow_frame, ankle_frame = (
        np.round(time_s * frame_rate_hz).astype(int)
        for time_s in (flow_signals[:, 0], ankle_time_s)
    )
    n_frames = int(max(flow_frame.max(initial=-1), ankle_frame.max(initial=-1))) + 1
    columns = np.full((n_frames, 5), np.nan)
    columns[flow_frame, :3] = flow_signals[:, 1:]
    columns[ankle_frame, 3:] = ankle_height_px
    found = np.isfinite(columns)
    result = np.zeros((n_frames, N_CHANNELS), dtype=np.float32)
    for index in range(5):
        result[found[:, index], index] = _standardize(columns[found[:, index], index])
    result[:, 5], result[:, 6] = found[:, 0], found[:, 3:].all(axis=1)
    result[:, 7] = skeleton_steps_min / _CADENCE_SCALE
    return result


def _standardize(values: np.ndarray) -> np.ndarray:
    if values.size < 4:
        return np.zeros_like(values)
    time = np.linspace(-1.0, 1.0, values.size)
    residual = values - np.polynomial.Polynomial.fit(time, values, deg=2)(time)
    spread = residual.std()
    if spread < 1e-9:
        return np.zeros_like(values)
    return np.clip(residual / spread, -_MAX_ABS_SIGNAL, _MAX_ABS_SIGNAL)


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage: torch.Tensor, slope: float) -> torch.Tensor:
        ctx.save_for_backward(voltage)
        ctx.slope = slope
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        (voltage,) = ctx.saved_tensors
        return gradient / (1.0 + ctx.slope * voltage.abs()) ** 2, None


class RecurrentNet(nn.Module):
    """一層漏電累加的遞迴神經元；輸出是整段時間的平均，數值越大越可能量錯。"""

    def __init__(self, config: NetworkComparisonConfig, *, spiking: bool) -> None:
        super().__init__()
        n = config.n_neurons
        self._spiking, self._decay, self._slope = spiking, config.decay, config.surrogate_slope
        self.enter = nn.Linear(N_CHANNELS, n)
        self.recur = nn.Linear(n, n, bias=False)
        self.leave = nn.Linear(n, 1)
        nn.init.orthogonal_(self.recur.weight, gain=0.5)

    def forward(self, signals: torch.Tensor, n_frames: torch.Tensor) -> torch.Tensor:
        """``signals`` 形狀（片段, 影格, 輸入）；較短的片段後面補 0，平均時不計。"""

        voltage = signals.new_zeros(len(signals), self.recur.in_features)
        output = torch.zeros_like(voltage)
        total = torch.zeros_like(voltage)
        driven = self.enter(signals)
        for step in range(signals.shape[1]):
            voltage = self._decay * voltage + driven[:, step] + self.recur(output)
            if self._spiking:
                output = _Spike.apply(voltage - 1.0, self._slope)
                voltage = voltage - output
            else:
                output = torch.tanh(voltage)
            total = total + output * (step < n_frames)[:, None]
        return self.leave(total / n_frames[:, None])[:, 0]


def choose_on_training(
    training: Sequence[LabelledClip], config: NetworkComparisonConfig
) -> dict[str, MethodChoice]:
    """只用訓練組，以交叉驗證挑每種網路的輪數，並決定每種方法的示警門檻。"""

    truth = _truth(training)

    def threshold(scores: np.ndarray) -> float:
        return alarm_threshold(scores, truth, config.max_false_alarm_rate)

    choices = {
        name: MethodChoice(auc(scores, truth), threshold(scores))
        for name, scores in _simple_scores(training).items()
    }
    for name in NETWORKS:
        held_out = _cross_validate(training, config, spiking=name == SPIKING)
        by_epochs = {epochs: auc(scores, truth) for epochs, scores in held_out.items()}
        # 同分時取較少的輪數。
        best = max(sorted(by_epochs), key=lambda epochs: by_epochs[epochs])
        choices[name] = MethodChoice(by_epochs[best], threshold(held_out[best]), best, by_epochs)
    return choices


def trained_adequately(choices: Mapping[str, MethodChoice]) -> bool:
    """兩種網路都要贏過只看骨架步頻，比較它們才有意義。"""

    return all(choices[name].auc > choices[SKELETON_ONLY].auc for name in NETWORKS)


def compare_on_test(
    training: Sequence[LabelledClip],
    test: Sequence[LabelledClip],
    choices: Mapping[str, MethodChoice],
    config: NetworkComparisonConfig,
    bootstrap: BootstrapConfig,
) -> NetworkComparison:
    """以訓練組選好的設定重新訓練，再對測試組計分。"""

    if {clip.participant_id for clip in training} & {clip.participant_id for clip in test}:
        raise ValueError("a participant is in both the training and the test group")
    truth = _truth(test)
    scores = {name: [own] for name, own in _simple_scores(test).items()}
    parameters = {}
    for name in NETWORKS:
        epochs = choices[name].epochs
        if epochs is None:
            raise ValueError(f"no epoch count was chosen for {name}")
        scores[name] = []
        for seed in range(config.n_seeds):
            for _, network in _train(
                training, config, (epochs,), spiking=name == SPIKING, seed=seed
            ):
                scores[name].append(_score(network, test, config))
                parameters[name] = sum(p.numel() for p in network.parameters())
    differences = _compare_spiking(test, truth, scores, bootstrap)
    return NetworkComparison(
        methods={
            name: MethodResult(
                auc=tuple(auc(own, truth) for own in scores[name]),
                caught_rate=tuple(
                    float((own[truth] > choices[name].threshold).mean()) for own in scores[name]
                ),
                false_alarm_rate=tuple(
                    float((own[~truth] > choices[name].threshold).mean()) for own in scores[name]
                ),
            )
            for name in METHODS
        },
        spiking_minus=differences,
        n_parameters=parameters,
        worth_further_study=all(
            own.interval is not None and own.interval[0] > 0.0 for own in differences.values()
        ),
        clip_scores={
            name: tuple(tuple(own.tolist()) for own in seeds) for name, seeds in scores.items()
        },
    )


def _truth(clips: Sequence[LabelledClip]) -> np.ndarray:
    return np.array([clip.anomalous for clip in clips], dtype=bool)


def auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """隨機抽一段量錯與一段沒量錯的，前者分數較高的機率；同分算一半。"""

    n_true, n_false = int(truth.sum()), int((~truth).sum())
    if n_true == 0 or n_false == 0:
        raise ValueError("both anomalous and normal clips are needed")
    ranks = rankdata(scores)
    return float((ranks[truth].sum() - n_true * (n_true + 1) / 2.0) / (n_true * n_false))


def alarm_threshold(scores: np.ndarray, truth: np.ndarray, max_false_alarm_rate: float) -> float:
    """分數大於門檻就示警；取誤報率不超過上限的最低門檻。"""

    normal = np.sort(scores[~truth])[::-1]
    return float(normal[int(np.floor(max_false_alarm_rate * normal.size))])


def _simple_scores(clips: Sequence[LabelledClip]) -> dict[str, np.ndarray]:
    """光流量不出來時沒有證據，步頻差距記為 0，也就是不示警。"""

    gaps = [
        0.0 if clip.flow_steps_min is None else abs(clip.skeleton_steps_min - clip.flow_steps_min)
        for clip in clips
    ]
    return {
        THRESHOLD: np.array(gaps),
        SKELETON_ONLY: np.array([clip.skeleton_steps_min for clip in clips]),
    }


def _cross_validate(
    clips: Sequence[LabelledClip], config: NetworkComparisonConfig, *, spiking: bool
) -> dict[int, np.ndarray]:
    """每種輪數下，每段走路由沒看過這個人的網路給的分數。"""

    people = sorted({clip.participant_id for clip in clips})
    order = np.random.default_rng(0).permutation(len(people))
    fold_of = {people[person]: place % config.n_folds for place, person in enumerate(order)}
    folds = np.array([fold_of[clip.participant_id] for clip in clips])
    scores = {epochs: np.zeros(len(clips)) for epochs in config.epochs}
    for fold in range(config.n_folds):
        kept = [clip for clip, own in zip(clips, folds, strict=True) if own != fold]
        held = [clip for clip, own in zip(clips, folds, strict=True) if own == fold]
        for epochs, network in _train(kept, config, config.epochs, spiking=spiking, seed=0):
            scores[epochs][folds == fold] = _score(network, held, config)
    return scores


def _train(
    clips: Sequence[LabelledClip],
    config: NetworkComparisonConfig,
    stops: Collection[int],
    *,
    spiking: bool,
    seed: int,
) -> Iterator[tuple[int, RecurrentNet]]:
    """每到 ``stops`` 的輪數就交出目前的網路，之後繼續訓練同一個。"""

    torch.manual_seed(seed)
    network = RecurrentNet(config, spiking=spiking)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    loss_of = nn.BCEWithLogitsLoss()
    order = np.random.default_rng(seed)
    for epoch in range(1, max(stops) + 1):
        network.train()
        shuffled = [clips[index] for index in order.permutation(len(clips))]
        for start in range(0, len(shuffled), config.batch_size):
            batch = shuffled[start : start + config.batch_size]
            truth = torch.tensor([float(clip.anomalous) for clip in batch])
            loss = loss_of(network(*_padded(batch)), truth)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), config.gradient_limit)
            optimizer.step()
        if epoch in stops:
            yield epoch, network.eval()


def _score(
    network: RecurrentNet, clips: Sequence[LabelledClip], config: NetworkComparisonConfig
) -> np.ndarray:
    with torch.inference_mode():
        return np.concatenate(
            [
                network(*_padded(clips[start : start + config.batch_size])).numpy()
                for start in range(0, len(clips), config.batch_size)
            ]
        )


def _padded(clips: Sequence[LabelledClip]) -> tuple[torch.Tensor, torch.Tensor]:
    signals = [torch.from_numpy(clip.signals) for clip in clips]
    return (
        nn.utils.rnn.pad_sequence(signals, batch_first=True),
        torch.tensor([len(own) for own in signals]),
    )


def _compare_spiking(
    clips: Sequence[LabelledClip],
    truth: np.ndarray,
    scores: Mapping[str, Sequence[np.ndarray]],
    bootstrap: BootstrapConfig,
) -> dict[str, AucDifference]:
    rows: dict[str, list[int]] = {}
    for index, clip in enumerate(clips):
        rows.setdefault(clip.participant_id, []).append(index)
    others = (THRESHOLD, SKELETON_ONLY, ORDINARY)

    def differences(people: Sequence[Sequence[int]]) -> tuple[float, ...] | None:
        chosen = np.concatenate([np.array(own) for own in people])
        own_truth = truth[chosen]
        if own_truth.all() or not own_truth.any():
            return None
        mean = {
            name: float(np.mean([auc(own[chosen], own_truth) for own in seeds]))
            for name, seeds in scores.items()
        }
        return tuple(mean[SPIKING] - mean[other] for other in others)

    people = list(rows.values())
    observed = differences(people)
    limits = resample_participants(people, differences, bootstrap)
    if observed is None:
        raise ValueError("both anomalous and normal clips are needed")
    return {
        other: AucDifference(observed[index], None if limits is None else tuple(limits[index]))
        for index, other in enumerate(others)
    }
