from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from health_gait_fixtures import write_health_gait_json

from gait_analysis.errors import PoseValidationError, StageError
from gait_analysis.events import EventConfig, clip_key
from gait_analysis.health_gait import (
    FROZEN_EVENTS,
    FROZEN_PREPROCESS,
    AgreementMetrics,
    AppendixProvenance,
    ClipResult,
    HealthGaitConfig,
    aggregate_participant_speed,
    agreement,
    attach_reference,
    evaluate_clip,
    evaluate_clips,
    load_health_gait_json,
    parse_health_gait_path,
    render_appendix_markdown,
    summarize_health_gait,
    trim_missing_edges,
)
from gait_analysis.preprocessing import PreprocessConfig


def clip_result(
    participant: str,
    speed: str,
    cadence: float | None,
    *,
    status: str = "ok",
    clothing: str = "WJ",
    direction: int = 1,
    source_duration_s: float = 4.0,
) -> ClipResult:
    return ClipResult(
        participant_id=participant,
        speed=speed,
        clothing=clothing,
        direction=direction,
        clip_id=f"{clothing}_{direction}_AlphaPose.json",
        n_frames_source=int(round(source_duration_s * 30.0)),
        n_frames_trimmed=int(round((source_duration_s - 1.0) * 30.0)),
        n_frames_removed=30,
        source_duration_s=source_duration_s,
        analysis_duration_s=source_duration_s - 1.0,
        status=status,
        detail=None if status == "ok" else "synthetic rejection",
        cadence_steps_min=cadence,
        stride_s=120.0 / cadence if cadence else None,
        n_events=16,
        acf_peak=0.5,
        left_missing_frac=0.0,
        right_missing_frac=0.0,
    )


def reference_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["PA001", "PA002", "PA003", "PA004"],
            "Cadence_UGS": [90.0, 80.0, 60.0, 100.0],
            "Cadence_FGS": [100.0, 85.0, 75.0, 100.0],
        }
    ).merge(
        pd.DataFrame(
            {
                "ID": ["PA001", "PA002", "PA003", "PA004"],
                "Sex": [0, 1, 0, 1],
                "Age": [25.0, 45.0, 65.0, 85.0],
            }
        ),
        on="ID",
        how="left",
        validate="one_to_one",
    )


def summarise_fixture() -> tuple[object, list[ClipResult]]:
    clips = [
        clip_result("PA001", "UGS", 100.0),
        clip_result("PA001", "FGS", 110.0),
        clip_result("PA002", "UGS", 80.0),
        clip_result("PA002", "FGS", 90.0),
        clip_result("PA003", "UGS", 70.0),
        clip_result("PA003", "FGS", 75.0),
        clip_result("PA004", "UGS", 95.0),
        clip_result("PA004", "FGS", 105.0),
    ]
    summary = summarize_health_gait(
        clips,
        [],
        reference_frame(),
        HealthGaitConfig(bootstrap_samples=200, bootstrap_seed=7),
    )
    return summary, clips


def test_parse_health_gait_path_reads_the_released_identity() -> None:
    clip = parse_health_gait_path("pose/PA000/UGS/WJ_1_AlphaPose.json")

    assert clip.participant_id == "PA000"
    assert clip.speed == "UGS"
    assert clip.clothing == "WJ"
    assert clip.direction == 1
    assert clip.source_path.name == "WJ_1_AlphaPose.json"


@pytest.mark.parametrize(
    "path",
    [
        "pose/PA000/UGS/WJ_3_AlphaPose.json",
        "pose/PA000/SLOW/WJ_1_AlphaPose.json",
        "pose/OAW000/UGS/WJ_1_AlphaPose.json",
        "pose/PA000/UGS/WJ_1_AlphaPose.csv",
    ],
)
def test_parse_health_gait_path_rejects_unexpected_paths(path: str) -> None:
    with pytest.raises(PoseValidationError):
        parse_health_gait_path(path)


def test_load_health_gait_json_keeps_null_frames_and_missing_ankles(tmp_path: Path) -> None:
    path = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json",
        seconds=2.0,
        leading_null=3,
        trailing_null=2,
        missing_ankle=20,
    )

    sequence = load_health_gait_json(path)

    assert sequence.participant_id == "PA000"
    assert sequence.model == "AlphaPose"
    assert sequence.n_frames == 60
    assert sequence.left.confidence is None
    assert sequence.right.confidence is None
    assert np.isnan(sequence.values["LAnkle_y"][:3]).all()
    assert np.isnan(sequence.values["LAnkle_y"][-2:]).all()
    assert math.isnan(sequence.values["RAnkle_y"][20])
    assert sequence.missing_frac["RAnkle_y"] == pytest.approx(6 / 60)


def test_load_health_gait_json_rejects_malformed_payload(tmp_path: Path) -> None:
    path = tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{"joints": {}}]), encoding="utf-8")

    with pytest.raises(PoseValidationError):
        load_health_gait_json(path)

    path.write_text(
        json.dumps([{"frame": 1, "joints": None}, {"frame": 1, "joints": None}]),
        encoding="utf-8",
    )
    with pytest.raises(PoseValidationError):
        load_health_gait_json(path)


def test_load_health_gait_json_rejects_non_numeric_ankle(tmp_path: Path) -> None:
    path = tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json"
    path.parent.mkdir(parents=True)
    payload = [
        {
            "frame": 0,
            "joints": {"l_ankle": {"x": "bad", "y": 1.0}},
            "box": None,
        },
        {"frame": 1, "joints": None, "box": None},
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(PoseValidationError, match="l_ankle"):
        load_health_gait_json(path)


def test_health_gait_clip_keys_distinguish_clothing(tmp_path: Path) -> None:
    first = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json",
        seconds=2.0,
    )
    second = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WoJ_1_AlphaPose.json",
        seconds=2.0,
    )

    first_sequence = load_health_gait_json(first)
    second_sequence = load_health_gait_json(second)

    assert clip_key(
        first_sequence.participant_id,
        first_sequence.camera_position,
        first_sequence.walking_direction,
        first_sequence.trial_index,
    ) != clip_key(
        second_sequence.participant_id,
        second_sequence.camera_position,
        second_sequence.walking_direction,
        second_sequence.trial_index,
    )


def test_trim_missing_edges_removes_only_outer_frames(tmp_path: Path) -> None:
    path = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json",
        seconds=4.0,
        leading_null=15,
        trailing_null=10,
        missing_ankle=60,
    )
    sequence = load_health_gait_json(path)

    trimmed, removed = trim_missing_edges(sequence)

    assert removed == 25
    assert trimmed.n_frames == sequence.n_frames - 25
    assert trimmed.time_s[0] == pytest.approx(15 / 30)
    assert math.isnan(trimmed.values["RAnkle_y"][45])
    assert trimmed.missing_frac["RAnkle_y"] == pytest.approx(1 / trimmed.n_frames)


def test_evaluate_clip_runs_the_frozen_pipeline(tmp_path: Path) -> None:
    path = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json",
        seconds=20.0,
        gait_hz=1.0,
    )

    result = evaluate_clip(path, HealthGaitConfig(bootstrap_samples=0))

    assert result.status == "ok"
    assert result.cadence_steps_min == pytest.approx(120.0, abs=2.0)
    assert result.n_frames_source == 600
    assert result.n_frames_removed == 25
    assert result.source_duration_s == pytest.approx(20.0)
    assert result.analysis_duration_s == pytest.approx(19.1333, abs=0.001)
    assert result.left_missing_frac == 0.0


def test_evaluate_clip_uses_released_frame_span_for_duration(tmp_path: Path) -> None:
    path = write_health_gait_json(
        tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json",
        seconds=20.0,
        gait_hz=1.0,
        frame_stride=2,
    )

    result = evaluate_clip(path, HealthGaitConfig(bootstrap_samples=0))

    assert result.n_frames_source == 300
    assert result.source_duration_s == pytest.approx(599 / 30)
    assert result.analysis_duration_s == pytest.approx(572 / 30)


def test_evaluate_clips_fails_closed_on_a_missing_root(tmp_path: Path) -> None:
    with pytest.raises(StageError, match="pose root not found"):
        evaluate_clips(tmp_path / "missing")


def test_evaluate_clips_preserves_typed_clip_errors(tmp_path: Path) -> None:
    path = tmp_path / "PA000" / "UGS" / "WJ_1_AlphaPose.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{"joints": {}}]), encoding="utf-8")

    clips, errors = evaluate_clips(tmp_path)

    assert clips == ()
    assert len(errors) == 1
    assert errors[0].path == "PA000/UGS/WJ_1_AlphaPose.json"
    assert errors[0].stage == "ingest"
    assert "frame" in errors[0].reason


def test_aggregate_participant_speed_uses_median_of_accepted_clips() -> None:
    clips = [
        clip_result("PA001", "UGS", 100.0),
        clip_result("PA001", "UGS", 110.0, clothing="WoJ", direction=2),
        clip_result("PA001", "UGS", None, status="no_periodicity"),
        clip_result("PA001", "UGS", 120.0, clothing="WJ", direction=2),
        clip_result("PA001", "FGS", 80.0),
        clip_result("PA002", "UGS", 70.0),
        clip_result("PA002", "UGS", 90.0, direction=2),
    ]

    rows = aggregate_participant_speed(clips, "median")

    first = rows[0]
    assert (first.participant_id, first.speed) == ("PA001", "FGS")
    assert first.estimate_steps_min == 80.0
    assert first.n_clips == 1
    assert first.n_accepted == 1
    assert first.coverage == 1.0

    second = rows[1]
    assert (second.participant_id, second.speed) == ("PA001", "UGS")
    assert second.estimate_steps_min == 110.0
    assert second.n_clips == 4
    assert second.n_accepted == 3
    assert second.coverage == 0.75
    assert second.n_clothing == 2
    assert second.n_directions == 2


def test_attach_reference_joins_speed_specific_reference_and_age_band() -> None:
    rows = aggregate_participant_speed(
        [
            clip_result("PA001", "UGS", 100.0),
            clip_result("PA001", "FGS", 110.0),
            clip_result("PA002", "UGS", 80.0),
        ]
    )

    attached = attach_reference(rows, reference_frame())

    assert attached[0].reference_steps_min == 100.0
    assert attached[0].age_years == 25.0
    assert attached[0].age_band == "<40"
    assert attached[1].reference_steps_min == 90.0
    assert attached[1].age_band == "<40"
    assert attached[2].reference_steps_min == 80.0
    assert attached[2].age_band == "40-59"


def test_agreement_reports_mae_bias_loa_and_correlation() -> None:
    metrics = agreement(
        [100.0, 110.0, 120.0],
        [90.0, 100.0, 110.0],
        bootstrap_samples=200,
        seed=11,
    )

    assert isinstance(metrics, AgreementMetrics)
    assert metrics.n == 3
    assert metrics.mae_steps_min == pytest.approx(10.0)
    assert metrics.bias_steps_min == pytest.approx(10.0)
    assert metrics.loa_low_steps_min == pytest.approx(10.0)
    assert metrics.loa_high_steps_min == pytest.approx(10.0)
    assert metrics.pearson_r == pytest.approx(1.0)
    assert metrics.mae_ci_low_steps_min == pytest.approx(10.0)
    assert metrics.mae_ci_high_steps_min == pytest.approx(10.0)


def test_summarize_health_gait_marks_single_model_limits() -> None:
    summary, _clips = summarise_fixture()

    assert summary.n_clips == 8
    assert summary.n_clip_errors == 0
    assert summary.n_participants == 4
    assert summary.n_participant_speed == 8
    assert summary.n_usable_participant_speed == 8
    assert summary.metrics.overall.n == 8
    assert summary.metrics.by_speed["UGS"].n == 4
    assert summary.metrics.by_speed["FGS"].n == 4
    assert summary.metrics.by_age_band["<40"].n == 2
    assert summary.metrics.by_age_band["40-59"].n == 2
    assert summary.metrics.by_age_band["60-79"].n == 2
    assert summary.metrics.by_age_band[">=80"].n == 2
    assert summary.under_40_usable_units == 2
    assert summary.clip_duration_s.min_s == pytest.approx(4.0)
    assert summary.clip_duration_s.max_s == pytest.approx(4.0)
    assert summary.limitations.single_model is True
    assert summary.limitations.effective_sample_size == 1.0
    assert summary.limitations.fusion_executed is False
    assert summary.limitations.common_mode_executed is False
    assert summary.limitations.answers_rq4 is False
    assert summary.limitations.l4_evidence is False

    serialised = asdict(summary)
    for forbidden in (
        "folds",
        "t1",
        "t2",
        "overall_external_status",
        "fusion",
        "dataset_estimation",
    ):
        assert forbidden not in serialised


def test_render_appendix_markdown_includes_quality_and_provenance() -> None:
    summary, _clips = summarise_fixture()
    provenance = AppendixProvenance(
        run_id="run-123",
        git_commit="abc123",
        config_sha256="config-sha",
        pose_manifest_path="results/health_gait_appendix.pose_manifest.json",
        pose_manifest_sha256="pose-sha",
        source_hz=30.0,
        camera_view="unknown",
        calibration_status="not_applicable",
    )

    text = render_appendix_markdown(summary, provenance=provenance)

    assert "## 覆蓋率與資料品質" in text
    assert "Clip 讀取／管線錯誤 | 0" in text
    assert "## Provenance" in text
    assert "Git commit：`abc123`" in text
    assert "Config SHA256：`config-sha`" in text
    assert "Pose manifest：`results/health_gait_appendix.pose_manifest.json`" in text
    assert "SHA256 `pose-sha`" in text
    assert "MAE 95% CI (steps/min)" in text
    assert "Pearson r 95% CI" in text
    assert "Source rate：30 Hz" in text
    assert "LoA (steps/min)" in text
    assert "不能說這是 external validation 或臨床驗證" in text


def test_health_gait_config_defaults_match_the_frozen_toaga_config() -> None:
    config = HealthGaitConfig()

    assert asdict(config.preprocess) == asdict(PreprocessConfig())
    assert asdict(config.events) == asdict(EventConfig())
    assert asdict(config.preprocess) == asdict(FROZEN_PREPROCESS)
    assert asdict(config.events) == asdict(FROZEN_EVENTS)
    assert config.trim_missing_edges is True
    assert config.clip_aggregation == "median"
    with pytest.raises(ValueError):
        HealthGaitConfig(clip_aggregation="mode")
    with pytest.raises(ValueError):
        HealthGaitConfig(bootstrap_samples=10)
    with pytest.raises(ValueError):
        replace(config, bootstrap_seed=-1)
