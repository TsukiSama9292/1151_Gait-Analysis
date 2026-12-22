"""Tests for the visual asset registry and its QA gates."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from canonical_report import canonical_report_payload
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from gait_analysis import visuals as visuals_module
from gait_analysis.errors import StageError
from gait_analysis.report import report_from_payload
from gait_analysis.visuals import (
    VisualAsset,
    _png_size,
    _render_trust_boundary,
    _sha256,
    build_visual_assets,
    report_visual_expectations,
    synthetic_skeleton_fixture,
    validate_visual_registry,
    visual_registry_to_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "deck_numbers.json"
SECTIONS = (
    "older_adults",
    "why_trust",
    "before_after",
    "timeline",
    "questions",
    "data",
    "methods",
    "accuracy",
    "reliability",
    "robustness",
    "calibration",
    "weights",
    "positioning",
    "checklist",
    "limitations",
    "conclusion",
    "references",
    "backup_thresholds",
    "backup_glossary",
)
EXTRA_VISUAL_IDS = {
    "cover_camera_view",
}
REQUIRED_A_VISUALS = {
    "mae_dot_plot",
    "per_subject_errors",
    "calibration_bins",
    "reliability_ranking",
    "coverage_curve",
    "stress_window_summary",
    "transport_dumbbell",
    "dataset_readiness_matrix",
    "model_disagreement",
    "calibration_intervals_80",
    "calibration_per_participant",
    "calibration_tradeoff_80_90",
    "weight_simplex_grid",
    "weight_oof_comparison",
}
REQUIRED_B_VISUALS = {
    "methods_evolution",
    "three_act_map",
    "before_after_comparison",
    "calibration_loo_diagram",
    "positioning_comparison",
    "trust_boundary",
    "trust_checklist",
    "glossary_panel",
}
REQUIRED_C_VISUALS = {"synthetic_skeleton"}


def _asset_root(tmp_path: Path) -> Path:
    return tmp_path / "visuals"


def _make_png(tmp_path: Path) -> Path:
    path = _asset_root(tmp_path) / "panel.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_trust_boundary(path)
    return path


def _asset(tmp_path: Path, section: str) -> dict[str, object]:
    path = _make_png(tmp_path)
    return {
        "id": f"asset_{section}",
        "section": section,
        "type": "data_structure" if section != "accuracy" else "data_chart",
        "source": "results/deck_numbers.json#test",
        "license": "repo-internal",
        "sha256": _sha256(path),
        "alt_text": "A test visual with a specific trend and a key number.",
        "synthetic": False,
        "path": str(path.relative_to(tmp_path)),
        "caption": "Test caption",
        "n": 3 if section == "accuracy" else None,
        "count_label": "participants" if section == "accuracy" else None,
        "units": "steps/min" if section == "accuracy" else "無量測單位",
        "takeaway": "Test takeaway" if section == "accuracy" else None,
        "width_px": _png_size(path)[0],
        "height_px": _png_size(path)[1],
        "contains_identifiable_media": False,
    }


def _payload(tmp_path: Path) -> dict[str, object]:
    report = tmp_path / "deck_numbers.json"
    if not report.exists():
        report.write_text("{}\n", encoding="utf-8")
    return {
        "visuals_git_commit": "a" * 40,
        "visuals_git_dirty": False,
        "uv_lock_sha256": "c" * 64,
        "source_report_run_id": "run-visuals",
        "source_report_git_commit": "d" * 40,
        "generated_at_utc": "2026-12-04T00:00:00+00:00",
        "source_report_sha256": _sha256(report),
        "source_report_path": "deck_numbers.json",
        "assets": [_asset(tmp_path, section) for section in SECTIONS],
    }


def _validate(payload: dict[str, object], tmp_path: Path, **kwargs: object) -> None:
    validate_visual_registry(
        payload,
        repo_root=tmp_path,
        asset_root=_asset_root(tmp_path),
        **kwargs,
    )


def test_visual_sources_use_no_gate_abbreviations() -> None:
    """User-facing chart text must not burn G/S/T codes or sequel framing (D10)."""
    source = (REPO_ROOT / "src" / "gait_analysis" / "visuals.py").read_text(encoding="utf-8")
    # Internal gate lookups use _gate(report.gates, "G1") style keys; only
    # rendered literals matter, so scan quoted strings drawn on figures.
    offenders = [
        match.group(0)
        for match in re.finditer(r'"[^"\n]*\b(G[1-4]|S[1-3]|T[1-3])\b[^"\n]*"', source)
        if match.group(0) not in ('"G1"', '"G2"', '"G3"', '"G4"')
    ]
    assert offenders == []
    assert "第二次" not in source


def test_valid_registry_covers_every_content_section(tmp_path: Path) -> None:
    _validate(
        _payload(tmp_path),
        tmp_path,
        expected_source_run_id="run-visuals",
        expected_source_report_sha256=_sha256(tmp_path / "deck_numbers.json"),
    )


def test_registry_requires_every_content_section(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"] = [
        asset
        for asset in payload["assets"]
        if asset["section"] != "conclusion"  # type: ignore[index]
    ]

    with pytest.raises(StageError, match="content sections without a visual: conclusion"):
        _validate(payload, tmp_path)


def test_registry_rejects_dirty_run(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["visuals_git_dirty"] = True

    with pytest.raises(StageError, match="dirty tree"):
        _validate(payload, tmp_path)


def test_registry_rejects_wrong_run_id(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="run_id does not match"):
        _validate(payload, tmp_path, expected_source_run_id="other-run")


def test_registry_rejects_wrong_source_report_hash(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="source report hash does not match"):
        _validate(payload, tmp_path, expected_source_report_sha256="e" * 64)


def test_registry_verifies_recorded_source_report(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    report = tmp_path / "deck_numbers.json"

    _validate(payload, tmp_path, expected_source_report_path=report)

    payload["source_report_sha256"] = "f" * 64
    with pytest.raises(StageError, match="source report hash does not match the recorded file"):
        _validate(payload, tmp_path, expected_source_report_path=report)


def test_registry_rejects_missing_or_mismatched_source_report_path(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    report = tmp_path / "deck_numbers.json"

    del payload["source_report_path"]
    with pytest.raises(StageError, match="missing source_report_path"):
        _validate(payload, tmp_path, expected_source_report_path=report)

    payload["source_report_path"] = "../outside.json"
    with pytest.raises(StageError, match="source report path is outside the repository"):
        _validate(payload, tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("alt_text", " ", "non-string or empty alt_text"),
        ("license", "unknown", "unknown license"),
        ("contains_identifiable_media", True, "identifiable media"),
        ("source", "", "non-string or empty source"),
        ("source", None, "non-string or empty source"),
        ("caption", None, "non-string or empty caption"),
        ("id", None, "non-string or empty id"),
    ),
)
def test_registry_rejects_unsafe_or_untraceable_assets(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0][field] = value  # type: ignore[index]

    with pytest.raises(StageError, match=message):
        _validate(payload, tmp_path)


def test_registry_rejects_missing_file(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["path"] = "visuals/missing.png"  # type: ignore[index]

    with pytest.raises(StageError, match="file is missing"):
        _validate(payload, tmp_path)


def test_registry_rejects_path_outside_repository(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["path"] = str(tmp_path.parent / "outside.png")  # type: ignore[index]

    with pytest.raises(StageError, match="outside the repository"):
        _validate(payload, tmp_path)


def test_registry_rejects_path_outside_asset_root(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    other = tmp_path / "other.png"
    _render_trust_boundary(other)
    payload["assets"][0]["path"] = "other.png"  # type: ignore[index]

    with pytest.raises(StageError, match="outside the asset output directory"):
        _validate(payload, tmp_path)


def test_registry_rejects_asset_under_data_directory(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    data_png = tmp_path / "data" / "panel.png"
    data_png.parent.mkdir(parents=True, exist_ok=True)
    _render_trust_boundary(data_png)
    payload["assets"][0]["path"] = "data/panel.png"  # type: ignore[index]
    payload["assets"][0]["sha256"] = _sha256(data_png)  # type: ignore[index]
    payload["assets"][0]["width_px"] = _png_size(data_png)[0]  # type: ignore[index]
    payload["assets"][0]["height_px"] = _png_size(data_png)[1]  # type: ignore[index]

    with pytest.raises(StageError, match="sensitive data directory"):
        validate_visual_registry(
            payload,
            repo_root=tmp_path,
            asset_root=tmp_path,
        )


def test_registry_rejects_stale_hash(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["sha256"] = "0" * 64  # type: ignore[index]

    with pytest.raises(StageError, match="stale SHA256"):
        _validate(payload, tmp_path)


def test_registry_rejects_stale_dimensions(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["width_px"] = 1  # type: ignore[index]

    with pytest.raises(StageError, match="stale dimensions"):
        _validate(payload, tmp_path)


def test_registry_rejects_unknown_report_visual_ids(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="unknown visual assets: missing_chart"):
        _validate(payload, tmp_path, expected_visual_ids=("missing_chart",))


def test_registry_section_map_also_requires_the_asset(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="unknown visual assets: missing_chart"):
        _validate(
            payload,
            tmp_path,
            expected_visual_sections={"missing_chart": ("methods",)},
        )


def test_registry_rejects_duplicate_asset_id(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"].append(copy.deepcopy(payload["assets"][0]))  # type: ignore[index]

    with pytest.raises(StageError, match="id is duplicated"):
        _validate(payload, tmp_path)


def test_registry_rejects_visual_in_wrong_section(tmp_path: Path) -> None:
    payload = _payload(tmp_path)

    with pytest.raises(StageError, match="is in section accuracy"):
        _validate(
            payload,
            tmp_path,
            expected_visual_sections={"asset_accuracy": ("why_trust",)},
        )


def test_data_chart_requires_n_units_and_takeaway(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    results = next(asset for asset in payload["assets"] if asset["section"] == "accuracy")  # type: ignore[index]
    results["units"] = None

    with pytest.raises(StageError, match="no units"):
        _validate(payload, tmp_path)


def test_data_chart_requires_an_explicit_count_label(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    results = next(asset for asset in payload["assets"] if asset["section"] == "accuracy")  # type: ignore[index]
    results["count_label"] = None

    with pytest.raises(StageError, match="has no count label"):
        _validate(payload, tmp_path)


def test_non_data_visual_must_not_claim_a_count_label(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    schematic = next(asset for asset in payload["assets"] if asset["section"] == "methods")  # type: ignore[index]
    schematic["count_label"] = "participants"

    with pytest.raises(StageError, match="must not claim a count label"):
        _validate(payload, tmp_path)


def test_non_data_visual_requires_units(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    schematic = next(asset for asset in payload["assets"] if asset["section"] == "methods")  # type: ignore[index]
    schematic["units"] = None

    with pytest.raises(StageError, match="has no units"):
        _validate(payload, tmp_path)


def test_schematic_must_not_claim_a_sample_size(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    schematic = next(asset for asset in payload["assets"] if asset["section"] == "methods")  # type: ignore[index]
    schematic["n"] = 4
    schematic["units"] = "items"

    with pytest.raises(StageError, match="must not claim a sample size"):
        _validate(payload, tmp_path)


def test_synthetic_asset_must_be_marked_illustrative(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["assets"][0]["synthetic"] = True  # type: ignore[index]

    with pytest.raises(StageError, match="not marked illustrative"):
        _validate(payload, tmp_path)


def test_synthetic_asset_rejects_english_only_illustrative_marker(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    asset = payload["assets"][0]  # type: ignore[index]
    asset["synthetic"] = True
    asset["alt_text"] = "Illustrative diagram of a generic gait pipeline without participant data."
    asset["caption"] = "Illustrative diagram"

    with pytest.raises(StageError, match="not marked illustrative"):
        _validate(payload, tmp_path)


def test_registry_payload_is_json_serializable(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    encoded = json.dumps(payload)
    restored = json.loads(encoded)

    _validate(restored, tmp_path)
    assert restored == payload


def test_png_size_reads_rendered_figure(tmp_path: Path) -> None:
    path = _make_png(tmp_path)

    assert _png_size(path) == (2000, 1125)


def test_synthetic_skeleton_fixture_is_deterministic_and_distinct() -> None:
    phases = [synthetic_skeleton_fixture(index) for index in (0, 1, 2)]

    assert all(phase.shape == (14, 2) for phase in phases)
    assert (phases[0] == synthetic_skeleton_fixture(0)).all()
    assert not (phases[0] == phases[1]).all()
    assert not (phases[1] == phases[2]).all()
    assert not (phases[0] == phases[2]).all()


def test_synthetic_skeleton_fixture_rejects_unknown_phase() -> None:
    with pytest.raises(StageError, match="phase must be 0, 1, or 2"):
        synthetic_skeleton_fixture(3)


def test_payload_copy_is_not_mutated_by_validation(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    original = copy.deepcopy(payload)

    _validate(payload, tmp_path)

    assert payload == original


def test_registry_accepts_only_declared_repo_relative_ignored_paths(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["dirty_check_ignored_paths"] = ["results/deck_numbers.json"]
    _validate(payload, tmp_path)

    payload["dirty_check_ignored_paths"] = ["src/gait_analysis/manifest.py"]
    with pytest.raises(StageError, match="not a declared chain output"):
        _validate(payload, tmp_path)

    payload["dirty_check_ignored_paths"] = ["../outside.txt"]
    with pytest.raises(StageError, match="repo-relative paths"):
        _validate(payload, tmp_path)


def _report_payload() -> dict:
    """Assemble the canonical report payload from the committed artefacts."""

    return canonical_report_payload()


def _write_report(path: Path) -> dict:
    payload = _report_payload()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def test_build_visual_assets_renders_every_report_visual(tmp_path: Path) -> None:
    report_path = tmp_path / "results" / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    out_dir = tmp_path / "visuals"

    registry = build_visual_assets(
        report,
        out_dir=out_dir,
        repo_root=tmp_path,
        generated_at_utc="2026-12-04T00:00:00+00:00",
        source_report_sha256=_sha256(report_path),
        source_report_path=report_path,
        visuals_git_commit="a" * 40,
        visuals_git_dirty=False,
        uv_lock_sha256="c" * 64,
    )

    registry_payload = visual_registry_to_payload(registry)
    referenced = {visual_id for section in report.sections for visual_id in section.visual_ids}
    expected_ids, expected_sections = report_visual_expectations(report)
    validate_visual_registry(
        registry_payload,
        repo_root=tmp_path,
        asset_root=out_dir,
        expected_source_run_id=report.provenance.run_id,
        expected_source_report_sha256=_sha256(report_path),
        expected_source_report_path=report_path,
        expected_visual_ids=expected_ids,
        expected_visual_sections=expected_sections,
    )
    registered = {asset.id for asset in registry.assets}
    assert referenced <= registered
    assert registered >= REQUIRED_A_VISUALS
    assert registered >= REQUIRED_B_VISUALS
    assert registered >= REQUIRED_C_VISUALS
    assert registered == referenced | EXTRA_VISUAL_IDS
    # Assets own one primary section but may be reused by other deck sections,
    # so section coverage is a property of the report, not of ownership.
    owned_sections = {asset.section for asset in registry.assets}
    used_sections = {section.name for section in report.sections if section.visual_ids}
    # 參考文獻頁只放書目，不配圖。
    assert used_sections == set(SECTIONS) - {"references"}
    assert owned_sections <= set(SECTIONS) | {"cover"}
    for asset in registry.assets:
        assert asset.units is not None and asset.units.strip(), asset.id
        assert asset.takeaway is not None and asset.takeaway.strip(), asset.id
        if asset.type == "data_chart":
            assert abs(asset.width_px / asset.height_px - 16 / 9) < 0.01, asset.id
        else:
            assert asset.n is None and asset.count_label is None, asset.id
    for asset in registry.assets:
        copy = " ".join(text for text in (asset.alt_text, asset.caption, asset.takeaway) if text)
        assert "例 例" not in copy, asset.id
        assert "步／分鐘 超過" not in copy, asset.id
        assert re.search(r"參與者 \d{2}的", copy) is None, asset.id
        assert "為 參與者" not in copy, asset.id
    subject = next(asset for asset in registry.assets if asset.id == "per_subject_errors")
    assert "最差為參與者" in subject.takeaway
    transport = next(asset for asset in registry.assets if asset.id == "transport_dumbbell")
    assert "跨相機覆蓋率 62.5% 低於目標 80%" in transport.takeaway
    assert registry_payload["dirty_check_ignored_paths"] == []
    before_after = next(asset for asset in registry.assets if asset.id == "before_after_comparison")
    before_after_copy = " ".join(
        text
        for text in (before_after.alt_text, before_after.caption, before_after.takeaway)
        if text
    )
    assert "結案" not in before_after_copy
    assert "提案與期末階段對照" in before_after.alt_text
    assert "提案與期末階段對照" in before_after.caption
    assert "2026-12-05 進入校準與最終報告" in before_after.alt_text
    three_act = next(asset for asset in registry.assets if asset.id == "three_act_map")
    three_act_copy = " ".join(
        text for text in (three_act.alt_text, three_act.caption, three_act.takeaway) if text
    )
    assert "診斷" not in three_act_copy
    assert "檢視問題與轉向" in three_act.alt_text
    cover = next(asset for asset in registry.assets if asset.id == "cover_camera_view")
    assert "不同視角不能混成同一個數字" in cover.takeaway
    ranking = next(asset for asset in registry.assets if asset.id == "reliability_ranking")
    assert ranking.type == "data_chart"
    assert ranking.n == len(report.reliability.points)
    assert ranking.n == report.reliability.n_predictions
    for visual_id in (
        "cover_camera_view",
        "glossary_panel",
        "methods_evolution",
        "positioning_comparison",
        "synthetic_skeleton",
        "before_after_comparison",
        "three_act_map",
        "calibration_loo_diagram",
        "trust_boundary",
    ):
        asset = next(asset for asset in registry.assets if asset.id == visual_id)
        assert asset.synthetic is True
        assert asset.n is None and asset.count_label is None
        assert asset.units is not None and asset.units.strip()
        assert "示意" in f"{asset.alt_text} {asset.caption}"
        assert "Illustrative" not in f"{asset.alt_text} {asset.caption}"


class RenderedVisual(NamedTuple):
    """一張圖的圖內文字、圖題右緣佔畫布寬度的比例，以及登記資料。"""

    text: str
    title_right_edge: float
    asset: VisualAsset


@pytest.fixture(scope="module")
def rendered_visuals(tmp_path_factory: pytest.TempPathFactory) -> dict[str, RenderedVisual]:
    """依圖的識別名稱列出實際畫出的圖；文字與圖題位置都從圖物件讀出。"""

    root = tmp_path_factory.mktemp("rendered-visuals")
    report_path = root / "deck_numbers.json"
    report = report_from_payload(_write_report(report_path))
    measured: dict[str, tuple[str, float]] = {}
    save = visuals_module._save

    def capture(fig: Any, path: Path, **kwargs: Any) -> None:
        save(fig, path, **kwargs)
        renderer = FigureCanvasAgg(fig).get_renderer()
        items = fig.findobj(Text)
        titles = {fig.get_suptitle()} | {
            ax.get_title(loc=loc) for ax in fig.axes for loc in ("left", "center", "right")
        }
        right_edge = max(
            (
                item.get_window_extent(renderer).x1
                for item in items
                if item.get_text() and item.get_text() in titles
            ),
            default=0.0,
        )
        measured[path.name] = (
            "\n".join(item.get_text() for item in items),
            right_edge / fig.bbox.x1,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(visuals_module, "_save", capture)
        registry = build_visual_assets(
            report,
            out_dir=root / "visuals",
            repo_root=root,
            generated_at_utc="2026-12-04T00:00:00+00:00",
            source_report_sha256=_sha256(report_path),
            source_report_path=report_path,
            visuals_git_commit="a" * 40,
            visuals_git_dirty=False,
            uv_lock_sha256="c" * 64,
        )
    return {
        asset.id: RenderedVisual(*measured[Path(asset.path).name], asset)
        for asset in registry.assets
    }


def test_figure_titles_stay_inside_the_canvas(
    rendered_visuals: dict[str, RenderedVisual],
) -> None:
    clipped = {
        visual_id: round(visual.title_right_edge, 2)
        for visual_id, visual in rendered_visuals.items()
        if visual.title_right_edge > 1
    }
    assert clipped == {}


def test_confidence_charts_run_from_most_to_least_confident(
    rendered_visuals: dict[str, RenderedVisual],
) -> None:
    bins = report_from_payload(_report_payload()).reliability.bins
    predicted_errors = [item.sigma_median_steps_min for item in bins]
    # 預測誤差越大代表越沒信心；分箱依預測誤差遞增，所以信心由高到低。
    assert predicted_errors == sorted(predicted_errors)

    figure, _, asset = rendered_visuals["calibration_bins"]
    assert "信心分數分箱（由高到低）" in figure
    assert "最低信心箱誤差中位數 15.05 步／分鐘" in figure
    assert "最高信心" not in figure
    assert "信心由高到低" in asset.alt_text
    assert "信心最低的第 5 箱為 15.05 步／分鐘" in asset.takeaway

    figure, _, asset = rendered_visuals["reliability_ranking"]
    assert "0 最有信心，100 最沒信心" in figure
    assert "0 最有信心，100 最沒信心" in asset.alt_text


def test_model_disagreement_chart_discloses_how_the_clip_was_chosen(
    rendered_visuals: dict[str, RenderedVisual],
) -> None:
    figure, _, asset = rendered_visuals["model_disagreement"]
    for text in (figure, asset.alt_text, asset.caption, asset.takeaway):
        assert "模型分歧最大的片段" in text


def test_calibration_charts_name_the_estimate_behind_the_intervals(
    rendered_visuals: dict[str, RenderedVisual],
) -> None:
    report = report_from_payload(_report_payload())
    detectron = next(row for row in report.methods if row.method == "B3")
    detectron_errors = {
        row.participant_id: row.abs_error_steps_min for row in detectron.subject_errors
    }
    intervals = report.calibration.primary.target(0.8).intervals
    assert {item.participant_id: item.abs_error_steps_min for item in intervals} == pytest.approx(
        detectron_errors
    )

    for visual_id in (
        "calibration_intervals_80",
        "calibration_per_participant",
        "calibration_tradeoff_80_90",
    ):
        figure, _, asset = rendered_visuals[visual_id]
        for text in (figure, asset.alt_text, asset.caption, asset.takeaway):
            assert "Detectron" in text, visual_id
    assert "平均寬度" in rendered_visuals["calibration_intervals_80"].asset.caption
    assert "Detectron 的 80% 區間" in rendered_visuals["before_after_comparison"].text


def test_readiness_matrix_labels_health_and_gait_by_its_age_profile(
    rendered_visuals: dict[str, RenderedVisual],
) -> None:
    appendix = json.loads(
        (REPO_ROOT / "results" / "health_gait_appendix.json").read_text(encoding="utf-8")
    )
    age = appendix["confounds"]["age"]
    assert age["under_40_units"] / age["n_usable_units"] > 0.9

    figure, _, asset = rendered_visuals["dataset_readiness_matrix"]
    assert "Health & Gait\n公開步態資料集\n（年齡分布偏年輕）" in figure
    assert "Health & Gait 公開步態資料集（年齡分布偏年輕）" in asset.alt_text
    assert "TOAGA 高齡者步態公開資料集" in asset.alt_text


def test_build_visual_assets_rejects_dirty_report(tmp_path: Path) -> None:
    report_path = tmp_path / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    dirty = replace(report, provenance=replace(report.provenance, git_dirty=True))

    with pytest.raises(StageError, match="dirty report run"):
        build_visual_assets(
            dirty,
            out_dir=tmp_path / "visuals",
            repo_root=tmp_path,
            generated_at_utc="2026-12-04T00:00:00+00:00",
            source_report_sha256=_sha256(report_path),
            source_report_path=report_path,
            visuals_git_commit="a" * 40,
            visuals_git_dirty=False,
            uv_lock_sha256="c" * 64,
        )


def test_build_visual_assets_rejects_non_canonical_report(tmp_path: Path) -> None:
    report_path = tmp_path / "deck_numbers.json"
    payload = _write_report(report_path)
    report = report_from_payload(payload)
    exploratory = replace(
        report,
        provenance=replace(report.provenance, artifact_role="failed_debug"),
    )

    with pytest.raises(StageError, match="canonical report run"):
        build_visual_assets(
            exploratory,
            out_dir=tmp_path / "visuals",
            repo_root=tmp_path,
            generated_at_utc="2026-12-04T00:00:00+00:00",
            source_report_sha256=_sha256(report_path),
            source_report_path=report_path,
            visuals_git_commit="a" * 40,
            visuals_git_dirty=False,
            uv_lock_sha256="c" * 64,
        )


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_REGISTRY_PATH = REPOSITORY_ROOT / "results" / "visual_assets.json"
COMMITTED_REPORT_PATH = REPOSITORY_ROOT / "results" / "deck_numbers.json"

# 人讀視覺中繼資料只允許專有名詞、資料集／檔名與單位拼法出現拉丁字母。
ALLOWED_LATIN_TOKENS = {
    "AlphaPose",
    "Detectron",
    "OpenPose",
    "Xsens",
    "TOAGA",
    "Health",
    "Gait",
    "OptoGait",
    "Videos.zip",
    "steps",
    "min",
}
ABBREVIATION_RE = re.compile(r"(?<![A-Za-z])(?:MAE|CI|IQR|ESS|GA|OOF|n=|rho)(?![A-Za-z])")
INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d+(?![A-Za-z0-9])")
ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")


def _committed_registry() -> dict[str, object]:
    return json.loads(COMMITTED_REGISTRY_PATH.read_text(encoding="utf-8"))


def test_committed_visual_registry_is_complete_and_traceable() -> None:
    payload = _committed_registry()
    report = report_from_payload(json.loads(COMMITTED_REPORT_PATH.read_text(encoding="utf-8")))
    expected_ids, expected_sections = report_visual_expectations(report)

    validate_visual_registry(
        payload,
        repo_root=REPOSITORY_ROOT,
        asset_root=REPOSITORY_ROOT / "results" / "visuals",
        expected_source_run_id=report.provenance.run_id,
        expected_source_report_sha256=_sha256(COMMITTED_REPORT_PATH),
        expected_source_report_path="results/deck_numbers.json",
        expected_visual_ids=expected_ids,
        expected_visual_sections=expected_sections,
        require_clean=True,
    )
    assets = payload["assets"]
    assert isinstance(assets, list)
    assert len(assets) == 24
    assert len({asset["id"] for asset in assets}) == 24
    assert len({asset["path"] for asset in assets}) == 24
    assert {asset["id"] for asset in assets} == set(expected_ids) | EXTRA_VISUAL_IDS
    for asset in assets:
        assert len(asset["alt_text"].strip()) >= 20, asset["id"]
        assert len(asset["caption"].strip()) >= 4, asset["id"]
        assert asset["source"].strip(), asset["id"]
        assert asset["license"] == "repo-internal", asset["id"]
        assert asset["contains_identifiable_media"] is False, asset["id"]
        assert isinstance(asset["units"], str) and asset["units"].strip(), asset["id"]
        assert isinstance(asset["takeaway"], str) and asset["takeaway"].strip(), asset["id"]
        if asset["type"] == "data_chart":
            assert isinstance(asset["n"], int) and asset["n"] >= 1, asset["id"]
            assert asset["count_label"].strip(), asset["id"]
            assert asset["takeaway"].strip(), asset["id"]
            assert asset["synthetic"] is False, asset["id"]
        else:
            assert asset["n"] is None, asset["id"]
            assert asset["count_label"] is None, asset["id"]
        if asset["synthetic"]:
            marker_text = f"{asset['alt_text']} {asset['caption']}"
            assert "示意" in marker_text, asset["id"]
            assert "Illustrative" not in marker_text, asset["id"]
    assert {asset["id"] for asset in assets if asset["synthetic"]} == {
        "before_after_comparison",
        "calibration_loo_diagram",
        "cover_camera_view",
        "glossary_panel",
        "methods_evolution",
        "positioning_comparison",
        "synthetic_skeleton",
        "three_act_map",
        "trust_boundary",
    }
    by_id = {asset["id"]: asset for asset in assets}
    assert by_id["model_disagreement"]["count_label"] == "模型數"
    assert by_id["calibration_bins"]["count_label"] == "預測筆數"
    assert by_id["weight_simplex_grid"]["count_label"] == "網格點數"


def test_committed_visual_copy_is_traditional_chinese_without_codes_or_abbreviations() -> None:
    payload = _committed_registry()
    assets = payload["assets"]
    assert isinstance(assets, list)
    for asset in assets:
        text = " ".join(str(asset[key] or "") for key in ("alt_text", "caption", "takeaway"))
        assert "受試者" not in text, asset["id"]
        assert "病患" not in text, asset["id"]
        assert "Future external" not in text, asset["id"]
        assert "Illustrative" not in text, asset["id"]
        assert ABBREVIATION_RE.search(text) is None, (asset["id"], text)
        assert INTERNAL_CODE_RE.search(text) is None, (asset["id"], text)
        assert EMOJI_RE.search(text) is None, asset["id"]
        tokens = set(ASCII_TOKEN_RE.findall(text))
        unknown = tokens - ALLOWED_LATIN_TOKENS
        assert not unknown, (asset["id"], sorted(unknown))
    readiness = next(asset for asset in assets if asset["id"] == "dataset_readiness_matrix")
    assert "未來外部資料集" in readiness["alt_text"]
    assert "未來外部資料集" in readiness["takeaway"]
    assert "： " not in readiness["alt_text"]
    assert "、 " not in readiness["alt_text"]
    assert "：" in readiness["alt_text"]
    before_after = next(asset for asset in assets if asset["id"] == "before_after_comparison")
    before_after_copy = " ".join(
        str(before_after[key] or "") for key in ("alt_text", "caption", "takeaway")
    )
    assert "結案" not in before_after_copy
    assert "提案與期末階段對照" in before_after["alt_text"]
    assert "提案與期末階段對照" in before_after["caption"]
    assert "2026-12-05 進入校準與最終報告" in before_after["alt_text"]
    three_act = next(asset for asset in assets if asset["id"] == "three_act_map")
    three_act_copy = " ".join(
        str(three_act[key] or "") for key in ("alt_text", "caption", "takeaway")
    )
    assert "診斷" not in three_act_copy
    assert "檢視問題與轉向" in three_act["alt_text"]
    cover = next(asset for asset in assets if asset["id"] == "cover_camera_view")
    assert "不同視角不能混成同一個數字" in cover["takeaway"]
    transport = next(asset for asset in assets if asset["id"] == "transport_dumbbell")
    assert "跨相機覆蓋率 62.5% 低於目標 80%" in transport["takeaway"]


BANNED_OVERCLAIMS = ("首創", "第一個", "據我們所知", "率先", "前所未有")


def test_committed_visual_metadata_has_no_overclaiming_wording() -> None:
    payload = _committed_registry()
    assets = payload["assets"]
    assert isinstance(assets, list)
    for asset in assets:
        text = " ".join(str(asset[key] or "") for key in ("alt_text", "caption", "takeaway"))
        for phrase in BANNED_OVERCLAIMS:
            assert phrase not in text, (asset["id"], phrase)
