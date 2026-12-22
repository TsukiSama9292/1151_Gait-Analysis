"""Tests for the themed deck builder and its QA gates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from canonical_report import canonical_report
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

from gait_analysis.deck import (
    DEFAULT_IDENTITY,
    audit_deck,
    audit_pdf_sections,
    build_deck,
    build_slide_plan,
    read_pdf_page_count,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import sha256_file
from gait_analysis.report import (
    CANONICAL_DECK_LAYOUT,
    CANONICAL_PAGE_PLAN,
    CONTENT_SECTIONS,
    SECTION_TITLES,
    DeckPagePlan,
    NumberRecord,
    Provenance,
    Section,
    SourceRef,
    TocEntry,
    assign_toc_pages,
    format_number,
    report_from_payload,
)
from gait_analysis.speaker_script import script_section_lines
from gait_analysis.visuals import VisualAsset, VisualRegistry, registry_from_payload

PDF_TOOLS = ("soffice", "pdfinfo", "pdftotext")
requires_pdf_tools = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in PDF_TOOLS),
    reason="PDF rendering/QA tools are not installed",
)


PAGE_PLAN = CANONICAL_PAGE_PLAN
TOTAL_PAGES = PAGE_PLAN.total_pages
RUN_ID = "run-deck-test"
CODE_COMMIT = "a" * 40
UV_LOCK_SHA256 = "c" * 64
REPORT_SHA256 = "f" * 64
REPORT_PATH = "results/deck_numbers.json"
VISUALS_PATH = "results/visual_assets.json"
REPO_ROOT = Path(__file__).resolve().parents[1]

# One asset per canonical layout slot. Reused ids are listed once.
ASSET_SECTIONS = {
    "cover_camera_view": "cover",
    "synthetic_skeleton": "older_adults",
    "methods_evolution": "methods",
    "model_disagreement": "why_trust",
    "per_subject_errors": "accuracy",
    "before_after_comparison": "before_after",
    "three_act_map": "timeline",
    "dataset_readiness_matrix": "data",
    "mae_dot_plot": "accuracy",
    "reliability_ranking": "reliability",
    "calibration_bins": "reliability",
    "coverage_curve": "limitations",
    "transport_dumbbell": "robustness",
    "stress_window_summary": "robustness",
    "trust_boundary": "conclusion",
    "positioning_comparison": "positioning",
    "calibration_loo_diagram": "questions",
    "calibration_intervals_80": "calibration",
    "calibration_per_participant": "backup_thresholds",
    "calibration_tradeoff_80_90": "calibration",
    "weight_simplex_grid": "weights",
    "weight_oof_comparison": "weights",
    "trust_checklist": "checklist",
    "glossary_panel": "backup_glossary",
}
DATA_CHART_IDS = {
    "model_disagreement",
    "dataset_readiness_matrix",
    "mae_dot_plot",
    "per_subject_errors",
    "calibration_bins",
    "reliability_ranking",
    "coverage_curve",
    "stress_window_summary",
    "transport_dumbbell",
    "calibration_intervals_80",
    "calibration_per_participant",
    "calibration_tradeoff_80_90",
    "weight_simplex_grid",
    "weight_oof_comparison",
}
VISUALS_BY_SECTION = {
    "cover": ("cover_camera_view",),
    "toc": (),
    "older_adults": ("synthetic_skeleton",),
    "why_trust": ("model_disagreement", "per_subject_errors"),
    "before_after": ("before_after_comparison",),
    "timeline": ("three_act_map",),
    "questions": ("calibration_loo_diagram",),
    "data": ("dataset_readiness_matrix",),
    "methods": ("methods_evolution",),
    "accuracy": ("mae_dot_plot", "per_subject_errors"),
    "reliability": ("reliability_ranking", "calibration_bins"),
    "robustness": ("transport_dumbbell", "stress_window_summary"),
    "calibration": ("calibration_intervals_80", "calibration_tradeoff_80_90"),
    "weights": ("weight_oof_comparison", "weight_simplex_grid"),
    "positioning": ("positioning_comparison",),
    "checklist": ("trust_checklist",),
    "limitations": ("coverage_curve",),
    "conclusion": ("trust_boundary",),
    "references": (),
    "closing": (),
    "backup_thresholds": ("calibration_per_participant",),
    "backup_glossary": ("glossary_panel",),
}
SECTION_CONTENT = {
    "cover": ("從姿勢估計到步態測量",),
    "toc": (),
    "older_adults": (
        "高齡者步態與步頻：步頻是每分鐘步數，是行動能力的核心時序量。",
        "從影片到步頻：解碼、姿勢估計、追蹤、步態事件與聚合，每個階段都會引入誤差。",
    ),
    "why_trust": (
        "同一個動作，不同模型可能給出不同步頻。",
        "平均誤差會藏住個體與條件差異。",
    ),
    "before_after": (
        "提案時追求模型排名，期末階段改問可信邊界。",
        "負面結果與未執行項目都保留在交付物裡。",
    ),
    "timeline": (
        "提案到期末階段的三階段時間線。",
        "失敗與未執行項目都如實寫在限制裡。",
    ),
    "questions": (
        "問題一：哪個模型比較準？",
        "問題二：信心分數能不能預測誤差？",
        "問題三：換條件、換相機還成立嗎？",
        "問題四：不確定性怎麼變成可檢查的區間？",
    ),
    "data": (
        "TOAGA 公開高齡者步態資料集，以 Xsens 慣性量測作為參考。",
        "Health & Gait 只有單一姿勢模型，不能當完整外部驗證。",
    ),
    "methods": (
        "分析單位為參與者層級；參與者分割在建模前凍結。",
        "可重現管線：每個階段有型別邊界與執行紀錄。",
        "四層方法：資料單位、可重現管線、不確定性與邊界檢查。",
    ),
    "accuracy": (
        "本研究方法 1.23 步／分鐘；替代方法 9.93 步／分鐘。",
        "前三名差距小於個體差異，排名不是穩定結論。",
    ),
    "reliability": (
        "信心分數可以排序誤差，但不能保證校準或高覆蓋。",
        "低不確定度不等於答案正確。",
    ),
    "robustness": (
        "換條件就換排名；跨相機外推不被支持。",
        "共同失效與視窗長度界定可報告的邊界。",
    ),
    "calibration": (
        "低目標與高目標共形區間分開報告命中與寬度。",
        "命中達標但區間太寬，判定為校準有效但太寬。",
    ),
    "weights": (
        "固定權重、格子搜尋與基因演算法都是負面結果。",
        "權重探索只作探索性次要分析。",
    ),
    "positioning": (
        "既有影像步態研究已使用姿勢模型信心分數、跨模型比較與不確定性量化。",
        "本研究關注的是組合、共同失效與停止條件，不宣稱這些概念由我們提出。",
    ),
    "checklist": (
        "任何檢查不通過就停止報告。",
        "檢查表是決策輔助，不是診斷規則。",
    ),
    "limitations": (
        "樣本數與參與者數仍然有限。",
        "攝影機視角與場域尚未全面外推。",
        "所有數字都是測量與決策支援，不是診斷。",
    ),
    "conclusion": (
        "點估計需要區間，區間需要邊界，邊界需要誠實。",
        "外部結論保持保守。",
    ),
    "references": (
        "文獻：視覺步態分析綜述",
        "文獻：姿勢估計模型比較",
        "文獻：步態事件偵測方法",
        "文獻：測量誤差與信賴區間",
    ),
    "closing": ("謝謝；問題與討論。", "這是測量與決策支援研究，不是診斷或治療建議。"),
    "backup_thresholds": (
        "備用：關鍵門檻與判定。",
        "只在被問到門檻細節時使用。",
    ),
    "backup_glossary": (
        "備用：名詞與常見問題。",
        "只在被問到名詞時使用。",
    ),
}


@dataclass(frozen=True)
class FakeReport:
    title: str
    subtitle: str
    thesis: str
    sections: tuple[Section, ...]
    toc: tuple[TocEntry, ...]
    numbers: Mapping[str, NumberRecord]
    provenance: Provenance

    def number_text(self, key: str) -> str:
        return format_number(self.numbers[key])


def _source() -> SourceRef:
    return SourceRef(
        artifact="internal",
        run_id=RUN_ID,
        field_path="test",
        sha256="d" * 64,
    )


def _number(key: str, value: float) -> NumberRecord:
    return NumberRecord(
        key=key,
        value=value,
        unit="steps/min",
        source=_source(),
    )


def _provenance(**updates: object) -> Provenance:
    data = {
        "run_id": RUN_ID,
        "artifact_role": "canonical",
        "git_dirty": False,
        "code_commit": CODE_COMMIT,
        "generated_at_utc": "2026-12-04T00:00:00+00:00",
        "artifacts": (),
        "config_sha256": "b" * 64,
        "uv_lock_sha256": UV_LOCK_SHA256,
    }
    data.update(updates)
    return Provenance(**data)  # type: ignore[arg-type]


def _report(**updates: object) -> FakeReport:
    data: dict[str, object] = {
        "title": "從姿勢估計到步態測量",
        "subtitle": "可重現性、不確定性與邊界",
        "thesis": "把影片變成可檢查的步態測量，而不是一個黑箱分數。",
        "sections": tuple(
            Section(
                name=name,
                title=SECTION_TITLES[name],
                content=SECTION_CONTENT[name],
                sources=(_source(),) if name in CONTENT_SECTIONS else (),
                visual_ids=VISUALS_BY_SECTION[name],
                number_keys=("demo_mae", "demo_alt") if name == "accuracy" else (),
            )
            for name in PAGE_PLAN.counts()
        ),
        "toc": assign_toc_pages(PAGE_PLAN.counts()),
        "numbers": {
            **canonical_report().numbers,
            "demo_mae": _number("demo_mae", 1.23),
            "demo_alt": _number("demo_alt", 9.93),
            "b3_mae": _number("b3_mae", 1.21),
            "p2_mae": _number("p2_mae", 1.31),
            "b5_mae": _number("b5_mae", 1.32),
            "b1_mae": _number("b1_mae", 1.41),
            "b2_mae": _number("b2_mae", 1.51),
            "transport_t1_rho": _number("transport_t1_rho", 0.12),
            "transport_t2_coverage": _number("transport_t2_coverage", 0.63),
            "transport_t2_target_coverage": _number("transport_t2_target_coverage", 0.8),
            "n_participants": NumberRecord(
                key="n_participants",
                value=11,
                unit=None,
                source=_source(),
            ),
            "n_clips": NumberRecord(key="n_clips", value=100, unit=None, source=_source()),
            "n_complete_case_clips": NumberRecord(
                key="n_complete_case_clips", value=88, unit=None, source=_source()
            ),
            "reliability_overall_rho": _number("reliability_overall_rho", 0.366),
            "reliability_overall_ci_low": _number("reliability_overall_ci_low", 0.12),
            "reliability_overall_ci_high": _number("reliability_overall_ci_high", 0.58),
            "reliability_g4_threshold": _number("reliability_g4_threshold", 0.5),
            "stress_n_conditions": NumberRecord(
                key="stress_n_conditions", value=35, unit=None, source=_source()
            ),
            "stress_n_ranking_changes": NumberRecord(
                key="stress_n_ranking_changes", value=12, unit=None, source=_source()
            ),
            "stress_p2_mae_min": _number("stress_p2_mae_min", 1.1),
            "stress_p2_mae_max": _number("stress_p2_mae_max", 2.2),
            "calibration_primary_n_participants": NumberRecord(
                key="calibration_primary_n_participants",
                value=11,
                unit=None,
                source=_source(),
            ),
            "calibration_primary_80_hits": NumberRecord(
                key="calibration_primary_80_hits", value=9, unit=None, source=_source()
            ),
            "calibration_primary_80_coverage": _number("calibration_primary_80_coverage", 0.82),
            "calibration_primary_80_mean_width": _number("calibration_primary_80_mean_width", 5.49),
            "weights_grid_oof_mae": _number("weights_grid_oof_mae", 1.4),
            "weights_ga_oof_mae": _number("weights_ga_oof_mae", 1.5),
        },
        "provenance": _provenance(),
    }
    data.update(updates)
    return FakeReport(**data)  # type: ignore[arg-type]


def _asset(asset_id: str, section: str, png: Path, sha256: str) -> VisualAsset:
    is_chart = asset_id in DATA_CHART_IDS
    return VisualAsset(
        id=asset_id,
        section=section,
        type="data_chart" if is_chart else "data_structure",
        source="results/deck_numbers.json#methods[P2]",
        license="repo-internal",
        sha256=sha256,
        alt_text="示意圖（非參與者資料）：測試用合成視覺。",
        synthetic=not is_chart,
        path=str(png),
        caption="測試用步頻誤差圖說（步／分鐘）",
        n=3 if is_chart else None,
        count_label="participants" if is_chart else None,
        units="steps/min" if is_chart else "無量測單位",
        takeaway="測試圖表的重點說明。" if is_chart else None,
        width_px=1280,
        height_px=720,
        contains_identifiable_media=False,
    )


def _registry(
    png: Path,
    *,
    drop: str | None = None,
    alt_empty: str | None = None,
    stale_hash: str | None = None,
) -> VisualRegistry:
    sha256 = hashlib.sha256(png.read_bytes()).hexdigest()
    assets = tuple(
        _asset(
            asset_id,
            section,
            png,
            "0" * 64 if asset_id == stale_hash else sha256,
        )
        for asset_id, section in ASSET_SECTIONS.items()
        if asset_id != drop
    )
    if alt_empty is not None:
        assets = tuple(
            replace(asset, alt_text="") if asset.id == alt_empty else asset for asset in assets
        )
    return VisualRegistry(
        visuals_git_commit="9" * 40,
        visuals_git_dirty=False,
        uv_lock_sha256=UV_LOCK_SHA256,
        source_report_run_id=RUN_ID,
        source_report_git_commit=CODE_COMMIT,
        generated_at_utc="2026-12-04T00:00:00+00:00",
        source_report_sha256=REPORT_SHA256,
        source_report_path=REPORT_PATH,
        assets=assets,
    )


def _build(
    report: FakeReport,
    registry: VisualRegistry,
    out_dir: Path,
    **overrides: object,
):
    repo_root = out_dir.parent
    visuals_file = repo_root / VISUALS_PATH
    visuals_file.parent.mkdir(parents=True, exist_ok=True)
    visuals_file.write_text('{"test": "visual registry"}', encoding="utf-8")
    kwargs: dict[str, object] = {
        "out_dir": out_dir,
        "repo_root": repo_root,
        "generated_at_utc": "2026-12-04T00:00:00+00:00",
        "deck_git_commit": CODE_COMMIT,
        "deck_git_dirty": False,
        "uv_lock_sha256": UV_LOCK_SHA256,
        "source_report_sha256": REPORT_SHA256,
        "source_report_path": REPORT_PATH,
        "source_visuals_sha256": hashlib.sha256(visuals_file.read_bytes()).hexdigest(),
        "source_visuals_path": VISUALS_PATH,
        "identity": DEFAULT_IDENTITY,
        "basename": "test-deck",
    }
    kwargs.update(overrides)
    return build_deck(report, registry, PAGE_PLAN, **kwargs)


@pytest.fixture(scope="module")
def png(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("deck-assets") / "panel.png"
    image = Image.frombytes("RGB", (1280, 720), os.urandom(1280 * 720 * 3))
    image.save(path)
    return path


@pytest.fixture(scope="module")
def valid_build(tmp_path_factory: pytest.TempPathFactory, png: Path):
    if any(shutil.which(tool) is None for tool in PDF_TOOLS):
        pytest.skip("PDF rendering/QA tools are not installed")
    out_dir = tmp_path_factory.mktemp("deck-build")
    return _build(_report(), _registry(png), out_dir)


def _body(slide) -> object:
    for name in ("body", "body:0", "body:1"):
        for shape in slide.shapes:
            if shape.name == name:
                return shape
    raise AssertionError("slide has no body shape")


def _shape(slide, name: str) -> object:
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise AssertionError(f"slide has no {name} shape")


def _picture(slide) -> object:
    for shape in slide.shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            return shape
    raise AssertionError("slide has no picture")


def _tampered(build, path: Path, mutate) -> Path:
    shutil.copyfile(build.pptx_path, path)
    prs = Presentation(path)
    mutate(prs)
    prs.save(path)
    return path


def test_slide_plan_uses_the_canonical_layout() -> None:
    plan = build_slide_plan(
        _report(),
        PAGE_PLAN,
        available_visual_ids=tuple(ASSET_SECTIONS),
    )
    assert len(plan) == TOTAL_PAGES
    counts = {
        name: sum(1 for slide in plan if slide.section == name) for name in PAGE_PLAN.counts()
    }
    assert counts == PAGE_PLAN.counts()
    assert plan[0].section == "cover"
    assert plan[2].section == "older_adults"
    assert plan[2].page == 3
    assert plan[2].title == SECTION_TITLES["older_adults"]
    assert plan[4].section == "before_after"
    assert plan[6].section == "questions"
    assert plan[8].section == "methods"
    assert plan[9].section == "accuracy"
    assert plan[10].section == "reliability"
    assert plan[10].visual_ids == ("reliability_ranking", "calibration_bins")
    assert plan[17].section == "conclusion"
    assert plan[18].section == "references"
    assert plan[19].section == "closing"
    assert plan[19].title == "謝謝"
    assert plan[20].section == "backup_thresholds"
    assert plan[21].section == "backup_glossary"
    assert all(slide.backup for slide in plan[20:])
    assert not any(slide.backup for slide in plan[:20])
    assert all(slide.title.startswith("備用") for slide in plan[20:])
    # 參考文獻頁只放書目，不配圖。
    assert all(
        slide.visual_ids
        for slide in plan
        if slide.section in CONTENT_SECTIONS and slide.section != "references"
    )
    assert next(slide for slide in plan if slide.section == "references").visual_ids == ()
    assert all(not slide.backup for slide in plan[:20])


def test_slide_plan_covers_every_content_line() -> None:
    report = _report()
    plan = build_slide_plan(
        report,
        PAGE_PLAN,
        available_visual_ids=tuple(ASSET_SECTIONS),
    )
    by_section: dict[str, list[str]] = {}
    for slide in plan:
        by_section.setdefault(slide.section, []).extend(slide.content)
    for section in report.sections:
        assert sorted(by_section[section.name]) == sorted(section.content), section.name


def test_slide_plan_rejects_unknown_and_undersized_plans() -> None:
    report = _report()
    with pytest.raises(StageError, match="exactly the canonical sections"):
        DeckPagePlan.from_counts({**PAGE_PLAN.counts(), "appendix": 1})
    with pytest.raises(StageError, match="positive integer"):
        DeckPagePlan.from_counts({**PAGE_PLAN.counts(), "older_adults": 0})
    with pytest.raises(StageError, match="must be a DeckPagePlan"):
        build_slide_plan(
            report,
            {**PAGE_PLAN.counts()},  # type: ignore[arg-type]
            available_visual_ids=tuple(ASSET_SECTIONS),
        )


def test_slide_plan_rejects_a_stale_toc() -> None:
    report = _report()
    bad_toc = (replace(report.toc[0], start_page=99), *report.toc[1:])
    with pytest.raises(StageError, match="table of contents"):
        build_slide_plan(
            replace(report, toc=bad_toc),
            PAGE_PLAN,
            available_visual_ids=tuple(ASSET_SECTIONS),
        )


def test_slide_plan_rejects_a_content_section_without_visuals() -> None:
    report = _report()
    sections = tuple(
        replace(section, visual_ids=()) if section.name == "accuracy" else section
        for section in report.sections
    )
    with pytest.raises(StageError, match="has no registered visual"):
        build_slide_plan(
            replace(report, sections=sections),
            PAGE_PLAN,
            available_visual_ids=tuple(ASSET_SECTIONS),
        )


def test_slide_plan_falls_back_when_a_canonical_visual_is_missing() -> None:
    plan = build_slide_plan(
        _report(),
        PAGE_PLAN,
        available_visual_ids=tuple(
            asset for asset in ASSET_SECTIONS if asset != "calibration_intervals_80"
        ),
    )
    assert len(plan) == TOTAL_PAGES
    assert any(slide.visual_ids for slide in plan if slide.section == "accuracy")


def test_slide_plan_rejects_a_content_section_without_available_visuals() -> None:
    report = _report()
    result_visuals = set(VISUALS_BY_SECTION["accuracy"])
    with pytest.raises(StageError, match="has no available visual"):
        build_slide_plan(
            report,
            PAGE_PLAN,
            available_visual_ids=tuple(
                asset for asset in ASSET_SECTIONS if asset not in result_visuals
            ),
        )


def test_slide_plan_handles_disabled_panels_without_losing_pages() -> None:
    report = _report()
    sections = []
    for section in report.sections:
        if section.name == "methods":
            section = replace(
                section,
                content=section.content[:5],
                visual_ids=("dataset_readiness_matrix", "three_act_map"),
            )
        elif section.name == "robustness":
            section = replace(
                section,
                visual_ids=tuple(
                    visual for visual in section.visual_ids if visual != "stress_window_summary"
                ),
            )
        sections.append(section)
    plan = build_slide_plan(
        replace(report, sections=tuple(sections)),
        PAGE_PLAN,
        available_visual_ids=tuple(ASSET_SECTIONS),
    )
    assert len(plan) == TOTAL_PAGES
    for name in CONTENT_SECTIONS:
        if name == "references":
            continue
        assert any(slide.visual_ids for slide in plan if slide.section == name), name


def test_slide_plan_rejects_a_report_section_title() -> None:
    report = _report()
    sections = tuple(
        replace(section, title="隨意的 claim title") if section.name == "accuracy" else section
        for section in report.sections
    )
    with pytest.raises(StageError, match="title"):
        build_slide_plan(
            replace(report, sections=sections),
            PAGE_PLAN,
            available_visual_ids=tuple(ASSET_SECTIONS),
        )


@requires_pdf_tools
def test_build_deck_passes_every_qa_gate(valid_build) -> None:
    assert len(valid_build.plan) == TOTAL_PAGES
    assert valid_build.pdf_path is not None
    assert valid_build.pdf_page_count == TOTAL_PAGES
    assert set(valid_build.used_visual_ids) == set(ASSET_SECTIONS)
    failed = [check for check in valid_build.qa if not check.ok]
    assert not failed, failed
    checks = {check.name for check in valid_build.qa}
    assert {
        "page-count",
        "pdf-page-count",
        "pdf-sections",
        "section-titles",
        "toc",
        "shape-text",
        "typography",
        "placeholder",
        "overflow",
        "empty-text",
        "visuals",
        "visual-area",
        "number-audit",
        "speaker-notes",
    } <= checks

    prs = Presentation(valid_build.pptx_path)
    script = script_section_lines(_report())
    for slide, plan in zip(prs.slides, valid_build.plan, strict=True):
        notes = slide.notes_slide.notes_text_frame.text
        assert "逐字講稿：" in notes
        assert "回答完後，用一句話接回剛才的主線。" in notes
        for line in script[plan.section]:
            assert line in notes
        if plan.backup:
            assert "只在被問到時使用" in notes
    for index in range(10, 19):
        notes = prs.slides[index - 1].notes_slide.notes_text_frame.text
        assert "章節來源" not in notes
        assert "視覺來源" not in notes
        assert "數字來源" not in notes
        assert "run_id=" not in notes
        assert "sha256=" not in notes
    notes = prs.slides[9].notes_slide.notes_text_frame.text
    assert "demo_mae" not in notes
    assert "重點：" in notes


@requires_pdf_tools
def test_built_deck_embeds_the_script_lines_and_recovery_marker(
    tmp_path_factory: pytest.TempPathFactory,
    png: Path,
) -> None:
    script_lines = {
        section: (f"{section} 第一句。", f"{section} 第二句。") for section in PAGE_PLAN.counts()
    }
    out_dir = tmp_path_factory.mktemp("deck-script")
    build = _build(_report(), _registry(png), out_dir, script_lines=script_lines)
    prs = Presentation(build.pptx_path)

    for slide, plan in zip(prs.slides, build.plan, strict=True):
        notes = slide.notes_slide.notes_text_frame.text
        assert "逐字講稿：" in notes
        assert "回答完後，用一句話接回剛才的主線。" in notes
        for line in script_lines[plan.section]:
            assert line in notes
        if plan.backup:
            assert "只在被問到時使用" in notes


@requires_pdf_tools
def test_no_synthetic_or_unitless_unit_labels_on_slides(valid_build) -> None:
    prs = Presentation(valid_build.pptx_path)
    banned = ("示意圖（非參與者資料）", "無量測單位", "報告執行紀錄", "核心 IEEE 書目")
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for phrase in banned:
                    assert phrase not in shape.text_frame.text


@requires_pdf_tools
def test_footer_does_not_repeat_the_section_title(valid_build) -> None:
    prs = Presentation(valid_build.pptx_path)
    for slide, plan in zip(prs.slides, valid_build.plan, strict=True):
        footer = next(shape for shape in slide.shapes if shape.name == "footer")
        footer_text = footer.text_frame.text
        assert "來源" not in footer_text
        assert "區段" not in footer_text
        title = SECTION_TITLES.get(plan.section)
        if title is not None:
            assert title not in footer_text


@requires_pdf_tools
def test_toc_and_backup_slides_have_no_presenter_instruction_copy(valid_build) -> None:
    prs = Presentation(valid_build.pptx_path)
    toc_shape_names = {shape.name for shape in prs.slides[1].shapes if shape.has_text_frame}
    assert "toc-note" not in toc_shape_names
    backup = [slide for slide in valid_build.plan if slide.backup]
    assert backup
    assert all(slide.takeaway is None for slide in backup)
    for name in ("backup_thresholds", "backup_glossary"):
        assert len(CANONICAL_DECK_LAYOUT[name]["content"][0]) == 4


@requires_pdf_tools
def test_no_visible_slide_text_names_files_or_paths(valid_build) -> None:
    """Slides must never cite file paths or file names (reader-facing copy).

    Fractions (9/11) and published DOI/arXiv/GitHub links
    on the references slide are legitimate text, not fixture paths.
    """
    import re

    file_name = re.compile(
        r"\b[A-Za-z0-9_.-]+\.(?:json|toml|csv|py|md|png|pptx|pdf|txt|yaml|yml)\b",
        re.IGNORECASE,
    )
    repo_path = re.compile(r"\b(?:results|src|scripts|tests|docs|data)/[A-Za-z0-9_./-]+")
    prs = Presentation(valid_build.pptx_path)
    offenders: list[str] = []
    for index, slide in enumerate(prs.slides, start=1):
        texts = [
            (shape.name, shape.text_frame.text) for shape in slide.shapes if shape.has_text_frame
        ]
        if slide.has_notes_slide:
            texts.append(("notes", slide.notes_slide.notes_text_frame.text))
        for name, text in texts:
            for hit in file_name.findall(text):
                offenders.append(f"p{index} {name}: file name {hit!r}")
            for hit in repo_path.findall(text):
                offenders.append(f"p{index} {name}: path {hit!r}")
    assert offenders == []


@requires_pdf_tools
def test_build_deck_resolves_relative_visual_paths(tmp_path: Path) -> None:
    visuals = tmp_path / "visuals"
    visuals.mkdir()
    png = visuals / "panel.png"
    image = Image.frombytes("RGB", (1280, 720), os.urandom(1280 * 720 * 3))
    image.save(png)
    registry = _registry(png)
    registry = replace(
        registry,
        assets=tuple(replace(asset, path="visuals/panel.png") for asset in registry.assets),
    )
    build = _build(_report(), registry, tmp_path / "out")
    assert len(build.plan) == TOTAL_PAGES
    assert all(check.ok for check in build.qa)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("git_dirty", True, "dirty tree"),
        ("artifact_role", "exploratory", "canonical report run"),
    ),
)
@requires_pdf_tools
def test_build_deck_rejects_a_non_canonical_report(
    png: Path,
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    report = replace(_report(), provenance=_provenance(**{field: value}))
    with pytest.raises(StageError, match=message):
        _build(report, _registry(png), tmp_path)


@requires_pdf_tools
def test_build_deck_rejects_a_dirty_build_and_mismatched_registry(
    png: Path,
    tmp_path: Path,
) -> None:
    report = _report()
    registry = _registry(png)
    with pytest.raises(StageError, match="dirty deck build"):
        _build(report, registry, tmp_path, deck_git_dirty=True)
    with pytest.raises(StageError, match="different report run"):
        _build(report, replace(registry, source_report_run_id="other-run"), tmp_path)
    with pytest.raises(StageError, match="source report hash"):
        _build(report, replace(registry, source_report_sha256="0" * 64), tmp_path)
    with pytest.raises(StageError, match="report uv.lock"):
        _build(
            replace(report, provenance=_provenance(uv_lock_sha256="0" * 64)),
            registry,
            tmp_path,
        )


@requires_pdf_tools
def test_build_deck_rejects_a_stale_visual_hash(png: Path, tmp_path: Path) -> None:
    with pytest.raises(StageError, match="stale SHA256"):
        _build(_report(), _registry(png, stale_hash="mae_dot_plot"), tmp_path)


def test_build_deck_failure_removes_stale_outputs(png: Path, tmp_path: Path) -> None:
    stale_pptx = tmp_path / "test-deck.pptx"
    stale_pdf = tmp_path / "test-deck.pdf"
    stale_pptx.write_bytes(b"stale pptx")
    stale_pdf.write_bytes(b"stale pdf")

    with pytest.raises(StageError, match="stale SHA256"):
        _build(_report(), _registry(png, stale_hash="mae_dot_plot"), tmp_path)

    assert not stale_pptx.exists()
    assert not stale_pdf.exists()


def test_deck_runner_failure_removes_stale_outputs_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gait_analysis.cli import deck as runner

    out_dir = tmp_path / "deck"
    out_dir.mkdir()
    stale_pptx = out_dir / "forced-failure.pptx"
    stale_pdf = out_dir / "forced-failure.pdf"
    stale_pptx.write_bytes(b"old pptx")
    stale_pdf.write_bytes(b"old pdf")
    manifest_path = tmp_path / "deck_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    def fail_build(*args: object, **kwargs: object) -> object:
        raise StageError("deck", "forced build failure")

    monkeypatch.setattr(runner, "build_deck", fail_build)
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--allow-dirty",
                "--out-dir",
                str(out_dir),
                "--manifest",
                str(manifest_path),
                "--basename",
                "forced-failure",
            ]
        )
    assert not manifest_path.exists()
    assert not stale_pptx.exists()
    assert not stale_pdf.exists()


def test_deck_runner_input_failure_removes_stale_outputs_and_manifest(
    tmp_path: Path,
) -> None:
    from gait_analysis.cli import deck as runner

    out_dir = tmp_path / "deck"
    out_dir.mkdir()
    stale_pptx = out_dir / "stale.pptx"
    stale_pdf = out_dir / "stale.pdf"
    stale_pptx.write_bytes(b"old pptx")
    stale_pdf.write_bytes(b"old pdf")
    unrelated = out_dir / "other-deck.pptx"
    unrelated.write_bytes(b"unrelated deck")
    manifest_path = tmp_path / "deck_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit):
        runner.main(
            [
                "--report",
                str(tmp_path / "missing.json"),
                "--out-dir",
                str(out_dir),
                "--manifest",
                str(manifest_path),
                "--basename",
                "stale",
            ]
        )
    assert not manifest_path.exists()
    assert not stale_pptx.exists()
    assert not stale_pdf.exists()
    assert unrelated.read_bytes() == b"unrelated deck"


def test_deck_runner_rejects_dirty_worktree_with_actionable_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from gait_analysis.cli import deck as runner

    out_dir = tmp_path / "deck"
    out_dir.mkdir()
    stale_pptx = out_dir / "dirty.pptx"
    stale_pdf = out_dir / "dirty.pdf"
    stale_pptx.write_bytes(b"old pptx")
    stale_pdf.write_bytes(b"old pdf")
    manifest_path = tmp_path / "deck_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        runner,
        "new_run_manifest",
        lambda **kwargs: SimpleNamespace(
            git_dirty=True,
            git_commit="0" * 40,
            created_at_utc="2026-12-16T00:00:00+00:00",
            uv_lock_sha256="0" * 64,
        ),
    )
    monkeypatch.setattr(
        runner,
        "load_validated_script",
        lambda *args, **kwargs: SimpleNamespace(payload={}, script_lines={}),
    )
    with pytest.raises(SystemExit) as excinfo:
        runner.main(
            [
                "--out-dir",
                str(out_dir),
                "--manifest",
                str(manifest_path),
                "--basename",
                "dirty",
            ]
        )
    err = capsys.readouterr().err
    assert excinfo.value.code == 2
    assert "clean tree" in err
    assert "--allow-dirty" in err
    assert not manifest_path.exists()
    assert not stale_pptx.exists()
    assert not stale_pdf.exists()


def test_deck_runner_manifest_write_failure_removes_outputs_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from gait_analysis.cli import deck as runner

    out_dir = tmp_path / "deck"
    out_dir.mkdir()
    pptx = out_dir / "manifest-failure.pptx"
    pdf = out_dir / "manifest-failure.pdf"
    manifest_path = tmp_path / "deck_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    def fake_build(*args: object, **kwargs: object) -> SimpleNamespace:
        pptx.write_bytes(b"new pptx")
        pdf.write_bytes(b"new pdf")
        return SimpleNamespace(
            pptx_path=pptx,
            pdf_path=pdf,
            pdf_page_count=TOTAL_PAGES,
            plan=(),
            qa=(),
            generated_at_utc="2026-12-16T00:00:00+00:00",
        )

    def fail_write(path: Path, payload: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(runner, "build_deck", fake_build)
    monkeypatch.setattr(runner, "write_json_atomic", fail_write)
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--allow-dirty",
                "--out-dir",
                str(out_dir),
                "--manifest",
                str(manifest_path),
                "--basename",
                "manifest-failure",
            ]
        )
    assert not manifest_path.exists()
    assert not pptx.exists()
    assert not pdf.exists()


def test_build_deck_wraps_oserror_and_removes_stale_outputs(
    png: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gait_analysis import deck as deck_module

    stale_pptx = tmp_path / "test-deck.pptx"
    stale_pdf = tmp_path / "test-deck.pdf"
    stale_pptx.write_bytes(b"stale pptx")
    stale_pdf.write_bytes(b"stale pdf")

    def fail_convert(*args: object, **kwargs: object) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(deck_module, "convert_to_pdf", fail_convert)
    with pytest.raises(StageError, match="failed to write deck outputs") as excinfo:
        _build(_report(), _registry(png), tmp_path)
    assert excinfo.value.stage == "deck"
    assert not stale_pptx.exists()
    assert not stale_pdf.exists()


def test_cli_deck_default_basename_is_the_20_minute_deck() -> None:
    from gait_analysis.cli import deck as runner

    assert re.fullmatch(r"期末報告_20分鐘_\d{4}-\d{2}-\d{2}", runner.DEFAULT_BASENAME)


@requires_pdf_tools
def test_build_deck_rejects_a_schematic_sample_size(png: Path, tmp_path: Path) -> None:
    registry = _registry(png)
    assets = tuple(
        replace(asset, n=2, units="view panels") if asset.id == "cover_camera_view" else asset
        for asset in registry.assets
    )
    with pytest.raises(StageError, match="must not claim a sample size"):
        _build(_report(), replace(registry, assets=assets), tmp_path)


@requires_pdf_tools
def test_qa_catches_a_placeholder(valid_build, tmp_path: Path, png: Path) -> None:
    path = _tampered(
        valid_build,
        tmp_path / "placeholder.pptx",
        lambda prs: setattr(_body(prs.slides[2]).text_frame, "text", "TODO"),
    )
    with pytest.raises(StageError, match="placeholder"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_overflow(valid_build, tmp_path: Path, png: Path) -> None:
    path = _tampered(
        valid_build,
        tmp_path / "overflow.pptx",
        lambda prs: setattr(_body(prs.slides[2]).text_frame, "text", "測試" * 1000),
    )
    with pytest.raises(StageError, match="overflow"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_missing_alt_text(valid_build, tmp_path: Path, png: Path) -> None:
    def clear_alt(prs) -> None:
        _picture(prs.slides[2])._element.nvPicPr.cNvPr.set("descr", "")

    path = _tampered(valid_build, tmp_path / "alt.pptx", clear_alt)
    with pytest.raises(StageError, match="empty alt text"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_registry_visual_missing_from_the_deck(
    valid_build,
    png: Path,
) -> None:
    with pytest.raises(StageError, match="unknown picture"):
        audit_deck(
            valid_build.pptx_path,
            report=_report(),
            registry=_registry(png, drop="mae_dot_plot"),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_wrong_pdf_page_count(valid_build, png: Path) -> None:
    with pytest.raises(StageError, match="pdf-page-count"):
        audit_deck(
            valid_build.pptx_path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
            pdf_page_count=TOTAL_PAGES - 1,
        )


@requires_pdf_tools
def test_audit_deck_requires_the_rendered_pdf(valid_build, png: Path) -> None:
    with pytest.raises(StageError, match="requires the rendered PDF"):
        audit_deck(
            valid_build.pptx_path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=None,
        )


def _plan_page_texts(report, plan) -> list[str]:
    texts: list[str] = []
    for slide in plan:
        if slide.section == "cover":
            text = report.title
        elif slide.section == "closing":
            text = "謝謝"
        else:
            text = slide.title
        if slide.section == "toc":
            text += "\n" + "\n".join(
                f"{entry.title} 第 {entry.start_page} 頁" for entry in report.toc
            )
        elif slide.section not in {"cover", "closing"}:
            if slide.takeaway:
                text += "\n" + slide.takeaway
            if slide.content:
                text += "\n" + "\n".join(slide.content)
        texts.append(text)
    return texts


@requires_pdf_tools
def test_pdf_sections_check_every_page_title(valid_build) -> None:
    report = _report()
    texts = _plan_page_texts(report, valid_build.plan)
    ok, detail = audit_pdf_sections(texts, report, valid_build.plan)
    assert ok, detail

    texts[2] = "wrong section"
    ok, detail = audit_pdf_sections(texts, report, valid_build.plan)
    assert not ok
    assert "p3 missing title" in detail


@requires_pdf_tools
def test_visual_metadata_uses_semantic_line_breaks(png: Path) -> None:
    from gait_analysis.deck import _estimate_lines, _visual_meta

    assets = {asset.id: asset for asset in _registry(png).assets}
    chart = _visual_meta(assets["mae_dot_plot"], 10).splitlines()
    assert chart == [
        "圖 10 ｜ 測試用步頻誤差圖說（步／分鐘）",
        "participants 3；單位：步／分鐘",
    ]
    assert _estimate_lines("\n".join(chart), font_pt=12, width_in=6.015) == 2
    synthetic = _visual_meta(assets["methods_evolution"], 9).splitlines()
    assert synthetic == ["圖 9 ｜ 測試用步頻誤差圖說（步／分鐘）"]


def test_canonical_pair_chart_captions_fit_two_lines() -> None:
    from gait_analysis.deck import _estimate_lines, _visual_meta

    payload = json.loads((REPO_ROOT / "results" / "visual_assets.json").read_text("utf-8"))
    assets = {item["id"]: VisualAsset(**item) for item in payload["assets"]}
    pair_figures = (
        ("model_disagreement", 3),
        ("per_subject_errors", 4),
        ("mae_dot_plot", 10),
        ("per_subject_errors", 11),
        ("reliability_ranking", 12),
        ("calibration_bins", 13),
        ("transport_dumbbell", 14),
        ("stress_window_summary", 15),
        ("calibration_intervals_80", 16),
        ("calibration_tradeoff_80_90", 17),
        ("weight_oof_comparison", 18),
        ("weight_simplex_grid", 19),
    )
    for asset_id, figure_number in pair_figures:
        meta = _visual_meta(assets[asset_id], figure_number)
        assert len(meta.splitlines()) == 2, asset_id
        assert _estimate_lines(meta, font_pt=12, width_in=6.015) == 2, asset_id


def test_pdf_sections_tolerates_a_caption_between_wrapped_body_lines(valid_build, png) -> None:
    from gait_analysis.deck import _figure_numbers, _visual_meta

    report = _report()
    plan = valid_build.plan
    registry = _registry(png)
    texts = _plan_page_texts(report, plan)
    methods = next(slide for slide in plan if slide.section == "methods")
    asset = next(asset for asset in registry.assets if asset.id in methods.visual_ids)
    caption = _visual_meta(asset, _figure_numbers(plan)[(methods.page, asset.id)])
    body = methods.content[-1]
    midpoint = len(body) // 2
    texts[methods.page - 1] += f"\n{body[:midpoint]}\n{caption}\n{body[midpoint:]}"

    ok, detail = audit_pdf_sections(texts, report, plan, registry=registry)
    assert ok, detail


@requires_pdf_tools
def test_pdf_sections_tolerates_a_caption_wrapped_between_body_lines(valid_build, png) -> None:
    from gait_analysis.deck import _figure_numbers, _visual_meta

    report = _report()
    plan = valid_build.plan
    registry = _registry(png)
    texts = _plan_page_texts(report, plan)
    methods = next(slide for slide in plan if slide.section == "methods")
    asset = next(asset for asset in registry.assets if asset.id in methods.visual_ids)
    caption = _visual_meta(asset, _figure_numbers(plan)[(methods.page, asset.id)])
    first_body = methods.content[0]
    last_body = methods.content[-1]
    body_split = len(first_body) // 2
    caption_split = max(1, len(caption) // 2)
    # PDF 擷取可能把折行的本文與折行的圖說交錯輸出；實際內容仍完整存在。
    texts[methods.page - 1] = (
        f"{methods.title}\n{methods.takeaway}\n"
        f"{first_body[:body_split]}\n{caption[:caption_split]}\n"
        f"{first_body[body_split:]}\n{caption[caption_split:]}\n{last_body}"
    )

    ok, detail = audit_pdf_sections(texts, report, plan, registry=registry)
    assert ok, detail


@requires_pdf_tools
def test_pdf_sections_tolerates_a_caption_interleaved_with_wrapped_body(valid_build, png) -> None:
    from gait_analysis.deck import _figure_numbers, _visual_meta

    report = _report()
    plan = valid_build.plan
    registry = _registry(png)
    texts = _plan_page_texts(report, plan)
    methods = next(slide for slide in plan if slide.section == "methods")
    asset = next(asset for asset in registry.assets if asset.id in methods.visual_ids)
    caption = _visual_meta(asset, _figure_numbers(plan)[(methods.page, asset.id)])
    caption_lines = caption.splitlines()
    first_body = methods.content[0]
    last_body = methods.content[-1]
    body_split = len(last_body) // 2
    texts[methods.page - 1] = (
        f"{methods.title}\n{methods.takeaway}\n{first_body}\n"
        f"{last_body[:body_split]} {caption_lines[0]}\n"
        f"{last_body[body_split:]}     {' '.join(caption_lines[1:])}"
    )

    ok, detail = audit_pdf_sections(texts, report, plan, registry=registry)
    assert ok, detail


@requires_pdf_tools
def test_qa_catches_a_stale_toc(valid_build, png: Path) -> None:
    report = _report()
    bad_toc = (replace(report.toc[0], start_page=99), *report.toc[1:])
    with pytest.raises(StageError, match="toc"):
        audit_deck(
            valid_build.pptx_path,
            report=replace(report, toc=bad_toc),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_an_unknown_number(valid_build, tmp_path: Path, png: Path) -> None:
    def append_number(prs) -> None:
        body = _body(prs.slides[2])
        body.text_frame.text = f"{body.text_frame.text} 999"

    path = _tampered(valid_build, tmp_path / "number.pptx", append_number)
    with pytest.raises(StageError, match="number-audit"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_rejects_a_number_that_belongs_to_another_slide(
    valid_build, tmp_path: Path, png: Path
) -> None:
    def append_other_number(prs) -> None:
        body = _body(prs.slides[2])
        body.text_frame.text = f"{body.text_frame.text} 9.93"

    path = _tampered(valid_build, tmp_path / "number-other.pptx", append_other_number)
    with pytest.raises(StageError, match="number-audit"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_same_slide_number_substitution(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def swap_number(prs) -> None:
        body = _body(prs.slides[9])
        body.text_frame.text = body.text_frame.text.replace("1.23", "9.93")

    path = _tampered(valid_build, tmp_path / "number-swap.pptx", swap_number)
    with pytest.raises(StageError, match="shape-text"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_semantic_text_tamper(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def swap_status(prs) -> None:
        body = _body(prs.slides[17])
        body.text_frame.text = body.text_frame.text.replace("保持保守", "已證實有效")

    path = _tampered(valid_build, tmp_path / "status.pptx", swap_status)
    with pytest.raises(StageError, match="shape-text"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_deleted_shape(valid_build, tmp_path: Path, png: Path) -> None:
    def delete_takeaway(prs) -> None:
        shape = _shape(prs.slides[2], "takeaway")
        element = shape._element
        element.getparent().remove(element)

    path = _tampered(valid_build, tmp_path / "deleted.pptx", delete_takeaway)
    with pytest.raises(StageError, match="missing shape takeaway"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_notes_with_an_unknown_number(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def append_note_number(prs) -> None:
        frame = prs.slides[8].notes_slide.notes_text_frame
        frame.text = f"{frame.text}\n硬編碼 999"

    path = _tampered(valid_build, tmp_path / "notes-number.pptx", append_note_number)
    with pytest.raises(StageError, match="speaker-notes"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_note_value_swap(valid_build, tmp_path: Path, png: Path) -> None:
    def swap_note_value(prs) -> None:
        frame = prs.slides[9].notes_slide.notes_text_frame
        frame.text = frame.text.replace("1.23", "9.93")

    path = _tampered(valid_build, tmp_path / "notes-swap.pptx", swap_note_value)
    with pytest.raises(StageError, match="speaker-notes"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_an_offslide_shape(valid_build, tmp_path: Path, png: Path) -> None:
    def move_picture(prs) -> None:
        _picture(prs.slides[8]).left = Inches(20)

    path = _tampered(valid_build, tmp_path / "offslide.pptx", move_picture)
    with pytest.raises(StageError, match="outside the slide"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_missing_per_figure_metadata(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def strip_source(prs) -> None:
        meta = _shape(prs.slides[9], "visual-meta:mae_dot_plot")
        meta.text_frame.text = meta.text_frame.text.replace(
            "單位：步／分鐘",
            "單位：未知",
        )

    path = _tampered(valid_build, tmp_path / "metadata.pptx", strip_source)
    with pytest.raises(StageError, match="metadata does not match registry"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_visual_area_below_minimum(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def shrink_picture(prs) -> None:
        picture = _picture(prs.slides[9])
        picture.width = Inches(1)
        picture.height = Inches(1)

    path = _tampered(valid_build, tmp_path / "visual-area.pptx", shrink_picture)
    with pytest.raises(StageError, match="visual-area"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_a_wrong_pptx_page_count(valid_build, png: Path) -> None:
    with pytest.raises(StageError, match="page-count"):
        audit_deck(
            valid_build.pptx_path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan[:-1],
            pdf_path=valid_build.pdf_path,
        )


@requires_pdf_tools
def test_qa_catches_internal_provenance_leaking_into_notes(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def leak_provenance(prs) -> None:
        frame = prs.slides[9].notes_slide.notes_text_frame
        frame.text = f"{frame.text}\n來源 run_id=abc"

    path = _tampered(valid_build, tmp_path / "notes.pptx", leak_provenance)
    with pytest.raises(StageError, match="speaker-notes"):
        audit_deck(
            path,
            report=_report(),
            registry=_registry(png),
            plan=valid_build.plan,
            pdf_path=valid_build.pdf_path,
        )


def test_registry_from_payload_decodes_assets(png: Path) -> None:
    registry = _registry(png)
    payload = {
        "visuals_git_commit": registry.visuals_git_commit,
        "visuals_git_dirty": registry.visuals_git_dirty,
        "uv_lock_sha256": registry.uv_lock_sha256,
        "source_report_run_id": registry.source_report_run_id,
        "source_report_git_commit": registry.source_report_git_commit,
        "generated_at_utc": registry.generated_at_utc,
        "source_report_sha256": registry.source_report_sha256,
        "source_report_path": registry.source_report_path,
        "assets": [
            {
                "id": asset.id,
                "section": asset.section,
                "type": asset.type,
                "source": asset.source,
                "license": asset.license,
                "sha256": asset.sha256,
                "alt_text": asset.alt_text,
                "synthetic": asset.synthetic,
                "path": asset.path,
                "caption": asset.caption,
                "n": asset.n,
                "count_label": asset.count_label,
                "units": asset.units,
                "takeaway": asset.takeaway,
                "width_px": asset.width_px,
                "height_px": asset.height_px,
                "contains_identifiable_media": asset.contains_identifiable_media,
            }
            for asset in registry.assets
        ],
    }
    decoded = registry_from_payload(payload)
    assert decoded == registry


@pytest.mark.skipif(
    shutil.which("soffice") is None or shutil.which("pdfinfo") is None,
    reason="LibreOffice and pdfinfo are required for PDF rendering",
)
@requires_pdf_tools
def test_pdf_conversion_matches_the_pptx_page_count(
    valid_build,
    png: Path,
) -> None:
    assert valid_build.pdf_path is not None
    assert read_pdf_page_count(valid_build.pdf_path) == TOTAL_PAGES
    checks = audit_deck(
        valid_build.pptx_path,
        report=_report(),
        registry=_registry(png),
        plan=valid_build.plan,
        pdf_path=valid_build.pdf_path,
        pdf_page_count=TOTAL_PAGES,
    )
    assert any(check.name == "pdf-page-count" and check.ok for check in checks)


@requires_pdf_tools
def test_public_slide_copy_has_no_overclaiming_wording(valid_build) -> None:
    banned = ("首創", "第一個", "據我們所知", "率先", "前所未有")
    prs = Presentation(valid_build.pptx_path)
    texts: list[str] = []
    for slide in prs.slides:
        texts.extend(shape.text_frame.text for shape in slide.shapes if shape.has_text_frame)
        if slide.has_notes_slide:
            texts.append(slide.notes_slide.notes_text_frame.text)
    joined = "\n".join(texts)
    for phrase in banned:
        assert phrase not in joined
    assert "結案" not in joined
    assert "期末階段" in joined


def test_timeline_slide_takeaway_matches_locked_final_stage() -> None:
    plan = build_slide_plan(
        _report(),
        PAGE_PLAN,
        available_visual_ids=tuple(ASSET_SECTIONS),
    )
    timeline_slide = next(slide for slide in plan if slide.section == "timeline")

    assert timeline_slide.takeaway == "兩週內從提案轉向可信度研究；失敗與未執行項目都保留。"


def test_references_slide_preserves_the_registered_numbered_list() -> None:
    report = _report()
    plan = build_slide_plan(
        report,
        PAGE_PLAN,
        available_visual_ids=tuple(ASSET_SECTIONS),
    )
    references_slide = next(slide for slide in plan if slide.section == "references")
    report_references = next(
        section.content for section in report.sections if section.name == "references"
    )

    assert references_slide.content == report_references
    assert references_slide.title == SECTION_TITLES["references"]
    assert references_slide.takeaway is None
    assert references_slide.visual_ids == ()


@requires_pdf_tools
def test_references_columns_read_in_document_order(valid_build) -> None:
    # 雙欄由左至右讀（先左欄、再右欄）時，編號必須依序出現：
    # 左欄是一段連續前綴、右欄接續其後，不得左右交錯跳號。
    prs = Presentation(valid_build.pptx_path)
    slide = prs.slides[18]
    columns = [_shape(slide, name).text_frame.text.splitlines() for name in ("body:0", "body:1")]
    assert columns[0] + columns[1] == list(SECTION_CONTENT["references"])


@requires_pdf_tools
def test_canonical_report_and_committed_visuals_pass_every_qa_gate(tmp_path: Path) -> None:
    report_path = REPO_ROOT / "results" / "deck_numbers.json"
    visuals_path = REPO_ROOT / "results" / "visual_assets.json"
    report = report_from_payload(json.loads(report_path.read_text(encoding="utf-8")))
    registry = registry_from_payload(json.loads(visuals_path.read_text(encoding="utf-8")))

    build = build_deck(
        report,
        registry,
        PAGE_PLAN,
        out_dir=tmp_path,
        repo_root=REPO_ROOT,
        generated_at_utc="2026-12-04T00:00:00+00:00",
        deck_git_commit=report.provenance.code_commit,
        deck_git_dirty=True,
        uv_lock_sha256=report.provenance.uv_lock_sha256,
        source_report_sha256=sha256_file(report_path),
        source_report_path=registry.source_report_path,
        source_visuals_sha256=sha256_file(visuals_path),
        source_visuals_path=VISUALS_PATH,
        identity=DEFAULT_IDENTITY,
        basename="canonical-check",
        script_lines=script_section_lines(report),
        allow_dirty=True,
    )

    assert len(build.plan) == TOTAL_PAGES
    assert build.pdf_page_count == TOTAL_PAGES
    assert all(check.ok for check in build.qa), [check for check in build.qa if not check.ok]
    prs = Presentation(build.pptx_path)
    assert len(prs.slides) == TOTAL_PAGES
    visible_text = "\n".join(
        shape.text_frame.text
        for slide in prs.slides
        for shape in slide.shapes
        if shape.has_text_frame
    )
    assert "None" not in visible_text
    pictures = [
        (index, shape)
        for index, slide in enumerate(prs.slides, start=1)
        for shape in slide.shapes
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
    ]
    assert pictures
    for page, picture in pictures:
        description = picture._element.nvPicPr.cNvPr.get("descr", "")
        assert description.strip(), f"p{page} picture has no alt text"


def test_committed_deck_manifest_records_clean_provenance() -> None:
    manifest_path = REPO_ROOT / "results" / "deck_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("deck manifest has not been generated yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_path = REPO_ROOT / "results" / "deck_numbers.json"
    visuals_path = REPO_ROOT / "results" / "visual_assets.json"
    script_path = REPO_ROOT / "results" / "speaker_script.json"
    notes = manifest["notes"]

    assert manifest["git_dirty"] is False
    assert notes["source_report"]["sha256"] == sha256_file(report_path)
    assert notes["source_visuals"]["sha256"] == sha256_file(visuals_path)
    assert notes["source_speaker_script"]["sha256"] == sha256_file(script_path)
    assert notes["source_speaker_script"]["manifest_sha256"] == sha256_file(
        script_path.with_suffix(".manifest.json")
    )
    assert notes["source_speaker_script"]["report_run_id"] == notes["source_report"]["run_id"]
    outputs = manifest["outputs"]
    assert len(outputs) == 2
    assert sorted(Path(entry["path"]).suffix for entry in outputs) == [".pdf", ".pptx"]
    for entry in outputs:
        assert re.search(r"期末報告_20分鐘_\d{4}-\d{2}-\d{2}\.(?:pptx|pdf)$", entry["path"]), entry[
            "path"
        ]
