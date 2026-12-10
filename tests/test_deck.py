"""Tests for the themed deck builder and its QA gates."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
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
    registry_from_payload,
)
from gait_analysis.errors import StageError
from gait_analysis.report import (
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
)
from gait_analysis.visuals import VisualAsset, VisualRegistry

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

# One asset per canonical layout slot. Reused ids are listed once.
ASSET_SECTIONS = {
    "cover_camera_view": "cover",
    "synthetic_skeleton": "background",
    "pipeline_diagram": "background",
    "model_disagreement": "motivation",
    "per_subject_errors": "three_acts",
    "three_act_map": "purpose",
    "dataset_readiness_matrix": "final_results",
    "mae_dot_plot": "three_acts",
    "reliability_ranking": "three_acts",
    "calibration_bins": "three_acts",
    "coverage_curve": "three_acts",
    "transport_dumbbell": "three_acts",
    "agreement_scatter": "three_acts",
    "trust_boundary": "conclusion",
    "calibration_loo_diagram": "three_acts",
    "calibration_intervals_80": "three_acts",
    "calibration_per_participant": "three_acts",
    "calibration_tradeoff_80_90": "three_acts",
    "weight_simplex_grid": "three_acts",
    "weight_oof_comparison": "three_acts",
    "trust_checklist": "final_results",
    "provenance_manifest": "references",
}
DATA_CHART_IDS = {
    "model_disagreement",
    "dataset_readiness_matrix",
    "mae_dot_plot",
    "per_subject_errors",
    "calibration_bins",
    "reliability_ranking",
    "coverage_curve",
    "agreement_scatter",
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
    "background": ("synthetic_skeleton", "pipeline_diagram"),
    "motivation": ("model_disagreement", "per_subject_errors"),
    "purpose": ("three_act_map",),
    "methods": ("dataset_readiness_matrix", "three_act_map"),
    "three_acts": (
        "mae_dot_plot",
        "per_subject_errors",
        "reliability_ranking",
        "calibration_bins",
        "coverage_curve",
        "transport_dumbbell",
        "agreement_scatter",
        "trust_boundary",
        "calibration_loo_diagram",
        "calibration_intervals_80",
        "calibration_per_participant",
        "calibration_tradeoff_80_90",
        "weight_simplex_grid",
        "weight_oof_comparison",
    ),
    "final_results": (
        "calibration_intervals_80",
        "dataset_readiness_matrix",
        "coverage_curve",
        "trust_checklist",
    ),
    "conclusion": ("trust_boundary",),
    "references": ("provenance_manifest",),
    "closing": (),
}
SECTION_CONTENT = {
    "cover": ("從姿勢估計到步態測量",),
    "toc": (),
    "background": (
        "高齡者步態與步頻：步頻是每分鐘步數，是行動能力的核心時序量。",
        "從影片到步頻：解碼、姿勢估計、追蹤、步態事件與聚合，每個階段都會引入誤差。",
    ),
    "motivation": (
        "同一個動作，不同模型可能給出不同步頻。",
        "平均誤差會藏住個體與條件差異。",
    ),
    "purpose": (
        "建立可重現的視覺步態測量流程",
        "讓每個數字都附帶品質與不確定性",
        "以四層架構串接資料、模型、測量與報告",
    ),
    "methods": (
        "TOAGA：11 位高齡者、100 clips、完整三元組 88 clips、3 個姿勢模型。",
        "量測範圍：top/bottom dual-camera；frame rate 30.00 Hz；calibration not_applicable。",
        "缺失資料：12 clips/100 clips 不完整，complete fraction 88%。",
        "分析單位為受試者層級；participant-level split、固定 gates、"
        "participant-clustered bootstrap。",
        "Reliability：LOSO ridge；stress：35 conditions（pose-level）。",
        "Window：12 conditions，paired full-clip reference；event detector 需 "
        "≥4 stride intervals、≥3 events per side。",
    ),
    "three_acts": (
        "主要方法 MAE 為 1.23 steps/min；替代方法為 9.93 steps/min。",
        "Oracle 提供上界參考而非部署模型",
        "校準分箱呈現誤差與樣本分布",
        "覆蓋率曲線顯示可用視窗範圍",
        "信賴檢核區分可部署與否",
        "壓力測試找出最脆弱的條件",
        "視窗長度影響步態事件偵測",
        "共同模式需要獨立評估",
        "外部資料檢驗跨場域可用性",
        "外部結論保持保守",
    ),
    "final_results": (
        "樣本數與參與者數仍然有限",
        "攝影機視角與場域尚未全面外推",
        "校準缺失時只能回報正規化單位",
    ),
    "conclusion": (
        "視覺步態測量可以成為可重現的決策支援",
        "每個輸出都必須顯示品質與不確定性",
        "下一個里程碑是外部驗證與臨床場域試用",
    ),
    "references": (
        "文獻：視覺步態分析綜述",
        "文獻：姿勢估計模型比較",
        "文獻：步態事件偵測方法",
        "文獻：測量誤差與信賴區間",
        "文獻：外部驗證與 transport",
        "文獻：高齡者步態特徵",
        "文獻：資料治理與去識別化",
        "文獻：可重現研究實務",
    ),
    "closing": ("謝謝；問題與討論。", "這是測量與決策支援研究，不是診斷或治療建議。"),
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
                number_keys=("demo_mae", "demo_alt") if name == "three_acts" else (),
            )
            for name in PAGE_PLAN.counts()
        ),
        "toc": assign_toc_pages(PAGE_PLAN.counts()),
        "numbers": {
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
        alt_text="Illustrative synthetic test visual with no participant data.",
        synthetic=True,
        path=str(png),
        caption="P2 每位受試者的絕對步頻誤差與 95% CI（steps/min）",
        n=3 if is_chart else None,
        units="steps/min" if is_chart else None,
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
    assert plan[2].section == "background"
    assert plan[2].page == 3
    assert plan[2].title == SECTION_TITLES["background"]
    assert plan[4].section == "motivation"
    assert plan[6].section == "purpose"
    assert plan[7].section == "methods"
    assert plan[9].section == "three_acts"
    assert plan[11].visual_ids == ("reliability_ranking", "calibration_bins")
    assert plan[19].section == "final_results"
    assert plan[22].section == "conclusion"
    assert plan[23].section == "references"
    assert plan[-1].section == "closing"
    assert plan[-1].title == "謝謝"
    assert all(slide.visual_ids for slide in plan if slide.section in CONTENT_SECTIONS)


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
    with pytest.raises(StageError, match="exactly the eleven sections"):
        DeckPagePlan.from_counts({**PAGE_PLAN.counts(), "appendix": 1})
    with pytest.raises(StageError, match="expected 20-27"):
        DeckPagePlan.from_counts({**PAGE_PLAN.counts(), "three_acts": 1})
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
        replace(section, visual_ids=()) if section.name == "three_acts" else section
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
    assert any(slide.visual_ids for slide in plan if slide.section == "three_acts")


def test_slide_plan_rejects_a_content_section_without_available_visuals() -> None:
    report = _report()
    result_visuals = set(VISUALS_BY_SECTION["three_acts"])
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
        elif section.name == "three_acts":
            section = replace(
                section,
                visual_ids=tuple(
                    visual for visual in section.visual_ids if visual != "agreement_scatter"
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
        assert any(slide.visual_ids for slide in plan if slide.section == name), name


def test_slide_plan_rejects_a_report_section_title() -> None:
    report = _report()
    sections = tuple(
        replace(section, title="隨意的 claim title") if section.name == "three_acts" else section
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
    for index in range(10, 19):
        notes = prs.slides[index - 1].notes_slide.notes_text_frame.text
        assert "數字來源" in notes
        assert "run_id=" in notes
    assert "demo_mae" in prs.slides[9].notes_slide.notes_text_frame.text
    assert "takeaway：" in prs.slides[9].notes_slide.notes_text_frame.text


@requires_pdf_tools
def test_built_deck_embeds_the_script_opening_line(
    tmp_path_factory: pytest.TempPathFactory,
    png: Path,
) -> None:
    claims = {section: f"claim for {section}" for section in PAGE_PLAN.counts()}
    out_dir = tmp_path_factory.mktemp("deck-claims")
    build = _build(_report(), _registry(png), out_dir, claims=claims)
    prs = Presentation(build.pptx_path)

    for slide, plan in zip(prs.slides, build.plan, strict=True):
        notes = slide.notes_slide.notes_text_frame.text
        assert f"講稿開場：{claims[plan.section]}" in notes


@requires_pdf_tools
def test_footer_does_not_repeat_the_section_title(valid_build) -> None:
    prs = Presentation(valid_build.pptx_path)
    for slide, plan in zip(prs.slides, valid_build.plan, strict=True):
        footer = next(shape for shape in slide.shapes if shape.name == "footer")
        footer_text = footer.text_frame.text
        assert "區段" not in footer_text
        title = SECTION_TITLES.get(plan.section)
        if title is not None:
            assert title not in footer_text


@requires_pdf_tools
def test_no_visible_slide_text_names_files_or_paths(valid_build) -> None:
    """Slides must never cite file paths or file names (reader-facing copy).

    Units (steps/min), fractions (9/11), and published DOI/arXiv/GitHub links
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
            text += "\n" + "\n".join(f"{entry.title} {entry.start_page}" for entry in report.toc)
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
        body = _body(prs.slides[18])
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
            "來源 deck#methods[P2]",
            "來源 unknown",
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
def test_qa_catches_missing_number_sources_in_three_acts_notes(
    valid_build,
    tmp_path: Path,
    png: Path,
) -> None:
    def strip_run_id(prs) -> None:
        frame = prs.slides[9].notes_slide.notes_text_frame
        frame.text = frame.text.replace("run_id=", "run=")

    path = _tampered(valid_build, tmp_path / "notes.pptx", strip_run_id)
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
