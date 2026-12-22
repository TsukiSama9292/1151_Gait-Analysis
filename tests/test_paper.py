"""Tests for the five-page Traditional Chinese conference paper."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from docx import Document

from gait_analysis import paper as paper_module
from gait_analysis.bibliography import FULL_REFERENCES, format_reference_list
from gait_analysis.errors import StageError
from gait_analysis.manifest import sha256_file
from gait_analysis.paper import (
    PAPER_FIGURE_IDS,
    PAPER_KEYWORDS,
    PAPER_MAX_PAGES,
    PAPER_PLACEHOLDERS,
    PAPER_REFERENCE_COUNT,
    PAPER_REFERENCES,
    PAPER_REQUIRED_SECTION_TITLES,
    PAPER_SCHEMA_VERSION,
    PAPER_TARGET_PAGES,
    PAPER_TITLE,
    PaperBuild,
    audit_paper,
    build_paper,
    read_pdf_page_count,
)
from gait_analysis.report import ReportData, report_from_payload
from gait_analysis.visuals import VisualRegistry, registry_from_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "deck_numbers.json"
VISUALS_PATH = REPO_ROOT / "results" / "visual_assets.json"
DECK_MANIFEST_PATH = REPO_ROOT / "results" / "deck_manifest.json"
PAPER_MANIFEST_PATH = REPO_ROOT / "results" / "paper_manifest.json"

PDF_TOOLS_AVAILABLE = shutil.which("pdfinfo") is not None and (
    shutil.which("soffice") is not None or shutil.which("libreoffice") is not None
)
requires_pdf_tools = pytest.mark.skipif(
    not PDF_TOOLS_AVAILABLE,
    reason="LibreOffice/pdfinfo are not installed",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d+(?![A-Za-z0-9])")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PARTICIPANT_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:P\d{2,}|OAW\d+|participant[_ ]?\d+)",
    re.IGNORECASE,
)
_REFERENCE_RE = re.compile(r"^\[\d+\]\s")


def _inputs() -> tuple[ReportData, VisualRegistry]:
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    registry = registry_from_payload(json.loads(VISUALS_PATH.read_text(encoding="utf-8")))
    return report, registry


def _build(
    report: ReportData,
    registry: VisualRegistry,
    out_dir: Path,
    *,
    basename: str = "paper-test",
    allow_dirty: bool = True,
) -> PaperBuild:
    return build_paper(
        report,
        registry,
        out_dir=out_dir,
        repo_root=REPO_ROOT,
        basename=basename,
        source_report_sha256=sha256_file(REPORT_PATH),
        source_report_path=registry.source_report_path,
        source_visuals_sha256=sha256_file(VISUALS_PATH),
        source_visuals_path="results/visual_assets.json",
        allow_dirty=allow_dirty,
    )


def _audit_checks(
    docx_path: Path,
    build: PaperBuild,
    *,
    report: ReportData,
    registry: VisualRegistry,
    numbers_used: dict[str, str] | None = None,
    page_count: int = PAPER_TARGET_PAGES,
) -> dict[str, paper_module.PaperCheck]:
    checks = audit_paper(
        docx_path,
        report=report,
        registry=registry,
        page_count=page_count,
        references=list(build.references),
        numbers_used=build.numbers_used if numbers_used is None else numbers_used,
        require_clean=False,
    )
    return {check.name: check for check in checks}


@pytest.fixture(scope="module")
def committed_inputs() -> tuple[ReportData, VisualRegistry]:
    return _inputs()


@pytest.fixture(scope="module")
def paper_build(
    tmp_path_factory: pytest.TempPathFactory,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> PaperBuild:
    if not PDF_TOOLS_AVAILABLE:
        pytest.skip("LibreOffice/pdfinfo are not installed")
    report, registry = committed_inputs
    out_dir = tmp_path_factory.mktemp("paper-build")
    return _build(report, registry, out_dir)


@requires_pdf_tools
def test_paper_build_is_exactly_five_a4_pages(paper_build: PaperBuild) -> None:
    assert PAPER_TARGET_PAGES == PAPER_MAX_PAGES == 5
    assert paper_build.page_count == 5
    assert read_pdf_page_count(paper_build.pdf_path) == 5
    assert paper_build.docx_path.is_file()
    assert paper_build.pdf_path.is_file()
    assert [check.name for check in paper_build.checks] == [
        "format",
        "pages",
        "abstract",
        "placeholders",
        "figures_tables",
        "references",
        "copy",
        "numbers",
        "media_privacy",
    ]
    assert all(check.ok for check in paper_build.checks), [
        check for check in paper_build.checks if not check.ok
    ]
    doc = Document(str(paper_build.docx_path))
    section = doc.sections[0]
    assert abs(section.page_width.cm - 21.0) < 0.2
    assert abs(section.page_height.cm - 29.7) < 0.2
    assert doc.styles["Normal"].font.size.pt == pytest.approx(12.0)


@requires_pdf_tools
def test_paper_has_three_figures_two_tables_and_chinese_captions(
    paper_build: PaperBuild,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    _report, registry = committed_inputs
    doc = Document(str(paper_build.docx_path))
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs]
    figure_captions = [text for text in paragraphs if re.match(r"^圖\s*\d+", text)]
    table_captions = [text for text in paragraphs if re.match(r"^表\s*\d+", text)]

    assert len(doc.inline_shapes) == 3
    assert len(doc.tables) == 2
    assert len(figure_captions) == 3
    assert len(table_captions) == 2
    assert paper_build.figure_ids == PAPER_FIGURE_IDS
    for caption in [*figure_captions, *table_captions]:
        assert "單位" in caption or "無量測單位" in caption
    for index, text in enumerate(paragraphs):
        if re.match(r"^(?:圖|表)\s*\d+", text):
            assert "說明：" in paragraphs[index + 1]
            assert "資料來源：研究結果彙整報告" not in paragraphs[index + 1]
    assets = {asset.id: asset for asset in registry.assets}
    for figure_id in PAPER_FIGURE_IDS:
        assert assets[figure_id].contains_identifiable_media is False


@requires_pdf_tools
def test_paper_abstract_keywords_placeholders_and_structure(
    paper_build: PaperBuild,
) -> None:
    doc = Document(str(paper_build.docx_path))
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs]
    full_text = "\n".join(paragraphs)

    assert paragraphs[0] == PAPER_TITLE
    for label, placeholder in PAPER_PLACEHOLDERS:
        assert f"{label}：{placeholder}" in full_text
    abstract = paragraphs[paragraphs.index("摘要") + 1]
    cjk_count = len(_CJK_RE.findall(abstract))
    assert 250 <= cjk_count <= 350, cjk_count
    assert "高齡者" in abstract and "步頻" in abstract
    keyword_line = next(text for text in paragraphs if text.startswith("關鍵詞："))
    for keyword in PAPER_KEYWORDS:
        assert keyword in keyword_line

    heading_paragraphs = [text for text in paragraphs if text]
    positions = []
    for title in PAPER_REQUIRED_SECTION_TITLES:
        matches = [
            index
            for index, text in enumerate(heading_paragraphs)
            if text.startswith(("1. ", "2. ", "3. ", "4. ", "5. "))
            and title in text
            or text.startswith(title)
        ]
        assert matches, title
        positions.append(matches[0])
    assert positions == sorted(positions)
    assert heading_paragraphs[positions[-1]].startswith("參考文獻")
    assert "Before" in full_text and "After" in full_text
    assert "不主張" in full_text
    assert not _EMAIL_RE.search(full_text)
    assert not _PARTICIPANT_ID_RE.search(full_text)


@requires_pdf_tools
def test_paper_references_are_the_shared_ieee_prefix(paper_build: PaperBuild) -> None:
    doc = Document(str(paper_build.docx_path))
    references = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if _REFERENCE_RE.match(paragraph.text.strip())
    ]
    expected = format_reference_list(FULL_REFERENCES[:PAPER_REFERENCE_COUNT])

    assert len(references) == PAPER_REFERENCE_COUNT == 13
    assert references == list(expected)
    for index, (reference, entry) in enumerate(
        zip(PAPER_REFERENCES, references, strict=True), start=1
    ):
        assert entry.startswith(f"[{index}] ")
        assert reference.title in entry
        assert reference.authors[0] in entry
        assert str(reference.year) in entry
        identifier = reference.doi or reference.arxiv or reference.url
        assert identifier is not None
        assert identifier in entry
        assert reference.venue is None or reference.venue in entry
    assert list(paper_build.references) == list(expected)


@requires_pdf_tools
def test_paper_copy_has_no_internal_codes_or_unexplained_jargon(
    paper_build: PaperBuild,
) -> None:
    doc = Document(str(paper_build.docx_path))
    paragraphs = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if not _REFERENCE_RE.match(paragraph.text.strip())
    ]
    table_cells = [
        cell.text.strip() for table in doc.tables for row in table.rows for cell in row.cells
    ]
    full_text = "\n".join([*paragraphs, *table_cells])

    assert not _INTERNAL_CODE_RE.findall(full_text)
    assert "受試者" not in full_text
    assert "結案" not in full_text
    assert "期末階段" in full_text
    for banned in ("MAE", "coverage", "steps/min", "pose estimation", "bootstrap"):
        assert banned not in full_text


@requires_pdf_tools
def test_paper_copy_has_consistent_number_spacing_and_hit_proportion_wording(
    paper_build: PaperBuild,
) -> None:
    doc = Document(str(paper_build.docx_path))
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs]
    table_cells = [
        cell.text.strip() for table in doc.tables for row in table.rows for cell in row.cells
    ]
    full_text = "\n".join([*paragraphs, *table_cells])

    assert "12個" not in full_text
    assert "12 個排名改變" in full_text
    assert "步／分鐘 下" not in full_text
    assert "命中 81.8%" not in full_text
    assert "命中 90.9%" not in full_text
    assert any("命中比例 81.8%" in cell for cell in table_cells)
    assert any("命中比例 90.9%" in cell for cell in table_cells)


@requires_pdf_tools
def test_paper_copy_states_interval_source_and_difference_direction(
    paper_build: PaperBuild,
) -> None:
    doc = Document(str(paper_build.docx_path))
    paragraphs = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    table_text = "\n".join(
        cell.text for table in doc.tables for row in table.rows for cell in row.cells
    )

    assert "共形區間以 Detectron 的步頻估計建立" in paragraphs
    assert "Detectron 的誤差減去加權方法為 -0.05 步／分鐘（負值代表加權方法誤差較大）" in paragraphs
    assert "加權方法誤差較大" in table_text
    assert "與 Detectron 差異" not in table_text


@requires_pdf_tools
def test_paper_numbers_are_interpolated_from_the_canonical_report(
    paper_build: PaperBuild,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    report, _registry = committed_inputs
    doc = Document(str(paper_build.docx_path))
    full_text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    full_text += "\n" + "\n".join(
        cell.text for table in doc.tables for row in table.rows for cell in row.cells
    )

    assert {
        "n_participants",
        "n_complete_case_clips",
        "p2_mae",
        "b3_mae",
        "b5_mae",
        "g1_threshold",
        "coverage_actual",
        "calibration_primary_80_coverage",
        "calibration_primary_90_coverage",
        "weights_grid_oof_mae",
    } <= set(paper_build.numbers_used)
    for key, rendered in paper_build.numbers_used.items():
        assert rendered == report.number_text(key)
        assert rendered in full_text


@requires_pdf_tools
def test_audit_catches_tampered_numbers(
    paper_build: PaperBuild,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    report, registry = committed_inputs
    tampered = {**paper_build.numbers_used, "p2_mae": "999.99"}
    checks = _audit_checks(
        paper_build.docx_path,
        paper_build,
        report=report,
        registry=registry,
        numbers_used=tampered,
    )
    assert not checks["numbers"].ok
    assert "p2_mae" in checks["numbers"].detail

    missing = dict(paper_build.numbers_used)
    missing.pop("p2_mae")
    checks = _audit_checks(
        paper_build.docx_path,
        paper_build,
        report=report,
        registry=registry,
        numbers_used=missing,
    )
    assert not checks["numbers"].ok
    assert "missing keys" in checks["numbers"].detail


@requires_pdf_tools
def test_audit_catches_participant_data_and_internal_codes(
    tmp_path: Path,
    paper_build: PaperBuild,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    report, registry = committed_inputs
    tampered_path = tmp_path / "tampered.docx"
    shutil.copyfile(paper_build.docx_path, tampered_path)
    doc = Document(str(tampered_path))
    target = next(
        paragraph for paragraph in doc.paragraphs if paragraph.text.startswith("點估計需要區間")
    )
    target.text = target.text + " B3 與受試者 P0042。"
    doc.save(str(tampered_path))

    checks = _audit_checks(
        tampered_path,
        paper_build,
        report=report,
        registry=registry,
    )
    assert not checks["copy"].ok
    assert "internal codes" in checks["copy"].detail
    assert "受試者" in checks["copy"].detail
    assert not checks["placeholders"].ok
    assert "participant identifier" in checks["placeholders"].detail
    assert not checks["media_privacy"].ok
    assert "participant media" in checks["media_privacy"].detail


@requires_pdf_tools
def test_audit_catches_wrong_structure_abstract_and_keywords(
    tmp_path: Path,
    paper_build: PaperBuild,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    report, registry = committed_inputs
    tampered_path = tmp_path / "missing-table.docx"
    shutil.copyfile(paper_build.docx_path, tampered_path)
    doc = Document(str(tampered_path))
    table = doc.tables[0]._element
    table.getparent().remove(table)
    paragraphs = list(doc.paragraphs)
    abstract_index = next(
        index for index, paragraph in enumerate(paragraphs) if paragraph.text.strip() == "摘要"
    )
    paragraphs[abstract_index + 1].text = "太短的摘要。"
    keyword_line = next(
        paragraph for paragraph in paragraphs if paragraph.text.startswith("關鍵詞：")
    )
    keyword_line.text = ""
    doc.save(str(tampered_path))

    checks = _audit_checks(
        tampered_path,
        paper_build,
        report=report,
        registry=registry,
    )
    assert not checks["figures_tables"].ok
    assert "tables" in checks["figures_tables"].detail
    assert not checks["abstract"].ok
    assert "characters" in checks["abstract"].detail


@requires_pdf_tools
def test_build_rejects_an_overlong_pdf_and_removes_stale_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    committed_inputs: tuple[ReportData, VisualRegistry],
) -> None:
    report, registry = committed_inputs
    out_dir = tmp_path / "overlong"
    out_dir.mkdir()
    stale_docx = out_dir / "too-long.docx"
    stale_pdf = out_dir / "too-long.pdf"
    stale_docx.write_bytes(b"stale docx")
    stale_pdf.write_bytes(b"stale pdf")
    monkeypatch.setattr(paper_module, "PAPER_MAX_PAGES", 4)

    with pytest.raises(
        StageError,
        match=r"\[paper\] paper exceeds the 4-page limit: got 5 pages",
    ) as excinfo:
        _build(report, registry, out_dir, basename="too-long")

    assert excinfo.value.stage == "paper"
    assert not stale_docx.exists()
    assert not stale_pdf.exists()
    assert list(out_dir.iterdir()) == []


def test_runner_requires_the_report_manifest(tmp_path: Path) -> None:
    from gait_analysis.cli import paper as runner

    with pytest.raises(StageError, match="report manifest not found"):
        runner.load_validated_inputs(
            report_path=REPORT_PATH,
            report_manifest_path=tmp_path / "missing.manifest.json",
            visuals_path=VISUALS_PATH,
            repo_root=REPO_ROOT,
            allow_dirty=True,
        )


def test_runner_rejects_a_tampered_report(tmp_path: Path) -> None:
    from gait_analysis.cli import paper as runner

    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    payload["numbers"]["p2_mae"]["value"] = 999.0
    report_path = tmp_path / "deck_numbers.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / "deck_numbers.manifest.json"
    manifest_path.write_text(
        REPORT_PATH.with_suffix(".manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(StageError, match="SHA256"):
        runner.load_validated_inputs(
            report_path=report_path,
            report_manifest_path=manifest_path,
            visuals_path=VISUALS_PATH,
            repo_root=REPO_ROOT,
            allow_dirty=True,
        )


def test_cli_paper_default_basename_is_the_final_report() -> None:
    from gait_analysis.cli import paper as runner

    assert re.fullmatch(r"成果報告書_\d{4}-\d{2}-\d{2}", runner.DEFAULT_BASENAME)


def test_runner_rejects_a_dirty_report_without_override(tmp_path: Path) -> None:
    from gait_analysis.cli import paper as runner

    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    payload["git_dirty"] = True
    report_path = tmp_path / "deck_numbers.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / "deck_numbers.manifest.json"
    manifest_path.write_text(
        REPORT_PATH.with_suffix(".manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    with pytest.raises(StageError, match="dirty tree"):
        runner.load_validated_inputs(
            report_path=report_path,
            report_manifest_path=manifest_path,
            visuals_path=VISUALS_PATH,
            repo_root=REPO_ROOT,
            allow_dirty=False,
        )


def test_runner_failure_removes_stale_outputs_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gait_analysis.cli import paper as runner

    out_dir = tmp_path / "paper"
    out_dir.mkdir()
    stale_docx = out_dir / "forced-failure.docx"
    stale_pdf = out_dir / "forced-failure.pdf"
    stale_docx.write_bytes(b"old docx")
    stale_pdf.write_bytes(b"old pdf")
    manifest_path = tmp_path / "paper_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    def fail_build(*args: object, **kwargs: object) -> PaperBuild:
        raise StageError("paper", "forced build failure")

    monkeypatch.setattr(runner, "build_paper", fail_build)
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
    assert not stale_docx.exists()
    assert not stale_pdf.exists()


def test_runner_input_failure_removes_stale_outputs_and_manifest(
    tmp_path: Path,
) -> None:
    from gait_analysis.cli import paper as runner

    out_dir = tmp_path / "paper"
    out_dir.mkdir()
    stale_docx = out_dir / "stale.docx"
    stale_pdf = out_dir / "stale.pdf"
    stale_docx.write_bytes(b"old docx")
    stale_pdf.write_bytes(b"old pdf")
    manifest_path = tmp_path / "paper_manifest.json"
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
    assert not stale_docx.exists()
    assert not stale_pdf.exists()


def test_runner_rejects_dirty_worktree_without_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from gait_analysis.cli import paper as runner

    out_dir = tmp_path / "paper"
    out_dir.mkdir()
    stale_docx = out_dir / "dirty.docx"
    stale_pdf = out_dir / "dirty.pdf"
    stale_docx.write_bytes(b"old docx")
    stale_pdf.write_bytes(b"old pdf")
    manifest_path = tmp_path / "paper_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    fake_report = SimpleNamespace(
        provenance=SimpleNamespace(
            run_id="dirty-run",
            code_commit="0" * 40,
            config_sha256="0" * 64,
            uv_lock_sha256="0" * 64,
        )
    )
    monkeypatch.setattr(
        runner,
        "load_validated_inputs",
        lambda **kwargs: (fake_report, {}, object()),
    )
    monkeypatch.setattr(
        runner,
        "new_run_manifest",
        lambda **kwargs: SimpleNamespace(git_dirty=True),
    )

    def fail_build(*args: object, **kwargs: object) -> object:
        raise AssertionError("build must not run on a dirty worktree")

    monkeypatch.setattr(runner, "build_paper", fail_build)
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
    assert "clean worktree" in err
    assert "--allow-dirty" in err
    assert not manifest_path.exists()
    assert not stale_docx.exists()
    assert not stale_pdf.exists()


def test_runner_manifest_write_failure_removes_outputs_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from gait_analysis.cli import paper as runner

    out_dir = tmp_path / "paper"
    out_dir.mkdir()
    docx = out_dir / "manifest-failure.docx"
    pdf = out_dir / "manifest-failure.pdf"
    manifest_path = tmp_path / "paper_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    def fake_build(*args: object, **kwargs: object) -> SimpleNamespace:
        docx.write_bytes(b"new docx")
        pdf.write_bytes(b"new pdf")
        return SimpleNamespace(
            docx_path=docx,
            pdf_path=pdf,
            page_count=PAPER_TARGET_PAGES,
            checks=(),
            numbers_used={},
            figure_ids=(),
            references=(),
        )

    def fail_write(path: Path, payload: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(runner, "build_paper", fake_build)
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
    assert not docx.exists()
    assert not pdf.exists()


@requires_pdf_tools
def test_runner_writes_the_paper_manifest_and_matches_the_report_version(
    tmp_path: Path,
) -> None:
    from gait_analysis.cli import paper as runner

    out_dir = tmp_path / "paper"
    manifest_path = tmp_path / "paper_manifest.json"
    exit_code = runner.main(
        [
            "--allow-dirty",
            "--out-dir",
            str(out_dir),
            "--manifest",
            str(manifest_path),
            "--basename",
            "cli-paper",
        ]
    )
    assert exit_code == 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    notes = manifest["notes"]

    assert manifest["config"]["schema_version"] == PAPER_SCHEMA_VERSION
    assert notes["stage"] == "paper"
    assert notes["page_count"] == 5
    assert notes["source_report"]["run_id"] == report.provenance.run_id
    assert notes["source_report"]["sha256"] == sha256_file(REPORT_PATH)
    assert notes["source_visuals"]["sha256"] == sha256_file(VISUALS_PATH)
    assert all(check["ok"] for check in notes["checks"])
    assert len(manifest["outputs"]) == 2
    outputs = {Path(entry["path"]).suffix: entry for entry in manifest["outputs"]}
    assert set(outputs) == {".docx", ".pdf"}
    for suffix, filename in ((".docx", "cli-paper.docx"), (".pdf", "cli-paper.pdf")):
        path = out_dir / filename
        assert path.is_file()
        assert outputs[suffix]["sha256"] == sha256_file(path)
        assert outputs[suffix]["bytes"] == path.stat().st_size
    if DECK_MANIFEST_PATH.is_file():
        deck_manifest = json.loads(DECK_MANIFEST_PATH.read_text(encoding="utf-8"))
        assert notes["source_report"]["run_id"] == deck_manifest["notes"]["source_report"]["run_id"]


def test_committed_paper_manifest_records_clean_provenance() -> None:
    if not PAPER_MANIFEST_PATH.is_file():
        pytest.skip("paper manifest has not been generated yet")
    manifest = json.loads(PAPER_MANIFEST_PATH.read_text(encoding="utf-8"))
    report_payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report = report_from_payload(report_payload)
    notes = manifest["notes"]

    assert manifest["git_dirty"] is False
    assert manifest["config"]["schema_version"] == PAPER_SCHEMA_VERSION
    assert notes["schema_version"] == PAPER_SCHEMA_VERSION
    assert notes["page_count"] == PAPER_TARGET_PAGES == 5
    assert notes["source_report"]["sha256"] == sha256_file(REPORT_PATH)
    assert notes["source_report"]["run_id"] == report_payload["run_id"]
    assert notes["source_visuals"]["sha256"] == sha256_file(VISUALS_PATH)
    assert len(notes["references"]) == PAPER_REFERENCE_COUNT
    assert all(check["ok"] for check in notes["checks"])
    for key, rendered in notes["numbers_used"].items():
        assert rendered == report.number_text(key)
    outputs = manifest["outputs"]
    assert len(outputs) == 2
    assert sorted(Path(entry["path"]).suffix for entry in outputs) == [".docx", ".pdf"]
    for entry in outputs:
        assert re.search(r"成果報告書_\d{4}-\d{2}-\d{2}\.(?:docx|pdf)$", entry["path"]), entry[
            "path"
        ]
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] > 0
    if DECK_MANIFEST_PATH.is_file():
        deck_manifest = json.loads(DECK_MANIFEST_PATH.read_text(encoding="utf-8"))
        assert notes["source_report"]["run_id"] == deck_manifest["notes"]["source_report"]["run_id"]
        assert notes["source_report"]["sha256"] == deck_manifest["notes"]["source_report"]["sha256"]
