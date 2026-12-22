from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from canonical_report import canonical_report

from gait_analysis.errors import StageError
from gait_analysis.manifest import sha256_file
from gait_analysis.report import SECTION_ORDER
from gait_analysis.speaker_script import (
    BUFFER_SECONDS,
    ESTIMATED_MAX_SECONDS,
    MAX_REHEARSAL_SECONDS,
    MIN_REHEARSAL_SECONDS,
    QA_TOPICS,
    REQUIRED_BOUNDARY_PHRASES,
    SCRIPT_SECONDS,
    SpeakerScript,
    audit_script,
    audit_script_numbers,
    audit_templates,
    build_speaker_script,
    check_rehearsal,
    estimate_seconds,
    rehearsal_record,
    render_markdown,
    render_qa_markdown,
    script_section_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "results" / "deck_numbers.json"
REPORT_MANIFEST_PATH = REPO_ROOT / "results" / "deck_numbers.manifest.json"
SCRIPT_PATH = REPO_ROOT / "results" / "speaker_script.json"
DECK_MANIFEST_PATH = REPO_ROOT / "results" / "deck_manifest.json"


def _report():
    return canonical_report()


def _script() -> SpeakerScript:
    return build_speaker_script(
        _report(),
        report_run_id="run-speaker-test",
        report_sha256="a" * 64,
    )


def _load_runner():
    from gait_analysis.cli import speaker_script

    return speaker_script


def _load_deck_runner():
    from gait_analysis.cli import deck

    return deck


def _script_payload() -> dict:
    script = _script()
    return {
        "schema_version": "speaker-script/1",
        "artifact_role": "draft",
        "run_id": "run-script-test",
        "created_at_utc": "2026-12-04T00:00:00+00:00",
        "git_commit": "a" * 40,
        "git_dirty": False,
        "uv_lock_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "report": {
            "path": "results/deck_numbers.json",
            "sha256": sha256_file(REPORT_PATH),
            "manifest_path": "results/deck_numbers.manifest.json",
            "manifest_sha256": sha256_file(REPORT_MANIFEST_PATH),
            "run_id": _report().provenance.run_id,
            "git_commit": _report().provenance.code_commit,
            "git_dirty": False,
            "artifact_role": "canonical",
        },
        "speaking_rate_cpm": script.speaking_rate_cpm,
        "script_seconds": script.total_seconds,
        "buffer_seconds": script.buffer_seconds,
        "character_count": script.character_count,
        "estimated_seconds": script.estimated_seconds,
        "rehearsal": {
            "measured_seconds": None,
            "ok": None,
            "detail": "not recorded",
            "status": "pending_human",
        },
        "sections": [asdict(section) for section in script.sections],
        "qa": [asdict(item) for item in script.qa],
        "numbers_used": script.numbers_used,
        "checks": [asdict(check) for check in audit_script(script, _report())],
    }


def _write_script_artefact(tmp_path: Path, payload: dict) -> tuple[Path, Path]:
    script_path = tmp_path / "speaker_script.json"
    script_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / "speaker_script.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": payload["run_id"],
                "git_commit": payload["git_commit"],
                "config_sha256": payload["config_sha256"],
                "uv_lock_sha256": payload["uv_lock_sha256"],
                "finished_at_utc": "2026-12-04T00:00:01+00:00",
                "outputs": [{"sha256": sha256_file(script_path)}],
            }
        ),
        encoding="utf-8",
    )
    return script_path, manifest_path


def test_script_has_twenty_two_sections_and_the_fixed_time_budget() -> None:
    script = _script()

    assert SCRIPT_SECONDS == 990
    assert BUFFER_SECONDS == 210
    assert [section.key for section in script.sections] == list(SECTION_ORDER)
    assert len(script.sections) == 22
    assert len(script.main_sections) == 20
    assert len(script.backup_sections) == 2
    assert [section.key for section in script.backup_sections] == [
        "backup_thresholds",
        "backup_glossary",
    ]
    assert all(section.backup for section in script.backup_sections)
    assert not any(section.backup for section in script.main_sections)
    assert sum(section.seconds for section in script.main_sections) == 990
    assert all(section.seconds is None for section in script.backup_sections)
    assert script.buffer_seconds == 210
    assert script.total_seconds == 990


def test_spoken_text_fits_each_section_time_allocation() -> None:
    script = _script()

    for section in script.main_sections:
        assert estimate_seconds(section.text) <= section.seconds, section.key
    assert SCRIPT_SECONDS <= script.estimated_seconds <= ESTIMATED_MAX_SECONDS
    assert script.character_count > 0
    manual_estimate = sum(estimate_seconds(section.text) for section in script.main_sections)
    assert script.estimated_seconds == manual_estimate


def test_backup_sections_are_marked_for_isolated_use() -> None:
    script = _script()
    markdown = render_markdown(script)

    assert "## 備用講稿（只在被問到時使用）" in markdown
    for section in script.backup_sections:
        assert section.title.startswith("備用")
        assert any("只在被問到時使用" in line for line in section.lines)
        assert "只在被問到時使用" in markdown


_INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?:RQ[1-4]|[PLBTG]\d|B[1-6])(?![A-Za-z0-9])")


def test_script_copy_has_no_internal_codes() -> None:
    script = _script()
    texts = [line for section in script.sections for line in section.lines]
    for item in script.qa:
        texts.extend((item.question, item.answer, item.boundary))
    offenders = sorted(
        {match.group(0) for text in texts for match in _INTERNAL_CODE_RE.finditer(text)}
    )
    assert not offenders


def test_script_uses_only_deck_number_placeholders() -> None:
    script = _script()

    assert script.number_keys
    assert all(key in _report().numbers for key in script.number_keys)
    ok, detail = audit_script_numbers(script, _report())
    assert ok, detail


def test_number_audit_catches_an_injected_value() -> None:
    script = _script()
    tampered = replace(
        script,
        sections=(
            replace(script.sections[0], lines=("硬編碼 999.9 steps/min",)),
            *script.sections[1:],
        ),
    )

    with pytest.raises(StageError, match="does not match its authored template"):
        audit_script_numbers(tampered, _report())


def test_number_audit_rejects_a_literal_deck_value() -> None:
    with pytest.raises(StageError, match="literal numbers"):
        audit_templates(("為什麼只有 11 位？",), numbers_used={})


@pytest.mark.parametrize(
    "template",
    ("為什麼只有十一位？", "有十一人。", "佔十一%。", "這是第十一次排練。"),
)
def test_number_audit_rejects_chinese_numerals(template: str) -> None:
    with pytest.raises(StageError, match="Chinese numerals"):
        audit_templates((template,), numbers_used={})


def test_number_audit_rejects_a_literal_percentage() -> None:
    with pytest.raises(StageError, match="literal numbers"):
        audit_templates(("coverage 是 58%。",), numbers_used={})


def test_number_audit_rejects_an_unknown_placeholder() -> None:
    with pytest.raises(StageError, match="has no not_a_deck_number"):
        audit_templates(
            ("coverage 是 {not_a_deck_number}。",),
            numbers_used={"not_a_deck_number": "58%"},
            report=_report(),
        )


def test_number_audit_checks_the_report_value() -> None:
    script = _script()
    tampered = replace(
        script,
        numbers_used={**script.numbers_used, "p2_mae": "999.00 steps/min"},
    )

    with pytest.raises(StageError, match="expected"):
        audit_script_numbers(tampered, _report())


def test_runner_rejects_a_tampered_report(tmp_path: Path) -> None:
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    payload["numbers"]["p2_mae"]["value"] = 999.0
    report_path = tmp_path / "deck_numbers.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = tmp_path / "deck_numbers.manifest.json"
    manifest_path.write_text(
        REPORT_MANIFEST_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    runner = _load_runner()
    with pytest.raises(StageError, match="SHA256"):
        runner.load_validated_report(report_path, manifest_path, REPO_ROOT)


def test_runner_requires_the_report_manifest(tmp_path: Path) -> None:
    runner = _load_runner()

    with pytest.raises(StageError, match="report manifest not found"):
        runner.load_validated_report(REPORT_PATH, tmp_path / "missing.json", REPO_ROOT)


def test_deck_runner_requires_the_script_manifest(tmp_path: Path) -> None:
    runner = _load_deck_runner()
    script_path, _manifest_path = _write_script_artefact(tmp_path, _script_payload())

    with pytest.raises(StageError, match="speaker script manifest not found"):
        runner.load_validated_script(
            script_path,
            tmp_path / "missing.manifest.json",
            report_path=REPORT_PATH,
            report=_report(),
        )


def test_deck_runner_accepts_a_valid_draft_and_returns_script_lines(tmp_path: Path) -> None:
    runner = _load_deck_runner()
    payload = _script_payload()
    script_path, manifest_path = _write_script_artefact(tmp_path, payload)

    source = runner.load_validated_script(
        script_path,
        manifest_path,
        report_path=REPORT_PATH,
        report=_report(),
    )

    assert source.script_lines == script_section_lines(_report())
    assert source.payload["artifact_role"] == "draft"


def test_deck_runner_rejects_a_tampered_claim(tmp_path: Path) -> None:
    runner = _load_deck_runner()
    payload = _script_payload()
    payload["sections"][0]["lines"] = ["手改的開場 claim"]
    script_path, manifest_path = _write_script_artefact(tmp_path, payload)

    with pytest.raises(StageError, match="sections do not match the canonical report"):
        runner.load_validated_script(
            script_path,
            manifest_path,
            report_path=REPORT_PATH,
            report=_report(),
        )


def test_deck_runner_rejects_a_failed_script_check(tmp_path: Path) -> None:
    runner = _load_deck_runner()
    payload = _script_payload()
    payload["checks"][0]["ok"] = False
    script_path, manifest_path = _write_script_artefact(tmp_path, payload)

    with pytest.raises(StageError, match="audit checks are not all passing"):
        runner.load_validated_script(
            script_path,
            manifest_path,
            report_path=REPORT_PATH,
            report=_report(),
        )


def test_qa_has_the_twenty_required_topics() -> None:
    script = _script()

    assert [item.topic for item in script.qa] == list(QA_TOPICS)
    assert len(script.qa) == 20
    assert {
        "sample_size",
        "external_validation",
        "clinical",
        "novelty",
        "weights_negative",
        "interval_value",
    } <= {item.topic for item in script.qa}
    for item in script.qa:
        assert item.question.endswith("？")
        sentences = [part for part in item.answer.split("。") if part.strip()]
        assert 2 <= len(sentences) <= 4, item.topic
        assert item.answer.endswith("。"), item.topic
        assert item.boundary.strip()
    boundaries = "\n".join(item.boundary for item in script.qa)
    for phrase in REQUIRED_BOUNDARY_PHRASES:
        assert phrase in boundaries


def test_script_explains_the_required_terms_in_chinese() -> None:
    text = "\n".join(section.text for section in _script().sections)

    for phrase in (
        "關節點",
        "每分鐘步數",
        "平均絕對誤差",
        "預測值",
        "參考值",
        "可保留的比例",
        "共形預測",
        "共同失效",
        "多個模型",
    ):
        assert phrase in text, phrase
    for banned in (
        "pose estimation",
        "cadence",
        "MAE",
        "coverage",
        "common-mode",
        "bootstrap",
        "pipeline",
        "manifest",
        "fail-closed",
        "受試者",
    ):
        assert banned not in text, banned


def test_copy_audit_rejects_jargon_codes_and_unrendered_placeholders() -> None:
    script = _script()
    first = script.sections[0]
    for bad in ("受試者", "MAE", "coverage", "P2", "{sample}", "gap"):
        tampered = replace(
            script,
            sections=(replace(first, lines=(f"測試 {bad}",)), *script.sections[1:]),
        )
        checks = {check.name: check for check in audit_script(tampered, _report())}
        assert not checks["copy"].ok, bad


def test_markdown_contains_timing_qa_and_provenance() -> None:
    script = _script()
    markdown = render_markdown(script)

    assert "16:30" in markdown
    assert "210 秒" in markdown
    assert "20 分鐘版" in markdown
    assert "run-speaker-test" in markdown
    assert "### 1. 封面" in markdown
    assert "## 問與答" in markdown
    assert "為什麼只有 11 位" in markdown
    assert "尚未實測" in markdown
    assert "只在被問到時使用" in markdown
    assert "回答完後，用一句話接回剛才的主線" in markdown
    assert "uv run gait speaker-script" in markdown
    assert "scripts/build_speaker_script.py" not in markdown
    assert "{" not in markdown
    for banned in (
        "CJK",
        "Latin",
        "token",
        "placeholder",
        "canonical",
        "steps/min",
        "Q&A",
        "Before / After",
    ):
        assert banned not in markdown, banned


def test_qa_markdown_lists_every_topic_and_boundary() -> None:
    script = _script()
    markdown = render_qa_markdown(script)

    assert "口試問答準備" in markdown
    for item in script.qa:
        assert item.question in markdown
        assert item.boundary in markdown
    for phrase in REQUIRED_BOUNDARY_PHRASES:
        assert phrase in markdown
    assert "回答完後，用一句話接回剛才的主線" in markdown
    assert "另附邊界句" in markdown
    assert "{" not in markdown
    for banned in (
        "CJK",
        "Latin",
        "token",
        "placeholder",
        "canonical",
        "steps/min",
        "Q&A",
        "Before / After",
    ):
        assert banned not in markdown, banned


def test_rehearsal_record_is_explicit_about_human_measurement() -> None:
    pending = rehearsal_record(None)
    assert pending.status == "pending_human"
    assert pending.measured_seconds is None
    assert pending.ok is None

    inside = rehearsal_record(MIN_REHEARSAL_SECONDS + 1)
    assert inside.status == "recorded"
    assert inside.ok is True

    outside = rehearsal_record(MAX_REHEARSAL_SECONDS + 1)
    assert outside.ok is False
    with pytest.raises(StageError, match="rehearsal"):
        check_rehearsal(0)


def test_script_section_lines_match_the_rendered_script() -> None:
    script = _script()
    lines = script_section_lines(_report())

    for section in script.sections:
        assert lines[section.key] == section.lines


def test_numbers_used_match_the_canonical_report() -> None:
    script = _script()
    report = _report()

    assert all(value == report.number_text(key) for key, value in script.numbers_used.items())


def test_audit_script_reports_every_check() -> None:
    checks = audit_script(_script(), _report())

    assert [check.name for check in checks] == [
        "sections",
        "timing",
        "numbers",
        "qa",
        "copy",
        "terms",
    ]
    assert all(check.ok for check in checks)


def test_rendered_script_has_no_duplicated_units_or_awkward_spacing() -> None:
    script = _script()
    lines = [line for section in script.sections for line in section.lines]
    qa_lines = [text for item in script.qa for text in (item.question, item.answer, item.boundary)]
    rendered = "\n".join([*lines, *qa_lines])

    assert "例 例" not in rendered
    assert "步／分鐘 超過" not in rendered
    assert "共同失效目前只偵測到 1 例" in rendered
    assert "目前只觀察到 1 例" in rendered


def test_spoken_copy_states_directions_sources_and_selection() -> None:
    script = _script()
    sections = {section.key: section.text for section in script.sections}
    answers = {item.topic: item.answer for item in script.qa}

    assert "模型分歧最大的片段" in sections["why_trust"]
    assert "具完整覆蓋的最短視窗是 4.00 秒" in sections["robustness"]
    assert "12 個條件都沒達標" in sections["robustness"]
    assert "這裡用的是 Detectron 的估計，不是本研究方法" in sections["calibration"]
    direction = "Detectron 的誤差減去加權方法是 -0.05 步／分鐘，負值代表加權方法誤差較大"
    assert direction in sections["weights"]
    assert direction in answers["weights_negative"]
    for topic in ("calibration_sensitivity", "calibration_risk", "interval_value"):
        assert "以 Detectron 的估計建立" in answers[topic], topic

    spoken = "\n".join([*sections.values(), *answers.values()])
    for phrase in ("代表片段", "最短可用視窗", "加權方法與 Detectron 的差異"):
        assert phrase not in spoken, phrase


def test_timeline_spoken_copy_matches_locked_dates_and_final_stage() -> None:
    script = _script()
    section = next(section for section in script.sections if section.key == "timeline")
    text = "\n".join(section.lines)

    assert "十二月五日進入校準與最終報告" in text
    assert "十二月九日訂定期末報告目標檔名" in text
    assert "十二月十日完成校準工作與參考文獻查核。" in text
    assert "結案" not in text
    assert "交付封存" not in text
    assert "校準與最終規格定案" not in text


def test_script_copy_uses_final_stage_terminology() -> None:
    script = _script()
    rendered = "\n".join(
        [
            *(section.title for section in script.sections),
            *(line for section in script.sections for line in section.lines),
            *(text for item in script.qa for text in (item.question, item.answer, item.boundary)),
        ]
    )
    assert "從提案到期末階段：前後對照" in rendered
    assert "結案" not in rendered


def test_committed_docs_match_the_script_generator() -> None:
    script_doc = REPO_ROOT / "docs" / "speaker-script.md"
    qa_doc = REPO_ROOT / "docs" / "qa.md"
    if not (SCRIPT_PATH.is_file() and script_doc.is_file() and qa_doc.is_file()):
        pytest.skip("speaker script artefacts have not been generated yet")

    payload = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    expected = build_speaker_script(
        _report(),
        report_run_id=payload["report"]["run_id"],
        report_sha256=payload["report"]["sha256"],
    )
    rehearsal = rehearsal_record(payload["rehearsal"]["measured_seconds"])

    assert script_doc.read_text(encoding="utf-8") == render_markdown(expected, rehearsal)
    assert qa_doc.read_text(encoding="utf-8") == render_qa_markdown(expected)


def test_committed_speaker_script_manifest_matches_outputs() -> None:
    manifest_path = SCRIPT_PATH.with_suffix(".manifest.json")
    if not (SCRIPT_PATH.is_file() and manifest_path.is_file()):
        pytest.skip("speaker script artefacts have not been generated yet")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = {entry["path"]: entry for entry in manifest["outputs"]}
    assert set(outputs) == {
        "results/speaker_script.json",
        "docs/speaker-script.md",
        "docs/qa.md",
    }
    for relative_path, entry in outputs.items():
        path = REPO_ROOT / relative_path
        assert entry["sha256"] == sha256_file(path)
        assert entry["bytes"] == path.stat().st_size
    assert manifest["config"]["outputs"] == {
        "script": "results/speaker_script.json",
        "script_doc": "docs/speaker-script.md",
        "qa_doc": "docs/qa.md",
    }
    assert manifest["git_dirty"] is False
    assert manifest["notes"]["rehearsal"]["status"] in {"pending_human", "recorded"}


def test_committed_speaker_script_matches_the_deck_report() -> None:
    if not SCRIPT_PATH.is_file():
        pytest.skip("speaker script artefact has not been generated yet")

    payload = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    report_payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if "calibration" not in report_payload or "weights" not in report_payload:
        pytest.skip("committed deck_numbers.json predates the calibration/weights contract")
    report_sha = sha256_file(REPORT_PATH)
    expected = build_speaker_script(
        _report(),
        report_run_id=report_payload["run_id"],
        report_sha256=report_sha,
    )

    def json_safe(value: object) -> object:
        return json.loads(json.dumps(value, ensure_ascii=False))

    assert payload["artifact_role"] in {"draft", "canonical"}
    assert payload["rehearsal"]["status"] in {"pending_human", "recorded"}
    assert payload["git_dirty"] is False
    assert payload["report"]["sha256"] == report_sha
    assert payload["report"]["run_id"] == report_payload["run_id"]
    report_manifest = json.loads(REPORT_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert report_manifest["git_dirty"] is False
    assert payload["report"]["manifest_path"] == "results/deck_numbers.manifest.json"
    assert payload["sections"] == json_safe([asdict(section) for section in expected.sections])
    assert payload["qa"] == json_safe([asdict(item) for item in expected.qa])
    assert payload["numbers_used"] == expected.numbers_used
    assert payload["checks"] == json_safe(
        [asdict(check) for check in audit_script(expected, _report())]
    )
    assert not [check for check in payload["checks"] if not check["ok"]]

    if DECK_MANIFEST_PATH.is_file():
        deck_manifest = json.loads(DECK_MANIFEST_PATH.read_text(encoding="utf-8"))
        source = deck_manifest.get("notes", {}).get("source_report", {})
        assert source.get("sha256") == report_sha
        assert source.get("run_id") == report_payload["run_id"]
        script_source = deck_manifest.get("notes", {}).get("source_speaker_script", {})
        assert script_source.get("sha256") == sha256_file(SCRIPT_PATH)
        assert script_source.get("manifest_sha256") == sha256_file(
            SCRIPT_PATH.with_suffix(".manifest.json")
        )
        assert script_source.get("run_id") == payload["run_id"]
        assert script_source.get("report_run_id") == report_payload["run_id"]


BANNED_OVERCLAIMS = ("首創", "第一個", "據我們所知", "率先", "前所未有")


def test_script_and_qa_avoid_overclaiming_and_explain_positioning() -> None:
    script = _script()
    for section in script.sections:
        rendered = section.title + "\n" + section.text
        for phrase in BANNED_OVERCLAIMS:
            assert phrase not in rendered, section.key
    for item in script.qa:
        rendered = "\n".join((item.question, item.answer, item.boundary))
        for phrase in BANNED_OVERCLAIMS:
            assert phrase not in rendered, item.topic

    positioning = next(section for section in script.sections if section.key == "positioning")
    text = positioning.title + "\n" + positioning.text
    assert "新概念" in positioning.title
    assert "既有" in text or "早已" in text
    assert "不宣稱" in text
    assert "缺值率" in text and "步態週期性" in text
    assert "共形預測" in text
    assert "共同失效" in text and "可靠度加權" in text
    assert "選擇性輸出" in text and "共形區間" in text

    novelty = next(item for item in script.qa if item.topic == "novelty")
    assert "既" in novelty.question or "既有" in novelty.question
    assert "不宣稱" in novelty.answer
    assert "共形預測" in novelty.answer
    assert "共同失效" in novelty.answer and "可靠度加權" in novelty.answer
    assert "選擇性輸出" in novelty.answer
    assert "本研究提出" in novelty.boundary

    references = next(section for section in script.sections if section.key == "references")
    assert "核心" in references.text and "IEEE" in references.text
    assert "論文" in references.text and "README" in references.text

    for markdown in (render_markdown(script), render_qa_markdown(script)):
        for phrase in BANNED_OVERCLAIMS:
            assert phrase not in markdown
