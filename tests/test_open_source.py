"""Tests for the public README and minimum open-source deliverables."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from gait_analysis.bibliography import deck_reference_list, full_reference_list
from gait_analysis.paper import (
    PAPER_FIGURE_IDS,
    PAPER_MAX_PAGES,
    PAPER_PLACEHOLDERS,
    PAPER_REFERENCE_COUNT,
    PAPER_TABLE_COUNT,
    PAPER_TITLE,
)
from gait_analysis.report import (
    BACKUP_DECK_PAGES,
    CANONICAL_PAGE_PLAN,
    MAIN_DECK_PAGES,
    report_from_payload,
)
from gait_analysis.speaker_script import BUFFER_SECONDS, SCRIPT_SECONDS

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
LICENSE_PATH = REPO_ROOT / "LICENSE"
CITATION_PATH = REPO_ROOT / "CITATION.cff"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"
DATA_USE_PATH = REPO_ROOT / "DATA_USE.md"
REPORT_PATH = REPO_ROOT / "results" / "deck_numbers.json"
PARITY_PATH = REPO_ROOT / "results" / "pipeline_parity.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

REQUIRED_README_SECTIONS = (
    "研究動機與銀髮族關聯",
    "從提案到期末階段：Before/After",
    "資料來源與分析集",
    "主要結果",
    "限制與研究定位",
    "交付物",
    "重建方式",
    "資料與隱私邊界",
    "參考文獻",
)
REQUIRED_GITIGNORE_RULES = (
    "*.pdf",
    "*.pptx",
    "*.docx",
    ".agents/skills/frontend-design/",
    ".agents/skills/pptx/",
    ".agents/skills/frontend-slides/",
    ".agents/skills/huashu-design/",
)
TRACKED_DERIVED_CSV_EXCEPTION = {
    ".scratch/archive/proposal-rewrite/wip/results/external_health_gait_pilot.clips.csv",
    ".scratch/archive/proposal-rewrite/wip/results/external_health_gait_pilot.participant_speed.csv",
    "docs/proposal-2026-11-18/pilot/results/excluded.csv",
    "docs/proposal-2026-11-18/pilot/results/subject_xsens.csv",
    "docs/proposal-2026-11-18/pilot/results/subject_xsens_rebuilt.csv",
    "results/health_gait_appendix.participant_speed.csv",
}
TRACKED_RAW_MEDIA_SUFFIXES = (
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
)
TRACKED_CAMERA_IMAGE_SUFFIXES = (
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".webp",
    ".heic",
)
TRACKED_IMAGE_SUFFIXES = (".png",)
TRACKED_IMAGE_ALLOWED_PREFIXES = (
    "results/visuals/",
    "docs/proposal-2026-11-18/pilot/figures/",
    ".scratch/archive/proposal-rewrite/wip/docs/proposal-2026-11-18/final/figures/",
)
ASCII_TERM_RE = re.compile(r"^[A-Za-z0-9 &.-]+$")
INTERNAL_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:RQ[1-4]|\b[PLBTG]\d\b|\bB[1-6]\b|\bS[12]\b|\bH[1-4]b?(?:-\d+)?\b)"
    r"(?![A-Za-z0-9])"
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PARTICIPANT_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:P\d{2,}|OAW\d+|participant[_ ]?\d+)",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
BANNED_OVERCLAIMS = ("首創", "第一個", "據我們所知", "率先", "前所未有")


def _read(path: Path) -> str:
    assert path.is_file(), f"missing {path.relative_to(REPO_ROOT)}"
    return path.read_text(encoding="utf-8")


def _headings(markdown: str) -> tuple[str, ...]:
    return tuple(
        match.group(1).strip()
        for match in re.finditer(r"^##\s+(.+?)\s*$", markdown, flags=re.MULTILINE)
    )


def _first_occurrence(text: str, term: str) -> int:
    if ASCII_TERM_RE.fullmatch(term):
        match = re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text)
        assert match is not None, term
        return match.start()
    return text.index(term)


def _line_at(text: str, index: int) -> str:
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    return text[start : end if end != -1 else len(text)]


def _public_documents() -> dict[str, str]:
    return {
        path.name: _read(path)
        for path in (README_PATH, LICENSE_PATH, CITATION_PATH, CONTRIBUTING_PATH, DATA_USE_PATH)
    }


def test_required_open_source_files_exist() -> None:
    for name in ("README.md", "LICENSE", "CITATION.cff", "CONTRIBUTING.md", "DATA_USE.md"):
        assert (REPO_ROOT / name).is_file(), name


def test_readme_has_traditional_chinese_body_and_required_sections() -> None:
    readme = _read(README_PATH)
    headings = _headings(readme)

    assert readme.startswith("# Gait-Analysis\n")
    for section in REQUIRED_README_SECTIONS:
        assert section in headings, section
    assert len(CJK_RE.findall(readme)) >= 600
    assert "受試者" not in readme
    assert PAPER_TITLE in readme


def test_readme_explains_motivation_before_after_and_data_provenance() -> None:
    readme = _read(README_PATH)

    for phrase in (
        "高齡者",
        "步頻",
        "2026-11-18",
        "2026-12-02",
        "2026-12-05",
        "2026-12-09",
        "2026-12-10 完成校準工作與參考文獻查核",
        "期末階段（2026-12-05 進入校準與最終報告）",
        "Before",
        "After",
        "提案",
        "期末階段",
        "模型排名",
        "可信邊界",
        "TOAGA",
        "Xsens",
        "Health & Gait",
        "AlphaPose",
        "Detectron",
        "OpenPose",
        "394",
        "383",
        "上下相機沒有同步",
        "不是外部驗證",
        "外部效度",
    ):
        assert phrase in readme, phrase
    assert "結案" not in readme
    assert "高齡者步態分析資料集" not in readme
    assert "完成期末交付" not in readme
    assert "期末交付完成日" not in readme


def test_readme_data_pipeline_counts_match_pipeline_parity() -> None:
    readme = _read(README_PATH)
    parity = json.loads(PARITY_PATH.read_text(encoding="utf-8"))
    n_pose_files = parity["dataset"]["n_pose_files"]
    pilot_clip_rows = parity["warnings"]["pilot_clip_rows"]

    assert n_pose_files == 394
    assert pilot_clip_rows == 383
    assert f"{n_pose_files} 個公開姿勢 CSV" in readme
    assert f"{pilot_clip_rows} 個模型—片段輸出" in readme
    assert "dataset.n_pose_files" in readme
    assert "warnings.pilot_clip_rows" in readme


def test_readme_explains_proper_nouns_and_abbreviations_on_first_use() -> None:
    readme = _read(README_PATH)
    first_use_explanations = {
        "TOAGA": "TOAGA（Toronto Older Adults Gait Archive，多倫多高齡者步態資料庫）",
        "Xsens": "Xsens（穿戴式感測器）",
        "AlphaPose": "AlphaPose（開源全身人體姿勢估計工具）",
        "Detectron": "Detectron（Meta 開發的開源電腦視覺模型框架）",
        "OpenPose": "OpenPose（卡內基美隆大學開發的開源二維人體姿勢估計工具）",
        "Health & Gait": "Health & Gait（公開步態資料集，參與者年齡分布偏年輕）",
        "CSV": "CSV（逗號分隔值）",
        "IEEE": "IEEE（電機電子工程師學會）",
        "Pull Request": "Pull Request（拉取請求）",
        "Issue": "Issue（問題單）",
        "release": "release（發布）",
        "JSON": "JSON 文字資料檔",
        "PPTX": "PPTX 格式簡報檔",
        "PDF": "PDF（可攜式文件格式）",
        "A4": "A4（紙張尺寸）",
        "DOCX": "DOCX 格式 Word 文件檔",
        "manifest": "manifest（產出清單）",
        "sha256": "sha256（檔案雜湊值）",
        "MIT": "MIT（寬鬆開源授權）",
        "CITATION.cff": "`CITATION.cff`（引用資訊檔）",
        "CI": "CI（持續整合）",
    }
    for term, explanation in first_use_explanations.items():
        line = _line_at(readme, _first_occurrence(readme, term))
        assert explanation in line, f"{term}: first use must be explained: {line}"
    assert "年齡分布偏年輕" in readme

    data_use = _read(DATA_USE_PATH)
    data_use_first_uses = {
        "Health & Gait": "Health & Gait（公開步態資料集，參與者年齡分布偏年輕）",
        "CSV": "CSV（逗號分隔值）",
        "TOAGA": "TOAGA（多倫多高齡者步態資料庫）",
        "manifest": "manifest（產出清單）",
        "Issue": "Issue（問題單）",
        "Pull Request": "Pull Request（拉取請求）",
        "MIT": "MIT（寬鬆開源授權）",
        "skill": "第三方技能（skill，",
        "Apache-2.0": "Apache-2.0（Apache 授權第 2 版）",
        "IEEE": "IEEE（電機電子工程師學會）",
    }
    for term, explanation in data_use_first_uses.items():
        line = _line_at(data_use, _first_occurrence(data_use, term))
        assert explanation in line, f"{term}: first use must be explained: {line}"

    contributing = _read(CONTRIBUTING_PATH)
    contributing_first_uses = {
        "PDF": "PDF（可攜式文件格式）",
        "fixture": "fixture（測試資料）",
        "smoke test": "煙霧測試（smoke test）",
        "manifest": "manifest（產出清單）",
        "Pull Request": "Pull Request（拉取請求）",
        "API": "API（應用程式介面）",
        "CI": "CI（持續整合）",
        "CSV": "CSV（逗號分隔值",
        "log": "日誌（log）",
        "Issue": "Issue（問題單）",
        "TOAGA": "TOAGA（多倫多高齡者步態資料庫）",
        "Health & Gait": "Health & Gait（公開步態資料集）",
        "PPTX": "PPTX 格式簡報檔",
        "DOCX": "DOCX 格式 Word 文件檔",
        "feature": "功能（feature）",
    }
    for term, explanation in contributing_first_uses.items():
        line = _line_at(contributing, _first_occurrence(contributing, term))
        assert explanation in line, f"{term}: first use must be explained: {line}"


def test_readme_results_match_the_canonical_report_numbers() -> None:
    readme = _read(README_PATH)
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    keys = (
        "n_participants",
        "n_clips",
        "n_complete_case_clips",
        "n_complete_case_participants",
        "n_models",
        "scope_frame_rate_hz",
        "scope_complete_fraction",
        "b1_mae",
        "b2_mae",
        "b3_mae",
        "b5_mae",
        "p2_mae",
        "p2_worst_participant_mae",
        "b1_mae_ci_low",
        "b1_mae_ci_high",
        "b2_mae_ci_low",
        "b2_mae_ci_high",
        "b3_mae_ci_low",
        "b3_mae_ci_high",
        "b5_mae_ci_low",
        "b5_mae_ci_high",
        "p2_mae_ci_low",
        "p2_mae_ci_high",
        "head_to_head_p2_vs_b3_mae_difference",
        "head_to_head_p2_vs_b3_wins",
        "head_to_head_p2_vs_b3_ties",
        "head_to_head_p2_vs_b3_losses",
        "g1_threshold",
        "reliability_overall_rho",
        "reliability_overall_ci_low",
        "reliability_overall_ci_high",
        "reliability_within_rho",
        "reliability_within_ci_low",
        "reliability_within_ci_high",
        "reliability_g4_threshold",
        "calibration_bin_0_abs_error_median",
        "coverage_target",
        "coverage_actual",
        "coverage_primary",
        "coverage_retained",
        "coverage_primary_clips",
        "agreement_common_mode_cases",
        "stress_n_conditions",
        "stress_n_ranking_changes",
        "stress_p2_mae_min",
        "stress_p2_mae_max",
        "transport_t1_rho",
        "transport_t1_ci_low",
        "transport_t1_ci_high",
        "transport_t1_threshold",
        "transport_t2_coverage",
        "transport_t2_target_coverage",
        "window_first_complete_coverage_duration",
        "window_first_complete_worst_model_mae",
        "calibration_primary_80_hits",
        "calibration_primary_80_coverage",
        "calibration_primary_80_coverage_ci_low",
        "calibration_primary_80_coverage_ci_high",
        "calibration_primary_80_mean_width",
        "calibration_primary_80_max_mean_width",
        "calibration_primary_90_hits",
        "calibration_primary_90_coverage",
        "calibration_primary_90_coverage_ci_low",
        "calibration_primary_90_coverage_ci_high",
        "calibration_primary_90_mean_width",
        "weights_grid_oof_mae",
        "weights_ga_oof_mae",
        "weights_weighted_vs_detectron_difference",
        "weights_weighted_vs_detectron_ci_low",
        "weights_weighted_vs_detectron_ci_high",
    )
    for key in keys:
        rendered = report.number_text(key)
        assert rendered in readme, f"{key}: {rendered}"
    for phrase in ("校準有效但區間太寬", "負面結果", "不主張"):
        assert phrase in readme, phrase


def test_readme_uses_canonical_numbers_in_unambiguous_contexts() -> None:
    readme = _read(README_PATH)
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    contexts = {
        "n_participants": "11 位高齡者",
        "n_clips": "100 個片段",
        "n_complete_case_clips": "88 個片段具備 3 個姿勢模型的完整輸出",
        "n_complete_case_participants": "11 位有可用 Xsens 參考的參與者",
        "n_models": "3 個姿勢模型",
        "scope_frame_rate_hz": "影片影格率為 30.00 影格／秒",
        "scope_complete_fraction": "比例為 88%（這是片段層級的完整度",
        "b1_mae": "AlphaPose 1.78 步／分鐘",
        "b2_mae": "OpenPose 9.93 步／分鐘",
        "b3_mae": "Detectron 1.23 步／分鐘",
        "b5_mae": "三模型中位數 1.32 步／分鐘",
        "p2_mae": "本研究方法 1.31 步／分鐘",
        "p2_worst_participant_mae": "本研究方法的單一參與者最差誤差為 2.96 步／分鐘",
        "b1_mae_ci_low": "AlphaPose 1.78 步／分鐘（95% 信賴區間 1.06 步／分鐘–2.55 步／分鐘）",
        "b1_mae_ci_high": "AlphaPose 1.78 步／分鐘（95% 信賴區間 1.06 步／分鐘–2.55 步／分鐘）",
        "b2_mae_ci_low": "OpenPose 9.93 步／分鐘（95% 信賴區間 4.03 步／分鐘–16.66 步／分鐘）",
        "b2_mae_ci_high": "OpenPose 9.93 步／分鐘（95% 信賴區間 4.03 步／分鐘–16.66 步／分鐘）",
        "b3_mae_ci_low": "Detectron 1.23 步／分鐘（95% 信賴區間 0.68 步／分鐘–1.83 步／分鐘）",
        "b3_mae_ci_high": "Detectron 1.23 步／分鐘（95% 信賴區間 0.68 步／分鐘–1.83 步／分鐘）",
        "b5_mae_ci_low": "三模型中位數 1.32 步／分鐘（95% 信賴區間 0.71 步／分鐘–2.06 步／分鐘）",
        "b5_mae_ci_high": "三模型中位數 1.32 步／分鐘（95% 信賴區間 0.71 步／分鐘–2.06 步／分鐘）",
        "p2_mae_ci_low": "本研究方法 1.31 步／分鐘（95% 信賴區間 0.81 步／分鐘–1.88 步／分鐘）",
        "p2_mae_ci_high": "本研究方法 1.31 步／分鐘（95% 信賴區間 0.81 步／分鐘–1.88 步／分鐘）",
        "head_to_head_p2_vs_b3_mae_difference": "Detectron 與本研究方法只差 0.08 步／分鐘",
        "head_to_head_p2_vs_b3_wins": "配對結果是本研究方法對 Detectron 為 0 勝、10 平、1 負",
        "head_to_head_p2_vs_b3_ties": "配對結果是本研究方法對 Detectron 為 0 勝、10 平、1 負",
        "head_to_head_p2_vs_b3_losses": "配對結果是本研究方法對 Detectron 為 0 勝、10 平、1 負",
        "g1_threshold": "整體精度門檻是 1.20 步／分鐘",
        "reliability_overall_rho": "整體排序相關係數為 0.37",
        "reliability_overall_ci_low": "95% 信賴區間 0.26–0.49",
        "reliability_overall_ci_high": "95% 信賴區間 0.26–0.49",
        "reliability_within_rho": "同一位參與者內的相關為 0.61",
        "reliability_within_ci_low": "同一位參與者內的相關為 0.61（信賴區間 0.40–0.73）",
        "reliability_within_ci_high": "同一位參與者內的相關為 0.61（信賴區間 0.40–0.73）",
        "reliability_g4_threshold": "點估計高於預設門檻 0.30",
        "calibration_bin_0_abs_error_median": "誤差中位數仍有 1.91 步／分鐘",
        "coverage_target": "目標覆蓋率是 80%",
        "coverage_actual": "實際覆蓋率為 58%",
        "coverage_primary": "主要分析覆蓋率只有 53%",
        "coverage_retained": "實際覆蓋率為 58%（58 個片段）",
        "coverage_primary_clips": "主要分析覆蓋率只有 53%（53 個片段）",
        "agreement_common_mode_cases": "共同失效只觀察到 1 例",
        "stress_n_conditions": "35 個條件中",
        "stress_n_ranking_changes": "有 12 個條件的第一名改變",
        "stress_p2_mae_min": "誤差範圍是 0.98 步／分鐘–4.99 步／分鐘",
        "stress_p2_mae_max": "誤差範圍是 0.98 步／分鐘–4.99 步／分鐘",
        "transport_t1_rho": "排序相關係數是 -0.04",
        "transport_t1_ci_low": "排序相關係數是 -0.04（信賴區間 -0.20–0.15）",
        "transport_t1_ci_high": "排序相關係數是 -0.04（信賴區間 -0.20–0.15）",
        "transport_t1_threshold": "低於預設門檻 0.30",
        "transport_t2_coverage": "覆蓋比例 62.5%",
        "transport_t2_target_coverage": "目標 80%",
        "window_first_complete_coverage_duration": "具完整覆蓋的最短視窗是 4.00 秒",
        "window_first_complete_worst_model_mae": "最差模型誤差達 33.06 步／分鐘",
        "calibration_primary_80_hits": "命中 9 位",
        "calibration_primary_80_coverage": "覆蓋率 81.8%",
        "calibration_primary_80_coverage_ci_low": "覆蓋率 81.8%（95% 信賴區間 48.2%–97.7%）",
        "calibration_primary_80_coverage_ci_high": "覆蓋率 81.8%（95% 信賴區間 48.2%–97.7%）",
        "calibration_primary_80_mean_width": "平均寬度 5.49 步／分鐘",
        # Pre-registered mean-width cap, not an observed estimate.
        "calibration_primary_80_max_mean_width": "超過事先設定的上限 5.00 步／分鐘",
        "calibration_primary_90_hits": "命中 10 位",
        "calibration_primary_90_coverage": "覆蓋率 90.9%",
        "calibration_primary_90_coverage_ci_low": "覆蓋率 90.9%（95% 信賴區間 58.7%–99.8%）",
        "calibration_primary_90_coverage_ci_high": "覆蓋率 90.9%（95% 信賴區間 58.7%–99.8%）",
        "calibration_primary_90_mean_width": "平均寬度 5.91 步／分鐘",
        "weights_grid_oof_mae": "格子搜尋的樣本外誤差是 1.29 步／分鐘",
        "weights_ga_oof_mae": "基因演算法是 1.39 步／分鐘",
        "weights_weighted_vs_detectron_difference": (
            "Detectron 的誤差減去加權方法是 -0.05 步／分鐘（負值代表加權方法誤差較大）"
        ),
        "weights_weighted_vs_detectron_ci_low": "信賴區間 -0.33 步／分鐘至 0.17 步／分鐘",
        "weights_weighted_vs_detectron_ci_high": "信賴區間 -0.33 步／分鐘至 0.17 步／分鐘",
    }
    for key, context in contexts.items():
        assert report.number_text(key) in context, key
        assert context in readme, f"{key}: {context}"


def test_readme_reports_scope_quality_calibration_and_transport_status() -> None:
    readme = _read(README_PATH)
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    for phrase in (
        report.number_text("scope_frame_rate_hz"),
        f"另有 {report.number_text('scope_n_incomplete_clips')}缺至少一個模型輸出",
        "二維影像關節點座標",
        "結果的座標框架與校準狀態皆為不適用",
        "不適用",
        "not_applicable",
        "上方／下方雙相機",
        "校準狀態",
    ):
        assert phrase in readme, phrase
    assert "scope_n_incomplete_clips" not in readme
    for phrase in (
        "整體不被支持",
        "not_supported",
        "檢查二無法估計",
        "not_estimable",
        "覆蓋比例 62.5%",
        "目標 80%",
    ):
        assert phrase in readme, phrase


def test_readme_qualifies_camera_results_weak_evidence_and_window_limits() -> None:
    readme = _read(README_PATH)

    for phrase in (
        "本研究方法對 Detectron 為 0 勝、10 平、1 負",
        "弱證據",
        "不宣稱穩定達標",
        "具完整覆蓋的最短視窗是 4.00 秒",
        "沒有找到安全可用的短視窗",
        "主要精度結果是參與者層級的整體摘要",
        "次要描述",
        "analysis_role=secondary_descriptive",
    ):
        assert phrase in readme, phrase


def test_readme_names_the_estimate_behind_the_intervals() -> None:
    assert "區間以 Detectron 的步頻估計建立，不是本研究方法" in _read(README_PATH)


def test_readme_claim_numbers_are_internally_consistent() -> None:
    report = report_from_payload(json.loads(REPORT_PATH.read_text(encoding="utf-8")))
    raw = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    values = {key: record["value"] for key, record in raw["numbers"].items()}

    assert values["n_complete_case_clips"] + values["scope_n_incomplete_clips"] == values["n_clips"]
    assert (
        values["head_to_head_p2_vs_b3_wins"]
        + values["head_to_head_p2_vs_b3_ties"]
        + values["head_to_head_p2_vs_b3_losses"]
        == values["head_to_head_p2_vs_b3_n_participants"]
        == values["n_participants"]
    )
    assert values["scope_complete_fraction"] == pytest.approx(
        values["n_complete_case_clips"] / values["n_clips"]
    )
    assert values["p2_mae"] == pytest.approx(values["g1_value"])
    assert values["p2_mae"] > values["g1_threshold"]
    assert values["reliability_overall_rho"] > values["reliability_g4_threshold"]
    assert values["reliability_overall_ci_low"] < values["reliability_g4_threshold"]
    assert values["reliability_overall_ci_high"] > values["reliability_g4_threshold"]
    for target in ("80", "90"):
        assert values[f"calibration_primary_{target}_coverage"] == pytest.approx(
            values[f"calibration_primary_{target}_hits"]
            / values["calibration_primary_n_participants"]
        )
    assert values["coverage_actual"] == pytest.approx(
        values["coverage_retained"] / values["coverage_eligible"]
    )
    assert values["coverage_primary"] == pytest.approx(
        values["coverage_primary_clips"] / values["coverage_eligible"]
    )
    assert (
        values["calibration_primary_80_mean_width"]
        > values["calibration_primary_80_max_mean_width"]
    )
    assert (
        values["weights_weighted_vs_detectron_ci_low"]
        < 0
        < values["weights_weighted_vs_detectron_ci_high"]
    )
    # 差值的方向是 Detectron 減去加權方法，文字必須照這個方向寫。
    assert values["weights_weighted_vs_detectron_difference"] == pytest.approx(
        values["b3_mae"] - values["weights_grid_oof_mae"]
    )
    assert values["transport_t1_rho"] < values["transport_t1_threshold"]
    assert values["transport_t1_ci_high"] < values["transport_t1_threshold"]
    assert values["stress_p2_mae_min"] < values["stress_p2_mae_max"]
    assert values["window_first_complete_worst_model_mae"] > values["p2_mae"]
    for key in (
        "n_participants",
        "p2_mae",
        "g1_threshold",
        "reliability_g4_threshold",
        "coverage_actual",
        "transport_t1_ci_high",
    ):
        assert report.number_text(key) in _read(README_PATH), key


def test_readme_limitations_deliverables_and_privacy_boundaries() -> None:
    readme = _read(README_PATH)

    for phrase in (
        f"{CANONICAL_PAGE_PLAN.total_pages} 頁",
        f"{MAIN_DECK_PAGES} 頁主簡報",
        f"{BACKUP_DECK_PAGES} 頁備用",
        f"{PAPER_MAX_PAGES} 頁",
        f"{len(PAPER_FIGURE_IDS)} 圖＋{PAPER_TABLE_COUNT} 表",
        f"{SCRIPT_SECONDS} 秒",
        f"{BUFFER_SECONDS} 秒",
        f"{SCRIPT_SECONDS + BUFFER_SECONDS} 秒",
        "依字數估算的目標值",
        "尚未人工試講",
        "artifact_role=draft",
        "rehearsal.status=pending_human",
        "期末報告_20分鐘_",
        "成果報告書_",
        "results/deck_manifest.json",
        "results/paper_manifest.json",
        "不是診斷",
        "跌倒預測",
        "不是臨床工具",
        "不得重新散布",
        "外部資料集",
        "授權條款",
        "保留期限",
        "參與者",
        "results/health_gait_appendix.participant_speed.csv",
        "凍結",
        "重現證據",
        "原始資料集授權",
        "不新增同類檔案",
    ):
        assert phrase in readme, phrase

    # The retired 25-page deck may only appear as history, never as canonical.
    for paragraph in readme.split("\n\n"):
        if "25 頁" in paragraph:
            assert any(
                marker in paragraph for marker in ("不再", "歷史", "archive", "不是 canonical")
            ), paragraph
            assert "git 歷史" in paragraph
            assert "build_final_deck.py" in paragraph
            assert "2026-12-02" in paragraph
            assert "20 頁" in paragraph
            assert "不是現行 canonical" in paragraph


def test_readme_references_section_has_the_shared_full_ieee_list() -> None:
    readme = _read(README_PATH)
    references_section = readme.split("## 參考文獻", 1)[1]
    for entry in full_reference_list():
        assert entry in references_section
    assert f"共 {len(full_reference_list())} 條" in readme
    assert f"前 {len(deck_reference_list())} 條" in readme
    assert f"前 {PAPER_REFERENCE_COUNT} 條" in readme
    assert "docs/references-verification.md" in readme


def test_readme_lists_the_rebuild_commands_and_manifest_provenance() -> None:
    readme = _read(README_PATH)

    for command in (
        "uv sync",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run pytest",
        "uv run gait canonical",
        "uv run gait report",
        "uv run gait visuals",
        "uv run gait speaker-script",
        "uv run gait deck",
        "uv run gait paper",
    ):
        assert command in readme, command
    for flag in (
        "--allow-dirty",
        "--toaga-root",
        "--pilot-results",
        "--pose-root",
        "--rehearsal-seconds",
    ):
        assert flag in readme, flag
    for field in ("git_dirty", "sha256", "manifest"):
        assert field in readme


def test_mit_license_uses_the_required_copyright_holder() -> None:
    license_text = _read(LICENSE_PATH)

    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 Gait-Analysis contributors" in license_text
    assert "Permission is hereby granted, free of charge" in license_text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in license_text
    assert "WITHOUT WARRANTY OF ANY KIND" in license_text
    assert "<" not in license_text and ">" not in license_text


def test_citation_metadata_matches_the_project_version_and_paper_title() -> None:
    citation = _read(CITATION_PATH)
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    placeholders = dict(PAPER_PLACEHOLDERS)
    author_placeholder = placeholders["作者"]
    affiliation_placeholder = placeholders["單位"]

    fields = {
        match.group(1): match.group(2).strip().strip('"').strip("'")
        for match in re.finditer(r"^([a-z-]+):\s*(.+)$", citation, flags=re.MULTILINE)
    }
    assert fields["cff-version"] == "1.2.0"
    assert fields["title"] == PAPER_TITLE
    assert fields["version"] == version
    assert fields["license"] == "MIT"
    assert fields["repository-code"].startswith("https://github.com/")
    assert f"name: {author_placeholder}" in citation or f'name: "{author_placeholder}"' in citation
    assert (
        f"affiliation: {affiliation_placeholder}" in citation
        or f'affiliation: "{affiliation_placeholder}"' in citation
    )
    assert version in _read(README_PATH)
    assert "占位符" in _read(README_PATH)
    assert "論文內文不列版本" in _read(README_PATH)


def test_contributing_guide_covers_environment_checks_and_data_rules() -> None:
    contributing = _read(CONTRIBUTING_PATH)

    for phrase in (
        "uv sync",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run pytest",
        "node scripts/check-tracked-secrets.cjs",
        "分支",
        "Pull Request（拉取請求）",
        "CI（持續整合）",
        "Issue（問題單）",
        "參與者資料",
        "凍結",
        "DATA_USE.md",
        "機密",
        ".env",
        "不得提交",
    ):
        assert phrase in contributing, phrase
    assert "受試者" not in contributing


def test_data_use_statement_states_non_clinical_and_redistribution_limits() -> None:
    data_use = _read(DATA_USE_PATH)

    for phrase in (
        "本專案不是臨床工具",
        "不得用於診斷",
        "跌倒預測",
        "治療建議",
        "不得重新散布參與者資料",
        "外部資料集",
        "授權條款",
        "保留期限",
        "撤回",
        "匿名",
        "去識別",
        "TOAGA",
        "Health & Gait",
        "results/health_gait_appendix.participant_speed.csv",
        "凍結",
        "重現證據",
        "原始資料集授權",
        "不新增同類",
        "Issue（問題單）",
        "Pull Request（拉取請求）",
    ):
        assert phrase in data_use, phrase
    assert "受試者" not in data_use


def test_public_documents_have_no_participant_data_or_internal_codes() -> None:
    for name, text in _public_documents().items():
        assert not EMAIL_RE.search(text), name
        assert not PARTICIPANT_ID_RE.search(text), name
        assert not INTERNAL_CODE_RE.search(text), name
        for phrase in BANNED_OVERCLAIMS:
            assert phrase not in text, f"{name}: {phrase}"


def test_gitignore_excludes_binaries_and_third_party_skills() -> None:
    lines = {
        line.strip() for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    for rule in REQUIRED_GITIGNORE_RULES:
        assert rule in lines, rule


def test_no_generated_binaries_or_third_party_skills_are_tracked() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in result.stdout.splitlines() if line.strip()]
    assert not [path for path in tracked if path.lower().endswith((".pptx", ".pdf", ".docx"))]
    for directory in (
        ".agents/skills/frontend-design/",
        ".agents/skills/pptx/",
        ".agents/skills/frontend-slides/",
        ".agents/skills/huashu-design/",
    ):
        assert not [path for path in tracked if path.startswith(directory)]


def test_only_documented_derived_csv_exceptions_and_no_raw_media_are_tracked() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in result.stdout.splitlines() if line.strip()]
    tracked_csv = {path for path in tracked if path.lower().endswith(".csv")}
    assert tracked_csv == TRACKED_DERIVED_CSV_EXCEPTION
    tracked_raw_media = [
        path for path in tracked if path.lower().endswith(TRACKED_RAW_MEDIA_SUFFIXES)
    ]
    assert not tracked_raw_media
    tracked_camera_images = [
        path for path in tracked if path.lower().endswith(TRACKED_CAMERA_IMAGE_SUFFIXES)
    ]
    assert not tracked_camera_images
    tracked_images = [path for path in tracked if path.lower().endswith(TRACKED_IMAGE_SUFFIXES)]
    unexpected_images = [
        path for path in tracked_images if not path.startswith(TRACKED_IMAGE_ALLOWED_PREFIXES)
    ]
    assert not unexpected_images
    readme = _read(README_PATH)
    data_use = _read(DATA_USE_PATH)
    for document in (readme, data_use):
        assert "results/health_gait_appendix.participant_speed.csv" in document
        assert "凍結" in document


def test_public_privacy_exception_wording_is_explicit() -> None:
    readme = _read(README_PATH)
    data_use = _read(DATA_USE_PATH)
    assert "除本節所列既有凍結去識別衍生 CSV 例外外，不得重新散布參與者資料。" in readme
    assert "除下列既有凍結去識別衍生 CSV（逗號分隔值）例外外，不得重新散布參與者資料。" in data_use
    assert "除已記錄的凍結例外外，不得提交參與者資料。" in _read(CONTRIBUTING_PATH)
    for document in (readme, data_use):
        assert "參與者層級與片段層級衍生 CSV" in document
        assert "參與者層級衍生 CSV" not in document
        assert "合成或去識別示意圖" in document
        assert "只用彙總數字與合成示意圖" not in document


def test_no_ci_issue_templates_or_release_workflows_were_added() -> None:
    for relative in (
        ".github/workflows",
        ".github/ISSUE_TEMPLATE",
        ".gitlab-ci.yml",
        ".circleci",
        "Jenkinsfile",
        ".releaserc",
        "release-please-config.json",
    ):
        assert not (REPO_ROOT / relative).exists(), relative
