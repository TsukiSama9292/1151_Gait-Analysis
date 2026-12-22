"""990-second speaker script and Q&A derived from the canonical report.

The script is not a second results document. Every measurement is rendered
through :meth:`ReportData.number_text`, so the spoken text and the deck share
the same ``deck_numbers.json`` source. Human-facing copy uses descriptive
Traditional Chinese names and never letter-plus-digit internal codes.
:func:`audit_script_numbers` enforces that rule.

The timing model uses the pre-registered mixed-language score at 220 units per
minute (CJK character = 1, Latin/numeric token = 2) and the fixed section
budget from the spec: 990 seconds (16:30) of main script plus 210 seconds
(3:30) of buffer. Each of the twenty main pages has its own cap, so the tool
estimate must land in 990–1020 seconds. Two backup pages carry complete script
paragraphs too, but they are marked ``backup`` and excluded from the main
timing. A rehearsal is still a human action; :func:`check_rehearsal` validates
a measured duration when one is recorded, and only a measured 990–1200 second
rehearsal makes the artefact canonical.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .errors import StageError
from .report import TIMELINE_DATE_LABELS

SCRIPT_SECONDS = 990
BUFFER_SECONDS = 210
ESTIMATED_MAX_SECONDS = 1020
SPEAKING_RATE_CPM = 220
MIN_REHEARSAL_SECONDS = SCRIPT_SECONDS
MAX_REHEARSAL_SECONDS = SCRIPT_SECONDS + BUFFER_SECONDS
_STRUCTURAL_LABEL_RE = re.compile(r"RQ[1-4]|L[1-4]|T[1-3]|P[1-9]|B[1-6]|95% CI|SHA256")
_CN_NUMERAL = "零一二兩三四五六七八九十百千萬億"
_CN_NUMERAL_RE = re.compile(rf"[{_CN_NUMERAL}]+")
# Non-measurement idioms that contain a numeral character. Anything else is a
# free-standing Chinese number and must be rendered from the report instead.
_CN_NUMERAL_ALLOWED = (
    "同一",
    "一致",
    "單一",
    "唯一",
    "一起",
    "三元組",
    "三個模型",
    "三幕",
    "二項",
    "不一樣",
    "下一步",
    "一律",
    # Locked calendar dates in the timeline narration; these are provenance
    # dates, not measurements rendered from the report.
    *TIMELINE_DATE_LABELS.values(),
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_NUMBER_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[&+.\-][A-Za-z0-9]+)*")
_PLACEHOLDER_RE = re.compile(r"\{([a-z0-9_]+)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

QA_TOPICS = (
    "sample_size",
    "cross_camera",
    "external_validation",
    "p2_ranking",
    "no_video",
    "health_gait",
    "clinical",
    "common_mode",
    "coverage",
    "g4_ci",
    "should_downgrade",
    "reproducibility",
    "privacy",
    "calibration_decision",
    "weights_negative",
    "weights_budget",
    "calibration_sensitivity",
    "calibration_risk",
    "novelty",
    "interval_value",
)
REQUIRED_BOUNDARY_PHRASES = (
    "這不是診斷工具",
    "這個結果不支持臨床決策",
    "我們只能說在這個場域、這個族群、這個分析流程下",
)
ALLOWED_LATIN_TOKENS = frozenset(
    {
        "AlphaPose",
        "Detectron",
        "OpenPose",
        "Xsens",
        "TOAGA",
        "Health",
        "Gait",
        "IEEE",
        "README",
        "DOI",
        "arXiv",
    }
)
_INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d+(?![A-Za-z0-9])")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
_TERM_EXPLANATIONS = (
    ("TOAGA", ("公開", "步態資料集")),
    ("Xsens", ("慣性量測",)),
    ("Health & Gait", ("公開", "資料集")),
    ("AlphaPose", ("姿勢",)),
    ("Detectron", ("姿勢估計模型",)),
    ("OpenPose", ("姿勢估計模型",)),
    ("IEEE", ("電機電子工程師學會",)),
    ("README", ("專案說明文件",)),
    ("DOI", ("數位物件識別碼",)),
    ("arXiv", ("預印本",)),
    ("步頻", ("每分鐘步數",)),
    ("平均絕對誤差", ("預測值", "參考值")),
    ("共形預測", ("過去誤差", "區間寬度")),
    ("選擇性輸出", ("只保留有信心的片段",)),
    ("三元組", ("三個模型", "完整輸出")),
    ("光流補位", ("畫面像素移動", "補回步伐時間")),
    ("個體內相關", ("同一位參與者", "片段內")),
    ("中位數模型", ("三個模型步頻的中位數",)),
    ("共同失效", ("多個模型", "一起出錯")),
    ("姿勢估計", ("關節點",)),
    ("覆蓋率", ("可保留的比例",)),
    ("區間覆蓋率", ("命中比例",)),
)


class NumberedReport(Protocol):
    """The report surface the script needs; ``ReportData`` satisfies it."""

    numbers: Mapping[str, object]

    def number_text(self, key: str) -> str: ...


@dataclass(frozen=True)
class ScriptSection:
    key: str
    title: str
    seconds: int | None
    purpose: str
    lines: tuple[str, ...]
    backup: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class QaItem:
    topic: str
    question: str
    answer: str
    boundary: str


@dataclass(frozen=True)
class ScriptCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Rehearsal:
    measured_seconds: float | None
    ok: bool | None
    detail: str

    @property
    def recorded(self) -> bool:
        return self.measured_seconds is not None

    @property
    def status(self) -> str:
        return "recorded" if self.recorded else "pending_human"


@dataclass(frozen=True)
class SpeakerScript:
    sections: tuple[ScriptSection, ...]
    qa: tuple[QaItem, ...]
    buffer_seconds: int
    speaking_rate_cpm: int
    report_run_id: str
    report_sha256: str
    numbers_used: dict[str, str]

    @property
    def number_keys(self) -> tuple[str, ...]:
        return tuple(self.numbers_used)

    @property
    def main_sections(self) -> tuple[ScriptSection, ...]:
        return tuple(section for section in self.sections if not section.backup)

    @property
    def backup_sections(self) -> tuple[ScriptSection, ...]:
        return tuple(section for section in self.sections if section.backup)

    @property
    def total_seconds(self) -> int:
        return sum(section.seconds for section in self.main_sections if section.seconds is not None)

    @property
    def character_count(self) -> int:
        return sum(len(_CJK_RE.findall(section.text)) for section in self.main_sections)

    @property
    def estimated_seconds(self) -> int:
        return sum(
            estimate_seconds(section.text, cpm=self.speaking_rate_cpm)
            for section in self.main_sections
        )


# (key, title, seconds, purpose, spoken lines, backup). Main section seconds sum to 990;
# backup sections are untimed and carry ``None``.
_SECTION_SPECS: tuple[tuple[str, str, int | None, str, tuple[str, ...], bool], ...] = (
    (
        "cover",
        "封面",
        20,
        "建立題目與邊界，不設區段標題。",
        (
            "各位好，今天報告的是步頻（每分鐘步數）的可信邊界。",
            "影片算出來的步頻，在什麼條件下才能相信？這是我們今天要回答的問題。",
            "先說清楚：這是測量研究，不是診斷，也不是跌倒預測。",
        ),
        False,
    ),
    (
        "toc",
        "目錄",
        21,
        "讓聽眾知道行進方向。",
        (
            "接下來分成研究起點、研究歷程、研究設計、研究結果、研究定位與收束，最後是參考文獻。",
            "我們先從銀髮族與步頻的關係談起，再看研究怎麼從提案走到期末階段，最後回到可信使用的條件。",
        ),
        False,
    ),
    (
        "older_adults",
        "這份研究和銀髮族有什麼關係",
        77,
        "從高齡者行動能力、步態與步頻建立動機。",
        (
            "先從人說起。高齡者走路變慢，通常不是單一疾病造成，而是肌力、平衡、"
            "視力與環境一起改變。",
            "步頻是每分鐘步數，是行動能力很直觀的重要時序指標，這次分析就從這裡開始。",
            "這次分析 {n_participants}高齡者、{n_clips}；完整模型具備的有 "
            "{n_complete_case_clips}，比例是 {scope_complete_fraction}。",
            "這裡談的是測量與決策支援，不是診斷，也不是跌倒預測。",
            "如果數字看起來很精確，卻說不出它在什麼條件下成立，對高齡者與照顧者都沒有幫助。",
            "所以我們關心的不只是準不準，還有這個數字什麼時候可以拿來討論、什麼時候應該停下來。",
            "接下來，我們先看為什麼只看平均誤差還不夠，以及它到底藏住了哪些個體差異。",
            "步態還包含步長、步寬與支撐時間；先聚焦步頻，是因為它最容易由影片估出來，"
            "也常被當成行動能力的代理指標。",
        ),
        False,
    ),
    (
        "why_trust",
        "為什麼一個步頻數字還不夠",
        54,
        "誤差、個體差異與可信邊界的問題。",
        (
            "為什麼只看步頻數字還不夠？因為同一個走路片段，不同姿勢模型可能給出不同答案。",
            "我們挑模型分歧最大的片段，差距是 {representative_cadence_range}，慣性量測參考值是 "
            "{representative_reference_cadence}。",
            "平均誤差也會藏住個體差異：本研究方法最差參與者的誤差是 {p2_worst_participant_mae}，"
            "比排名之間的差距還大。",
            "所以問題不是哪個模型得冠，而是這個數字在什麼條件下可信、什麼時候應該停止報告。",
            "如果只看平均值，我們會以為很準，卻看不到某些人在某些條件下被算錯。",
            "所以我們把問題從模型排名，移到這個數字的使用條件。",
        ),
        False,
    ),
    (
        "before_after",
        "從提案到期末階段：前後對照",
        56,
        "研究問題、資料、方法、門檻與結果的對照。",
        (
            "先對照提案與期末階段。提案時，我們想證明可靠度加權融合能改善步頻，"
            "重點是模型排名與平均誤差。",
            "那時問的是：能不能用模型信心與品質訊號，把融合做得比單一模型更好。",
            "期末階段，問題改成可信邊界：可靠度能不能預測誤差、選擇性輸出（只保留有信心的片段）"
            "夠不夠、跨相機能不能外推、不確定性區間多寬。",
            "同樣資料與模型，結論從誰比較準，變成什麼時候不能報。",
            "負面結果與未執行項目都留下來，因為它們同樣告訴我們邊界在哪裡。",
            "這不是改題目，而是順著結果修正問題，讓主張和證據對得上。",
        ),
        False,
    ),
    (
        "timeline",
        "中間發生了什麼",
        68,
        "三階段時間線、轉向、失敗與未執行項目。",
        (
            "中間發生什麼？提案當天公開融合與模型比較計畫，假設可靠度加權能改善步頻。",
            "轉向那天，文獻回顧與負面結果讓我們停下：舊提案線封存，不當成結果。",
            f"接著{TIMELINE_DATE_LABELS['calibration']}進入校準與最終報告，"
            f"{TIMELINE_DATE_LABELS['target_filename']}訂定期末報告目標檔名，"
            f"{TIMELINE_DATE_LABELS['reference_check']}完成校準工作與參考文獻查核。",
            "這條路有幾個沒做的：光流補位（用畫面像素移動補回步伐時間）、臨床關聯分析"
            "及公開步態資料集 Health & Gait 的完整模型外部驗證。",
            "Health & Gait 只釋出姿勢模型 AlphaPose 與輪廓，沒有彩色影像或其他姿勢模型。",
            "研究問題也從融合能不能改善，轉成數字何時可信，再收斂到參與者層級預測區間。",
            "我們把缺口如實寫進限制，不說成失敗，也不假裝做過。",
        ),
        False,
    ),
    (
        "questions",
        "我們想回答的四個問題",
        50,
        "準不準、可不可信、換條件行不行、區間多寬。",
        (
            "我們先問準不準：哪個模型比較準？我們看參與者層級的平均絕對誤差，"
            "也就是預測值和參考值差距的平均。",
            "再問可不可信：信心分數能不能預測誤差？我們看排序相關、選擇性輸出，"
            "還有跨模型一起出錯。",
            "接著問換條件或相機還成不成立？我們跑壓力測試、視窗長度與跨相機外推。",
            "最後問不確定性怎麼變成可檢查的區間？我們用參與者層級共形預測，"
            "用過去誤差的分佈決定區間寬度，看低目標與高目標的命中與寬度。",
            "這幾問串起來，就是今天的主線。",
        ),
        False,
    ),
    (
        "data",
        "資料從哪裡來",
        64,
        "資料集來源、分析集篩選、外部資料為何不能當驗證。",
        (
            "資料從哪裡來？TOAGA 是公開高齡者步態資料集，有 {n_participants}高齡者、{n_clips}，"
            "其中 {n_complete_case_clips}有完整模型輸出。",
            "參考標準 Xsens 是慣性量測系統；上下相機沒有同步，所以不宣稱事件層級或跨視角一致性。",
            "Health & Gait 是公開步態資料集，只有姿勢估計模型（找出人體關節點）"
            "AlphaPose 的結果，沒有彩色影像，也沒有其他姿勢估計模型 Detectron 與 OpenPose，"
            "只能當單模型提醒，不是外部驗證。",
            "分析單位是參與者：{n_complete_case_participants}高齡者、{n_models}姿勢模型，"
            "三個模型都有完整輸出的三元組是 {scope_complete_fraction}。",
            "所有數字都來自彙總報告，圖表與講稿共用。",
            "報表標示缺失比例與被排除的參與者，不讓平均值掩蓋選擇性。",
        ),
        False,
    ),
    (
        "methods",
        "方法怎麼改",
        78,
        "從單點估計到可信邊界的四層方法演進。",
        (
            "方法分幾層。首先是固定的資料與分析單位：每位參與者獨立分割，"
            "測試集在建模前凍結，同一個人的片段不會同時出現在訓練與測試。",
            "接著是可重現的分析流程：每個階段有型別邊界與執行紀錄，缺值或失敗都回報錯誤，"
            "不默默補值、不默默跳格。",
            "不確定性也寫進方法：可靠度模型用留出單一參與者的交叉驗證，並用參與者層級拔靴重抽樣，"
            "也就是反覆重抽參與者，與精確二項信賴區間。",
            "預測區間則用共形預測，輪流留出參與者，用其餘人的誤差決定寬度。",
            "最後是邊界檢查：壓力測試 {stress_n_conditions}、視窗長度 "
            "{window_n_conditions}、跨相機外推，以及遇到缺欄位就停止的外部測試協定。",
            "姿勢估計是從 {scope_frame_rate_hz}的影片找出人體關節點，後續所有測量都從這裡開始。",
            "這些步驟都是為了讓每個數字說得出成立條件。",
        ),
        False,
    ),
    (
        "accuracy",
        "哪個模型比較準",
        57,
        "參與者層級精度、模型比較與不確定性。",
        (
            "先看哪個模型準。平均絕對誤差方面，越低越好；本研究方法是 {p2_mae}，"
            "Detectron 是 {b3_mae}，中位數模型（三個模型步頻的中位數）是 {b5_mae}；"
            "AlphaPose 是 {b1_mae}，OpenPose 是 {b2_mae}。",
            "Detectron 與本研究方法的差距只有 {head_to_head_p2_vs_b3_mae_difference}，配對結果是 "
            "{head_to_head_p2_vs_b3_wins}、{head_to_head_p2_vs_b3_ties}、"
            "{head_to_head_p2_vs_b3_losses}。",
            "本研究方法最差個體誤差是 {p2_worst_participant_mae}，個體差異比排名差距更大。",
            "所以我們不宣稱哪個模型明顯比較好；重點是前幾名幾乎打平，排名還不是穩定的結論。",
            "整體精度門檻是 {g1_threshold}，本研究方法的點估計是 {g1_value}，"
            "沒有達到事先定的門檻。",
        ),
        False,
    ),
    (
        "reliability",
        "信心分數能不能預測誤差",
        67,
        "可靠度、選擇性輸出、共同失效與覆蓋率。",
        (
            "信心分數能不能預測誤差？它與絕對誤差的整體排序相關是 "
            "{reliability_overall_rho}，信賴區間 {reliability_overall_ci_low} 到 "
            "{reliability_overall_ci_high}；排序門檻是 {reliability_g4_threshold}，點估計通過，"
            "但區間跨過門檻，只能算弱證據。",
            "個體內相關（同一位參與者片段內）是 {reliability_within_rho}，"
            "比整體高但仍不是校準；能排序誤差，不能保證命中。",
            "低不確定度組的誤差中位數仍有 {calibration_bin_0_abs_error_median}，"
            "所以信心高不等於答案對。",
            "選擇性輸出只保留有信心的片段，目標是保留 {coverage_target}，"
            "主要分析實際只保留 {coverage_primary}，也就是 {coverage_primary_clips}。",
            "選擇性輸出的覆蓋率是可保留的比例，保留不足代表看到的誤差不能代表完整母體；"
            "{coverage_excluded_participants}參與者被排除，相關門檻無法估計。",
            "所以可靠度不是校正過的不確定性，只是再檢查的訊號。",
        ),
        False,
    ),
    (
        "robustness",
        "換條件、換相機還成立嗎",
        59,
        "壓力測試、視窗長度、跨相機外推與共同失效的邊界。",
        (
            "接下來問換條件、換相機還成不成立。壓力測試共 {stress_n_conditions}，其中 "
            "{stress_n_ranking_changes} 個條件排名首位改變；本研究方法的誤差範圍從 "
            "{stress_p2_mae_min} 到 {stress_p2_mae_max}。",
            "跨相機外推整體而言不被支持：排序相關係數是 {transport_t1_rho}；覆蓋比例只保留 "
            "{transport_t2_coverage}，低於目標 {transport_t2_target_coverage}。",
            "共同失效是多個模型在同一個片段一起出錯，目前只觀察到 "
            "{agreement_common_mode_cases}；這只是警告，不是我們解決了問題。",
            "具完整覆蓋的最短視窗是 {window_first_complete_coverage_duration}，但最差模型誤差達 "
            "{window_first_complete_worst_model_mae}；{window_n_conditions}都沒達標。",
            "跨相機只換視角，不是換場域，也不是外部驗證。",
            "所以換了條件或相機，原本的排序與誤差都可能改變。",
        ),
        False,
    ),
    (
        "calibration",
        "把不確定性變成區間",
        57,
        "低目標與高目標共形區間的命中、寬度與判定。",
        (
            "再來看把不確定性變成區間。這裡用的是 Detectron 的估計，不是本研究方法。"
            "低目標區間在 {calibration_primary_n_participants}"
            "中命中 {calibration_primary_80_hits}，區間覆蓋率（命中比例）"
            "{calibration_primary_80_coverage}，平均寬度 {calibration_primary_80_mean_width}。",
            "門檻要求至少 {calibration_primary_80_min_hits}命中、平均寬度不超過 "
            "{calibration_primary_80_max_mean_width}；命中達標，但區間太寬，"
            "判定是校準有效但太寬，不是成功，也不是失敗。",
            "高目標區間命中 {calibration_primary_90_hits}、覆蓋率 "
            "{calibration_primary_90_coverage}、平均寬度 {calibration_primary_90_mean_width}，"
            "判定為達標。",
            "共形預測用過去誤差的分佈決定區間寬度，讓新個體有事先指定的命中率；代價是寬度。",
            "這頁把能不能用變成命中與寬度可檢查的承諾，讓大家知道何時該停。",
        ),
        False,
    ),
    (
        "weights",
        "調整權重有沒有用",
        50,
        "固定權重、格子搜尋與基因演算法的負面探索結果。",
        (
            "再來是調整權重有沒有用。我們比較固定權重、格子搜尋與基因演算法，全部做樣本外評估"
            "（未參與訓練）；"
            "格子搜尋誤差是 {weights_grid_oof_mae}，基因演算法是 {weights_ga_oof_mae}。",
            "Detectron 的誤差減去加權方法是 {weights_weighted_vs_detectron_difference}，"
            "負值代表加權方法誤差較大；信賴區間從 "
            "{weights_weighted_vs_detectron_ci_low} 到 {weights_weighted_vs_detectron_ci_high}，"
            "涵蓋正負方向。",
            "全樣本最佳權重：Detectron {weights_full_sample_weight_detectron}、"
            "AlphaPose {weights_full_sample_weight_alphapose}、"
            "OpenPose {weights_full_sample_weight_openpose}；這只是描述，不是對外推的承諾。",
            "所以沒有證據說加權更好；這是負面結果，只作探索性次要分析，不作為對外建議。",
        ),
        False,
    ),
    (
        "positioning",
        "信心分數不是新概念，我們不同在哪",
        54,
        "既有文獻與本研究可辯護的差異。",
        (
            "先說清楚：姿勢模型的信心值、跨模型比較與不確定性量化，在影像步態研究裡早已被多方使用，"
            "我們不宣稱這些概念由本研究提出。",
            "本研究關注的是把信心分數、跨模型離散度、缺值率與步態週期性特徵組合成可預測步頻誤差的訊號，"
            "再用共形預測建立誠實的停止報告條件。",
            "共同失效是多個模型一起出錯；可靠度加權處理模型權重，選擇性輸出處理保留比例，"
            "共形區間負責命中與寬度的承諾。",
            "我們把跨相機外推與負面結果放進同一個評估框架，讓貢獻和限制一起被檢查。",
        ),
        False,
    ),
    (
        "checklist",
        "貢獻與可信使用檢查表",
        40,
        "研究貢獻、停止失敗的協定與使用邊界。",
        (
            "貢獻與可信使用檢查表按順序看：影片長度與步態週期數、缺失率與段缺漏、時間窗位置、"
            "模型選擇、跨模型一致、相機視角與場域。",
            "任何項目不通過就停止報告；例如跨相機外推不被支持，以及低目標區間寬度超過門檻。",
            "檢查表是決策輔助，不是診斷規則；還沒有前瞻驗證，不能直接放進臨床流程。",
            "停下來不是失敗，而是把不能說的話留在外面；誠實比完整更重要。",
        ),
        False,
    ),
    (
        "limitations",
        "限制、倫理與不能說的話",
        57,
        "樣本、外部效度、臨床邊界與資料治理。",
        (
            "限制要先講清楚。樣本只有 {n_participants}高齡者、單一公開資料集；"
            "參與者層級分析讓有效樣本數更小。",
            "沒有外部多模型資料集，所以不能說外部驗證；跨相機只換視角，不是換場域。",
            "Health & Gait 只有單一模型，不能用來驗證融合或共同失效；"
            "光流補位與臨床關聯分析沒有執行，也不能寫成結果。",
            "所有結果只作測量與決策支援，不是診斷、跌倒預測或治療建議；資料不足時，"
            "停下來比補數字重要。",
            "隱私上，我們不使用參與者影片、影像或原始骨架，只使用彙總資料與合成示意。",
            "這些邊界不是附註，而是和結果同時成立的條件。",
        ),
        False,
    ),
    (
        "conclusion",
        "結論：三個帶走的訊息",
        35,
        "收斂全場，留下可記住的三句話。",
        (
            "最後帶走的核心訊息是：點估計需要區間；沒有區間的步頻，只是看起來很精確的數字。",
            "區間需要邊界；邊界來自資料、模型、場域與執行紀錄。",
            "邊界需要誠實；資料不足時，停止報告比補數字重要。",
            "原本的融合假設沒有打敗最佳單一模型，但這個負面結果讓我們更清楚可信邊界在哪裡。",
            "這就是我們想留下的測量態度。",
        ),
        False,
    ),
    (
        "references",
        "參考文獻",
        19,
        "完整書目與來源紀錄留在此頁。",
        (
            "參考文獻列核心 IEEE 書目，IEEE 是電機電子工程師學會的引用格式；"
            "完整清單見論文與專案說明文件 README。",
            "條目都查核過數位物件識別碼 DOI、預印本 arXiv 與出版資訊。",
        ),
        False,
    ),
    (
        "closing",
        "謝謝",
        7,
        "謝謝、討論與邊界提醒。",
        (
            "謝謝，歡迎問題與討論。",
            "再提醒：這是測量研究，不是診斷工具。",
        ),
        False,
    ),
    (
        "backup_thresholds",
        "備用：關鍵門檻與判定",
        None,
        "只在被問到時使用：門檻與判定細節。",
        (
            "這頁只在被問到時使用，回答完就回到主線。",
            "整體精度門檻是平均絕對誤差不高於 {g1_threshold}；本研究方法是 {g1_value}，未達標。",
            "可靠度排序門檻是相關係數至少 {reliability_g4_threshold}；點估計 "
            "{reliability_overall_rho} 通過，但信賴區間跨過門檻，只算弱證據。",
            "低目標區間要求至少 {calibration_primary_80_min_hits}命中、平均寬度不高於 "
            "{calibration_primary_80_max_mean_width}；實際是 {calibration_primary_80_hits}命中、"
            "寬度 {calibration_primary_80_mean_width}，判定為校準有效但太寬。",
            "高目標區間要求至少 {calibration_primary_90_min_hits}命中、寬度不高於 "
            "{calibration_primary_90_max_mean_width}；實際 {calibration_primary_90_hits}命中、"
            "寬度 {calibration_primary_90_mean_width}，達標。",
            "回答完就回到主線，不主動念這些門檻。",
        ),
        True,
    ),
    (
        "backup_glossary",
        "備用：名詞與常見問題",
        None,
        "只在被問到時使用：名詞與常見問題。",
        (
            "這頁只在被問到時使用，回答完就回到主線。",
            "步頻就是每分鐘步數；平均絕對誤差是預測值與參考值差距的平均，越小越好。",
            "共形預測是用過去誤差的分佈決定區間寬度，讓新個體有事先指定的命中率。",
            "共同失效是多個模型在同一個片段一起出錯，會讓共識看起來很安全，其實不是。",
            "跨相機外推只換相機視角，不換資料集與場域，所以不是外部驗證。",
            "回答完就回到主線。",
        ),
        True,
    ),
)


_QA_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "sample_size",
        "為什麼只有 {n_participants}？",
        "TOAGA 是公開步態資料集，釋出的參與者比可分析母體多，但只有 {n_participants}有 "
        "Xsens 慣性量測參考；"
        "完整三元組（三個模型都有完整輸出的片段）涵蓋 {n_complete_case_clips}，"
        "全部樣本是 {n_clips}。"
        "這是可分析母體，不是我們挑掉的結果。"
        "小樣本讓信賴區間變寬，所以我們把個體與不確定性一起報。",
        "不能說這 {n_participants}代表所有高齡者。",
    ),
    (
        "cross_camera",
        "跨相機外推為何不是外部驗證？",
        "跨相機只換視角，資料集、參考量測與協定都相同；參與者互不重疊，但場域沒有換。"
        "整體結果不被支持：排序相關係數是 {transport_t1_rho}；覆蓋比例只保留 "
        "{transport_t2_coverage}，低於目標 {transport_t2_target_coverage}。"
        "外部驗證需要新的資料集、新的場域與獨立參考量測。",
        "我們只能說在 TOAGA 這個公開步態資料集內，相機視角外推未獲支持。",
    ),
    (
        "external_validation",
        "為什麼沒有外部驗證？",
        "因為沒有其他具備原始彩色影像與完整多模型輸出的公開高齡者步態資料集可用。"
        "Health & Gait 也是公開步態資料集，但只釋出姿勢模型結果與輪廓，"
        "沒有原始彩色影像，也沒有其他模型。跨相機只換視角，不是換場域；"
        "所以本研究只能說尚未執行外部驗證。",
        "沒有外部驗證，不能把跨相機結果說成跨場域驗證。",
    ),
    (
        "p2_ranking",
        "本研究方法為何沒有贏？",
        "本研究方法的平均絕對誤差是 {p2_mae}，Detectron 是 {b3_mae}，中位數模型是 {b5_mae}。"
        "整體精度值是 {g1_value}，未達整體精度門檻 {g1_threshold}。與 Detectron 的差距只有 "
        "{head_to_head_p2_vs_b3_mae_difference}，配對結果是 {head_to_head_p2_vs_b3_wins}、"
        "{head_to_head_p2_vs_b3_ties}、{head_to_head_p2_vs_b3_losses}，信賴區間也重疊。"
        "重點不是誰奪冠，而是前幾名幾乎打平，個體差異更大。",
        "不能說 Detectron 顯著較好。",
    ),
    (
        "no_video",
        "為什麼不用真實影片？",
        "這是隱私與研究設計的選擇：真實影片、影像與個別骨架都可能重新識別參與者。"
        "簡報只用彙總圖表與合成姿勢示意，足以說明方法與結果。要看影片才能相信的主張，"
        "我們就不放進主證據。",
        "沒有影片不等於沒有驗證，但影片也不是本研究的展示素材。",
    ),
    (
        "health_gait",
        "Health & Gait 為何不能測完整方案？",
        "Health & Gait 是公開步態資料集，只釋出姿勢模型 AlphaPose 的結果，沒有原始彩色影像，"
        "所以只能跑單一模型，有效樣本數也無法估計。"
        "沒有多模型就沒有融合、共同失效或有效樣本數分析，不能回答跨相機外推的問題。"
        "它最多是單模型可攜性提醒，不是外部驗證。",
        "不能把單模型結果說成外部跨相機驗證。",
    ),
    (
        "clinical",
        "這能不能臨床使用？",
        "不行，這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。樣本只有 {n_participants}、"
        "單一資料集，檢查表也還沒有前瞻驗證。臨床使用需要場域驗證、同意與監管審查。",
        "這不是診斷工具；這個結果不支持臨床決策。我們只能說在這個場域、這個族群、這個分析流程下，"
        "結果成立。",
    ),
    (
        "common_mode",
        "共同失效只有 {agreement_common_mode_cases}，還能說什麼？",
        "我們只能說共同失效目前只偵測到 {agreement_common_mode_cases}，"
        "也就是多個模型在同一個片段一起出錯；"
        "發生比例不可估計。這是警告訊號，"
        "不是選擇性停止有效的證明。下一步需要更大的樣本與更多失效案例。",
        "不能說我們解決了共同失效。",
    ),
    (
        "coverage",
        "可保留的比例只有 {coverage_primary}，夠嗎？",
        "不夠；目標是 {coverage_target}，實際保留的是 {coverage_actual}（{coverage_retained}），"
        "主要分析是 {coverage_primary}（{coverage_primary_clips}）。有 "
        "{coverage_excluded_participants}參與者被排除，所以選擇性輸出門檻與敏感度項目無法估計。"
        "不能把主要分析的平均絕對誤差當成完整覆蓋的表現，這是負面結果，也是報告的邊界。",
        "保留比例低時的平均絕對誤差不能外推成高保留比例的表現。",
    ),
    (
        "g4_ci",
        "可靠度排序門檻的信賴區間跨過門檻，算通過嗎？",
        "點估計是 {reliability_overall_rho}，可靠度排序門檻是 {reliability_g4_threshold}，"
        "檢查狀態是通過。但信賴區間是 {reliability_overall_ci_low} 到 "
        "{reliability_overall_ci_high}，跨過門檻。所以我們說弱證據，不說校準或強證據；"
        "可靠度能排序誤差，但不保證校準。",
        "不能把點估計通過說成確定通過。",
    ),
    (
        "should_downgrade",
        "如果某個面板被降級，會怎樣？",
        "標準版面需要所有核心面板；缺面板時，標準產生器會直接失敗停止，不能產生看起來完整的簡報。"
        "降級時要刪掉該面板，或在該主題標示為探索性並在限制說明。不能把探索性數字當成主要結果。"
        "這是研究誠信的紅線。",
        "降級不是刪掉證據，而是把主張縮到資料支持的範圍。",
    ),
    (
        "reproducibility",
        "數字要怎麼重跑？",
        "每次正式執行都有執行紀錄：程式版本、設定雜湊、輸入檔雜湊、套件鎖檔雜湊、"
        "執行編號與輸出雜湊。重跑指令在專案說明文件 README 的重建區段，彙總報告資料是唯一數字來源。"
        "用乾淨版本加上相同設定，才能重現相同數字。",
        "口頭數字或手改結果都不算正式結果。",
    ),
    (
        "privacy",
        "參與者隱私怎麼保護？",
        "參與者代號是去識別化的，身分對應表放在版本庫之外；原始影片、影像與姿勢資料都不進版控。"
        "簡報只用彙總資料與合成素材，沒有可識別影像。衍生資料也當成敏感資料處理。",
        "不能把參與者資料貼進提示、議題或提交訊息。",
    ),
    (
        "calibration_decision",
        "低目標校準判定為校準有效但太寬，算通過嗎？",
        "低目標命中 {calibration_primary_80_hits}、平均寬度 {calibration_primary_80_mean_width}，"
        "門檻要求至少 {calibration_primary_80_min_hits}命中且平均寬度不高於 "
        "{calibration_primary_80_max_mean_width}。所以判定為校準有效但太寬，不能說可部署。",
        "寬度超過門檻時不能宣稱可部署，只能說校準形式成立。",
    ),
    (
        "weights_negative",
        "權重探索沒有改善，為什麼還要做？",
        "格子搜尋是 {weights_grid_oof_mae}，基因演算法是 {weights_ga_oof_mae}；"
        "Detectron 的誤差減去加權方法是 {weights_weighted_vs_detectron_difference}，"
        "負值代表加權方法誤差較大，信賴區間從 "
        "{weights_weighted_vs_detectron_ci_low} 到 {weights_weighted_vs_detectron_ci_high} "
        "涵蓋正負方向，所以沒有證據說加權更好。全樣本誤差曲面有 {weights_grid_surface_points}，"
        "但那只是描述。負面結果也照報，權重探索只作探索性次要分析，不升為主要結果。",
        "負面結果也是結果，不能因為沒有改善就藏起來。",
    ),
    (
        "weights_budget",
        "預算對齊的基因演算法和格子搜尋比，差多少？",
        "預算對齊的基因演算法樣本外誤差是 {weights_budget_aligned_oof_mae}，格子搜尋是 "
        "{weights_grid_oof_mae}，差異是 {weights_grid_vs_budget_difference}。"
        "差異小於事先定的優勢門檻，所以沒有證據說哪個更好。預算調整是設計細節，不改變負面結果。",
        "不能把預算調整說成方法突破。",
    ),
    (
        "calibration_sensitivity",
        "敏感度分析的命中和主要分析相同嗎？",
        "這些區間都以 Detectron 的估計建立。"
        "主要分析使用 {calibration_primary_n_clips}，命中 {calibration_primary_80_hits}；"
        "敏感度分析使用 {calibration_sensitivity_n_clips}，命中 "
        "{calibration_sensitivity_80_hits}。它們分開報告，不混合。",
        "敏感度結果只作備份檢查，不取代主要分析的判定。",
    ),
    (
        "calibration_risk",
        "依風險分組的結果，能當決策規則嗎？",
        "區間以 Detectron 的估計建立，低風險組區間覆蓋率是 "
        "{calibration_risk_low_80_coverage}，高風險組是 "
        "{calibration_risk_high_80_coverage}。這是描述性的分組結果，不是驗證過的規則。"
        "不能把它當成臨床決策規則。",
        "這不是診斷工具，不能把風險分組當成臨床規則。",
    ),
    (
        "novelty",
        "信心分數是既有做法嗎？本研究不同在哪？",
        "是的，影像步態研究已經使用姿勢模型信心分數、跨模型比較與不確定性量化；"
        "我們不宣稱這些概念由本研究提出。本研究關注的是把信心、跨模型離散度、缺值率與"
        "步態週期性特徵組合成可預測步頻誤差的訊號。再用共形預測建立停止報告的條件，"
        "並把共同失效、可靠度加權、選擇性輸出與跨相機外推放在同一個評估框架裡，"
        "這是可辯護的差異。",
        "不能說信心分數、跨模型比較或不確定性量化是本研究提出的概念。",
    ),
    (
        "interval_value",
        "區間太寬仍算有價值的結果嗎？",
        "以 Detectron 的估計建立的低目標區間命中 {calibration_primary_80_hits}，區間覆蓋率 "
        "{calibration_primary_80_coverage}，"
        "但平均寬度 {calibration_primary_80_mean_width}超過門檻 "
        "{calibration_primary_80_max_mean_width}。這不是成功也不是失敗，"
        "是把能不能用變成命中與寬度可分別檢查的承諾。寬度告訴我們現在的資料還不足以給出實用區間，"
        "下一步要補資料與驗證，而不是假裝很窄。",
        "不能把太寬的區間說成失敗，也不能說成可部署。",
    ),
)


def _render(template: str, resolve: Callable[[str], str]) -> str:
    def replace(match: re.Match[str]) -> str:
        return resolve(match.group(1))

    return _PLACEHOLDER_RE.sub(replace, template)


def _render_template(
    report: NumberedReport,
    template: str,
    numbers_used: dict[str, str],
) -> str:
    def resolve(key: str) -> str:
        if key not in report.numbers:
            raise StageError("speaker-script", f"script references unknown number {key}")
        value = report.number_text(key)
        numbers_used[key] = value
        return value

    return _render(template, resolve)


def _render_with_values(template: str, values: Mapping[str, str]) -> str:
    def resolve(key: str) -> str:
        if key not in values:
            raise StageError("speaker-script", f"template references unrendered number {key}")
        return values[key]

    return _render(template, resolve)


def build_speaker_script(
    report: NumberedReport,
    *,
    report_run_id: str,
    report_sha256: str,
    speaking_rate_cpm: int = SPEAKING_RATE_CPM,
) -> SpeakerScript:
    """Render the authored templates with the canonical report numbers."""

    numbers_used: dict[str, str] = {}

    def render(template: str) -> str:
        return _render_template(report, template, numbers_used)

    sections = tuple(
        ScriptSection(
            key=key,
            title=title,
            seconds=seconds,
            purpose=purpose,
            lines=tuple(render(line) for line in lines),
            backup=backup,
        )
        for key, title, seconds, purpose, lines, backup in _SECTION_SPECS
    )
    qa = tuple(
        QaItem(
            topic=topic,
            question=render(question),
            answer=render(answer),
            boundary=render(boundary),
        )
        for topic, question, answer, boundary in _QA_SPECS
    )
    timed_seconds = sum(section.seconds for section in sections if section.seconds is not None)
    if timed_seconds != SCRIPT_SECONDS:
        raise StageError("speaker-script", "section budgets do not sum to the fixed script length")
    return SpeakerScript(
        sections=sections,
        qa=qa,
        buffer_seconds=BUFFER_SECONDS,
        speaking_rate_cpm=speaking_rate_cpm,
        report_run_id=report_run_id,
        report_sha256=report_sha256,
        numbers_used=numbers_used,
    )


def script_section_lines(report: NumberedReport) -> dict[str, tuple[str, ...]]:
    """Render every spoken line for every section from the report."""

    rendered: dict[str, tuple[str, ...]] = {}
    for key, _title, _seconds, _purpose, templates, _backup in _SECTION_SPECS:
        rendered[key] = tuple(_render_template(report, template, {}) for template in templates)
    return rendered


def estimate_seconds(text: str, *, cpm: int = SPEAKING_RATE_CPM) -> int:
    """Estimate speaking time at the pre-registered character rate.

    Punctuation is pause, not speech. CJK characters count once; a maximal
    Latin/numeric token such as ``P2``, ``TOAGA``, or ``95%`` counts as roughly
    two spoken characters and is counted once, not once per Latin fragment plus
    once per digit.
    """

    if cpm <= 0:
        raise ValueError("cpm must be positive")
    score = len(_CJK_RE.findall(text)) + 2 * len(_LATIN_NUMBER_TOKEN_RE.findall(text))
    return int(math.ceil(score / cpm * 60.0))


def _spoken_text(script: SpeakerScript) -> str:
    section_text = "\n".join(section.text for section in script.sections)
    qa_text = "\n".join(f"{item.question}\n{item.answer}\n{item.boundary}" for item in script.qa)
    return f"{section_text}\n{qa_text}"


def _authored_templates() -> tuple[str, ...]:
    """Every spoken template, before any canonical number is substituted."""

    templates: list[str] = []
    for _key, _title, _seconds, _purpose, lines, _backup in _SECTION_SPECS:
        templates.extend(lines)
    for _topic, question, answer, boundary in _QA_SPECS:
        templates.extend((question, answer, boundary))
    return tuple(templates)


def _mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def _short(text: str, limit: int = 48) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _audit_template_text(
    templates: Sequence[str],
    *,
    numbers_used: Mapping[str, str],
    report: NumberedReport | None = None,
) -> list[str]:
    problems: list[str] = []
    placeholder_keys: set[str] = set()
    for template in templates:
        placeholder_keys.update(_PLACEHOLDER_RE.findall(template))
        stripped = _PLACEHOLDER_RE.sub(" ", template)
        if "{" in stripped or "}" in stripped:
            problems.append(f"malformed placeholder in: {_short(template)}")
        stripped = _STRUCTURAL_LABEL_RE.sub(" ", stripped)
        literal_numbers = sorted(set(_NUMBER_RE.findall(stripped)))
        if literal_numbers:
            problems.append(
                "authored text has literal numbers "
                f"{', '.join(literal_numbers)} in: {_short(template)}"
            )
        chinese_text = stripped
        for allowed in _CN_NUMERAL_ALLOWED:
            chinese_text = chinese_text.replace(allowed, " ")
        chinese_counts = sorted(set(_CN_NUMERAL_RE.findall(chinese_text)))
        if chinese_counts:
            problems.append(
                "authored text has Chinese numerals "
                f"{', '.join(chinese_counts)} in: {_short(template)}"
            )

    missing = sorted(placeholder_keys - set(numbers_used))
    if missing:
        problems.append("templates reference unrendered numbers: " + ", ".join(missing))
    extra = sorted(set(numbers_used) - placeholder_keys)
    if extra:
        problems.append("script carries numbers not referenced by templates: " + ", ".join(extra))

    if report is not None:
        for key in sorted(numbers_used):
            if key not in report.numbers:
                problems.append(f"deck_numbers.json has no {key}")
                continue
            expected_text = report.number_text(key)
            if numbers_used[key] != expected_text:
                problems.append(
                    f"{key} rendered as {numbers_used[key]!r}, expected {expected_text!r}"
                )
    return problems


def audit_templates(
    templates: Sequence[str],
    *,
    numbers_used: Mapping[str, str],
    report: NumberedReport | None = None,
) -> tuple[bool, str]:
    """Audit authored templates for literal measurements before rendering.

    This is the public seam for the strict template rule: callers can pass a
    candidate template without monkeypatching the module constants. An authored
    ``11`` or ``十一位`` fails even when the same value exists in the report.
    """

    problems = _audit_template_text(templates, numbers_used=numbers_used, report=report)
    if problems:
        raise StageError("speaker-script", "; ".join(problems))
    return True, "authored templates contain no literal measurements"


def audit_script_numbers(
    script: SpeakerScript,
    report: NumberedReport | None = None,
) -> tuple[bool, str]:
    """Reject authored numerals and verify every placeholder against the report.

    The audit is template-based rather than a rendered-value allowlist. When a
    report is supplied, every placeholder must render exactly to
    ``report.number_text(key)``, and every rendered section must still match its
    authored template.
    """

    problems = _audit_template_text(
        _authored_templates(),
        numbers_used=script.numbers_used,
        report=report,
    )

    for spec, section in zip(_SECTION_SPECS, script.sections, strict=True):
        expected = tuple(_render_with_values(line, script.numbers_used) for line in spec[4])
        if expected != section.lines:
            problems.append(f"section {section.key} does not match its authored template")
    for spec, item in zip(_QA_SPECS, script.qa, strict=True):
        topic, question, answer, boundary = spec
        expected = (
            _render_with_values(question, script.numbers_used),
            _render_with_values(answer, script.numbers_used),
            _render_with_values(boundary, script.numbers_used),
        )
        actual = (item.question, item.answer, item.boundary)
        if expected != actual:
            problems.append(f"Q&A {topic} does not match its authored template")

    if problems:
        raise StageError("speaker-script", "; ".join(problems))
    return True, "all spoken numbers are rendered from deck_numbers.json"


def audit_script(
    script: SpeakerScript,
    report: NumberedReport | None = None,
) -> tuple[ScriptCheck, ...]:
    """Run the content, timing, number, and Q&A checks used by the runner."""

    checks: list[ScriptCheck] = []
    expected_keys = [spec[0] for spec in _SECTION_SPECS]
    checks.append(
        ScriptCheck(
            "sections",
            [section.key for section in script.sections] == expected_keys,
            f"{len(script.sections)} sections",
        )
    )
    too_long = [
        section.key
        for section in script.main_sections
        if estimate_seconds(section.text, cpm=script.speaking_rate_cpm) > section.seconds
    ]
    estimated = script.estimated_seconds
    timing_ok = (
        not too_long
        and script.total_seconds == SCRIPT_SECONDS
        and SCRIPT_SECONDS <= estimated <= ESTIMATED_MAX_SECONDS
        and all(section.seconds is None for section in script.backup_sections)
    )
    timing_detail = f"estimated {estimated}s within {SCRIPT_SECONDS}–{ESTIMATED_MAX_SECONDS}s"
    if too_long:
        timing_detail = "over budget: " + ", ".join(too_long)
    elif script.total_seconds != SCRIPT_SECONDS:
        timing_detail = (
            f"section budgets sum to {script.total_seconds}s, expected {SCRIPT_SECONDS}s"
        )
    elif estimated < SCRIPT_SECONDS:
        timing_detail = f"estimated {estimated}s is shorter than the {SCRIPT_SECONDS}s target"
    checks.append(ScriptCheck("timing", timing_ok, timing_detail))

    try:
        number_ok, number_detail = audit_script_numbers(script, report)
    except StageError as exc:
        number_ok, number_detail = False, str(exc)
    checks.append(ScriptCheck("numbers", number_ok, number_detail))

    qa_problems: list[str] = []
    if [item.topic for item in script.qa] != list(QA_TOPICS):
        qa_problems.append(f"topics do not match the required {len(QA_TOPICS)} topics")
    for item in script.qa:
        sentences = [part for part in item.answer.split("。") if part.strip()]
        if not 2 <= len(sentences) <= 4:
            qa_problems.append(f"{item.topic} has {len(sentences)} sentences")
        if not item.answer.endswith("。"):
            qa_problems.append(f"{item.topic} answer does not end with a full stop")
        if not item.question.endswith("？"):
            qa_problems.append(f"{item.topic} question does not end with a question mark")
        if not item.boundary.strip():
            qa_problems.append(f"{item.topic} has no boundary sentence")
    boundary_text = "\n".join(item.boundary for item in script.qa)
    for phrase in REQUIRED_BOUNDARY_PHRASES:
        if phrase not in boundary_text:
            qa_problems.append(f"Q&A boundaries are missing {phrase!r}")
    checks.append(
        ScriptCheck(
            "qa",
            not qa_problems,
            "; ".join(qa_problems) or f"{len(script.qa)} Q&A items",
        )
    )

    copy_texts = [line for section in script.sections for line in section.lines] + [
        text for item in script.qa for text in (item.question, item.answer, item.boundary)
    ]
    copy_problems: list[str] = []
    for section in script.backup_sections:
        if not any("只在被問到時使用" in line for line in section.lines):
            copy_problems.append(f"backup section {section.key} lacks the backup-only marker")
    for section in script.sections:
        if not section.lines:
            copy_problems.append(f"section {section.key} has no script lines")
    for text in copy_texts:
        if "{" in text or "}" in text:
            copy_problems.append(f"unrendered placeholder in: {_short(text)}")
        if "受試者" in text:
            copy_problems.append(f"uses 受試者 in: {_short(text)}")
        codes = sorted({match.group(0) for match in _INTERNAL_CODE_RE.finditer(text)})
        if codes:
            copy_problems.append(f"internal codes {', '.join(codes)} in: {_short(text)}")
        unknown = sorted(set(_ASCII_TOKEN_RE.findall(text)) - ALLOWED_LATIN_TOKENS)
        if unknown:
            copy_problems.append(
                f"unexplained Latin tokens {', '.join(unknown)} in: {_short(text)}"
            )
    checks.append(
        ScriptCheck(
            "copy",
            not copy_problems,
            "no internal codes, banned jargon, or unrendered placeholders"
            if not copy_problems
            else "; ".join(copy_problems[:4]),
        )
    )

    term_problems: list[str] = []
    ordered_texts = copy_texts
    for term, explanations in _TERM_EXPLANATIONS:
        first = next((text for text in ordered_texts if term in text), None)
        if first is None:
            term_problems.append(f"missing term {term}")
            continue
        missing_fragments = [fragment for fragment in explanations if fragment not in first]
        if missing_fragments:
            term_problems.append(
                f"{term} is not explained in Chinese at first use "
                f"(missing {', '.join(missing_fragments)})"
            )
    checks.append(
        ScriptCheck(
            "terms",
            not term_problems,
            "required terms are explained in Chinese at first use"
            if not term_problems
            else "; ".join(term_problems[:4]),
        )
    )
    return tuple(checks)


def check_rehearsal(measured_seconds: float) -> tuple[bool, str]:
    """Validate a recorded rehearsal against 16:30–20:00."""

    if not math.isfinite(measured_seconds) or measured_seconds <= 0:
        raise StageError("speaker-script", "rehearsal seconds must be finite and positive")
    ok = MIN_REHEARSAL_SECONDS <= measured_seconds <= MAX_REHEARSAL_SECONDS
    detail = (
        f"{measured_seconds:.2f}s is inside {MIN_REHEARSAL_SECONDS}–{MAX_REHEARSAL_SECONDS}s"
        if ok
        else f"{measured_seconds:.2f}s is outside {MIN_REHEARSAL_SECONDS}–{MAX_REHEARSAL_SECONDS}s"
    )
    return ok, detail


def rehearsal_record(measured_seconds: float | None) -> Rehearsal:
    """Record a measured rehearsal, or mark it as a human follow-up."""

    if measured_seconds is None:
        return Rehearsal(
            measured_seconds=None,
            ok=None,
            detail="not recorded; a human rehearsal is required before the presentation",
        )
    ok, detail = check_rehearsal(measured_seconds)
    return Rehearsal(measured_seconds=measured_seconds, ok=ok, detail=detail)


def render_markdown(script: SpeakerScript, rehearsal: Rehearsal | None = None) -> str:
    """Render the human-facing script and Q&A document."""

    rehearsal = rehearsal or rehearsal_record(None)
    lines = [
        f"# 16 分 30 秒（20 分鐘版）口頭報告講稿與問答（{SCRIPT_SECONDS} 秒）",
        "",
        f"- 總預算：正文 {SCRIPT_SECONDS} 秒（{_mmss(SCRIPT_SECONDS)}）＋ "
        f"{script.buffer_seconds} 秒緩衝；總長上限 {_mmss(MAX_REHEARSAL_SECONDS)}。",
        f"- 語速模型：每分鐘 {script.speaking_rate_cpm} 個說話單位；一個漢字算 1、"
        f"一個英數詞算 2。主文共 {script.character_count} 個漢字，"
        f"工具估計 {script.estimated_seconds} 秒。",
        f"- 來源：`results/deck_numbers.json`，執行編號 `{script.report_run_id}`，"
        f"檔案雜湊 `{script.report_sha256}`。",
        "- 所有數字都由 `deck_numbers.json` 帶入；講稿不引入新數字。",
        f"- 主簡報 {len(script.main_sections)} 頁、備用 {len(script.backup_sections)} 頁；"
        "備用頁只在被問到時使用，不列入目錄，也不計入正文配時。",
        f"- 排練狀態：{_rehearsal_line(rehearsal)}",
        "",
        "## 時間分配（主簡報）",
        "",
        "| 區段 | 秒數 | 目的 |",
        "|---|---:|---|",
    ]
    for index, section in enumerate(script.main_sections, start=1):
        lines.append(f"| {index}. {section.title} | {section.seconds} | {section.purpose} |")
    lines.extend(
        [
            "",
            f"主文合計 {sum(section.seconds for section in script.main_sections)} 秒；"
            f"另留 {script.buffer_seconds} 秒緩衝。",
            "",
            "## 逐段講稿（主簡報）",
            "",
        ]
    )
    for index, section in enumerate(script.main_sections, start=1):
        lines.extend(
            [
                f"### {index}. {section.title}（{section.seconds} 秒）",
                "",
                *section.lines,
                "",
            ]
        )
    if script.backup_sections:
        lines.extend(
            [
                "## 備用講稿（只在被問到時使用）",
                "",
                "> 以下備用頁只在被問到時使用，不列入目錄，也不計入正文配時。",
                "",
            ]
        )
        for section in script.backup_sections:
            lines.extend(
                [
                    f"### {section.title}（只在被問到時使用）",
                    "",
                    *section.lines,
                    "",
                ]
            )
    lines.extend(["## 問與答", ""])
    for index, item in enumerate(script.qa, start=1):
        lines.extend(
            [
                f"### {index}. {item.question}",
                "",
                item.answer,
                "",
                f"**邊界句：** {item.boundary}",
                "",
            ]
        )
    lines.extend(
        [
            "## 插問與接回主線",
            "",
            "- 被問到時先回答問題，回答完後，用一句話接回剛才的主線。",
            "- 需要細節才切到備用頁；備用頁只在被問到時使用，回答完就回到主線。",
            "- 若問題超出準備範圍，如實說不在本次分析內，不臨時補數字。",
            "",
            "## 排練與超時處理",
            "",
            f"1. 目前狀態：{_rehearsal_line(rehearsal)}",
            "2. 至少排練三次並計時；排練錄音或錄影，檢查語速、停頓與轉場。",
            f"3. 目標 {MIN_REHEARSAL_SECONDS}–{MAX_REHEARSAL_SECONDS} 秒"
            f"（{_mmss(MIN_REHEARSAL_SECONDS)}–{_mmss(MAX_REHEARSAL_SECONDS)}）；"
            f"超過 {_mmss(MAX_REHEARSAL_SECONDS)} 時先砍動機與方法的細節，不砍成果區段的證據。",
            "4. 若提早講完，只加解釋與停頓，不新增主題或數字。",
            "5. 實測後以 `uv run gait speaker-script "
            "--rehearsal-seconds <秒數>` 重跑；實測通過才標成正式版本。",
            "",
        ]
    )
    return "\n".join(lines)


def render_qa_markdown(script: SpeakerScript) -> str:
    """Render the Q&A companion used during rehearsal and the defense."""

    lines = [
        "# 口試問答準備",
        "",
        f"- 來源：`results/speaker_script.json`；報告執行編號 `{script.report_run_id}`。",
        "- 每題以 2–4 句回答，另附邊界句；數字全部來自 `deck_numbers.json`。",
        "",
    ]
    for index, item in enumerate(script.qa, start=1):
        lines.extend(
            [
                f"## {index}. {item.question}",
                "",
                item.answer,
                "",
                f"**邊界句：** {item.boundary}",
                "",
            ]
        )
    lines.extend(
        [
            "## 固定邊界句",
            "",
            "- 「這不是診斷工具。」",
            "- 「這個結果不支持臨床決策。」",
            "- 「我們只能說在這個場域、這個族群、這個分析流程下，結果成立。」",
            "",
            "## 使用原則",
            "",
            "- 先回答問題，再給一個數字，最後收在邊界句；不要展開新主題。",
            "- 回答完後，用一句話接回剛才的主線；需要細節才切到備用頁。",
            "- 被問到資料外推、臨床使用或隱私時，直接使用預先寫好的邊界句。",
            "- 若問題超出 `deck_numbers.json` 的範圍，說明不在本次分析內，不臨時補數字。",
            "",
        ]
    )
    return "\n".join(lines)


def _rehearsal_line(rehearsal: Rehearsal) -> str:
    if not rehearsal.recorded:
        return "尚未實測；需要報告者人工排練並記錄，工具估算不能代替。"
    marker = "通過" if rehearsal.ok else "未通過"
    return f"實測 {rehearsal.measured_seconds:.1f} 秒（{marker}；{rehearsal.detail}）。"
