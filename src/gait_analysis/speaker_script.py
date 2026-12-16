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
    "三幕",
    "不一樣",
    "下一步",
    "一律",
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_NUMBER_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[&+.\-][A-Za-z0-9]+)*")
_PLACEHOLDER_RE = re.compile(r"\{([a-z0-9_]+)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

QA_TOPICS = (
    "sample_size",
    "cross_camera",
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
    "我們只能說在這個場域、這個族群、這個 pipeline 下",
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
            "各位好，今天要報告的是步頻測量的可信邊界。",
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
            "接下來的內容分成研究起點、研究歷程、研究設計、研究結果、研究定位與收束，"
            "最後是參考文獻。",
            "我們先從銀髮族與步頻的關係談起，再看研究怎麼從提案走到結案，最後回到可信使用的條件。",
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
            "步頻是每分鐘步數，也就是 cadence；它是行動能力很直觀的重要時序指標，這次 "
            "{n_participants}的分析就從這裡開始。",
            "這次分析 {n_participants}高齡者、{n_clips}；完整模型具備的有 "
            "{n_complete_case_clips}，比例是 {scope_complete_fraction}。",
            "這裡談的是測量與決策支援，不是診斷，也不是跌倒預測。",
            "如果數字看起來很精確，卻說不出它在什麼條件下成立，對高齡者與照顧者都沒有幫助。",
            "所以我們關心的不只是準不準，還有這個數字什麼時候可以拿來討論、什麼時候應該停下來。",
            "接下來，我們先看為什麼只看平均誤差還不夠，以及藏住了什麼。",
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
            "為什麼只有步頻還不夠？因為同一個走路片段，不同姿勢模型可能給出不同答案。",
            "代表片段的模型之間差距是 {representative_cadence_range}，慣性量測參考值是 "
            "{representative_reference_cadence}。",
            "平均誤差也會藏住個體差異：本研究方法最差受試者的誤差是 {p2_worst_participant_mae}，"
            "比排名之間的差距還大。",
            "所以問題不是哪個模型得冠，而是這個數字在什麼條件下可信、什麼時候應該停止報告。",
            "如果只看平均值，我們會以為很準，卻看不到某些人在某些條件下被算錯。",
            "所以我們把問題從模型排名，移到這個數字的使用條件。",
        ),
        False,
    ),
    (
        "before_after",
        "從提案到結案：Before / After",
        56,
        "研究問題、資料、方法、門檻與結果的對照。",
        (
            "這頁把提案與結案放在一起看。提案時，我們想證明可靠度加權融合能改善步頻，"
            "重點是模型排名與平均誤差。",
            "那時的問題是：能不能用模型信心與品質訊號，把融合做得比單一模型更好。",
            "結案時，問題改成可信邊界：可靠度能不能預測誤差、選擇性輸出夠不夠、跨相機能不能外推、"
            "不確定性區間有多寬。",
            "同樣的資料與模型，結論從誰比較準，變成什麼時候不能報。",
            "負面結果與沒有執行的項目都留下來，因為它們同樣告訴我們邊界在哪裡。",
            "這不是改題目，而是順著結果修正研究問題，讓主張和證據對得上。",
        ),
        False,
    ),
    (
        "timeline",
        "中間發生了什麼",
        68,
        "三階段時間線、轉向、失敗與未執行項目。",
        (
            "中間發生了什麼？提案當天，我們公開的是融合與模型比較的計畫，"
            "假設可靠度加權會帶來更好的步頻。",
            "到了轉向那天，文獻回顧與負面結果讓我們停下來：舊提案線被封存，不再當成結果。",
            "接著是校準與最終規格定案，然後完成參考文獻查核與交付封存。",
            "這條路上有幾個沒有做的東西：光流補位、臨床關聯分析，以及 Health & Gait "
            "的完整模型外部驗證。",
            "Health & Gait 是其他公開資料集，但只釋出 AlphaPose 與輪廓資料，沒有原始彩色影像，"
            "也沒有其他姿勢模型。",
            "研究問題也從融合能不能改善，轉成這個數字什麼時候可信，再收斂到受試者層級的共形區間。",
            "我們把缺口如實寫在限制裡，不把它們說成失敗，也不假裝做過。",
        ),
        False,
    ),
    (
        "questions",
        "我們想回答的四個問題",
        50,
        "準不準、可不可信、換條件行不行、區間多寬。",
        (
            "我們想回答的核心問題可以分成幾塊。先問準不準：哪個模型比較準？"
            "我們看受試者層級的平均絕對誤差與信賴區間，不看單一片段。",
            "再問可不可信：信心分數能不能預測誤差？我們看排序相關、"
            "選擇性輸出的覆蓋比例與共同失效。",
            "接著問換條件、換相機還成不成立？我們跑壓力測試、視窗長度與跨相機外推。",
            "最後問不確定性怎麼變成可檢查的區間？我們用受試者層級共形預測，"
            "分別看低目標與高目標的命中與寬度。",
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
            "資料從哪裡來？TOAGA 是公開的步態資料集，提供 {n_participants}高齡者、{n_clips}，"
            "其中 {n_complete_case_clips}有完整模型輸出。",
            "參考標準是 Xsens 慣性量測系統；top 與 bottom 相機沒有同步，"
            "所以我們不做事件層級或跨視角一致性的宣稱。",
            "Health & Gait 只釋出 AlphaPose 結果與輪廓，沒有原始彩色影像，也沒有 Detectron 與 "
            "OpenPose，所以只能當單模型可攜性提醒，不能當完整外部驗證。",
            "分析集以參與者為單位：{n_complete_case_participants}高齡者、{n_models}姿勢模型，"
            "完整三元組比例是 {scope_complete_fraction}。",
            "數字來自同一份彙總報告，後面的圖表與講稿共用這份來源。",
            "因此我們在報表裡同時標示缺失比例與被排除的受試者，不讓平均值掩蓋選擇性。",
        ),
        False,
    ),
    (
        "methods",
        "方法怎麼改",
        78,
        "從單點估計到可信邊界的四層方法演進。",
        (
            "方法可以分成幾層來看。首先是固定的資料與分析單位：每位參與者獨立分割，"
            "測試集在建模前凍結，同一個人的片段不會同時出現在訓練與測試。",
            "接著是可重現的管線：每個階段有型別邊界與執行紀錄，缺值或失敗都回報具名錯誤，"
            "不默默補值、不默默跳格。",
            "不確定性也寫進方法：可靠度模型用留出單一參與者的交叉驗證，並用受試者層級拔靴法與 "
            "Clopper–Pearson 區間。",
            "預測區間則用共形預測，輪流留出受試者，用其餘人的誤差決定寬度。",
            "最後是邊界檢查：壓力測試 {stress_n_conditions}、視窗長度 "
            "{window_n_conditions}、跨相機外推，以及遇到缺欄位就停止的外部測試協定。",
            "姿勢估計用 pose estimation 從 {scope_frame_rate_hz} 的影片估出人體關節點，"
            "後續所有測量都從這裡開始。",
            "這些步驟目的相同：讓每個數字都說得出它在什麼條件下成立。",
        ),
        False,
    ),
    (
        "accuracy",
        "哪個模型比較準",
        57,
        "受試者層級精度、模型比較與不確定性。",
        (
            "先看哪個模型比較準。MAE 是平均絕對誤差，本研究方法是 {p2_mae}，Detectron 是 "
            "{b3_mae}，中位數模型是 {b5_mae}；AlphaPose 是 {b1_mae}，OpenPose 是 {b2_mae}。",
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
            "還有，信心分數能不能預測誤差？可靠度分數與絕對誤差的整體排序相關是 "
            "{reliability_overall_rho}，信賴區間 {reliability_overall_ci_low} 到 "
            "{reliability_overall_ci_high}；排序門檻是 {reliability_g4_threshold}，點估計通過，"
            "但區間跨過門檻，只能算弱證據。",
            "個體內相關是 {reliability_within_rho}，比整體高但仍不是校準；"
            "可靠度可以幫我們排序誤差，不能保證命中。",
            "低不確定度那組的誤差中位數仍有 {calibration_bin_0_abs_error_median}，"
            "所以信心高不等於答案對。",
            "選擇性輸出的目標是保留 {coverage_target}，主要分析實際只保留 {coverage_primary}，"
            "也就是 {coverage_primary_clips}。",
            "coverage 是可保留的比例，不足代表我們看到的誤差不能代表完整母體；"
            "{coverage_excluded_participants}受試者被排除，相關門檻無法估計。",
            "這代表我們不能把可靠度當成校正過的不確定性，只能當成需要再檢查的訊號。",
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
            "跨相機外推整體不被支持：排序相關係數是 {transport_t1_rho}；覆蓋比例只保留 "
            "{transport_t2_coverage}，低於目標 {transport_t2_target_coverage}。",
            "共同失效只觀察到 {agreement_common_mode_cases}；common-mode "
            "是模型之間的共享系統偏差，這是警告，不是我們解決了問題。",
            "最短可用視窗是 {window_first_complete_coverage_duration}，但最差模型誤差達 "
            "{window_first_complete_worst_model_mae}；視窗越短，能說的越少。",
            "跨相機只換視角，不是換場域，也不是外部驗證。",
            "結果告訴我們，換了條件或相機，原本的排序與誤差都可能改變。",
        ),
        False,
    ),
    (
        "calibration",
        "把不確定性變成區間",
        57,
        "低目標與高目標共形區間的命中、寬度與判定。",
        (
            "再來看把不確定性變成區間。低目標共形區間在 {calibration_primary_n_participants}"
            "中命中 {calibration_primary_80_hits}，覆蓋率 {calibration_primary_80_coverage}，"
            "平均寬度 {calibration_primary_80_mean_width}。",
            "門檻要求至少 {calibration_primary_80_min_hits}命中、平均寬度不超過 "
            "{calibration_primary_80_max_mean_width}；命中達標，但區間太寬，"
            "所以判定是校準有效但太寬，不是成功，也不是失敗。",
            "高目標區間命中 {calibration_primary_90_hits}、覆蓋率 "
            "{calibration_primary_90_coverage}、平均寬度 {calibration_primary_90_mean_width}，"
            "判定為達標。",
            "共形預測的意思是用過去誤差的分佈決定區間寬度，讓新個體有事先指定的命中率；"
            "代價就是寬度。",
            "這頁的價值是把能不能用變成命中與寬度可分別檢查的承諾，讓大家知道什麼時候該停下來。",
        ),
        False,
    ),
    (
        "weights",
        "調整權重有沒有用",
        50,
        "固定權重、格子搜尋與基因演算法的負面探索結果。",
        (
            "再來是調整權重有沒有用。我們比較固定權重、格子搜尋與基因演算法，全部做樣本外評估；"
            "格子搜尋誤差是 {weights_grid_oof_mae}，基因演算法是 {weights_ga_oof_mae}。",
            "加權方法與 Detectron 的差異是 {weights_weighted_vs_detectron_difference}，信賴區間從 "
            "{weights_weighted_vs_detectron_ci_low} 到 {weights_weighted_vs_detectron_ci_high}，"
            "涵蓋正負方向。",
            "全樣本最佳權重（僅供描述）：Detectron {weights_full_sample_weight_detectron}、"
            "AlphaPose {weights_full_sample_weight_alphapose}、"
            "OpenPose {weights_full_sample_weight_openpose}；這只是描述，不是對外推的承諾。",
            "所以沒有證據說加權更好；這是負面結果，只作探索性次要分析，不升為主要結論，也不作為對外建議。",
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
            "貢獻與可信使用檢查表可以整理成幾個步驟：先看資料長度與缺失，再看模型與版本、"
            "跨模型一致性、相機與場域，最後看區間寬度。",
            "任何項目不通過就停止報告。這次的例子是跨相機外推不被支持，"
            "以及低目標區間寬度超過實用門檻。",
            "檢查表是決策輔助，不是診斷規則；它還沒有前瞻驗證，不能直接放進臨床流程。",
            "停下來不是失敗，而是把不能說的話留在外面。",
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
            "受試者層級分析讓有效樣本數更小。",
            "沒有外部多模型資料集，所以不能說外部驗證；跨相機只換視角，不是換場域。",
            "Health & Gait 只有單一模型，不能用來驗證融合或共同失效；"
            "光流補位與臨床關聯分析沒有執行，也不能寫成結果。",
            "所有數字都是測量與決策支援，不是診斷、跌倒預測或治療建議；資料不足時，"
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
            "參考文獻頁只列核心 IEEE 書目；完整清單與來源紀錄在論文和 README，彼此內容保持一致。",
            "所有條目都核對過 DOI、arXiv 編號或出版資訊，並涵蓋主要來源與近期研究。",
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
            "這頁只在被問到門檻細節時使用。",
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
            "這頁只在被問到名詞時使用。",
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
        "TOAGA 釋出的參與者比可分析母體多，但只有 {n_participants}有 Xsens 參考；"
        "完整三元組涵蓋 {n_complete_case_clips}，全部樣本是 {n_clips}。"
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
        "我們只能說在 TOAGA 內，相機視角外推未獲支持。",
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
        "它只釋出 AlphaPose、沒有原始彩色影像，所以只能跑單一模型；有效樣本數不足，無法估計。"
        "沒有多模型就沒有融合、共同失效或有效樣本數分析，不能回答跨相機外推的問題。"
        "它最多是單模型可攜性提醒，不是外部驗證。",
        "不能把單模型結果說成外部跨相機驗證。",
    ),
    (
        "clinical",
        "這能不能臨床使用？",
        "不行，這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。樣本只有 {n_participants}、"
        "單一資料集，檢查表也還沒有前瞻驗證。臨床使用需要場域驗證、同意與監管審查。",
        "這不是診斷工具；這個結果不支持臨床決策。我們只能說在這個場域、這個族群、這個 pipeline "
        "下，結果成立。",
    ),
    (
        "common_mode",
        "共同失效只有 {agreement_common_mode_cases}，還能說什麼？",
        "我們只能說偵測到 {agreement_common_mode_cases}共同失效，發生比例不可估計。這是警告訊號，"
        "不是選擇性停止有效的證明。下一步需要更大的樣本與更多失效案例。",
        "不能說我們解決了共同失效。",
    ),
    (
        "coverage",
        "可保留的比例只有 {coverage_primary}，夠嗎？",
        "不夠；目標是 {coverage_target}，實際保留的是 {coverage_actual}（{coverage_retained}），"
        "主要分析是 {coverage_primary}（{coverage_primary_clips}）。有 "
        "{coverage_excluded_participants}受試者被排除，所以選擇性輸出門檻與敏感度項目無法估計。"
        "不能把主要分析的平均絕對誤差當成完整覆蓋的表現，這是負面結果，也是報告的邊界。",
        "低覆蓋率下的平均絕對誤差不能外推成高覆蓋率的表現。",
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
        "執行編號與輸出雜湊。重跑指令在 README 的重建區段，彙總報告資料是唯一數字來源。"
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
        "格子搜尋是 {weights_grid_oof_mae}，基因演算法是 {weights_ga_oof_mae}，與未加權的差異是 "
        "{weights_weighted_vs_detectron_difference}，信賴區間從 "
        "{weights_weighted_vs_detectron_ci_low} 到 {weights_weighted_vs_detectron_ci_high} "
        "涵蓋正負方向，所以沒有證據說加權更好。全樣本表面有 {weights_grid_surface_points}，"
        "但那只是描述。負面結果也照報，權重探索只作探索性次要分析，不升為主要結果。",
        "負面結果也是結果，不能因為沒有改善就藏起來。",
    ),
    (
        "weights_budget",
        "預算對齊的基因演算法和格子搜尋比，差多少？",
        "預算對齊的樣本外誤差是 {weights_budget_aligned_oof_mae}，基因演算法是 "
        "{weights_ga_oof_mae}，差異是 {weights_grid_vs_budget_difference}。"
        "差異小於事先定的優勢門檻，所以沒有證據說哪個更好。預算調整是設計細節，不改變負面結果。",
        "不能把預算調整說成方法突破。",
    ),
    (
        "calibration_sensitivity",
        "敏感度分析的命中和主要分析相同嗎？",
        "主要分析使用 {calibration_primary_n_clips}，命中 {calibration_primary_80_hits}；"
        "敏感度分析使用 {calibration_sensitivity_n_clips}，命中 "
        "{calibration_sensitivity_80_hits}。它們分開報告，不混合。",
        "敏感度結果只作備份檢查，不取代主要分析的判定。",
    ),
    (
        "calibration_risk",
        "依風險分組的結果，能當決策規則嗎？",
        "低風險組覆蓋率是 {calibration_risk_low_80_coverage}，高風險組是 "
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
        "低目標區間命中 {calibration_primary_80_hits}，覆蓋率 {calibration_primary_80_coverage}，"
        "但平均寬度 {calibration_primary_80_mean_width} 超過門檻 "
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


def script_claims(report: NumberedReport) -> dict[str, str]:
    """Render the opening line of every section for deck speaker notes."""

    claims: dict[str, str] = {}
    for key, _title, _seconds, _purpose, lines, _backup in _SECTION_SPECS:
        claims[key] = _render_template(report, lines[0], {})
    return claims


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

    explanations = (
        ("pose estimation", "關節點"),
        ("cadence", "每分鐘步數"),
        ("MAE", "平均絕對誤差"),
        ("coverage", "可保留的比例"),
        ("common-mode", "系統偏差"),
    )
    missing: list[str] = []
    for term, explanation in explanations:
        matching = [
            line
            for section in script.sections
            for line in section.lines
            if term in line and explanation in line
        ]
        if not matching:
            missing.append(f"{term} ({explanation})")
        elif not any(character.isdigit() for line in matching for character in line):
            missing.append(f"{term} has no number")
    checks.append(
        ScriptCheck(
            "terms",
            not missing,
            "five terms explained with a number"
            if not missing
            else "missing: " + ", ".join(missing),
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
        f"# 16 分 30 秒（20 分鐘版）口頭報告講稿與 Q&A（{SCRIPT_SECONDS} 秒）",
        "",
        f"- 總預算：正文 {SCRIPT_SECONDS} 秒（{_mmss(SCRIPT_SECONDS)}）＋ "
        f"{script.buffer_seconds} 秒緩衝；總長上限 {_mmss(MAX_REHEARSAL_SECONDS)}。",
        f"- 語速模型：每分鐘 {script.speaking_rate_cpm} 單位；CJK 字元計 1、"
        f"Latin／數值 token 計 2。主文 {script.character_count} 個 CJK 字元，"
        f"工具估計 {script.estimated_seconds} 秒。",
        f"- 來源：`results/deck_numbers.json`，run_id `{script.report_run_id}`，"
        f"sha256 `{script.report_sha256}`。",
        "- 所有數字由 `deck_numbers.json` 以 placeholder 帶入；講稿不引入新數字。",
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
            "## 排練與超時處理",
            "",
            f"1. 目前狀態：{_rehearsal_line(rehearsal)}",
            "2. 至少排練三次並計時；排練錄音或錄影，檢查語速、停頓與轉場。",
            f"3. 目標 {MIN_REHEARSAL_SECONDS}–{MAX_REHEARSAL_SECONDS} 秒"
            f"（{_mmss(MIN_REHEARSAL_SECONDS)}–{_mmss(MAX_REHEARSAL_SECONDS)}）；"
            f"超過 {_mmss(MAX_REHEARSAL_SECONDS)} 時先砍動機與方法的細節，不砍成果區段的證據。",
            "4. 若提早講完，只加解釋與停頓，不新增主題或數字。",
            "5. 實測後以 `uv run gait speaker-script "
            "--rehearsal-seconds <秒數>` 重跑；實測通過才標成 canonical。",
            "",
        ]
    )
    return "\n".join(lines)


def render_qa_markdown(script: SpeakerScript) -> str:
    """Render the Q&A companion used during rehearsal and the defense."""

    lines = [
        "# 口試 Q&A 準備",
        "",
        f"- 來源：`results/speaker_script.json`；report run_id `{script.report_run_id}`。",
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
            "- 「我們只能說在這個場域、這個族群、這個 pipeline 下，結果成立。」",
            "",
            "## 使用原則",
            "",
            "- 先回答問題，再給一個數字，最後收在邊界句；不要展開新主題。",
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
