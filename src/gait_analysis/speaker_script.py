"""570-second speaker script and Q&A derived from the canonical report.

The script is not a second results document. Every measurement is rendered
through :meth:`ReportData.number_text`, so the spoken text and the deck share
the same ``deck_numbers.json`` source. Authored templates are allowed to contain
structural labels (RQ1, T2, P2, 95% CI) but not free-standing measurements;
:func:`audit_script_numbers` enforces that rule. User-facing copy uses Chinese
threshold names （整體精度門檻、選擇性輸出門檻、共同失效門檻、可靠度排序門檻） instead
of G1/G2/G3/G4 abbreviations (spec D10).

The timing model uses the pre-registered mixed-language score at 220 units per
minute (CJK character = 1, Latin/numeric token = 2) and the fixed section
budget from the spec: 570 seconds plus a 30 second buffer. Each section has its
own cap, so the tool estimate must land on 570 seconds. A rehearsal is still a
human action; :func:`check_rehearsal` validates a measured duration when one is
recorded, and only a measured 570–600 second rehearsal makes the artefact
canonical.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .errors import StageError

SCRIPT_SECONDS = 570
BUFFER_SECONDS = 30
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
    seconds: int
    purpose: str
    lines: tuple[str, ...]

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
    def total_seconds(self) -> int:
        return sum(section.seconds for section in self.sections)

    @property
    def character_count(self) -> int:
        return sum(len(_CJK_RE.findall(section.text)) for section in self.sections)

    @property
    def estimated_seconds(self) -> int:
        return sum(
            estimate_seconds(section.text, cpm=self.speaking_rate_cpm) for section in self.sections
        )


# (key, title, seconds, purpose, spoken lines). The seconds sum to 570.
_SECTION_SPECS: tuple[tuple[str, str, int, str, tuple[str, ...]], ...] = (
    (
        "cover",
        "封面",
        5,
        "建立題目與邊界，不設區段標題。",
        ("晚安，我們報告步頻測量的可信邊界。",),
    ),
    (
        "toc",
        "目錄",
        5,
        "讓聽眾知道行進方向。",
        ("封面之後依序前進，從背景走到文獻。",),
    ),
    (
        "background",
        "背景",
        10,
        "用一句話界定步頻與測量邊界。",
        ("步頻是每分鐘步數，是行動能力的核心時序量；本頁只談測量，不是診斷，也不談治療。",),
    ),
    (
        "motivation",
        "動機",
        82,
        "說明為什麼問題不是模型排名。",
        (
            "為什麼這件事重要？步頻是高齡者步態的核心時序量，也是行動能力評估常看的數字；"
            "但視覺估計的誤差會沿著管線放大，最後變成看起來很精確、其實有條件的數字。",
            "不同模型可能給出不同答案：代表 clip 的 cross-model range 是 {representative_cadence_ra"
            "nge}，Xsens reference 是 {representative_reference_cadence}。",
            "這不是模型誰比較潮的問題，而是同一測量在不同條件下會變。文獻多只報平均精度，"
            "較少報何時不可信、何時該停止。",
            "MAE 是平均絕對誤差，這次 P2 的 MAE 是 {p2_mae}；但只看平均，會把個體、"
            "相機與場域差異藏起來。",
            "所以我們要問的不是哪個模型奪冠，而是哪些條件會讓同一模型變得不一樣。",
            "我們只能說在這個場域、這個族群、這個 pipeline 下，數字才成立。重點。",
            "平均值會把個體差異藏起來，所以用受試者層級的誤差來看，而不是只報總表數字，"
            "還要看分布與最差個體。",
        ),
    ),
    (
        "purpose",
        "目的",
        40,
        "先說要回答什麼，再談為什麼重要。",
        (
            "先回答核心問題：視覺步頻測量，在什麼條件下可信？RQ1 問精度，RQ2 問可靠度，"
            "RQ3 問敏感度，RQ4 問 cross-camera transport 與 external readiness。"
            "先問邊界，再看排名與外推。看證據。",
            "pose estimation 是從 {scope_frame_rate_hz} 的影像估關節點；cadence 是每分鐘步數，"
            "代表 clip 的 Xsens reference 是 {representative_reference_cadence}。",
            "RQ1–RQ4 共用相同 gates，避免先結論再挑指標。",
            "交付物是 trust checklist，不是新模型；這不是診斷工具。",
        ),
    ),
    (
        "methods",
        "方法",
        126,
        "先固定分析單位與 gates，再給模型細節。",
        (
            "方法先固定分析單位與 gates，再談模型細節。",
            "資料是 TOAGA：{n_participants}受試者、{n_clips}，"
            "其中 {n_complete_case_clips} 是完整三元組，涵蓋 {n_models}姿勢模型；"
            "Health&Gait 只作 single-model portability appendix。",
            "管線每階段有 typed boundary 與 manifest，失敗就回傳具名錯誤，不默默補值。",
            "分析單位是受試者層級，採 participant-level split、固定 gates、"
            "participant-clustered bootstrap；test set 在建模前就凍結。",
            "reliability 用 LOSO ridge，特徵是品質訊號，目標是預測絕對誤差排序；"
            "stress 跑 {stress_n_conditions}，看排名與誤差怎麼變。",
            "window 比較 {window_n_conditions} 與 paired full-clip reference；"
            "event detector 要求 {window_event_min_stride_intervals}，"
            "且 {window_event_min_events_per_side}。",
            "校準用留出式共形預測：輪流留出，用其餘受試者的殘差定寬度；"
            "低目標與高目標分開報告，重點是命中數與平均寬度。",
            "權重探索只作 exploratory secondary：固定權重、格子搜尋與基因演算法，"
            "全部用嵌套留出式評估，選哪個方法依事先規則。",
            "聚焦問題：低目標校準區間能不能至少命中事先定的下限，且平均寬度不超過事先定的上限？",
            "agreement 看 cross-model range、within-subject rho 與 common-mode；"
            "common-mode 是共享系統偏差；transport 做 camera-disjoint 的 T1、T2、T3。",
            "隨機性固定 seed，rerun 必須得到相同測量；數字由 deck_numbers.json 管理，"
            "deck 與講稿共用相同 canonical report。",
            "外部 harness 缺欄位就 fail closed，也不做外部推論。",
            "gate 門檻事先固定，不事後調整；結果出來時沒有討價還價的空間，對各組一律相同。",
        ),
    ),
    (
        "three_acts",
        "三幕",
        193,
        "依序回答 RQ1–RQ4，並把不確定性放在數字旁邊。",
        (
            "成果先看 RQ1。MAE 最低的是 B3 {b3_mae}、P2 {p2_mae}、B5 {b5_mae}；"
            "AlphaPose 是 {b1_mae}，OpenPose 是 {b2_mae}。",
            "P2 的整體精度值是 {g1_value}，未達整體精度門檻 {g1_threshold}，彼此 CI 重疊，"
            "差距只有 {head_to_head_p2_vs_b3_mae_difference}，不能說 B3 顯著奪冠。",
            "個體 worst-subject MAE 是 {p2_worst_participant_mae}，個體差異大於排名；"
            "B3、P2、B5 的差距小於個體差異，排名不是穩定結論。相機分層只做 descriptive，"
            "不做推論；平均值不能代表個人。",
            "RQ2 的 calibration bins 不是單調；低不確定度的 bin 仍有誤差，"
            "所以 reliability 只能排序，不能當校準。reliability 與 calibration 不同，"
            "不能互相替代。",
            "coverage 是可保留的比例：retained {coverage_actual}（{coverage_retained}），"
            "primary {coverage_primary}（{coverage_primary_clips}），都低於目標 {coverage_target}；"
            "{coverage_excluded_participants}受試者被排除，選擇性輸出門檻與敏感度項目是 "
            "not_estimable。"
            "primary MAE 不能當成完整母體表現。coverage 不足是 negative result，不能忽略。",
            "RQ2：overall rho 是 {reliability_overall_rho}，"
            "95% CI {reliability_overall_ci_low}–{reliability_overall_ci_high}；"
            "可靠度排序門檻的點估計 gate 是 pass，但 CI 跨過 {reliability_g4_threshold}，"
            "所以是 weak evidence，不能說 calibration。",
            "校準結果：主要分析 {calibration_primary_n_clips}、受試者 "
            "{calibration_primary_n_participants}；低目標命中 "
            "{calibration_primary_80_hits}，平均寬度 "
            "{calibration_primary_80_mean_width}，門檻是至少 "
            "{calibration_primary_80_min_hits} 命中且寬度不超過 "
            "{calibration_primary_80_max_mean_width}，所以 "
            "supported_too_wide（校準有效，但區間太寬）。",
            "逐人結果只在備份頁：命中 {calibration_primary_80_hits}、未命中用文字標示，"
            "不只靠顏色；"
            "部署寬度 {calibration_primary_80_deployment_width} 另報，與評估寬度分開。",
            "權重探索是負結果：格子 {weights_grid_oof_mae}、基因演算法 {weights_ga_oof_mae}，"
            "差異 {weights_weighted_vs_detectron_difference}，信賴區間含無值就說沒有證據更好。",
            "全樣本表面有 {weights_grid_surface_points}，星號是 AlphaPose "
            "{weights_full_sample_weight_alphapose}、"
            "Detectron {weights_full_sample_weight_detectron}、OpenPose "
            "{weights_full_sample_weight_openpose}；"
            "這只是描述，不作樣本外評估。",
            "權重估計的校準只作 exploratory，保證弱於名目水準，不能宣稱達標。",
            "共同失效門檻看所有模型同向錯的比例；這次只有 {agreement_common_mode_cases}，這是警告，"
            "不是 abstention 有效的證明，要小心。",
            "個體差異比排名差距更大，所以平均值不能代表每位受試者，也不能代表新受試者。",
            "校準把「能不能用」換成「命中數與平均寬度」，這才是可以檢查、可以事前寫下的承諾。",
        ),
    ),
    (
        "final_results",
        "最終研究成果",
        73,
        "把 transport、checklist 與研究邊界收束成可檢查的條件。",
        (
            "RQ4 transport 整體 not_supported：T1 not_supported，rho {transport_t1_rho}；"
            "T2 not_estimable，coverage {transport_t2_coverage} 低於目標 {transport_t2_target_cover"
            "age}；cross-camera 只換視角，不是 external validation。"
            "transport 的 target labels 沒有進訓練，這是 protocol 的要求。不能外推。",
            "trust checklist：先檢查資料長度、缺失、時間窗、模型選擇、跨模型一致、相機與場域，"
            "再決定是否報告。這是邊界。",
            "限制：{n_participants}、單一資料集，不能外推；沒有外部多模型資料集，"
            "cross-camera 不是 external validation。Health&Gait 只有 AlphaPose、沒有 RGB，"
            "effective sample size 不足，不能測 fusion 或 common-mode；checklist 也還沒有前瞻驗證。"
            "所以不能說這個 checklist 已經可以臨床使用，這是邊界。",
            "實務檢查先看資料長度與缺失，再看時間窗與模型一致性，最後才決定是否報告。",
            "檢查不過就停，不補數字；停下來也是誠實的檢查結果，要留下紀錄供日後查考。",
        ),
    ),
    (
        "conclusion",
        "結論",
        30,
        "帶走核心 lesson。",
        (
            "fusion 不是唯一瓶頸，reliability 不等於 calibration，domain 是最上游的條件。"
            "信任是條件式的：先檢查邊界，再決定是否報告。"
            "下一步是 external test protocol 與前瞻驗證；資料不足時，停止報告比補數字重要。",
            "信任是條件式的：先檢查邊界，再決定是否報告。",
            "資料不足時，停止報告比補數字重要。",
        ),
    ),
    (
        "references",
        "參考文獻",
        3,
        "完整書目與 provenance 留在此頁。",
        ("完整書目與 provenance 見文獻頁。",),
    ),
    (
        "closing",
        "謝謝",
        3,
        "謝謝、Q&A、聯絡方式與邊界提醒。",
        ("謝謝，歡迎問題與討論。",),
    ),
)


_QA_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "sample_size",
        "為什麼只有 {n_participants}？",
        "TOAGA 釋出的參與者比可分析母體多，但只有 {n_participants} 有 Xsens reference，"
        "完整三元組是 {n_complete_case_clips}／{n_clips}。這是可分析母體，不是我們挑掉的結果。"
        "小樣本讓 CI 變寬，所以我們把個體與不確定性一起報。",
        "不能說這 {n_participants}代表所有高齡者。",
    ),
    (
        "cross_camera",
        "cross-camera transport 為何不是 external validation？",
        "它只換相機視角，資料集、reference、protocol 都相同；participant 是 disjoint，"
        "但場域沒有換。整體結果是 not_supported：T1 not_supported，rho {transport_t1_rho}；"
        "T2 not_estimable，coverage {transport_t2_coverage}，"
        "低於目標 {transport_t2_target_coverage}。external validation 需要新的資料集、"
        "新的場域與獨立 reference。",
        "我們只能說在 TOAGA 內，相機視角 transport 未獲支持。",
    ),
    (
        "p2_ranking",
        "P2 為何沒有贏？",
        "P2 的 MAE 是 {p2_mae}，B3 是 {b3_mae}，B5 是 {b5_mae}；"
        "P2 的整體精度值是 {g1_value}，未達整體精度門檻 {g1_threshold}。"
        "P2 對 B3 的差距只有 {head_to_head_p2_vs_b3_mae_difference}，"
        "配對結果是 {head_to_head_p2_vs_b3_wins}、{head_to_head_p2_vs_b3_ties}、"
        "{head_to_head_p2_vs_b3_losses}，CI 也重疊。重點不是誰奪冠，而是 B3、P2、B5 幾乎打平，"
        "個體差異更大。",
        "不能說 B3 顯著較好。",
    ),
    (
        "no_video",
        "為什麼不用真實影片？",
        "這是隱私與研究設計的選擇：真實影片、frames、個別 skeleton 都可能重新識別參與者。"
        "簡報只用 aggregate 圖表與 synthetic pose 示意，足以說明方法與結果。"
        "要看影片才能相信的 claim，我們就不放進主證據。",
        "沒有影片不等於沒有驗證，但影片也不是本研究的展示素材。",
    ),
    (
        "health_gait",
        "Health&Gait 為何不能測 full scheme？",
        "它只釋出 AlphaPose、沒有來源 RGB，所以只能跑單一模型；effective sample size 不足，"
        "無法估計。沒有多模型就沒有 fusion、ESS 或 common-mode，不能回答 RQ4 的 full scheme。"
        "它最多是 single-model portability appendix，不是 L4。",
        "不能把 single-model 結果說成 external transport。",
    ),
    (
        "clinical",
        "這能不能臨床使用？",
        "不行，這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。樣本只有 {n_participants}、"
        "單一資料集，checklist 也還沒有前瞻驗證。臨床使用需要場域驗證、同意與監管審查。",
        "這不是診斷工具；這個結果不支持臨床決策。我們只能說在這個場域、這個族群、"
        "這個 pipeline 下，結果成立。",
    ),
    (
        "common_mode",
        "common-mode 只有 {agreement_common_mode_cases}，還能說什麼？",
        "我們只能說偵測到 {agreement_common_mode_cases} common-mode failure，"
        "failure rate 不可估計。這是警告訊號，不是 abstention 有效的證明。"
        "下一步要更大的樣本與更多失效案例。",
        "不能說我們解決了 common-mode。",
    ),
    (
        "coverage",
        "coverage 只有 {coverage_primary}，夠嗎？",
        "不夠；目標是 {coverage_target}，"
        "實際 retained 是 {coverage_actual}（{coverage_retained}），"
        "primary 是 {coverage_primary}（{coverage_primary_clips}）。"
        "{coverage_excluded_participants}受試者被排除，所以選擇性輸出門檻與敏感度項目是 "
        "not_estimable，"
        "不能把 primary MAE 當成完整覆蓋。這是 negative result，也是報告的邊界。",
        "低 coverage 下的 MAE 不能外推成高 coverage 的表現。",
    ),
    (
        "g4_ci",
        "可靠度排序門檻的 CI 跨過門檻，算通過嗎？",
        "點估計是 {reliability_overall_rho}，可靠度排序門檻是 "
        "{reliability_g4_threshold}，gate 狀態是 pass，"
        "但 95% CI 是 {reliability_overall_ci_low}–{reliability_overall_ci_high}，跨過門檻。"
        "所以我們說 weak evidence，不說 calibration 或強證據。可靠度能排序誤差，但不保證校準。",
        "不能把點估計通過說成確定通過。",
    ),
    (
        "should_downgrade",
        "Should 面板降級會怎樣？",
        "canonical layout 需要 Should 面板；缺 panel 時 canonical builder 會 fail closed，"
        "不能產生看起來完整的 deck。降級時要刪掉該 panel，或在該主題標 exploratory "
        "並在 limitation 說明；不能把 exploratory 數字當 canonical。這是研究誠信的紅線。",
        "降級不是刪掉證據，而是把 claim 縮到資料支持的範圍。",
    ),
    (
        "reproducibility",
        "數字要怎麼重跑？",
        "每個 canonical run 都有 manifest：git commit、config hash、input SHA256、uv.lock SHA256、"
        "run_id 與 output hash。重跑指令在 README 的 Reproduce 區段，"
        "deck_numbers.json 是唯一數字來源。clean checkout 加上相同 config，才能重現相同數字。",
        "口頭數字或手改結果都不算 canonical。",
    ),
    (
        "privacy",
        "參與者隱私怎麼保護？",
        "participant ID 是 pseudonymous，身份映射在 repo 外；raw video、frames、"
        "pose dumps 都不進版控。簡報只用 aggregate 與 synthetic 素材，沒有可識別影像。"
        "派生資料也當成敏感資料處理。",
        "不能把 participant data 貼進 prompt、issue 或 commit。",
    ),
    (
        "calibration_decision",
        "校準判定 supported_too_wide，算通過嗎？",
        "低目標命中 {calibration_primary_80_hits}、寬度 {calibration_primary_80_mean_width}，"
        "門檻要求至少 {calibration_primary_80_min_hits} 命中且寬度不超過上限，所以判定為 "
        "supported_too_wide（校準有效，但區間太寬）。不能說可部署。",
        "寬度超過門檻時不能宣稱可部署，只能說校準形式成立。",
    ),
    (
        "weights_negative",
        "權重探索沒贏，為什麼還要做？",
        "格子 {weights_grid_oof_mae}、基因演算法 {weights_ga_oof_mae}，"
        "與未加權的差異 {weights_weighted_vs_detectron_difference}，信賴區間含無值，所以"
        "沒有證據說加權更好。全樣本表面 {weights_grid_surface_points} 只是描述。",
        "負結果也照報：權重探索只作 exploratory secondary，不升為主要結果。",
    ),
    (
        "weights_budget",
        "預算對齊的基因演算法和格子搜尋比，差多少？",
        "預算對齊的樣本外誤差是 {weights_budget_aligned_oof_mae}，基因演算法是 "
        "{weights_ga_oof_mae}，差異 {weights_grid_vs_budget_difference}。"
        "差異小於事先定的優勢門檻，所以沒有證據說哪個更好。",
        "預算調整是設計細節，不改變負結果；仍然只作 exploratory secondary。",
    ),
    (
        "calibration_sensitivity",
        "靈敏度分析的命中和主要分析相同嗎？",
        "主要分析 {calibration_primary_n_clips} 命中 {calibration_primary_80_hits}；"
        "靈敏度分析 {calibration_sensitivity_n_clips} 命中 "
        "{calibration_sensitivity_80_hits}。分開報告，不混合。",
        "靈敏度結果只作備份檢查，不取代主要分析的判定。",
    ),
    (
        "calibration_risk",
        "依風險分組的結果，能當決策規則嗎？",
        "低風險組覆蓋 {calibration_risk_low_80_coverage}、高風險組覆蓋 "
        "{calibration_risk_high_80_coverage}。這是描述性的分組結果，不是驗證過的規則。",
        "不能把風險分組當成臨床決策規則；這不是診斷工具。",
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
        )
        for key, title, seconds, purpose, lines in _SECTION_SPECS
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
    if sum(section.seconds for section in sections) != SCRIPT_SECONDS:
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
    for key, _title, _seconds, _purpose, lines in _SECTION_SPECS:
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
    for _key, _title, _seconds, _purpose, lines in _SECTION_SPECS:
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
        for section in script.sections
        if estimate_seconds(section.text, cpm=script.speaking_rate_cpm) > section.seconds
    ]
    estimated = script.estimated_seconds
    timing_ok = (
        not too_long
        and script.total_seconds == SCRIPT_SECONDS
        and SCRIPT_SECONDS <= estimated <= MAX_REHEARSAL_SECONDS
    )
    timing_detail = f"estimated {estimated}s within {SCRIPT_SECONDS}–{MAX_REHEARSAL_SECONDS}s"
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
    """Validate a recorded rehearsal against 9:30–10:00."""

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
        "# 9 分 30 秒口頭報告講稿與 Q&A（570 秒）",
        "",
        f"- 總預算：{SCRIPT_SECONDS} 秒（{_mmss(SCRIPT_SECONDS)}）＋ "
        f"{script.buffer_seconds} 秒緩衝。",
        f"- 語速模型：每分鐘 {script.speaking_rate_cpm} 單位；CJK 字元計 1、"
        f"Latin／數值 token 計 2。本文 {script.character_count} 個 CJK 字元，"
        f"工具估計 {script.estimated_seconds} 秒。",
        f"- 來源：`results/deck_numbers.json`，run_id `{script.report_run_id}`，"
        f"sha256 `{script.report_sha256}`。",
        "- 所有數字由 `deck_numbers.json` 以 placeholder 帶入；講稿不引入新數字。",
        f"- 排練狀態：{_rehearsal_line(rehearsal)}",
        "",
        "## 時間分配",
        "",
        "| 區段 | 秒數 | 目的 |",
        "|---|---:|---|",
    ]
    for index, section in enumerate(script.sections, start=1):
        lines.append(f"| {index}. {section.title} | {section.seconds} | {section.purpose} |")
    lines.extend(
        [
            "",
            f"合計 {script.total_seconds} 秒；另留 {script.buffer_seconds} 秒緩衝。",
            "",
            "## 逐段講稿",
            "",
        ]
    )
    for index, section in enumerate(script.sections, start=1):
        lines.extend(
            [
                f"### {index}. {section.title}（{section.seconds} 秒）",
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
            "2. 至少排練三次並計時；最後一次錄音或錄影，檢查語速、停頓與轉場。",
            f"3. 目標 {MIN_REHEARSAL_SECONDS}–{MAX_REHEARSAL_SECONDS} 秒"
            f"（{_mmss(MIN_REHEARSAL_SECONDS)}–{_mmss(MAX_REHEARSAL_SECONDS)}）；"
            f"超過 {_mmss(MAX_REHEARSAL_SECONDS)} 時先砍動機與方法的細節，不砍成果區段的證據。",
            "4. 10 分鐘版本只加解釋與停頓，不新增主題或數字。",
            "5. 實測後以 `uv run python scripts/build_speaker_script.py "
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
