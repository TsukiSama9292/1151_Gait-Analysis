"""Unified ``gait`` command dispatcher.

Every research operation is reachable as ``uv run gait <command> ...``
(or equivalently ``uv run python -m gait_analysis <command> ...``) and
forwards its remaining arguments to the owning command module's ``main``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandInfo:
    """One entry in the authoritative command inventory."""

    module: str
    description: str
    entrypoint: str = "main"


COMMANDS: dict[str, CommandInfo] = {
    "fetch": CommandInfo(
        "gait_analysis.cli.fetch_health_and_gait",
        "下載 Health&Gait 公開資料集封存檔並驗證總體檢核",
    ),
    "preprocess": CommandInfo(
        "gait_analysis.cli.preprocess",
        "將單一姿態 CSV 攝取並前處理為步態訊號",
    ),
    "parity": CommandInfo(
        "gait_analysis.cli.pipeline_parity",
        "執行姿態到步頻管線並與凍結參照進行一致性對帳",
    ),
    "reliability": CommandInfo(
        "gait_analysis.cli.reliability",
        "訓練與評估可靠性模型（預測步頻誤差）",
    ),
    "fusion": CommandInfo(
        "gait_analysis.cli.fusion",
        "融合各模型步頻預測並產出覆蓋選擇",
    ),
    "internal": CommandInfo(
        "gait_analysis.cli.internal",
        "執行內部基準、檢定門檻與配對檢定",
    ),
    "calibration": CommandInfo(
        "gait_analysis.cli.calibration",
        "執行參與者層級共形校準（步頻信賴區間）",
    ),
    "weights": CommandInfo(
        "gait_analysis.cli.weights",
        "探索固定模型權重並以巢狀留一參與者驗證",
    ),
    "agreement": CommandInfo(
        "gait_analysis.cli.agreement",
        "分析跨模型一致性與共同失效",
    ),
    "transport": CommandInfo(
        "gait_analysis.cli.transport",
        "執行跨相機視角運輸實驗",
    ),
    "camera-stratified": CommandInfo(
        "gait_analysis.cli.camera_stratified",
        "依相機與行走方向分層的精度分析",
    ),
    "stress": CommandInfo(
        "gait_analysis.cli.stress_pose",
        "執行姿態層級壓力測試（抖動、缺失、時間窗擾動）",
    ),
    "window-sweep": CommandInfo(
        "gait_analysis.cli.window_sweep",
        "固定時長時間窗與位置掃描",
    ),
    "external-transport": CommandInfo(
        "gait_analysis.cli.external_transport",
        "以外部資料集適配介面執行運輸評估",
    ),
    "health-gait": CommandInfo(
        "gait_analysis.cli.health_gait_appendix",
        "Health&Gait 單模型可攜帶性檢查附錄",
    ),
    "health-gait-plan": CommandInfo(
        "gait_analysis.cli.health_gait_plan",
        "看到光流結果之前，固定 Health&Gait 的排除名單與分組",
    ),
    "health-gait-flow": CommandInfo(
        "gait_analysis.cli.health_gait_flow",
        "用 Health&Gait 的光流圖量步頻；沒看過的人只測一次",
    ),
    "publish-results": CommandInfo(
        "gait_analysis.cli.publish_results",
        "移除參與者與逐段資料，產生可以公開的彙總結果",
    ),
    "compare-frame-sizes": CommandInfo(
        "gait_analysis.cli.compare_frame_sizes",
        "檢查把影格縮小有沒有改變步頻",
    ),
    "clinical-trends": CommandInfo(
        "gait_analysis.cli.clinical_trends",
        "看步頻特徵和臨床量表有沒有同方向的趨勢（探索）",
    ),
    "repair-labels": CommandInfo(
        "gait_analysis.cli.repair_labels",
        "用光流修正骨架的左右腳標反，比較修正前後的步頻誤差",
    ),
    "compare-anomaly-networks": CommandInfo(
        "gait_analysis.cli.compare_anomaly_networks",
        "比較脈衝網路、一般網路與簡單門檻抓骨架步頻異常的能力",
    ),
    "align-clips": CommandInfo(
        "gait_analysis.cli.align_clips",
        "找出資料集每趟走路在原始影片中的起點",
    ),
    "compare-models": CommandInfo(
        "gait_analysis.cli.compare_models",
        "比較新舊姿態模型在相同走路、相同區間的步頻誤差",
    ),
    "pose-cadence": CommandInfo(
        "gait_analysis.cli.pose_cadence",
        "用影片姿態檔算步頻，演算法與期末報告相同",
    ),
    "video-poses": CommandInfo(
        "gait_analysis.cli.video_poses",
        "用 RTMPose 找出影片每格所有人的關節點",
    ),
    "degrade": CommandInfo(
        "gait_analysis.cli.degrade",
        "把來源影片變成有雜訊、太暗或動態模糊的版本（參數固定）",
    ),
    "flow-clips": CommandInfo(
        "gait_analysis.cli.flow_clips",
        "對已對上影片的每趟走路算光流步頻，每種參數組合各一筆",
    ),
    "flow-validate": CommandInfo(
        "gait_analysis.cli.flow_validate",
        "依事先寫下的規則選光流方法，並判定成功標準 S1",
    ),
    "choose-restoration": CommandInfo(
        "gait_analysis.cli.choose_restoration",
        "用公開影片替每種劣化選一種傳統修復方法",
    ),
    "train-restoration": CommandInfo(
        "gait_analysis.cli.train_restoration",
        "用公開影片訓練自有的影片修復網路",
    ),
    "evaluate-restoration": CommandInfo(
        "gait_analysis.cli.evaluate_restoration",
        "在沒訓練過的公開影片上比較修復網路",
    ),
    "choose-motion-weight": CommandInfo(
        "gait_analysis.cli.choose_motion_weight",
        "由小規模試跑的評估結果選定動作目標的權重",
    ),
    "choose-training-steps": CommandInfo(
        "gait_analysis.cli.choose_training_steps",
        "比較兩種步數的試跑網路，選定正式訓練的步數",
    ),
    "treated-clips": CommandInfo(
        "gait_analysis.cli.treated_clips",
        "對走路影片套用一種劣化，交給所有姿態模型與選定的光流",
    ),
    "cross-check": CommandInfo(
        "gait_analysis.cli.cross_check",
        "比較光流與第二個骨架能不能抓到嚴重算錯的步頻",
    ),
    "compare-restorations": CommandInfo(
        "gait_analysis.cli.compare_restorations",
        "比較修復前後的步頻誤差與影像品質",
    ),
    "degradation-gate": CommandInfo(
        "gait_analysis.cli.degradation_gate",
        "判定劣化是否影響步頻（規格 D3）",
    ),
    "flow-cadence": CommandInfo(
        "gait_analysis.cli.flow_cadence",
        "由來源影片的腿部光流量測步頻（不使用關節點）",
    ),
    "report": CommandInfo(
        "gait_analysis.cli.report_data",
        "彙整研究結果產物為型別化報告數字",
    ),
    "visuals": CommandInfo(
        "gait_analysis.cli.visuals",
        "由報告數字生成圖表與視覺登記",
    ),
    "speaker-script": CommandInfo(
        "gait_analysis.cli.speaker_script",
        "生成逐頁講稿、時間紀錄與問答文件",
    ),
    "deck": CommandInfo(
        "gait_analysis.cli.deck",
        "組裝 22 頁、20 分鐘期末簡報並產出品質稽核工作清單",
    ),
    "paper": CommandInfo(
        "gait_analysis.cli.paper",
        "由 canonical 報告與視覺資料生成五頁中文論文",
    ),
    "research-figures": CommandInfo(
        "gait_analysis.cli.research_figures",
        "產生影片修復研究的論文與簡報圖",
    ),
    "research-paper": CommandInfo(
        "gait_analysis.cli.research_paper",
        "由稿件、結果檔與書目檔產生影片修復研究的中文論文",
    ),
    "canonical": CommandInfo(
        "gait_analysis.cli.orchestrate",
        "依依賴順序執行完整 canonical 主鏈（含簡報與論文）",
    ),
    "all": CommandInfo(
        "gait_analysis.cli.orchestrate",
        "執行 canonical 主鏈加全部輔助分析",
        entrypoint="main_all",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser describing every command."""
    lines = [
        "可用操作：",
        *(f"  {name:<20} {info.description}" for name, info in COMMANDS.items()),
        "",
        "用法：gait <操作> [參數...]；已收編的操作可用 gait <操作> --help 查看參數。",
    ]
    return argparse.ArgumentParser(
        prog="gait",
        description="步態分析研究管線的統一操作入口。",
        epilog="\n".join(lines),
        formatter_class=argparse.RawTextHelpFormatter,
    )


def main(argv: list[str] | None = None) -> int:
    """Dispatch to the requested command module."""
    resolved = list(sys.argv[1:] if argv is None else argv)
    if not resolved:
        build_parser().print_help()
        return 2
    if resolved[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    name = resolved[0]
    info = COMMANDS.get(name)
    if info is None:
        print(f"gait: 未知操作「{name}」", file=sys.stderr)
        build_parser().print_help(sys.stderr)
        return 2
    if importlib.util.find_spec(info.module) is None:
        print(f"gait: 操作「{name}」尚未收編完成", file=sys.stderr)
        return 2
    module = importlib.import_module(info.module)
    return int(getattr(module, info.entrypoint)(resolved[1:]))
