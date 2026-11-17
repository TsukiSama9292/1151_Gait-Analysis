"""Final pilot numbers + figures used by the deck.

Usage:
    python final_figs.py --root /path/to/toaga
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import spearmanr, pearsonr

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument(
    "--root",
    type=Path,
    default=Path(os.environ.get("TOAGA_ROOT", "data/toaga")),
)
_args, _ = _ap.parse_known_args()

ROOT = _args.root
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PAPER = "#F6F4EF"; INK = "#16181D"; MUTED = "#8A8578"; RULE = "#D9D4C8"
TEAL = "#0E5C57"; ORANGE = "#C05621"; GOLD = "#A8892F"

plt.rcParams.update({
    "font.family": "Noto Sans CJK TC", "font.size": 11,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": RULE, "axes.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 220,
})

seq = pd.read_csv(RES / "sequence_features.csv")
subj = pd.read_csv(RES / "subject_features.csv")
xs = pd.read_csv(RES / "subject_xsens.csv").drop_duplicates("subject")
cm = pd.read_csv(RES / "cross_model.csv")
clin = pd.read_csv(RES / "subject_clinical.csv")

MODELS = ["Alphapose", "OpenPose", "Detectron"]
LABEL = {"Alphapose": "AlphaPose", "OpenPose": "OpenPose", "Detectron": "Detectron"}
COLOR = {"Alphapose": TEAL, "OpenPose": ORANGE, "Detectron": GOLD}

# ---------------------------------------------------------------- stats for the deck
piv = seq.pivot_table(index=["subject", "camera", "direction", "trial"], columns="model", values="cadence").dropna()
piv["range"] = piv[MODELS].max(axis=1) - piv[MODELS].min(axis=1)
piv["sd"] = piv[MODELS].std(axis=1)

# OpenPose confidence vs deviation from consensus
consensus = (piv.Alphapose + piv.Detectron) / 2
dev = (piv.OpenPose - consensus).abs()
opc = seq[seq.model == "OpenPose"].groupby(["subject", "camera", "direction", "trial"]).ankle_conf_mean.mean()
dev = dev.to_frame("dev").join(opc.rename("conf")).dropna()
rho_dev, p_dev = spearmanr(dev.conf, dev.dev)

xs_map = xs.set_index("subject").xs_cadence
perf = {}
for m in MODELS:
    d = subj[subj.model == m].set_index("subject").cadence
    d = d[d.index.isin(xs_map.index)]
    r, pr = pearsonr(d, xs_map.loc[d.index])
    rho, prho = spearmanr(d, xs_map.loc[d.index])
    perf[m] = {"pearson_r": float(r), "spearman_rho": float(rho),
               "mae": float(np.mean(np.abs(d - xs_map.loc[d.index]))),
               "n": int(len(d))}

# subject-level agreement between the three estimators
wide = subj.pivot(index="subject", columns="model", values="cadence")
ranges = (wide.max(axis=1) - wide.min(axis=1))
openpose_off = (wide.OpenPose - (wide.Alphapose + wide.Detectron) / 2).abs()

clinical = {}
for m in MODELS:
    d = clin[clin.model == m]
    clinical[m] = {}
    for v in ["BBS", "POMA-Balance", "TUG (s)"]:
        clinical[m][v] = float(spearmanr(d.cadence, d[v])[0])

numbers = {
    "n_subjects": 14, "n_files": 394, "n_usable": int(len(seq)),
    "n_xsens": int(xs.subject.nunique()),
    "files_by_model": seq.groupby("model").size().to_dict(),
    "excluded": int(394 - len(seq)),
    "missing_rconf_files": 83,
    "cadence_mean": subj.groupby("model").cadence.mean().round(1).to_dict(),
    "cadence_sd": subj.groupby("model").cadence.std().round(1).to_dict(),
    "cadence_max": seq.groupby("model").cadence.max().round(1).to_dict(),
    "conf_mean": subj.groupby("model").conf.mean().round(2).to_dict(),
    "cross_model_sd_mean": float(piv.sd.mean()),
    "cross_model_range_mean": float(piv.range.mean()),
    "cross_model_range_mean_subject": float(ranges.mean()),
    "cross_model_range_max_clip": float(piv.range.max()),
    "cross_model_range_max_subject": float(ranges.max()),
    "cross_model_range_max": float(ranges.max()),
    "op_outlier_140": int((seq[seq.model == "OpenPose"].cadence > 140).sum()),
    "op_outlier_160": int((seq[seq.model == "OpenPose"].cadence > 160).sum()),
    "op_n": int((seq.model == "OpenPose").sum()),
    "op_conf_vs_dev": {"rho": float(rho_dev), "p": float(p_dev), "n": int(len(dev))},
    "xsens_agreement": perf,
    "clinical_rho": clinical,
    "op_off_gt10_subjects": int((openpose_off > 10).sum()),
}
(RES / "deck_numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2))
print(json.dumps(numbers, ensure_ascii=False, indent=2))

# ---------------------------------------------------------------- fig1 confidence scale
fig, ax = plt.subplots(figsize=(7.2, 3.4))
rng = np.random.default_rng(3)
for i, m in enumerate(MODELS):
    v = subj.loc[subj.model == m, "conf"].to_numpy()
    ax.scatter(np.full(len(v), i) + rng.uniform(-0.10, 0.10, len(v)), v,
               s=26, color=COLOR[m], alpha=0.75, edgecolor="none", zorder=3)
    ax.plot([i - 0.26, i + 0.26], [v.mean()] * 2, color=INK, lw=1.4, zorder=4)
    ax.annotate(f"{v.mean():.2f}", (i, v.mean()), xytext=(0, 10),
                textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(range(3), [LABEL[m] for m in MODELS])
ax.set_ylabel("每段平均踝關節信心度")
ax.set_ylim(0.1, 0.95)
ax.axhline(0.3, color=ORANGE, lw=1, ls=(0, (3, 3)), alpha=0.8)
ax.annotate("常見門檻 0.30", (2.42, 0.305), ha="right", va="bottom", fontsize=9, color=ORANGE)
ax.set_title("三個模型的分數尺度不同，不能直接加權", loc="left", fontsize=12.5,
             fontweight="bold", pad=12)
fig.savefig(FIG / "fig1_confidence_scale.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---------------------------------------------------------------- fig2 cadence per subject
wide2 = subj.pivot(index="subject", columns="model", values="cadence")
wide2["off"] = (wide2.OpenPose - (wide2.Alphapose + wide2.Detectron) / 2).abs()
order = wide2.sort_values("off", ascending=True).index.tolist()
pos = {s: i for i, s in enumerate(order)}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for s in order:
    vals = [wide2.loc[s, m] for m in MODELS]
    ax.plot([min(vals), max(vals)], [pos[s], pos[s]], color=RULE, lw=2.4,
            zorder=1, solid_capstyle="round")
for m in MODELS:
    ax.scatter(wide2[m], [pos[s] for s in wide2.index], s=46, color=COLOR[m],
               label=LABEL[m], zorder=3, edgecolor=PAPER, linewidth=0.8)
ax.set_yticks([pos[s] for s in order], [f"OAW{s:02d}" for s in order])
ax.set_xlabel("Cadence（步／分鐘，受試者中位數）")
ax.xaxis.set_major_locator(plt.MultipleLocator(10))
ax.grid(axis="x", color=RULE, lw=0.6, alpha=0.6)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
          fontsize=10, handletextpad=0.4, columnspacing=1.6)
ax.set_title("OpenPose 在 4 位受試者上偏離另兩個模型超過 10 步／分", loc="left",
             fontsize=12.5, fontweight="bold", pad=34)
fig.savefig(FIG / "fig2_cadence_models.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---------------------------------------------------------------- fig3 pose vs Xsens
fig, ax = plt.subplots(figsize=(6.4, 5.2))
lo, hi = 75, 125
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.annotate("y = x", (hi - 1, hi - 1), xytext=(-4, 6), textcoords="offset points",
            ha="right", fontsize=9, color=MUTED)
for m in MODELS:
    d = subj[subj.model == m].set_index("subject").cadence
    d = d[d.index.isin(xs_map.index)]
    ax.scatter(xs_map.loc[d.index], d, s=52, color=COLOR[m], label=LABEL[m],
               zorder=3, edgecolor=PAPER, linewidth=0.9)
p = numbers["xsens_agreement"]
ax.annotate(f"AlphaPose   r = {p['Alphapose']['pearson_r']:.3f}   MAE = {p['Alphapose']['mae']:.1f}\n"
            f"Detectron   r = {p['Detectron']['pearson_r']:.3f}   MAE = {p['Detectron']['mae']:.1f}\n"
            f"OpenPose    r = {p['OpenPose']['pearson_r']:.3f}   MAE = {p['OpenPose']['mae']:.1f}",
            xy=(0.03, 0.97), xycoords="axes fraction", va="top", ha="left",
            fontsize=10.5, linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.5", fc=PAPER, ec=RULE, lw=0.8))
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Xsens cadence（步／分鐘）")
ax.set_ylabel("影像估計 cadence（步／分鐘）")
ax.grid(color=RULE, lw=0.6, alpha=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.set_title("對照 Xsens：兩個模型貼近對角線，OpenPose 幾乎失去鑑別力", loc="left",
             fontsize=12.5, fontweight="bold", pad=12)
fig.savefig(FIG / "fig3_pose_vs_xsens.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---------------------------------------------------------------- fig4 confidence vs deviation
fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.scatter(dev.conf, dev.dev, s=40, color=ORANGE, alpha=0.75, edgecolor="none", zorder=3)
k, b = np.polyfit(dev.conf, dev.dev, 1)
xs_line = np.linspace(dev.conf.min(), dev.conf.max(), 50)
ax.plot(xs_line, k * xs_line + b, color=TEAL, lw=1.6, zorder=2)
ax.set_xlabel("OpenPose 該段的平均踝關節信心度")
ax.set_ylabel("與另兩個模型共識的差距（步／分）")
ax.annotate(f"Spearman ρ = {rho_dev:.2f}\np = {p_dev:.2f}, n = {len(dev)}",
            xy=(0.03, 0.95), xycoords="axes fraction", va="top", ha="left",
            fontsize=11, linespacing=1.6,
            bbox=dict(boxstyle="round,pad=0.45", fc=PAPER, ec=RULE, lw=0.8))
ax.set_title("OpenPose 的信心度與它的偏差無關：自信，但未必正確", loc="left",
             fontsize=12.5, fontweight="bold", pad=12)
fig.savefig(FIG / "fig4_confidence_vs_error.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---------------------------------------------------------------- fig5 signal
df = pd.read_csv(ROOT / "pose/Pose Tracking/OpenPose/01/OAW01-OpenPose-top-front-1.csv")
t = df.time.to_numpy(float)
g = np.arange(t[0], t[-1], 1 / 30)
fig, ax = plt.subplots(figsize=(7.4, 3.2))
b, a = butter(2, [0.5 / 15, 4 / 15], btype="band")
for side, col in [("L", TEAL), ("R", GOLD)]:
    yy = np.interp(g, t, df[f"{side}Ankle_y"].to_numpy(float))
    yb = filtfilt(b, a, yy)
    yb = (yb - yb.mean()) / yb.std()
    pk, _ = find_peaks(yb, distance=15, prominence=0.30)
    ax.plot(g, yb, color=col, lw=1.4, label=f"{side} 踝（帶通）")
    ax.scatter(g[pk], yb[pk], s=34, color=col, edgecolor=PAPER, linewidth=0.7, zorder=4)
ax.axhline(0, color=RULE, lw=0.8)
ax.set_xlabel("時間（秒）")
ax.set_ylabel("標準化垂直位移")
ax.set_title("步態事件偵測：帶通後的踝關節訊號與偵測到的峰值", loc="left",
             fontsize=12.5, fontweight="bold", pad=12)
ax.legend(loc="lower left", frameon=False, fontsize=9.5, ncol=2)
fig.savefig(FIG / "fig5_signal.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

print("figures written")
