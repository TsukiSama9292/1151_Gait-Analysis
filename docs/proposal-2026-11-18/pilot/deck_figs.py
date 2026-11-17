"""Deck figures (no baked-in titles; the slide carries the title).

Reads the outputs of ``analyze.py`` and ``extra_analysis.py`` plus one raw
OpenPose sequence for the preprocessing panel.

Usage:
    python deck_figs.py --root /path/to/toaga
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument(
    "--root",
    type=Path,
    default=Path(os.environ.get("TOAGA_ROOT", "data/toaga")),
)
_ap.add_argument("--out", type=Path, default=None)
_args, _ = _ap.parse_known_args()

ROOT = _args.root
RES = ROOT / "results"
FIG = _args.out or (ROOT / "figures" / "deck")
FIG.mkdir(parents=True, exist_ok=True)

PAPER = "#F6F4EF"
INK = "#16181D"
MUTED = "#57524A"
RULE = "#CFC9BB"
TEAL = "#0B4F4A"
ORANGE = "#9C3D12"
GOLD = "#6E5612"

plt.rcParams.update({
    "font.family": "Noto Sans CJK TC",
    "font.size": 12,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

MODELS = ["Alphapose", "OpenPose", "Detectron"]
LABEL = {"Alphapose": "AlphaPose", "OpenPose": "OpenPose", "Detectron": "Detectron"}
COLOR = {"Alphapose": TEAL, "OpenPose": ORANGE, "Detectron": GOLD}

seq = pd.read_csv(RES / "sequence_features.csv")
subj = pd.read_csv(RES / "subject_features.csv")
xs = pd.read_csv(RES / "subject_xsens.csv").drop_duplicates("subject")
xs_map = xs.set_index("subject").xs_cadence

# ---------------------------------------------------------------- fig1 confidence scale
fig, ax = plt.subplots(figsize=(7.0, 3.3))
rng = np.random.default_rng(3)
for i, m in enumerate(MODELS):
    v = subj.loc[subj.model == m, "conf"].to_numpy()
    ax.scatter(np.full(len(v), i) + rng.uniform(-0.10, 0.10, len(v)), v,
               s=34, color=COLOR[m], alpha=0.75, edgecolor="none", zorder=3)
    ax.plot([i - 0.26, i + 0.26], [v.mean()] * 2, color=INK, lw=1.5, zorder=4)
    ax.annotate(f"{v.mean():.2f}", (i, v.mean()), xytext=(0, 11),
                textcoords="offset points", ha="center", fontsize=12,
                fontweight="bold")
ax.set_xticks(range(3), [LABEL[m] for m in MODELS], fontsize=12)
ax.set_ylabel("每段平均踝關節信心度", fontsize=12)
ax.set_ylim(0.1, 0.95)
ax.axhline(0.3, color=ORANGE, lw=1.1, ls=(0, (3, 3)), alpha=0.85)
ax.annotate("常見門檻 0.30", (2.42, 0.305), ha="right", va="bottom",
            fontsize=10.5, color=ORANGE)
fig.savefig(FIG / "fig1_confidence_scale.png", bbox_inches="tight", pad_inches=0.10)
plt.close(fig)

# ---------------------------------------------------------------- fig2 cadence per subject
wide2 = subj.pivot(index="subject", columns="model", values="cadence")
wide2["off"] = (wide2.OpenPose - (wide2.Alphapose + wide2.Detectron) / 2).abs()
order = wide2.sort_values("off", ascending=True).index.tolist()
pos = {s: i for i, s in enumerate(order)}
fig, ax = plt.subplots(figsize=(7.0, 4.7))
for s in order:
    vals = [wide2.loc[s, m] for m in MODELS]
    ax.plot([min(vals), max(vals)], [pos[s], pos[s]], color=RULE, lw=2.6,
            zorder=1, solid_capstyle="round")
for m in MODELS:
    ax.scatter(wide2[m], [pos[s] for s in wide2.index], s=54, color=COLOR[m],
               label=LABEL[m], zorder=3, edgecolor=PAPER, linewidth=0.9)
ax.set_yticks([pos[s] for s in order], [f"OAW{s:02d}" for s in order], fontsize=11)
ax.set_xlabel("Cadence（步／分鐘，受試者中位數）", fontsize=12)
ax.xaxis.set_major_locator(plt.MultipleLocator(10))
ax.grid(axis="x", color=RULE, lw=0.7, alpha=0.6)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
          fontsize=11, handletextpad=0.4, columnspacing=1.6)
fig.savefig(FIG / "fig2_cadence_models.png", bbox_inches="tight", pad_inches=0.10)
plt.close(fig)

# ---------------------------------------------------------------- fig3 pose vs Xsens
fig, ax = plt.subplots(figsize=(6.6, 5.1))
lo, hi = 75, 125
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.1, ls=(0, (3, 3)), zorder=1)
ax.annotate("y = x", (hi - 1, hi - 1), xytext=(-4, 7), textcoords="offset points",
            ha="right", fontsize=10, color=MUTED)
for m in MODELS:
    d = subj[subj.model == m].set_index("subject").cadence
    d = d[d.index.isin(xs_map.index)]
    ax.scatter(xs_map.loc[d.index], d, s=64, color=COLOR[m], label=LABEL[m],
               zorder=3, edgecolor=PAPER, linewidth=1.0)
p = {}
for m in MODELS:
    d = subj[subj.model == m].set_index("subject").cadence
    d = d[d.index.isin(xs_map.index)]
    p[m] = np.mean(np.abs(d - xs_map.loc[d.index]))
ax.annotate("AlphaPose   r = .988   MAE = 1.9\n"
            "Detectron   r = .995   MAE = 0.9\n"
            "OpenPose    r = .312   MAE = 11.0",
            xy=(0.03, 0.97), xycoords="axes fraction", va="top", ha="left",
            fontsize=11.5, linespacing=1.75, family="Noto Sans CJK TC",
            bbox=dict(boxstyle="round,pad=0.5", fc=PAPER, ec=RULE, lw=0.9))
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Xsens cadence（步／分鐘）", fontsize=12)
ax.set_ylabel("影像估計 cadence（步／分鐘）", fontsize=12)
ax.grid(color=RULE, lw=0.7, alpha=0.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=11)
fig.savefig(FIG / "fig3_pose_vs_xsens.png", bbox_inches="tight", pad_inches=0.10)
plt.close(fig)

# ---------------------------------------------------------------- fig4 confidence vs deviation
piv = seq.pivot_table(index=["subject", "camera", "direction", "trial"],
                      columns="model", values="cadence").dropna()
consensus = (piv.Alphapose + piv.Detectron) / 2
dev = (piv.OpenPose - consensus).abs()
opc = (seq[seq.model == "OpenPose"]
       .groupby(["subject", "camera", "direction", "trial"]).ankle_conf_mean.mean())
dev = dev.to_frame("dev").join(opc.rename("conf")).dropna()
fig, ax = plt.subplots(figsize=(7.0, 3.9))
ax.scatter(dev.conf, dev.dev, s=48, color=ORANGE, alpha=0.72, edgecolor="none", zorder=3)
k, b = np.polyfit(dev.conf, dev.dev, 1)
xx = np.linspace(dev.conf.min(), dev.conf.max(), 50)
ax.plot(xx, k * xx + b, color=TEAL, lw=1.8, zorder=2)
ax.set_xlabel("OpenPose 該段的平均踝關節信心度", fontsize=12)
ax.set_ylabel("與另兩個模型共識的差距（步／分）", fontsize=12)
ax.annotate("Spearman ρ = 0.07\np = 0.45, n = 116",
            xy=(0.03, 0.95), xycoords="axes fraction", va="top", ha="left",
            fontsize=12, linespacing=1.65,
            bbox=dict(boxstyle="round,pad=0.45", fc=PAPER, ec=RULE, lw=0.9))
fig.savefig(FIG / "fig4_confidence_vs_error.png", bbox_inches="tight", pad_inches=0.10)
plt.close(fig)

# ---------------------------------------------------------------- fig5 preprocessing
df = pd.read_csv(ROOT / "pose/Pose Tracking/OpenPose/01/OAW01-OpenPose-top-front-1.csv")
t = df.time.to_numpy(float)
g = np.arange(t[0], t[-1], 1 / 30)
y = np.interp(g, t, df["RAnkle_y"].to_numpy(float))
b_lo, a_lo = butter(2, 0.35 / 15)
trend = filtfilt(b_lo, a_lo, y)
b, a = butter(2, [0.5 / 15, 4 / 15], btype="band")
yb = filtfilt(b, a, y)
yb = (yb - yb.mean()) / yb.std()
pk, _ = find_peaks(yb, distance=15, prominence=0.30)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 5.1), sharex=True,
                               gridspec_kw={"height_ratios": [1.05, 1]})
ax1.plot(g, y, color=MUTED, lw=1.2, label="原始踝關節 y")
ax1.plot(g, trend, color=ORANGE, lw=1.5, ls=(0, (5, 3)), label="低頻趨勢 (<0.35 Hz)")
ax1.set_ylabel("像素 y", fontsize=12)
ax1.legend(loc="upper left", frameon=False, fontsize=10.5)
ax1.annotate("走近鏡頭 → 像素振幅變大", xy=(8.7, 1000), xytext=(4.4, 930),
             fontsize=10.5, color=MUTED,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
ax2.plot(g, yb, color=TEAL, lw=1.7, label="0.5–4 Hz 帶通")
ax2.scatter(g[pk], yb[pk], s=42, color=ORANGE, zorder=4,
            label=f"偵測峰值（{len(pk)}）")
ax2.axhline(0, color=RULE, lw=0.8)
ax2.set_ylabel("標準化振幅", fontsize=12)
ax2.set_xlabel("時間（秒）", fontsize=12)
ax2.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=2)
ax2.annotate("振幅變大，但事件間隔仍可追蹤", xy=(7.8, -48), xytext=(2.2, -62),
             fontsize=10.5, color=MUTED)
fig.savefig(FIG / "fig5_preprocess.png", bbox_inches="tight", pad_inches=0.10)
plt.close(fig)

print("wrote", FIG)
