"""Extra pilot analyses for the proposal deck.

B0: GaitVariables.m-style filter (5-point moving average -> 4 Hz low-pass ->
    detrend -> local maxima, 0.5 s refractory).
B1: the band-pass event detector used in analyze.py.

Also reports simple fusion ceilings and per-subject model ranking.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, detrend, find_peaks

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument(
    "--root",
    type=Path,
    default=Path(os.environ.get("TOAGA_ROOT", "data/toaga")),
    help="Folder containing pose/, Table1.xlsx and results/ from analyze.py.",
)
_args, _ = _ap.parse_known_args()
ROOT = _args.root
POSE = ROOT / "pose" / "Pose Tracking"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
FS = 30.0
FNAME = re.compile(r"OAW(\d+)-(\w+)-(top|bottom)-(front|back)-(\d+)\.csv$")


def load_uniform(path):
    df = pd.read_csv(path).dropna(subset=["time"]).sort_values("time")
    t = df["time"].to_numpy(float)
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    df = df.loc[keep]
    t = df["time"].to_numpy(float)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / FS)
    out = pd.DataFrame({"time": grid})
    for c in df.columns:
        if c == "time":
            continue
        out[c] = np.interp(grid, t, df[c].to_numpy(float))
    return out


def smooth5(x):
    n = len(x)
    if n < 5:
        return x.copy()
    pad = np.r_[x[0], x[0], x, x[-1], x[-1]]
    return np.convolve(pad, np.ones(5) / 5.0, mode="valid")


def fill(y):
    y = np.array(y, dtype=float, copy=True)
    bad = ~np.isfinite(y)
    if bad.all():
        return None
    if bad.any():
        idx = np.arange(len(y))
        y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
    return y


def peaks_b1(y):
    b, a = butter(2, [0.5 / (FS / 2), 4.0 / (FS / 2)], btype="band")
    ys = filtfilt(b, a, y)
    pk, _ = find_peaks(ys, distance=15, prominence=0.30 * np.std(ys))
    return pk


def peaks_b0(y):
    ys = smooth5(y)
    b, a = butter(2, 4.0 / (FS / 2))
    ys = filtfilt(b, a, ys)
    ys = detrend(ys)
    pk, _ = find_peaks(ys, distance=15)
    return pk


def cadence_from_events(t, ev_l, ev_r):
    if len(ev_l) < 3 or len(ev_r) < 3:
        return None
    dts = []
    for ev in (ev_l, ev_r):
        d = np.diff(t[ev])
        dts.extend(d[(d >= 0.5) & (d <= 2.5)].tolist())
    if len(dts) < 4:
        return None
    stride = float(np.median(dts))
    if not (0.5 <= stride <= 2.5):
        return None
    return 120.0 / stride


def one(path):
    df = load_uniform(path)
    t = df["time"].to_numpy(float)
    out = {}
    for mode in ("b0", "b1"):
        evs = {}
        ok = True
        for side in ("L", "R"):
            y = fill(df[f"{side}Ankle_y"].to_numpy(float))
            if y is None:
                ok = False
                break
            evs[side] = peaks_b0(y) if mode == "b0" else peaks_b1(y)
        out[mode] = cadence_from_events(t, evs["L"], evs["R"]) if ok else None
    return out


seq = pd.read_csv(OUT / "sequence_features.csv")
usable = set(seq.file)
rows = []
for path in sorted(POSE.glob("*/*/*.csv")):
    m = FNAME.match(path.name)
    if not m or path.name not in usable:
        continue
    subj, model, cam, direction, trial = m.groups()
    c = one(path)
    rows.append({"subject": int(subj), "model": model, "camera": cam,
                 "direction": direction, "trial": int(trial),
                 "b0": c["b0"], "b1": c["b1"], "file": path.name})
df = pd.DataFrame(rows)
df.to_csv(OUT / "b0_b1_sequences.csv", index=False)

# Use the published B1 cadence for the b1 column so the comparison is exact.
df = df.merge(seq[["file", "cadence"]].rename(columns={"cadence": "b1_pub"}), on="file", how="left")
subj = (df.groupby(["subject", "model"])
        .agg(b0=("b0", "median"), b1=("b1_pub", "median"), n=("file", "count"))
        .reset_index())
xs = pd.read_csv(OUT / "subject_xsens.csv").drop_duplicates("subject").set_index("subject").xs_cadence
subj["xs"] = subj.subject.map(xs)
subj["b0_err"] = subj.b0 - subj["xs"]
subj["b1_err"] = subj.b1 - subj["xs"]
subj.to_csv(OUT / "b0_b1_subject.csv", index=False)

print("\n== B0 vs B1, subject-level MAE vs Xsens (n=11) ==")
for model in ("OpenPose", "Alphapose", "Detectron"):
    d = subj[(subj.model == model) & subj["xs"].notna()]
    print(f"{model:10s} B0 MAE={d.b0_err.abs().mean():5.2f}  B1 MAE={d.b1_err.abs().mean():5.2f}  "
          f"B0 r={d.b0.corr(d["xs"]):.3f}  B1 r={d.b1.corr(d["xs"]):.3f}  n={len(d)}")

print("\n== per-subject cadence (B0 / B1) ==")
wide = subj.pivot(index="subject", columns="model", values="b1")
print(wide.round(1).to_string())

# oracle and simple fusion ceilings (subject level, B1)
w = subj.pivot(index="subject", columns="model", values="b1")
w = w.join(xs.rename("xs"))
w = w.dropna()
w["mean3"] = w[["Alphapose", "OpenPose", "Detectron"]].mean(axis=1)
w["median3"] = w[["Alphapose", "OpenPose", "Detectron"]].median(axis=1)
w["best"] = w[["Alphapose", "OpenPose", "Detectron"]].sub(w["xs"], axis=0).abs().min(axis=1)
for c in ("Alphapose", "OpenPose", "Detectron", "mean3", "median3", "best"):
    print(f"{c:10s} MAE={np.mean(np.abs(w[c]-w["xs"])):.2f}")

summary = {
    "b0_b1_mae": {
        m: {
            "b0": float(subj[(subj.model == m) & subj["xs"].notna()].b0_err.abs().mean()),
            "b1": float(subj[(subj.model == m) & subj["xs"].notna()].b1_err.abs().mean()),
        } for m in ("OpenPose", "Alphapose", "Detectron")
    },
    "fusion_ceiling_mae": {
        "mean3": float(np.mean(np.abs(w.mean3 - w["xs"]))),
        "median3": float(np.mean(np.abs(w.median3 - w["xs"]))),
        "oracle_best": float(np.mean(w.best)),
    },
}
(OUT / "extra_numbers.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nwrote", OUT / "extra_numbers.json")
