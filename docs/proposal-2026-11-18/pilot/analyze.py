"""
TOAGA pilot analysis
--------------------
Baseline reproduction + confidence diagnostics for the proposal.

Design notes
* Pose CSV time stamps are NOT uniformly spaced (tracker drops frames).
  All temporal features are computed on the original time stamps, after
  resampling to a uniform 30 Hz grid.
* Heel strike = local maximum of ankle y (image y grows downward, hips
  have smaller y than ankles -> image is upright).
* Filter chain follows GaitVariables.m: 5-point moving average, 2nd order
  Butterworth low-pass at 4 Hz (filtfilt), linear detrend, peak picking
  with a 0.5 s refractory period.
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
    help="Folder containing pose/, Table1.xlsx and optionally xsens/.",
)
_args, _ = _ap.parse_known_args()
ROOT = _args.root
POSE = ROOT / "pose" / "Pose Tracking"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

FS = 30.0
FNAME = re.compile(r"OAW(\d+)-(\w+)-(top|bottom)-(front|back)-(\d+)\.csv$")


def load_seq(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["time"]).sort_values("time")
    return df


def uniform_grid(df):
    t = df["time"].to_numpy(float)
    # drop duplicated / non-monotonic stamps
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
    # MATLAB smooth(x) default: 5-point moving average, end-point corrected
    n = len(x)
    if n < 5:
        return x.copy()
    pad = np.r_[x[0], x[0], x, x[-1], x[-1]]
    ker = np.ones(5) / 5.0
    y = np.convolve(pad, ker, mode="valid")
    return y


def gait_features(df):
    """Band-pass 0.5-4 Hz + peak picking.

    Deviation from GaitVariables.m: the released MATLAB script low-passes at
    4 Hz and linearly detrends, which fails when the participant walks towards
    the camera (strong perspective drift). A 0.5-4 Hz band-pass removes the
    drift without attenuating the gait cycle. The deviation is documented.
    """
    b, a = butter(2, [0.5 / (FS / 2), 4.0 / (FS / 2)], btype="band")
    feats = {}
    for side in ("L", "R"):
        y = np.array(df[f"{side}Ankle_y"], dtype=float, copy=True)
        ccol = f"{side}Ankle_conf"
        if ccol in df.columns:
            c = np.array(df[ccol], dtype=float, copy=True)
        else:
            c = np.full(len(df), np.nan)
        bad = ~np.isfinite(y)
        if bad.all():
            return None
        if bad.any():
            idx = np.arange(len(y))
            y[bad] = np.interp(idx[bad], idx[~bad], y[~bad])
        ys = filtfilt(b, a, y)
        pk, _ = find_peaks(ys, distance=15, prominence=0.30 * np.std(ys))
        # periodicity check
        x = ys - ys.mean()
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        ac = ac / ac[0]
        lags = np.arange(len(ac)) / FS
        m = (lags > 0.4) & (lags < 2.0)
        acf_peak = float(ac[m].max()) if m.any() else 0.0
        feats[side] = {"events": pk, "y": ys, "conf": c, "acf": acf_peak}
    return feats


def seq_features(df, model):
    g = gait_features(df)
    if g is None:
        return {"error": "no_signal"}
    if min(g["L"]["acf"], g["R"]["acf"]) < 0.20:
        return {"error": "no_periodicity"}

    stride_int = []
    for side in ("L", "R"):
        ev = g[side]["events"]
        if len(ev) < 3:
            return {"error": "too_few_events"}
        dt = np.diff(df["time"].to_numpy(float)[ev])
        stride_int.extend(dt[(dt >= 0.5) & (dt <= 2.5)].tolist())
    if len(stride_int) < 4:
        return {"error": "too_few_strides"}
    stride = float(np.median(stride_int))
    if not (0.5 <= stride <= 2.5):
        return {"error": "implausible_stride"}
    cadence = 120.0 / stride

    # opposite-foot step intervals (for variability / step time)
    ev_all = sorted([(df["time"].iloc[i], s, i) for s in ("L", "R") for i in g[s]["events"]])
    step_t, style = [], []
    for (t0, s0, i0), (t1, s1, i1) in zip(ev_all[:-1], ev_all[1:]):
        dt = t1 - t0
        if s0 != s1 and 0.25 <= dt <= 1.25:
            step_t.append(dt)
            style.append((i0, i1))
    if len(step_t) >= 3:
        step_t = np.array(step_t)
        st_mean = float(np.mean(step_t))
        st_sd = float(np.std(step_t, ddof=1))
    else:
        st_mean, st_sd = stride / 2.0, float(np.std(stride_int, ddof=1) / 2.0)

    hipw = np.abs(df["LHip_x"].to_numpy(float) - df["RHip_x"].to_numpy(float))
    widths = []
    for i0, i1 in style:
        w = abs(df["RAnkle_x"].iloc[i1] - df["LAnkle_x"].iloc[i1])
        hw = hipw[i1]
        if np.isfinite(w) and np.isfinite(hw) and hw > 5:
            widths.append(w / hw)
    widths = np.array(widths) if widths else np.array([np.nan])

    conf = np.concatenate([g["L"]["conf"], g["R"]["conf"]])
    conf = conf[np.isfinite(conf)]
    conf_ok = len(conf) > 0
    return {
        "model": model,
        "n_events": int(len(g["L"]["events"]) + len(g["R"]["events"])),
        "n_steps": len(step_t) if isinstance(step_t, np.ndarray) else 0,
        "stride_time": stride,
        "step_time_mean": st_mean,
        "step_time_sd": st_sd,
        "step_time_cv": st_sd / st_mean if st_mean > 0 else np.nan,
        "cadence": cadence,
        "step_width_norm": float(np.nanmean(widths)),
        "ankle_conf_mean": float(np.mean(conf)) if conf_ok else np.nan,
        "ankle_conf_p10": float(np.percentile(conf, 10)) if conf_ok else np.nan,
        "low_conf_frac": float(np.mean(conf < 0.30)) if conf_ok else np.nan,
        "verylow_conf_frac": float(np.mean(conf < 0.15)) if conf_ok else np.nan,
        "conf_missing": bool(not conf_ok),
        "rconf_missing": bool("RAnkle_conf" not in df.columns),
        "acf_peak": float(min(g["L"]["acf"], g["R"]["acf"])),
        "n_frames": int(len(df)),
        "duration": float(df["time"].iloc[-1] - df["time"].iloc[0]),
        "dt_median": float(np.median(np.diff(df["time"]))),
        "dt_missing_frac": float(np.mean(np.diff(df["time"]) > 1.5 / FS)),
    }


rows = []
excluded = []
for path in sorted(POSE.glob("*/*/*.csv")):
    m = FNAME.match(path.name)
    if not m:
        print("skip", path)
        continue
    subj, model, cam, direction, trial = m.groups()
    df = uniform_grid(load_seq(path))
    f = seq_features(df, model)
    if "error" in f:
        excluded.append({"file": path.name, "model": model, "reason": f["error"]})
        continue
    f.update(subject=int(subj), camera=cam, direction=direction, trial=int(trial),
             file=path.name)
    rows.append(f)

seq = pd.DataFrame(rows)
excl = pd.DataFrame(excluded)
seq.to_csv(OUT / "sequence_features.csv", index=False)
excl.to_csv(OUT / "excluded.csv", index=False)
print("sequences usable:", len(seq), " excluded:", len(excl))
print(excl.groupby(["model", "reason"]).size().to_string())
print(seq.groupby("model")[["cadence", "ankle_conf_mean", "low_conf_frac"]].describe().round(2).to_string())

# ---------------- subject level ----------------
subj = (seq.groupby(["subject", "model"])
        .agg(cadence=("cadence", "median"),
             step_time=("step_time_mean", "median"),
             step_width=("step_width_norm", "median"),
             conf=("ankle_conf_mean", "mean"),
             low_conf=("low_conf_frac", "mean"),
             n_seq=("file", "count"))
        .reset_index())
subj.to_csv(OUT / "subject_features.csv", index=False)

wide = subj.pivot(index="subject", columns="model", values="cadence")
wide["range"] = wide.max(axis=1) - wide.min(axis=1)
wide["sd"] = wide[["Alphapose", "OpenPose", "Detectron"]].std(axis=1)
print("\nsubject-level cadence by model")
print(wide.round(1).to_string())

# ---------------- cross-view ----------------
cv = []
for (s, model, direction, trial), grp in seq.groupby(["subject", "model", "direction", "trial"]):
    if set(grp.camera) == {"top", "bottom"}:
        a = grp[grp.camera == "top"].cadence.iloc[0]
        b = grp[grp.camera == "bottom"].cadence.iloc[0]
        cv.append({"subject": s, "model": model, "direction": direction,
                   "trial": trial, "top": a, "bottom": b, "absdiff": abs(a - b)})
cv = pd.DataFrame(cv)
cv.to_csv(OUT / "cross_view.csv", index=False)
print("\ncross-view cadence agreement (|top-bottom|, spm)")
print(cv.groupby("model")["absdiff"].agg(["count", "mean", "median", "std"]).round(2).to_string())

# ---------------- confidence vs disagreement ----------------
# per sequence, cross-model cadence spread
key = ["subject", "camera", "direction", "trial"]
piv = seq.pivot_table(index=key, columns="model", values="cadence")
piv = piv.dropna()
piv["cadence_sd"] = piv[["Alphapose", "OpenPose", "Detectron"]].std(axis=1)
piv["cadence_range"] = piv[["Alphapose", "OpenPose", "Detectron"]].max(axis=1) - piv[["Alphapose", "OpenPose", "Detectron"]].min(axis=1)
conf = seq.groupby(key)["ankle_conf_mean"].mean()
lowc = seq.groupby(key)["low_conf_frac"].mean()
piv = piv.join(conf.rename("conf")).join(lowc.rename("low_conf"))
piv.to_csv(OUT / "cross_model.csv")

from scipy.stats import spearmanr, pearsonr
ok = piv.dropna(subset=["cadence_sd", "conf"])
rho_conf, p_conf = spearmanr(ok["conf"], ok["cadence_sd"])
print(f"\nconfidence vs cross-model cadence SD: rho={rho_conf:.3f} p={p_conf:.4g} n={len(ok)}")
ok2 = piv.dropna(subset=["cadence_sd", "low_conf"])
rho_low, p_low = spearmanr(ok2["low_conf"], ok2["cadence_sd"])
print(f"low-conf fraction vs cross-model cadence SD: rho={rho_low:.3f} p={p_low:.4g} n={len(ok2)}")

# ---------------- clinical correlation ----------------
clin = pd.read_excel(ROOT / "Table1.xlsx").iloc[:14].copy()
clin.columns = [c.strip() for c in clin.columns]
clin["subject"] = clin["Participant No."].astype(int)
clin = clin.set_index("subject")
merged = subj.merge(clin, left_on="subject", right_index=True)
merged.to_csv(OUT / "subject_clinical.csv", index=False)
print("\nclinical correlations (OpenPose cadence)")
op = merged[merged.model == "OpenPose"]
for v in ["POMA-Balance", "POMA-Gait", "BBS", "TUG (s)"]:
    r, p = spearmanr(op["cadence"], op[v])
    print(f"  cadence vs {v}: rho={r:.3f} p={p:.4f} n={len(op)}")

summary = {
    "n_sequences": int(len(seq)),
    "n_subjects": int(seq.subject.nunique()),
    "n_files_by_model": seq.groupby("model").size().to_dict(),
    "cadence_by_model": subj.groupby("model").cadence.agg(["mean", "std", "min", "max"]).round(2).to_dict(),
    "conf_by_model": subj.groupby("model").conf.agg(["mean", "min", "max"]).round(3).to_dict(),
    "lowconf_by_model": subj.groupby("model").low_conf.agg(["mean", "max"]).round(3).to_dict(),
    "cross_model_sd_mean": float(piv.cadence_sd.mean()),
    "cross_view_absdiff": cv.groupby("model").absdiff.mean().round(2).to_dict(),
    "conf_vs_disagreement": {"rho": float(rho_conf), "p": float(p_conf), "n": int(len(ok))},
    "lowconf_vs_disagreement": {"rho": float(rho_low), "p": float(p_low), "n": int(len(ok2))},
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nwrote", OUT)
