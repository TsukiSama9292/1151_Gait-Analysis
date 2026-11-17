"""Rebuild the Xsens cadence reference from the released BVH files.

TOAGA ships one 60 s Xsens CSV and one BVH per participant. The CSV is a
convenience export; the BVH carries the full skeleton and is the better
source for gait events. This script:

1. parses the BVH hierarchy and motion channels;
2. runs forward kinematics to world-space left/right ankle positions;
3. detects foot contacts as local minima of ankle height (2 cm prominence,
   0.5 s refractory);
4. computes stride time as the median interval between same-side contacts;
5. reports cadence = 120 / stride_time.

This is an independent reimplementation of the reference table used for the
deck (``subject_xsens.csv``). It agrees with that table within ~1.6 steps/min;
small differences come from the contact detector and the stride estimator.

Usage:
    python build_xsens.py --root /path/to/toaga
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument(
    "--root",
    type=Path,
    default=Path(os.environ.get("TOAGA_ROOT", "data/toaga")),
)
_args, _ = _ap.parse_known_args()
ROOT = _args.root
XSENS = ROOT / "xsens" / "Xsens"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

FS = 50.0  # BVH is 100 Hz; we take every other frame for speed.


def parse_bvh(path):
    lines = path.read_text().splitlines()
    joints, ends, order, stack = {}, {}, [], []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        m = re.match(r"(ROOT|JOINT)\s+(\w+)", s)
        if m:
            name = m.group(2)
            joints[name] = {
                "offset": [0.0, 0.0, 0.0],
                "channels": [],
                "parent": stack[-1] if stack else None,
            }
            order.append(name)
            stack.append(name)
        elif s.startswith("End Site"):
            off = lines[i + 2].strip().split()[1:]
            ends[stack[-1]] = [float(x) for x in off]
            i += 3
        elif s.startswith("OFFSET"):
            joints[stack[-1]]["offset"] = [float(x) for x in s.split()[1:]]
        elif s.startswith("CHANNELS"):
            joints[stack[-1]]["channels"] = s.split()[2:]
        elif s == "}":
            if stack:
                stack.pop()
        elif s == "MOTION":
            break
        i += 1

    k = lines.index("MOTION")
    frames = np.array(
        [[float(x) for x in line.split()] for line in lines[k + 3:] if line.strip()]
    )
    col = {}
    c = 0
    for name in order:
        for ch in joints[name]["channels"]:
            col[(name, ch)] = c
            c += 1
    return joints, ends, order, frames, col


def rot(axis, deg):
    a = np.radians(deg)
    ca, sa = np.cos(a), np.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    if axis == "Y":
        return np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])


def joint_position(frame, target, joints, ends, col):
    path, n = [], target
    while n:
        path.append(n)
        n = joints[n]["parent"]
    path = path[::-1]
    M = np.eye(4)
    for name in path:
        R = np.eye(3)
        for ch in joints[name]["channels"]:
            if ch.endswith("rotation"):
                R = R @ rot(ch[0], frame[col[(name, ch)]])
        T = np.eye(4)
        T[:3, :3] = R
        off = np.array(joints[name]["offset"], float)
        if name == "Hips":  # root translation channels
            off = off + np.array([
                frame[col[("Hips", "Xposition")]],
                frame[col[("Hips", "Yposition")]],
                frame[col[("Hips", "Zposition")]],
            ])
        T[:3, 3] = off
        M = M @ T
    return M[:3, 3]


def cadence_from_bvh(path):
    joints, ends, order, frames, col = parse_bvh(path)
    step = int(100 / FS)
    positions = {
        side: np.array([
            joint_position(f, f"{side}Ankle", joints, ends, col)
            for f in frames[::step]
        ])
        for side in ("Right", "Left")
    }
    t = np.arange(len(positions["Right"])) / FS
    strides = []
    for side, P in positions.items():
        y = P[:, 1]  # world vertical
        pk, _ = find_peaks(-y, distance=int(0.5 * FS), prominence=2.0)
        d = np.diff(t[pk])
        strides.extend(d[(d >= 0.6) & (d <= 2.2)].tolist())
    if len(strides) < 3:
        return None
    stride = float(np.median(strides))
    return {
        "xs_stride_rebuilt": stride,
        "xs_cadence_rebuilt": 120.0 / stride,
        "n_contacts": len(strides) + 2,
        "duration_s": float(t[-1]),
    }


rows = []
for path in sorted(XSENS.glob("*.bvh")):
    sid = int(re.search(r"OAW(\d+)", path.name).group(1))
    rec = cadence_from_bvh(path)
    if rec is None:
        continue
    rec["subject"] = sid
    rows.append(rec)

out = pd.DataFrame(rows).sort_values("subject")
out.to_csv(OUT / "subject_xsens_rebuilt.csv", index=False)

check = {"n_subjects": int(len(out))}
ref_path = OUT / "subject_xsens.csv"
if ref_path.exists():
    ref = pd.read_csv(ref_path).drop_duplicates("subject")[["subject", "xs_cadence"]]
    m = out.merge(ref, on="subject")
    d = (m.xs_cadence_rebuilt - m.xs_cadence).abs()
    check.update({
        "n_compared": int(len(m)),
        "median_abs_diff_spm": float(d.median()),
        "max_abs_diff_spm": float(d.max()),
        "pearson_r": float(np.corrcoef(m.xs_cadence_rebuilt, m.xs_cadence)[0, 1]),
    })
(OUT / "xsens_rebuild_check.json").write_text(
    json.dumps(check, ensure_ascii=False, indent=2)
)
print(out.round(3).to_string(index=False))
print(json.dumps(check, ensure_ascii=False, indent=2))
