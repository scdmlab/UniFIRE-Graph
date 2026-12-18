import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import sys, io, zipfile, glob, os, numpy as np, torch
from scipy import ndimage
sys.stdout.reconfigure(encoding="utf-8")
EV = _ROOT + "/outputs/nrp_unified_wildfire_v1/input/events/"
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
pred_by_day = {L: np.zeros(5) for L in (1, 10)}; truth_by_day = np.zeros(5)
fp_out = {L: 0 for L in (1, 10)}; fp_all = {L: 0 for L in (1, 10)}
nwin = 0; af_empty = 0
for f in sorted(glob.glob(P + "US*.npz")):
    e = os.path.basename(f)[:-4]; d = np.load(f)
    with zipfile.ZipFile(EV + e + ".zip") as z:
        lab = np.load(io.BytesIO(z.read("label.npy")))
    final = lab[-1, 1].astype(bool)
    near = ndimage.binary_dilation(final, iterations=5)
    print(f"{e}: final BA {final.sum():6d} px = {final.sum()*0.375**2*np.cos(np.radians(int(e[10:15])/1000)):7.1f} km2, windows {len(d['anchors'])}")
    y, v = d["y"], d["v"]
    nwin += len(y); af_empty += int(((y[:, 0] & v[:, 0]).sum((-1, -2)) == 0).sum())
    truth_by_day += (y[:, 2:] & v[:, 2:]).sum((0, -1, -2)) * 3
    for L in (1, 10):
        for s in (42, 43, 45):
            p = d[f"p_{s}_{L}"] >= 128
            pred_by_day[L] += (p[:, 2:] & v[:, 2:]).sum((0, -1, -2))
            fp = p[:, 1] & ~y[:, 1] & v[:, 1]
            fp_all[L] += fp.sum(); fp_out[L] += (fp & ~near[None]).sum()
print("windows", nwin, "with empty AF target", af_empty)
print("observed new-burn px by day (x3 seeds):", truth_by_day.astype(int))
for L in (1, 10):
    print(f"L={L}: predicted/observed new-burn area by day:", np.round(pred_by_day[L] / truth_by_day, 2))
    print(f"L={L}: BA FP outside event's final footprint (+5 px): {fp_out[L]}/{fp_all[L]} = {100*fp_out[L]/fp_all[L]:.1f}%")
