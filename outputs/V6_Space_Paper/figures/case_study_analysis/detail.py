import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import sys, io, zipfile, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
EV = _ROOT + "/outputs/nrp_unified_wildfire_v1/input/events/"
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
def iou(w):
    den = w.sum(-1); return np.where(den > 0, w[..., 0] / np.maximum(den, 1), 1.0)
def load(e):
    with zipfile.ZipFile(EV + e + ".zip") as z:
        return {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "label")}
for e, a in [("US_2021_ID4558511544420210705", 44), ("US_2021_CA3627811855020210815", 10), ("US_2021_CA3627811855020210815", 11),
             ("US_2021_CA3604711863120210910", 9), ("US_2021_CA3658211879520210912", 23), ("US_2021_WA4877811903420210803", 37)]:
    d = np.load(P + e + ".npz"); j = list(d["anchors"]).index(a); raw = load(e)
    print(e, a)
    for L in (1, 2, 3, 5, 8, 10):
        ii = [iou(d[f"win_{s}_{L}"][j]) for s in (42, 43, 45)]
        m = np.mean(ii, 0)
        print(f"   L={L:2d} AF={100*m[0]:5.1f} BA={100*m[1]:5.1f} d={[round(100*x,1) for x in m[2:]]} comp={100*np.mean([(x[0]+x[1]+x[2:].mean())/3 for x in ii]):5.1f}")
    w = d["win_42_10"][j]
    print("   seed42 L10 counts [tp,fp,fn]:", w.tolist())
    # observed fraction at t and number of observed days in history
    obs = raw["label"][a-9:a+1, 2].mean((-1, -2))
    print("   observed fraction days t-9..t:", np.round(obs, 2))
    # crude cloud proxy: I1 reflectance high (>0.3) fraction
    refl = raw["image"][a-9:a+1, 0]
    print("   bright (I1>0.25) fraction t-9..t:", np.round((refl > 0.25).mean((-1, -2)), 2))
