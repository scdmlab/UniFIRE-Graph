import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import numpy as np, glob, os, sys, datetime
sys.stdout.reconfigure(encoding="utf-8")
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
def iou(w):
    den = w.sum(-1); return np.where(den > 0, w[..., 0] / np.maximum(den, 1), 1.0)
for f in sorted(glob.glob(P + "*.npz")):
    d = np.load(f); e = os.path.basename(f)[:-4]
    print(e)
    for j, a in enumerate(d["anchors"]):
        date = datetime.date(1970,1,1) + datetime.timedelta(int(d["dates"][a]))
        truth = (d["y"][j] & d["v"][j]).sum((-1,-2))
        r = []
        for s in (42,43,45):
            w = d[f"win_{s}_10"][j]; i = iou(w); r.append((i[0]+i[1]+i[2:].mean())/3)
        w = d["win_42_10"][j]; i = iou(w)
        w1 = d["win_42_1"][j]; i1 = iou(w1)
        print(f"  a={a:3d} {date} truth AF={truth[0]:5d} BA={truth[1]:6d} g={list(truth[2:])}  "
              f"L10 s42 AF={100*i[0]:5.1f} BA={100*i[1]:5.1f} d={[round(100*x) for x in i[2:]]} comp s42/43/45={[round(100*x,1) for x in r]} | L1 comp={100*(i1[0]+i1[1]+i1[2:].mean())/3:5.1f}  FP_BA={w[1,1]}")
