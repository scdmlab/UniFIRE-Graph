import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import json, sys, io, zipfile, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
R = _ROOT + "/outputs/unified_wildfire_v6/test/"
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
def iou(m):
    m = np.asarray(m, float); den = m.sum(-1); return np.where(den > 0, m[..., 0] / np.maximum(den, 1), 1.0)
# fire level (stored NRP results), mean over six lengths and three seeds
fl = {}
for L in (1,2,3,5,8,10):
    for s in (42,43,45):
        d = json.load(open(f"{R}{s}_space_{L:02d}.json"))
        for e, m in d["event_counts"].items():
            i = iou(m); fl.setdefault(e, []).append([i[0], i[1], i[2:].mean(), (i[0]+i[1]+i[2:].mean())/3])
fl = {e: 100*np.mean(v, 0) for e, v in fl.items()}
for e in ("US_2021_CA3658211879520210912","US_2021_CA3627811855020210815","US_2021_ID4558511544420210705"):
    print(e, "fire-level AF BA FFPM comp:", np.round(fl[e], 2))
print("rank comp:", sorted(((round(v[3],2), e) for e, v in fl.items()), reverse=True)[:3], "lowest", sorted(((round(v[3],2), e) for e,v in fl.items()))[:2])
print("rank BA lowest:", sorted(((round(v[1],2), e) for e,v in fl.items()))[:2])
# test mean composite at L=10
print("test composite L10:", np.mean([json.load(open(f"{R}{s}_space_10.json"))["score"] for s in (42,43,45)])*100)
# window level (local rerun), three-seed mean
for e, a in (("US_2021_CA3658211879520210912",23),("US_2021_CA3627811855020210815",11),("US_2021_ID4558511544420210705",44)):
    d = np.load(P + e + ".npz"); j = list(d["anchors"]).index(a)
    for L in (1,2,3,10):
        ii = np.array([iou(d[f"win_{s}_{L}"][j]) for s in (42,43,45)])
        comp = np.mean([(x[0]+x[1]+x[2:].mean())/3 for x in ii])
        print(f"  {e[8:]} a={a} L={L}: AF {100*ii[:,0].mean():.2f} BA {100*ii[:,1].mean():.2f} d {np.round(100*ii[:,2:].mean(0),2)} comp {100*comp:.2f}")
    y, v = d["y"][j], d["v"][j]
    print("   AF truth", (y[0]&v[0]).sum(), "AF truth outside BA truth", (y[0]&~y[1]&v[0]).sum())
    if "CA3627" in e:
        for jj, aa in enumerate(d["anchors"]):
            w = d["win_42_10"][jj]; print("   date", aa, "BA ref", w[1,0]+w[1,2], "BA FP", w[1,1])
    if "ID4558" in e:
        print("   growth truth px pooled all windows:", (d["y"][:,2:] & d["v"][:,2:]).sum((0,-1,-2)), "AF truth all windows", (d["y"][:,0]&d["v"][:,0]).sum())
rep = json.load(open(P + "repro_check.json"))
print("max rel diff:", max(r["diff"]/max(r["total"],1) for e in rep.values() for r in e.values()))
