import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import json, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
R = _ROOT + "/outputs/unified_wildfire_v6/test/"
man = json.load(open(_ROOT + "/outputs/nrp_unified_wildfire_v1/input/manifest.json"))["test"]
def per_fire(kind, days, seed):
    d = json.load(open(f"{R}{seed}_{kind}_{days:02d}.json"))
    out = {}
    for e, m in d["event_counts"].items():
        m = np.array(m, float); den = m.sum(1)
        iou = np.where(den > 0, m[:, 0] / np.maximum(den, 1), 1.0)
        out[e] = dict(af=iou[0], ba=iou[1], d=iou[2:], ffpm=iou[2:].mean(), comp=(iou[0]+iou[1]+iou[2:].mean())/3,
                      tp=m[:,0], fp=m[:,1], fn=m[:,2])
    return out, d["score"]
L = [1,2,3,5,8,10]
tab = {}
for kind in ("space","self","plain"):
    for days in L:
        for s in (42,43,45):
            pf, sc = per_fire(kind, days, s)
            for e, v in pf.items():
                tab.setdefault((kind, e), []).append(v)
fires = sorted(man)
print(f"{'fire':32s} win  comp_G  af    ba    ffpm  d1    | G-Self G-Plain | AFpx  BApx  growth(px, d1..d5 truth)")
rows=[]
for e in fires:
    g = tab[("space", e)]; s = tab[("self", e)]; p = tab[("plain", e)]
    m = lambda xs, k: np.mean([x[k] for x in xs])
    # truth pixels at L=10 seed42 (same for all)
    t = g[-3]
    truth = t["tp"] + t["fn"]
    rows.append((e, m(g,"comp")))
    print(f"{e:32s} {len(man[e]):3d}  {100*m(g,'comp'):5.1f} {100*m(g,'af'):5.1f} {100*m(g,'ba'):5.1f} {100*m(g,'ffpm'):5.1f} {100*np.mean([x['d'][0] for x in g]):5.1f} | {100*(m(g,'comp')-m(s,'comp')):+5.1f} {100*(m(g,'comp')-m(p,'comp')):+5.1f} | {int(truth[0]):6d} {int(truth[1]):7d} {[int(v) for v in truth[2:]]}")
# per length for space
print()
print("composite by L (space, mean of seeds):")
for e in fires:
    vals=[]
    for days in L:
        vals.append(np.mean([per_fire("space",days,s)[0][e]["comp"] for s in (42,43,45)]))
    print(f"{e:32s} " + " ".join(f"{100*v:5.1f}" for v in vals))
