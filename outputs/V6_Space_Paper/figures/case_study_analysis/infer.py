import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
"""Re-run the three selected UniFIRE-Graph checkpoints on the 12 test fires, check the pooled
counts against the stored NRP results, and save per-window predictions for the case figures."""
import sys, json, zipfile, io
from pathlib import Path
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(_ROOT)
sys.path.insert(0, str(ROOT / "data_tools/nrp"))
from universal_v6 import Universal
EV = ROOT / "outputs/nrp_unified_wildfire_v1/input/events"
SEL = ROOT / "outputs/unified_wildfire_v6/selected"
TEST = ROOT / "outputs/unified_wildfire_v6/test"
OUT = Path(sys.argv[1])
T, K = 10, 5
man = json.load(open(ROOT / "outputs/nrp_unified_wildfire_v1/input/manifest.json"))["test"]

def load_event(e):
    with zipfile.ZipFile(EV / f"{e}.zip") as z:
        return {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "label", "static", "anchors", "dates")}

def target(labels, i):
    ba = labels[i:i+K+1, 1].astype(bool); obs = labels[i:i+K+1, 2].astype(bool)
    y = np.concatenate((labels[i, :2].astype(bool), ba[1:] & ~ba[:-1]))
    v = np.concatenate((obs[:1], obs[:1], obs[1:] & obs[:-1]))
    return y, v

dev = torch.device("cuda")
models = {}
for s in (42, 43, 45):
    ck = torch.load(SEL / f"seed{s}.pt", map_location="cpu", weights_only=True)
    m = Universal("space"); m.load_state_dict(ck["model"], strict=True); models[s] = m.to(dev).eval()

LS = (1, 2, 3, 5, 8, 10)
SAVE_L = (1, 10)
report = {}
for e in sorted(man):
    d = load_event(e)
    assert d["anchors"].tolist() == man[e], e
    anchors = man[e]
    ys, vs = zip(*[target(d["label"], i) for i in anchors])
    ys, vs = np.stack(ys), np.stack(vs)
    x10 = torch.from_numpy(np.stack([d["image"][i-T+1:i+1] for i in anchors]).astype("float32"))
    s_ = torch.from_numpy(np.stack([d["static"]] * len(anchors)).astype("float32"))
    store = dict(anchors=np.array(anchors), dates=d["dates"], y=ys, v=vs)
    for s, m in models.items():
        for L in LS:
            probs = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for b in range(0, len(anchors), 4):
                    z = m(x10[b:b+4, -L:].to(dev), s_[b:b+4].to(dev)).float()
                    probs.append(torch.sigmoid(z).cpu().numpy())
            p = np.concatenate(probs)
            pred = p >= 0.5
            tp = (pred & ys & vs).sum((-1, -2)); fp = (pred & ~ys & vs).sum((-1, -2)); fn = (~pred & ys & vs).sum((-1, -2))
            win = np.stack([tp, fp, fn], -1)            # [windows, 7, 3]
            pooled = win.sum(0)
            stored = np.array(json.load(open(TEST / f"{s}_space_{L:02d}.json"))["event_counts"][e])
            diff = np.abs(pooled - stored).sum()
            report.setdefault(e, {})[f"{s}_{L}"] = dict(diff=int(diff), total=int(stored.sum()))
            store[f"win_{s}_{L}"] = win
            if L in SAVE_L:
                store[f"p_{s}_{L}"] = (p * 255).round().astype(np.uint8)
    np.savez_compressed(OUT / f"{e}.npz", **store)
    worst = max(r["diff"] / max(r["total"], 1) for r in report[e].values())
    print(e, len(anchors), "max relative count difference vs NRP:", f"{worst:.5f}", flush=True)
json.dump(report, open(OUT / "repro_check.json", "w"), indent=1)
