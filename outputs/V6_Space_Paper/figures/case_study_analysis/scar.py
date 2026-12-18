import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import sys, io, zipfile, datetime, numpy as np, torch
from scipy import ndimage
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, _ROOT + "/data_tools/nrp")
from universal_v6 import Universal
EV = _ROOT + "/outputs/nrp_unified_wildfire_v1/input/events/"
ck = torch.load(_ROOT + "/outputs/unified_wildfire_v6/selected/seed42.pt", map_location="cpu", weights_only=True)
m = Universal("space"); m.load_state_dict(ck["model"]); m = m.cuda().eval()
for e, a in [("US_2021_CA3627811855020210815", 11), ("US_2021_WA4877811903420210803", 37)]:
    with zipfile.ZipFile(EV + e + ".zip") as z:
        d = {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "label", "static", "dates")}
    final = d["label"][-1, 1].astype(bool)            # end-of-record cumulative BA of this event
    near = ndimage.binary_dilation(final, iterations=5)
    dates = [datetime.date(1970,1,1) + datetime.timedelta(int(x)) for x in d["dates"]]
    print(e, "days", len(dates), dates[0], "->", dates[-1], "final BA px", final.sum())
    x = torch.from_numpy(d["image"].astype("float32")).cuda(); s = torch.from_numpy(d["static"][None].astype("float32")).cuda()
    for i in list(range(0, 6)) + [a]:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(m(x[i:i+1, None] if False else x[None, i:i+1], s).float())[0].cpu().numpy() >= .5
        ba = p[1]
        print(f"  day {i:2d} {dates[i]} L=1 pred BA px={ba.sum():5d}  outside final event BA (+5px)={ (ba & ~near).sum():5d}  BA label px={int(d['label'][i,1].sum()):5d} cloudy(I1>.25)={(d['image'][i,0]>.25).mean():.2f}")
