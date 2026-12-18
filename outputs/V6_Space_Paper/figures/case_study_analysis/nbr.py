import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import io, zipfile, numpy as np
from scipy import ndimage
EV = _ROOT + "/outputs/nrp_unified_wildfire_v1/input/events/"
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
e, a = "US_2021_CA3627811855020210815", 11
with zipfile.ZipFile(EV + e + ".zip") as z:
    img = np.load(io.BytesIO(z.read("image.npy"))); lab = np.load(io.BytesIO(z.read("label.npy")))
d = np.load(P + e + ".npz"); j = list(d["anchors"]).index(a)
p = d["p_42_10"][j][1] >= 128
final = ndimage.binary_dilation(lab[-1, 1].astype(bool), iterations=5)
scar = p & ~final
clear = img[a, 0] < 0.25
rest = ~p & ~final & clear
for day in (0, 3, a):
    x = img[day]; nir, swir = x[1], x[5]
    nbr = (nir - swir) / (nir + swir + 1e-6)
    m1, m2 = scar & (x[0] < .25), rest & (x[0] < .25)
    print(f"day {day}: scar px {m1.sum()} NIR {nir[m1].mean():.3f} SWIR {swir[m1].mean():.3f} NBR {nbr[m1].mean():.3f} | other clear land NIR {nir[m2].mean():.3f} SWIR {swir[m2].mean():.3f} NBR {nbr[m2].mean():.3f}")
