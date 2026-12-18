import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 4)).replace("\\", "/")  # repository root
import sys, io, zipfile, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
EV = _ROOT + "/outputs/nrp_unified_wildfire_v1/input/events/"
P = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/pred/"
OUT = _ROOT + "/outputs/V6_Space_Paper/figures/case_study_analysis/ql/"
def load(e):
    with zipfile.ZipFile(EV + e + ".zip") as z:
        return {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "label")}
def agree(y, p, v):
    rgb = np.zeros(y.shape + (3,))
    rgb[y & p] = (0.9, 0.0, 0.17); rgb[~y & p] = (1, 0.8, 0); rgb[y & ~p] = (0.12, 0.47, 0.71)
    rgb[~v] = (0.35, 0.35, 0.35); return rgb
def fc(img):
    r, g, b = img[5], img[1], img[0]
    st = np.stack([r, g, b], -1).astype(float)
    lo, hi = np.percentile(st, 2), np.percentile(st, 98)
    return np.clip((st - lo) / (hi - lo), 0, 1)
for spec in sys.argv[1:]:
    e, a = spec.split(":"); a = int(a)
    d = np.load(P + e + ".npz"); j = list(d["anchors"]).index(a)
    raw = load(e)
    y, v = d["y"][j], d["v"][j]; p = d["p_42_10"][j] >= 128
    titles = ["I4 day t", "False colour t", "AF", "BA", "d1", "d2", "d3", "I4 t+3", "FC t+5", "prob BA", "AF truth in BA?"]
    fig, ax = plt.subplots(2, 6, figsize=(24, 8.5))
    ax = ax.ravel()
    ax[0].imshow(raw["image"][a, 3] * 60 + 280, cmap="inferno", vmin=290, vmax=340)
    ax[1].imshow(fc(raw["image"][a]))
    for k, t in enumerate(["AF", "BA", "d1", "d2", "d3"]):
        ax[2 + k].imshow(agree(y[k], p[k], v[k]))
        ax[2 + k].set_title(t)
    ax[7].imshow(fc(raw["image"][a + 5])); ax[7].set_title("FC t+5")
    ax[8].imshow(d["p_42_10"][j][1], cmap="viridis"); ax[8].set_title("p BA")
    ax[9].imshow(fc(raw["image"][a - 9])); ax[9].set_title("FC t-9")
    ax[10].imshow(raw["image"][a, 6] * 60 + 280, cmap="inferno", vmin=270, vmax=320); ax[10].set_title("night I4 t")
    ax[11].imshow(agree(y[1], y[0], v[1])); ax[11].set_title("BA truth (red=AF in BA, yellow=AF outside)")
    ax[0].set_title(f"{e} a={a}")
    for x in ax: x.set_xticks([]); x.set_yticks([])
    plt.tight_layout(); plt.savefig(OUT + f"{e}_{a}.png", dpi=55); plt.close()
    print(e, a, "AF truth px", y[0].sum(), "of which inside BA truth", (y[0] & y[1]).sum())
