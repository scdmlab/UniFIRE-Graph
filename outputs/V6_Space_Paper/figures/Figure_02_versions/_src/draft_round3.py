"""Figure 2: architecture of UniFIRE-Graph and its terrain-gated spatial graph (pure matplotlib).

(a) Overall architecture: inputs -> shared encoder-decoder -> task-specific graph evidence ->
    AF / BA / FFPM heads -> outputs. (b) Spatial graph construction and terrain-gated aggregation.

Every map thumbnail is computed, not drawn by hand:
  * inputs X and S are the real VIIRS window and static layers of the Figure 4 case
    (US_2021_CA3658211879520210912, t = 2021-10-02, L = 10), read from
    outputs/nrp_unified_wildfire_v1/input/events/*.zip;
  * E_A, E_B, R and g come from the released evidence code (data_tools/nrp/evidence_v6.py, mode "space");
  * A_t, B_t and G_{t+1..5} are the probabilities of the seed-42 checkpoint (L = 10) stored by
    case_study_analysis/infer.py in case_study_analysis/pred/*.npz;
  * the flat / rugged gate examples in (b) are the 3 x 3 windows with the largest and smallest g
    in the same scene, and the 8 x 8 heat patch is the H map of day t.

Outputs (same folder, or the folder given as the first argument): Figure_02_architecture.{svg,pdf,png,tiff}
  svg : text kept as text (svg.fonttype = none) and every element in a named group
        (Inputs, Shared Encoder, ..., Panel Titles) for Illustrator / Inkscape.
  pdf : vector, Arial + STIX embedded as TrueType (pdf.fonttype 42).
  png, tiff : 600 dpi.
Text is Arial; mathematics is STIX (matplotlib mathtext 'stix'), variables italic, operators upright.
No text is smaller than 7 pt at the final size.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib import patches as mp
from matplotlib.artist import Artist
from matplotlib.image import AxesImage
from matplotlib.path import Path as MPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D
import torch
from torch.nn import functional as TF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "data_tools" / "nrp"))
from evidence_v6 import evidence  # noqa: E402  (the released evidence code)

EVENT, ANCHOR, L = "US_2021_CA3658211879520210912", 23, 10
EVENTS = ROOT / "outputs" / "nrp_unified_wildfire_v1" / "input" / "events"
PRED = HERE / "case_study_analysis" / "pred"
CROP = (slice(64, 256), slice(27, 219))          # 192 x 192 px around the fire

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

# ---------------------------------------------------------------- colour system
ENC = dict(main="#5176A5", mid="#8DAACB", light="#E8EFF7", dark="#36577E")
AF = dict(main="#DB6B58", mid="#E99A8B", light="#FCE9E5", dark="#B94D3D")
BA = dict(main="#8271C1", mid="#A99BD8", light="#EEEBF8", dark="#6553A6")
FF = dict(main="#DB963C", mid="#E9B86F", light="#FFF0D8", dark="#AF7022")
TEAL = dict(main="#43988A", mid="#88BEB3", light="#E3F2EF", dark="#2E7469")
INK, INK2 = "#202C3B", "#586575"
ARW, ARW2 = "#465568", "#8896A7"
BORDER, NEUT = "#D5DDE6", "#F5F7FA"

TITLE, MOD, ANN, DIM = 10, 8.5, 7.5, 7      # pt at final size
LW, LW2, LWB = 0.8, 0.6, 0.5               # main arrow, secondary arrow, border (pt)

W, H = 178.0, 98.0                           # mm


def ramp(c, name):
    return mc.LinearSegmentedColormap.from_list(name, ["#FFFFFF", c["mid"], c["main"], c["dark"]])


# ---------------------------------------------------------------- data
def load_case():
    with zipfile.ZipFile(EVENTS / f"{EVENT}.zip") as z:
        d = {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "static", "dates")}
    pr = np.load(PRED / f"{EVENT}.npz")
    j = list(pr["anchors"]).index(ANCHOR)
    prob = pr["p_42_10"][j].astype(np.float32) / 255.0
    win = d["image"][ANCHOR - L + 1:ANCHOR + 1].astype(np.float32)     # [L, 8, 256, 256], as infer.py
    img = torch.from_numpy(win)[None]
    ter = torch.from_numpy(d["static"].astype(np.float32))[None]
    with torch.no_grad():
        ea, eb, eg = (t[0].numpy() for t in evidence(img, ter, "space"))
        dd, d5, nn, n5 = (img[0, :, j] for j in (3, 4, 6, 7))
        heat = 1 - (1 - (14 * (dd - .78)).sigmoid() * (16 * (dd - d5 - .28)).sigmoid()) * \
                   (1 - (19 * (nn - .25)).sigmoid() * (22 * (nn - n5 - .11)).sigmoid())
        topo = ter[:, :2]
        mean = TF.avg_pool2d(topo, 3, stride=1, padding=1, count_include_pad=False)
        dz, ds = (topo - mean).abs()[0]
        gate = (0.5 * torch.exp(-8 * dz - ds)).numpy()
    return dict(win=win, static=d["static"], prob=prob, ea=ea, eb=eb, eg=eg,
                heat=heat[-1].numpy(), gate=gate)


def stretch(a, lo=2, hi=98, ref=None):
    ref = a if ref is None else ref
    p0, p1 = np.percentile(ref, [lo, hi])
    return np.clip((a - p0) / (p1 - p0 + 1e-9), 0, 1)


def false_colour(win, k):
    """M11 / I2 / I1 composite (bands 5, 1, 0) with the Figure 4 stretch (2-98 % of day t, all channels)."""
    lo, hi = np.percentile(win[-1, [5, 1, 0]], [2, 98])
    rgb = np.stack([win[k, b][CROP] for b in (5, 1, 0)], -1)
    return np.clip((rgb - lo) / (hi - lo), 0, 1)


def hillshade(elev, az=315, alt=45, px_km=0.375):
    gy, gx = np.gradient(elev / px_km)
    slope = np.arctan(np.hypot(gx, gy) * 1.6)
    aspect = np.arctan2(-gx, gy)
    a, z = np.radians(360 - az + 90), np.radians(90 - alt)
    return np.clip(np.cos(z) * np.cos(slope) + np.sin(z) * np.sin(slope) * np.cos(a - aspect), 0, 1)


def rgba(arr, cmap, vmin, vmax, alpha=None):
    out = cmap(np.clip((arr - vmin) / (vmax - vmin), 0, 1))
    if alpha is not None:
        out[..., 3] = alpha
    return out


def overlay(base_gray, prob, cmap, gamma=0.8):
    """Probability ramp over a light grey basemap (alpha = p)."""
    col = cmap(np.clip(prob, 0, 1))[..., :3]
    a = np.clip(prob, 0, 1)[..., None] ** gamma
    g = base_gray[..., None] * np.ones(3)
    return np.concatenate([g * (1 - a) + col * a, np.ones(prob.shape + (1,))], -1)


LANDCOVER = {  # MODIS IGBP class -> muted colour (classes present in this scene)
    1: "#5E8C61", 2: "#4F7D52", 5: "#7FA37A", 6: "#B9A77E", 7: "#D7C9A0", 8: "#A8B97A", 9: "#C9CE8E",
    10: "#E3DCA2", 11: "#8FB8C9", 12: "#E8C9A0", 13: "#B7A9A9", 14: "#D9C48D", 16: "#E6E1D6", 17: "#AFC8DA",
}


# ---------------------------------------------------------------- drawing primitives
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_autoscale_on(False)
ax.axis("off")


class Group(Artist):
    """Draws its members inside one named SVG <g id=...>."""

    def __init__(self, name, z):
        super().__init__()
        self.name, self.items = name, []
        self.set_zorder(z)

    def add(self, a, z=0):
        a.set_figure(fig)
        if a.axes is None and not isinstance(a, AxesImage):
            a.axes = ax
        a.set_clip_on(False)
        a.set_zorder(z)
        self.items.append(a)
        return a

    def draw(self, renderer):
        renderer.open_group(self.name, gid=self.name.replace(" ", "_"))
        for a in sorted(self.items, key=lambda a: a.get_zorder()):
            a.draw(renderer)
        renderer.close_group(self.name)


GROUPS = {}
for i, name in enumerate(["Inputs", "Shared Encoder", "Shared Decoder", "Graph Evidence", "AF Branch",
                          "BA Branch", "FFPM Branch", "State Conditioning", "Prediction Outputs",
                          "Spatial Graph", "Terrain Gate", "Connectors", "Mathematical Labels",
                          "Panel Titles"]):
    GROUPS[name] = ax.add_artist(Group(name, 1 + i * 0.01 + (2 if name in ("Connectors",) else 0)
                                       + (3 if name in ("Mathematical Labels", "Panel Titles") else 0)))
G = GROUPS
TEXTS = []


def text(g, x, y, s, size=ANN, color=INK, ha="center", va="center", weight="normal", z=5, **kw):
    t = Text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight,
             transform=ax.transData, **kw)
    pure_math = s.startswith("$") and s.endswith("$") and s.count("$") == 2
    (G["Mathematical Labels"] if pure_math else G[g]).add(t, z)
    TEXTS.append(t)
    return t


def poly(g, pts, fc="none", ec="none", lw=LWB, z=1, ls="-", alpha=1, joinstyle="miter"):
    p = mp.Polygon(np.asarray(pts, float), closed=True, fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha,
                   transform=ax.transData, joinstyle=joinstyle)
    return G[g].add(p, z)


def rbox(g, x, y, w, h, fc, ec="none", lw=LWB, r=0.8, z=1, ls="-", alpha=1):
    p = mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                          lw=lw, ls=ls, alpha=alpha, transform=ax.transData, mutation_aspect=1)
    return G[g].add(p, z)


def circle(g, x, y, r, fc, ec="none", lw=LWB, z=2):
    return G[g].add(mp.Circle((x, y), r, fc=fc, ec=ec, lw=lw, transform=ax.transData), z)


def path(g, pts, color=ARW, lw=LW, z=2, ls="-", capstyle="butt"):
    pts = np.asarray(pts, float)
    p = mp.PathPatch(MPath(pts), fc="none", ec=color, lw=lw, ls=ls, transform=ax.transData,
                     capstyle=capstyle, joinstyle="miter")
    return G[g].add(p, z)


def head(g, tip, direction, color=ARW, size=1.25, z=3):
    d = np.asarray(direction, float)
    d /= np.hypot(*d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    base = tip - d * size
    return poly(g, [tip, base + n * size * 0.38, base - n * size * 0.38], fc=color, ec=color, lw=0.2, z=z)


def wire(pts, color=ARW, lw=LW, g="Connectors", ls="-", arrow=True, size=None, z=2):
    """Polyline connector ending in a filled arrow head (the line stops at the head base)."""
    pts = np.asarray(pts, float)
    size = size or (1.25 if lw >= LW else 1.05)
    if arrow:
        d = pts[-1] - pts[-2]
        d = d / np.hypot(*d)
        body = pts.copy()
        body[-1] = pts[-1] - d * size * 0.8
        path(g, body, color, lw, z, ls)
        head(g, pts[-1], d, color, size, z + 0.1)
    else:
        path(g, pts, color, lw, z, ls)


def dot(x, y, color=ARW, r=0.42, g="Connectors"):
    circle(g, x, y, r, color, z=3)


def vwire(x, y0, y1, hops, color, lw, g="Connectors", arrow=False, r=0.85):
    """Vertical wire from y0 down to y1 that hops (semicircle to the right) over horizontal wires at hops."""
    ys = sorted(hops, reverse=True)
    top = y0
    for yh in ys:
        path(g, [(x, top), (x, yh + r)], color, lw)
        t = np.linspace(np.pi / 2, -np.pi / 2, 24)
        path(g, np.c_[x + r * np.cos(t), yh + r * np.sin(t)], color, lw)
        top = yh - r
    if arrow:
        wire([(x, top), (x, y1)], color=color, lw=lw, g=g)
    else:
        path(g, [(x, top), (x, y1)], color, lw)


def image(g, arr, corners, z=1.5, interp="none"):
    """Map array (rows top->bottom) onto a parallelogram: corners = (lower-left, lower-right, upper-left)."""
    p0, p1, p3 = (np.asarray(c, float) for c in corners)
    ex, ey = p1 - p0, p3 - p0
    tr = Affine2D(np.array([[ex[0], ey[0], p0[0]], [ex[1], ey[1], p0[1]], [0, 0, 1]])) + ax.transData
    arr = np.asarray(arr, float)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.ones(arr.shape[:2] + (1,))], -1)
    im = AxesImage(ax, interpolation=interp, origin="upper")
    im.set_data(arr)
    im.set_extent((0, 1, 0, 1))
    im.set_transform(tr)
    G[g].add(im, z)
    return im


def tile(g, arr, x, y, w, h=None, ec=BORDER, lw=LWB, z=1.5):
    h = w if h is None else h
    image(g, arr, ((x, y), (x + w, y), (x, y + h)), z)
    poly(g, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], ec=ec, lw=lw, z=z + 0.1)


def card(g, arr, x, y, w, h, sk, depth, edge, side_fc, z=1.5):
    """Oblique image card (front face skewed by sk) with a thin side face of the given depth."""
    ll, lr, ul = (x, y), (x + w, y + sk), (x, y + h)
    ur = (x + w, y + h + sk)
    if depth > 0:
        poly(g, [lr, (lr[0] + depth, lr[1] + depth * 0.9), (ur[0] + depth, ur[1] + depth * 0.9), ur],
             fc=side_fc, ec=edge, lw=0.35, z=z - 0.05)
        poly(g, [ul, ur, (ur[0] + depth, ur[1] + depth * 0.9), (ul[0] + depth, ul[1] + depth * 0.9)],
             fc=side_fc, ec=edge, lw=0.35, z=z - 0.05)
    image(g, arr, (ll, lr, ul), z)
    poly(g, [ll, lr, ur, ul], ec=edge, lw=0.45, z=z + 0.05)


def box3d(g, x, y, t, h, d, face, top, side, edge, z=2, lw=0.45):
    """Feature-map slab: front face t x h, receding depth d at 40 degrees."""
    dx, dy = d * np.cos(np.radians(40)), d * np.sin(np.radians(40))
    poly(g, [(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + h + dy), (x + t, y + h)],
         fc=side, ec=edge, lw=lw, z=z)
    poly(g, [(x, y + h), (x + t, y + h), (x + t + dx, y + h + dy), (x + dx, y + h + dy)],
         fc=top, ec=edge, lw=lw, z=z)
    poly(g, [(x, y), (x + t, y), (x + t, y + h), (x, y + h)], fc=face, ec=edge, lw=lw, z=z)
    return dx, dy


def oplus(g, x, y, color=ARW, r=1.25):
    circle(g, x, y, r, "white", ec=color, lw=0.7, z=3)
    path(g, [(x - r * 0.62, y), (x + r * 0.62, y)], color, 0.7, z=3.1)
    path(g, [(x, y - r * 0.62), (x, y + r * 0.62)], color, 0.7, z=3.1)


def concat_bar(g, x, y, h, cols, w=1.3):
    """Channel concatenation [.]: thin stacked bar, one segment per input."""
    n = len(cols)
    for k, c in enumerate(cols):
        y0 = y - h / 2 + h * (n - 1 - k) / n
        poly(g, [(x, y0), (x + w, y0), (x + w, y0 + h / n), (x, y0 + h / n)], fc=c, ec="white", lw=0.3, z=3)
    poly(g, [(x, y - h / 2), (x + w, y - h / 2), (x + w, y + h / 2), (x, y + h / 2)], ec=INK2, lw=0.4, z=3.1)


def wbox(g, x, y, s, c, w=4.4, h=3.4, fs=ANN):
    rbox(g, x - w / 2, y - h / 2, w, h, "white", ec=c["main"], lw=0.7, r=0.6, z=3)
    text(g, x, y - 0.1, s, size=fs, color=c["dark"], z=4)


def head_block(g, x, y, c, label):
    """Task head f: 16-channel conv block (two slabs) followed by a 1 x 1 classifier slab."""
    for k, (t, h) in enumerate([(0.9, 5.2), (0.9, 5.2)]):
        box3d(g, x + k * 1.15, y - h / 2, t, h, 2.4, c["mid"], c["light"], c["main"], c["dark"], z=3, lw=0.4)
    box3d(g, x + 2.7, y - 1.3, 0.45, 2.6, 1.2, c["main"], c["mid"], c["dark"], c["dark"], z=3, lw=0.4)
    text(g, x + 2.3, y - 4.3, label, size=MOD, color=c["dark"])


# ---------------------------------------------------------------- figure
D = load_case()
cr = CROP
prob = {k: D["prob"][i][cr] for i, k in enumerate(["A", "B", "G1", "G2", "G3", "G4", "G5"])}
base = 0.80 + 0.17 * stretch(D["win"][-1, 1][cr])                  # light grey basemap (I2 of day t)

# ============ panel titles
text("Panel Titles", 1.2, 96.3, "(a)  Overall architecture", size=TITLE, weight="bold", ha="left")
text("Panel Titles", 1.2, 30.1, "(b)  Spatial graph construction and terrain-gated aggregation",
     size=TITLE, weight="bold", ha="left")

# ============ lanes (y extents)
LANE = dict(AF=(78.2, 91.0), BA=(62.6, 75.4), FF=(35.0, 59.6))
YF_AF, YF_BA = 76.8, 61.1                     # F wires run in the gaps between lanes
yc = {k: (a + b) / 2 for k, (a, b) in LANE.items()}

# ============ Inputs: VIIRS stack X (four of the L daily images, latest in front)
cw = ch = 9.8
sk, ox_, oy_ = 1.2, 2.1, 2.0
for n, k in enumerate([0, 3, 6, 9]):                     # back (oldest) to front (latest)
    o = 3 - n
    card("Inputs", false_colour(D["win"], k), 2.0 + o * ox_, 65.6 + o * oy_, cw, ch, sk, 0.9,
         ENC["dark"], ENC["light"], z=1.5 + n * 0.1)
back_x, back_top = 2.0 + 3 * ox_, 65.6 + 3 * oy_ + ch + sk
text("Mathematical Labels", 2.0 + cw / 2, 63.9, "$X_t$", size=MOD)
text("Mathematical Labels", back_x + cw / 2 + 0.6, back_top + 2.0, "$X_{t-L+1}$", size=ANN)
wire([(21.2, 72.4), (16.6, 68.9)], color=INK2, lw=LW2, g="Inputs")            # time axis -> latest day
text("Inputs", 19.0, 67.6, "Time", size=DIM, color=INK2, ha="left")
text("Mathematical Labels", 1.4, 92.0, r"$X\in\mathbb{R}^{L\times 8\times H\times W}$", size=ANN, ha="left")
text("Mathematical Labels", 1.4, 88.7, r"$L\in\{1,2,3,5,8,10\}$", size=DIM, ha="left", color=INK2)

# ============ Inputs: static layers S
st = D["static"]
elev = st[0][cr]
hs = hillshade(elev)
tint = ramp(TEAL, "t")(0.15 + 0.55 * stretch(elev))[..., :3]
elev_rgb = np.clip(tint * (0.55 + 0.55 * hs[..., None]), 0, 1)
slope_rgb = mc.LinearSegmentedColormap.from_list("s", ["#FFFFFF", "#9AA6B4", "#2E3A48"])(stretch(st[1][cr], 1, 99))[..., :3]
lc = np.rint(st[2][cr] * 17).astype(int)
lc_rgb = np.ones(lc.shape + (3,))
for k, c in LANDCOVER.items():
    lc_rgb[lc == k] = mc.to_rgb(c)
sw = 6.9
for n, (arr, lab) in enumerate([(elev_rgb, "$e$"), (slope_rgb, r"$\theta$"), (lc_rgb, "LC")]):
    x0 = 1.8 + n * (sw + 0.9)
    card("Inputs", arr, x0, 45.5, sw, sw, 0.8, 0.0, TEAL["dark"], TEAL["light"], z=1.5)
    text("Inputs", x0 + sw / 2, 43.6, lab, size=ANN, color=INK)
text("Inputs", 1.6, 55.4, "Static layers $S$", size=ANN, ha="left")

# ============ Shared encoder input U (channel bar; hatched = zero padding when L < 10)
bx, bw, by0, by1 = 26.4, 3.4, 51.0, 82.0
segs = [("pad", 24, NEUT), ("X", 56, ENC["main"]), ("S", 3, TEAL["main"]), ("max", 8, ENC["mid"]),
        ("mean", 8, ENC["light"])]
hh = {n: max((by1 - by0) * v / 99, 1.6) for n, v, _ in segs}
k_ = (by1 - by0) / sum(hh.values())
seg_y, y = {}, by1
for name, v, c in segs:
    h_ = hh[name] * k_
    seg_y[name] = (y - h_, y)
    if name == "pad":
        rbox("Shared Encoder", bx, y - h_, bw, h_, "white", r=0, z=2)
        for yy in np.arange(y - h_ + 0.2, y + bw, 1.1):
            pts = np.array([[bx, yy], [bx + bw, yy - bw]])
            if pts[1, 1] < y - h_:
                pts[1] = [bx + (yy - (y - h_)), y - h_]
            if pts[0, 1] > y:
                pts[0] = [bx + (yy - y), y]
            path("Shared Encoder", pts, ARW2, 0.3, z=2.1)
    else:
        rbox("Shared Encoder", bx, y - h_, bw, h_, c, ec="white", lw=0.3, r=0, z=2)
    y -= h_
poly("Shared Encoder", [(bx, by0), (bx + bw, by0), (bx + bw, by1), (bx, by1)], ec=ENC["dark"], lw=0.5, z=2.2)
text("Shared Encoder", bx + bw / 2, sum(seg_y["X"]) / 2, r"$\mathrm{LeftPad}_{80}(X)$", size=DIM, color="white",
     rotation=90)
text("Mathematical Labels", bx + bw / 2, by1 + 1.9, "$U$", size=MOD)
text("Shared Encoder", bx + bw / 2, by0 - 1.6, "99", size=DIM, color=INK2)

# ============ U-Net (2.5D feature maps; two conv units per block)
levels = [(256, 24, 81.0, 11.0), (128, 32, 67.6, 8.4), (64, 48, 55.8, 6.2), (32, 64, 46.6, 4.6)]
ex_ = [33.6, 38.8, 43.8, 48.6]
dx_ = [56.0, 61.2, 66.2]                         # decoder at 1/4, 1/2, full resolution
kt, DEPTH = 0.034, 0.42                          # slab thickness per channel (mm), depth / height
enc_geo, dec_geo = [], {}
for k, (res, c, yc_, h) in enumerate(levels):
    t = kt * c
    for u in range(2):
        dxp, dyp = box3d("Shared Encoder", ex_[k] + u * (t + 0.22), yc_ - h / 2, t, h, DEPTH * h,
                         ENC["mid"], ENC["light"], ENC["main"], ENC["dark"], z=2 + k * 0.01)
    enc_geo.append(dict(x=ex_[k], right=ex_[k] + 2 * t + 0.22, y=yc_, h=h, dx=dxp, dy=dyp))
for j, k in enumerate([2, 1, 0]):
    res, c, yc_, h = levels[k]
    t = kt * c
    for u in range(2):
        dxp, dyp = box3d("Shared Decoder", dx_[j] + u * (t + 0.22), yc_ - h / 2, t, h, DEPTH * h,
                         ENC["light"], "#F6F9FC", ENC["mid"], ENC["main"], z=2 + k * 0.01)
    dec_geo[k] = dict(x=dx_[j], right=dx_[j] + 2 * t + 0.22, y=yc_, h=h, dx=dxp, dy=dyp)
for k in range(3):                                # 2 x 2 average pooling
    a, b = enc_geo[k], enc_geo[k + 1]
    wire([(a["x"] + 1.0, a["y"] - a["h"] / 2 - 0.3), (b["x"] + 0.4, b["y"] + b["h"] / 2 + 0.5)], color=ENC["dark"], lw=LW2)
dl = [enc_geo[3]] + [dec_geo[k] for k in (2, 1, 0)]
for k in range(3):                                # bilinear upsampling
    a, b = dl[k], dl[k + 1]
    wire([(a["right"] + a["dx"] * 0.4, a["y"] + a["h"] / 2 + a["dy"] * 0.4 + 0.2),
          (b["x"] - 0.1, b["y"] - b["h"] / 2 + 0.2)], color=ENC["dark"], lw=LW2)
for k in range(3):                                # same-scale skips, concatenated in the decoder
    a, b = enc_geo[k], dec_geo[k]
    yy = a["y"] - a["h"] * 0.18
    wire([(a["right"] + a["dx"] + 0.3, yy), (b["x"] - 0.2, yy)], color=ENC["mid"], lw=LW2, ls=(0, (2.2, 1.4)))
    res, c = levels[k][:2]
    if k < 2:
        text("Shared Encoder", (a["right"] + a["dx"] + b["x"]) / 2, yy + 1.5, f"{res}$^2$/{c}", size=DIM, color=INK2)
a = enc_geo[2]
text("Shared Encoder", (a["x"] + a["right"] + a["dx"]) / 2 + 0.6, a["y"] + a["h"] / 2 + a["dy"] + 1.3, "64$^2$/48",
     size=DIM, color=INK2)
a = enc_geo[3]
text("Shared Encoder", (a["x"] + a["right"] + a["dx"]) / 2, a["y"] - a["h"] / 2 - 1.5, "32$^2$/64", size=DIM, color=INK2)
for k in (2, 3):                                  # gated residual using only the same position
    a = enc_geo[k]
    cx, cy, r = a["x"] - 2.3, a["y"] + 0.2, 1.05
    th = np.linspace(np.radians(30), np.radians(330), 40)
    pts = np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]
    path("Shared Encoder", pts, ENC["dark"], 0.55, z=3)
    head("Shared Encoder", pts[-1] + (pts[-1] - pts[-2]) * 2.2, pts[-1] - pts[-2], ENC["dark"], 0.9, z=3.1)
    circle("Shared Encoder", cx - r, cy, 0.62, "white", ec=ENC["dark"], lw=0.45, z=3.2)
    text("Mathematical Labels", cx - r, cy - 0.05, r"$\sigma$", size=7, color=ENC["dark"])
e0 = dec_geo[0]
fx = e0["right"] + e0["dx"]
text("Mathematical Labels", fx - 0.6, e0["y"] + e0["h"] / 2 + e0["dy"] + 1.6, "$F$", size=MOD + 0.5)
text("Shared Encoder", 52.6, 89.4, "Shared", size=MOD, color=ENC["dark"])
text("Shared Encoder", 52.6, 86.2, "encoder–decoder", size=MOD, color=ENC["dark"])
# inputs -> U -> stem
wire([(back_x + cw + 1.4, 77.0), (bx - 0.1, 77.0)], color=ARW, lw=LW)
yS = sum(seg_y["S"]) / 2
wire([(1.8 + 2 * (sw + 0.9) + sw + 0.4, 49.6), (bx - 0.1, yS)], color=ARW, lw=LW)
wire([(bx + bw + 0.1, 77.0), (ex_[0] - 0.2, 77.0)], color=ARW, lw=LW)

# ============ F bus to the three lanes
FB = 74.4
fy = e0["y"] + 1.0
path("Connectors", [(fx + 0.2, fy), (FB, fy), (FB, YF_BA)], ENC["main"], LW)
dot(FB, YF_AF, ENC["main"])
dot(FB, YF_BA, ENC["main"])

# ============ Graph evidence cells (computed from X and S only)
EX0, EX1 = 78.2, 107.6
SP = 76.5                                         # X spine
cells = dict(AF=(LANE["AF"][0] + 0.2, LANE["AF"][1]), BA=(LANE["BA"][0] + 0.2, LANE["BA"][1]),
             FF=(LANE["FF"][0] + 1.0, LANE["FF"][1]))
for k, (y0, y1) in cells.items():
    rbox("Graph Evidence", EX0, y0, EX1 - EX0, y1 - y0, TEAL["light"], ec=TEAL["mid"], lw=0.5, r=1.0, z=1)
text("Graph Evidence", (EX0 + EX1) / 2, 93.4, "Graph evidence", size=MOD, weight="bold", color=TEAL["dark"])
xb_y = 93.4
xs0 = back_x + cw + 0.9 + 0.3
path("Connectors", [(xs0, 79.6), (22.6, 79.6), (22.6, xb_y), (SP, xb_y)], TEAL["main"], LW)
vwire(SP, xb_y, yc["FF"] + 4.0, [YF_AF, YF_BA], TEAL["main"], LW)
for k in ("AF", "BA"):
    wire([(SP, yc[k] + 1.2), (EX0 - 0.05, yc[k] + 1.2)], color=TEAL["main"], lw=LW)
    dot(SP, yc[k] + 1.2, TEAL["main"])
wire([(SP, yc["FF"] + 4.0), (EX0 - 0.05, yc["FF"] + 4.0)], color=TEAL["main"], lw=LW)
text("Mathematical Labels", 49.0, xb_y + 1.5, "$X$", size=ANN, color=TEAL["dark"])
sb_y = 34.9
path("Connectors", [(1.8 + sw / 2, 45.4), (1.8 + sw / 2, sb_y), (EX0 + 1.4, sb_y)], TEAL["main"], LW)
wire([(EX0 + 1.4, sb_y), (EX0 + 1.4, cells["FF"][0] - 0.05)], color=TEAL["main"], lw=LW, size=0.9)
path("Connectors", [(1.8 + sw + 0.9 + sw / 2, 45.4), (1.8 + sw + 0.9 + sw / 2, sb_y)], TEAL["main"], LW)
dot(1.8 + sw + 0.9 + sw / 2, sb_y, TEAL["main"])
text("Mathematical Labels", 52.0, sb_y + 1.4, r"$e,\ \theta$", size=ANN, color=TEAL["dark"])

mx, msz = EX0 + 1.4, 9.0
# E_A: thermal contrast (Phi shown)
y0, y1 = cells["AF"]
text("Graph Evidence", EX0 + 1.4, y1 - 1.8, "Thermal contrast", size=ANN, weight="bold", color=AF["dark"], ha="left")
text("Mathematical Labels", EX0 + 24.0, y1 - 1.85, "$E_A$", size=MOD, color=AF["dark"], ha="left")
phi = D["ea"][4][cr]
tile("Graph Evidence", rgba(phi, ramp(AF, "a"), 0.0, np.percentile(phi, 99.7)), mx, y0 + 0.9, msz, msz * 0.95)
text("Mathematical Labels", mx + msz + 1.6, y0 + 6.0, r"$\Phi,\ C_A$", size=MOD, ha="left")
text("Mathematical Labels", mx + msz + 1.6, y0 + 2.4, r"$H^d,\ H^n,\ r_s$", size=DIM, ha="left", color=INK2)
# E_B: spectral contrast (signed, diverging), daytime I4 band shown
y0, y1 = cells["BA"]
text("Graph Evidence", EX0 + 1.4, y1 - 1.8, "Spectral contrast", size=ANN, weight="bold", color=BA["dark"], ha="left")
text("Mathematical Labels", EX0 + 24.4, y1 - 1.85, "$E_B$", size=MOD, color=BA["dark"], ha="left")
BAND_B = 3
det = ((D["eb"][BAND_B] - D["win"][-1, BAND_B]) / 0.5)[cr]          # X_t - M(X_t)
v = np.percentile(np.abs(det), 98.0)
div = mc.LinearSegmentedColormap.from_list("d", [BA["dark"], BA["mid"], "#FFFFFF", "#E9B86F", "#AF7022"])
tile("Graph Evidence", rgba(det, div, -v, v), mx, y0 + 0.9, msz, msz * 0.95)
text("Mathematical Labels", mx + msz + 1.6, y0 + 6.0, r"$X_t-\mathcal{M}(X_t)$", size=ANN, ha="left")
text("Graph Evidence", mx + msz + 1.6, y0 + 2.4, "signed", size=DIM, ha="left", color=INK2)
# E_G: terrain-gated aggregation (R and g shown)
y0, y1 = cells["FF"]
text("Graph Evidence", EX0 + 1.4, y1 - 1.8, "Terrain-gated", size=ANN, weight="bold", color=TEAL["dark"], ha="left")
text("Graph Evidence", EX0 + 1.4, y1 - 4.7, "aggregation", size=ANN, weight="bold", color=TEAL["dark"], ha="left")
text("Mathematical Labels", EX0 + 17.6, y1 - 4.75, "$E_G$", size=MOD, color=TEAL["dark"], ha="left")
Rm, gm = D["eg"][0][cr], D["gate"][cr]
tsz = 10.4
tile("Graph Evidence", rgba(Rm, ramp(FF, "f"), 0, max(Rm.max(), 1e-3)), mx, y0 + 6.6, tsz)
gate_cm = mc.LinearSegmentedColormap.from_list("gt", [TEAL["dark"], TEAL["main"], TEAL["mid"], TEAL["light"], "#FFFFFF"])
tile("Graph Evidence", rgba(gm, gate_cm, 0.3, 0.5), mx + tsz + 2.4, y0 + 6.6, tsz)
text("Mathematical Labels", mx + tsz / 2, y0 + 5.0, "$R$", size=ANN)
text("Mathematical Labels", mx + tsz * 1.5 + 2.4, y0 + 5.0, "$g$", size=ANN)
text("Mathematical Labels", (EX0 + EX1) / 2, y0 + 1.9, r"$[R,\ Q+g\,(\mathcal{M}(Q)-Q)]$", size=DIM)

# ============ AF and BA branches
WX, PX, CX, HX, SX, OX = 111.0, 117.6, 120.4, 124.0, 132.6, 141.2
OW = 11.0
TA, TB = 136.9, 138.5                             # taps of sigma(z_A), sigma(z_B) for the state P
for k, c, wl, cat, out, lab, name in [
        ("AF", AF, "$W_A$", r"$X_t,\ \Delta$", "A", "Active fire", "$A_t$"),
        ("BA", BA, "$W_B$", r"$X^{\max},\ X^{\mathrm{mean}}$", "B", "Burned area", "$B_t$")]:
    g, y = f"{k} Branch", yc[k]
    wire([(EX1 + 0.1, y), (WX - 2.25, y)], color=c["main"], lw=LW)
    wbox(g, WX, y, wl, c)
    wire([(WX + 2.2, y), (PX - 1.3, y)], color=c["main"], lw=LW)
    oplus(g, PX, y, c["dark"])
    wire([(FB, YF_AF if k == "AF" else YF_BA), (PX, YF_AF if k == "AF" else YF_BA), (PX, y - 1.3)], color=ENC["main"], lw=LW)
    wire([(PX + 1.3, y), (CX - 0.05, y)], color=c["main"], lw=LW)
    concat_bar(g, CX, y, 6.0, [c["mid"], NEUT, "#E1E6EC"])
    wire([(CX + 0.65, y + 6.2), (CX + 0.65, y + 3.05)], color=ARW2, lw=LW2)
    text("Mathematical Labels", CX + 1.8, y + 5.0, cat, size=DIM, ha="left", color=INK2)
    wire([(CX + 1.35, y), (HX - 0.1, y)], color=c["main"], lw=LW)
    head_block(g, HX, y, c, "$f_" + k[0] + "$")
    circle(g, SX, y, 1.15, "white", ec=c["dark"], lw=0.6, z=3)
    text("Mathematical Labels", SX, y - 0.05, r"$\sigma$", size=ANN, color=c["dark"])
    wire([(HX + 4.6, y), (SX - 1.2, y)], color=c["main"], lw=LW)
    wire([(SX + 1.15, y), (OX - 0.1, y)], color=c["main"], lw=LW)
    tile("Prediction Outputs", overlay(base, prob[out], ramp(c, out)), OX, y - OW / 2, OW, ec=c["main"], lw=0.6)
    text("Prediction Outputs", OX + OW + 1.6, y + 1.7, lab, size=MOD, color=c["dark"], ha="left", weight="bold")
    text("Mathematical Labels", OX + OW + 1.6, y - 2.0, name, size=MOD + 0.5, ha="left")

# ============ state conditioning: P = [sigma(z_A), sigma(z_B)], its 9 x 9 maximum, W_P (3 x 3)
ys, psz = 55.6, 4.0
P0 = 136.3
vwire(TA, yc["AF"], ys + psz / 2 + 0.05, [yc["BA"]], AF["main"], LW2, g="State Conditioning", arrow=True)
wire([(TB, yc["BA"]), (TB, ys + psz / 2 + 0.85)], color=BA["main"], lw=LW2, g="State Conditioning")
dot(TA, yc["AF"], AF["main"])
dot(TB, yc["BA"], BA["main"])
blank = np.ones_like(base)
pool = lambda p: TF.max_pool2d(torch.from_numpy(p)[None, None], 9, 1, 4)[0, 0].numpy()
tile("State Conditioning", overlay(blank, prob["B"], ramp(BA, "b")), P0 + 1.0, ys - psz / 2 + 0.8, psz, ec=BA["main"])
tile("State Conditioning", overlay(blank, prob["A"], ramp(AF, "a")), P0, ys - psz / 2, psz, ec=AF["main"])
text("Mathematical Labels", P0 - 0.9, ys - 0.2, "$P$", size=ANN, ha="right")
M0 = P0 + psz + 4.2
wire([(P0 + psz + 1.2, ys), (M0 - 0.1, ys)], color=ARW, lw=LW2)
tile("State Conditioning", overlay(blank, pool(prob["B"]), ramp(BA, "b")), M0 + 1.0, ys - psz / 2 + 0.8, psz, ec=BA["main"])
tile("State Conditioning", overlay(blank, pool(prob["A"]), ramp(AF, "a")), M0, ys - psz / 2, psz, ec=AF["main"])
text("Mathematical Labels", M0 + psz / 2 + 0.5, ys + 3.9, r"$\mathrm{MaxPool}_9$", size=DIM, color=INK2)
CB = M0 + psz + 2.6
wire([(M0 + psz + 1.2, ys), (CB - 0.05, ys)], color=ARW, lw=LW2)
path("State Conditioning", [(P0 + psz / 2, ys - psz / 2 - 0.05), (P0 + psz / 2, ys - 3.7), (CB + 0.65, ys - 3.7),
                            (CB + 0.65, ys - 2.9)], ARW, LW2)
head("State Conditioning", (CB + 0.65, ys - 2.0), (0, 1), ARW, 0.9)
concat_bar("State Conditioning", CB, ys, 4.0, [AF["mid"], BA["mid"], AF["light"], BA["light"]])
WPX = CB + 6.2
wire([(CB + 1.35, ys), (WPX - 2.25, ys)], color=ARW, lw=LW2)
wbox("State Conditioning", WPX, ys, "$W_P$", dict(main=ARW, dark=INK))
text("State Conditioning", WPX + 0.9, ys - 3.4, "3×3", size=DIM, color=INK2, ha="left")

# ============ FFPM branch: F_G = kappa([F, Delta]) + W_P * [P, MaxPool9(P)] + W_G E_G
g, y = "FFPM Branch", 49.6
wire([(EX1 + 0.1, y), (WX - 2.25, y)], color=FF["main"], lw=LW)
wbox(g, WX, y, "$W_G$", FF)
wire([(WX + 2.2, y), (PX - 1.3, y)], color=FF["main"], lw=LW)
oplus(g, PX, y, FF["dark"])
KY = ys
wire([(PX, YF_BA), (PX, KY + 1.75)], color=ENC["main"], lw=LW)
dot(PX, YF_BA, ENC["main"])
wbox(g, PX, KY, r"$\kappa$", ENC, w=3.6, h=3.4)
wire([(PX - 4.3, KY), (PX - 1.85, KY)], color=ARW2, lw=LW2)
text("Mathematical Labels", PX - 4.8, KY, r"$\Delta$", size=DIM, color=INK2, ha="right")
wire([(PX, KY - 1.7), (PX, y + 1.3)], color=ENC["main"], lw=LW)
S2 = WPX
wire([(PX + 1.3, y), (S2 - 1.3, y)], color=FF["main"], lw=LW)
oplus(g, S2, y, FF["dark"])
wire([(WPX, ys - 1.75), (WPX, y + 1.3)], color=ARW, lw=LW2)
HG = S2 + 4.2
wire([(S2 + 1.3, y), (HG - 0.1, y)], color=FF["main"], lw=LW)
head_block(g, HG, y, FF, "")
text("Mathematical Labels", HG + 5.4, y + 3.0, "$f_G$", size=MOD, color=FF["dark"], ha="left")
text("Mathematical Labels", S2 + 2.5, y - 2.0, "$F_G$", size=DIM, color=FF["dark"])
# five daily increments, predicted in parallel by one head
GW, GG = 8.6, 1.75
gx0 = W - 1.0 - 5 * GW - 4 * GG
gy0 = LANE["FF"][0] + 1.8
bus = gy0 + GW + 2.0
jx = HG + 6.8
path(g, [(HG + 4.6, y), (jx, y), (jx, bus)], FF["main"], LW)
path(g, [(gx0 + GW / 2, bus), (gx0 + 4 * (GW + GG) + GW / 2, bus)], FF["main"], LW)
dot(jx, bus, FF["main"])
for k in range(5):
    x0 = gx0 + k * (GW + GG)
    wire([(x0 + GW / 2, bus), (x0 + GW / 2, gy0 + GW + 0.05)], color=FF["main"], lw=LW2)
    tile("Prediction Outputs", overlay(base, prob[f"G{k + 1}"], ramp(FF, f"g{k}")), x0, gy0, GW, ec=FF["main"], lw=0.6)
    text("Mathematical Labels", x0 + GW / 2, gy0 - 1.75, f"$G_{{t+{k + 1}}}$", size=DIM, color=INK)
text("Prediction Outputs", gx0 - 1.4, gy0 + GW / 2 + 1.7, "Daily new", size=MOD, color=FF["dark"], ha="right", weight="bold")
text("Prediction Outputs", gx0 - 1.4, gy0 + GW / 2 - 1.7, "burned area", size=MOD, color=FF["dark"], ha="right", weight="bold")


# ================================================================ panel (b)
# ---- b1 pixel neighbourhood
text("Spatial Graph", 2.0, 26.0, "Pixel neighborhood $N_i$", size=MOD, ha="left", color=INK)
cs = 3.4
gx, gy = 3.0, 5.4
for r in range(5):
    for c in range(5):
        inside = 1 <= r <= 3 and 1 <= c <= 3
        rbox("Spatial Graph", gx + c * cs, gy + r * cs, cs, cs, TEAL["light"] if inside else "white",
             ec=BORDER, lw=0.4, r=0, z=1)
poly("Spatial Graph", [(gx + cs, gy + cs), (gx + 4 * cs, gy + cs), (gx + 4 * cs, gy + 4 * cs), (gx + cs, gy + 4 * cs)],
     ec=TEAL["main"], lw=0.8, z=1.2)
ci = np.array([gx + 2.5 * cs, gy + 2.5 * cs])
for r in range(1, 4):
    for c in range(1, 4):
        p = np.array([gx + (c + 0.5) * cs, gy + (r + 0.5) * cs])
        if (r, c) != (2, 2):
            u = (ci - p) / np.hypot(*(ci - p))
            wire([p + u * 0.55, ci - u * 0.95], color=TEAL["main"], lw=0.5, g="Spatial Graph", size=0.8)
            circle("Spatial Graph", *p, 0.5, "white", ec=TEAL["dark"], lw=0.5, z=3)
circle("Spatial Graph", *ci, 0.75, TEAL["dark"], z=3)
th = np.linspace(np.radians(-60), np.radians(240), 30)
loop = np.c_[ci[0] + 0.8 * np.cos(th), ci[1] + 1.45 + 0.7 * np.sin(th)]
path("Spatial Graph", loop, TEAL["main"], 0.5, z=2.5)
head("Spatial Graph", loop[-1] + (loop[-1] - loop[-2]) * 1.5, loop[-1] - loop[-2], TEAL["main"], 0.7)
text("Mathematical Labels", ci[0] + 1.1, ci[1] - 1.0, "$i$", size=DIM, color=TEAL["dark"])
text("Mathematical Labels", 21.6, 17.4, r"$\mathcal{M}_i(x)=\dfrac{1}{|N_i|}\sum_{j\in N_i} x_j$", size=ANN, ha="left")
text("Spatial Graph", 21.6, 10.9, "3×3 window incl. $i$,", size=DIM, ha="left", color=INK2)
text("Spatial Graph", 21.6, 7.9, "inside the image", size=DIM, ha="left", color=INK2)

# ---- b2 block heat state
text("Spatial Graph", 44.2, 26.0, "Block heat state", size=MOD, ha="left", color=INK)
hv = D["heat"]
best, pick = -1.0, (0, 0)        # 8 x 8, 4-aligned patch whose 2 x 2 block maxima differ along both axes
for r in range(0, 248, 4):
    for c in range(0, 248, 4):
        p_ = hv[r:r + 8, c:c + 8]
        b_ = p_.reshape(2, 4, 2, 4).max((1, 3))
        if b_.max() > 0.85 and b_.min() < 0.15 and np.abs(np.diff(b_, axis=0)).max() > 0.4 \
                and np.abs(np.diff(b_, axis=1)).max() > 0.4 and (b_ > 0.5).sum() in (1, 3):
            if p_.std() > best:
                best, pick = p_.std(), (r, c)
patch = hv[pick[0]:pick[0] + 8, pick[1]:pick[1] + 8]
blk = patch.reshape(2, 4, 2, 4).max((1, 3))
hcm = ramp(AF, "h")
gs = 1.6
hx, hy = 44.6, 5.0
tile("Spatial Graph", rgba(patch, hcm, 0, 1), hx, hy, 8 * gs)
for q in (1, 2, 3, 5, 6, 7):
    path("Spatial Graph", [(hx + q * gs, hy), (hx + q * gs, hy + 8 * gs)], "white", 0.3, z=1.7)
    path("Spatial Graph", [(hx, hy + q * gs), (hx + 8 * gs, hy + q * gs)], "white", 0.3, z=1.7)
path("Spatial Graph", [(hx + 4 * gs, hy), (hx + 4 * gs, hy + 8 * gs)], INK, 0.7, z=1.8)
path("Spatial Graph", [(hx, hy + 4 * gs), (hx + 8 * gs, hy + 4 * gs)], INK, 0.7, z=1.8)
text("Mathematical Labels", hx + 4 * gs, hy - 1.9, "$H_s$", size=ANN)
bx2 = hx + 8 * gs + 8.6
wire([(hx + 8 * gs + 0.7, hy + 4 * gs), (bx2 - 0.6, hy + 4 * gs)], color=ARW, lw=LW2, g="Spatial Graph")
text("Spatial Graph", hx + 8 * gs + 4.3, hy + 4 * gs + 1.5, "4×4 max", size=DIM, color=INK2)
bs = 4.6
for r in range(2):
    for c in range(2):
        circle("Spatial Graph", bx2 + (c + 0.5) * bs, hy + 4 * gs + (0.5 - r) * bs, 1.6,
               mc.to_hex(hcm(blk[r, c])), ec=INK, lw=0.5, z=3)
text("Mathematical Labels", bx2 + bs, hy - 1.9, "$h_s$", size=ANN)
rx = bx2 + 2 * bs + 8.4
wire([(bx2 + 2 * bs + 0.6, hy + 4 * gs), (rx - 0.7, hy + 4 * gs)], color=ARW, lw=LW2, g="Spatial Graph")
text("Spatial Graph", bx2 + 2 * bs + 4.2, hy + 4 * gs + 1.5, "bilinear", size=DIM, color=INK2)
up = TF.interpolate(torch.from_numpy(blk)[None, None].float(), size=(32, 32), mode="bilinear", align_corners=False)[0, 0].numpy()
tile("Spatial Graph", rgba(up, hcm, 0, 1), rx, hy, 8 * gs)
text("Mathematical Labels", rx + 4 * gs, hy - 1.9, "$R$", size=ANN)
text("Spatial Graph", rx + 8 * gs + 1.4, hy + 9.6, "$R$: $h_t$, 3-day mean,", size=DIM, ha="left", color=INK2)
text("Spatial Graph", rx + 8 * gs + 1.4, hy + 6.8, "history mean, max", size=DIM, ha="left", color=INK2)
text("Spatial Graph", rx + 8 * gs + 1.4, hy + 2.6, "$Q$ from $u_t=h_t(1-h_t)$", size=DIM, ha="left", color=INK2)

# ---- b3 + b4 terrain gate and gated aggregation, flat vs rugged (real 3 x 3 windows of this scene)
TG0 = 119.0
text("Terrain Gate", TG0, 26.0, "Terrain gate and gated aggregation", size=MOD, ha="left", color=INK)
text("Mathematical Labels", TG0, 21.9, r"$g_i=0.5\,\exp\!\left(-8\,|e_i-\mathcal{M}_i(e)|-|\theta_i-\mathcal{M}_i(\theta)|\right)$",
     size=DIM, ha="left")
e_n, gfull = D["static"][0], D["gate"]
inner = gfull[1:-1, 1:-1]
fl = np.unravel_index(np.argmax(inner), inner.shape)
rg = np.unravel_index(np.argmin(inner), inner.shape)
cases = [("flat", (fl[0] + 1, fl[1] + 1)), ("rugged", (rg[0] + 1, rg[1] + 1))]
zs = 5.6 / max(np.ptp(e_n[r - 1:r + 2, c - 1:c + 2]) for _, (r, c) in cases)   # common vertical scale
for n, (nm, (r, c)) in enumerate(cases):
    yb = 13.6 - n * 9.8
    win = e_n[r - 1:r + 2, c - 1:c + 2]
    gval = gfull[r, c]
    ox, oy = TG0 + 0.6, yb
    u, vv = np.array([1.5, -0.5]), np.array([1.1, 0.72])
    for i in range(3):                                      # back row first
        for j in range(3):
            hgt = 0.7 + (win[i, j] - win.min()) * zs
            p = np.array([ox, oy]) + j * u + (2 - i) * vv
            top = [q + np.array([0, hgt]) for q in (p, p + u, p + u + vv, p + vv)]
            centre = (i, j) == (1, 1)
            fcol = np.array(mc.to_rgb(TEAL["main"] if centre else TEAL["mid"]))
            zz = 2 + i * 0.01 - j * 0.001
            poly("Terrain Gate", [p, p + u, top[1], top[0]], fc=mc.to_hex(fcol * 0.85), ec="white", lw=0.25, z=zz)
            poly("Terrain Gate", [p + u, p + u + vv, top[2], top[1]], fc=mc.to_hex(fcol * 0.7), ec="white", lw=0.25, z=zz)
            poly("Terrain Gate", top, fc=TEAL["main"] if centre else TEAL["light"], ec=TEAL["dark"], lw=0.3, z=zz + 0.0005)
    ay = yb + 1.6
    wire([(TG0 + 10.4, ay), (TG0 + 21.4, ay)], color=TEAL["main"], lw=LW2, g="Terrain Gate")
    text("Mathematical Labels", TG0 + 15.9, ay + 1.7, rf"$g_i={gval:.2f}$", size=ANN, color=TEAL["dark"])
    text("Terrain Gate", TG0 + 15.9, ay - 1.6, nm, size=DIM, color=INK2)
    sx0, sy0, sp = TG0 + 24.0, ay - 2.6, 2.6          # star graph, edge width proportional to g_i/|N_i|
    cc = np.array([sx0 + sp, sy0 + sp])
    wdt = 4.4 * gval
    for a_ in range(3):
        for b_ in range(3):
            p = np.array([sx0 + b_ * sp, sy0 + a_ * sp])
            if (a_, b_) != (1, 1):
                uu = (cc - p) / np.hypot(*(cc - p))
                path("Terrain Gate", [p + uu * 0.5, cc - uu * 0.75], TEAL["main"], wdt, z=2)
                circle("Terrain Gate", *p, 0.45, "white", ec=TEAL["dark"], lw=0.45, z=3)
    circle("Terrain Gate", *cc, 0.72, TEAL["dark"], z=3)
    text("Mathematical Labels", sx0 + 2 * sp + 2.6, ay + 0.9, rf"$g_i/|N_i|={gval / 9:.3f}$", size=DIM, ha="left", color=INK2)
    text("Terrain Gate", sx0 + 2 * sp + 2.6, ay - 2.0, "on every incoming edge" if n == 0 else "", size=DIM, ha="left", color=INK2)

# ---------------------------------------------------------------- checks and export
def check_text():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in TEXTS:
        boxes.append((t.get_window_extent(r), t.get_text()))
        assert t.get_fontsize() >= 7 - 1e-6, (t.get_text(), t.get_fontsize())
    px = fig.dpi / 25.4
    bad = []
    for i in range(len(boxes)):
        a = boxes[i][0]
        if a.x0 < 0 or a.y0 < 0 or a.x1 > W * px + 0.5 or a.y1 > H * px + 0.5:
            bad.append(("outside", boxes[i][1]))
        for j in range(i + 1, len(boxes)):
            b = boxes[j][0]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 0.3 * px and oy > 0.3 * px:
                bad.append((boxes[i][1], boxes[j][1]))
    for b in bad:
        print("text overlap:", b)
    return bad


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    check_text()
    stem = out_dir / "Figure_02_architecture"
    fig.savefig(f"{stem}.svg", facecolor="white", metadata={"Creator": "matplotlib"})
    fig.savefig(f"{stem}.pdf", facecolor="white", metadata={"Creator": "matplotlib"})
    fig.savefig(f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(f"{stem}.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    print(f"figure {W:.0f} x {H:.0f} mm; flat g = {gfull[cases[0][1]]:.3f}, rugged g = {gfull[cases[1][1]]:.3f}; "
          f"heat patch at {pick}")
