"""Shared drawing code for Figure 2 and its layout drafts (pure matplotlib).

setup(W, H) creates a figure in millimetres with the named groups used in the SVG
(Inputs, Shared Encoder, ..., Panel Titles). The primitives draw into those groups; place(dx, dy)
translates a component. finish() writes svg/pdf/png/tiff, and ppt_scene() writes a description of every
shape, text and image in drawing order for make_figure02_pptx.py, which rebuilds them as native
PowerPoint objects. Data and colour system: see make_figure02_architecture.py.
"""
import io
import json
import os
import sys
import zipfile
from contextlib import contextmanager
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

W = H = None                                 # mm, set by setup()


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
fig = ax = None
OFF = [0.0, 0.0]                             # translation applied by place()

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


GROUP_NAMES = ["Inputs", "Shared Encoder", "Shared Decoder", "Graph Evidence", "AF Branch", "BA Branch",
               "FFPM Branch", "State Conditioning", "Prediction Outputs", "Spatial Graph", "Terrain Gate",
               "Connectors", "Mathematical Labels", "Panel Titles"]
G = {}
TEXTS = []


def setup(width, height):
    """Create the figure (width x height mm, one data unit = 1 mm) and its named groups."""
    global fig, ax, W, H
    W, H = width, height
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_autoscale_on(False)
    ax.axis("off")
    G.clear()
    TEXTS.clear()
    for i, name in enumerate(GROUP_NAMES):
        G[name] = ax.add_artist(Group(name, 1 + i * 0.01 + (2 if name in ("Connectors",) else 0)
                                      + (3 if name in ("Mathematical Labels", "Panel Titles") else 0)))
    return fig, ax


@contextmanager
def place(dx, dy):
    """Draw a component translated by (dx, dy) mm."""
    old = OFF[:]
    OFF[0] += dx
    OFF[1] += dy
    try:
        yield
    finally:
        OFF[:] = old


def _o(pts):
    return np.asarray(pts, float) + np.array(OFF)


def text(g, x, y, s, size=ANN, color=INK, ha="center", va="center", weight="normal", z=5, **kw):
    x, y = x + OFF[0], y + OFF[1]
    t = Text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight,
             transform=ax.transData, **kw)
    pure_math = s.startswith("$") and s.endswith("$") and s.count("$") == 2
    (G["Mathematical Labels"] if pure_math else G[g]).add(t, z)
    TEXTS.append(t)
    return t


def poly(g, pts, fc="none", ec="none", lw=LWB, z=1, ls="-", alpha=1, joinstyle="miter"):
    p = mp.Polygon(_o(pts), closed=True, fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha,
                   transform=ax.transData, joinstyle=joinstyle)
    return G[g].add(p, z)


def rbox(g, x, y, w, h, fc, ec="none", lw=LWB, r=0.8, z=1, ls="-", alpha=1):
    p = mp.FancyBboxPatch((x + OFF[0], y + OFF[1]), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                          lw=lw, ls=ls, alpha=alpha, transform=ax.transData, mutation_aspect=1)
    p._ppt_r = r
    return G[g].add(p, z)


def circle(g, x, y, r, fc, ec="none", lw=LWB, z=2):
    return G[g].add(mp.Circle((x + OFF[0], y + OFF[1]), r, fc=fc, ec=ec, lw=lw, transform=ax.transData), z)


def path(g, pts, color=ARW, lw=LW, z=2, ls="-", capstyle="butt"):
    pts = _o(pts)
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
    p0, p1, p3 = (np.asarray(c, float) + np.array(OFF) for c in corners)
    ex, ey = p1 - p0, p3 - p0
    tr = Affine2D(np.array([[ex[0], ey[0], p0[0]], [ex[1], ey[1], p0[1]], [0, 0, 1]])) + ax.transData
    arr = np.asarray(arr, float)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.ones(arr.shape[:2] + (1,))], -1)
    im = AxesImage(ax, interpolation=interp, origin="upper")
    im.set_data(arr)
    im.set_extent((0, 1, 0, 1))
    im.set_transform(tr)
    im._ppt_corners = (p0, p1, p3)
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




# ---------------------------------------------------------------- export
def finish(stem):
    """Write stem.svg / .pdf (vector) and 600-dpi RGB .png / .tiff."""
    from PIL import Image
    fig.savefig(f"{stem}.svg", facecolor="white", metadata={"Creator": "matplotlib"})
    fig.savefig(f"{stem}.pdf", facecolor="white", metadata={"Creator": "matplotlib"})
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="white")
    rgb = Image.open(buf).convert("RGB")
    rgb.save(f"{stem}.png", dpi=(600, 600))
    rgb.save(f"{stem}.tiff", dpi=(600, 600), compression="tiff_lzw")


def _warp(arr, corners, res=24.0):
    """Resample an image mapped onto a parallelogram into an axis-aligned RGBA raster (transparent outside)."""
    p0, p1, p3 = (np.asarray(c, float) for c in corners)
    quad = np.array([p0, p1, p1 + p3 - p0, p3])
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    nx, ny = max(int(np.ceil((x1 - x0) * res)), 1), max(int(np.ceil((y1 - y0) * res)), 1)
    xs = x0 + (np.arange(nx) + 0.5) / res
    ys = y1 - (np.arange(ny) + 0.5) / res                       # raster row 0 = top
    X, Y = np.meshgrid(xs, ys)
    M = np.linalg.inv(np.c_[p1 - p0, p3 - p0])
    u = M[0, 0] * (X - p0[0]) + M[0, 1] * (Y - p0[1])
    v = M[1, 0] * (X - p0[0]) + M[1, 1] * (Y - p0[1])
    src = np.asarray(arr, float)
    if src.ndim == 2:
        src = np.repeat(src[..., None], 3, -1)
    if src.shape[-1] == 3:
        src = np.concatenate([src, np.ones(src.shape[:2] + (1,))], -1)
    hs, ws = src.shape[:2]
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    col = np.clip((u * ws).astype(int), 0, ws - 1)
    row = np.clip(((1 - v) * hs).astype(int), 0, hs - 1)
    out = src[row, col]
    out[~inside] = 0
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8), (x0, y0, x1, y1)


def _style(a):
    fc, ec = a.get_facecolor(), a.get_edgecolor()
    ls = a.get_linestyle()
    return dict(fc=[float(v) for v in fc], ec=[float(v) for v in ec], lw=float(a.get_linewidth()),
                dashed=ls not in ("-", "solid", None))


def ppt_scene(json_path, img_dir, prefix):
    """Every artist in drawing order (group by group), in mm with y up, for the PowerPoint rebuild."""
    from PIL import Image
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pxmm = fig.dpi / 25.4
    img_dir = Path(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    groups, n_img = [], 0
    for grp in sorted(G.values(), key=lambda g: g.get_zorder()):
        items = []
        for a in sorted(grp.items, key=lambda a: a.get_zorder()):
            if isinstance(a, Text):
                if not a.get_text():
                    continue
                bb = a.get_window_extent(rend)
                items.append(dict(kind="text", s=a.get_text(), size=float(a.get_fontsize()),
                                  color=mc.to_hex(a.get_color()), ha=a.get_ha(), rot=float(a.get_rotation()),
                                  bold=a.get_fontweight() in ("bold", 700),
                                  bbox=[bb.x0 / pxmm, bb.y0 / pxmm, bb.x1 / pxmm, bb.y1 / pxmm]))
            elif isinstance(a, AxesImage):
                raster, box = _warp(a.get_array(), a._ppt_corners)
                n_img += 1
                f = img_dir / f"{prefix}_img{n_img:02d}.png"
                Image.fromarray(raster, "RGBA").save(f)
                items.append(dict(kind="image", file=str(f), box=[float(v) for v in box]))
            elif isinstance(a, mp.FancyBboxPatch):
                items.append(dict(kind="rect", x=a.get_x(), y=a.get_y(), w=a.get_width(), h=a.get_height(),
                                  r=float(getattr(a, "_ppt_r", 0)), **_style(a)))
            elif isinstance(a, mp.Circle):
                items.append(dict(kind="oval", x=float(a.center[0]), y=float(a.center[1]), r=float(a.radius), **_style(a)))
            elif isinstance(a, mp.Polygon):
                xy = np.asarray(a.get_xy(), float)
                if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
                    xy = xy[:-1]
                items.append(dict(kind="poly", pts=xy.tolist(), closed=True, **_style(a)))
            elif isinstance(a, mp.PathPatch):
                items.append(dict(kind="poly", pts=np.asarray(a.get_path().vertices, float).tolist(), closed=False,
                                  **_style(a)))
            else:
                raise TypeError(type(a))
        groups.append(dict(name=grp.name, items=items))
    json.dump(dict(width_mm=W, height_mm=H, groups=groups), open(json_path, "w", encoding="utf-8"),
              ensure_ascii=False)
    return json_path
