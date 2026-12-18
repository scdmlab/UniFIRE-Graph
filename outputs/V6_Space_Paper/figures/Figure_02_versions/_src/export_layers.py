import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 5)).replace("\\", "/")  # repository root
"""Split one Figure 2 version into PowerPoint-ready layers.

    python export_layers.py SCRIPT OUT_DIR TAG

SCRIPT is a Figure 2 script (the final make_figure02_architecture.py or a reconstructed draft round).
It is executed as if it lived in the figures folder (so it finds the event data) but without its export block.
Writes, for every named module group in drawing order:
  OUT_DIR/TAG_NN_<module>.svg : the module's shapes and maps, no text, transparent background;
                               maps that are sheared in the figure are resampled to upright RGBA rasters
                               (transparent outside the card), because PowerPoint does not shear pictures.
and OUT_DIR/TAG.json with the figure size and every label (string, size, colour, alignment, rotation,
weight, bounding box in mm with y up) of each module.
"""
import json
import sys
from pathlib import Path

import numpy as np

FIG = Path(_ROOT) / "outputs" / "V6_Space_Paper" / "figures"
src, out, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FIG))
g = {"__name__": "fig2_layers", "__file__": str(FIG / "make_figure02_architecture.py")}
exec(compile(src.read_text(encoding="utf-8"), str(FIG / "make_figure02_architecture.py"), "exec"), g)
ns = g["C"].__dict__ if "C" in g else g
fig, ax, G = ns["fig"], ns["ax"], ns["G"]
W, H = ns["W"], ns["H"]

from matplotlib import colors as mc
from matplotlib.image import AxesImage
from matplotlib.text import Text

RES = 40.0                                   # px per mm for resampled (sheared) maps


def warp(arr, p0, p1, p3):
    quad = np.array([p0, p1, p1 + p3 - p0, p3])
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    nx, ny = int(np.ceil((x1 - x0) * RES)), int(np.ceil((y1 - y0) * RES))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) / RES, y1 - (np.arange(ny) + 0.5) / RES)
    M = np.linalg.inv(np.c_[p1 - p0, p3 - p0])
    u = M[0, 0] * (X - p0[0]) + M[0, 1] * (Y - p0[1])
    v = M[1, 0] * (X - p0[0]) + M[1, 1] * (Y - p0[1])
    a = np.asarray(arr, float)
    if a.dtype.kind in "ui" or a.max() > 1.0 + 1e-6:
        a = a / 255.0
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    if a.shape[-1] == 3:
        a = np.concatenate([a, np.ones(a.shape[:2] + (1,))], -1)
    hs, ws = a.shape[:2]
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    o = a[np.clip(((1 - v) * hs).astype(int), 0, hs - 1), np.clip((u * ws).astype(int), 0, ws - 1)]
    o[~inside] = 0
    return np.clip(o, 0, 1), (x0, x1, y0, y1)


fig.patch.set_visible(False)
fig.canvas.draw()
rend = fig.canvas.get_renderer()
pxmm = fig.dpi / 25.4
groups = sorted(G.values(), key=lambda a: a.get_zorder())
orig = {id(gr): list(gr.items) for gr in groups}
n_sheared = 0
modules = []
for gr in groups:
    texts, shapes = [], []
    for a in sorted(gr.items, key=lambda a: a.get_zorder()):
        if isinstance(a, Text):
            if a.get_text() and a.get_visible():
                bb = a.get_window_extent(rend)
                texts.append(dict(s=a.get_text(), size=float(a.get_fontsize()), color=mc.to_hex(a.get_color()),
                                  ha=a.get_ha(), rot=float(a.get_rotation()),
                                  bold=a.get_fontweight() in ("bold", 700, "700"),
                                  bbox=[bb.x0 / pxmm, bb.y0 / pxmm, bb.x1 / pxmm, bb.y1 / pxmm]))
            continue
        if isinstance(a, AxesImage):
            M = (a.get_transform() - ax.transData).get_matrix()
            p0, p1, p3 = ((M @ np.array([u, v, 1.0]))[:2] for u, v in ((0, 0), (1, 0), (0, 1)))
            ex, ey = p1 - p0, p3 - p0
            src_arr = np.asarray(a.get_array())
            if abs(ex[1]) > 1e-9 or abs(ey[0]) > 1e-9:          # sheared: resample to an upright raster
                arr, ext = warp(src_arr, p0, p1, p3)
                n_sheared += 1
            else:                                               # upright: keep pixels, but repeat small maps
                rep = int(np.ceil(RES / (src_arr.shape[1] / abs(ex[0]))))   # so PowerPoint cannot blur them
                arr = np.repeat(np.repeat(src_arr, rep, 0), rep, 1) if rep > 1 else src_arr
                ext = (min(p0[0], p1[0]), max(p0[0], p1[0]), min(p0[1], p3[1]), max(p0[1], p3[1]))
            b = AxesImage(ax, interpolation="none", origin="upper")
            b.set_data(arr)
            b.set_extent(ext)
            b.set_transform(ax.transData)
            b.set_figure(fig)
            b.set_clip_on(False)
            b.set_zorder(a.get_zorder())
            a = b
        shapes.append(a)
    modules.append(dict(name=gr.name, shapes=shapes, texts=texts))

for k, m in enumerate(modules):
    for gr in groups:
        gr.items = []
    gr_m = groups[k]
    gr_m.items = m["shapes"]
    svg = None
    if m["shapes"]:
        svg = out / f"{tag}_{k + 1:02d}_{m['name'].replace(' ', '_')}.svg"
        fig.savefig(svg, transparent=True, metadata={"Creator": "matplotlib"})
    m["svg"] = str(svg) if svg else None
    m["n_shapes"] = len(m["shapes"])
    m["images"] = [i for i, a in enumerate(m["shapes"]) if isinstance(a, AxesImage)]
    m["dashed"] = [i for i, a in enumerate(m["shapes"]) if not isinstance(a, AxesImage)
                   and a.get_linestyle() not in ("-", "solid", None, "None", "none")]
    del m["shapes"]
for gr in groups:
    gr.items = orig[id(gr)]

json.dump(dict(tag=tag, width_mm=W, height_mm=H, modules=modules), open(out / f"{tag}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"{tag}: {W:.0f} x {H:.0f} mm, {len(modules)} modules, {sum(len(m['texts']) for m in modules)} labels, "
      f"{sum(m['n_shapes'] for m in modules)} shape artists, {n_sheared} sheared maps resampled")
