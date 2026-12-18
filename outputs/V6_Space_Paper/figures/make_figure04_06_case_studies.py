"""Figures 4-6: case studies of UniFIRE-Graph (internal name V6 Space) on three test windows.

Each figure shows one test window (reference day t) of the 12 main test fires:
  columns: AF on day t, BA on day t, and the daily new burned area on days t+1 to t+5;
  rows:    VIIRS image, reference label, prediction (L = 10), agreement (L = 10), agreement (L = 1).
The predictions come from the validation-selected seed-42 checkpoint
(outputs/unified_wildfire_v6/selected/seed42.pt), run here on the packed TS-SatFire test events
(outputs/nrp_unified_wildfire_v1/input/events/*.zip). A pixel is positive when its logit >= 0, as in
the paper. IoU values printed in the panels are for the whole 256 x 256 window, not only the crop.
Images after day t are shown for reference; the model never sees them.
Grid: about 0.0034 deg (about 375 m north-south). Each crop is displayed with true proportions
(east-west cell width = 375 m x cos(latitude)), north up.
Outputs: Figure_0N_case_*.tiff (600 dpi, LZW, RGB), .pdf, .png. Size: CaGIS two-column width, 172 mm.
"""
import io
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "data_tools" / "nrp"))
from universal_v6 import Universal  # noqa: E402

EVENTS = ROOT / "outputs" / "nrp_unified_wildfire_v1" / "input" / "events"
CHECKPOINT = ROOT / "outputs" / "unified_wildfire_v6" / "selected" / "seed42.pt"
T, K, CELL_KM = 10, 5, 0.375

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold:italic"})
INK = "#191919"
# Text sizes at the 172 mm design width. LaTeX inserts the figure at \textwidth (34 pc = 143 mm), i.e. at
# 0.83 x, so 9 pt labels print at 7.5 pt and 8.5 pt notes at 7.1 pt; nothing in the figure is smaller.
FS_LABEL, FS_NOTE = 9.0, 8.5
# Agreement colors on black: CVD-checked (OKLab dE >= 26 between the three classes under protan,
# deutan and tritan simulation; contrast vs black 4.5, 13.5 and 6.5).
CORRECT, OVER, UNDER, MISSING = "#e6162d", "#ffc800", "#3a93e6", "#6e6e6e"

CASES = [   # label: corner of the agreement panels that holds the IoU box (chosen where the maps are empty)
    dict(num=4, name="case_active_fire", event="US_2021_CA3658211879520210912", anchor=23, label="bottom"),
    dict(num=5, name="case_unlabeled_scar", event="US_2021_CA3627811855020210815", anchor=11, label="top"),
    dict(num=6, name="case_cloud_inactive", event="US_2021_ID4558511544420210705", anchor=44, label="top"),
]


def load_event(event):
    with zipfile.ZipFile(EVENTS / f"{event}.zip") as z:
        return {n: np.load(io.BytesIO(z.read(n + ".npy"))) for n in ("image", "label", "static", "dates", "anchors")}


def target(labels, i):
    ba = labels[i:i + K + 1, 1].astype(bool)
    obs = labels[i:i + K + 1, 2].astype(bool)
    y = np.concatenate((labels[i, :2].astype(bool), ba[1:] & ~ba[:-1]))
    v = np.concatenate((obs[:1], obs[:1], obs[1:] & obs[:-1]))
    return y, v


def predict(model, d, i, L):
    x = torch.from_numpy(d["image"][i - T + 1:i + 1][-L:].astype("float32"))[None].cuda()
    s = torch.from_numpy(d["static"].astype("float32"))[None].cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return (model(x, s).float()[0] >= 0).cpu().numpy()


def iou(y, p, v):
    tp, fp, fn = (y & p & v).sum(), (~y & p & v).sum(), (y & ~p & v).sum()
    return (tp / (tp + fp + fn), False) if tp + fp + fn else (1.0, True)


def agreement(y, p, v):
    rgb = np.zeros(y.shape + (3,))
    for mask, color in ((y & p, CORRECT), (~y & p, OVER), (y & ~p, UNDER)):
        rgb[mask] = matplotlib.colors.to_rgb(color)
    rgb[~v] = matplotlib.colors.to_rgb(MISSING)
    return rgb


def crop_box(masks, coslat, margin=8, minimum=48):
    """Square crop (in km) around every labeled or predicted patch of at least 5 pixels."""
    union = np.zeros(masks[0].shape, bool)
    for m in masks:
        lab, n = ndimage.label(m)
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        union |= np.isin(lab, 1 + np.flatnonzero(sizes >= 5))
    rows, cols = np.nonzero(union)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    nr = max(r1 - r0 + 2 * margin, int(np.ceil((c1 - c0 + 2 * margin) * coslat)), minimum)
    nc = int(round(nr / coslat))
    if nc > 256:                      # keep the crop square in km when it reaches the window edge
        nc, nr = 256, int(round(256 * coslat))
    nr = min(nr, 256)
    rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
    rs = int(np.clip(rc - nr // 2, 0, 256 - nr))
    cs = int(np.clip(cc - nc // 2, 0, 256 - nc))
    return slice(rs, rs + nr), slice(cs, cs + nc)


def false_color(img, window_img):
    """M11 / I2 / I1 composite, 2-98 % stretch from the whole window."""
    stack = np.stack([img[5], img[1], img[0]], -1).astype(float)
    ref = np.stack([window_img[5], window_img[1], window_img[0]], -1).astype(float)
    lo, hi = np.percentile(ref, 2), np.percentile(ref, 98)
    return np.clip((stack - lo) / (hi - lo), 0, 1)


def outlined(ax, x, y, text, size=FS_NOTE, **kw):
    """White bold text with a black halo (labels on the image panels)."""
    t = ax.text(x, y, text, color="white", fontsize=size, fontweight="bold", transform=ax.transAxes, **kw)
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black")])
    return t


def boxed(ax, text, corner):
    """Dark bold text on a semi-opaque white box (IoU values on the agreement panels)."""
    va, ha = corner
    return ax.text(0.06 if ha == "left" else 0.94, 0.94 if va == "top" else 0.06, text, color=INK,
                   fontsize=FS_NOTE, fontweight="bold", ha=ha, va=va, linespacing=1.05, transform=ax.transAxes,
                   zorder=5, bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.25", fc="white", ec="none", alpha=0.9))


def pick_corner(mask, default, two_lines):
    """Corner for the IoU box: the figure's default corner if the box would cover no mapped pixel there,
    otherwise the corner where it covers the fewest (left corners first)."""
    nr, nc = mask.shape
    h, w = (0.42, 0.72) if two_lines else (0.26, 0.44)      # box extent incl. its offset, in panel fractions
    other = "bottom" if default == "top" else "top"
    best = None
    for corner in ((default, "left"), (other, "left"), (default, "right"), (other, "right")):
        rows = slice(0, int(np.ceil(h * nr))) if corner[0] == "top" else slice(int((1 - h) * nr), nr)
        cols = slice(0, int(np.ceil(w * nc))) if corner[1] == "left" else slice(int((1 - w) * nc), nc)
        n = int(mask[rows, cols].sum())
        if n == 0:
            return corner
        if best is None or n < best[0]:
            best = (n, corner)
    return best[1]


def draw(case, model):
    d = load_event(case["event"])
    a = case["anchor"]
    assert a in d["anchors"].tolist()
    lat = int(case["event"][10:15]) / 1000
    coslat = np.cos(np.radians(lat))
    day_t = date(1970, 1, 1) + timedelta(int(d["dates"][a]))
    y, v = target(d["label"], a)
    p10, p1 = predict(model, d, a, 10), predict(model, d, a, 1)
    rs, cs = crop_box(list(y) + list(p10) + list(p1), coslat)
    nr, nc = rs.stop - rs.start, cs.stop - cs.start
    extent = (0, nc * CELL_KM * coslat, 0, nr * CELL_KM)

    thermal = [d["image"][a + k, 3] * 60 + 280 for k in range(K + 1)]
    crops = np.concatenate([t[rs, cs].ravel() for t in thermal])
    vmin = 5 * np.floor(np.percentile(crops, 1) / 5)
    vmax = min(370, 5 * np.ceil(np.percentile(crops, 99.9) / 5))

    W = 172 / 25.4
    left, right, top, gap = 0.44, 0.74, 0.56, 0.035   # inches; margins sized for the 9 pt labels
    pw = (W - left - right - 6 * gap) / 7
    rows = 5
    legend_h = 0.36
    H = top + rows * pw + (rows - 1) * gap + legend_h
    fig = plt.figure(figsize=(W, H))

    def axis(r, c):
        x0 = left + c * (pw + gap)
        y0 = H - top - (r + 1) * pw - r * gap
        ax = fig.add_axes([x0 / W, y0 / H, pw / W, pw / H])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5); s.set_color("#7a7a7a")
        return ax

    # bold labels; \mathbf gives bold italic Arial for the variables (mathtext.bf above)
    titles = [r"AF, day $\mathbf{t}$", r"BA, day $\mathbf{t}$"] + [rf"Day $\mathbf{{t}}$+{k}" for k in range(1, K + 1)]
    row_names = ["VIIRS", "Reference", "Prediction\n" r"$\mathbf{L}$ = 10", "Agreement\n" r"$\mathbf{L}$ = 10",
                 "Agreement\n" r"$\mathbf{L}$ = 1"]
    scores, moved = {}, []
    for c in range(7):
        k = max(c - 1, 0)          # image day offset: AF and BA columns use day t
        for r in range(rows):
            ax = axis(r, c)
            if r == 0:
                if c == 1:
                    ax.imshow(false_color(d["image"][a][:, rs, cs], d["image"][a]), extent=extent, interpolation="nearest")
                    outlined(ax, 0.05, 0.05, "M11/I2/I1", va="bottom")
                else:
                    im = ax.imshow(thermal[k][rs, cs], cmap="inferno", vmin=vmin, vmax=vmax, extent=extent,
                                   interpolation="nearest")
                ax.set_title(titles[c], fontsize=FS_LABEL, fontweight="bold", color=INK, pad=4)
            elif r in (1, 2):
                img = (y if r == 1 else p10)[c][rs, cs].astype(float)
                rgb = np.stack([img] * 3, -1)
                rgb[~v[c][rs, cs]] = matplotlib.colors.to_rgb(MISSING)
                ax.imshow(rgb, extent=extent, interpolation="nearest")
            else:
                p = p10 if r == 3 else p1
                ax.imshow(agreement(y[c][rs, cs], p[c][rs, cs], v[c][rs, cs]), extent=extent, interpolation="nearest")
                value, empty = iou(y[c], p[c], v[c])
                scores[(r, c)] = value
                text = f"{100 * value:.0f}%" + ("\n(empty)" if empty else "")
                shown = (y[c] | p[c])[rs, cs] & v[c][rs, cs]
                corner = pick_corner(shown, case["label"], empty)
                if corner != (case["label"], "left"):
                    moved.append((row_names[r].replace("\n", " "), titles[c], corner))
                boxed(ax, text, corner)
            if c == 0:
                ax.set_ylabel(row_names[r], fontsize=FS_LABEL, fontweight="bold", color=INK, labelpad=3,
                              linespacing=1.15)
    # group header over the growth columns
    x0 = (left + 2 * (pw + gap)) / W
    x1 = (left + 6 * (pw + gap) + pw) / W
    yl = (H - top + 0.235) / H
    fig.add_artist(matplotlib.lines.Line2D([x0, x1], [yl, yl], color=INK, lw=0.6))
    fig.text((x0 + x1) / 2, yl + 0.03 / H, "Daily new burned area", ha="center", va="bottom", fontsize=FS_LABEL,
             fontweight="bold", color=INK)

    # scale bar and north arrow in the first image panel
    ax0 = fig.axes[0]
    width_km = extent[1]
    bar = 5 if width_km < 30 else 10
    x_start = 0.07 * width_km
    y_bar = 0.08 * extent[3]
    ax0.add_patch(Rectangle((x_start, y_bar), bar, 0.025 * extent[3], color="white", ec="black", lw=0.5))
    t = ax0.text(x_start, y_bar + 0.06 * extent[3], f"{bar} km", color="white", fontsize=FS_NOTE,
                 fontweight="bold", ha="left", va="bottom")
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black")])
    arrow = ax0.annotate("N", xy=(0.86, 0.94), xytext=(0.86, 0.68), xycoords="axes fraction", color="white",
                         fontsize=FS_NOTE, fontweight="bold", ha="center", va="center",
                         arrowprops=dict(arrowstyle="-|>", color="white", lw=1.0, mutation_scale=8))
    arrow.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black")])

    # colorbar for the brightness temperature row
    cb_ax = fig.add_axes([(left + 7 * pw + 6 * gap + 0.07) / W, (H - top - pw) / H, 0.08 / W, pw / H])
    cb = fig.colorbar(im, cax=cb_ax)
    cb.outline.set_linewidth(0.5)
    cb.set_ticks(np.arange(20 * np.ceil(vmin / 20), vmax + 0.1, 20))
    cb.ax.tick_params(labelsize=FS_NOTE, width=0.5, length=2.5, labelcolor=INK)
    cb.set_label("I4 (K)", fontsize=FS_NOTE, fontweight="bold", color=INK, labelpad=3)

    handles = [Patch(fc=CORRECT, label="Correct"), Patch(fc=OVER, label="Over-prediction"),
               Patch(fc=UNDER, label="Under-prediction")]
    if (~v[:, rs, cs]).any():
        handles.append(Patch(fc=MISSING, label="Not observed"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=FS_LABEL,
               handlelength=1.6, handleheight=1.0, columnspacing=2.2, handletextpad=0.6, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0))

    stem = f"Figure_{case['num']:02d}_{case['name']}"
    for ext in ("tiff", "pdf", "png"):
        kw = {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {"dpi": 600 if ext == "pdf" else 300}
        fig.savefig(HERE / f"{stem}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    Image.open(HERE / f"{stem}.tiff").convert("RGB").save(HERE / f"{stem}.tiff", compression="tiff_lzw", dpi=(600, 600))

    def comp(p):
        vals = [iou(y[c], p[c], v[c])[0] for c in range(7)]
        return (vals[0] + vals[1] + np.mean(vals[2:])) / 3
    print(f"{stem}: {case['event']} t={day_t} crop {nr}x{nc} px = {extent[3]:.1f} km N-S x {extent[1]:.1f} km E-W, "
          f"I4 range {vmin:.0f}-{vmax:.0f} K, seed-42 composite L10 {100 * comp(p10):.1f}% L1 {100 * comp(p1):.1f}%")
    print("   IoU L10:", [round(100 * scores[(3, c)], 1) for c in range(7)])
    print("   IoU L1: ", [round(100 * scores[(4, c)], 1) for c in range(7)])
    print("   truth px:", [int((y[c] & v[c]).sum()) for c in range(7)], " pred px L10:", [int((p10[c] & v[c]).sum()) for c in range(7)])
    print("   IoU boxes moved off the maps:", moved or "none")


def main():
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert ck["run_id"] == "42_space" and ck["epoch"] == 40
    model = Universal("space")
    model.load_state_dict(ck["model"], strict=True)
    model = model.cuda().eval()
    for case in CASES:
        draw(case, model)


if __name__ == "__main__":
    main()
