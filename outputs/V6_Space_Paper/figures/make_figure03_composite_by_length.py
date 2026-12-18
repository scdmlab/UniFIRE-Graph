"""Figure 3: composite test IoU by history length for UniFIRE-Graph (internal name V6 Space) and all comparison models.

Data (split = test, three-seed mean composite IoU on the 12 main test fires):
  panels (a) and (b): outputs/unified_wildfire_v6_review/scores.csv
  panel (c):          outputs/unified_wildfire_ts3d/scores.csv (3D baselines retrained under the same protocol)
The V6 Space rows of the two files are checked to be identical.
Outputs: Figure_03_composite_by_length.tiff (600 dpi, LZW, RGB), .pdf (vector), .png (preview)
Size: CaGIS two-column width, 172 mm. LaTeX inserts it at \textwidth (143 mm, 0.83 x), so the 8.5-9 pt text here
prints at 7.1-7.5 pt. Each panel's legend sits below the panel, because the model names no longer fit inside.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
SCORES = HERE.parents[1] / "unified_wildfire_v6_review" / "scores.csv"
SCORES_3D = HERE.parents[1] / "unified_wildfire_ts3d" / "scores.csv"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
INK, INK2, GRID = "#191919", "#5c5c5c", "#e3e3e3"
LENGTHS = [1, 2, 3, 5, 8, 10]
KINDS_3D = ("unet3d", "attunet3d", "unetr3d", "swin3d")

# Within a panel, categorical slots are assigned in fixed order (Separate is neutral gray), and every
# model also has its own marker, so identity never rests on color alone. Panels (b) and (c) sit side by
# side and share their vertical scale, so they use disjoint slots; panel (c) reuses the first four slots
# of panel (a), with its own legend and markers, so no color-marker pair appears twice in the figure.
SPACE = ("space", "UniFIRE-Graph", INK, "o")
PANELS = [
    ("(a) Matched controls", (38.0, 45.0), range(38, 46, 1), [
        ("self", "UniFIRE-NoNeighbor", "#257de0", "s"),          # internal: V6 Self
        ("plain", "UniFIRE-Backbone", "#f47230", "D"),           # internal: V6 Plain
        ("pool", "UniFIRE-EqualNeighbor", "#00b894", "^"),       # internal: Pool
        ("conv", "UniFIRE-LearnedNeighbor", "#f2a600", "v"),     # internal: Conv
        ("noarrival", "UniFIRE-NoArrival", "#ee7fac", "P"),      # internal: Space without arrival
    ]),
    ("(b) 2D baselines and Separate", (25.0, 45.0), range(25, 46, 5), [
        ("unet", "U-Net-2D", "#008a17", "s"),
        ("convlstm", "ConvLSTM", "#6a4ce2", "D"),
        ("swinunetr", "SwinUNETR-2D", "#ec4647", "^"),
        ("separate", "Separate", "#8a8a8a", "X"),
    ]),
    ("(c) 3D baselines", (25.0, 45.0), range(25, 46, 5), [
        ("unet3d", "U-Net-3D", "#257de0", "p"),
        ("attunet3d", "Attention U-Net-3D", "#f47230", "h"),
        ("unetr3d", "UNETR-3D", "#00b894", "<"),
        ("swin3d", "SwinUNETR-3D", "#f2a600", ">"),
    ]),
]


def load(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["split"] == "test" and r["days"] != "mean"]
    return {(r["kind"], int(r["days"])): 100 * float(r["iou"]) for r in rows}


comp, comp3d = load(SCORES), load(SCORES_3D)
for d in LENGTHS:
    assert abs(comp[("space", d)] - comp3d[("space", d)]) < 1e-9, f"V6 Space differs between files at {d} days"
comp.update({k: v for k, v in comp3d.items() if k[0] in KINDS_3D})


def series(kind):
    return [comp[(kind, d)] for d in LENGTHS]


FS_TITLE, FS = 9.0, 8.5                    # pt at 172 mm (printed at 0.83 x: 7.5 and 7.1 pt)
W, H = 172 / 25.4, 104 / 25.4
fig, axes = plt.subplots(1, 3, figsize=(W, H))
fig.subplots_adjust(left=0.068, right=0.99, bottom=0.355, top=0.93, wspace=0.30)

for i, (ax, (title, ylim, yticks, models)) in enumerate(zip(axes, PANELS)):
    for z, (kind, label, color, marker) in enumerate(models + [SPACE]):
        is_space = kind == "space"
        ax.plot(LENGTHS, series(kind), color=color, lw=1.4 if is_space else 0.9, marker=marker,
                ms=4.2 if is_space else 3.6, mfc=color, mec="white", mew=0.5, zorder=3 + z,
                solid_joinstyle="round", solid_capstyle="round")
    ax.set_title(title, loc="left", fontsize=FS_TITLE, fontweight="bold", color=INK, pad=6)
    ax.set_xlim(0.4, 10.6)
    ax.set_xticks(LENGTHS)
    ax.set_ylim(*ylim)
    ax.set_yticks(list(yticks))
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=FS)
    ax.set_xlabel("History length (days)", fontsize=FS, color=INK)
    if i < 2:
        ax.set_ylabel("Composite IoU (%)", fontsize=FS, color=INK)
    handles = [Line2D([], [], color=c, lw=1.4 if k == "space" else 0.9, marker=m, ms=4.2 if k == "space" else 3.6,
                      mfc=c, mec="white", mew=0.5, label=lab) for k, lab, c, m in [SPACE] + models]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.03, -0.2), frameon=False, fontsize=FS,
              handlelength=1.8, handletextpad=0.6, borderaxespad=0.0, borderpad=0.0, labelspacing=0.35,
              labelcolor=INK)

for ext in ("tiff", "pdf", "png"):
    kw = {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {"dpi": 600 if ext == "pdf" else 300}
    fig.savefig(HERE / f"Figure_03_composite_by_length.{ext}", facecolor="white", **kw)
Image.open(HERE / "Figure_03_composite_by_length.tiff").convert("RGB").save(
    HERE / "Figure_03_composite_by_length.tiff", compression="tiff_lzw", dpi=(600, 600))
for kind, *_ in [SPACE] + PANELS[0][3] + PANELS[1][3] + PANELS[2][3]:
    print(f"{kind:10s}", " ".join(f"{v:6.2f}" for v in series(kind)))
