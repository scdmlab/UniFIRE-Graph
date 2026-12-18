"""Figure 1: study area and wildfire events by data split.

Inputs : study_area_events.csv (same folder; center of each event's 256 x 256 analysis window,
         read from the first VIIRS_Day raster of the event)
         Natural Earth 1:50m shapefiles (path as argv[1], default: cartopy cache)
Outputs: Figure_01_study_area.tiff (600 dpi, LZW, RGB), .pdf (vector), .png (300 dpi preview)
Layout : one map, 90 mm high (2026-12-16: locator panel and notes removed at the user's request). The legend
         sits on the map over the empty Great Plains corner (upper right); north arrow and scale bar sit over
         the Pacific (lower left). The figure width follows from the extent: insert it in LaTeX at
         width = FIG_W / 172 \textwidth (printed at the end) so its text prints at the size of the other figures:
         0.83 x, so the 8.5-9 pt text here prints at 7.1-7.5 pt (text standard of 2026-12-18).
Projection: spherical Albers equal-area conic, km.
"""
import csv
import math
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
NE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".local/share/cartopy/shapefiles/natural_earth"

plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
FS, FS_TITLE = 8.5, 9.0     # pt; printed at 0.83 x (see Layout above): 7.1 and 7.5 pt
TEXT, TEXT2, LABEL = "#191919", "#5c5c5c", "#8a8a8a"
OCEAN, LAND_OTHER, LAND_US = "#e6edf2", "#e3e3df", "#f8f8f6"
STATE_LINE, NATION_LINE, COAST, GRAT = "#a6a6a6", "#6e6e6e", "#8d9ba7", "#c3ccd4"
SPLITS = [  # categorical slots 1-3 in fixed order with a distinct shape each; the fourth set is hollow and neutral
    ("train", "Training (2017–2020)", "#257de0", "o", 17),
    ("val", "Validation (2017–2020)", "#f47230", "s", 15),
    ("test", "Test (2021)", "#00b894", "^", 22),
    ("supplementary", "Supplementary test (2017–2021)", "none", "D", 13),
]
SUPP_EDGE = "#191919"

# ---------------------------------------------------------------- projection
R = 6371.0


class Albers:
    def __init__(self, lon0, lat0, lat1, lat2):
        p1, p2, p0 = map(math.radians, (lat1, lat2, lat0))
        self.lon0 = lon0
        self.n = (math.sin(p1) + math.sin(p2)) / 2
        self.C = math.cos(p1) ** 2 + 2 * self.n * math.sin(p1)
        self.rho0 = R * math.sqrt(self.C - 2 * self.n * math.sin(p0)) / self.n

    def __call__(self, lon, lat):
        th = self.n * math.radians((lon - self.lon0 + 180) % 360 - 180)
        rho = R * math.sqrt(max(self.C - 2 * self.n * math.sin(math.radians(lat)), 0)) / self.n
        return rho * math.sin(th), self.rho0 - rho * math.cos(th)

    def inverse(self, x, y):
        rho = math.hypot(x, self.rho0 - y)
        th = math.atan2(x, self.rho0 - y)
        lat = math.degrees(math.asin((self.C - (rho * self.n / R) ** 2) / (2 * self.n)))
        return self.lon0 + math.degrees(th / self.n), lat


MAIN = Albers(-114.5, 40.0, 33.0, 45.0)

# ---------------------------------------------------------------- shapefile reading (no GDAL needed)


def read_dbf(path):
    with open(path, "rb") as f:
        n, hlen, rlen = struct.unpack("<IHH", f.read(32)[4:12])
        fields = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D:
                break
            fields.append((d[:11].split(b"\0")[0].decode(), d[16]))
        f.seek(hlen)
        recs = []
        for _ in range(n):
            r, pos, rec = f.read(rlen), 1, {}
            for name, ln in fields:
                rec[name] = r[pos:pos + ln].decode("utf-8", "ignore").strip()
                pos += ln
            recs.append(rec)
    return recs


def read_shp(path):
    shapes = []
    with open(path, "rb") as f:
        f.seek(100)
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            body = f.read(struct.unpack(">ii", h)[1] * 2)
            if struct.unpack("<i", body[:4])[0] == 0:
                shapes.append(([], None))
                continue
            bbox = struct.unpack("<4d", body[4:36])
            nparts, npts = struct.unpack("<ii", body[36:44])
            parts = list(struct.unpack(f"<{nparts}i", body[44:44 + 4 * nparts])) + [npts]
            off = 44 + 4 * nparts
            pts = [struct.unpack("<dd", body[off + 16 * i:off + 16 * i + 16]) for i in range(npts)]
            shapes.append(([pts[parts[k]:parts[k + 1]] for k in range(nparts)], bbox))
    return shapes


def layer(name, keep=lambda rec: True, box=(-140, 12, -55, 62)):
    recs, shapes = read_dbf(str(NE / f"{name}.dbf")), read_shp(str(NE / f"{name}.shp"))
    return [(rec, rings) for rec, (rings, bb) in zip(recs, shapes)
            if rings and bb[0] < box[2] and bb[2] > box[0] and bb[1] < box[3] and bb[3] > box[1] and keep(rec)]


def rings_path(rings, proj, closed=True):
    verts, codes = [], []
    for ring in rings:
        xy = [proj(x, y) for x, y in ring]
        verts += xy
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 1)
        if closed:
            codes[-1] = MPath.CLOSEPOLY
    return MPath(verts, codes)


land = layer("physical/ne_50m_land")
states = layer("cultural/ne_50m_admin_1_states_provinces_lakes", lambda r: r.get("adm0_a3") in ("USA", "CAN", "MEX"))
borders = layer("cultural/ne_50m_admin_0_boundary_lines_land")
events = list(csv.DictReader(open(HERE / "study_area_events.csv", encoding="utf-8")))


def draw_base(ax, proj, lw=1.0):
    ax.set_facecolor(OCEAN)
    for _, rings in land:
        ax.add_patch(PathPatch(rings_path(rings, proj), fc=LAND_OTHER, ec="none", zorder=1))
    for rec, rings in states:
        ax.add_patch(PathPatch(rings_path(rings, proj), fc=LAND_US if rec["adm0_a3"] == "USA" else LAND_OTHER,
                               ec=STATE_LINE, lw=0.35 * lw, zorder=2))
    for _, rings in borders:
        ax.add_patch(PathPatch(rings_path(rings, proj, closed=False), fc="none", ec=NATION_LINE, lw=0.7 * lw, zorder=3))
    for _, rings in land:
        ax.add_patch(PathPatch(rings_path(rings, proj), fc="none", ec=COAST, lw=0.45 * lw, zorder=3))


# ---------------------------------------------------------------- extent and layout (mm)
ev_xy = {e["event_id"]: MAIN(float(e["center_lon"]), float(e["center_lat"])) for e in events}
ev_pts = list(ev_xy.values())
# south: the Arizona-Mexico border and the MEXICO label; north: the Canada strip above the northernmost event
# (49.1°N); west: Pacific room for the north arrow, the scale bar and the ocean label. The east edge is set
# below so that the legend fits in the empty corner over the Great Plains.
y0 = min(p[1] for p in ev_pts) - 215
y1 = max(p[1] for p in ev_pts) + 100
x0 = min(p[0] for p in ev_pts) - 300
MAP_L, MAP_B, MAP_H, MARGIN_R, MARGIN_T = 11.0, 5.5, 84.0, 1.5, 1.0
FIG_H = MAP_B + MAP_H + MARGIN_T
KM_PER_MM = (y1 - y0) / MAP_H

counts = {k: sum(e["split"] == k for e in events) for k, *_ in SPLITS}
handles = [Line2D([], [], ls="none", marker=m, ms={"^": 4.8, "D": 3.6}.get(m, 4.3), mfc=c,
                  mec=SUPP_EDGE if c == "none" else "white", mew=0.7 if c == "none" else 0.55,
                  label=f"{lab}, n = {counts[k]}") for k, lab, c, m, _ in SPLITS]
# compact legend on a translucent white box: state lines and the Canada border stay visible through it,
# so readers can see that no event lies underneath (the script also asserts a marker-free margin below)
LEG_PAD, LEG_FS = 1.5, FS  # mm between the legend box and the map frame; entry font size (pt)
LEG_KW = dict(fontsize=LEG_FS, title="Wildfire events", title_fontsize=FS_TITLE, alignment="left", handletextpad=0.4,
              labelspacing=0.4, borderpad=0.5, handlelength=1.2, frameon=True, fancybox=False, framealpha=0.62,
              facecolor="white", edgecolor="#a6a6a6", borderaxespad=LEG_PAD / (LEG_FS * 25.4 / 72))


def style_legend(leg):
    leg.get_frame().set_linewidth(0.4)
    leg.get_title().set(color=TEXT, fontweight="bold")
    for t in leg.get_texts():
        t.set_color(TEXT)
    leg.set_zorder(10)


# measure the legend box, then move the east edge until the box clears every marker by 2.5 mm
tmp = plt.figure(figsize=(4, 4))
tl = tmp.legend(handles=handles, **LEG_KW)
style_legend(tl)
tmp.canvas.draw()
bb = tl.get_window_extent(tmp.canvas.get_renderer())
LEG_W, LEG_H = bb.width * 25.4 / tmp.dpi, bb.height * 25.4 / tmp.dpi
plt.close(tmp)
band = y1 - (LEG_PAD + LEG_H + 2.5) * KM_PER_MM
xm = max(p[0] for p in ev_pts if p[1] > band)
x1 = max(MAIN(-102.04, 37.0)[0], MAIN(-103.06, 32.0)[0], xm + (2.5 + LEG_W + LEG_PAD) * KM_PER_MM)
MAP_W = (x1 - x0) / KM_PER_MM
FIG_W = MAP_L + MAP_W + MARGIN_R


def fig_rect(l, b, w, h):
    return [l / FIG_W, b / FIG_H, w / FIG_W, h / FIG_H]


fig = plt.figure(figsize=(FIG_W / 25.4, FIG_H / 25.4))

# ---------------------------------------------------------------- map
ax = fig.add_axes(fig_rect(MAP_L, MAP_B, MAP_W, MAP_H))
draw_base(ax, MAIN)
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_aspect("equal", adjustable="box")
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set(color=TEXT, lw=0.6)

for lon in range(-135, -90, 5):
    pts = [MAIN(lon, la / 4) for la in range(20 * 4, 60 * 4 + 1)]
    ax.plot(*zip(*pts), color=GRAT, lw=0.3, zorder=1.5)
    hit = min(pts, key=lambda p: abs(p[1] - y0))
    if x0 + 3 * KM_PER_MM < hit[0] < x1 - 3 * KM_PER_MM and abs(hit[1] - y0) < 40:
        ax.text(hit[0], y0 - 0.8 * KM_PER_MM, f"{-lon}°W", ha="center", va="top", color=TEXT2, fontsize=FS, clip_on=False)
for lat in range(25, 60, 5):
    pts = [MAIN(lo / 4, lat) for lo in range(-140 * 4, -85 * 4 + 1)]
    ax.plot(*zip(*pts), color=GRAT, lw=0.3, zorder=1.5)
    hit = min(pts, key=lambda p: abs(p[0] - x0))
    if y0 + 3 * KM_PER_MM < hit[1] < y1 - 3 * KM_PER_MM and abs(hit[0] - x0) < 40:
        ax.text(x0 - 0.8 * KM_PER_MM, hit[1], f"{lat}°N", ha="right", va="center", color=TEXT2, fontsize=FS, clip_on=False)

leg = ax.legend(handles=handles, loc="upper right", **LEG_KW)
style_legend(leg)
fig.canvas.draw()
lb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
LEG_BOX = (lb.x0, lb.y0, lb.x1, lb.y1)  # km


def inside(x, y, rings):
    c = False
    for ring in rings:
        j = len(ring) - 1
        for i in range(len(ring)):
            (xi, yi), (xj, yj) = ring[i], ring[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                c = not c
            j = i
    return c


# state labels: start at the Natural Earth label point, move to the nearest spot inside the state and inside
# the frame that keeps at least 3.7 mm (map distance) from every event marker and stays clear of the legend;
# the whole label box (with a 0.6 mm margin) must lie inside the state, so no label sits on a boundary
WEST = {"WA", "OR", "CA", "ID", "NV", "MT", "WY", "UT", "CO", "AZ", "NM"}  # states shown in full
halo = [pe.withStroke(linewidth=2.0, foreground=LAND_US)]
lx0, ly0 = LEG_BOX[0] - 4.0 * KM_PER_MM, LEG_BOX[1] - 3.0 * KM_PER_MM
for rec, rings in states:
    if rec["adm0_a3"] != "USA" or rec["postal"] not in WEST:
        continue
    prings = [[MAIN(x, y) for x, y in ring] for ring in rings]
    bx, by = MAIN(float(rec["longitude"]), float(rec["latitude"]))
    best = None
    for r in range(0, 500, 20):
        for a in (range(0, 360, 30) if r else [0]):
            cx, cy = bx + r * math.cos(math.radians(a)), by + r * math.sin(math.radians(a))
            if not (x0 + 3.6 * KM_PER_MM < cx < x1 - 3.6 * KM_PER_MM and y0 + 3.0 * KM_PER_MM < cy < y1 - 3.0 * KM_PER_MM) \
                    or (cx > lx0 and cy > ly0) \
                    or not all(inside(cx + u * 2.6 * KM_PER_MM, cy + v * 1.9 * KM_PER_MM, prings)
                               for u in (-1, 0, 1) for v in (-1, 0, 1)):
                continue
            if min(math.hypot(cx - px, cy - py) for px, py in ev_pts) >= 4.1 * KM_PER_MM:
                best = (cx, cy)
                break
        if best:
            break
    if best:
        ax.text(*best, rec["postal"], ha="center", va="center", color=LABEL, fontsize=FS, zorder=4, path_effects=halo)
    else:
        print("no label position for", rec["postal"])

# ---------------------------------------------------------------- north arrow and scale bar, lower left (Pacific)
sx, sy, bh = x0 + 3.5 * KM_PER_MM, y0 + 3.5 * KM_PER_MM, 0.8 * KM_PER_MM
for i, a in enumerate((0, 100, 200, 300)):  # true at the standard parallels, within 1.5% across this extent
    ax.add_patch(Rectangle((sx + a, sy), 100, bh, fc=TEXT if i % 2 == 0 else "white", ec=TEXT, lw=0.45, zorder=7))
for v in (0, 200, 400):
    ax.text(sx + v, sy + bh + 0.5 * KM_PER_MM, f"{v}", ha="center", va="bottom", fontsize=FS, color=TEXT, zorder=7)
ax.text(sx + 400 + 1.0 * KM_PER_MM, sy + bh / 2, "km", ha="left", va="center", fontsize=FS, color=TEXT, zorder=7)

# north arrow: points along the local meridian (on this conic projection north turns by up to ~8° across the map)
nax, nay = sx + 1.6 * KM_PER_MM, sy + bh + 4.6 * KM_PER_MM
lon_n, lat_n = MAIN.inverse(nax, nay)
dx, dy = (b - a for a, b in zip(MAIN(lon_n, lat_n), MAIN(lon_n, lat_n + 0.5)))
th = math.atan2(dx, dy)  # clockwise from up


def rot(u, v):  # local mm (u right, v along north) -> map km
    return (nax + KM_PER_MM * (u * math.cos(th) + v * math.sin(th)),
            nay + KM_PER_MM * (-u * math.sin(th) + v * math.cos(th)))


AL, AW, NOTCH = 5.6, 2.6, 1.5  # length, width, notch height (mm)
for half, fc in (((0, AL), (-AW / 2, 0), (0, NOTCH)), TEXT), (((0, AL), (0, NOTCH), (AW / 2, 0)), "white"):
    ax.add_patch(Polygon([rot(*p) for p in half], closed=True, fc=fc, ec=TEXT, lw=0.5, joinstyle="miter", zorder=8))
ax.text(*rot(0, AL + 0.6), "N", ha="center", va="bottom", fontsize=FS_TITLE, fontweight="bold", color=TEXT, zorder=8)

# ---------------------------------------------------------------- place names
place = {}
for name, xy, kw in (
        # CANADA: centered in the strip between the border and the frame, west of the legend; the halo keeps the
        # outlines of Kootenay Lake and Lake Koocanusa from cutting through the letters
        ("CANADA", (MAIN(-117.0, 49.0)[0], (MAIN(-117.0, 49.0)[1] + y1) / 2),
         {"path_effects": [pe.withStroke(linewidth=2.0, foreground=LAND_OTHER)]}),
        # MEXICO: in the strip between the straight 31.33°N border segment and the frame (x set below)
        ("MEXICO", (0, (MAIN(-111.07, 31.33)[1] + y0) / 2), {}),
        # PACIFIC OCEAN: above the north arrow, west of the Monterey coast
        ("PACIFIC\nOCEAN", (x0 + 7.4 * KM_PER_MM, y0 + 26.0 * KM_PER_MM), {"linespacing": 1.2})):
    place[name] = ax.text(*xy, name, ha="center", va="center", color=LABEL, fontsize=FS, fontstyle="italic", zorder=4, **kw)
# MEXICO starts 0.8 mm east of the kink where the sloping 1853 border meets the 31.33°N segment (Nogales)
fig.canvas.draw()
mx_w = place["MEXICO"].get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted()).width
place["MEXICO"].set_x(MAIN(-111.07, 31.33)[0] + mx_w / 2 + 0.8 * KM_PER_MM)

for key, _, color, marker, size in SPLITS:
    pts = [ev_xy[e["event_id"]] for e in events if e["split"] == key]
    if color == "none":  # hollow, drawn on top so filled markers underneath stay visible
        ax.scatter(*zip(*pts), s=size, facecolors="none", marker=marker, edgecolors=SUPP_EDGE, linewidths=0.7, zorder=7)
    else:
        ax.scatter(*zip(*pts), s=size, c=color, marker=marker, edgecolors="white", linewidths=0.55, zorder=6)

# check: no marker under the legend box
gap = min(max(LEG_BOX[0] - px, LEG_BOX[1] - py) for px, py in ev_pts) / KM_PER_MM
assert gap > 1.5, gap

for ext in ("tiff", "pdf", "png"):
    kw = {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {"dpi": 600 if ext == "pdf" else 300}
    fig.savefig(HERE / f"Figure_01_study_area.{ext}", facecolor="white", **kw)
from PIL import Image  # journals expect RGB, not RGBA
Image.open(HERE / "Figure_01_study_area.tiff").convert("RGB").save(HERE / "Figure_01_study_area.tiff", compression="tiff_lzw", dpi=(600, 600))
print(f"figure {FIG_W:.1f} x {FIG_H:.1f} mm -> LaTeX width={FIG_W / 172:.3f}\\textwidth; map {MAP_W:.1f} x {MAP_H:.1f} mm, "
      f"{KM_PER_MM:.1f} km/mm, legend {LEG_W:.1f} x {LEG_H:.1f} mm, nearest marker {gap:.1f} mm from legend, "
      f"extent x {x0:.0f}..{x1:.0f} y {y0:.0f}..{y1:.0f}")
