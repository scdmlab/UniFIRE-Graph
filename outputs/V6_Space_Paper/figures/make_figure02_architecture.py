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
from fig02_common import *  # noqa: F401,F403  (colours, data, primitives)
import fig02_common as C

setup(178.0, 98.0)
W, H = C.W, C.H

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
elev_rgb = np.clip(tint * (0.3 + 0.8 * hs[..., None]), 0, 1)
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
for name, ly, lab in [("S", 58.2, "$S$"), ("max", 55.0, r"$X^{\max}$"), ("mean", 51.6, r"$X^{\mathrm{mean}}$")]:
    sy = sum(seg_y[name]) / 2
    path("Shared Encoder", [(bx + bw + 0.15, sy), (bx + bw + 0.9, ly)], INK2, 0.35, z=2.3)
    text("Mathematical Labels", bx + bw + 1.1, ly, lab, size=DIM, ha="left", color=INK)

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
text("State Conditioning", WPX, ys + 3.0, "3×3", size=DIM, color=INK2)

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
# five daily increments, predicted in parallel by one head
GW, GG = 8.4, 1.9
gx0 = W - 1.0 - 5 * GW - 4 * GG
gy0 = LANE["FF"][0] + 1.5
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
    if n == 0:
        text("Terrain Gate", sx0 + 2 * sp + 2.6, ay - 2.0, "on every incoming edge", size=DIM, ha="left", color=INK2)

if __name__ == "__main__":
    # optional: python make_figure02_architecture.py OUT_DIR [--ppt-scene SCENE.json]
    args = sys.argv[1:]
    if "--ppt-scene" in args:
        k = args.index("--ppt-scene")
        scene = Path(args[k + 1])
        C.ppt_scene(scene, scene.parent / "img", "final")
        print("scene", scene)
        raise SystemExit
    out_dir = Path(args[0]) if args else HERE
    C.check_text()
    C.finish(out_dir / "Figure_02_architecture")
    print(f"figure {W:.0f} x {H:.0f} mm; flat g = {gfull[cases[0][1]]:.3f}, rugged g = {gfull[cases[1][1]]:.3f}; "
          f"heat patch at {pick}")
