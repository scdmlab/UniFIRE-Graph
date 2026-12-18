"""Editable PowerPoint file for Figure 2: the final figure plus the rejected drafts, one per slide.

    python make_figure02_pptx.py [PREVIEW_DIR]        build Figure_02_redesign_editable.pptx
    python make_figure02_pptx.py --check              only print how every label is converted

1. Each layout script writes a scene file (--ppt-scene): every shape, label and map of the matplotlib
   figure in drawing order, in millimetres.
2. This script rebuilds each scene with the local PowerPoint (Windows, pywin32) as native objects:
   polygons and lines as freeforms, boxes and circles as auto shapes, maps as pictures, and every label
   as a text box whose mathematics is split into runs (italic variables, upright operators,
   sub/superscripts). Text is Arial; mathematics is Times New Roman, with Cambria Math for symbols
   that Times New Roman lacks. Shapes are grouped by figure module (Inputs, Shared Encoder, ...).
3. Picture slides hold the earlier rounds of the final layout and the matplotlib rendering for reference.

A new presentation without a window is used, so presentations already open in PowerPoint are not touched,
and PowerPoint is only closed if it was not running before.
Output: Figure_02_redesign_editable.pptx (same folder) and PNG previews of every slide in PREVIEW_DIR.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PT = 72 / 25.4
TXT, MTH, SYM = "Arial", "Times New Roman", "Cambria Math"
OUT = HERE / "Figure_02_redesign_editable.pptx"
DRAFTS = HERE / "fig2_drafts"

# ------------------------------------------------------------------ matplotlib math -> text runs
GREEK = {"Phi": "Φ", "Delta": "Δ", "Sigma": "Σ", "theta": "θ", "kappa": "κ", "sigma": "σ", "alpha": "α",
         "phi": "φ", "rho": "ρ", "mu": "μ"}
COMMANDS = {"in": "∈", "times": "×", "sum": "∑", "approx": "≈", "ldots": "…", "cdot": "·", "{": "{", "}": "}",
            ",": " ", " ": " ", ";": " ", "!": "", "left": "", "right": "", "quad": "  ", "to": "→"}
FUNCS = {"exp", "max", "min", "log"}
SYMBOL_FONT = set("∈ℝℳ∑≈→")
SPACED = {"=", "+", "−", "∈", "≈", "→"}


def _group(s, i):
    depth, j = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1


def _arg(s, i):
    """Argument of _ or ^ starting at s[i]: a {group}, a \\command or one character."""
    if s[i] == "{":
        return _group(s, i)
    if s[i] == "\\":
        j = i + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[i:j], j
    return s[i], i + 1


def math_runs(s, sc=0, upright=False):
    """Runs [text, font, italic, script] of a math string without $; script 0, -1 sub, +1 sup."""
    runs, i = [], 0

    def add(t, it=False):
        if t:
            runs.append([t, SYM if t.strip() in SYMBOL_FONT else MTH, it, sc])

    def prev_char():
        return runs[-1][0][-1] if runs and runs[-1][0] else ""

    while i < len(s):
        c = s[i]
        if c == "\\":
            j = i + 1
            if j < len(s) and not s[j].isalpha():
                name, i = s[j], j + 1
            else:
                while j < len(s) and s[j].isalpha():
                    j += 1
                name, i = s[i + 1:j], j
            if name in ("mathrm", "operatorname", "text"):
                body, i = _group(s, i)
                runs += math_runs(body, sc, True)
            elif name == "mathcal":
                body, i = _group(s, i)
                add({"M": "ℳ"}.get(body, body))
            elif name == "mathbb":
                body, i = _group(s, i)
                add({"R": "ℝ"}.get(body, body))
            elif name in ("dfrac", "frac", "tfrac"):
                num, i = _group(s, i)
                den, i = _group(s, i)
                if num.strip() == "1":                  # 1/|N_i| -> |N_i| with superscript -1
                    runs += math_runs(den, sc, upright)
                    runs.append(["−1", MTH, False, 1])
                else:
                    add("(")
                    runs += math_runs(num, sc, upright)
                    add(")/(")
                    runs += math_runs(den, sc, upright)
                    add(")")
            elif name in GREEK:
                g = GREEK[name]
                add(g, g.islower() and not upright)
            elif name in FUNCS:
                add(name)
            elif name in COMMANDS:
                t = COMMANDS[name]
                add(f" {t} " if t in SPACED and sc == 0 else t)
            else:
                raise ValueError(f"unknown command \\{name} in {s!r}")
        elif c in "_^":
            body, i = _arg(s, i + 1)
            sub = math_runs(body, -1 if c == "_" else 1, upright)
            for r in sub:
                r[3] = -1 if c == "_" else 1
            runs += sub
        elif c == "{":
            body, i = _group(s, i)
            runs += math_runs(body, sc, upright)
        elif c == " ":
            i += 1                                       # TeX ignores spaces in math
        else:
            t = "−" if c == "-" else c
            if t == "−" and sc == 0 and prev_char() in ("", "(", "[", "{", " ", " "):
                pass                                     # unary minus
            elif t in SPACED and sc == 0:
                t = f" {t} "
            elif t == "," and sc == 0:
                t = ", "
            add(t, c.isalpha() and not upright)
            i += 1
    return runs


def label_runs(s, bold=False):
    runs = []
    for k, part in enumerate(s.split("$")):
        if part:
            runs += math_runs(part) if k % 2 else [[part, TXT, False, 0]]
    out = []
    for t, f, it, sc in runs:
        t = re.sub(r"[  ]{2,}", " ", t).replace("\n", "\x0b")   # \x0b: line break in PowerPoint
        if out and out[-1][0].endswith(" ") and t.startswith(" "):
            t = t[1:]
        if not t:
            continue
        if out and out[-1][1:] == [f, it, sc]:
            out[-1][0] += t
        else:
            out.append([t, f, it, sc])
    if out:
        out[0][0] = out[0][0].lstrip()
        out[-1][0] = out[-1][0].rstrip()
    return [dict(t=t, font=f, it=it, sc=sc) for t, f, it, sc in out if t]


def show(s):
    return " | ".join(r["t"] + ("/it" if r["it"] else "") + {0: "", -1: "/sub", 1: "/sup"}[r["sc"]]
                      + ("" if r["font"] == TXT else f"[{r['font'][:5]}]") for r in label_runs(s))


# ------------------------------------------------------------------ PowerPoint
def rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        r, g, b = (int(c[k:k + 2], 16) for k in (0, 2, 4))
    else:
        r, g, b = (int(round(v * 255)) for v in c[:3])
    return r + 256 * g + 65536 * b


class Builder:
    def __init__(self, width_mm, height_mm):
        import win32com.client.dynamic as dyn
        self.was_running = b"POWERPNT.EXE" in subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq POWERPNT.EXE"], capture_output=True).stdout
        self.app = dyn.Dispatch("PowerPoint.Application")
        self.pres = self.app.Presentations.Add(0)            # no window: open presentations stay untouched
        self.W, self.H = width_mm, height_mm
        self.pres.PageSetup.SlideWidth = width_mm * PT
        self.pres.PageSetup.SlideHeight = height_mm * PT

    def xy(self, x, y):
        return x * PT, (self.H - y) * PT

    @staticmethod
    def _style(shp, it, fill=True):
        fc, ec = it.get("fc", [0, 0, 0, 0]), it.get("ec", [0, 0, 0, 0])
        if fill and fc[3] > 0:
            shp.Fill.Visible = -1
            shp.Fill.Solid()
            shp.Fill.ForeColor.RGB = rgb(fc)
            shp.Fill.Transparency = round(1 - fc[3], 3)
        else:
            shp.Fill.Visible = 0
        if ec[3] > 0 and it["lw"] > 0:
            shp.Line.Visible = -1
            shp.Line.ForeColor.RGB = rgb(ec)
            shp.Line.Transparency = round(1 - ec[3], 3)
            shp.Line.Weight = it["lw"]
            if it.get("dashed"):
                shp.Line.DashStyle = 4                       # msoLineDash
        else:
            shp.Line.Visible = 0
        shp.Shadow.Visible = 0

    def slide(self, label, note):
        k = self.pres.Slides.Count + 1
        sl = self.pres.Slides.Add(k, 12)                     # ppLayoutBlank
        sl.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = note
        tb = sl.Shapes.AddTextbox(1, 0, -34, self.W * PT, 28)  # above the slide: seen when editing, not exported
        tr = tb.TextFrame.TextRange
        tr.Text = label
        tr.Font.Name = TXT
        tr.Font.Size = 12
        tr.Font.Bold = -1
        tr.Font.Color.RGB = rgb("#2E7469") if k == 1 else rgb("#B94D3D")
        tb.Name = "Slide label (outside the slide)"
        return sl

    def picture_slide(self, png, label, note):
        from PIL import Image
        sl = self.slide(label, note)
        w, h = Image.open(png).size
        sw, sh = self.W * PT, self.H * PT
        s = min(sw / w, sh / h)
        pic = sl.Shapes.AddPicture(str(png), 0, -1, (sw - w * s) / 2, (sh - h * s) / 2, w * s, h * s)
        pic.Name = Path(png).name
        return sl

    def scene_slide(self, scene, label, note):
        sl = self.slide(label, note)
        shapes = sl.Shapes
        n_obj = n_txt = 0
        for grp in scene["groups"]:
            names = []
            for k, it in enumerate(grp["items"]):
                kind = it["kind"]
                if kind == "poly":
                    pts = [self.xy(*p) for p in it["pts"]]
                    if len(pts) == 2 and not it["closed"]:
                        shp = shapes.AddLine(pts[0][0], pts[0][1], pts[1][0], pts[1][1])
                        self._style(shp, it, fill=False)
                    else:
                        ff = shapes.BuildFreeform(1, pts[0][0], pts[0][1])
                        for x, y in pts[1:]:
                            ff.AddNodes(0, 0, x, y)             # straight segment, auto node
                        if it["closed"]:
                            ff.AddNodes(0, 0, pts[0][0], pts[0][1])
                        shp = ff.ConvertToShape()
                        self._style(shp, it, fill=it["closed"])
                elif kind == "rect":
                    l, t = self.xy(it["x"], it["y"] + it["h"])
                    w, h = it["w"] * PT, it["h"] * PT
                    shp = shapes.AddShape(5 if it["r"] > 0 else 1, l, t, w, h)
                    if it["r"] > 0:
                        shp.Adjustments.SetItem(1, min(it["r"] * PT / min(w, h), 0.5))
                    self._style(shp, it)
                elif kind == "oval":
                    l, t = self.xy(it["x"] - it["r"], it["y"] + it["r"])
                    shp = shapes.AddShape(9, l, t, 2 * it["r"] * PT, 2 * it["r"] * PT)
                    self._style(shp, it)
                elif kind == "image":
                    x0, y0, x1, y1 = it["box"]
                    l, t = self.xy(x0, y1)
                    shp = shapes.AddPicture(it["file"], 0, -1, l, t, (x1 - x0) * PT, (y1 - y0) * PT)
                elif kind == "text":
                    shp = self.text(shapes, it)
                    n_txt += 1
                else:
                    raise ValueError(kind)
                shp.Name = f"{grp['name']} {k + 1}" + (f": {it['s'][:40]}" if kind == "text" else "")
                names.append(shp.Name)
                n_obj += 1
            if len(names) > 1:
                g = shapes.Range(names).Group()
                g.Name = grp["name"]
        return sl, n_obj, n_txt

    def text(self, shapes, it):
        runs = label_runs(it["s"], it["bold"])
        tb = shapes.AddTextbox(1, 0, 0, 100, 20)
        tf = tb.TextFrame
        tf.WordWrap = 0
        tf.AutoSize = 1
        tf.MarginLeft = tf.MarginRight = tf.MarginTop = tf.MarginBottom = 0
        tr = tf.TextRange
        tr.Text = "".join(r["t"] for r in runs)
        tr.Font.Name = TXT
        tr.Font.Size = it["size"]
        tr.Font.Color.RGB = rgb(it["color"])
        tr.Font.Bold = -1 if it["bold"] else 0
        tr.Font.Italic = 0
        tr.ParagraphFormat.Alignment = {"left": 1, "center": 2, "right": 3}[it["ha"]]
        pos = 1
        for r in runs:
            n = len(r["t"])
            c = tr.Characters(pos, n)
            if r["font"] != TXT:
                c.Font.Name = r["font"]
            if r["it"]:
                c.Font.Italic = -1
            if r["sc"] == -1:
                c.Font.Subscript = -1
            elif r["sc"] == 1:
                c.Font.Superscript = -1
            pos += n
        w, h = tb.Width, tb.Height
        x0, y0, x1, y1 = it["bbox"]
        cx, cy = self.xy((x0 + x1) / 2, (y0 + y1) / 2)
        rot = round(it["rot"]) % 360
        if rot:
            tb.Rotation = (360 - rot) % 360                  # matplotlib: counter-clockwise; PowerPoint: clockwise
            tb.Left, tb.Top = cx - w / 2, cy - h / 2
        else:
            tb.Left = {"left": x0 * PT, "right": x1 * PT - w}.get(it["ha"], cx - w / 2)
            tb.Top = cy - h / 2
        return tb

    def save(self, preview_dir):
        preview_dir.mkdir(parents=True, exist_ok=True)
        for k in range(1, self.pres.Slides.Count + 1):
            self.pres.Slides(k).Export(str(preview_dir / f"slide{k}.png"), "PNG", 2400,
                                      int(round(2400 * self.H / self.W)))
        self.pres.SaveAs(str(OUT), 24)

    def close(self):
        self.pres.Saved = -1
        self.pres.Close()
        if not self.was_running:
            self.app.Quit()


# ------------------------------------------------------------------ slides
SCENES = [
    ("final", "make_figure02_architecture.py",
     "第 1 页　定稿：论文里的图 2（可编辑：原生形状 + 文本框，按模块编组）",
     "Final Figure 2 as used in the paper. Native PowerPoint shapes, pictures and text boxes, grouped by module "
     "(Inputs, Shared Encoder, Shared Decoder, Graph Evidence, AF/BA/FFPM Branch, State Conditioning, Prediction "
     "Outputs, Spatial Graph, Terrain Gate, Connectors, Mathematical Labels, Panel Titles). Mathematics: Times New "
     "Roman italic variables; the matplotlib original uses STIX, so spacing can differ slightly."),
    ("draft_b", "make_figure02_drafts.py",
     "第 2 页　废稿 B：主干横在顶部，三条任务道在下方（被否决）",
     "Rejected layout B: the shared backbone runs across the top and the three task lanes sit below it. "
     "Rejected because each lane gets only about 10 mm of height, the evidence wires from X become long, and the "
     "state conditioning and the five FFPM maps crowd into the bottom lane."),
    ("draft_c", "make_figure02_drafts.py",
     "第 3 页　废稿 C：左右两栏，(a) 竖排、(b) 在右栏（被否决）",
     "Rejected layout C: two columns, (a) flowing top to bottom on the left and (b) in a narrow right column. "
     "Rejected because the three tasks become stacked columns instead of three parallel lanes, the outputs end up "
     "far from the inputs, and panel (b) is squeezed into a tall strip."),
]
ROUNDS = [
    ("r1.png", "第 4 页　定稿布局第 1 轮渲染（废稿）",
     "Round 1 of the chosen layout: panel title clipped, X bus crossing the title, overlapping labels, crowded FFPM "
     "lane, false colour too dark, uniform gate map."),
    ("r2.png", "第 5 页　定稿布局第 2 轮渲染（废稿）",
     "Round 2: U-Net size labels on top of the pooling/upsampling arrows, black wedges on the sheared cards, "
     "faint E_B map."),
    ("r3.png", "第 6 页　定稿布局第 3 轮渲染（废稿）",
     "Round 3: remaining small collisions (3×3 label, F_G label, G labels) and clutter in the b1 graph."),
]


def build_scenes(tmp):
    py = sys.executable
    done, out = set(), []
    for name, script, label, note in SCENES:
        if not (HERE / script).exists():
            continue
        if script not in done:
            subprocess.run([py, str(HERE / script), "--ppt-scene", str(tmp / f"{name}.json")], check=True)
            done.add(script)
        out.append((json.load(open(tmp / f"{name}.json", encoding="utf-8")), label, note))
    return out


def main():
    args = sys.argv[1:]
    tmp = Path(tempfile.mkdtemp(prefix="fig2_scene_"))
    scenes = build_scenes(tmp)
    if "--check" in args:
        for scene, label, _ in scenes:
            print("==", label)
            for g in scene["groups"]:
                for it in g["items"]:
                    if it["kind"] == "text" and "$" in it["s"]:
                        print(f"  {it['s']!r:62} -> {show(it['s'])}")
        return
    preview = Path(args[0]) if args else tmp / "preview"
    b = Builder(scenes[0][0]["width_mm"], scenes[0][0]["height_mm"])
    try:
        for scene, label, note in scenes:
            _, n, nt = b.scene_slide(scene, label, note)
            print(f"{label}: {n} objects, {nt} text boxes")
        for png, label, note in ROUNDS:
            if (DRAFTS / png).exists():
                b.picture_slide(DRAFTS / png, label, note)
        b.picture_slide(HERE / "Figure_02_architecture.png", "末页　参考：matplotlib 直接渲染的定稿 PNG",
                        "Reference: the final figure rendered by matplotlib (Figure_02_architecture.png), "
                        "to compare with the editable slide 1.")
        b.save(preview)
        print("saved", OUT, "| previews:", preview)
    finally:
        b.close()


if __name__ == "__main__":
    main()
