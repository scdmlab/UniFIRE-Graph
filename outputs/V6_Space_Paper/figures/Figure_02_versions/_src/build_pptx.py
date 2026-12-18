import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), *[".."] * 5)).replace("\\", "/")  # repository root
"""Editable PowerPoint with Figure 2 and its draft rounds, one version per slide.

    python build_pptx.py LAYER_DIR OUT.pptx PREVIEW_DIR

For each version (LAYER_DIR/<tag>.json from export_layers.py), every module SVG is inserted at its true
size and converted with PowerPoint's own "Convert to Shape" (native freeforms; maps stay pictures at the
same stacking position). The module's labels are added as native text boxes: Arial text, mathematics in
Times New Roman (italic variables, upright operators, sub/superscripts) and Cambria Math for symbols.
Each module (Inputs, Shared Encoder, ...) becomes one named group. A new presentation is used, so files
already open in PowerPoint are not touched; PowerPoint is closed afterwards only if it was not running.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import win32com.client

FIG = Path(_ROOT) / "outputs" / "V6_Space_Paper" / "figures"
sys.path.insert(0, str(FIG))
from make_figure02_pptx import label_runs, rgb, TXT  # noqa: E402  (math -> text runs)

PT = 72 / 25.4
SW, SH = 178.0, 98.0                                  # slide size, mm (round 1 is 96 mm tall: centred)
VERSIONS = [
    ("final", "定稿 Final",
     "第 1 页：定稿，即论文中的 Figure 2（与 Overleaf 上的 Figure_02_architecture.pdf 相同）。"
     "可编辑：形状由 SVG 转换而来，文字是原生文本框，每个模块（Inputs、Shared Encoder ...）是一个组，双击进入组内编辑。"),
    ("round1", "废稿 第 1 轮",
     "第 2 页：废稿，定稿布局的第 1 轮渲染（178 × 96 mm）。问题：标题被裁、X 总线穿过标题、若干标签重叠、"
     "FFPM 一栏拥挤、假彩色太暗、门控图几乎均匀。"),
    ("round2", "废稿 第 2 轮",
     "第 3 页：废稿，第 2 轮渲染。问题：U-Net 尺寸标签压在池化/上采样箭头上、E_B 图太淡"
     "（当时 PNG 里斜卡片外的黑三角只出现在位图里，矢量版没有）。"),
    ("round3", "废稿 第 3 轮",
     "第 4 页：废稿，第 3 轮渲染。剩余问题：3×3、F_G、G 标签处的小碰撞，b1 邻域图里的自环显得杂乱。"),
]


def main():
    layer_dir, out, preview = (Path(a).resolve() for a in sys.argv[1:4])
    preview.mkdir(parents=True, exist_ok=True)
    was_running = b"POWERPNT.EXE" in subprocess.run(["tasklist", "/FI", "IMAGENAME eq POWERPNT.EXE"],
                                                    capture_output=True).stdout
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Add(-1)                  # with a window: Convert to Shape needs a selection
    alerts = app.DisplayAlerts
    try:
        pres.PageSetup.SlideWidth, pres.PageSetup.SlideHeight = SW * PT, SH * PT
        win = pres.Windows(1)
        app.DisplayAlerts = 1                         # ppAlertsNone: no "will produce N shapes" prompt
        for k, (tag, title, note) in enumerate(VERSIONS, 1):
            sc = json.load(open(layer_dir / f"{tag}.json", encoding="utf-8"))
            W, H = sc["width_mm"], sc["height_mm"]
            dy = (SH - H) / 2 * PT
            sl = pres.Slides.Add(k, 12)               # ppLayoutBlank
            sl.Name = title
            sl.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = note
            win.View.GotoSlide(k)
            n_shapes = n_text = n_dash = 0
            for m in sc["modules"]:
                names = []
                if m["svg"]:
                    conv = convert(app, sl, (layer_dir / Path(m["svg"]).name).resolve(), W * PT, H * PT, dy)
                    pics = [i for i, s in enumerate(conv) if s.Type == 13]      # msoPicture
                    aligned = len(conv) == m["n_shapes"] and pics == m["images"]
                    if not aligned:
                        print(f"  {m['name']}: {len(conv)} shapes for {m['n_shapes']} artists, dash styles not set")
                    for i, s in enumerate(conv):
                        s.Name = f"{m['name']} shape {i + 1}"
                        names.append(s.Name)
                        if aligned and i in m["dashed"]:
                            s.Line.DashStyle = 4                                 # msoLineDash
                            n_dash += 1
                    n_shapes += len(names)
                for i, t in enumerate(m["texts"]):
                    tb = add_text(sl.Shapes, t, H, dy)
                    tb.Name = f"{m['name']} text {i + 1}: {t['s'][:40]}"
                    names.append(tb.Name)
                    n_text += 1
                if len(names) > 1:
                    sl.Shapes.Range(names).Group().Name = m["name"]
                elif names:
                    sl.Shapes(names[0]).Name = m["name"]
            print(f"slide {k} {tag}: {n_shapes} shapes ({n_dash} dashed), {n_text} text boxes, {sl.Shapes.Count} module groups",
                  flush=True)
            sl.Export(str(preview / f"slide{k}_{tag}.png"), "PNG", 2400, int(round(2400 * SH / SW)))
        pres.SaveAs(str(out), 24)                     # ppSaveAsOpenXMLPresentation
        print("saved", out)
    finally:
        app.DisplayAlerts = alerts
        pres.Saved = -1
        pres.Close()
        if not was_running:
            app.Quit()


def convert(app, sl, svg, w, h, top):
    """Insert an SVG at true size, run Convert to Shape, return the resulting shapes (ungrouped)."""
    pic = sl.Shapes.AddPicture(str(svg), 0, -1, 0, top, w, h)
    n = sl.Shapes.Count
    for attempt in range(3):
        app.Activate()
        pic.Select()
        app.CommandBars.ExecuteMso("SVGEdit")
        for _ in range(80):                           # the command runs asynchronously
            time.sleep(0.25)
            last = sl.Shapes(sl.Shapes.Count)
            if sl.Shapes.Count == n and last.Type != 28:   # 28 = msoGraphic (still the SVG picture)
                break
        else:
            continue
        break
    else:
        raise RuntimeError(f"Convert to Shape failed for {svg}")
    if last.Type == 6:                                # msoGroup
        rng = last.Ungroup()
        return [rng(i) for i in range(1, rng.Count + 1)]
    return [last]


def add_text(shapes, it, H, dy):
    runs, after_sum = [], False
    for r in label_runs(it["s"], it["bold"]):         # linear sum: space before the sign and after its index
        if r["sc"] == 0 and r["t"].startswith("∑"):
            r, after_sum = dict(r, t=" " + r["t"]), True
        elif after_sum and r["sc"] == 0:
            r, after_sum = dict(r, t=" " + r["t"]), False
        runs.append(r)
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
        c = tr.Characters(pos, len(r["t"]))
        if r["font"] != TXT:
            c.Font.Name = r["font"]
        if r["it"]:
            c.Font.Italic = -1
        if r["sc"] == -1:
            c.Font.Subscript = -1
        elif r["sc"] == 1:
            c.Font.Superscript = -1
        pos += len(r["t"])
    w, h = tb.Width, tb.Height
    x0, y0, x1, y1 = it["bbox"]
    cx, cy = (x0 + x1) / 2 * PT, (H - (y0 + y1) / 2) * PT + dy
    rot = round(it["rot"]) % 360
    if rot:
        tb.Rotation = (360 - rot) % 360               # matplotlib counter-clockwise, PowerPoint clockwise
        tb.Left, tb.Top = cx - w / 2, cy - h / 2
    else:
        tb.Left = {"left": x0 * PT, "right": x1 * PT - w}.get(it["ha"], cx - w / 2)
        tb.Top = cy - h / 2
    return tb


if __name__ == "__main__":
    main()
