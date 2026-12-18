# Called by make_figure02_pptx.py. Builds Figure_02_architecture_editable.pptx with the local PowerPoint:
# slide 1 = shapes converted from the text-free SVG + every label as a native text box, grouped as "Figure 2";
# slide 2 = the full SVG (with text) as an unconverted picture, for reference.
param([string]$ShapesSvg, [string]$FullSvg, [string]$Labels, [string]$Out, [string]$Preview,
      [double]$WidthPt, [double]$HeightPt)
$ErrorActionPreference = "Stop"
$wasRunning = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Add(-1)   # with a window: Convert to Shape needs a selection
try {
    $pres.PageSetup.SlideWidth = $WidthPt
    $pres.PageSetup.SlideHeight = $HeightPt
    $layout = $pres.SlideMaster.CustomLayouts.Item(7)
    $s1 = $pres.Slides.AddSlide(1, $layout)
    $s2 = $pres.Slides.AddSlide(2, $layout)
    foreach ($s in @($s1, $s2)) { while ($s.Shapes.Count -gt 0) { $s.Shapes.Item(1).Delete() } }

    # shapes: insert the text-free SVG at true size and convert it to native shapes
    $pic = $s1.Shapes.AddPicture($ShapesSvg, 0, -1, 0, 0, $WidthPt, $HeightPt)
    $pres.Windows.Item(1).Activate()
    $pres.Windows.Item(1).View.GotoSlide(1)
    $ok = $false
    $alerts = $app.DisplayAlerts
    $app.DisplayAlerts = 1   # ppAlertsNone: skip the "will produce N shapes" confirmation (default answer: Yes)
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {
        $app.Activate()
        $s1.Shapes.Item(1).Select()
        $app.CommandBars.ExecuteMso("SVGEdit")
        for ($t = 0; $t -lt 30 -and -not $ok; $t++) {   # the command runs asynchronously
            Start-Sleep -Milliseconds 500
            $ok = ($s1.Shapes.Count -eq 1 -and $s1.Shapes.Item(1).Type -eq 6)
        }
        Write-Output ("convert attempt " + $try + ": shapes " + $s1.Shapes.Count + ", type " + $s1.Shapes.Item(1).Type)
    }
    $app.DisplayAlerts = $alerts
    if (-not $ok) { throw "Convert to Shape did not produce a group" }
    $null = $s1.Shapes.Item(1).Ungroup()

    # labels: native text boxes, Arial, size and position from the figure script
    $items = Get-Content -Raw -Encoding UTF8 $Labels | ConvertFrom-Json
    $idx = 0
    foreach ($L in $items) {
        $idx++
        $tb = $s1.Shapes.AddTextbox(1, 0, 0, 50, 10)
        $tf = $tb.TextFrame
        $tf.WordWrap = 0
        $tf.AutoSize = 1
        $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
        $txt = ($L.runs | ForEach-Object { $_.t }) -join ""
        $tr = $tf.TextRange
        $tr.Text = $txt
        $tr.Font.Name = "Arial"
        $tr.Font.Size = [single]$L.size
        $tr.Font.Bold = $(if ($L.bold) { -1 } else { 0 })
        $tr.Font.Italic = $(if ($L.italic) { -1 } else { 0 })
        $tr.Font.Color.RGB = [int]$L.rgb
        $tr.ParagraphFormat.Alignment = [int]@{ left = 1; center = 2; right = 3 }[$L.ha]
        $pos = 1
        foreach ($r in $L.runs) {
            $n = $r.t.Length
            $c = $tr.Characters([int]$pos, [int]$n)
            if ($r.i) { $c.Font.Italic = -1 }
            if ($r.sc -eq -1) { $c.Font.Subscript = -1 }
            if ($r.sc -eq 1) { $c.Font.Superscript = -1 }
            $pos += $n
        }
        $w = [double]$tb.Width; $h = [double]$tb.Height; $x = [double]$L.x; $y = [double]$L.y
        $tb.Left = [single]$(switch ($L.ha) { "left" { $x } "right" { $x - $w } default { $x - $w / 2 } })
        $tb.Top = [single]$(switch ($L.va) { "top" { $y } { $_ -in "bottom", "baseline" } { $y - $h } default { $y - $h / 2 } })
        $tb.Name = ("Label " + $idx + ": " + $txt)
    }

    # one flat group for the whole figure (click twice to edit an item)
    $all = [int[]](1..$s1.Shapes.Count)   # by index: converted shapes and labels can share names
    $grp = $s1.Shapes.Range($all).Group()
    $grp.Name = "Figure 2"
    $nText = 0
    for ($k = 1; $k -le $grp.GroupItems.Count; $k++) { if ($grp.GroupItems.Item($k).HasTextFrame -and $grp.GroupItems.Item($k).TextFrame.HasText) { $nText++ } }
    Write-Output ("slide 1: " + $grp.GroupItems.Count + " shapes, " + $nText + " text boxes")

    # slide 2: full SVG as a picture, for reference
    $ref = $s2.Shapes.AddPicture($FullSvg, 0, -1, 0, 0, $WidthPt, $HeightPt)
    $ref.Name = "Reference: Figure 2 as rendered by matplotlib (SVG picture)"

    $s1.Export($Preview, "PNG", 2400, [int](2400 * $HeightPt / $WidthPt))
    $pres.SaveAs($Out, 24)
    Write-Output "saved $Out"
} finally {
    $pres.Saved = -1
    $pres.Close()
    if (-not $wasRunning) { $app.Quit() }
}
