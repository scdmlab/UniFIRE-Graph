"""Build a self-contained, local HTML snapshot of the five-seed reports."""
import csv
import json
import math
from pathlib import Path

if __package__:
    from .five_report import N_BOOT, SEPARATE, SWIN_PAIR, EXTERNAL, comparisons, is_swin, plan_info
else:
    from five_report import N_BOOT, SEPARATE, SWIN_PAIR, EXTERNAL, comparisons, is_swin, plan_info


METRICS = ("ba", "af", "ffpm", "d1", "d2", "d3", "d4", "d5", "composite")
FIELDS = [f"{mode}_{k}" for mode in ("nonempty", "legacy", "zero") for k in METRICS]
FIELDS += ["alarm_rate", "alarm_groups", "empty_groups"]


def number(value):
    if not value.strip():
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Non-finite score")
    return x


def snapshot(out, plan, info):
    """Only propagate scores for a completed system within its own split."""
    pid = plan["id"]
    days = list(map(str, plan["days"]))
    seeds = list(map(str, plan["seeds"]))
    swin = is_swin(plan)
    _, sources = plan_info(plan)
    systems = list(sources)
    separate = SWIN_PAIR[1] if swin else SEPARATE
    pairs = [(a,b) for a,b in comparisons(plan) if a in systems and b in systems]
    tables = {"oof": {}, "val": {}}
    effects = {split: [{} for p in pairs] for split in tables}

    def read(name):
        with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["plan"] != pid or row["split"] not in tables:
                    raise ValueError(f"Plan or split mismatch in {name}")
                yield row, tables[row["split"]]

    def scores(row):
        return [number(row[k]) for k in FIELDS]

    for row, table in read("overall"):
        key = row["model"]
        n, total, done = (int(row[k]) for k in ("received", "expected", "complete_seeds"))
        complete = row["status"] == "complete"
        if (key in table or not 0 <= n <= total or total == 0 or not 0 <= done <= len(seeds)
                or complete != (n == total) or complete != (done == len(seeds))):
            raise ValueError(f"Invalid progress for {key}")
        table[key] = dict(n=n, total=total, seeds=done, complete=complete,
                          scores={"all:all": scores(row)} if complete else {})

    for name in ("seed_scores", "history_scores"):
        for row, table in read(name):
            entry = table[row["model"]]
            if not entry["complete"]:
                raise ValueError(f"Unexpected partial score in {name}")
            slot = row.get("input_days", "all") + ":" + row["seed"]
            if slot in entry["scores"]:
                raise ValueError(f"Duplicate score in {name}")
            entry["scores"][slot] = scores(row)

    grid = {f"{d}:{s}" for d in ["all", *days] for s in ["all", *seeds]}
    for split, table in tables.items():
        if list(table) != systems or info[split] != sum(m["complete"] for m in table.values()):
            raise ValueError(f"System or progress mismatch in {split}")
        for k,entry in table.items():
            if entry["complete"] and entry["scores"].keys() != grid:
                raise ValueError(f"Incomplete score grid for {split} {k}")
    entries = [m for table in tables.values() for m in table.values()]
    if (info.get("id", pid) != pid or info["received"] != sum(m["n"] for m in entries)
            or info["expected"] != sum(m["total"] for m in entries)):
        raise ValueError("Snapshot status disagrees with overall.csv")
    for row, table in read("comparisons"):
        left, right = row["left"], row["right"]
        effect = effects[row["split"]][pairs.index((left, right))]
        if not (table[left]["complete"] and table[right]["complete"]) or row["metric"] in effect:
            raise ValueError(f"Unexpected comparison for {left}, {right}")
        effect[row["metric"]] = [number(row[k]) for k in ("estimate", "lo", "hi", "n_boot")]
    status = {k: info[k] for k in ("at", "fits", "target", "counts", "received", "expected",
                                   "oof", "val", "complete")}
    status["devices"]=info.get("devices",{})
    status["gpu_fits"]=info.get("gpu_fits",{})
    return dict(plan=pid, info=status, systems=systems, days=days, seeds=seeds, pairs=pairs,
                swin=swin, external={} if swin else EXTERNAL, separate=separate,
                specialistKeys=sources.get(separate, ()), mainPair=comparisons(plan)[0],
                tables=tables, effects=effects, boot=N_BOOT, fields=FIELDS,
                sources=len(plan["models"]), pretrain=bool(plan.get("pretrain")),
                calibrated=[m["key"] for m in plan["models"] if m.get("calibration")])


def generate_view(out, plan, info):
    """Read the four CSVs written by five_report.generate and replace index.html atomically."""
    out = Path(out)
    data = snapshot(out, plan, info)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if data["swin"]:
        title = "SwinUNETR-3D 联合与独立训练"
        nav = '<a href="../index.html">返回五种子主表</a>'
        note = ("两侧均用 BCE + Dice，均无 arrival。Swin Unified 训练一个三任务模型。"
                "Swin Separate 分别训练三个专项模型，每个模型的轮次相同，整套系统的训练计算量不同。")
    else:
        title = "野火多任务实验总表"
        nav = '<a href="swin_pair/index.html">SwinUNETR-3D 联合与独立训练补充表</a>'
        note = "V10、V11 校准复用同折同种子 V9 Focus 的第 16 轮权重，无需单独训练。"
    template = template.replace("__TITLE__",title).replace("__NAV__",nav).replace("__NOTE__",note)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    content = template.replace("__SNAPSHOT__", payload.replace("<", "\\u003c"))
    dest = out / "index.html"
    tmp = dest.with_suffix(".html.tmp")
    tmp.write_bytes(content.encode("utf8"))
    tmp.replace(dest)
    return dest
