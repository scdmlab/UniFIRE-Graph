"""Local V12 validation gate and paired fire-level reports. No cluster imports."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[2] / "outputs" / "unified_wildfire_v12"
DAYS = (10, 8, 5, 3, 2, 1)
SEEDS = (42, 43, 45)
CONTROLS = ("node", "uniform")
CANDIDATES = ("affinity", "transport", "dual")
PREVIOUS = {"message": "unified_wildfire_v8", "local": "unified_wildfire_v11"}
REFS = (*PREVIOUS, *CONTROLS)
METRICS = ("iou", "af", "ba", "front", "positive_front", "d1", "d2", "d3", "d4", "d5")
LABELS = ("综合", "AF", "BA", "FFPM", "非空 FFPM", "D1", "D2", "D3", "D4", "D5")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def label(k):
    return {"message": "V8 Message", "local": "V11 Local"}.get(k, "V12 " + k.capitalize())


def plan_order(plan):
    expected = {f"{s}_{k}" for s in SEEDS for k in CONTROLS + CANDIDATES}
    rows = plan["rows"]
    if (not plan["id"] or len(rows) != len(expected) or {r["run_id"] for r in rows} != expected
            or any(r["run_id"] != f"{r['seed']}_{r['kind']}" for r in rows)
            or sorted(plan["days"], reverse=True) != list(DAYS)):
        raise ValueError("Expected 15 distinct V12 runs over six histories")
    return tuple(dict.fromkeys(r["kind"] for r in rows if r["kind"] in CANDIDATES))


def load(root, plan, split, arms, stamps):
    """Return IoUs indexed by history, seed, fire, output and common truth support."""
    events = support = None
    cubes = {}
    for k in (*PREVIOUS, *arms):
        folder = root.parent / PREVIOUS[k] if k in PREVIOUS else root
        protocol = read(folder / "plan.json") if k in PREVIOUS else plan
        if protocol.get("original") != plan.get("original", protocol.get("original")):
            raise ValueError(f"Data protocol mismatch in {folder}")
        items = []
        for d in DAYS:
            by_seed = []
            for s in SEEDS:
                rid = f"{s}_{k}"
                path = folder / split / f"{rid}_{d:02d}.json"
                r = read(path)
                expected = dict(seed=s, kind=k, run_id=rid, id=protocol["id"], days=d, split=split)
                if any(r.get(a) != b for a, b in expected.items()) or r.get("inference") == "d4":
                    raise ValueError(f"Wrong record identity or inference in {path}")
                stamp = (r["checkpoint_sha256"], r["epoch"], r.get("selection_score"))
                if (not re.fullmatch("[0-9a-f]{64}", stamp[0])
                        or not 1 <= stamp[1] <= protocol.get("epochs", 40)
                        or stamps.setdefault(rid, stamp) != stamp):
                    raise ValueError(f"Checkpoint mismatch in {path}")
                if k == "local" and stamp[0] != protocol["initial"][str(s)]["sha256"]:
                    raise ValueError(f"V11 source mismatch in {path}")
                counts = r["event_counts"]
                if events is None:
                    events = sorted(counts)
                if len(events) != {"val": 7, "test": 12}[split] or sorted(counts) != events:
                    raise ValueError(f"Different event panel in {path}")
                x = np.array([counts[e] for e in events])
                if x.shape != (len(events), 7, 3) or x.dtype.kind not in "iu" or (x < 0).any():
                    raise ValueError(f"Invalid TP, FP, FN in {path}")
                positives = x[..., 0] + x[..., 2]
                if support is None:
                    support = positives
                if not np.array_equal(positives, support) or not support.any(0).all():
                    raise ValueError(f"Unpaired or missing truth support in {path}")
                union = x.sum(-1)
                iou = np.divide(x[..., 0], union, out=np.ones(union.shape), where=union > 0)
                avg = iou.mean(0)
                score = (avg[0] + avg[1] + avg[2:].mean()) / 3
                if not np.allclose([score, *avg], [r["score"], *r["iou"]], atol=1e-7, rtol=0):
                    raise ValueError(f"Counts and reported scores disagree in {path}")
                by_seed.append(iou)
            items.append(by_seed)
        cubes[k] = np.asarray(items)
    return cubes, support[:, 2:] > 0


def metrics(values, present):
    """Aggregate the last two axes (fire and output) for either points or paired changes."""
    avg = values.mean(-2)
    af, ba, front = avg[..., 0], avg[..., 1], avg[..., 2:].mean(-1)
    positive = ((values[..., 2:] * present).sum(-2) / present.sum(-2)).mean(-1)
    return np.concatenate((np.stack(((af + ba + front) / 3, af, ba, front, positive), -1),
                           avg[..., 2:]), axis=-1)


def summarize(split, cubes, present, stamps):
    rows = {}
    for k, cube in cubes.items():
        values = metrics(cube, present)
        for j, s in enumerate(SEEDS):
            if split == "val" and k != "local":
                score = .75 * values[:, j, 0].mean() + .25 * values[0, j, 0]
                stamp = stamps[f"{s}_{k}"]
                if stamp[2] is None or not np.isclose(score, stamp[2], rtol=0, atol=1e-7):
                    raise ValueError(f"Validation checkpoint score mismatch for {s}_{k}")
        for d, v in zip((*DAYS, "mean"), (*values, values.mean(0))):
            row = dict(split=split, kind=k, days=d, **dict(zip(METRICS, v.mean(0))))
            for j, s in enumerate(SEEDS):
                row[f"epoch_{s}"] = stamps[f"{s}_{k}"][1]
                row.update({f"{m}_{s}": x for m, x in zip(METRICS, v[j])})
            rows[k, d] = row
    return rows


def decision(rows, order):
    """Strict wins on unrounded validation means. Retain the first plan entry on ties."""
    if any(row["split"] != "val" for row in rows.values()):
        raise ValueError("Selection requires validation records only")
    details = {}
    for k in order:
        mean, ten = rows[k, "mean"]["iou"], rows[k, 10]["iou"]
        changes = {ref: mean - rows[ref, "mean"]["iou"] for ref in REFS}
        wins = sum(rows[k, d]["iou"] > rows["message", d]["iou"] for d in DAYS)
        delta10 = ten - rows["message", 10]["iou"]
        positive = rows[k, "mean"]["positive_front"] - rows["message", "mean"]["positive_front"]
        passed = min(changes.values()) > 0 and delta10 > 0 and wins >= 4 and positive >= -.001 - 1e-14
        details[k] = dict(changes=changes, wins=wins, ten=delta10, positive=positive,
                          passed=bool(passed), rank=.75 * mean + .25 * ten)
    winner = max((k for k in order if details[k]["passed"]),
                 key=lambda k: details[k]["rank"], default=None)
    return winner, details


def validation(root):
    plan = read(root / "plan.json")
    order = plan_order(plan)
    stamps = {}
    cubes, present = load(root, plan, "val", CONTROLS + order, stamps)
    rows = summarize("val", cubes, present, stamps)
    winner, details = decision(rows, order)
    return plan, stamps, rows, winner, details


def choose(root=OUT):
    """Read only plans and complete validation records. Never inspect a test lock or test files."""
    return validation(Path(root))[3]


def test_rows(root, plan, stamps, winner):
    if winner is None:
        raise ValueError("No eligible V12 arm. Test is disabled.")
    lock = read(root / "selection.json")
    arms = (*CONTROLS, winner)
    hashes = {f"{s}_{k}": stamps[f"{s}_{k}"][0] for k in arms for s in SEEDS}
    if (lock["id"] != plan["id"] or lock["kind"] != winner
            or sorted(lock["run_ids"]) != sorted(hashes) or lock["checkpoints"] != hashes):
        raise ValueError("Test lock must match the validation winner and both controls at all seeds")
    cubes, present = load(root, plan, "test", arms, stamps)
    rows = summarize("test", cubes, present, stamps)
    # Paired bootstrap: average over fixed seeds and histories within fire first.
    n = len(present)
    draws = np.random.default_rng(731).integers(n, size=(10_000, n))
    mask = present[draws]
    keep = mask.any(1).all(1)
    for ref in REFS:
        diff = (cubes[winner] - cubes[ref]).mean(1)
        for d, values in zip((*DAYS, "mean"), (*diff, diff.mean(0))):
            row = rows[winner, d]
            with np.errstate(invalid="ignore"):
                estimates = metrics(values[draws], mask)
            for j, key in enumerate(METRICS):
                x = estimates[keep, j] if key == "positive_front" else estimates[:, j]
                lo, hi = np.quantile(x, [.025, .975])
                suffix = f"{ref}_{key}"
                row[f"delta_{suffix}"] = row[key] - rows[ref, d][key]
                row[f"ci_low_{suffix}"], row[f"ci_high_{suffix}"] = lo, hi
    return rows


def table(lines, header, body):
    for row in [header, ["---"] * len(header), *body]:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def pct(x):
    return f"{100*x:.3f}"


def gain(x):
    return f"{100*x:+.3f}"


def stability(root, plan, phase, winner):
    """Describe sensitivity of fixed models, never rerank the validation candidates here."""
    candidates = CANDIDATES if phase == "val" else (winner,)
    cubes, _ = load(root, plan, phase, CONTROLS + candidates, {})
    lines = ["### 分火场与分种子核对", "",
             "固定已选权重，将每场火的六时长和三个种子取平均。逐次剔除一场火，列出其余火场的综合差值范围。"
             "这是对单场火影响的描述，未重新选模，也不用于筛选。各列差值单位为百分点。", ""]
    body = []
    for k in candidates:
        for ref in ("message", "node", "uniform"):
            x = (cubes[k] - cubes[ref]).mean(0)
            score = (x[...,0]+x[...,1]+x[...,2:].mean(-1))/3
            by_fire, by_seed = score.mean(0), score.mean(1)
            omitted = (by_fire.sum()-by_fire)/(len(by_fire)-1)
            body.append([label(k), label(ref), gain(score.mean()),
                         f"{(by_fire>0).sum()}/{len(by_fire)}",
                         f"[{gain(omitted.min())}, {gain(omitted.max())}]",
                         *map(gain, by_seed)])
    table(lines, ["模型","对照","均值差","胜出火场","逐次剔除一场","种子 42","种子 43","种子 45"],body)
    return "\n".join(lines)+"\n"


def section(lines, title, rows):
    arms = list(dict.fromkeys(k for k, d in rows))
    lines.extend([f"## {title}", "", "### 六种历史长度的平均 IoU（%）", ""])
    table(lines, ["模型", *LABELS],
          [[label(k), *[pct(rows[k, "mean"][m]) for m in METRICS]] for k in arms])
    lines.extend(["### 各输入时长的综合 IoU（%）", ""])
    table(lines, ["天数", *map(label, arms)],
          [[d, *[pct(rows[k, d]["iou"]) for k in arms]] for d in DAYS])


def report(rows, winner, details, test):
    status = f"验证集选定 **{label(winner)}**。" if winner else "没有候选通过验证门槛，本轮不进入测试。"
    if winner:
        status += "下文列出锁定模型和对照的测试结果。" if test else "本报告仅包含验证结果。"
    lines = ["# V12 图消息传递实验", "", status, "",
             "五组都保留 V8 Message 的原图和新增分支的投影层，从头训练 40 轮。新分支对照 Node 只取自身，"
             "Uniform 平均 3×3 有效邻域。Affinity 在接收端归一化，Transport 在发送端分配消息，"
             "Dual 对火烧历史使用前者，对近期活动使用后者。五组各有 335,723 个参数。对照检验新增连边的作用。"
             "V11 Local 额外经过微调和远期校准，作为历史参考。", "",
             "各火场先合并所有时点的 TP、FP、FN，再计算 IoU，空并集计 1。火场、种子和输入时长分别等权。"
             "五日 FFPM 为 D1 至 D5 新增烧毁区 IoU 的平均值。非空 FFPM 逐预测日仅计真实新增非空的火场。"
             "综合 IoU 对 AF、BA、五日 FFPM 等权。", "",
             "种子 42、43、45 经过早期筛选。12 场测试火灾此前用于开发，结果属于探索性证据。"
             "每个模型每个种子在所有时长使用同一检查点。", "",
             "[实验计划](plan.json) · [完整数据及逐种子分数（小数）](scores.csv)", "",
             "## 验证集筛选", "",
             "候选的六时长平均综合 IoU 须超过全部四个对照，且在 10 天和至少 4 个时长超过 V8 Message。"
             "相对 V8 Message，非空 FFPM 最多下降 0.10 个百分点。"
             "合格候选按六时长均值 75% 加 10 天综合分 25% 排序，同分按计划顺序。使用未舍入值判断。", "",
             "差值均为候选减对照，单位为百分点。胜出时长数、10 天差和非空 FFPM 差均相对 V8。", ""]
    table(lines, ["候选", *["对 " + label(k) for k in REFS], "胜出时长数", "10 天差", "非空 FFPM 差", "加权分 (%)", "通过"],
          [[label(k), *[gain(x) for x in v["changes"].values()], f"{v['wins']}/6", gain(v["ten"]),
            gain(v["positive"]), pct(v["rank"]), "是" if v["passed"] else "否"] for k, v in details.items()])
    section(lines, "验证集（7 场火）", rows)
    if test:
        section(lines, "测试集（12 场火）", test)
        lines.extend([f"### {label(winner)} 相对各对照的差值和 95% 区间（百分点）", "",
                      "按火场配对重采样 10,000 次，保留配对的全部种子及历史长度。非空 FFPM 的区间排除"
                      "任一预测日缺少真实新增的重采样。区间未校正多重比较、模型选择或种子筛选。", ""])
        def interval(d, ref, m):
            r = test[winner, d]
            suffix = f"{ref}_{m}"
            return (gain(r["delta_" + suffix]) + " [" + gain(r["ci_low_" + suffix])
                    + ", " + gain(r["ci_high_" + suffix]) + "]")
        table(lines, ["输入时长", "对照", *LABELS[:5]],
              [[("六时长均值" if d == "mean" else "10 天"), label(ref),
                *[interval(d, ref, m) for m in METRICS[:5]]] for d in ("mean", 10) for ref in REFS])
    return "\n".join(lines) + "\n"


def main(phase, root=OUT):
    root = Path(root)
    plan, stamps, rows, winner, details = validation(root)
    test = test_rows(root, plan, stamps, winner) if phase == "test" else {}
    text = report(rows, winner, details, test)
    text += "\n## 稳健性核对\n\n验证集\n\n"+stability(root,plan,"val",winner)
    if test:
        text += "\n测试集\n\n"+stability(root,plan,"test",winner)
    data = [*rows.values(), *test.values()]
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    (root / "report_zh.md").write_text(text, encoding="utf-8")
    print(f"V12 {phase} complete. Validation choice: {winner}.")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("val", "test"))
    main(parser.parse_args().phase)
