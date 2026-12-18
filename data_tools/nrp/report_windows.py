"""Offline paired comparison of shorter VIIRS histories with the V2 10-day runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS, compare


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
OUT = OUTPUTS / "unified_wildfire_windows"
V2 = OUTPUTS / "unified_wildfire_v2"
LENGTHS = (10, 8, 5, 3, 2, 1)
ARMS = ("plain", "graph")
CHANNELS = ("af", "ba", "d1", "d2", "d3", "d4", "d5")
RECIPE = dict(base="bce_dice", physics="arrival", aug="raw")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_plan(plan, original):
    manifest = read(OUTPUTS / "nrp_unified_wildfire_v1" / "input" / "manifest.json")
    settings = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if plan.get("original", digest) != digest or original["original"] != digest:
        raise ValueError("The cached 10-day protocol differs between studies")
    if (plan.get("reference", original["plan_id"]) != original["plan_id"]
            or any(original["files"][k] != v for k, v in plan.get("files", {}).items()
                   if k in original["files"])):
        raise ValueError("The reference plan or shared V2 training sources differ")
    expected = {(f"win{n:02}_{arm}", s) for n in LENGTHS[1:] for arm in ARMS for s in SEEDS}
    rows = plan["rows"]
    if (len(rows) != len(expected) or len({r["run_id"] for r in rows}) != len(rows)
            or {(r["kind"], r["seed"]) for r in rows} != expected
            or any(r["days"] != int(r["kind"][3:5]) for r in rows if "days" in r)
            or any(r[k] != v for r in rows for k, v in RECIPE.items())):
        raise ValueError("Expected 30 unique, matched runs with BCE+Dice, arrival and raw inputs")
    return manifest


def baseline(split, plan, manifest):
    for arm in ARMS:
        for seed in SEEDS:
            rid = f"{seed}_v2_{arm}_bce_dice_arrival_raw"
            val = read(V2 / "validation" / (rid + ".json"))
            fields = dict(RECIPE, kind="v2_" + arm, run_id=rid, seed=seed, plan_id=plan["plan_id"])
            if any(val[k] != v for k, v in fields.items()):
                raise ValueError(f"Inconsistent V2 reference {rid}")
            if split == "test":
                # Top-level score, iou and event_counts in V2 records are validation data.
                r = read(V2 / "records" / (rid + ".json"))
                if any(r[k] != v for k, v in fields.items()) or r["epoch"] != val["epoch"]:
                    raise ValueError(f"Inconsistent V2 checkpoint {rid}")
                if {e: v["windows"] for e, v in r["events"].items()} != {
                        e: len(anchors) for e, anchors in manifest.items()}:
                    raise ValueError(f"Different test windows for {rid}")
                val = dict(fields, epoch=r["epoch"],
                           event_counts={e: v["counts"] for e, v in r["events"].items()})
            yield 10, arm, val


def available(root, split, plan, epochs):
    known = {row["run_id"]: row for row in plan["rows"]}
    for f in sorted((root / split).glob("*.json")):
        r = read(f)
        if (f.stem not in known or r["id"] != plan["id"] or r.get("split", split) != split
                or any(r[k] != v for k, v in known[f.stem].items())):
            raise ValueError(f"Wrong plan, record or split in {f}")
        if epochs.setdefault(f.stem, r["epoch"]) != r["epoch"]:
            raise ValueError(f"Validation and test checkpoints differ in {f}")
        key, arm = r["kind"].split("_")
        yield int(key[3:]), arm, r


def per_seed(split, days, arm, r, events, support):
    counts = r["event_counts"]
    if set(counts) != set(events) or r["epoch"] not in range(1, 41):
        raise ValueError(f"Missing fires or invalid epoch in {r['run_id']}")
    a = np.asarray([counts[e] for e in events])
    if a.shape != (len(events), 7, 3) or a.dtype.kind not in "iu" or (a < 0).any():
        raise ValueError(f"Invalid TP/FP/FN in {r['run_id']}")
    truth = a[..., 0] + a[..., 2]
    if support is not None and not np.array_equal(truth, support):
        raise ValueError(f"Target support differs from the 10-day reference in {r['run_id']}")
    union = a.sum(-1)
    iou = np.divide(a[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0).mean(0)
    front = iou[2:].mean()
    score = (iou[0] + iou[1] + front) / 3
    if not np.allclose([score, *iou], [r.get("score", score), *r.get("iou", iou)], rtol=0, atol=1e-7):
        raise ValueError(f"Recomputed IoU does not match {r['run_id']}")
    return truth, dict(split=split, days=days, model=arm, seed=r["seed"], run_id=r["run_id"],
                       epoch=r["epoch"], score=float(score), front=float(front),
                       **dict(zip(CHANNELS, iou.tolist())))


def contrast(groups, seed_rows, ref, target):
    d = compare(groups["graph"], groups["plain"])
    for arm, key in (("plain", "control_days"), ("graph", "graph_days")):
        d[key] = np.mean([[r[k] for k in CHANNELS[2:]] for r in seed_rows
                          if r["model"] == arm], axis=0).tolist()
    d["positive_seeds"] = sum(x > 0 for x in d["by_seed"])
    d["positive_fires"] = sum(x > 0 for x in d["by_event"])
    d["met"] = bool(d["delta"] >= target["three_task_gain"]
                    and d["positive_seeds"] >= target["positive_seeds"]
                    and d["delta_empty0"] > target["min_empty_zero_gain"]
                    and d["delta_positive"] is not None
                    and d["delta_positive"] >= target["positive_truth_gain"])
    if ref is None:
        ref = d
    if d["events"] != ref["events"]:
        raise ValueError("Different event order in paired window contrasts")
    # Resample the same fires for both windows and both arms, with the seeds fixed.
    delta = np.subtract(d["by_event"], ref["by_event"])
    draws = np.random.default_rng(731).integers(len(delta), size=(10000, len(delta)))
    d.update(plain_vs_plain10=d["control"] - ref["control"],
             graph_vs_graph10=d["graph"] - ref["graph"],
             graph_vs_plain10=d["graph"] - ref["control"],
             gain_change=d["delta"] - ref["delta"],
             gain_change_ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
    return d


def collect(root, plan, original, manifest, split, epochs, seeds):
    records = list(baseline(split, original, manifest))
    records.extend(available(root, split, plan, epochs))
    support = None
    progress, pairs = {}, {}
    for n in LENGTHS:
        groups = {a: [r for days, arm, r in records if n == days and arm == a] for a in ARMS}
        progress[n] = {a: sorted(r["seed"] for r in rows) for a, rows in groups.items()}
        rows = []
        for arm in ARMS:
            for r in groups[arm]:
                support, row = per_seed(split, n, arm, r, sorted(manifest), support)
                rows.append(row)
        seeds.extend(rows)
        if len(rows) != 2 * len(SEEDS):
            continue
        if len({r["parameters"] for arm in ARMS for r in groups[arm] if "parameters" in r}) > 1:
            raise ValueError(f"Parameter counts differ at {n} days")
        pairs[n] = contrast(groups, rows, pairs.get(10), plan["target"])
    result = dict(completed=len(records) - len(SEEDS) * len(ARMS), expected=len(plan["rows"]),
                  progress=progress, pairs=pairs)
    if len(pairs) == len(LENGTHS):
        result["mean_short"] = {
            k: float(np.mean([pairs[n][k] for n in LENGTHS[1:]]))
            for k in ("control", "graph", "delta", "plain_vs_plain10", "graph_vs_graph10",
                      "gain_change", "graph_vs_plain10")
        }
    return result


def paired_row(split, days, d):
    row = dict(split=split, days=days, plain=d["control"], graph=d["graph"], delta=d["delta"],
               ci95_low=d["ci95"][0], ci95_high=d["ci95"][1], delta_empty0=d["delta_empty0"],
               delta_positive=d["delta_positive"], positive_seeds=d["positive_seeds"],
               positive_fires=d["positive_fires"], fires=len(d["events"]), met=d["met"],
               plain_vs_plain10=d["plain_vs_plain10"], graph_vs_graph10=d["graph_vs_graph10"],
               graph_vs_plain10=d["graph_vs_plain10"], gain_change=d["gain_change"],
               change_low=d["gain_change_ci95"][0], change_high=d["gain_change_ci95"][1])
    for seed, delta in zip(d["seeds"], d["by_seed"]):
        row[f"delta_{seed}"] = delta
    for arm, tasks, daily in (("plain", "control_tasks", "control_days"),
                              ("graph", "graph_tasks", "graph_days"), ("delta", "task_delta", "day_delta")):
        for key, value in zip(("af", "ba", "front", *CHANNELS[2:]), d[tasks] + d[daily]):
            row[f"{arm}_{key}"] = value
    return row


def pct(x):
    return f"{100*x:.3f}"


def signed(x):
    return "—" if x is None else f"{100*x:+.3f}"


def ci(bounds):
    return " 至 ".join(map(signed, bounds))


def table(lines, heads, rows):
    def line(cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    line(heads)
    line(["---"] + ["---:"] * (len(heads) - 1))
    for r in rows:
        line(r)
    lines.append("")


def section(lines, label, data):
    pairs = data["pairs"]
    short = [d for n, d in pairs.items() if n < 10]
    lines.extend([f"## {label}", "",
                  f"新记录 **{data['completed']}/{data['expected']}**，已有 **{len(short)}/5** 个短窗口完成配对。"
                  "10 天数据沿用 V2，仅在两种模型均有三个种子时报告差值。", ""])
    if short:
        lines.extend([f"完成配对的短窗口中，Graph 有 **{sum(d['delta'] > 0 for d in short)}** 个超过同窗口 Plain，"
                      f"**{sum(d['graph_vs_plain10'] > 0 for d in short)}** 个超过 10 天 Plain，"
                      f"**{sum(d['met'] for d in short)}** 个达到约定的增益标准。", ""])
    if "mean_short" in data:
        m = data["mean_short"]
        lines.extend([f"五个短窗口等权平均后，Plain 为 {pct(m['control'])}%，Graph 为 {pct(m['graph'])}%，"
                      f"平均图增益为 {signed(m['delta'])} 个百分点，较 10 天的图增益变化 {signed(m['gain_change'])} 个百分点。"
                      "各窗口共用同一批火场，不能视为五组独立样本。", ""])
    rows = []
    for n in LENGTHS:
        progress = data["progress"][n]
        status = " / ".join(str(len(progress[a])) for a in ARMS)
        if n in pairs:
            d = pairs[n]
            rows.append([n, status, pct(d["control"]), pct(d["graph"]), signed(d["delta"]),
                         ci(d["ci95"]), f"{d['positive_fires']}/{len(d['events'])}", "是" if d["met"] else "否"])
        else:
            rows.append([n, status, "—", "—", "—", "—", "—", "未齐"])
    table(lines, ["天数", "种子数 P / G", "Plain", "Graph", "图增益", "95% 区间", "提升火场", "达标"], rows)
    if not short:
        return
    lines.extend(["### 相对 10 天的变化", "",
                  "图增益变化等于该窗口的图增益减去 10 天图增益。它为正时，Graph 相对同窗口 Plain 的表现改善，"
                  "仍需看最后一列判断 Graph 能否超过 10 天 Plain。", ""])
    table(lines, ["天数", "Plain 对自身", "Graph 对自身", "图增益变化", "变化的 95% 区间", "Graph 对 10 天 Plain"],
          [[n, signed(d["plain_vs_plain10"]), signed(d["graph_vs_graph10"]), signed(d["gain_change"]),
            ci(d["gain_change_ci95"]), signed(d["graph_vs_plain10"])] for n, d in pairs.items() if n < 10])
    lines.extend(["### 各种子和不同空掩膜处理下的图增益", ""])
    table(lines, ["天数", "种子 42", "种子 43", "种子 45", "提升种子", "空集计 0", "仅真值非空"],
          [[n, *map(signed, d["by_seed"]), f"{d['positive_seeds']}/3", signed(d["delta_empty0"]),
            signed(d["delta_positive"])] for n, d in pairs.items()])
    lines.extend(["### 三项任务与逐日蔓延", ""])
    detail = []
    for n, d in pairs.items():
        detail.extend([[n, "Plain", *map(pct, d["control_tasks"] + d["control_days"])],
                       [n, "Graph", *map(pct, d["graph_tasks"] + d["graph_days"])],
                       [n, "图增益", *map(signed, d["task_delta"] + d["day_delta"])]])
    table(lines, ["天数", "模型", "AF", "BA", "蔓延均值", "D1", "D2", "D3", "D4", "D5"], detail)


def report(result):
    t = result["target"]
    lines = ["# TS-SatFire 影像历史长度与图结构对比", "",
             "每次只使用截至同一预测日的最近若干天影像。更早的输入位置填零，峰值、均值和变化量只用保留的观测计算。"
             "一天输入下变化量为零。地形、标签、预测日期和五天预测期固定。"
             "两组均用 BCE + Dice 和首次到达约束，无数据增强。Plain 仅用自身消息，Graph 额外聚合相邻地形图节点。", "",
             "**图增益 = 同窗口 Graph − Plain。** IoU 用百分数，差值用百分点。"
             "综合分是活动火 AF、累计烧毁区 BA 和五日新增烧毁区 D1–D5 均值的等权平均。"
             "每场火先合并各窗口的像素计数，再按火场和种子等权平均。真值与预测都为空时主指标计 1。", "",
             f"约定的增益标准要求综合增益至少 {pct(t['three_task_gain'])} 个百分点，"
             f"至少 {t['positive_seeds']} 个种子提升，空集计 0 时增益大于 {pct(t['min_empty_zero_gain'])} 个百分点，"
             f"按每个输出仅计真值非空火场时增益至少 {pct(t['positive_truth_gain'])} 个百分点。"
             "这些条件用于描述实际增益，不代表统计显著性。", "",
             "种子 42、43、45 是早期实验后筛选的子集。本次沿用已有的 40 个训练火场（419 个窗口）、"
             "7 个验证火场（73 个窗口）和 12 个测试火场（121 个窗口）。按验证综合分选取权重。"
             "既往实验已使用这些测试火场，本轮为探索性分析。95% 区间固定种子，按配对火场重复抽样 10,000 次，"
             "未对多窗口比较或模型选择作校正。区间包含零时，差异方向仍有不确定性。", "",
             "[实验计划](plan.json) · [逐种子记录](by_seed.csv) · [配对总表](paired.csv) · [逐场差异](paired.json) · "
             "[10 天参考记录](../unified_wildfire_v2/records/)", "",
             "CSV 和 JSON 中的 IoU 及差值均以小数保存。未齐的组可在逐种子记录中查看，横线表示尚无配对结果或指标不可计算。", ""]
    for split, label in (("test", "测试集"), ("val", "验证集")):
        section(lines, label, result[split])
    return "\n".join(lines)


def main(root=OUT):
    plan, original = read(root / "plan.json"), read(V2 / "plan.json")
    manifest = verify_plan(plan, original)
    result = dict(id=plan["id"], reference_id=original["plan_id"], target=plan["target"])
    epochs, seeds, rows = {}, [], []
    for split in ("val", "test"):
        data = collect(root, plan, original, manifest[split], split, epochs, seeds)
        result[split] = data
        rows.extend(paired_row(split, days, d) for days, d in data["pairs"].items())
        print(split, f"{data['completed']}/{data['expected']}", "paired", list(data["pairs"]))
    for name, values in (("paired.csv", rows), ("by_seed.csv", seeds)):
        with (root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (root / "paired.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                                     encoding="utf-8")
    (root / "report_zh.md").write_text(report(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    main(parser.parse_args().root)
