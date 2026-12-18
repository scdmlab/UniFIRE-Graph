"""Exploratory state, fire and space-time cluster influence diagnostics.

No fitting, no checkpoint selection. Read counts from existing test runs only.
An optional raw imagery root enables a bounding-box and observation-date audit.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

from metrics_v3 import SEEDS
from report_v5 import validate
from report_windows import CHANNELS, LENGTHS, OUTPUTS, pct, read, signed, table


OUT = OUTPUTS / "unified_wildfire_v6_review"
MANIFEST = OUTPUTS / "nrp_unified_wildfire_v1/input/manifest.json"
MODELS = {"space": 6, "self": 6, "plain": 6, "message": 8, "focus": 9}
PAIRS = (("space", "self"), ("space", "plain"), ("focus", "message"))
METRICS = ("iou", "af", "ba", "front", *CHANNELS[2:])


def state(event):
    match = re.fullmatch(r"US_2021_([A-Z]{2})\d+", event)
    if match is None:
        raise ValueError(f"Unexpected 2021 event identifier {event}")
    return match[1]


def panel(manifest):
    """Return matched channel IoU matrices, averaged over seeds but not fires."""
    protocol = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    events = sorted(manifest["test"])
    if set(events) & (set(manifest["train"]) | set(manifest["val"])):
        raise ValueError("Event identifier appears in both development and test")
    support = None
    models = {}
    for name, version in MODELS.items():
        folder = OUTPUTS / f"unified_wildfire_v{version}"
        plan = read(folder / "plan.json")
        runs = {r["run_id"]: r for r in plan["rows"]}
        if plan["original"] != digest or tuple(plan["days"]) != LENGTHS or tuple(plan["seeds"]) != SEEDS:
            raise ValueError(f"Protocol mismatch in {folder}")
        all_seeds = []
        for seed in SEEDS:
            rid = f"{seed}_{name}"
            by_length = []
            stamp = None
            for length in LENGTHS:
                file = folder / "test" / f"{rid}_{length:02d}.json"
                record = read(file)
                fields = dict(runs[rid], id=plan["id"], split="test", days=length, seed=seed, kind=name)
                if (any(record[k] != v for k, v in fields.items()) or record.get("inference") == "d4"
                        or not 1 <= record["epoch"] <= plan["epochs"]):
                    raise ValueError(f"Wrong run or split in {file}")
                key = record["checkpoint_sha256"], record["epoch"]
                if not re.fullmatch("[0-9a-f]{64}", key[0]) or stamp not in (None, key):
                    raise ValueError(f"Unmatched checkpoint {file}")
                stamp = key
                counts = np.asarray([record["event_counts"][e] for e in events])
                if support is None:
                    support = counts[..., 0] + counts[..., 2]
                validate(record, events, support)
                union = counts.sum(-1)
                by_length.append(np.divide(counts[..., 0], union,
                                           out=np.ones_like(union, dtype=float), where=union > 0))
            all_seeds.append(by_length)
        scores = np.mean(all_seeds, axis=0)
        models[name] = np.concatenate([scores, scores.mean(axis=0, keepdims=True)])
    return models, support


def overlaps(raw, test):
    """Flag overlapping crop boxes with at least one shared input/target date."""
    if not raw.is_dir():
        return [], {}
    import rasterio
    from rasterio.windows import Window

    tiles, dates, edges = {}, {}, []
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        for event in sorted(test):
            files = sorted((raw / event / "VIIRS_Day").glob("*_VIIRS_Day.tif"))
            if not files or max(test[event]) + 5 >= len(files):
                raise ValueError(f"Incomplete VIIRS calendar for {event}")
            with rasterio.open(files[0]) as ref:
                if ref.crs.to_epsg() != 4326 or not ref.transform.is_rectilinear:
                    raise ValueError("Crop intersection audit expects rectilinear WGS84 rasters")
                crop = Window((ref.width - 256) // 2, (ref.height - 256) // 2, 256, 256)
                tiles[event] = ref.window_bounds(crop)
            dates[event] = {files[t].name[:10] for i in test[event] for t in range(i - 9, i + 6)}
    components = [{e} for e in sorted(test)]
    for left, right in itertools.combinations(sorted(test), 2):
        a, b = tiles[left], tiles[right]
        common = dates[left] & dates[right]
        if not common or any(min(a[k+2], b[k+2]) <= max(a[k], b[k]) for k in (0, 1)):
            continue
        edges.append([left, right, len(common)])
        joined = [c for c in components if left in c or right in c]
        if len(joined) > 1:
            components.remove(joined[1])
            joined[0].update(joined[1])
    return edges, {f"C{i+1}": sorted(c) for i, c in enumerate(sorted(components, key=min))}


def groups(events, clusters):
    yield "all", "all", events
    for st in sorted(set(map(state, events))):
        yield "state", st, [e for e in events if state(e) == st]
        yield "minus_state", st, [e for e in events if state(e) != st]
    for e in events:
        yield "fire", e, [e]
        yield "minus_fire", e, [other for other in events if e != other]
    for k, cluster in clusters.items():
        yield "minus_cluster", k, [e for e in events if e not in cluster]


def compute(test, models, support, clusters):
    events = sorted(test)
    rows = {}
    for scope, name, group in groups(events, clusters):
        idx = [events.index(e) for e in group]
        if not idx:
            raise ValueError(f"No events after {scope}: {name}")
        fields = dict(scope=scope, group=name, events=len(idx), windows=sum(len(test[e]) for e in group))
        for c, ch in enumerate(CHANNELS):
            fields[ch + "_positive_events"] = int(np.sum(support[idx, c] > 0))
            fields[ch + "_positive_pixels"] = int(support[idx, c].sum())
        for j, length in enumerate((*LENGTHS, "mean")):
            row = dict(fields, days=length)
            for model, cube in models.items():
                # All comparisons use the same events at every input length.
                averages = cube[j, idx].mean(0)
                af, ba = averages[:2]
                front = averages[2:].mean()
                values = [(af + ba + front) / 3, af, ba, front, *averages[2:]]
                row.update({model + "_" + k: value for k, value in zip(METRICS, values)})
                positive = support[idx, 2:] > 0
                # Keep all five horizons in the diagnostic. A missing horizon
                # makes it undefined, which can happen for one-fire subsets.
                row[f"{model}_positive_front"] = (
                    float(((cube[j, idx, 2:] * positive).sum(0) / positive.sum(0)).mean())
                    if positive.any(0).all() else None)
            for a, b in PAIRS:
                for k in METRICS:
                    row[f"{a}_minus_{b}_{k}"] = row[f"{a}_{k}"] - row[f"{b}_{k}"]
            rows[scope, name, length] = row
    return rows


def report(rows, test, clusters, edges):
    states = sorted(set(map(state, test)))
    fires = sorted(test)
    full = rows["all", "all", "mean"]
    def subset(scope, length="mean"):
        return [r for (g, _, d), r in rows.items() if g == scope and d == length]

    def deltas(r):
        return [signed(r[f"space_minus_{b}_iou"]) for b in ("self", "plain")]

    def scores(r):
        return [*[pct(r[m + "_iou"]) for m in ("space", "self", "plain")], *deltas(r)]

    def split_table(scope, heading):
        table(lines, [heading, "火场", "预测时点", "Space", "Self", "Plain",
                      "对 Self", "对 Plain", "10 天对 Self", "10 天对 Plain"],
              [[r["group"], r["events"], r["windows"], *scores(r),
                *deltas(rows[scope, r["group"], 10])] for r in subset(scope)])

    def span(rs, b):
        a = [r[f"space_minus_{b}_iou"] for r in rs]
        return f"{signed(min(a))} 至 {signed(max(a))}"

    def positive(r):
        return [r[ch + "_positive_events"] for ch in CHANNELS]

    by_state = subset("state")
    loo = subset("minus_fire")
    los = subset("minus_state")
    highest = max(by_state, key=lambda r: r["space_minus_self_ba"])
    remaining = rows["minus_state", highest["group"], "mean"]
    lines = ["# V6 Space 的地区差异与小样本敏感性", "",
             f"在 {len(fires)} 个火场、{full['windows']} 个预测时点上，V6 Space 的六时长平均综合 IoU 为 "
             f"**{pct(full['space_iou'])}%**。相对等参数 Self 的差值为 **{deltas(full)[0]}** 个百分点，"
             f"相对 Plain 为 **{deltas(full)[1]}** 个百分点。", "",
             f"Space 在 {sum(r['space_minus_self_iou'] > 0 for r in by_state)}/{len(states)} 个州和 "
             f"{sum(r['space_minus_self_iou'] > 0 for r in subset('fire'))}/{len(fires)} 个火场超过 Self。"
             f"每次去掉一个州，剩余火场的平均差值在 {span(los, 'self')} 点之间。"
             f"每次去掉一场火，差值在 {span(loo, 'self')} 点之间。以上范围描述样本影响，不能当作置信区间。", "",
             "这是对已参与模型开发的 2021 年美国测试火场做的事后敏感性分析。所有模型和检查点均保持固定。"
             "每次只改变汇总时纳入的火场，未按州重新训练或重新选择模型。结果不能作为独立外部验证。", "",
             "[完整结果与逐通道正例数](regions.csv) · [原始划分](../nrp_unified_wildfire_v1/input/manifest.json) · "
             "[V6 逐火场计数](../unified_wildfire_v6/test/)", "",
             "## 1　划分和指标", "",
             "按事件 ID 中 US_2021 后的州代码归组。CA 为加利福尼亚，ID 为爱达荷，MT 为蒙大拿，WA 为华盛顿州。"
             "州代码代表事件归属，不保证裁剪区域完全位于该州。按州比较时每州仅 2–4 场，容易受个别火场影响。", "",
             "在每个火场内按通道汇总有效像素的 TP、FP 和 FN 后计算 IoU，空并集计 1。AF、BA 和五天新增区均值 FFPM 各占三分之一。"
             "所有模型在同一组火场、同一组截止日期配对。各火场、三个保留种子 42、43、45 及 10、8、5、3、2、1 天输入分别等权。"
             "种子来自早期实验后的筛选。文中 IoU 以百分数给出，差值用百分点，均用未舍入数值计算。", "",
             "**各通道至少有一个真实正像素的火场数**", ""]
    table(lines, ["州", "火场", "预测时点", *[k.upper() for k in CHANNELS]],
          [[r["group"] if r is not full else "全部", r["events"], r["windows"], *positive(r)]
           for r in [*by_state, full]])
    lines.extend(["**每场火的有效正像素计数**", "",
                  "计数为 TP + FN，在同一火场内累加预测时点。相同像素可在不同日期重复出现。"
                  "这些计数未在种子或输入长度之间重复累计，不能直接解释为面积。", ""])
    table(lines, ["火场", "时点", *[k.upper() for k in CHANNELS]],
          [[r["group"], r["windows"], *[r[ch + "_positive_pixels"] for ch in CHANNELS]]
           for r in subset("fire")])
    lines.extend(["## 2　分州比较", "",
                  "对 Self 和对 Plain 分别为 Space 减去各对照的综合分。未标注长度的列为六时长等权均值。"
                  "Self 保留相同容量和当前状态连接，更适合衡量新增空间消息的作用。", ""])
    split_table("state", "州")
    lines.extend(["**分任务差值**", ""])
    table(lines, ["州", "Space AF", "Space BA", "Space FFPM", "AF 对 Self", "BA 对 Self", "FFPM 对 Self",
                  "AF 对 Plain", "BA 对 Plain", "FFPM 对 Plain"],
          [[r["group"] if r is not full else "全部", *[pct(r[f"space_{k}"]) for k in ("af", "ba", "front")],
            *[signed(r[f"space_minus_{b}_{k}"]) for b in ("self", "plain") for k in ("af", "ba", "front")]]
           for r in [*by_state, full]])
    lines.extend([f"Space 相对 Self 的 BA 增益以 {highest['group']} 为最大，达到 "
                  f"{signed(highest['space_minus_self_ba'])} 点。去掉该州后，剩余火场的 BA 差值为 "
                  f"{signed(remaining['space_minus_self_ba'])} 点，综合差值为 {deltas(remaining)[0]} 点。"
                  f"在 AF 上有 {sum(r['space_minus_self_af'] > 0 for r in by_state)}/{len(states)} 个州的平均差值为正。", "",
                  "**FFPM 的空目标敏感性**", "",
                  "非空口径对 D1–D5 分别保留该天有真实新增区域的火场，再平均五天。"
                  "若某个预测日没有任何火场满足条件，则非空 FFPM 留空，避免改变五天的权重。"
                  "当少数火场的真值和预测都为空时，该通道主指标计 1，可能明显抬高州均值。", ""])
    table(lines, ["州", "Space", "仅非空 Space", "Self", "仅非空 Self", "Plain", "仅非空 Plain"],
          [[r["group"] if r is not full else "全部",
            *[pct(r[k]) if r[k] is not None else "—"
              for a in ("space", "self", "plain") for k in (a + "_front", a + "_positive_front")]]
           for r in [*by_state, full]])
    lines.extend(["**改为四州等权时的均值**", "",
                  "主分析按火场等权。作为补充，每个州内部仍按火场等权，再给四州各 25% 权重。", ""])
    state_mean = {k: np.mean([r[k] for r in by_state]) for k in full if k.endswith("_iou")}
    table(lines, ["权重", "Space", "Self", "Plain", "对 Self", "对 Plain"],
          [["按火场等权", *scores(full)], ["按州等权", *scores(state_mean)]])
    lines.extend(["## 3　去掉一个州或一场火", "",
                  "每一行显示移除所列州或事件后对剩余火场的汇总。所有州和全部火场逐一轮换，不按结果删除样本。", ""])
    split_table("minus_state", "移除州")
    split_table("minus_fire", "移除火场")
    lines.extend(["**各输入长度的影响范围**", ""])
    table(lines, ["输入天数", "对 Self", "对 Plain", "去一州对 Self", "去一州对 Plain",
                  "去一场对 Self", "去一场对 Plain"],
          [[d, *deltas(rows["all", "all", d]),
            *[span(subset(scope, d), b) for scope in ("minus_state", "minus_fire") for b in ("self", "plain")]]
           for d in LENGTHS])
    if clusters:
        lines.extend(["## 4　同期相邻事件的影响", "",
                      "按原始 VIIRS 日间栅格中心 256×256 裁剪矩形，筛查两个事件是否在空间上有正面积交集，"
                      "且在任何合格窗口的 10 天输入和 5 天目标日期集合中至少共享一个日期。"
                      "这是一种保守的相关性风险标记，无法确认火灾重复，也未检验重合区域的有效观测或标签是否相同。", ""])
        table(lines, ["火场 A", "火场 B", "共有日期数"], edges)
        lines.extend([f"将这些相交关系的连通分量视作 {len(clusters)} 组，孤立事件单独成组。每次去掉一组，"
                      f"其余火场仍等权。Space 对 Self 的变化范围为 {span(subset('minus_cluster'), 'self')} 点。", ""])
        table(lines, ["移除组", "该组事件", "剩余火场", "Space", "Self", "Plain", "对 Self", "对 Plain"],
              [[k, "、".join(c), rows["minus_cluster", k, "mean"]["events"],
                *scores(rows["minus_cluster", k, "mean"])] for k, c in clusters.items()])
    lines.extend(["## 补充　V9 Focus 与 V8 Message", "",
                  "后续两版同样用原测试火场做地区核查。后三个任务列为 Focus 减 Message 的差值，"
                  "不能由此单独归因于某一条图边。", ""])
    table(lines, ["组别", "Message", "Focus", "综合差", "AF 差", "BA 差", "FFPM 差"],
          [[("去掉 " if r["scope"] == "minus_state" else "") + (r["group"] if r is not full else "全部"),
            pct(r["message_iou"]), pct(r["focus_iou"]),
            *[signed(r["focus_minus_message_" + k]) for k in METRICS[:4]]] for r in [full, *by_state, *los]])
    lines.extend(["## 复核", "",
                  "运行 `python -B data_tools/nrp/region_review.py` 可重建报告。"
                  "若原始影像目录不同，使用 `--raw` 指定 TS-SatFire 根目录。缺少原始目录时只做地区与火场统计。", "",
                  "CSV 中 all 为全体，state 和 fire 为单州和单场，minus_state、minus_fire、minus_cluster "
                  "分别表示去掉该州、该火场或该组。days 的 mean 表示六种输入时长等权平均。"
                  "CSV 的分数及差值均为小数，换为百分数和百分点时乘以 100。", ""])
    return "\n".join(lines)


def main(raw):
    manifest = read(MANIFEST)
    test = manifest["test"]
    models, support = panel(manifest)
    edges, clusters = overlaps(raw, test)
    rows = compute(test, models, support, clusters)
    text = report(rows, test, clusters, edges)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "regions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    (OUT / "regions_zh.md").write_text(text, encoding="utf-8")
    print(len(rows), "rows,", len(edges), "overlapping pairs,", len(clusters), "clusters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("D:/ts-satfire"))
    main(parser.parse_args().raw)
