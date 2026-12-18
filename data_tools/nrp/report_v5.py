"""Offline evaluation of one shared V5 checkpoint at six history lengths."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS, compare
from report_days_v4 import (LENGTHS, METRIC_KEYS, OUT as V4, V2, gain, load_split,
                            pct, protocols, read, table)


OUT = V4.parent / "unified_wildfire_v5"
GRAPHS = ("detail", "flow", "relay")
ARMS = ("plain", "self", *GRAPHS)
REFS = ("old_plain", "plain", "self", "v4_best")
NAMES = {"plain": "V5 Plain", "self": "V5 Self", "detail": "Detail",
         "flow": "Flow", "relay": "Relay", "old_plain": "历史 Plain", "v4_best": "历史最高"}
TOTAL = len(ARMS) * len(SEEDS) * len(LENGTHS)


def design(root, original):
    p = read(root / "plan.json")
    if (not p["id"] or p.get("original", original) != original
            or sorted(p["days"], reverse=True) != list(LENGTHS)):
        raise ValueError("Unexpected protocol or history lengths")
    if "initial" in p:
        for s in SEEDS:
            base = read(V2 / "validation" / f"{s}_v2_plain_bce_dice_arrival_raw.json")
            stored = p["initial"][str(s)]
            if any(stored[k] != base[k] for k in ("plan_id", "run_id", "epoch", "score")):
                raise ValueError(f"Unexpected V2 starting checkpoint for seed {s}")
    rows = {(r["kind"], r["seed"]): r for r in p["rows"]}
    if len(p["rows"]) != len(ARMS) * len(SEEDS) or set(rows) != {
            (a, s) for a in ARMS for s in SEEDS}:
        raise ValueError("Expected five models with seeds 42, 43, 45")
    expected = {}
    for (arm, seed), row in rows.items():
        if row["run_id"] != f"{seed}_{arm}":
            raise ValueError(f"Wrong V5 identifier for {arm}, seed {seed}")
        for n in LENGTHS:
            expected[f"{row['run_id']}_{n:02d}"] = dict(row, id=p["id"], days=n)
    return expected


def validate(r, events, reference):
    # Epoch zero means that the initial checkpoint won on validation.
    if type(r["epoch"]) is not int or not 0 <= r["epoch"] <= 40 or set(r["event_counts"]) != set(events):
        raise ValueError(f"Wrong epoch or fire identifiers in {r['run_id']}")
    a = np.asarray([r["event_counts"][e] for e in events])
    if a.shape != (len(events), 7, 3) or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError(f"Expected TP, FP, FN triplets in {r['run_id']}")
    if not np.array_equal(a[..., 0] + a[..., 2], reference):
        raise ValueError(f"Different ground truth support in {r['run_id']}")
    union = a.sum(-1)
    iou = np.divide(a[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0).mean(0)
    score = (iou[0] + iou[1] + iou[2:].mean()) / 3
    if not np.allclose([score, *iou], [r["score"], *r["iou"]], rtol=0, atol=1e-7):
        raise ValueError(f"Recomputed IoU differs for {r['run_id']} at {r['days']} days")


def ingest(root, split, expected, events, reference, checkpoints):
    files = sorted((root / split).glob("*.json"))
    data = defaultdict(list)
    by_run = defaultdict(dict)
    for path in files:
        r = read(path)
        if (path.stem not in expected or r["split"] != split
                or any(r[k] != v for k, v in expected[path.stem].items())):
            raise ValueError(f"Unexpected V5 result {path}")
        validate(r, events, reference)
        rid = r["run_id"]
        digest = r.get("checkpoint_sha256")
        if digest is not None and not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Malformed V5 checkpoint hash for {rid}")
        checkpoint = (r["epoch"], digest, r.get("selection_score"))
        if checkpoints.setdefault(rid, checkpoint) != checkpoint:
            raise ValueError(f"V5 checkpoint differs across lengths or splits for {rid}")
        by_run[rid][r["days"]] = r["score"]
        data[r["days"], r["kind"]].append(r)
    if split == "val":
        for rid, scores in by_run.items():
            metric = checkpoints[rid][2]
            if metric is not None and len(scores) == len(LENGTHS):
                expected_score = 0.75 * np.mean(list(scores.values())) + 0.25 * scores[10]
                if not np.isclose(metric, expected_score, atol=1e-7, rtol=0):
                    raise ValueError(f"Validation selection metric differs for {rid}")
    for group in data.values():
        group.sort(key=lambda x: x["seed"])
    return data, len(files)


def analyze(root, split, expected, plans, manifest, checkpoints, old_epochs):
    old, progress, events = load_split(V4, plans, split, manifest, old_epochs, [])
    if sum(progress.values()) != 192 or len(old) != 76 or any(len(v) != 3 for v in old.values()):
        raise ValueError(f"V4 reference panel is incomplete for {split}")
    counts = old[10, "plain"][0]["event_counts"]
    a = np.asarray([counts[e] for e in events])
    groups, completed = ingest(root, split, expected, events, a[..., 0] + a[..., 2], checkpoints)
    rows = {}
    for n in LENGTHS:
        historical = old[n, "plain"]
        # This descriptive maximum uses the current split. It never enters the
        # V5 choice. V2 records store their held-out counts separately from validation.
        old_scores = {k: compare(items, historical)["graph"]
                      for (days, k), items in old.items() if days == n}
        best = max(old_scores, key=lambda k: (old_scores[k], k))
        bases = dict(old_plain=historical, plain=groups[n, "plain"], self=groups[n, "self"],
                     v4_best=old[n, best])
        for arm in ARMS:
            items = groups[n, arm]
            row = dict(split=split, days=n, kind=arm, seeds=len(items), v4_best_arm=best,
                       old_plain_iou=old_scores["plain"], v4_best_iou=old_scores[best])
            for r in items:
                row[f"iou_{r['seed']}"] = r["score"]
                row[f"epoch_{r['seed']}"] = r["epoch"]
            rows[n, arm] = row
            if len(items) != len(SEEDS):
                continue
            iou = np.mean([r["iou"] for r in items], axis=0)
            row.update(zip(METRIC_KEYS, [iou[0], iou[1], iou[2:].mean(), *iou[2:]]))
            for name, controls in bases.items():
                if len(controls) != len(SEEDS):
                    continue
                d = compare(items, controls)
                row["iou"] = d["graph"]
                row[name + "_iou"] = d["control"]
                row["delta_" + name] = d["delta"]
                row["empty0_" + name] = d["delta_empty0"]
                row["positive_" + name] = d["delta_positive"]
                row["ci_low_" + name], row["ci_high_" + name] = d["ci95"]
                row["better_seeds_" + name] = sum(x > 0 for x in d["by_seed"])
                row["better_fires_" + name] = sum(x > 0 for x in d["by_event"])
                for seed, value in zip(SEEDS, d["by_seed"]):
                    row[f"delta_{name}_{seed}"] = value
                if name == "self":
                    for metric, v in zip(METRIC_KEYS, d["task_delta"] + d["day_delta"]):
                        row["gain_" + metric] = v
            if arm in GRAPHS and all(f"delta_{b}" in row for b in REFS[:3]):
                row["beats_three"] = all(row[f"delta_{b}"] > 0 for b in REFS[:3])
    return dict(rows=rows, completed=completed)


def rank_validation(val):
    if val["completed"] != TOTAL:
        return []
    ranking = []
    for arm in GRAPHS:
        records = [val["rows"][n, arm] for n in LENGTHS]
        if any(r["split"] != "val" or r["seeds"] != len(SEEDS) for r in records):
            raise ValueError("Only complete validation panels may determine the V5 choice")
        ten = val["rows"][10, arm]
        mean = float(np.mean([r["iou"] for r in records]))
        ranking.append(dict(kind=arm, wins_10=ten["beats_three"], wins=sum(r["beats_three"] for r in records),
                            iou_10=ten["iou"], mean=mean, weighted=0.75 * mean + 0.25 * ten["iou"]))
    # Stable sort leaves exact ties in the predefined detail / flow / relay order.
    return sorted(ranking, key=lambda r: (r["wins_10"], r["wins"], r["weighted"]), reverse=True)


def csv_fields():
    fields = ["split", "days", "kind", "seeds", "selected", "validation_rank", "iou", *METRIC_KEYS,
              "v4_best_arm", "beats_three"]
    for seed in SEEDS:
        fields.extend([f"epoch_{seed}", f"iou_{seed}"])
    for ref in REFS:
        fields.extend([ref + "_iou", *[k + "_" + ref for k in (
            "delta", "empty0", "positive", "ci_low", "ci_high", "better_seeds", "better_fires")],
            *[f"delta_{ref}_{s}" for s in SEEDS]])
    return fields + ["gain_" + k for k in METRIC_KEYS]


def print_metric(row, field, signed=False):
    v = row.get(field)
    return "—" if v is None else (gain(v) if signed else pct(v))


def section(lines, split, result, pick):
    rows = result["rows"]
    lines.extend(["## " + ("测试集 · 12 个火场" if split == "test" else "验证集 · 7 个火场"), "",
                  f"已核对 {result['completed']}/{TOTAL} 条时长记录。星号标记只根据完整验证集选定的同一候选。"
                  "表中 IoU 为百分数，差值为百分点。横线表示三个种子或对照尚未齐备。", ""])
    def label(arm):
        return NAMES[arm] + (" ★" if arm == pick else "")
    score_table = []
    for n in LENGTHS:
        x = rows[n, "plain"]
        score_table.append([n, pct(x["old_plain_iou"]), x["v4_best_arm"], pct(x["v4_best_iou"]),
                            *[print_metric(rows[n, a], "iou") for a in ARMS]])
    table(lines, ["天数", "历史 Plain", "历史最高配置", "历史最高", *map(label, ARMS)], score_table)
    if pick:
        recs = [rows[n, pick] for n in LENGTHS]
        lines.extend([f"### 验证选定的 {NAMES[pick]} 与各对照的差值", ""])
        if all("beats_three" in r for r in recs):
            wins = sum(r["beats_three"] for r in recs)
            goal = "达到" if recs[0]["beats_three"] and wins >= 4 else "未达到"
            lines.extend([f"六个时长中有 **{wins}/6** 个同时超过历史 Plain、本轮 Plain 和 Self。"
                          f"10 天相对 Self 为 {gain(recs[0]['delta_self'])} 个百分点，"
                          f"相对历史 Plain 为 {gain(recs[0]['delta_old_plain'])} 个百分点。"
                          f"按同时超过三者的口径，{goal}在 10 天且至少 4 种时长上领先的目标。", ""])
        table(lines, ["天数", "综合 IoU", "对历史 Plain", "对本轮 Plain", "对 Self", "对历史最高",
                      "对 Self 的 95% 区间", "超过 Self 的种子"],
              [[r["days"], print_metric(r, "iou"), *[print_metric(r, "delta_" + b, True) for b in REFS],
                f"{gain(r['ci_low_self'])} 至 {gain(r['ci_high_self'])}" if "ci_low_self" in r else "—",
                f"{r['better_seeds_self']}/3" if "better_seeds_self" in r else "—"] for r in recs])
        lines.extend([f"### {NAMES[pick]} 相对 Self 的增益", ""])
        table(lines, ["天数", "种子 42", "种子 43", "种子 45", "空并集计 0", "真值非空", "AF", "BA", "蔓延均值"],
              [[r["days"], *[print_metric(r, f"delta_self_{s}", True) for s in SEEDS],
                *[print_metric(r, key, True) for key in ("empty0_self", "positive_self",
                                                         "gain_af", "gain_ba", "gain_growth")]] for r in recs])
    lines.extend(["### 各候选的三项任务与图增益", ""])
    table(lines, ["天数", "模型", "活动火", "累计烧毁区", "蔓延均值", "对历史 Plain", "对本轮 Plain", "对 Self"],
          [[n, label(a), *[print_metric(rows[n, a], field) for field in ("af", "ba", "growth")],
            *[print_metric(rows[n, a], "delta_" + b, True) for b in REFS[:3]]] for n in LENGTHS for a in GRAPHS])


def report(data):
    ranking, pick = data["ranking"], data["selection"]
    lines = ["# V5 同一组权重在六种观测时长下的表现", "",
             "本轮包含五种结构和三个种子，每种结构每个种子只选一个检查点。该检查点分别读取截至同一预测日的 "
             "10、8、5、3、2、1 天影像。共计划 15 组权重，每个数据划分产生 90 条评估记录。"
             "历史 Plain 对每个输入长度分别训练，本轮 Plain 与 Self 各自跨长度共用权重。"
             "评估新增连边的净效应时，重点看候选相对本轮 Self 的变化。", "",
             "每次从同一种子的历史 10 天 Plain 权重初始化，冻结编码器、解码器和活动火分支。"
             "短窗口训练共享的缺失历史补偿模块。累计烧毁区和蔓延分支继续学习。"
             "每个批次使用一种时长，10 天的采样频率是每种其他时长的两倍。", "",
             "Detail 强化地形与烧毁区边界，Flow 聚合邻域历史热信号，Relay 同时使用两条路径。"
             "图分支直接调整累计烧毁区和未来五日新增区域，保留活动火输出。"
             "1 天推理时没有更早影像，Flow 的历史连边关闭。该时长下与 Self 的差异可能来自多时长联合训练。", "",
             "[实验计划](plan.json) · [全部分数、逐日 IoU、各对照差值与逐种子记录](scores.csv) · "
             "[历史 V4 对照](../unified_wildfire_v4_days/report_zh.md)", "",
             "## 唯一候选的选择规则", "",
             "每个检查点按验证集六时长均值占 75%、10 天分数占 25% 的加权分选择。"
             "然后按每个候选的三种子验证均值，先看 10 天是否严格超过历史 Plain、本轮 Plain 和 Self 三者，"
             "再看同时超过三者的输入长度数，最后比较同一公式的验证加权分。"
             "若仍完全并列，按 Detail、Flow、Relay 的固定顺序取首项。测试集不参与选型。", ""]
    if pick:
        lines.extend([f"验证选定 **{NAMES[pick]}**，各时长及测试集均沿用此选择。"
                      "排名第一不保证超过对照。", ""])
        table(lines, ["验证排名", "模型", "10 天同时胜三者", "同时胜三者的时长数", "六时长均值", "10 天", "加权分"],
              [[i, NAMES[r["kind"]], "是" if r["wins_10"] else "否", f"{r['wins']}/6",
                pct(r["mean"]), pct(r["iou_10"]), pct(r["weighted"])] for i, r in enumerate(ranking, 1)])
    else:
        lines.extend(["验证记录未齐，尚未选定候选。", ""])
    lines.extend(["种子 42、43、45 来自早期结果筛选，同一批测试火场也曾用于开发。"
                  "历史最高分取自 V4 表中同划分、同时长的最高三种子均值，含旧 Plain、旧 Graph 和自环。"
                  "通过查看测试分数选出的历史最高值有选择偏差，仅用于描述，不属于预先选定的单一模型。"
                  "这些比较均为探索性分析。", "",
                  "综合分将活动火、累计烧毁区、未来五日新增烧毁区均值等权平均，火场和种子也分别等权。"
                  "主指标将真值和预测同时为空计 1。敏感性分析另将空并集计 0，或对各输出仅统计真值非空火场。"
                  "95% 区间按火场配对重采样 10,000 次，固定三个种子，未校正多重比较。"
                  "CSV 分数为小数，六个时长共用火场与权重，不能当作独立样本。", ""])
    for split in ("test", "val"):
        if split in data:
            section(lines, split, data[split], pick)
    return "\n".join(lines)


def main(root=OUT, val_only=False):
    root = Path(root)
    plans, manifest = protocols(V4)
    expected = design(root, plans[V2]["original"])
    checkpoints, old_epochs = {}, {}
    val = analyze(root, "val", expected, plans, manifest["val"], checkpoints, old_epochs)
    ranking = rank_validation(val)
    selection = ranking[0]["kind"] if ranking else None
    data = dict(val=val, ranking=ranking, selection=selection)
    if not val_only:
        data["test"] = analyze(root, "test", expected, plans, manifest["test"], checkpoints, old_epochs)
    positions = {r["kind"]: rank for rank, r in enumerate(ranking, 1)}
    with (root / "scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields())
        writer.writeheader()
        for split in ("val", "test"):
            if split not in data:
                continue
            for r in data[split]["rows"].values():
                writer.writerow(dict(r, selected=(r["kind"] == selection) if selection else None,
                                     validation_rank=positions.get(r["kind"])))
            print(split, data[split]["completed"], "/", TOTAL)
    (root / "report_zh.md").write_text(report(data), encoding="utf8")
    print("Validation choice", selection)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    main(args.root, args.val_only)
