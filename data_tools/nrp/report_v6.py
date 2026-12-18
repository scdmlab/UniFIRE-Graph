"""Joint V5/V6 validation choice followed by fixed-choice held-out comparisons."""
import csv
from pathlib import Path

import numpy as np

import report_v5 as v5
from metrics_v3 import SEEDS, compare
from report_days_v4 import (LENGTHS, METRIC_KEYS, V2, gain, load_split, pct,
                            protocols, read, table)


OUT = v5.OUT.parent / "unified_wildfire_v6"
GRAPHS = {"V5": v5.GRAPHS, "V6": ("time", "space", "joint")}
CHOICES = [(study, arm) for study, names in GRAPHS.items() for arm in names]


def design_v6(root, original, previous):
    p = read(root / "plan.json")
    if (not p["id"] or p["original"] != original or p["reference"] != previous["id"]
            or sorted(p["days"], reverse=True) != list(LENGTHS)
            or any(p[k] != previous[k] for k in ("schedule", "epochs", "validate_every", "seeds"))
            or len(p["rows"]) != 15 or {(r["seed"], r["kind"]) for r in p["rows"]} != {
                (s, arm) for s in SEEDS for arm in ("plain", "self", *GRAPHS["V6"])}):
        raise ValueError("Unexpected V6 protocol, model or seed set")
    expected = {}
    for row in p["rows"]:
        rid = row["run_id"]
        if (rid != f"{row['seed']}_{row['kind']}" or
                (row["base"], row["physics"], row["aug"]) != ("bce_dice", "arrival", "d4")):
            raise ValueError(f"Wrong V6 identifier or configuration {rid}")
        for n in LENGTHS:
            expected[f"{rid}_{n:02d}"] = dict(row, days=n, id=p["id"])
    return expected


def paired(row, ref, contrast):
    row[ref + "_iou"] = contrast["control"]
    row["delta_" + ref] = contrast["delta"]
    row["empty0_" + ref] = contrast["delta_empty0"]
    row["positive_" + ref] = contrast["delta_positive"]
    row["ci_low_" + ref], row["ci_high_" + ref] = contrast["ci95"]
    row["better_seeds_" + ref] = sum(d > 0 for d in contrast["by_seed"])
    row["better_fires_" + ref] = sum(d > 0 for d in contrast["by_event"])
    for s, value in zip(SEEDS, contrast["by_seed"]):
        row[f"delta_{ref}_{s}"] = value
    if ref == "self":
        for k, value in zip(METRIC_KEYS, contrast["task_delta"] + contrast["day_delta"]):
            row["gain_" + k] = value


def model_row(split, n, study, arm, records, plain):
    if sorted(r["seed"] for r in records) != list(SEEDS):
        raise ValueError(f"Unpaired results at {study} {arm} {n}")
    d = compare(records, plain)
    row = dict(study=study, kind=arm, split=split, days=n, seeds=len(SEEDS), iou=d["graph"])
    daily = []
    for r in records:
        # In particular, the held-out V2 reference must use the test counts,
        # not the validation IoU stored in the checkpoint metadata.
        a = np.asarray([r["event_counts"][e] for e in d["events"]])
        u = a.sum(-1)
        iou = np.divide(a[..., 0], u, out=np.ones_like(u, dtype=float), where=u > 0).mean(0)
        row[f"iou_{r['seed']}"] = float((iou[0] + iou[1] + iou[2:].mean()) / 3)
        row[f"epoch_{r['seed']}"] = r["epoch"]
        daily.append(iou[2:])
    row.update(zip(METRIC_KEYS, [*d["graph_tasks"], *np.mean(daily, axis=0)]))
    paired(row, "old_plain", d)
    return row


def analyze(split, roots, plans, manifest, expected, checks, old_epochs):
    historical, counts, events = load_split(v5.V4, plans, split, manifest, old_epochs, [])
    if sum(counts.values()) != 192 or len(historical) != 76:
        raise ValueError(f"Incomplete historic panel on {split}")
    reference = historical[10, "plain"][0]["event_counts"]
    a = np.asarray([reference[e] for e in events])
    groups, rows = {}, {}
    for study, root in roots.items():
        groups[study], completed = v5.ingest(root, split, expected[study], events,
                                             a[..., 0] + a[..., 2], checks[study])
        if completed != v5.TOTAL:
            raise ValueError(f"Changed {study} panel during evaluation")
    for n in LENGTHS:
        plain = historical[n, "plain"]
        history, shared = [], []
        for (days, arm), records in historical.items():
            if days == n:
                study = "V2" if arm in ("plain", "graph") else "V4"
                history.append(model_row(split, n, study, arm, records, plain))
        best = max(history, key=lambda r: (r["iou"], r["kind"]))
        for study, candidates in GRAPHS.items():
            for arm in ("plain", "self", *candidates):
                data = groups[study][n, arm]
                row = model_row(split, n, study, arm, data, plain)
                for ref in ("plain", "self"):
                    paired(row, ref, compare(data, groups[study][n, ref]))
                paired(row, "v4_best", compare(data, historical[n, best["kind"]]))
                if arm in candidates:
                    row["beats_three"] = all(row["iou"] > row[b + "_iou"] for b in v5.REFS[:3])
                shared.append(row)
        all_rows = history + shared
        if len(all_rows) != (21 if n == 1 else 23) or len(shared) != 10:
            raise ValueError("Wrong number of models in ranking")
        top = max(r["iou"] for r in all_rows)
        leaders = " / ".join(f"{r['study']} {r['kind']}" for r in all_rows if r["iou"] == top)
        for row in all_rows:
            row.update(rank_all=1 + sum(r["iou"] > row["iou"] for r in all_rows),
                       pool_size=len(all_rows), top_model=leaders, top_iou=top,
                       delta_top=row["iou"] - top, v4_best_arm=best["kind"])
            if row["study"] in GRAPHS:
                row["rank_universal"] = 1 + sum(r["iou"] > row["iou"] for r in shared)
            rows[n, row["study"], row["kind"]] = row
    return rows


def rank_validation(val):
    ranking = []
    for study, arm in CHOICES:
        records = [val[n, study, arm] for n in LENGTHS]
        if any(r["split"] != "val" or r["seeds"] != 3 for r in records):
            raise ValueError("Only the complete validation panel may select the model")
        ten = val[10, study, arm]
        average = float(np.mean([r["iou"] for r in records]))
        ranking.append(dict(study=study, kind=arm, wins_10=ten["beats_three"],
                            wins=sum(r["beats_three"] for r in records), mean=average,
                            iou_10=ten["iou"], weighted=0.75 * average + 0.25 * ten["iou"]))
    # An exact tie retains the fixed CHOICES order. No test metric is consulted.
    return sorted(ranking, key=lambda r: (r["wins_10"], r["wins"], r["weighted"]), reverse=True)


def markdown(ranking, test):
    choice = ranking[0]
    pick = choice["study"], choice["kind"]
    name = " ".join(pick)
    chosen = [test[(n,) + pick] for n in LENGTHS]
    wins = sum(r["beats_three"] for r in chosen)
    first = sum(r["rank_all"] == 1 for r in chosen)
    passed = "达到" if test[(10,) + pick]["beats_three"] and wins >= 4 else "未达到"
    lines = ["# V5 与 V6 多时长图模型比较", "",
             f"按验证集选定 **{name}**，六种输入时长均使用这一结构。"
             f"测试集有 **{wins}/6** 个时长同时超过历史 Plain、本轮 Plain 和本轮 Self，"
             f"有 **{first}/6** 个时长在全表排第一（含并列）。"
             f"按三项对照同时胜出的口径，{passed}在 10 天且至少 4 个时长领先的目标。", "",
             "## 选定结构的测试排名", "",
             "按同一时长的三种子平均综合 IoU 排名。跨时长组包含 V5、V6 各五种模型。"
             "全表还包含对应长度的 V2 Plain、V2 Graph 和 V4 所有图及自环对照。"
             "通常共 23 种，1 天不含 V4 两种跨日匹配，共 21 种。按未舍入分数比较，并列者取相同名次。"
             "所有分数为百分数，差值为百分点，正值表示选定模型较高。", ""]
    table(lines, ["天数", "综合", "跨时长组", "全表", "全表第一", "第一名分数", "距第一名", "对历史 Plain", "对本轮 Plain", "对 Self"],
          [[r["days"], pct(r["iou"]), f"{r['rank_universal']}/10", f"{r['rank_all']}/{r['pool_size']}",
            r["top_model"], pct(r["top_iou"]), gain(r["delta_top"]),
            *[gain(r["delta_" + b]) for b in v5.REFS[:3]]] for r in chosen])
    lines.extend(["## 六个候选的验证排序", "",
                  "每轮各训练五种结构，每种使用种子 42、43、45。每个种子只选一个检查点覆盖六种时长。"
                  "先比较 10 天是否同时超过三个对照，再比较同时超过三者的时长数，最后比较六时长均值占 75%、"
                  "10 天分数占 25% 的加权分。若完全相同，按 V5 detail、flow、relay、V6 time、space、joint 顺序。"
                  "测试集不参与选择。", ""])
    table(lines, ["排名", "结构", "10 天胜三者", "胜三者的时长数", "六时长均值", "10 天", "加权分"],
          [[i, r["study"] + " " + r["kind"], "是" if r["wins_10"] else "否", f"{r['wins']}/6",
            pct(r["mean"]), pct(r["iou_10"]), pct(r["weighted"])] for i, r in enumerate(ranking, 1)])
    lines.extend(["## 十种跨时长模型的测试综合 IoU", "",
                  "V5 使用历史 10 天 Plain 权重初始化。V6 从头训练，使用 D4 增强，将时间、空间或联合热源信息传入三个任务分支。"
                  "训练方式不同，估计图连边贡献需对比同轮 Self。1 天推理时，V6 time 退化为自环，"
                  "V5 flow 也没有历史邻域消息。两者的权重仍由多时长联合训练得到。", ""])
    table(lines, ["模型", *[f"{n} 天" for n in LENGTHS]],
          [[f"{study} {a}" + (" ★" if (study, a) == pick else ""),
            *[pct(test[n, study, a]["iou"]) for n in LENGTHS]]
           for study, arms in GRAPHS.items() for a in ("plain", "self", *arms)])
    lines.extend(["## 选定结构相对本轮 Self 的测试增益", ""])
    table(lines, ["天数", "综合", "95% 区间", "提升种子", "空并集计零", "真值非空", "活动火", "烧毁区", "蔓延"],
          [[r["days"], gain(r["delta_self"]), f"{gain(r['ci_low_self'])} 至 {gain(r['ci_high_self'])}",
            f"{r['better_seeds_self']}/3", *[gain(r[k]) for k in (
                "empty0_self", "positive_self", "gain_af", "gain_ba", "gain_growth")]] for r in chosen])
    lines.extend(["综合分等权平均活动火、累计烧毁区和五日新增烧毁区均值。主指标双方为空计 1。"
                  "按火场配对重采样 10,000 次，固定种子，区间未校正多重比较。"
                  "三个种子经过早期筛选，V6 在查看 V5 验证表现后设计，测试火场此前也已使用。"
                  "测试排名和按时长取最高值均仅作探索性描述。", "",
                  "[全部分数与配对差值（小数）](scores.csv) · [V6 计划](plan.json) · "
                  "[V5 计划](../unified_wildfire_v5/plan.json) · [各时长独立模型](../unified_wildfire_v4_days/report_zh.md)", ""])
    return "\n".join(lines)


def main(root=OUT, previous=v5.OUT):
    roots = {"V5": Path(previous), "V6": Path(root)}
    for study, folder in roots.items():
        if not (folder / "plan.json").is_file():
            print("Awaiting", study, "plan")
            return None
        for split in ("val", "test"):
            count = len(list((folder / split).glob("*.json")))
            if count < v5.TOTAL:
                print("Awaiting", study, split, count, "/", v5.TOTAL)
                return None
    plans, manifest = protocols(v5.V4)
    original = plans[V2]["original"]
    expected = {"V5": v5.design(roots["V5"], original),
                "V6": design_v6(roots["V6"], original, read(roots["V5"] / "plan.json"))}
    checks, old_epochs = {s: {} for s in roots}, {}
    val = analyze("val", roots, plans, manifest["val"], expected, checks, old_epochs)
    ranking = rank_validation(val)
    positions = {(r["study"], r["kind"]): i for i, r in enumerate(ranking, 1)}
    test = analyze("test", roots, plans, manifest["test"], expected, checks, old_epochs)
    columns = ["study", "rank_all", "pool_size", "rank_universal", "top_model",
               "top_iou", "delta_top", *v5.csv_fields()]
    output = markdown(ranking, test)
    with (roots["V6"] / "scores.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for panel in (val, test):
            for r in panel.values():
                rank = positions.get((r["study"], r["kind"]))
                writer.writerow(dict(r, validation_rank=rank, selected=rank == 1))
    (roots["V6"] / "report_zh.md").write_text(output, encoding="utf8")
    print("Validation choice", ranking[0])
    return dict(val=val, test=test, ranking=ranking, selection=ranking[0])


if __name__ == "__main__":
    main()
