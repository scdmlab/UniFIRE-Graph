"""Offline V4 history-length study. Freeze rankings from validation only."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from launch_v4 import GROUPS, OUT as EIGHT, REFERENCE as WINDOWS
from metrics_v3 import SEEDS, compare
from report_v4 import NAMES as V4_NAMES, gain, pct
from report_windows import (LENGTHS, RECIPE, V2, available, baseline, per_seed,
                            read, table, verify_plan)
from window_sensitivity import METRICS, RULES, estimates


OUT = EIGHT.parent / "unified_wildfire_v4_days"
NAMES = dict(V4_NAMES, plain="V2 Plain", graph="原 V2 Graph")
MODELS = [f"{family}_{mode}" for family, modes in GROUPS.items() for mode in modes]
CANDIDATES = [name for name in MODELS if not name.endswith("_self")]
METRIC_KEYS = ("af", "ba", "growth", "d1", "d2", "d3", "d4", "d5")


def applicable(days, name):
    return not (days == 1 and name in ("match_lag", "match_flow"))


def control_for(name):
    family = name.split("_")[0]
    return "plain" if family == "edge" else family + "_self"


def protocols(root):
    plans = {p: read(p / "plan.json") for p in (V2, WINDOWS, EIGHT, root)}
    manifest = verify_plan(plans[WINDOWS], plans[V2])
    if (plans[EIGHT]["reference"] != plans[WINDOWS]["id"]
            or plans[root]["reference"] != plans[WINDOWS]["id"]
            or plans[root]["eight_id"] != plans[EIGHT]["id"]
            or any(plans[root]["files"][k] != v for k, v in plans[EIGHT]["files"].items())):
        raise ValueError("Wrong 8-day V2 reference")
    if plans[root]["target"] != plans[EIGHT]["target"]:
        raise ValueError("Different V4 gain criteria")
    for source in (EIGHT, root):
        p = plans[source]
        if p["original"] != plans[V2]["original"]:
            raise ValueError("Different V4 manifest or optimization settings")
        if p["groups"] != GROUPS or tuple(p["seeds"]) != SEEDS:
            raise ValueError("Different V4 arm definitions or seeds")
        for key in ("train_v2.py", "loss_v2.py", "graph_v2.py", "unified_wildfire_a100.ipynb"):
            if p["files"][key] != plans[V2]["files"][key]:
                raise ValueError(f"Unexpected change to {key}")
        expected = {}
        for n in LENGTHS:
            if (n == 8) != (source == EIGHT):
                continue
            for arm in MODELS:
                if not applicable(n, arm):
                    continue
                for seed in SEEDS:
                    kind = f"win{n:02d}_{arm}"
                    rid = f"{seed}_{kind}_bce_dice_arrival_raw"
                    expected[rid] = dict(RECIPE, seed=seed, kind=kind, run_id=rid, days=n)
        if (len(expected) != (33 if source == EIGHT else 159)
                or len(p["rows"]) != len(expected)
                or {row["run_id"] for row in p["rows"]} != expected.keys()
                or set(p["test_ids"]) != expected.keys() or len(p["test_ids"]) != len(expected)):
            raise ValueError(f"Wrong or duplicated set of precommitted runs in {source}")
        for row in p["rows"]:
            if any(row[k] != v for k, v in expected[row["run_id"]].items()):
                raise ValueError(f"Wrong recipe in {row['run_id']}")
    return plans, manifest


def load_split(root, plans, split, manifest, epochs, seed_rows):
    """All records, including incomplete arms, must reproduce the 10-day target counts."""
    events = sorted(manifest)
    if (len(events), sum(map(len, manifest.values()))) != {"val": (7, 73), "test": (12, 121)}[split]:
        raise ValueError("Unexpected number of events or windows")
    groups = defaultdict(list)
    support = None

    def ingest(n, arm, r, source):
        nonlocal support
        rid = r["run_id"]
        if split == "test" and epochs.get(rid) != r["epoch"]:
            raise ValueError(f"Missing or unmatched validation checkpoint for {rid}")
        epochs[rid] = r["epoch"]
        if any(v["seed"] == r["seed"] for v in groups[n, arm]):
            raise ValueError(f"Duplicate seed in {rid}")
        support, detail = per_seed(split, n, arm, r, events, support)
        groups[n, arm].append(r)
        seed_rows.append(dict(detail, source=source.name))

    for n, arm, r in baseline(split, plans[V2], manifest):
        ingest(n, arm, r, V2)
    for n, arm, r in available(WINDOWS, split, plans[WINDOWS], {}):
        ingest(n, arm, r, WINDOWS)
    if any(len(groups[n, arm]) != 3 for n in LENGTHS for arm in ("plain", "graph")):
        raise ValueError("Missing original V2 scores")
    progress = {}
    for source in (EIGHT, root):
        p = plans[source]
        ids = {r["run_id"]: r for r in p["rows"]}
        files = sorted((source / split).glob("*.json"))
        progress[source.name] = len(files)
        for path in files:
            r = read(path)
            if (r["id"] != p["id"] or r["split"] != split or path.stem not in ids
                    or any(r[k] != v for k, v in ids[path.stem].items())):
                raise ValueError(f"Wrong plan, split or run in {path}")
            n = r["days"]
            ingest(n, r["kind"].split("_", 1)[1], r, source)
    for records in groups.values():
        records.sort(key=lambda r: r["seed"])
    return groups, progress, events


def paired_sensitivity(split, n, arm, control, graph, base, events, freq, d, rows):
    counts = np.asarray([[[r["event_counts"][e] for e in events] for r in records]
                         for records in (base, graph)])
    for rule, key in RULES.items():
        scores, boot = estimates(counts, rule, freq)
        point = scores.mean(1)
        effect = point[1] - point[0]
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        if not np.isclose(effect[0], d[key], atol=1e-10, rtol=0):
            raise ValueError("Inconsistent sensitivity estimate")
        if rule == "empty_one" and (not np.allclose([lower[0], upper[0]], d["ci95"])
                                    or not np.allclose(effect[1:], d["task_delta"] + d["day_delta"])):
            raise ValueError("Inconsistent primary interval or task effects")
        for j, metric in enumerate(METRICS):
            diff = scores[1, :, j] - scores[0, :, j]
            rows.append(dict(split=split, days=n, arm=arm, control=control, rule=rule, metric=metric,
                             iou=point[1, j], control_iou=point[0, j], delta=effect[j],
                             ci_low=lower[j], ci_high=upper[j], positive_seeds=int((diff > 0).sum()),
                             **{f"gain_{s}": x for s, x in zip(SEEDS, diff)}))


def passed(d, absolute, target):
    return (d["delta"] >= target["three_task_gain"]
            and sum(v > 0 for v in d["by_seed"]) >= target["positive_seeds"]
            and d["delta_empty0"] > target["min_empty_zero_gain"]
            and d["delta_positive"] is not None and d["delta_positive"] >= target["positive_truth_gain"]
            and absolute["delta"] > target["min_gain_over_plain"])


def analyze(root, plans, manifest, split, epochs, outputs):
    groups, progress, events = load_split(root, plans, split, manifest, epochs, outputs["by_seed"])
    draws = np.random.default_rng(731).integers(len(events), size=(10000, len(events)))
    freq = np.column_stack([(draws == i).sum(1) for i in range(len(events))])
    result = dict(progress=progress, scores={}, comparisons={}, available_seeds={})
    for n in LENGTHS:
        scores, pairs, seen = {}, {}, {}
        for arm in ("plain", "graph", *MODELS):
            if not applicable(n, arm):
                continue
            data = groups[n, arm]
            seen[arm] = [r["seed"] for r in data]
            if len(data) != len(SEEDS):
                continue
            plain = groups[n, "plain"]
            absolute = compare(data, plain)
            daily = np.mean([[r[f"d{i}"] for i in range(1, 6)] for r in outputs["by_seed"]
                             if r["split"] == split and r["days"] == n and r["model"] == arm],
                            axis=0).tolist()
            scores[arm] = dict(iou=absolute["graph"], tasks=absolute["graph_tasks"], days=daily,
                               delta_plain=absolute["delta"], positive_plain=absolute["delta_positive"],
                               empty0_plain=absolute["delta_empty0"])
            score = scores[arm]
            components = dict(zip(METRIC_KEYS, score["tasks"] + daily))
            outputs["scores"].append(dict(split=split, days=n, arm=arm, iou=score["iou"],
                                           delta_plain=score["delta_plain"], **components))
            if arm != "plain":
                paired_sensitivity(split, n, arm, "plain", data, plain, events, freq, absolute,
                                   outputs["sensitivity"])
            if arm not in CANDIDATES:
                continue
            control = control_for(arm)
            base = groups[n, control]
            if len(base) != len(SEEDS):
                continue
            d = absolute if control == "plain" else compare(data, base)
            if control != "plain":
                paired_sensitivity(split, n, arm, control, data, base, events, freq, d, outputs["sensitivity"])
            ok = passed(d, absolute, plans[root]["target"])
            pairs[arm] = dict(control=control, matched=d, plain=absolute, passed=ok)
            row = dict(split=split, days=n, arm=arm, control=control, iou=d["graph"], control_iou=d["control"],
                       delta=d["delta"], ci_low=d["ci95"][0], ci_high=d["ci95"][1],
                       delta_empty0=d["delta_empty0"], delta_positive=d["delta_positive"],
                       plain_iou=absolute["control"], delta_plain=absolute["delta"],
                       plain_ci_low=absolute["ci95"][0], plain_ci_high=absolute["ci95"][1],
                       positive_plain=absolute["delta_positive"], empty0_plain=absolute["delta_empty0"],
                       improved_seeds=sum(x > 0 for x in d["by_seed"]),
                       improved_fires=sum(x > 0 for x in d["by_event"]), passed=ok, **components)
            for i, seed in enumerate(SEEDS):
                row[f"gain_{seed}"] = d["by_seed"][i]
                row[f"gain_plain_{seed}"] = absolute["by_seed"][i]
            for k, v in zip(METRIC_KEYS, d["task_delta"] + d["day_delta"]):
                row["gain_" + k] = v
            outputs["comparisons"].append(row)
        result["scores"][str(n)] = scores
        result["comparisons"][str(n)] = pairs
        result["available_seeds"][str(n)] = seen
    return result


def aggregate(split, result):
    """Keep the same fire paired across every history length and both controls."""
    def average(items, control):
        effects = [p[control] for p in items]
        if any(d["events"] != effects[0]["events"] for d in effects):
            raise ValueError("Event order differs between history lengths")
        fire = np.mean([d["by_event"] for d in effects], axis=0)
        seeds = np.mean([d["by_seed"] for d in effects], axis=0)
        draws = np.random.default_rng(731).integers(len(fire), size=(10000, len(fire)))
        lo, hi = np.quantile(fire[draws].mean(1), [0.025, 0.975])
        return dict(delta=float(fire.mean()), ci_low=float(lo), ci_high=float(hi),
                    delta_empty0=float(np.mean([d["delta_empty0"] for d in effects])),
                    delta_positive=float(np.mean([d["delta_positive"] for d in effects])),
                    improved_lengths=sum(d["delta"] > 0 for d in effects),
                    **{f"gain_{s}": float(x) for s, x in zip(SEEDS, seeds)})

    rows = []
    for arm in CANDIDATES:
        for scope in ("applicable", "common"):
            lengths = [n for n in LENGTHS if applicable(n, arm) and (scope != "common" or n > 1)]
            pairs = [result["comparisons"][str(n)].get(arm) for n in lengths]
            if any(p is None for p in pairs):
                continue
            relative = average(pairs, "matched")
            absolute = average(pairs, "plain")
            rows.append(dict(split=split, arm=arm, control=control_for(arm), scope=scope,
                             lengths="|".join(map(str, lengths)), count=len(lengths),
                             iou=float(np.mean([p["matched"]["graph"] for p in pairs])),
                             passed_lengths=sum(p["passed"] for p in pairs), **relative,
                             **{"plain_" + k: v for k, v in absolute.items()}))
    return rows


def rank_validation(plan, val):
    """A partial run can report completed lengths, never a provisional overall winner."""
    winners, ranking = {}, []
    for n in LENGTHS:
        items = val["comparisons"][str(n)]
        if len(items) != sum(applicable(n, a) for a in CANDIDATES):
            continue
        ordered = sorted(items, key=lambda a: (items[a]["passed"], items[a]["matched"]["graph"],
                                              items[a]["matched"]["delta_positive"], a), reverse=True)
        for rank, arm in enumerate(ordered, 1):
            p = items[arm]
            d = p["matched"]
            ranking.append(dict(days=n, rank=rank, arm=arm, passed=p["passed"], iou=d["graph"],
                                delta=d["delta"], delta_positive=d["delta_positive"],
                                delta_plain=p["plain"]["delta"]))
        winners[str(n)] = dict(ranking[-len(ordered)])
    complete = len(winners) == len(LENGTHS) and sum(val["progress"].values()) == 192
    ranking.sort(key=lambda r: (r["passed"], r["iou"], r["delta_positive"], r["arm"], r["days"]),
                 reverse=True)
    for j, row in enumerate(ranking, 1):
        row["overall_rank"] = j if complete else None
    decision = dict(id=plan["id"], eight_id=plan["eight_id"], complete=complete, rule=plan["selection"],
                    selection=ranking[0] if complete else None, per_window=winners)
    return decision, ranking


def add_section(lines, result, title, picks):
    pairs, scores = result["comparisons"], result["scores"]
    completed = [x for d in pairs.values() for x in d.values()]
    lines.extend([f"## {title}", "",
                  f"已有 {sum(result['progress'].values())}/192 个 V4 记录，完成 {len(completed)}/46 项配对。"
                  f"其中 {sum(x['matched']['delta'] > 0 for x in completed)} 项超过匹配对照，"
                  f"{sum(x['plain']['delta'] > 0 for x in completed)} 项超过同天数 V2 Plain，"
                  f"{sum(x['passed'] for x in completed)} 项达到预设标准。", ""])

    def matrix_value(n, arm, control):
        if not applicable(n, arm):
            return "不适用"
        item = pairs[str(n)].get(arm)
        return "待齐" if item is None else gain(item[control]["delta"])

    for key, name in (("matched", "匹配对照"), ("plain", "同天数 V2 Plain")):
        lines.extend([f"### 相对{name}的综合增益", ""])
        table(lines, ["图结构", *[f"{n} 天" for n in LENGTHS]],
              [[NAMES[a], *[matrix_value(n, a, key) for n in LENGTHS]] for a in CANDIDATES])
    grouped = [d for d in result["by_model"] if d["scope"] == "applicable"]
    if grouped:
        lines.extend(["### 跨输入时长的平均增益", "",
                      "每种设计在适用长度全部齐备后按长度等权平均。跨日匹配有五种长度，其余有六种。"
                      "对比不同设计时可用汇总文件中 common 行，统一比较 2、3、5、8、10 天。"
                      "各窗口共用火场，区间用相同火场索引成组重采样。",""])
        table(lines, ["图结构", "改善窗口", "对匹配对照", "95% 区间", "对 V2 Plain", "95% 区间"],
              [[NAMES[d["arm"]], f"{d['improved_lengths']}/{d['count']}", gain(d["delta"]),
                f"{gain(d['ci_low'])} 至 {gain(d['ci_high'])}", gain(d["plain_delta"]),
                f"{gain(d['plain_ci_low'])} 至 {gain(d['plain_ci_high'])}"] for d in grouped])
    lines.extend(["### 各组综合 IoU 及敏感性分析", "",
                  "星号表示该输入长度的验证集排名第一。右侧各差值均相对于同组匹配对照。"
                  "三种子完整且对照齐备时才给出配对结果。其余可见逐种子记录。", ""])
    detail = []
    for n in LENGTHS:
        label = str(n)
        for arm in CANDIDATES:
            if arm not in pairs[label]:
                continue
            item = pairs[label][arm]
            d = item["matched"]
            marked = NAMES[arm] + (" ★" if picks.get(label, {}).get("arm") == arm else "")
            detail.append([n, marked, pct(d["graph"]), NAMES[item["control"]], pct(d["control"]),
                           gain(d["delta"]), " 至 ".join(map(gain, d["ci95"])),
                           gain(d["delta_empty0"]), gain(d["delta_positive"]),
                           f"{sum(x > 0 for x in d['by_seed'])}/3", "是" if item["passed"] else "否"])
    if detail:
        table(lines, ["天数", "候选", "综合", "对照", "对照分", "图增益", "95% 区间",
                      "空并集计 0", "真值非空", "提升种子数", "达标"], detail)
    lines.extend(["### 全部模型的三项任务", ""])
    table(lines, ["天数", "模型", "综合", "活动火", "累计烧毁区", "五日新增均值", "相对 Plain"],
          [[n, NAMES[a], pct(x["iou"]), *map(pct, x["tasks"]), gain(x["delta_plain"])]
           for n in LENGTHS for a, x in scores[str(n)].items()])


def markdown(data):
    decision, target = data["selection"], data["target"]
    lines = ["# TS-SatFire 多时长图结构对照实验", "",
             "沿用已筛选的三个种子 42、43、45，新增 159 次训练，复用 8 天 V4 的 33 次训练和各时长原 V2 结果。"
             "固定相同的预测日、标签、五日预测期、地形、BCE + Dice 及首次到达约束，不使用气象变量或旋转翻转增强。"
             "1 天只有当前观测，缺少可匹配的前一天，因此保留时序自环，跨日两种连边均不适用。", "",
             "图增益为候选减去同长度匹配对照，单位为百分点。局部边界组对照为原 V2 Plain，其余各组使用各自自环。"
             "与同长度 V2 Plain 的差值也单独报告，以区分连边的作用与新增分支的作用。"
             "IoU 以百分数表示，按火场和种子等权平均。活动火、累计烧毁区和五日新增均值各占三分之一。"
             "主指标真值和预测都为空时计 1。另比较空并集计 0 和各输出仅纳入真值非空火场两种口径。", "",
             f"预设标准要求综合增益至少 {pct(target['three_task_gain'])} 个百分点、"
             f"至少 {target['positive_seeds']} 个种子提升、真值非空增益至少 {pct(target['positive_truth_gain'])} 个百分点，"
             "空并集计 0 时仍有改善，且综合分超过同天数 V2 Plain。"
             "95% 区间固定种子，按配对火场重采样 10,000 次。测试集此前已查看，未校正多重比较，所有结论均为探索性。", "",
             "[冻结计划](plan.json) · [逐种子结果](by_seed.csv) · [模型分数](scores.csv) · [配对结果](comparisons.csv) · "
             "[评分敏感性](sensitivity.csv) · [各设计跨时长汇总](by_model.csv) · [验证排名](validation_ranking.csv) · "
             "[逐场结果](results.json)", "",
             "CSV 与 JSON 的分数和差值使用小数。空白表示等待配对，未齐的输入长度不参与排名。", "",
             "## 按验证集选出的候选", "",
             "每次训练仅按验证集综合 IoU 选取轮次。候选优先满足预设标准，再按验证集综合分和真值非空增益排序。"
             "同一长度内的排名及全部长度的总排名均不引用测试分数。", ""]
    if decision["complete"]:
        top = decision["selection"]
        status = "达到" if top["passed"] else "未达到"
        lines.extend([f"验证总排名第一为 **{top['days']} 天的{NAMES[top['arm']]}**，"
                      f"验证综合 IoU 为 {pct(top['iou'])}%，{status}预设标准。", ""])
    else:
        lines.extend(["尚有验证记录未齐，暂不确定总排名。", ""])
    overview = []
    for n, choice in decision["per_window"].items():
        item = data.get("test", {}).get("comparisons", {}).get(n, {}).get(choice["arm"])
        test = ["—"] * 3 if item is None else [pct(item["matched"]["graph"]), gain(item["matched"]["delta"]),
                                               gain(item["plain"]["delta"])]
        overview.append([n, NAMES[choice["arm"]], pct(choice["iou"]), gain(choice["delta"]),
                         gain(choice["delta_plain"]), *test])
    if overview:
        table(lines, ["天数", "验证首位", "验证综合", "对匹配对照", "对 Plain", "测试综合",
                      "对匹配对照", "对 Plain"], overview)
    for split, title in (("test", "测试集 · 12 个火场"), ("val", "验证集 · 7 个火场")):
        if split in data:
            add_section(lines, data[split], title, decision["per_window"])
    return "\n".join(lines)


def main(root=OUT, val_only=False):
    """Always ingest validation first. A validation-only run leaves test reports untouched."""
    root = Path(root)
    plans, manifest = protocols(root)
    plan = plans[root]
    epochs, rows = {}, defaultdict(list)
    data = dict(id=plan["id"], eight_id=plans[EIGHT]["id"], reference=plans[WINDOWS]["id"],
                target=plan["target"])
    for split in (("val",) if val_only else ("val", "test")):
        result = analyze(root, plans, manifest[split], split, epochs, rows)
        result["by_model"] = aggregate(split, result)
        rows["by_model"].extend(result["by_model"])
        data[split] = result
        completed = sum(result["progress"].values())
        paired = sum(map(len, result["comparisons"].values()))
        if completed == 192 and (paired != 46 or sum(map(len, result["scores"].values())) != 76):
            raise ValueError("Incomplete V4 comparison matrix")
        print(split, f"{completed}/192 runs, {paired}/46 pairs", result["progress"])
        if split == "val":
            decision, rows["validation_ranking"] = rank_validation(plan, result)
            data["selection"] = decision
            locked = root / "selection.json"
            if locked.exists() and read(locked) != decision:
                raise ValueError("Validation decision changed after selection")
            if decision["complete"] and not locked.exists():
                locked.write_text(json.dumps(decision, indent=2, allow_nan=False), encoding="utf8")
            if decision["complete"]:
                print("Validation choice", decision["selection"])
    dest = root / "validation_only" if val_only else root
    dest.mkdir(exist_ok=True)
    # The first completed pair and first ranked window can arrive minutes
    # apart. Even before that, keep every CSV readable with a header.
    effect_fields = ["delta", "ci_low", "ci_high", "delta_empty0", "delta_positive",
                     "improved_lengths", *[f"gain_{s}" for s in SEEDS]]
    pending_fields = {
        "by_model": ["split", "arm", "control", "scope", "lengths", "count", "iou", "passed_lengths",
                     *effect_fields, *["plain_" + k for k in effect_fields]],
        "validation_ranking": ["days", "rank", "arm", "passed", "iou", "delta", "delta_positive",
                               "delta_plain", "overall_rank"],
        "comparisons": ["split", "days", "arm", "control", "iou", "control_iou", "delta", "ci_low",
                        "ci_high", "delta_empty0", "delta_positive", "plain_iou", "delta_plain",
                        "plain_ci_low", "plain_ci_high", "positive_plain", "empty0_plain",
                        "improved_seeds", "improved_fires", "passed", *METRIC_KEYS,
                        *[f"gain_{s}" for seed in SEEDS for s in (seed, f"plain_{seed}")],
                        *["gain_" + k for k in METRIC_KEYS]]}
    for name in ("by_seed", "scores", "comparisons", "sensitivity", "by_model", "validation_ranking"):
        series = rows[name]
        fields = list(series[0]) if series else pending_fields[name]
        with (dest / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(series)
    (dest / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    text = markdown(data)
    if val_only:
        text = text.replace("](plan.json)", "](../plan.json)")
    (dest / "report_zh.md").write_text(text, encoding="utf8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    main(args.root, args.val_only)
