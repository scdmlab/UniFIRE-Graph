"""Select one V7 graph using validation only. Test it alongside three controls."""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS, compare
from report_v5 import validate
from report_v6 import OUT as V6, paired
from report_windows import LENGTHS, OUT as WINDOWS, V2
from report_windows import pct, read, signed as gain, table, verify_plan
from window_sensitivity import METRICS, estimates


OUT = V6.parent / "unified_wildfire_v7"
CANDIDATES = ("scar", "range", "fused")
CONTROLS = ("extend", "align", "local")
ANCESTORS = ("space", "plain", "self")
LABELS = dict(space="V6 Space", plain="V6 Plain", self="V6 Self", extend="Extend",
              align="Align", local="Local", scar="Scar", range="Range", fused="Fused")


def design(root):
    manifest = verify_plan(read(WINDOWS / "plan.json"), read(V2 / "plan.json"))
    plan, previous = read(root / "plan.json"), read(V6 / "plan.json")
    if (not plan["id"] or plan.get("original", previous["original"]) != previous["original"]
            or plan["reference"] != previous["id"] or plan["epochs"] != 16
            or previous["original"] != read(V2 / "plan.json")["original"]
            or sorted(plan["days"], reverse=True) != list(LENGTHS)
            or len(plan["rows"]) != 18
            or {(r["seed"], r["kind"]) for r in plan["rows"]} != {
                (s, a) for s in SEEDS for a in CONTROLS + CANDIDATES}):
        raise ValueError("Unexpected V7 plan, seeds or manifest")
    return plan, previous, manifest


def paths(plan, arms):
    result = {}
    for row in plan["rows"]:
        if row["kind"] not in arms:
            continue
        rid = row["run_id"]
        if rid != f"{row['seed']}_{row['kind']}":
            raise ValueError(f"Invalid run ID {rid}")
        for n in LENGTHS:
            result[f"{rid}_{n:02d}.json"] = dict(row, id=plan["id"], days=n)
    if len(result) != len(arms) * len(SEEDS) * len(LENGTHS):
        raise ValueError("Missing or repeated run ID")
    return result


def ready(root, split, expected):
    names = {p.name for p in (root / split).glob("*.json")}
    if not names <= expected.keys():
        raise ValueError(f"Unplanned {split} files {names - expected.keys()}")
    return names == expected.keys()


def panel(root, split, expected, previous, manifest, checkpoints):
    events = sorted(manifest[split])
    groups = defaultdict(list)
    reference = None
    for folder, names, max_epoch in ((V6, paths(previous, ANCESTORS), 40), (root, expected, 16)):
        for name, fields in names.items():
            path = folder / split / name
            r = read(path)
            if (r["split"] != split or any(r[k] != v for k, v in fields.items())
                    or r.get("inference") == "d4" or not 1 <= r["epoch"] <= max_epoch):
                raise ValueError(f"Wrong protocol, epoch or split in {path}")
            stamp = r["checkpoint_sha256"], r["epoch"], r["selection_score"]
            key = (r["id"], r["run_id"])
            if (not re.fullmatch("[0-9a-f]{64}", stamp[0])
                    or checkpoints.setdefault(key, stamp) != stamp):
                raise ValueError(f"Different checkpoints for {r['run_id']} across lengths or splits")
            if reference is None:
                a = np.asarray([r["event_counts"][e] for e in events])
                reference = a[..., 0] + a[..., 2]
            validate(r, events, reference)
            groups[r["days"], r["kind"]].append(r)
    for items in groups.values():
        items.sort(key=lambda r: r["seed"])
        if [r["seed"] for r in items] != list(SEEDS):
            raise ValueError("Incomplete seed pairing")
    if split == "val":
        for arm in {arm for n, arm in groups}:
            for j, seed in enumerate(SEEDS):
                scores = [groups[n, arm][j]["score"] for n in LENGTHS]
                metric = .75 * np.mean(scores) + .25 * scores[0]
                if not np.isclose(metric, groups[10, arm][j]["selection_score"], atol=1e-7, rtol=0):
                    raise ValueError(f"Invalid validation metric for {arm}, {seed}")
    return groups


def rank(groups):
    """No score or record from a test split can enter the ranking."""
    def score(days, arm):
        rows = groups[days, arm]
        if len(rows) != 3 or any(r["split"] != "val" for r in rows):
            raise ValueError("Validation only")
        return float(np.mean([r["score"] for r in rows]))

    ranking = []
    for arm in CANDIDATES:
        scores = {n: score(n, arm) for n in LENGTHS}
        wins = [n for n in LENGTHS if scores[n] > max(score(n, "space"), score(n, "local"))]
        mean = float(np.mean(list(scores.values())))
        ranking.append(dict(kind=arm, goal=10 in wins and len(wins) >= 4,
                            beats_space_10=scores[10] > score(10, "space"), wins=wins,
                            mean=mean, ten=scores[10], weighted=.75 * mean + .25 * scores[10]))
    # Stable descending sort keeps scar, range, fused as the final tie-break.
    return sorted(ranking, key=lambda r: (r["goal"], r["beats_space_10"], r["weighted"]), reverse=True)


def validation(root):
    plan, previous, manifest = design(root)
    expected = paths(plan, CONTROLS + CANDIDATES)
    if not ready(root, "val", expected):
        return None
    checkpoints = {}
    groups = panel(root, "val", expected, previous, manifest, checkpoints)
    for r in groups[10, "space"]:
        init = plan["initial"][str(r["seed"])]
        if (init["run_id"], init["epoch"], init["sha256"]) != (
                r["run_id"], r["epoch"], r["checkpoint_sha256"]):
            raise ValueError("Wrong seed or V6 Space starting weights")
    return plan, previous, manifest, checkpoints, groups, rank(groups)


def choose(root=OUT):
    """Return a stable ordered list of three graph names, or [] until all 108 validations exist."""
    data = validation(Path(root))
    return [r["kind"] for r in data[-1]] if data else []


def past_best(groups):
    """Only called after the entire 72-record V7 holdout panel has arrived."""
    pool = defaultdict(dict)
    with (V6 / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            n, key, score = int(r["days"]), (r["study"], r["kind"]), float(r["iou"])
            if n not in LENGTHS or key in pool[n] or not 0 <= score <= 1:
                raise ValueError("Invalid historical ranking")
            pool[n][key] = score
    best = {}
    for n in LENGTHS:
        if len(pool[n]) != (21 if n == 1 else 23):
            raise ValueError("Historical comparison set is incomplete")
        for arm in ANCESTORS:
            if not np.isclose(pool[n]["V6", arm], np.mean([r["score"] for r in groups[n, arm]]),
                              atol=1e-10, rtol=0):
                raise ValueError(f"V6 {arm} score mismatch at {n} days")
        top = max(pool[n].values())
        best[n] = (" / ".join(" ".join(k) for k, v in pool[n].items() if v == top), top)
    return best


def summarize(split, groups, arms, ranking, best=None):
    ranks = {r["kind"]: i for i, r in enumerate(ranking, 1)}
    scores = {}
    for n in LENGTHS:
        for arm in arms:
            items = groups[n, arm]
            iou = np.mean([r["iou"] for r in items], axis=0)
            row = dict(split=split, days=n, kind=arm, validation_rank=ranks.get(arm),
                       selected=ranks.get(arm) == 1, iou=float(np.mean([r["score"] for r in items])),
                       af=iou[0], ba=iou[1], front=iou[2:].mean())
            row.update({f"d{i}": v for i, v in enumerate(iou[2:], 1)})
            for r in items:
                row[f"epoch_{r['seed']}"] = r["epoch"]
                row[f"iou_{r['seed']}"] = r["score"]
            for ref in ("space", "local", "align", "extend", "plain", "self"):
                d = compare(items, groups[n, ref])
                key = "v6_" + ref if ref in ANCESTORS else ref
                paired(row, key, d)
                if ref in ("space", "local"):
                    for metric, delta in zip(METRICS[1:], d["task_delta"] + d["day_delta"]):
                        row[f"gain_{key}_{metric}"] = delta
            row.update(old_leader=best[n][0] if best else None, old_best=best[n][1] if best else None,
                       delta_old_best=row["iou"] - best[n][1] if best else None)
            scores[n, arm] = row
    return scores


def across_lengths(groups, arm, reference):
    """A single paired fire draw is reused for all lengths, seeds and outcomes."""
    events = sorted(groups[10, arm][0]["event_counts"])
    draws = np.random.default_rng(731).integers(len(events), size=(10000, len(events)))
    freq = np.column_stack([(draws == i).sum(1) for i in range(len(events))])
    result = {}
    for rule in ("empty_one", "positive_only"):
        points, samples = [], []
        for n in LENGTHS:
            counts = np.asarray([[[r["event_counts"][e] for e in events] for r in groups[n, a]]
                                 for a in (reference, arm)])
            scores, bootstrap = estimates(counts, rule, freq)
            points.append((scores[1] - scores[0]).mean(0))
            samples.append(bootstrap)
        lo, hi = np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0)
        result[rule] = dict(zip(METRICS, zip(np.mean(points, axis=0), lo, hi)))
    return result


def summarize_selected(groups, scores, pick):
    means = {}
    for ref, key in (("space", "v6_space"), ("local", "local"), ("extend", "extend")):
        stats = across_lengths(groups, pick, ref)
        for rule, column in (("empty_one", "delta_"), ("positive_only", "positive_")):
            mean = np.mean([scores[n, pick][column + key] for n in LENGTHS])
            if not np.isclose(mean, stats[rule]["overall"][0], atol=1e-10, rtol=0):
                raise ValueError("Mixed window or sensitivity definitions")
        means[ref] = stats
    return means


def section(lines, result, title, pick):
    scores = result["rows"]
    arms = result["arms"]
    chosen = [scores[n, pick] for n in LENGTHS]
    wins = {b: sum(r["delta_" + b] > 0 for r in chosen) for b in ("v6_space", "local", "extend")}
    means = result["means"]
    overall = means["space"]["empty_one"]["overall"][0]
    goal = "达到" if chosen[0]["delta_v6_space"] > 0 and wins["v6_space"] >= 4 and overall > 0 else "未达到"
    joint = sum(min(r["delta_v6_space"], r["delta_local"]) > 0 for r in chosen)
    lines.extend([f"## {title}", "",
                  f"选定的 **{LABELS[pick]}** 在 {wins['v6_space']}/6 个时长上超过 V6 Space，"
                  f"10 天差值为 {gain(chosen[0]['delta_v6_space'])} 个百分点，六时长均值差为 {gain(overall)} 个百分点。"
                  f"{goal}在 10 天、至少 4 个时长及跨时长均值上均领先 V6 Space 的目标。"
                  f"同时超过 V6 Space 和 Local 的时长有 {joint}/6 个。", "",
                  "### 全部已评估结构的综合 IoU", ""])
    table(lines, ["天数", "V6 Space", "V6 Plain", "V6 Self",
                  *[LABELS[a] + (" ★" if a == pick else "") for a in arms]],
          [[r["days"], *[pct(r["v6_" + a + "_iou"]) for a in ANCESTORS],
            *[pct(scores[r["days"], a]["iou"]) for a in arms]] for r in chosen])
    lines.extend(["### 选定结构相对各对照的增益", ""])
    table(lines, ["天数", "对 Space", "对 Local", "对 Align", "对 Extend", "对 V6 Plain", "对 V6 Self",
                  "对 Space 的 95% 区间", "胜 Space 的种子数"],
          [[r["days"], *[gain(r["delta_" + b]) for b in ("v6_space", "local", "align", "extend", "v6_plain", "v6_self")],
            f"{gain(r['ci_low_v6_space'])} 至 {gain(r['ci_high_v6_space'])}", f"{r['better_seeds_v6_space']}/3"]
           for r in chosen])
    lines.extend(["### 跨时长的配对结果", "",
                  "各时长等权，重采样时每次取同一批火场并保留其全部时长与种子。区间没有把六个时长当作独立样本。", ""])
    rows = []
    for ref, stats in means.items():
        for key, label in (("empty_one", "主指标"), ("positive_only", "真值非空")):
            delta, lo, hi = stats[key]["overall"]
            rows.append([LABELS[ref], label, gain(delta), f"{gain(lo)} 至 {gain(hi)}",
                         *[gain(stats[key][name][0]) for name in METRICS[1:4]]])
    table(lines, ["对照", "口径", "综合增益", "95% 区间", "活动火", "累计烧毁区", "蔓延均值"], rows)
    lines.extend(["### 相对 V6 Space 的分任务与逐日差值", ""])
    table(lines, ["天数", "空并集计零", "真值非空", "AF", "BA", "蔓延均值", "D1", "D2", "D3", "D4", "D5"],
          [[r["days"], gain(r["empty0_v6_space"]), gain(r["positive_v6_space"]),
            *[gain(r["gain_v6_space_" + k]) for k in METRICS[1:]]] for r in chosen])
    if chosen[0]["old_leader"]:
        lines.extend(["### 与历史全表第一名比较", "",
                      "历史最高分来自普通推理的 V2、V4、V5 和 V6 全表，包含旧自环和无图对照。"
                      "各时长均按测试分数事后取最高值，存在选择偏差，只作描述。", ""])
        table(lines, ["天数", "历史第一", "历史最高分", LABELS[pick], "差值"],
              [[r["days"], r["old_leader"], pct(r["old_best"]), pct(r["iou"]), gain(r["delta_old_best"])]
               for r in chosen])


def report(data):
    ranking, pick = data["ranking"], data["selection"]
    lines = ["# V7 多时长图模型续训与对照", "",
             f"验证集选定 **{LABELS[pick]}**。六个时长均沿用这一结构，每个种子只使用一个检查点。"
             "每种结构从同一种子的 V6 Space 初始化，D4 增强续训 16 轮，评估采用普通推理。"
             "验证集评估六种结构共 18 次训练，测试仅评估选定图与三个对照，另外两个候选只保留验证结果。", "",
             "[实验计划](plan.json) · [逐种子、逐日及配对分数](scores.csv)", "",
             "Extend 延续原训练。Align 加入 10 天与 8 天烧毁区在训练背景上的一致性约束。"
             "Local 再加匹配的局部残差分支。Scar 增加相邻区域的烧毁历史信息，Range 按预测日增加传播边，"
             "Fused 同时使用两条路径。三个对照都保留 V6 空间图。相对 Local 的增益衡量新增连边的贡献，"
             "相对 Extend 的增益包含改动训练目标及分支的作用。", "",
             "## 验证排序", "",
             "优先在 10 天且至少 4 个时长同时超过 V6 Space 与 Local 的候选，再比较 10 天是否超过 V6 Space，"
             "最后按六时长均值占 75%、10 天分数占 25% 的加权验证分排序。完全并列时依次选 Scar、Range、Fused。", ""]
    table(lines, ["名次", "候选", "同时胜两者的时长（天）", "满足首要条件", "10 天胜 Space", "10 天", "六时长均值", "加权分"],
          [[i, LABELS[r["kind"]], "、".join(map(str, r["wins"])) or "无", "是" if r["goal"] else "否",
            "是" if r["beats_space_10"] else "否", pct(r["ten"]), pct(r["mean"]), pct(r["weighted"])]
           for i, r in enumerate(ranking, 1)])
    lines.extend(["IoU 用百分数表示，差值用百分点表示，CSV 中均为小数。活动火、累计烧毁区和五日新增烧毁区均值等权。"
                  "火场与种子分别等权，真值和预测均为空时主指标计 1。真值非空分析仅纳入各输出存在正标签的火场。"
                  "95% 区间按配对火场重采样 10,000 次，固定种子，未校正多重比较。"
                  "种子 42、43、45 经早期筛选，火场此前也用于开发，本轮比较为探索性结果。", ""])
    if "test" in data:
        section(lines, data["test"], "测试集 · 12 个火场", pick)
    else:
        lines.extend(["测试结果未齐，当前只报告验证结果。", ""])
    section(lines, data["val"], "验证集 · 7 个火场", pick)
    return "\n".join(lines)


def main(root=OUT):
    root = Path(root)
    data = validation(root)
    if data is None:
        print("Awaiting 108 validation records")
        return None
    plan, previous, manifest, checkpoints, val, ranking = data
    pick = ranking[0]["kind"]
    result = dict(selection=pick, ranking=ranking)
    arms = CONTROLS + CANDIDATES
    scores = summarize("val", val, arms, ranking)
    result["val"] = dict(arms=arms, rows=scores, means=summarize_selected(val, scores, pick))
    locked = root / "selection.json"
    if locked.exists():
        vote = read(locked)
        arms = CONTROLS + (pick,)
        expected = paths(plan, arms)
        selected = {r["run_id"]: checkpoints[plan["id"], r["run_id"]][0] for r in expected.values()}
        if (vote["id"] != plan["id"] or vote["kind"] != pick or vote["ranking"] != [r["kind"] for r in ranking]
                or set(vote["run_ids"]) != selected.keys() or vote["checkpoints"] != selected):
            raise ValueError("Test protocol differs from the validation decision")
        if ready(root, "test", expected):
            test = panel(root, "test", expected, previous, manifest, checkpoints)
            scores = summarize("test", test, arms, ranking, past_best(test))
            result["test"] = dict(arms=arms, rows=scores, means=summarize_selected(test, scores, pick))
    text = report(result)
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(scores.values()))))
        writer.writeheader()
        for split in ("val", "test"):
            if split in result:
                writer.writerows(result[split]["rows"].values())
                print(split, len(result[split]["rows"]), "complete three-seed scores")
    (root / "report_zh.md").write_text(text, encoding="utf-8")
    print("Validation ranking", [r["kind"] for r in ranking])
    return result


if __name__ == "__main__":
    main()
