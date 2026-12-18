"""Supplementary D4 evaluation of the frozen V6 choice and two controls."""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import report_v6 as v6
from metrics_v3 import SEEDS, compare
from report_days_v4 import (LENGTHS, MODELS, applicable, gain, load_split, pct,
                            protocols, read, table)


OUT = v6.OUT / "d4"
SPLITS = ("val", "test")


def original_panel(parent, choice):
    """Rank against the published ordinary-inference panel without rerunning selection."""
    panel = defaultdict(dict)
    with (parent / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            n, split = int(r["days"]), r["split"]
            key = r["study"], r["kind"]
            scores = panel[split, n]
            if (n not in LENGTHS or split not in SPLITS or key in scores
                    or (r["selected"] == "True") != (key == ("V6", choice))
                    or not 0 <= float(r["iou"]) <= 1):
                raise ValueError(f"Invalid ordinary panel row {(split, n, key)}")
            scores[key] = float(r["iou"])
    for n in LENGTHS:
        expected = {("V2", "plain"), ("V2", "graph")}
        expected.update(("V4", a) for a in MODELS if applicable(n, a))
        expected.update((study, a) for study, arms in v6.GRAPHS.items() for a in ("plain", "self", *arms))
        for split in SPLITS:
            if panel[split, n].keys() != expected:
                raise ValueError(f"Missing ordinary comparisons in {split} at {n} days")
    return panel


def records(root, split, arms, plan, events, support, checkpoints):
    """Check D4 against the original checkpoint, not the resulting aggregate score."""
    rows = [r for r in plan["rows"] if r["kind"] in arms]
    if len(rows) != 9 or {(r["kind"], r["seed"]) for r in rows} != {
            (a, s) for a in arms for s in SEEDS}:
        raise ValueError("Expected three matched V6 seeds in each of three arms")
    expected = {f"{r['run_id']}_{n:02d}.json" for r in rows for n in LENGTHS}
    if {f.name for f in (root / split).glob("*.json")} != expected:
        raise ValueError(f"Expected 54 frozen D4 results on {split}")
    raw, d4 = defaultdict(list), defaultdict(list)
    for row in sorted(rows, key=lambda r: r["seed"]):
        rid = row["run_id"]
        for n in LENGTHS:
            name = f"{rid}_{n:02d}.json"
            for base, group in ((root.parent, raw), (root, d4)):
                r = read(base / split / name)
                needed = dict(row, split=split, days=n, id=plan["id"])
                if (any(r[k] != v for k, v in needed.items())
                        or (group is d4 and r.get("inference") != "d4")
                        or (group is raw and r.get("inference") == "d4")):
                    raise ValueError(f"Unexpected model, split or inference in {base / split / name}")
                v6.v5.validate(r, events, support)
                key = r["checkpoint_sha256"], r["epoch"]
                if (not re.fullmatch("[0-9a-f]{64}", key[0])
                        or checkpoints.setdefault(rid, key) != key):
                    raise ValueError(f"Checkpoint mismatch for {rid} on {split}, {n} days")
                group[n, row["kind"]].append(r)
    return raw, d4


def evaluate(root, choice, plan, panel, inference, locked):
    plans, manifest = protocols(v6.v5.V4)
    if plan["original"] != plans[v6.V2]["original"]:
        raise ValueError("V6 input protocol differs from the ordinary reference")
    arms = ("plain", "self", choice)
    checkpoints, old_epochs, results = {}, {}, {}
    for split in SPLITS:
        old, _, events = load_split(v6.v5.V4, plans, split, manifest[split], old_epochs, [])
        counts = old[10, "plain"][0]["event_counts"]
        a = np.asarray([counts[e] for e in events])
        raw, d4 = records(root, split, arms, plan, events, a[..., 0] + a[..., 2], checkpoints)
        if {rid: value[0] for rid, value in checkpoints.items()} != inference["checkpoints"]:
            raise ValueError("Model digests differ from the frozen D4 protocol")
        for seed in SEEDS:
            rid = f"{seed}_{choice}"
            saved = locked["files"][str(seed)]
            if saved["run_id"] != rid or (saved["sha256"], saved["epoch"]) != checkpoints[rid]:
                raise ValueError(f"Checkpoint differs from selection for {rid}")
        for n in LENGTHS:
            previous = panel[split, n]
            history = {key: x for key, x in previous.items() if key[0] in ("V2", "V4")}
            best = max(history, key=lambda k: (history[k], k[1]))
            combined = dict(previous)
            for arm in arms:
                items = d4[n, arm]
                row = v6.model_row(split, n, "V6_D4", arm, items, old[n, "plain"])
                row.update(inference="d4", selected=arm == choice, v4_best_arm=best[1])
                for ref, control in (("plain", d4[n, "plain"]), ("self", d4[n, "self"]),
                                     ("original", raw[n, arm]), ("v4_best", old[n, best[1]])):
                    v6.paired(row, ref, compare(items, control))
                for ref, k in (("old_plain", ("V2", "plain")), ("v4_best", best),
                               ("original", ("V6", arm))):
                    if not np.isclose(row[ref + "_iou"], previous[k], atol=1e-10, rtol=0):
                        raise ValueError(f"Ordinary score mismatch in {split} at {n} days for {k}")
                combined["V6_D4", arm] = row["iou"]
                results[split, n, arm] = row
            top = max(combined.values())
            leaders = " / ".join(" ".join(k) for k, v in combined.items() if v == top)
            for arm in arms:
                row = results[split, n, arm]
                row.update(rank_all=1 + sum(x > row["iou"] for x in combined.values()),
                           pool_size=len(combined), top_iou=top, top_model=leaders,
                           delta_top=row["iou"] - top,
                           rank_d4=1 + sum(combined["V6_D4", a] > row["iou"] for a in arms))
    return results


def report(choice, results):
    lines = ["# V6 固定权重的 D4 推理补充评估", "",
             f"沿用[原验证选择](../selected/selection.json) **V6 {choice}**，不重新选择模型或检查点。"
             "主结果仍以[普通推理](../report_zh.md)为准。"
             "同一权重在正方形的八种旋转或翻转变换下分别前向计算，将各输出概率图逆变换回原坐标后等权平均，"
             "仍以概率达到 0.5 为正。"
             "每个样本需要普通推理八倍的前向次数。V6 Plain、Self 和选定模型采用同样的推理流程。", "",
             "排名使用各输入长度的三种子平均综合 IoU。普通推理全表保留历史 V2、V4、V5、V6 的所有记录，"
             "另加入三个增强结果。通常共 26 项，1 天没有 V4 的两种历史匹配，故共 24 项。"
             "同一权重的普通和增强结果分别计入，按未舍入分数比较，平分并列。"
             "历史最高取自各划分、各时长对应的原 V2 和 V4 表，含 Plain 和自环，存在事后挑选偏差。", "",
             "综合 IoU 为活动火、累计烧毁区和五日新增烧毁区均值的等权平均，单位为百分数。"
             "增益为选定模型的 D4 分数减去列中对照，单位为百分点。"
             "真值与预测均空时主指标计 1。另按输出仅统计真值非空的火场，并复核空并集计 0 的敏感性。"
             "三个种子 42、43、45 经前期筛选，测试火场此前已查看。所有比较仅作探索性描述。", "",
             "[D4 全部分数、各对照的逐种子差值和敏感性（小数）](scores.csv) · "
             "[普通推理全表](../scores.csv)", ""]
    for split, title in (("test", "测试集 · 12 个火场"), ("val", "验证集 · 7 个火场")):
        rows = [results[split, n, choice] for n in LENGTHS]
        wins = {ref: sum(r["delta_" + ref] > 0 for r in rows)
                for ref in ("plain", "self", "original", "old_plain", "v4_best")}
        lines.extend(["## " + title, "",
                      f"六个时长中，增强后的选定模型在 {wins['plain']} 个上超过增强 Plain，"
                      f"{wins['self']} 个上超过增强 Self，{wins['original']} 个上超过自身普通推理，"
                      f"{wins['old_plain']} 个上超过历史 Plain，{wins['v4_best']} 个上超过历史最高。", ""])
        table(lines, ["天数", "选定模型 D4", "全表排名", "D4 Plain", "D4 Self", "自身普通版", "历史 Plain",
                      "历史最高配置", "历史最高"],
              [[r["days"], pct(r["iou"]), f"{r['rank_all']}/{r['pool_size']}",
                *[pct(r[k + "_iou"]) for k in ("plain", "self", "original", "old_plain")],
                r["v4_best_arm"], pct(r["v4_best_iou"])] for r in rows])
        lines.extend(["### 主指标增益", ""])
        table(lines, ["天数", "对 D4 Plain", "对 D4 Self", "对自身普通版", "对历史 Plain", "对历史最高",
                      "相对 D4 Self 的 95% 区间", "胜 D4 Self 的种子数"],
              [[r["days"], *[gain(r["delta_" + ref]) for ref in wins],
                f"{gain(r['ci_low_self'])} 至 {gain(r['ci_high_self'])}", f"{r['better_seeds_self']}/3"]
               for r in rows])
        lines.extend(["### 仅计真值非空火场的增益", ""])
        table(lines, ["天数", "对 D4 Plain", "对 D4 Self", "对自身普通版", "对历史 Plain", "对历史最高"],
              [[r["days"], *[gain(r["positive_" + ref]) for ref in wins]] for r in rows])
    lines.extend(["95% 区间固定种子，按火场配对重采样 10,000 次。窗口共享火场及权重，"
                  "不能视为独立样本。区间未校正多重比较。", ""])
    return "\n".join(lines)


def main(root=OUT):
    root = Path(root)
    parent = root.parent
    locked = read(parent / "selected" / "selection.json")
    choice = locked["kind"]
    if choice in v6.GRAPHS["V5"]:
        print("V5 selected, no supplementary V6 evaluation")
        return None
    if choice not in v6.GRAPHS["V6"] or locked.get("study", "V6").upper() != "V6":
        raise ValueError("Expected one frozen V6 choice")
    if any(len(list((root / split).glob("*.json"))) < 54 for split in SPLITS):
        print("Awaiting 54 D4 records on each split")
        return None
    plan = read(parent / "plan.json")
    inference = read(root / "inference.json")
    if (inference["id"] != plan["id"] or locked.get("id", plan["id"]) != plan["id"]
            or inference["kind"] != choice):
        raise ValueError("D4 protocol and frozen selection differ")
    original = original_panel(parent, choice)
    results = evaluate(root, choice, plan, original, inference, locked)
    text = report(choice, results)
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(results.values()))))
        writer.writeheader()
        writer.writerows(results.values())
    (root / "report_zh.md").write_text(text, encoding="utf-8")
    print("Supplemental D4", choice, len(results), "rows")
    return results


if __name__ == "__main__":
    main()
