"""Offline V9 evaluation against V8 Message, using paired event-level TP/FP/FN.

This is a reporter only. It never selects a checkpoint or promotes a candidate.
When a test lock exists, read only complete, locked V9 test runs.
"""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS
from report_v5 import validate
from report_windows import CHANNELS, LENGTHS, OUTPUTS, ci, pct, read, signed, table


OUT = OUTPUTS / "unified_wildfire_v9"
BASE = ("message", "point")
ARMS = ("tune", "detail", "reach", "both", "focus")
METRICS = ("iou", "af", "ba", "front", "positive_front")
HEADS = ["综合", "AF", "BA", "FFPM", "非空 FFPM"]
DAILY = list(CHANNELS[2:])


def label(arm):
    return ("V8 " if arm in BASE else "V9 ") + arm.capitalize()


def design(root, arms, epochs, original):
    plan = read(root / "plan.json")
    runs = {r["run_id"]: r for r in plan["rows"]}
    expected = {f"{s}_{a}" for s in SEEDS for a in arms}
    if (not plan["id"] or plan["original"] != original or plan["epochs"] != epochs
            or tuple(plan["days"]) != LENGTHS or tuple(plan["seeds"]) != SEEDS
            or set(runs) != expected or len(plan["rows"]) != len(runs)
            or any(rid != f"{r['seed']}_{r['kind']}" for rid, r in runs.items())):
        raise ValueError(f"Unexpected plan in {root}")
    return plan, runs


def selected(root, plan, runs, stamps):
    lock = read(root / "selection.json")
    ids = set(lock["run_ids"])
    if (lock["id"] != plan["id"] or not ids or not ids <= runs.keys()
            or len(ids) != len(lock["run_ids"])
            or lock["checkpoints"] != {rid: stamps[plan["id"], rid][0] for rid in ids}):
        raise ValueError("Test lock differs from the validated V9 checkpoints")
    arms = tuple(a for a in ARMS if any(runs[k]["kind"] == a for k in ids))
    if (len(arms) != 2 or "tune" not in arms or lock["kind"] not in set(arms) - {"tune"}
            or ids != {f"{s}_{a}" for s in SEEDS for a in arms}):
        raise ValueError("Test lock must include the selected candidate and Tune at all seeds")
    return arms


def ready(root, split, arms):
    return all((root / split / f"{s}_{arm}_{d:02d}.json").is_file()
               for arm in arms for s in SEEDS for d in LENGTHS)


def load(root, split, arms, plans, events, stamps):
    """Axes per arm are history length, seed, event, channel, TP/FP/FN."""
    reference = None
    counts = {}
    epochs = {}
    for arm in (*BASE, *arms):
        folder = root.parent / "unified_wildfire_v8" if arm in BASE else root
        plan, runs = plans[folder]
        cube = np.empty((len(LENGTHS), len(SEEDS), len(events), 7, 3), dtype=np.int64)
        epochs[arm] = {}
        for j, seed in enumerate(SEEDS):
            rid = f"{seed}_{arm}"
            quality = []
            for i, days in enumerate(LENGTHS):
                path = folder / split / f"{rid}_{days:02d}.json"
                r = read(path)
                expected = dict(runs[rid], id=plan["id"], split=split, days=days)
                if (any(r[k] != v for k, v in expected.items()) or r.get("inference") == "d4"
                        or not 1 <= r["epoch"] <= plan["epochs"]):
                    raise ValueError(f"Unexpected record in {path}")
                stamp = r["checkpoint_sha256"], r["epoch"], r["selection_score"]
                if (not re.fullmatch("[a-f0-9]{64}", stamp[0]) or not np.isfinite(stamp[2])
                        or stamps.setdefault((plan["id"], rid), stamp) != stamp):
                    raise ValueError(f"Checkpoint mismatch in {path}")
                if reference is None:
                    first = np.asarray([r["event_counts"][e] for e in events])
                    reference = first[..., 0] + first[..., 2]
                validate(r, events, reference)
                cube[i, j] = [r["event_counts"][e] for e in events]
                epochs[arm][seed] = r["epoch"]
                if split == "val":
                    if arm in BASE:
                        quality.append(r["score"])
                    else:
                        raw = cube[i, j, :, 2:]
                        pos = reference[:, 2:] > 0
                        nonempty = np.divide(raw[..., 0], raw.sum(-1),
                                             out=np.zeros(pos.shape), where=pos)
                        diagnostic = (nonempty.sum(0) / pos.sum(0)).mean()
                        quality.append(.5 * r["iou"][0] + .25 * (np.mean(r["iou"][2:]) + diagnostic))
            if quality and not np.isclose(.75 * np.mean(quality) + .25 * quality[0],
                                          stamp[2], rtol=0, atol=1e-7):
                raise ValueError(f"Invalid validation checkpoint score for {rid}")
        counts[arm] = cube
    return counts, epochs


def scores(x):
    """Per-history, per-seed channels, followed by three-task and AF diagnostics."""
    tp, fp, fn = np.moveaxis(x, -1, 0)
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.ones_like(tp, dtype=float), where=union > 0)
    # Supports are identical across arms, lengths and seeds (checked in load).
    present = (tp + fn)[0, 0] > 0
    if not np.all(present.any(0)):
        raise ValueError("At least one channel lacks any positive events")
    avg = iou.mean(2)
    positive = (iou * present).sum(2) / present.sum(0)
    out = {key: avg[..., i] for i, key in enumerate(CHANNELS)}
    out.update({"positive_" + k: positive[..., i] for i, k in enumerate(CHANNELS)})
    out["front"] = avg[..., 2:].mean(-1)
    out["positive_front"] = positive[..., 2:].mean(-1)
    out["iou"] = (out["af"] + out["ba"] + out["front"]) / 3
    # Precision and recall are macro averages over the same truth-positive fires.
    # A completely missed positive fire receives zero precision and zero recall.
    hit, false, miss = (v[..., present[:, 0], 0] for v in (tp, fp, fn))
    out["af_precision"] = (hit / np.maximum(1, hit + false)).mean(-1)
    out["af_recall"] = (hit / (hit + miss)).mean(-1)
    return out, iou, present


def bootstrap(diff, present, draws):
    """Paired event resampling, conditional on fixed seeds and histories.

    diff is the event x channel difference averaged over the paired runs.
    For the diagnostic, rebuild each horizon's denominator in each draw.
    """
    samples = diff[draws]
    support = present[draws, 2:]
    means = samples.mean(1)
    af, ba = means[:, 0], means[:, 1]
    front = means[:, 2:].mean(1)
    positive = support.sum(1)
    keep = positive.min(1) > 0
    nonempty = ((samples[..., 2:] * support).sum(1)[keep] / positive[keep]).mean(1)
    values = ((af + ba + front) / 3, af, ba, front, nonempty)
    return {k: np.quantile(v, (0.025, 0.975)) for k, v in zip(METRICS, values)}


def summarize(split, counts, epochs):
    events = counts["message"].shape[2]
    draws = np.random.default_rng(731).integers(events, size=(10_000, events))
    baseline, raw, present = scores(counts["message"])
    rows = {}
    for arm, cube in counts.items():
        metrics, iou, _ = scores(cube)
        for i, length in enumerate((*LENGTHS, "mean")):
            ix = slice(None) if length == "mean" else slice(i, i + 1)
            row = dict(split=split, days=length, kind=arm)
            for k, v in metrics.items():
                avg = v[ix].mean(0)
                delta = avg - baseline[k][ix].mean(0)
                row[k] = avg.mean()
                row["delta_" + k] = delta.mean()
                if k in METRICS:
                    for s, score, gain in zip(SEEDS, avg, delta):
                        row[f"{k}_{s}"] = score
                        row[f"delta_{k}_{s}"] = gain
            for s in SEEDS:
                row[f"epoch_{s}"] = epochs[arm][s]
            changed = cube[ix, ..., 1, :] != counts["message"][ix, ..., 1, :]
            row["ba_changed_triplets"] = int(changed.any(-1).sum())
            bounds = bootstrap((iou[ix] - raw[ix]).mean((0, 1)), present, draws)
            for k, (lo, hi) in bounds.items():
                row[f"ci_low_{k}"], row[f"ci_high_{k}"] = lo, hi
            rows[arm, length] = row
    return rows, present.sum(0)


def section(lines, split, counts, epochs):
    rows, support = summarize(split, counts, epochs)
    title = "验证集" if split == "val" else "测试集"
    lines.extend([f"## {title}", "",
                  "AF、BA、D1 至 D5 各有 " + "、".join(map(str, support)) + " 个真值非空火场。", ""])
    modified = [a for a in counts if a not in BASE and rows[a, "mean"]["ba_changed_triplets"]]
    if modified:
        lines.extend(["与 V8 Message 相比，以下模型的 BA 像素计数发生了变化。"
                      + "，".join(f"{label(a)} 有 {rows[a, 'mean']['ba_changed_triplets']} 组"
                                for a in modified) + "。每组对应一个时长、种子与火场。", ""])
    else:
        lines.extend(["所有 V9 模型在每个时长、种子和火场的 BA 像素计数均与 V8 Message 一致。", ""])
    for d, heading in (("mean", "六时长等权均值"), (10, "10 天输入")):
        lines.extend([f"### {heading}（%）", ""])
        table(lines, ["模型", *HEADS, "AF 精确率", "AF 召回率", *[k.upper() for k in DAILY]],
              [[label(a), *[pct(rows[a, d][k]) for k in
                            (*METRICS, "af_precision", "af_recall", *DAILY)]] for a in counts])
        lines.extend([f"**{heading}相对 V8 Message 的变化与 95% 区间（百分点）**", ""])

        def interval(a, k):
            r = rows[a, d]
            return signed(r["delta_" + k]) + " [" + ci((r["ci_low_" + k], r["ci_high_" + k])) + "]"

        table(lines, ["模型", *HEADS], [[label(a), *[interval(a, k) for k in METRICS]]
                                     for a in counts if a != "message"])
    if "tune" in counts:
        others = [a for a in counts if a not in BASE and a != "tune"]
        if others:
            lines.extend(["### 相对同轮 Tune 的六时长均值变化（百分点）", ""])
            table(lines, ["模型", *HEADS],
                  [[label(a), *[signed(rows[a, "mean"][k] - rows["tune", "mean"][k])
                                for k in METRICS]] for a in others])
    lines.extend(["### 同时提升活动火和非空蔓延预测的时长", "",
                  "列出相对 V8 Message 的变化。天数指输入历史的长度，差值单位为百分点。", ""])
    comparison = []
    for a in counts:
        if a in BASE:
            continue
        wins = [str(d) for d in LENGTHS if rows[a, d]["delta_af"] > 0
                and rows[a, d]["delta_positive_front"] > 0]
        r = rows[a, "mean"]
        comparison.append([label(a), "、".join(wins) or "无", *[signed(r["delta_" + k])
                           for k in ("af", "af_precision", "af_recall", "front", "positive_front")],
                           signed(rows[a, 10]["delta_iou"])])
    table(lines, ["模型", "同时提升的天数", "AF", "AF 精确率", "AF 召回率", "FFPM", "非空 FFPM",
                  "10 天综合"], comparison)
    lines.extend(["### 仅计每日真实新增非空的火场，六时长等权均值（%）", ""])
    table(lines, ["模型", "非空 FFPM", *[k.upper() for k in DAILY]],
          [[label(a), *[pct(rows[a, "mean"]["positive_" + k]) for k in ("front", *DAILY)]]
           for a in counts])
    lines.extend(["### 逐时长结果（%）", ""])
    table(lines, ["天数", "模型", *HEADS, *[k.upper() for k in DAILY]],
          [[d, label(a), *[pct(rows[a, d][k]) for k in (*METRICS, *DAILY)]]
           for d in LENGTHS for a in counts])
    lines.extend(["### 逐种子六时长均值（%）", ""])
    table(lines, ["模型", "种子", "轮次", *HEADS],
          [[label(a), s, rows[a, "mean"][f"epoch_{s}"],
            *[pct(rows[a, "mean"][f"{k}_{s}"]) for k in METRICS]] for a in counts for s in SEEDS])
    return list(rows.values())


def main(root=OUT):
    root = Path(root)
    if not ready(root, "val", ARMS):
        print("Awaiting 90 V9 validation records")
        return
    v8 = root.parent / "unified_wildfire_v8"
    manifest = read(root.parent / "nrp_unified_wildfire_v1/input/manifest.json")
    data = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    original = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    plans = {v8: design(v8, BASE, 40, original), root: design(root, ARMS, 16, original)}
    plan, runs = plans[root]
    stamps = {}
    val = load(root, "val", ARMS, plans, sorted(manifest["val"]), stamps)
    for seed in SEEDS:
        initial = plan["initial"][str(seed)]
        if (plan["reference"] != plans[v8][0]["id"] or initial["run_id"] != f"{seed}_message"
                or (initial["sha256"], initial["epoch"]) != stamps[plan["reference"], initial["run_id"]][:2]):
            raise ValueError(f"V9 did not start from V8 Message for seed {seed}")
    test_arms = selected(root, plan, runs, stamps) if (root / "selection.json").exists() else ()
    complete = bool(test_arms) and ready(root, "test", test_arms)
    status = "当前只报告验证集。"
    if test_arms:
        status = "测试名单已锁定为 " + "、".join(map(label, test_arms)) + "。"
        status += "测试计数已齐全。" if complete else "测试计数尚未齐全，暂只报告验证集。"
    lines = ["# V9 活动火与火线推进预测", "", status, "",
             "V9 从同种子的 V8 Message 初始化，固定共享特征和累计烧毁区分支，续训 16 轮。"
             "Tune 微调原有活动火和蔓延相关模块。Detail 增加原分辨率的热异常与局部背景对比。"
             "Reach 根据不同半径内的火源和烧毁状态修正未来五日预测。Both 合并两者。"
             "Focus 在 Both 上增加有活动火窗口的 Dice 损失和未来第 2 至 5 天的多尺度监督。", "",
             "以 V8 Message 为主对照，V8 Point 为同代参照。每个模型每个种子使用同一检查点评估六种历史长度。"
             "AF 为当日活动火，BA 为当日累计烧毁区，D1–D5 为未来每日新增烧毁区，FFPM 为五天 IoU 均值。"
             "综合分将 AF、BA、FFPM 等权平均。", "",
             "先汇总每场火全部时点的 TP、FP、FN，逐通道计算 IoU。火场等权，空并集计 1。"
             "非空 FFPM 按预测日分别排除无真实新增的火场，再等权平均五天。AF 精确率和召回率"
             "在 AF 真值非空的火场中等权计算，没有预测火点时两者计零。各时长和种子等权。", "",
             "V9 选择检查点时对验证集 AF、FFPM、非空 FFPM 分别赋权 50%、25%、25%。"
             "六时长均值占 75%，10 天输入额外占 25%。下表的综合 IoU 仍采用三任务等权的报告口径。", "",
             "候选需在验证集的六时长平均 AF、FFPM、非空 FFPM、综合分及 10 天综合分均超过 V8 Message，"
             "BA 六时长平均下降不得超过 0.02 个百分点。优先选择 AF 和非空 FFPM 同时提高的时长最多的候选，"
             "再看六时长平均验证质量。Tune 只作为续训对照。", "",
             "95% 区间按火场配对重采样 10,000 次，每次保持全部种子和相同的输入长度。"
             "非空 FFPM 的区间排除缺少任一预测日正例的重采样。区间未校正多次比较与选模。"
             "种子 42、43、45 在早期实验后筛选，测试火场已用于开发，结果为探索性证据。", "",
             "[实验计划](plan.json) · [逐时长与种子结果（小数）](scores.csv)", ""]
    rows = section(lines, "val", *val)
    if complete:
        test = load(root, "test", test_arms, plans, sorted(manifest["test"]), stamps)
        rows.extend(section(lines, "test", *test))
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print("V9 report ready, test complete", complete)
    return rows


if __name__ == "__main__":
    main()
