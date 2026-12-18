"""Validation gate and paired fire-level evaluation of the V8 daily feature branch."""
import csv
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS, compare
from report_v5 import ingest
from report_v6 import OUT as V6, paired
from report_v7 import ANCESTORS, across_lengths, panel, paths, ready
from report_windows import LENGTHS, OUT as WINDOWS, V2, ci, pct, read, signed as gain, table, verify_plan
from window_sensitivity import METRICS


OUT = V6.parent / "unified_wildfire_v8"
ARMS = ("point", "message")
REFS = (*ANCESTORS, "point")
LABEL = dict(space="V6 Space", plain="V6 Plain", self="V6 Self", point="Point", message="Message")


def load(root, split, expected, previous, manifest, checks):
    # The first half of panel reads only the three V6 controls on this split.
    groups = panel(root, split, {}, previous, manifest, checks)
    events = sorted(manifest[split])
    counts = groups[10, "space"][0]["event_counts"]
    a = np.asarray([counts[e] for e in events])
    stems = {Path(name).stem: fields for name, fields in expected.items()}
    data, count = ingest(root, split, stems, events, a[..., 0] + a[..., 2], checks)
    if count != len(expected) or set(data) != {(n, arm) for n in LENGTHS for arm in ARMS}:
        raise ValueError("Incomplete V8 panel")
    for rows in data.values():
        if [r["seed"] for r in rows] != list(SEEDS):
            raise ValueError("Incomplete V8 seed pairing")
        for r in rows:
            if (r["epoch"] < 1 or not r.get("checkpoint_sha256") or r.get("selection_score") is None
                    or r.get("inference") == "d4"):
                raise ValueError(f"Unexpected V8 checkpoint or inference for {r['run_id']}")
    groups.update(data)
    return groups


def averages(groups, arm):
    return np.array([np.mean([r["score"] for r in groups[n, arm]]) for n in LENGTHS])


def gate(groups):
    """Use unrounded three-seed validation scores. Ties do not qualify."""
    if any(r["split"] != "val" for rows in groups.values() for r in rows):
        raise ValueError("Validation only")
    message, space, point = (averages(groups, arm) for arm in ("message", "space", "point"))
    return bool(message[0] > space[0] and message.mean() > space.mean()
                and message.mean() > point.mean() and np.count_nonzero(message > space) >= 4)


def validation(root):
    if not (root / "plan.json").exists():
        return None
    plan = read(root / "plan.json")
    expected = paths(plan, ARMS)
    if not ready(root, "val", expected):
        return None
    original, previous = read(V2 / "plan.json"), read(V6 / "plan.json")
    manifest = verify_plan(read(WINDOWS / "plan.json"), original)
    if (not plan["id"] or plan["id"] == previous["id"] or previous["original"] != original["original"]
            or plan.get("reference", previous["id"]) != previous["id"]
            or plan.get("original", previous["original"]) != previous["original"]
            or plan.get("epochs", 40) != 40 or sorted(plan["days"], reverse=True) != list(LENGTHS)
            or len(plan["rows"]) != len(ARMS) * len(SEEDS) or
            {(r["seed"], r["kind"]) for r in plan["rows"]} != {(s, a) for s in SEEDS for a in ARMS}):
        raise ValueError("Unexpected V8 plan, seeds or manifest")
    checks = {}
    val = load(root, "val", expected, previous, manifest, checks)
    return val, plan, expected, previous, manifest, checks


def passes(root=OUT):
    """Never inspect any test files, selection locks or reports. Wait for all 36 validations."""
    data = validation(Path(root))
    return data is not None and gate(data[0])


def key(ref):
    return "v6_" + ref if ref in ANCESTORS else ref


def summarize(split, groups):
    rows, means = {}, {}
    for n in LENGTHS:
        for arm in ARMS:
            items = groups[n, arm]
            iou = np.mean([r["iou"] for r in items], axis=0)
            row = dict(split=split, days=n, kind=arm, iou=np.mean([r["score"] for r in items]),
                       af=iou[0], ba=iou[1], front=iou[2:].mean())
            row.update({f"d{i}": v for i, v in enumerate(iou[2:], 1)})
            for r in items:
                row[f"iou_{r['seed']}"] = r["score"]
                row[f"epoch_{r['seed']}"] = r["epoch"]
            for ref in REFS:
                d = compare(items, groups[n, ref])
                paired(row, key(ref), d)
                for metric, change in zip(METRICS[1:], d["task_delta"] + d["day_delta"]):
                    row[f"gain_{key(ref)}_{metric}"] = change
            rows[n, arm] = row
    for arm in ARMS:
        for ref in REFS:
            if ref == arm:
                continue
            stats = across_lengths(groups, arm, ref)
            for rule, prefix in (("empty_one", "delta_"), ("positive_only", "positive_")):
                mean = np.mean([rows[n, arm][prefix + key(ref)] for n in LENGTHS])
                if not np.isclose(mean, stats[rule]["overall"][0], atol=1e-10, rtol=0):
                    raise ValueError("Cross-window estimates disagree")
            means[arm, ref] = stats
    return dict(rows=rows, means=means, scores={a: averages(groups, a) for a in ANCESTORS + ARMS})


def section(lines, result, title):
    scores, rows = result["scores"], result["rows"]
    vs_space = scores["message"] - scores["space"]
    vs_point = scores["message"] - scores["point"]
    lines.extend([f"## {title}", "",
                  f"Message 在 {np.count_nonzero(vs_space > 0)}/6 个时长上超过 V6 Space，"
                  f"10 天差值为 {gain(vs_space[0])} 个百分点，六时长均值差为 {gain(vs_space.mean())} 个百分点。"
                  f"相对 Point 的六时长均值差为 {gain(vs_point.mean())} 个百分点。", "",
                  "### 综合 IoU（%）", ""])
    table(lines, ["天数", *[LABEL[a] for a in scores]],
          [[n, *[pct(v[i]) for v in scores.values()]] for i, n in enumerate(LENGTHS)]
          + [["均值", *[pct(v.mean()) for v in scores.values()]]])
    lines.extend(["### 六时长等权平均的配对差值（百分点）", ""])
    pairs = []
    for (arm, ref), stats in result["means"].items():
        delta, lo, hi = stats["empty_one"]["overall"]
        positive, low, high = stats["positive_only"]["overall"]
        pairs.append([LABEL[arm], LABEL[ref], gain(delta), ci((lo, hi)), gain(positive), ci((low, high)),
                      *[gain(stats["empty_one"][m][0]) for m in METRICS[1:4]]])
    table(lines, ["分支", "对照", "主指标", "95% 区间", "真值非空", "非空 95% 区间", "AF", "BA", "蔓延均值"], pairs)
    lines.extend(["### 逐时长配对差值（百分点）", ""])
    table(lines, ["天数", "分支", "对 Space", "对 Space 的 95% 区间", "对 Space 真值非空",
                  "对 Plain", "对 Self", "对 Point", "对 Point 的 95% 区间", "对 Point 真值非空"],
          [[n, LABEL[arm], gain(r["delta_v6_space"]), ci((r["ci_low_v6_space"], r["ci_high_v6_space"])),
            gain(r["positive_v6_space"]), gain(r["delta_v6_plain"]), gain(r["delta_v6_self"]),
            *([gain(r["delta_point"]), ci((r["ci_low_point"], r["ci_high_point"])), gain(r["positive_point"])]
              if arm == "message" else ["—"] * 3)] for (n, arm), r in rows.items()])
    lines.extend(["### 新增邻居传递的分任务增益（Message 减 Point，百分点）", ""])
    table(lines, ["天数", "AF", "BA", "蔓延均值", "D1", "D2", "D3", "D4", "D5"],
          [[n, *[gain(rows[n, "message"]["gain_point_" + metric]) for metric in METRICS[1:]]]
           for n in LENGTHS])


def report(result):
    status = "验证门槛未通过，仅报告验证集，不启动测试。"
    if result["passed"]:
        status = "验证门槛已通过。" + ("已完成测试。" if "test" in result else "测试结果尚未齐全。")
    lines = ["# V8 早期逐日特征与空间邻居传递", "", f"**{status}**", "",
             "仅用验证集的三个种子均值判断。Message 须在 10 天、六时长等权均值和至少 4 个时长超过 V6 Space，"
             "并在六时长等权均值上超过 Point。四项必须同时满足，平局不算胜。", "",
             "两组都保留 V6 Space 的原有图，从头训练 40 轮，使用相同 D4 训练增强，在四分之一分辨率增加逐日热源和光谱分支。"
             "Point 只处理各节点自身的新增特征，Message 再按热源和地形加权聚合邻域消息。"
             "两者之差衡量新增邻居传递的作用。每个种子各用一个检查点评估全部输入时长，采用普通推理。", "",
             "综合 IoU 将活动火、累计烧毁区和五日新增烧毁区均值等权，火场和种子分别等权。空并集计 1，"
             "真值非空分析只计各输出有正标签的火场。95% 区间由火场配对重采样 10,000 次得到，"
             "每次保留全部种子和时长。种子 42、43、45 经早期筛选，火场也曾用于模型开发，结果属于探索性比较。", "",
             "[实验计划](plan.json) · [逐时长、逐种子和各对照的配对结果（小数）](scores.csv)", ""]
    section(lines, result["val"], "验证集")
    if "test" in result:
        section(lines, result["test"], "测试集")
    return "\n".join(lines)


def main(root=OUT):
    root = Path(root)
    data = validation(root)
    if data is None:
        print("Awaiting 36 validation records")
        return None
    val, plan, expected, previous, manifest, checks = data
    result = dict(passed=gate(val), val=summarize("val", val))
    lock = root / "selection.json"
    if result["passed"] and lock.exists():
        vote = read(lock)
        hashes = {r["run_id"]: checks[r["run_id"]][1] for r in plan["rows"]}
        if (vote["id"] != plan["id"] or vote["kind"] != "message" or vote["checkpoints"] != hashes
                or sorted(vote["run_ids"]) != sorted(hashes)):
            raise ValueError("V8 test selection disagrees with validation")
        if ready(root, "test", expected):
            test = load(root, "test", expected, previous, manifest, checks)
            result["test"] = summarize("test", test)
    text = report(result)
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(result["val"]["rows"].values()))))
        writer.writeheader()
        for split in ("val", "test"):
            if split in result:
                writer.writerows(result[split]["rows"].values())
    (root / "report_zh.md").write_text(text, encoding="utf-8")
    print("V8 validation gate", result["passed"], "test complete", "test" in result)
    return result


if __name__ == "__main__":
    main()
