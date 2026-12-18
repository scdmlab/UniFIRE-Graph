"""Offline validation gate and paired fire-level reporting for the frozen V8 study."""
import argparse
import csv
from pathlib import Path

if __package__:
    from . import report_v12 as paired
else:
    import report_v12 as paired


OUT = paired.OUT.parent / "unified_wildfire_v14"
ARMS = (*paired.CONTROLS, "transport")
SEEDS, DAYS, REFS = paired.SEEDS, paired.DAYS, paired.REFS
table, pct, gain = paired.table, paired.pct, paired.gain


def label(k):
    return paired.label(k) if k in paired.PREVIOUS else "V14 " + k.capitalize()


def frozen_counts(root, phase):
    """Compare every TP/FP/FN triplet, including changes that would keep IoU identical."""
    v8 = root.parent / paired.PREVIOUS["message"]
    for seed in SEEDS:
        for days in DAYS:
            baseline = paired.read(v8 / phase / f"{seed}_message_{days:02d}.json")["event_counts"]
            frozen = range(7) if days == 1 else (0, 2, 3, 4, 5, 6)
            for kind in ARMS:
                path = root / phase / f"{seed}_{kind}_{days:02d}.json"
                counts = paired.read(path)["event_counts"]
                if counts.keys() != baseline.keys():
                    raise ValueError(f"Unexpected events in {path}")
                for fire, truth in baseline.items():
                    for c in frozen:
                        if counts[fire][c] != truth[c]:
                            raise ValueError(f"Frozen channel {c} changed for event {fire} in {path}")


def decision(rows):
    # The additional V12 nonempty FFPM check is automatically satisfied because
    # every future triplet must match V8 exactly for these V14 residuals.
    winner, details = paired.decision(rows, ("transport",))
    return winner, details["transport"]


def validation(root):
    plan = paired.read(root / "plan.json")
    runs = plan["rows"]
    expected = {f"{s}_{k}" for s in SEEDS for k in ARMS}
    if (not plan["id"] or plan["epochs"] != 12 or tuple(plan["days"]) != DAYS
            or tuple(plan["seeds"]) != SEEDS or len(runs) != len(expected)
            or {r["run_id"] for r in runs} != expected
            or any(r["run_id"] != f"{r['seed']}_{r['kind']}" for r in runs)):
        raise ValueError("Expected nine V14 runs with 12 epochs and six histories")
    stamps = {}
    cubes, present = paired.load(root, plan, "val", ARMS, stamps)
    frozen_counts(root, "val")
    for s in SEEDS:
        source = plan["initial"][str(s)]
        rid = f"{s}_message"
        digest, epoch, _ = stamps[rid]
        if (source.get("run_id", rid) != rid or source["sha256"] != digest
                or source.get("epoch", epoch) != epoch):
            raise ValueError(f"Wrong frozen V8 Message checkpoint for seed {s}")
    rows = paired.summarize("val", cubes, present, stamps)
    winner, details = decision(rows)
    return plan, stamps, rows, winner, details, cubes


def choose(root=OUT):
    """Only read plans and validation records. Incomplete panels cannot select a model."""
    return validation(Path(root))[3]


def stability(lines, cubes):
    lines.extend(["### 按火场和种子核对", "",
                  "下表为 Transport 减各对照的综合 IoU 差值，单位为百分点。固定权重，逐次剔除一场火，"
                  "列出其余火场的均值差范围。该分析不参与选模。", ""])
    body = []
    for ref in REFS:
        diff = (cubes["transport"] - cubes[ref]).mean(0)
        score = (diff[..., 0] + diff[..., 1] + diff[..., 2:].mean(-1)) / 3
        fire, seed = score.mean(0), score.mean(1)
        omitted = (fire.sum() - fire) / (len(fire) - 1)
        body.append([label(ref), gain(score.mean()), f"{(fire > 0).sum()}/{len(fire)}",
                     f"[{gain(omitted.min())}, {gain(omitted.max())}]", *map(gain, seed)])
    table(lines, ["对照", "均值差", "胜出火场", "逐次剔除一场", *[f"种子 {s}" for s in SEEDS]], body)


def section(lines, title, rows, cubes):
    arms = (*paired.PREVIOUS, *ARMS)
    delta = rows["transport", "mean"]["iou"] - rows["local", "mean"]["iou"]
    comparison = "与 V11 Local 持平"
    if delta != 0:
        comparison = ("低于" if delta < 0 else "高于") + " V11 Local"
    lines.extend([f"## {title}", "",
                  f"Transport 的六时长平均综合 IoU {comparison}，差值为 {gain(delta)} 个百分点。"
                  "V11 Local 额外经过微调和远期校准，作为历史参照参与验证门槛判断。", "",
                  "### 六时长平均 IoU（%）", ""])
    table(lines, ["模型", *paired.LABELS],
          [[label(k), *[pct(rows[k, "mean"][m]) for m in paired.METRICS]] for k in arms])
    lines.extend(["### 各输入时长的综合 IoU（%）", ""])
    table(lines, ["天数", *map(label, arms)],
          [[d, *[pct(rows[k, d]["iou"]) for k in arms]] for d in DAYS])
    lines.extend(["### 各输入时长的 BA IoU（%）和相对 V8 的差值（百分点）", ""])
    table(lines, ["天数", *map(label, arms), "Transport 减 V8"],
          [[d, *[pct(rows[k, d]["ba"]) for k in arms],
            gain(rows["transport", d]["ba"] - rows["message", d]["ba"])] for d in DAYS])
    lines.extend(["核对通过。每个种子、输入时长和火场的 AF 及 D1–D5 的 TP、FP、FN 均与 V8 Message 一致。"
                  "一天输入下，BA 的三项计数也完全一致。", ""])
    stability(lines, cubes)


def intervals(lines, rows):
    lines.extend(["### 测试集配对差值及 95% 区间（百分点）", "",
                  "按火场配对重采样 10,000 次。每次保留相同的种子及输入时长，计算 Transport 减各对照的差值。"
                  "非空 FFPM 的区间仅使用每个预测日均有正例的重采样。区间未校正多重比较、模型选择或种子筛选。", ""])

    def interval(d, ref, metric):
        row = rows["transport", d]
        key = ref + "_" + metric
        return (gain(row["delta_" + key]) + " [" + gain(row["ci_low_" + key]) + ", "
                + gain(row["ci_high_" + key]) + "]")

    table(lines, ["输入时长", "对照", *paired.LABELS[:5]],
          [["六时长均值" if d == "mean" else "10 天", label(ref),
            *[interval(d, ref, m) for m in paired.METRICS[:5]]] for d in ("mean", 10) for ref in REFS])


def report(rows, winner, info, cubes, test, test_cubes):
    status = "Transport 未通过验证门槛，本轮不进入测试。"
    if winner:
        status = "Transport 通过验证门槛。" + ("已完成锁定的九组测试。" if test else "本报告仅包含验证结果。")
    lines = ["# V14 冻结 V8 Message 的烧毁区图修正实验", "", status, "",
             "[V12 验证](../unified_wildfire_v12/report_zh.md)中，Transport 在 5、8、10 天输入下"
             "综合分高于 V8 Message，但六时长均值未超过 V8。本轮对这一长历史表现作探索性跟进。", "",
             "三个分支分别冻结同种子的 V8 Message，仅训练新增的烧毁区残差分支 12 轮。"
             "新增分支以 4×4 像素块为节点。Node 只用本节点，Uniform 对有效邻域等权聚合，"
             "Transport 在发送端归一化边权，将各节点的消息分配给 3×3 邻域内的有效节点。"
             "三者均保留 V8 原有的图，输入不含天气观测或预报。新增分支只修正 BA 的 logit，"
             "修正量乘以 (T−1)/(T+2)，其中 T 为输入天数，因此一天输入与 V8 完全相同。"
             "相对 V8 的综合 IoU 变化只来自 BA，数值等于 BA 差值的三分之一。", "",
             "每个种子用六时长平均综合 IoU 的 75% 加 10 天综合 IoU 的 25% 选择一个验证检查点，"
             "用于所有历史长度。每场火合并全部时点的 TP、FP、FN 后计算 IoU，空并集计 1。"
             "火场、种子和历史长度分别等权。综合 IoU 为 AF、BA 和五日 FFPM 的等权均值。"
             "非空 FFPM 按预测日只纳入真实新增非空的火场，再对五日等权平均。", "",
             "种子 42、43、45 经过早期筛选。12 场测试火灾此前用于开发，结果属于探索性证据。", "",
             "[实验计划](plan.json) · [逐时长及分种子分数（小数）](scores.csv)", "",
             "## 验证集筛选", "",
             "Transport 须在六时长平均综合 IoU 上严格超过 V8 Message、V11 Local、Node 和 Uniform。"
             "相对 V8 Message，10 天综合 IoU 须更高，且至少 4 个时长胜出。一天输入固定为平局。", "",
             "差值单位为百分点。胜出时长数及 10 天差值均相对 V8。判断使用未舍入分数。", ""]
    table(lines, [*["对 " + label(k) for k in REFS], "胜出时长数", "10 天综合差", "通过"],
          [[*[gain(info["changes"][ref]) for ref in REFS], f"{info['wins']}/6",
            gain(info["ten"]), "是" if winner else "否"]])
    section(lines, "验证集（7 场火）", rows, cubes)
    if test:
        section(lines, "测试集（12 场火）", test, test_cubes)
        intervals(lines, test)
    return "\n".join(lines) + "\n"


def main(phase, root=OUT):
    root = Path(root)
    plan, stamps, rows, winner, info, cubes = validation(root)
    test, test_cubes = {}, {}
    if phase == "test":
        if winner != "transport":
            raise ValueError("V14 Transport did not pass the validation gate. Test is disabled.")
        # Checks the lock against all nine validation digests before reading test counts.
        test = paired.test_rows(root, plan, stamps, winner)
        frozen_counts(root, "test")
        test_cubes, _ = paired.load(root, plan, "test", ARMS, stamps)
    text = report(rows, winner, info, cubes, test, test_cubes)
    data = [*rows.values(), *test.values()]
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    (root / "report_zh.md").write_text(text, encoding="utf-8")
    print(f"V14 {phase} complete. Validation choice: {winner}.")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("val", "test"))
    main(parser.parse_args().phase)
