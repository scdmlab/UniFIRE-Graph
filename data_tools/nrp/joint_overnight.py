"""V20 validation-only graph and state-path contrasts. Run with python -B data_tools/nrp/joint_overnight.py 20."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .report_overnight import DAYS, SEEDS, analyze, paired, table
else:
    from report_overnight import DAYS, SEEDS, analyze, paired, table


ROOT = Path(__file__).resolve().parents[2] / "outputs" / "unified_wildfire_v20"
ARMS = ("node", "uniform", "scar", "fire", "joint", "detach", "fixed")
LABEL = {"message": "V8 Message", "local": "V11 Local"}
METRICS = ("综合", "AF", "BA", "FFPM", "非空 D2–D5")


def iou(x):
    union = x.sum(-1)
    return 100 * np.divide(x[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0)


def scores(channels):
    """Reduce seven IoUs to composite and three tasks, preserving all leading axes."""
    af, ba, front = channels[..., 0], channels[..., 1], channels[..., 2:].mean(-1)
    return np.stack(((af + ba + front) / 3, af, ba, front), -1)


def load_counts(root):
    rows, audit = analyze(20, root)
    if set(audit["arms"]) != set(ARMS) or audit["frozen_channels"] != [2]:
        raise ValueError("Expected the seven V20 arms with frozen D1")
    ids = sorted(paired.read(root / "val/42_node_10.json")["event_counts"])
    counts = {}
    for arm in (*paired.PREVIOUS, *ARMS):
        folder = root.parent / paired.PREVIOUS[arm] if arm in paired.PREVIOUS else root
        x = np.empty((len(DAYS), len(SEEDS), len(ids), 7, 3), dtype=np.int64)
        for i, day in enumerate(DAYS):
            for j, seed in enumerate(SEEDS):
                r = paired.read(folder / "val" / f"{seed}_{arm}_{day:02d}.json")
                if r["split"] != "val" or sorted(r["event_counts"]) != ids:
                    raise ValueError(f"Changed validation panel in {arm}")
                x[i, j] = [r["event_counts"][e] for e in ids]
        truth = x[..., 0] + x[..., 2]
        if arm == "message":
            target = truth[0, 0]
            positive = target[:, 3] > 0
            if (not (target[:, 2] > 0).all() or positive.sum() != 6 or
                    not np.all((target[:, 3:] > 0) == positive[:, None])):
                raise ValueError("Expected seven D1 positive fires and the same six on D2 through D5")
        if not (truth == target).all():
            raise ValueError(f"Unpaired truth in {arm}")
        if arm in ARMS:
            for day, ch in ((slice(None), 2), (DAYS.index(1), 1)):
                if not np.array_equal(x[day, :, :, ch], counts["message"][day, :, :, ch]):
                    raise ValueError(f"Changed protected D1 or one-day BA counts in {arm}")
        y = iou(x)
        expected = [[[100 * rows[arm, d][f"{m}_{s}"] for m in ("iou", "af", "ba", "front")]
                     for s in SEEDS] for d in DAYS]
        np.testing.assert_allclose(scores(y).mean(2), expected, rtol=0, atol=1e-10)
        row = rows[arm, "mean"]
        np.testing.assert_allclose(y[:, :, positive, 3:].mean((0, 1, 2)),
                                   [100 * row[f"positive_d{i}"] for i in range(2, 6)],
                                   rtol=0, atol=1e-10)
        if x[:, :, ~positive, 3:, 1].sum() != row["empty_fp"]:
            raise ValueError(f"Empty-target false positives disagree in {arm}")
        counts[arm] = x
    return ids, counts, positive


def contrasts(data):
    n, s, f, j = (data[k] for k in ("node", "scar", "fire", "joint"))
    return {
        "烧痕图主效应": ((s - n) + (j - f)) / 2,
        "传播图主效应": ((f - n) + (j - s)) / 2,
        "交互": (j - f) - (s - n),
        "joint − node": j - n,
        "joint − uniform": j - data["uniform"],
        "joint − detach": j - data["detach"],
        "detach − fixed": data["detach"] - data["fixed"],
        "joint − fixed": j - data["fixed"],
        "joint − V8": j - data["message"],
        "joint − V11": j - data["local"],
    }


def report(ids, counts, positive):
    macro, pooled, empty = {}, {}, {}
    for arm, x in counts.items():
        y = iou(x)
        # Store all fires for the first four metrics. Restrict the final
        # metric to the same positive fires only when taking a mean.
        macro[arm] = np.concatenate((scores(y), y[..., 3:].mean(-1, keepdims=True)), -1)
        pooled[arm] = np.r_[scores(iou(x.sum((0, 1, 2)))),
                            iou(x[:, :, positive, 3:].sum((0, 1, 2))).mean()]
        empty[arm] = int(x[:, :, ~positive, 3:, 1].sum())

    def average(a):
        return np.r_[a[..., :4].mean((0, 1, 2)), a[:, :, positive, 4].mean()]

    def fmt(a):
        return [f"{v:+.4f}" for v in a]

    labels = {k: LABEL.get(k, k) for k in counts}
    effects, pixels, fp = contrasts(macro), contrasts(pooled), contrasts(empty)
    lines = ["# V20 联合模型的图结构与任务传递对照", "",
             "V20 七组都沿用 V8 骨干和 V19 node 活动火分支结构。已逐火场和种子核对所有历史长度的 D1 "
             "及一天输入的 BA，TP、FP、FN 均与 V8 相同。每组每个种子共用一个检查点。", "",
             "node、scar、fire、joint 依次表示两个新增模块仅使用自身、仅启用烧痕图、仅启用传播图、"
             "两图同时启用。uniform 为两处等权聚合。这五组均将修正的 AF、BA 传给远期残差并允许梯度回传。"
             "两项主效应分别平均另一项开、关时的配对差。交互为 joint − fire − scar + node。", "",
             "joint − detach 检查这条传递路径上的梯度，detach − fixed 检查改用修正状态的前向影响。"
             "fixed 给远期残差传递冻结的 V8 状态。arrival 仍连接 BA 和预测增长，联合选模和全局梯度裁剪也可能影响差值。"
             "仅使用反复参与开发的验证集，结果属于探索性证据。", "",
             "## 按火场等权的 IoU（%）", "",
             "综合分等权平均 AF、BA 和五日 FFPM。空并集计 1。火场、种子和历史长度分别等权。"
             f"非空 D2–D5 仅计四日均有增长的 {positive.sum()} 场火。零增长误报累计自火场 "
             + "、".join(np.asarray(ids)[~positive]) + " 的 D2–D5，单位为像素次数。", ""]
    table(lines, ["模型", *METRICS, "零增长误报"],
          [[labels[k], *[f"{v:.4f}" for v in average(x)], empty[k]] for k, x in macro.items()])
    lines.extend(["## 配对差值（百分点）", "", "误报差为像素次数，主效应取两项差值的平均。", ""])
    table(lines, ["对照", *METRICS, "误报差"],
          [[k, *fmt(average(x)), f"{fp[k]:+.1f}"] for k, x in effects.items()])
    lines.extend(["## 分种子与输入长度的综合差值（百分点）", ""])
    table(lines, ["对照", *SEEDS, *[f"{d} 天" for d in DAYS]],
          [[k, *fmt(x[..., 0].mean((0, 2))), *fmt(x[..., 0].mean((1, 2)))] for k, x in effects.items()])
    lines.extend(["## 分种子与输入长度的非空 D2–D5 差值（百分点）", "",
                  "剔除范围表示逐次去掉一场有增长的火灾后，剩余五场的平均差值范围。", ""])
    late = []
    for k, x in effects.items():
        z = x[:, :, positive, 4]
        fire = z.mean((0, 1))
        loo = (fire.sum() - fire) / (len(fire) - 1)
        late.append([k, *fmt(z.mean((0, 2))), *fmt(z.mean((1, 2))), f"[{loo.min():+.4f}, {loo.max():+.4f}]"])
    table(lines, ["对照", *SEEDS, *[f"{d} 天" for d in DAYS], "逐场剔除"], late)
    lines.extend(["## 各火场的综合差值（百分点）", "",
                  "剔除范围表示逐次去掉一场后剩余火场的综合差值范围，保持原有权重和检查点。", ""])
    body, wins = [], []
    for k, x in effects.items():
        fire = x.mean((0, 1))
        z = fire[:, 0]
        loo = (z.sum() - z) / (len(z) - 1)
        body.append([k, *fmt(z), f"[{loo.min():+.4f}, {loo.max():+.4f}]"])
        columns = [*fire[:, :4].T, fire[positive, 4]]
        wins.append([k, *[f"{(v > 1e-12).sum()}/{len(v)}" for v in columns]])
    table(lines, ["对照", *ids, "逐场剔除"], body)
    lines.extend(["各指标差值为正的火场数。分母为纳入该指标的火场数。", ""])
    table(lines, ["对照", *METRICS], wins)
    lines.extend(["## 合并像素后的敏感性检查", "",
                  "各通道先合并所有火场、种子和时长的 TP、FP、FN，再算 IoU 并按原任务和预测日权重平均。"
                  "非空 D2–D5 先排除零增长火场。重复预测同一像素会重复计数。下两表分别为 IoU 百分比与百分点差值。", ""])
    table(lines, ["模型", *METRICS], [[labels[k], *[f"{v:.4f}" for v in x]] for k, x in pooled.items()])
    table(lines, ["对照", *METRICS], [[k, *fmt(x)] for k, x in pixels.items()])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, choices=[20], nargs="?", default=20)
    parser.parse_args()
    text = report(*load_counts(ROOT))
    (ROOT / "joint_zh.md").write_text(text, encoding="utf-8")
    print("Verified V20 validation, D1 and one-day BA. Wrote joint_zh.md.")
