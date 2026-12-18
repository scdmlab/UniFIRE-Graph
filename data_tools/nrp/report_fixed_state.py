"""Paired inference interventions on archived V8 weights, validation counts only.

render(records) takes one raw count dictionary per seed, history and event.
The command without arguments reads fixed_state_cpu.json. --self-test neither
reads the real data nor writes a report.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "outputs" / "wildfire_night_20261215"
SEEDS = (42, 43, 45)
DAYS = (10, 8, 5, 3, 2, 1)
FIRES = ("20899673", "21890502", "22141596", "24332704", "24332764", "24332939", "24461328")
ARMS = ("center", "active", "burned", "both", "nrp")
NAMES = (*ARMS[:4], "NRP 原始 both")
PAIRS = ("both − center", "AF 邻域主效应", "BA 邻域主效应", "交互", "CPU both − NRP")
# Each row multiplies means of arms in the order given above. The first
# four contrasts use CPU float32 exclusively. Last row checks reproducibility.
WEIGHTS = np.array([
    [-1, 0, 0, 1, 0],
    [-.5, .5, -.5, .5, 0],
    [-.5, -.5, .5, .5, 0],
    [1, -1, -1, 1, 0],
    [0, 0, 0, 1, -1],
])


def panel(records):
    """Return counts by arm, seed, length, event, channel, TP/FP/FN."""
    keys = list(product(SEEDS, DAYS, FIRES))
    if len(records) != len(keys):
        raise ValueError("Expected 126 validation rows")
    index = {}
    for row in records:
        k = row["seed"], row["days"], row["event"]
        if k not in keys or k in index or set(row["counts"]) != set(ARMS):
            raise ValueError(f"Missing or duplicated condition or arm at {k}")
        a = np.asarray([row["counts"][b] for b in ARMS])
        if a.shape != (5, 7, 3) or a.dtype.kind not in "iu" or np.any(a < 0):
            raise ValueError(f"Unexpected counts at {k}")
        if not np.all(a[:4, :2] == a[0, :2]):
            raise ValueError(f"CPU AF/BA predictions changed at {k}")
        index[k] = a.astype(np.int64)
    x = np.stack([index[k] for k in keys], axis=1).reshape(5, 3, 6, 7, 7, 3)
    n = x[..., 0] + x[..., 2]
    if not np.all(n == n[0, 0, 0]):
        raise ValueError("Target support changed across arms, seeds or history lengths")
    valid = n[0, 0, 0] > 0
    if not (valid[:, :3].all() and (valid[:, 3:] == (np.asarray(FIRES) != "21890502")[:, None]).all()):
        raise ValueError("Unexpected validation event/channel support")
    return x, valid[:, 2:]


def iou(x):
    union = x.sum(-1)
    return 100 * np.divide(x[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0)


def effect(values):
    return np.tensordot(WEIGHTS, values, axes=1)


def summarize(scores, mask):
    """IoU in percent. For positive growth the event subset is lead-specific."""
    daily = scores[:, :, :, :, 2:]
    means = scores.mean((1, 2, 3))
    positive = ((daily * mask).sum(3) / mask.sum(0)).mean((1, 2))
    af, ba = means[:, 0], means[:, 1]
    ff = means[:, 2:].mean(1)
    total = (af + ba + ff) / 3
    return np.stack([total, af, ba, ff, positive.mean(1)], axis=1), means[:, 2:], positive


def fmt(x, signed=True):
    x = 0. if abs(x) < .00005 else x
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def table(lines, headers, rows):
    for row in [headers, ["---"] * len(headers), *rows]:
        if len(row) != len(headers):
            raise ValueError("Unexpected table width")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def render(records):
    x, mask = panel(records)
    y = iou(x)
    scores, raw, nonempty = summarize(y, mask)
    ten = summarize(y[:, :, :1], mask)[0]
    fp = x[..., 2:, 1][:, :, :, ~mask].reshape(len(ARMS), -1)
    pooled = iou(x.sum((1, 2, 3)))[:, 2:].mean(-1)
    main = np.column_stack([scores, ten[:, 0], ten[:, 3], pooled])
    diffs = effect(main)
    event = y[..., 2:].mean(-1)  # arm, seed, days, event
    delta = effect(event)
    np.testing.assert_allclose(delta.mean((1, 2, 3)), diffs[:, 3], atol=1e-10)
    np.testing.assert_allclose(diffs[0], diffs[1] + diffs[2], atol=1e-10)
    np.testing.assert_allclose(diffs[:4, 0] * 3, diffs[:4, 3], atol=1e-10)
    # Decompose the unconditioned score with its original denominator.
    part = effect(np.stack([(y[..., 2:] * m).mean((1, 2, 3, 4)) for m in (mask, ~mask)], axis=1))
    np.testing.assert_allclose(part.sum(1), diffs[:, 3], atol=1e-10)
    drift = (x[3] != x[4]).any(-1)
    by_fire = delta.mean((1, 2))
    leave = (by_fire.sum(1, keepdims=True) - by_fire) / 6
    pos_leave = np.stack([
        effect(summarize(y[:, :, :, keep], mask[keep])[0][:, 4])
        for keep in (np.arange(len(FIRES)) != j for j in range(len(FIRES)))
    ], axis=-1)
    lines = [
        "# V8 Message 已训练权重对邻域状态的依赖", "",
        f"固定每个种子的原检查点，在 CPU 上计算，both 减 center 的五日 FFPM 差为 **{fmt(diffs[0, 3])} 个百分点**。"
        f"仅计当日有增长的火场，差为 **{fmt(diffs[0, 4])} 个百分点**。"
        f"在七场中有 {int((by_fire[0] > 1e-10).sum())} 场的原 FFPM 差为正。"
        "该差描述同一套权重对推理时替换输入的敏感性，不能当成训练得到的新模型提升。", "",
        "## 替换了哪些通道", "",
        "未来增长头的状态卷积接收中心 AF、中心 BA 以及两张 9×9 邻域最大值图。"
        "前两个通道不变。both 保留两个最大值，active 只保留 AF 最大值，burned 只保留 BA 最大值，"
        "center 将两者均替换为对应的中心概率。3×3 状态卷积、每日图和共享骨干都保留。"
        "四组使用相同的原验证样本、阈值和 CPU float32 推理条件。"
        "核对 3 个种子、6 个时长、7 场火的 126 组配对，四组 CPU 的当前 AF、BA 计数完全不变。", "",
        "本检查回答已训练模型在收到不同状态值时怎样响应。"
        "通道替换可能改变训练时的输入分布，无法代表重新适应后的精度。"
        "[V27 重训设计](STATE_PROTOCOL.md)另行检验网络从头训练后能否补偿。", "",
        "## 验证 IoU（%）", "",
        "每场火先按截止日累计 TP、FP、FN，再对火场、时长和种子等权平均，空并集计 1。"
        "FFPM 为 D1–D5 的等权均值，综合为 AF、BA、FFPM 的等权均值。"
        "非空 FFPM 在每个预测日仅纳入有新增的火场，依次为 7、6、6、6、6 场，再平均五日。"
        "合并 FFPM 先按日合并所有火场、时长和种子的计数，大火场影响更大。", "",
    ]
    columns = ["综合", "AF", "BA", "FFPM", "非空 FFPM", "10 天综合", "10 天 FFPM", "合并 FFPM"]
    table(lines, ["设置", *columns],
          [[k, *[fmt(v, False) for v in r]] for k, r in zip(NAMES, main)])
    lines += [
        "## 固定权重的配对差（百分点）", "",
        "AF 主效应是 active 减 center 与 both 减 burned 的平均。"
        "BA 主效应是 burned 减 center 与 both 减 active 的平均。"
        "交互等于 both 减 active 再减 burned 加 center。"
        "前四行只比较本机结果，最后一行核对计算环境。", "",
    ]
    table(lines, ["对照", *columns],
          [[k, *map(fmt, r)] for k, r in zip(PAIRS, diffs)])
    for section, arr in [("全部火场", raw), ("仅有增长火场", nonempty)]:
        lines += [f"### {section}的逐日 IoU 及配对差", ""]
        values = [[k, *[fmt(v, False) for v in r]] for k, r in zip(NAMES, arr)]
        changes = [[k, *map(fmt, r)] for k, r in zip(PAIRS, effect(arr))]
        table(lines, ["设置（%）或差（百分点）", *[f"D{i}" for i in range(1, 6)]], values + changes)
    lines += [
        "## 空目标与有增长火场对五日差值的贡献", "",
        "仅 21890502 的 D2–D5 无增长，共 72 个时长、种子和预测日组合。"
        "误报只要还有一个像素，该空目标组的 IoU 就是 0。误报像素次数包含重复观测。", "",
    ]
    table(lines, ["设置", "有误报组 / 空组", "空目标误报像素次数"],
          [[k, f"{np.count_nonzero(r)}/{r.size}", int(r.sum())] for k, r in zip(NAMES, fp)])
    lines += ["以下两项均用全部组作分母，相加得到原 FFPM 的差值。非空 FFPM 使用另一分母。", ""]
    table(lines, ["差（百分点）", "有增长贡献", "空目标贡献", "原 FFPM 差"],
          [[k, *map(fmt, r), fmt(d[3])] for k, r, d in zip(PAIRS, part, diffs)])
    lines += ["## 配对方向与逐场敏感性", "",
              "下表均为五日 FFPM 差，单位为百分点。每列固定一项，其余维度等权平均。", ""]
    for titles, mat in [(SEEDS, delta.mean((2, 3))),
                        ([f"{d} 天" for d in DAYS], delta.mean((1, 3))),
                        (FIRES, by_fire)]:
        table(lines, ["对照", *titles], [[k, *map(fmt, r)] for k, r in zip(PAIRS, mat)])
    lines += ["保持权重不变，轮流剔除一场。非空 FFPM 每次按预测日重新计算非空火场数。", ""]
    table(lines, ["对照", "胜/平/负", "原 FFPM 去一场范围", "非空 FFPM 去一场范围"],
          [[k, f"{(r > 1e-10).sum()}/{(abs(r) <= 1e-10).sum()}/{(r < -1e-10).sum()}",
            f"[{fmt(a.min())}, {fmt(a.max())}]", f"[{fmt(b.min())}, {fmt(b.max())}]"]
           for k, r, a, b in zip(PAIRS, by_fire, leave, pos_leave)])
    lines += [
        "## 数值复核与边界", "",
        f"同一原始 both 结构在本机 CPU float32 与 NRP A100 bfloat16 下共有 {int(drift.sum())}/882 组"
        "事件、种子、时长、通道的 TP、FP、FN 至少一项不同。"
        f"五日 FFPM 的 CPU 减 NRP 差为 {fmt(diffs[4, 3])} 个百分点。"
        "设备和精度均不同，不能将差值单独归因于某一因素。", "",
    ]
    table(lines, ["统计", "AF", "BA", "D1", "D2", "D3", "D4", "D5"],
          [["计数不同组 / 126", *[f"{int(v)}/126" for v in drift.sum((0, 1, 2))]]])
    lines += [
        "原七场反复用于开发和选模，种子也曾筛选，部分火场与训练输入有[局部交叠](SPATIAL_LINKS.md)。"
        "逐场剔除范围仅反映敏感性，不构成独立验证的置信区间，不能从这次干预推断所有图边的贡献。", "",
        "[原始计数](fixed_state_cpu.json) · [复核程序](../../data_tools/nrp/report_fixed_state.py)", "",
    ]
    return "\n".join(lines)


def self_test():
    from copy import deepcopy
    records = []
    for seed, days, e in product(SEEDS, DAYS, FIRES):
        counts = {k: [[1, 0, 1] for _ in range(7)] for k in ARMS}
        if e == "21890502":
            for a in counts.values():
                a[3:] = [[0, 0, 0] for _ in range(4)]
            counts["both"][4][1] = 3
        if e == FIRES[0]:
            counts["both"][3] = [2, 0, 0]
            counts["active"][3] = [0, 0, 2]
        records.append(dict(seed=seed, days=days, event=e, counts=counts))
    x, mask = panel(records[::-1])
    s, raw, pos = summarize(iou(x), mask)
    np.testing.assert_allclose(effect(s)[:4, 3], np.array([-50, -50, 0, 0]) / 35, atol=1e-12)
    np.testing.assert_allclose(effect(pos)[:4, 1], np.array([50, 0, 50, 100]) / 6, atol=1e-12)
    np.testing.assert_allclose(effect(raw)[0, 2], -100 / 7)
    report = render(records)
    assert "18/72" in report and "36/882" in report and "+1.6667" in report
    malformed = []
    bad = deepcopy(records)
    bad[0]["counts"]["center"][0] = [0, 1, 2]
    malformed.append(bad)
    bad = deepcopy(records)
    bad[0]["counts"]["active"][4] = [1, 2, 3]
    malformed.append(bad)
    for invalid in [records[:-1], [records[0], *records[:-1]], *malformed]:
        try:
            panel(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid data were accepted")
    print("Verified fixed-state synthetic factorials, missing growth, count drift and input rejection.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        text = render(json.loads((ROOT / "fixed_state_cpu.json").read_text(encoding="utf-8-sig")))
        (ROOT / "FIXED_STATE.md").write_bytes(text.encode("utf8"))
