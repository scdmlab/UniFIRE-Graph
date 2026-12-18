"""V29 grouped 2x2 state ablation. render only uses the supplied count panels."""
import csv
import io
import json
from itertools import product

import numpy as np

import fold_report_overnight as f
from component_diagnostics import _indices
from report_v27 import EFFECTS, PRIMARY


ARMS = ("both", "center", "active", "burned")
LEADS = f.CHANNELS[2:]


def _check(p, ids, panels):
    blocks = _indices(p, ids)
    if (p["version"] != 29 or len(p["rows"]) != 45 or not p["reference"]
            or tuple(p["days"]) != f.DAYS or tuple(p["seeds"]) != f.SEEDS
            or set(panels) != {"oof", "val"}):
        raise ValueError("Unexpected grouped state design")
    truth = None
    for split in ("oof", "val"):
        if set(panels[split]) != set(ARMS):
            raise ValueError(f"Missing or extra {split} state arms")
        for arm in ARMS:
            x = panels[split][arm]
            if x.shape != (6, 3, 40, 7, 3) or x.dtype.kind not in "iu" or (x < 0).any():
                raise ValueError(f"Invalid {split} counts for {arm}")
            support = x[..., 0].astype(np.int64) + x[..., 2]
            if truth is None:
                truth = support[0, 0]
            expected = truth if split == "oof" else np.roll(truth, -8, axis=0)
            if not (support == expected).all():
                raise ValueError(f"Unpaired truth or wrong fold rotation in {split} {arm}")
    return blocks, truth > 0


def _contrast(weights, values):
    return sum(w * values[k] for k, w in weights.items())


def _summarize(z, pooled, pos, ids, blocks):
    # z contains per-fire scores or paired contrasts of scores, never raw counts.
    events = z.mean((0, 1))
    components = np.stack([events[idx].mean(0) for idx in blocks])
    folds = events.reshape(5, 8, -1).mean(1)
    positive = f.positive_only(events[:, [1, 2, 4, 5, 6, 7, 8]], pos)

    def by(keys, rows):
        return {str(k): f.pack(row) for k, row in zip(keys, rows)}

    return dict(macro=f.pack(events.mean(0)), pooled=f.pack(pooled),
                component_equal=f.pack(components.mean(0)),
                positive_iou=dict(zip(f.CHANNELS, positive.tolist())),
                positive_ffpm=float(positive[2:].mean()),
                by_seeds=by(f.SEEDS, z.mean((0, 2))), by_days=by(f.DAYS, z.mean((1, 2))),
                by_folds=by(range(5), folds), by_event=by(ids, events),
                by_component=by(range(len(blocks)), components))


def _stability(summary):
    result = {}
    for axis in ("seeds", "days", "event", "folds", "component"):
        x = np.array([v["ffpm"] for v in summary["by_" + axis].values()])
        leave_one = f.omit(x)
        result[axis] = dict(wins=int((x > 1e-10).sum()), ties=int((abs(x) <= 1e-10).sum()),
                            loo_range=[float(leave_one.min()), float(leave_one.max())])
    return result


def render(p, ids, panels):
    blocks, pos = _check(p, ids, panels)
    data = panels["oof"]
    scores = {k: f.scores(f.iou(data[k])) for k in ARMS}
    pooled = {k: f.scores(f.iou(data[k].sum((0, 1, 2)))) for k in ARMS}
    empty_fp = {k: np.where(pos[:, 2:], 0, data[k][..., 2:, 1]) for k in ARMS}
    groups = 18 * (~pos[:, 2:]).sum(0)
    hits = {k: (x > 0).sum((0, 1, 2)) for k, x in empty_fp.items()}
    pixels = {k: x.sum((0, 1, 2), dtype=np.int64) for k, x in empty_fp.items()}
    oof, effects, dev = {}, {}, {}
    decision = dict(id=p["id"], version=29, reference=p["reference"], records=45*12,
                    historical_records=15*12, folds=p["folds"], components=p["components"],
                    units="IoU percent. Paired effects in percentage points.",
                    primary=PRIMARY, primary_metric="ffpm", positive_events=pos.sum(0).tolist(),
                    oof=oof, effects=effects, development=dev, development_by_fold={})
    for k in ARMS:
        s = oof[k] = _summarize(scores[k], pooled[k], pos, ids, blocks)
        s.update(empty_hits=int(hits[k].sum()), empty_groups=int(groups.sum()),
                 empty_fp=int(pixels[k].sum()),
                 empty_by_day={d: dict(groups=int(g), hits=int(h), pixels=int(x))
                               for d, g, h, x in zip(LEADS, groups, hits[k], pixels[k])})
        val = f.scores(f.iou(panels["val"][k])).mean((0, 1)).reshape(5, 8, -1).mean(1)
        dev[k] = f.pack(val.mean(0))
        decision["development_by_fold"][k] = {str(i): f.pack(y) for i, y in enumerate(val)}
    for name, weights in EFFECTS.items():
        delta = _contrast(weights, scores)
        s = effects[name] = _summarize(delta, _contrast(weights, pooled), pos, ids, blocks)
        fp, alarms = _contrast(weights, pixels), _contrast(weights, hits)
        diffs = delta[..., 4:]
        has, empty = ((diffs * mask).mean() for mask in (pos[:, 2:], ~pos[:, 2:]))
        np.testing.assert_allclose([has + empty, empty],
                                   [s["macro"]["ffpm"], -100*alarms.sum()/diffs.size],
                                   rtol=0, atol=1e-10)
        s.update(weights=weights, stability=_stability(s), empty_fp_delta=float(fp.sum()),
                 empty_hits_delta=float(alarms.sum()), empty_fp_delta_by_day=fp.tolist(),
                 empty_hits_delta_by_day=alarms.tolist(),
                 growth_parts=dict(nonempty_contribution=float(has), empty_contribution=float(empty)))
    parts = f.growth_parts(data["both"], data["center"], pos)
    effects[PRIMARY]["growth_parts"] = parts
    lines = ["# V29　当前火情邻域信息对未来五天火线的影响", "",
             "按[状态干预方案](../wildfire_night_20261215/STATE_PROTOCOL.md)和"
             "[空间分组方案](../wildfire_night_20261215/GROUP_PROTOCOL.md)复核。"
             "主比较为 both 减 center 的折外五日平均 FFPM。IoU 用百分数，配对差用百分点。", "",
             "同一骨干与预测头接收当前 AF、BA 中心概率和两个附加通道。both 给出两张 9×9 邻域最大值图，"
             "active 仅给 AF 邻域，burned 仅给 BA 邻域，center 两者均关闭。关闭时重复中心值。"
             "三组各从头训练 5 折 × 3 种子 × 40 轮，共 45 次拟合、540 份记录。"
             "both 复用同折同种子的 V25 Message，共 15 次拟合、180 份记录。", "",
             "40 场按 26 对候选重合关系分为 24 个连通分量，整组分折。每轮 24 场拟合，"
             "下一折 8 场选模，本折 8 场评估。每场只在一折中接受折外评估。"
             "每组每折同一种子的六个时长和三个任务共用一个检查点。原七场验证不参与计分。", "",
             "[计划](plan.json) · [逐场指标](event_scores.csv) · [完整对比](decision.json)", "",
             "## 折外火场等权", "",
             "每场先合并该场所有窗口的计数，空并集 IoU 计 100%。五天增量 IoU 等权得到 FFPM，"
             "再与 AF 和 BA 等权得到综合分。火场、输入长度和种子各自等权。", ""]

    def metric_table(items, key, signed=False):
        fmt = f.signed if signed else f.plain
        f.table(lines, ["对照" if signed else "模型", *f.LABELS],
                [[k, *fmt(s[key].values())] for k, s in items.items()])

    metric_table(oof, "macro")
    lines.extend(["主效应在另一条邻域通道开关两种状态下等权平均。交互为 both + center − active − burned。"
                  "所有差值均在计算各模型 IoU 后做配对。", ""])
    metric_table(effects, "macro", True)
    lines.extend(["### 单列 10 天输入", ""])
    f.table(lines, ["10 天", *f.LABELS],
            [[k, *fmt(s["by_days"]["10"].values())]
             for src, fmt in ((oof, f.plain), ({PRIMARY: effects[PRIMARY]}, f.signed))
             for k, s in src.items()])
    lines.extend(["## 有增长的火场和空目标误报", "",
                  "各通道分别排除无正例火场，非空 FFPM 再等权平均 D1 至 D5。"
                  "空目标以火场、时长、种子及预测日为一组。有任何误报该组即计一次，误报像素次数另列。", ""])
    f.table(lines, ["通道", *f.CHANNELS], [["非空火场数", *pos.sum(0).tolist()]])
    f.table(lines, ["模型", *f.CHANNELS, "非空 FFPM", "误报组 / 空组", "误报像素次数"],
            [[k, *f.plain(s["positive_iou"].values()), *f.plain([s["positive_ffpm"]]),
              f"{s['empty_hits']}/{s['empty_groups']}", s["empty_fp"]] for k, s in oof.items()])
    f.table(lines, ["非空差", *f.CHANNELS, "非空 FFPM", "误报组差", "误报像素次数差"],
            [[k, *f.signed(s["positive_iou"].values()), *f.signed([s["positive_ffpm"]]),
              f"{s['empty_hits_delta']:+g}", f"{s['empty_fp_delta']:+g}"] for k, s in effects.items()])
    f.table(lines, ["误报组 / 空组（误报像素次数）", *LEADS],
            [[k, *[f"{h}/{n}（{x}）" for h, n, x in zip(hits[k], groups, pixels[k])]] for k in ARMS])
    lines.extend(["下表两项贡献都以全部 3,600 组为分母，相加得到原始 FFPM 差。"
                  f"both 相比 center 消除 {parts['false_alarm_groups_removed']} 组误报，"
                  f"新增 {parts['false_alarm_groups_introduced']} 组。", ""])
    f.table(lines, ["对照", "五日差", "有增长贡献", "空目标贡献"],
            [[k, *f.signed([s["macro"]["ffpm"], s["growth_parts"]["nonempty_contribution"],
                            s["growth_parts"]["empty_contribution"]])] for k, s in effects.items()])
    lines.extend(["## 按种子、时长和折拆分的 FFPM", ""])
    for name, keys, title in (("by_seeds", f.SEEDS, "种子"), ("by_days", f.DAYS, "输入天数"),
                              ("by_folds", range(5), "留出折")):
        f.table(lines, [title, *keys],
                [[k, *fmt(s[name][str(i)]["ffpm"] for i in keys)]
                 for src, fmt in ((oof, f.plain), (effects, f.signed)) for k, s in src.items()])
    lines.extend(["## 分量等权和像素合并", "",
                  "先在各分量内平均火场得分，再对 24 个分量等权平均。"
                  "像素合并则逐通道先加总所有火场、时长及种子的 TP、FP、FN，再算 IoU，较大火场权重更高。", ""])
    for key, title in (("component_equal", "连通分量等权"), ("pooled", "像素合并")):
        lines.extend(["### " + title, ""])
        metric_table(oof, key)
        metric_table(effects, key, True)
    lines.extend(["## FFPM 稳定性", "",
                  "各列给出正差数、平局数及逐一剔除后的均值范围。剔除分量时使用分量等权，其余均为火场等权。"
                  "仅重新计算均值，未重新拟合。", ""])

    def stability(x):
        a, b = x["loo_range"]
        return f"{x['wins']} / {x['ties']} [{a:+.4f}, {b:+.4f}]"

    f.table(lines, ["对照", "种子 3", "时长 6", "火场 40", "折 5", "分量 24"],
            [[k, *map(stability, s["stability"].values())] for k, s in effects.items()])
    component = {i: j for j, idx in enumerate(blocks) for i in idx}
    f.table(lines, ["折", "分量", "火场", *ARMS, *list(EFFECTS)[:4]],
            [[i//8, component[i], event, *f.plain(oof[k]["by_event"][event]["ffpm"] for k in ARMS),
              *f.signed(effects[k]["by_event"][event]["ffpm"] for k in list(EFFECTS)[:4])]
             for i, event in enumerate(ids)])
    lines.extend(["## 内层选模结果", "",
                  "只列用于选择检查点的下一折成绩。折号按对应留出折标记，不能与上面的折外成绩合并。", ""])
    f.table(lines, ["模型", *f.LABELS[:4], *[f"折 {i} FFPM" for i in range(5)]],
            [[k, *f.plain(list(dev[k].values())[:4]),
              *f.plain(row["ffpm"] for row in decision["development_by_fold"][k].values())] for k in ARMS])
    lines.extend(["## 解释范围", "",
                  "本对照只检验 9×9 最大值信息。重复中心值会降低有效输入自由度，"
                  "各组仍有 3×3 卷积、每日图和其余空间处理，不能据此推断整网加图的收益。"
                  "空目标少报不能单独证明增长预测更准。原 V8、V11 训练已见这 40 场，不能放入折外主表。"
                  "40 场参与过开发，种子经过筛选，训练折有重叠，也可能仍有未检出的地理重合。"
                  "结果仅用于内部复核，剔除范围不代表置信区间。", ""])
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["arm", "seed", "days", "fold", "event", *f.KEYS,
                     *[f"present_{c}" for c in f.CHANNELS]])
    for k, i, j, e in product(ARMS, range(6), range(3), range(40)):
        writer.writerow([k, f.SEEDS[j], f.DAYS[i], e//8, ids[e],
                         *scores[k][i, j, e], *pos[e].astype(int)])
    return decision, "\n".join(lines), buf.getvalue()
