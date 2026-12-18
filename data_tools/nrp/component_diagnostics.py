"""Sensitivity to the unit of averaging for the V25 and V26 grouped studies.

component_table consumes only the caller's verified out-of-fold count arrays.
The direct entry point is an in-memory synthetic check.
"""
from collections import Counter
import json

import numpy as np


PAIRS = {
    25: (("message", "point"),),
    26: (("joint", "node"), ("joint", "uniform"), ("fire", "node"),
         ("joint", "fire"), ("joint", "message")),
}
KEYS = ("composite", "af", "ba", "ffpm")
LABELS = ("综合", "AF", "BA", "FFPM")


def _indices(p, ids):
    folds, components = p["folds"], p["components"]
    if len(folds) != 5 or any(len(row) != 8 for row in folds):
        raise ValueError("Expected five folds with eight training-pool events each")
    ordered = [e for row in folds for e in row]
    if (ordered != list(ids) or len(set(ordered)) != 40
            or not all(isinstance(e, str) for e in ordered)):
        raise ValueError("Event order or uniqueness does not match the grouped plan")
    if (len(components) != 24 or any(not 1 <= len(c) <= 6 for c in components)
            or Counter(e for c in components for e in c) != Counter(ordered)):
        raise ValueError("Components must partition all forty events exactly once")
    index = {e: i for i, e in enumerate(ordered)}
    blocks = [np.array([index[e] for e in c], dtype=int) for c in components]
    if any(len(set(block // 8)) != 1 for block in blocks):
        raise ValueError("A component has members in more than one fold")
    return blocks


def _metrics(data, arms, blocks):
    """Average IoU after computing it at the event, length, seed and channel level."""
    if set(data) != set(arms):
        raise ValueError("Unexpected models for this grouped study")
    truth = None
    events, groups = {}, {}
    for arm in arms:
        x = np.asarray(data[arm])
        if x.shape != (6, 3, 40, 7, 3) or x.dtype.kind not in "iu" or (x < 0).any():
            raise ValueError(f"Invalid TP, FP, FN array for {arm}")
        x = x.astype(np.int64, copy=False)
        support = x[..., 0] + x[..., 2]
        if truth is None:
            truth = support[0, 0].copy()
        if not (support == truth).all():
            raise ValueError(f"Truth support mismatch in {arm}")
        union = x.sum(-1)
        y = 100. * np.divide(x[..., 0], union, out=np.ones_like(union, dtype=float),
                             where=union > 0)
        af, ba, ff = y[..., 0], y[..., 1], y[..., 2:].mean(-1)
        per_fire = np.stack(((af + ba + ff) / 3, af, ba, ff), -1).mean((0, 1))
        per_group = np.stack([per_fire[idx].mean(0) for idx in blocks])
        np.testing.assert_allclose(np.average(per_group, axis=0, weights=list(map(len, blocks))),
                                   per_fire.mean(0), rtol=0, atol=1e-10)
        events[arm], groups[arm] = per_fire, per_group
    return events, groups


def _pack(a):
    return dict(zip(KEYS, map(float, a)))


def _table(lines, headings, rows):
    lines.append("| " + " | ".join(headings) + " |")
    lines.append("| " + " | ".join(["---"] * len(headings)) + " |")
    for row in rows:
        if len(row) != len(headings):
            raise ValueError("Inconsistent table width")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def _fmt(values, signed=True):
    return [format(0. if abs(x) < 5.e-5 else x, "+.4f" if signed else ".4f") for x in values]


def _interval(x):
    return "[" + ", ".join(_fmt((min(x), max(x)))) + "]"


def component_table(p, ids, data):
    """Return a Markdown section and a JSON-safe dictionary, without writing files."""
    pairs = PAIRS[p["version"]]
    arms = list(dict.fromkeys(k for pair in pairs for k in pair))
    blocks = _indices(p, ids)
    event, group = _metrics(data, arms, blocks)
    sizes = np.array(list(map(len, blocks)))
    single, linked = sizes == 1, sizes > 1
    rows = [dict(component=i + 1, fold=int(idx[0] // 8), events=[ids[j] for j in idx])
            for i, idx in enumerate(blocks)]
    summary = dict(version=p["version"], units="IoU in percent, paired changes in percentage points",
                   components=rows, arms={}, effects={})
    lines = ["## 按连通分量复核图结构的效果", "",
             "这里按[位置与地形筛查](../wildfire_night_20261215/SPATIAL_LINKS.md)形成的连通分量重新加权。已核对 40 个训练池事件各出现一次，"
             "24 个分量均未跨折。分量编号按计划顺序从 1 开始，折号从 0 开始。"
             "每场火先对 6 种历史长度和 3 个种子的 IoU 取平均，空并集计 1。"
             "分量内各火场等权，再对所有分量等权。综合分对 AF、BA 和五日平均 FFPM 各赋三分之一权重。", "",
             "下表列出各模型 IoU（%）。火场等权时每场占 1/40，分量等权时每个分量占 1/24。", ""]
    model_rows = []
    for arm in arms:
        g, e = group[arm].mean(0), event[arm].mean(0)
        summary["arms"][arm] = dict(component_equal=_pack(g), event_equal=_pack(e))
        model_rows.append([arm, *_fmt(g, False), _fmt([e[0]], False)[0]])
    _table(lines, ["模型", "分量等权综合", "AF", "BA", "FFPM", "火场等权综合"], model_rows)
    lines.extend(["下列差值的单位为百分点，第一行为预定主比较。胜、平、负按分量内综合差的符号统计，"
                  "逐次剔除一个完整分量后，用剩余分量重新求平均。保留原有检查点，范围仅反映敏感性。", ""])
    effects, strata, columns = [], [], []
    for left, right in pairs:
        name = f"{left} − {right}"
        dx = group[left] - group[right]
        de = event[left] - event[right]
        avg, full = dx.mean(0), de.mean(0)
        loo = (dx.sum(0) - dx) / (len(dx) - 1)
        pooled_loo = (de.sum(0) - sizes[:, None] * dx) / (len(de) - sizes[:, None])
        wins = int((dx[:, 0] > 1e-10).sum())
        losses = int((dx[:, 0] < -1e-10).sum())
        ties = len(dx) - wins - losses
        entry = dict(component_equal=_pack(avg), event_equal=_pack(full),
                     wins=wins, ties=ties, losses=losses,
                     leave_component_out={k: [float(x.min()), float(x.max())]
                                          for k, x in zip(KEYS, loo.T)},
                     event_equal_leave_component_out={k: [float(x.min()), float(x.max())]
                                                      for k, x in zip(KEYS, pooled_loo.T)},
                     by_component=[_pack(a) for a in dx], strata={})
        summary["effects"][f"{left} - {right}"] = entry
        effects.append([name, *_fmt(avg), *_fmt([full[0]]), f"{wins}/{ties}/{losses}",
                        _interval(loo[:, 0])])
        for key, label, mask in (("singleton", "单火场", single), ("linked", "多火场", linked)):
            result = dx[mask].mean(0)
            entry["strata"][key] = dict(n_components=int(mask.sum()), n_events=int(sizes[mask].sum()),
                                        component_equal=_pack(result),
                                        event_equal=_pack(np.average(dx[mask], axis=0, weights=sizes[mask])))
            strata.append([name, label, *_fmt(result)])
        columns.append(dx[:, 0])
    _table(lines, ["模型差", "分量等权综合", "AF", "BA", "FFPM", "火场等权综合", "胜/平/负",
                   "去一个分量的综合差"], effects)
    lines.extend([f"单火场分量共 {int(single.sum())} 个，多火场分量共 {int(linked.sum())} 个，"
                  f"后者含 {int(sizes[linked].sum())} 场火。分组只按同一分量内是否还有其他训练池火场划分。"
                  "跨事件联系可能经过其他事件间接建立。单火场分量仍可能与原选模事件有关联。"
                  "以下为各类分量内按分量等权的差值，仅供描述。", ""])
    _table(lines, ["模型差", "分量类型", *LABELS], strata)
    lines.extend(["每个分量的综合差如下。", ""])
    _table(lines, ["分量", "折", "训练池火场", *[f"{l} − {r}" for l, r in pairs]],
           [[row["component"], row["fold"], "、".join(row["events"]), *_fmt(v)]
            for row, v in zip(rows, np.stack(columns, axis=1))])
    lines.extend(["筛查只能识别满足匹配规则的重合。各折拟合集仍有共同事件，"
                  "分量等权结果及剔除范围无法证明空间独立性，也不能作为独立样本置信区间。", ""])
    return "\n".join(lines), summary


def _self_test():
    from copy import deepcopy
    ids = [f"{i:08d}" for i in range(40)]
    folds = [ids[i:i+8] for i in range(0, 40, 8)]
    components = []
    for fold, sizes in zip(folds, [[2, 2, 1, 1, 1, 1]] * 2 + [[6, 1, 1], [4, 1, 1, 1, 1], [3, 2, 2, 1]]):
        j = 0
        for n in sizes:
            components.append(fold[j:j+n])
            j += n
    for v, pairs in PAIRS.items():
        p = dict(version=v, components=components, folds=folds)
        counts = np.zeros((6, 3, 40, 7, 3), dtype=np.int64)
        counts[..., 0, 2] = 1
        counts[..., 1, 0] = 1
        data = {k: counts.copy() for pair in pairs for k in pair}
        a, b = pairs[0]
        data[a][:, :, :2, 0, :] = [1, 0, 0]
        data[a][:, :, 4, 1, :] = [0, 0, 1]
        data[a][:, :, 24:28, 6, 1] = 1
        text, result = component_table(p, ids, data)
        json.dumps(result, allow_nan=False)
        assert "分量" in text and len(result["effects"]) == len(pairs)
        diff = result["effects"][f"{a} - {b}"]
        assert (diff["wins"], diff["ties"], diff["losses"]) == (1, 21, 2)
        np.testing.assert_allclose(diff["component_equal"]["composite"], -20 / 24 / 3)
        np.testing.assert_allclose(diff["event_equal"]["composite"], (200-100-80) / 40 / 3)
        np.testing.assert_allclose(diff["leave_component_out"]["composite"],
                                   [(-20-100) / 23 / 3, (-20+100) / 23 / 3])
        bad = deepcopy(p)
        bad["components"][0][0], bad["components"][6][0] = ids[8], ids[0]
        duplicate = deepcopy(p)
        duplicate["components"][0][1] = ids[0]
        for plan, ordered in [(bad, ids), (duplicate, ids), (p, ids[::-1])]:
            try:
                component_table(plan, ordered, data)
            except ValueError:
                continue
            raise AssertionError("Accepted invalid grouped assignment")
        data[a][0, 0, 0, 0, 2] += 1
        try:
            component_table(p, ids, data)
        except ValueError:
            continue
        raise AssertionError("Accepted changed truth")
    print("V25 and V26 synthetic component checks passed.")


if __name__ == "__main__":
    _self_test()
