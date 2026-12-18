"""Paired grouped evaluation of V6 Space vs Self. No files read or written."""
import argparse
import csv
import io
import json
from itertools import product

import numpy as np

import fold_report_overnight as f
from component_diagnostics import _indices
from report_group_state import _summarize


ARMS = ("self", "space")
PRIMARY = "space - self"
LEADS = f.CHANNELS[2:]


def _check(p, ids, panels):
    blocks = _indices(p, ids)
    expected = {(k, i, s, f"f{i}_{s}_{k}") for k, i, s in product(ARMS, range(5), f.SEEDS)}
    if (p["version"] != 31 or not p["id"] or tuple(p["arms"]) != ARMS
            or tuple(p["days"]) != f.DAYS or tuple(p["seeds"]) != f.SEEDS or p["epochs"] != 40
            or len(p["rows"]) != 30 or set(panels) != {"oof", "val"}
            or {(r["kind"], r["fold"], r["seed"], r["run_id"]) for r in p["rows"]} != expected):
        raise ValueError("Unexpected V31 grouped design")
    support = None
    arrays = {}
    for split in ("oof", "val"):
        if set(panels[split]) != set(ARMS):
            raise ValueError(f"Missing or duplicate arm in {split}")
        arrays[split] = {}
        for k in ARMS:
            x = np.asarray(panels[split][k])
            if (x.shape != (6, 3, 40, 7, 3) or x.dtype.kind not in "iu"
                    or x.min() < 0 or x.max() > 419*256*256):
                raise ValueError(f"Invalid TP, FP or FN in {split} {k}")
            x = arrays[split][k] = x.astype(np.int64, copy=False)
            truth = x[..., 0] + x[..., 2]
            if support is None:
                support = truth[0, 0]
            # Validation for OOF fold i uses the fires in fold (i+1) mod 5.
            target = support if split == "oof" else np.roll(support, -8, axis=0)
            if not (truth == target).all():
                raise ValueError(f"Support or selection fold rotation mismatch in {split} {k}")
    return blocks, support > 0, arrays


def _stability(summary, sizes):
    results = {}
    for axis in ("seeds", "days", "event", "folds", "component"):
        z = np.array([[r[k] for k in f.KEYS] for r in summary["by_"+axis].values()])
        loo = (z.sum(0)-z)/(len(z)-1)
        out = {}
        for k, a, b in zip(f.KEYS, z.T, loo.T):
            out[k] = dict(wins=int((a > 1e-10).sum()), ties=int((abs(a) <= 1e-10).sum()),
                          losses=int((a < -1e-10).sum()), loo_range=[float(b.min()), float(b.max())],
                          leave_one_out=b.tolist())
        results[axis] = out
        if axis == "component":
            # Distinguish an equally weighted group mean from an equally
            # weighted fire mean after removing an entire, unequal-size group.
            w = sizes[:, None]
            remaining = ((z*w).sum(0)-z*w)/(w.sum()-w)
            np.testing.assert_allclose((z*w).sum(0)/w.sum(), list(summary["macro"].values()),
                                       rtol=0, atol=1e-10)
            for k, b in zip(f.KEYS, remaining.T):
                out[k]["event_equal_loo_range"] = [float(b.min()), float(b.max())]
                out[k]["event_equal_leave_one_out"] = b.tolist()
    return results


def _growth(data, pos, oof):
    mask = pos[:, 2:]
    groups = (~mask).sum(0)*18
    fp = {k: np.where(mask, 0, data[k][..., 2:, 1]) for k in ARMS}
    for k, x in fp.items():
        hits = (x > 0).sum((0, 1, 2))
        pixels = x.sum((0, 1, 2))
        oof[k].update(empty_groups=int(groups.sum()), empty_hits=int(hits.sum()),
                      empty_fp=int(pixels.sum()),
                      empty_by_day={d: dict(groups=int(g), hits=int(h), pixels=int(n))
                                    for d, g, h, n in zip(LEADS, groups, hits, pixels)})
    parts = f.growth_parts(data["space"], data["self"], pos)
    y = (f.iou(data["space"])-f.iou(data["self"]))[..., 2:]
    added = ((fp["self"] == 0) & (fp["space"] > 0)).sum((0, 1, 2))
    cleared = ((fp["self"] > 0) & (fp["space"] == 0)).sum((0, 1, 2))
    nz = (y*mask).mean((0, 1, 2))
    empty = (y*~mask).mean((0, 1, 2))
    np.testing.assert_allclose(nz+empty, y.mean((0, 1, 2)), rtol=0, atol=1e-10)
    np.testing.assert_allclose(empty, 100*(cleared-added)/720, rtol=0, atol=1e-10)
    parts["by_day"] = {d: dict(nonempty_contribution=float(n), empty_contribution=float(e),
                               false_alarm_groups_removed=int(r), false_alarm_groups_introduced=int(a))
                       for d, n, e, r, a in zip(LEADS, nz, empty, cleared, added)}
    return parts


def render(p, ids, panels):
    """Build the V31 report solely from the two supplied, already matched panels."""
    blocks, pos, arrays = _check(p, ids, panels)
    data = arrays["oof"]
    scores = {k: f.scores(f.iou(x)) for k, x in data.items()}
    pooled = {k: f.scores(f.iou(x.sum((0, 1, 2)))) for k, x in data.items()}
    oof = {k: _summarize(scores[k], pooled[k], pos, ids, blocks) for k in ARMS}
    delta = scores["space"]-scores["self"]
    effect = _summarize(delta, pooled["space"]-pooled["self"], pos, ids, blocks)
    parts = _growth(data, pos, oof)
    st = _stability(effect, np.array(list(map(len, blocks))))
    effect.update(growth_parts=parts, stability=st,
                  empty_fp_delta=oof["space"]["empty_fp"]-oof["self"]["empty_fp"],
                  empty_hits_delta=oof["space"]["empty_hits"]-oof["self"]["empty_hits"],
                  fire_wins=st["event"]["composite"]["wins"], fire_ties=st["event"]["composite"]["ties"],
                  loo_event=st["event"]["composite"]["loo_range"], loo_fold=st["folds"]["composite"]["loo_range"])
    dev, dev_folds = {}, {}
    for k in ARMS:
        inner = f.scores(f.iou(arrays["val"][k])).mean((0, 1)).reshape(5, 8, -1).mean(1)
        dev[k] = f.pack(inner.mean(0))
        dev_folds[k] = {str(i): f.pack(z) for i, z in enumerate(inner)}
    decision = dict(id=p["id"], version=31, records=360, folds=p["folds"], components=p["components"],
                    units="IoU percent. Paired effects in percentage points.",
                    primary=PRIMARY, primary_metric="composite", positive_events=pos.sum(0).tolist(),
                    oof=oof, effects={PRIMARY: effect}, development=dev, development_by_fold=dev_folds)
    lines = ["# V31　按空间关联分组复核 V6 Space 和 Self", "",
             f"预设的 40 场折外综合 IoU 差为 **{effect['macro']['composite']:+.4f} 个百分点**。"
             "全文差值均按 Space 减 Self 计算，模型得分为 IoU 百分数。", "",
             "[预定方案](../wildfire_night_20261215/GROUP_SPACE_PROTOCOL.md) · "
             "[计划](plan.json) · [逐场指标](event_scores.csv) · [配对结果](decision.json)", "",
             "两个模型保留相同的投影层、卷积和当前状态通道。Space 改变局部热信号、烧毁区边界和地形相关的特征聚合，"
             "并传递当前 AF 与 BA 的 9×9 邻域最大值。Self 在对应通道重复中心值。"
             "这一比较同时切换多种空间运算，无法将差异归因于其中单一操作。", "",
             "按 26 对候选联系构建 24 个空间分量，同一分量的火场同折。每次用 24 场拟合，下一折 8 场选模，"
             "本折 8 场评估。五折各自重新训练两组，每组三种子、每次 40 轮，共 30 个检查点。"
             "每个检查点覆盖六个时长和所有任务。180 份折外记录与 180 份选模记录分开统计。", "",
             "## 折外火场等权", "",
             "在各火场内合并截止日计数后求 IoU，空并集计 100%。FFPM 为五个预测日新增区域 IoU 的平均值。"
             "综合分对 AF、BA 和 FFPM 各取三分之一，分别对火场、时长和种子等权。", ""]

    def compare(key):
        f.table(lines, ["模型或差值", *f.LABELS],
                [[k.title(), *f.plain(oof[k][key].values())] for k in ARMS] +
                [["Space − Self", *f.signed(effect[key].values())]])

    compare("macro")
    lines += ["## 分通道正例与空目标误报", "",
              "分别排除每一通道真值为空的火场，非空 FFPM 再对五个预测日等权。"
              "空目标的误报按火场、种子、时长及预测日分组。有任意误报像素即计为一个误报组。"
              "像素次数和组数包含重复观测。", ""]
    f.table(lines, ["通道", *f.CHANNELS], [["有正例的火场数", *pos.sum(0).tolist()]])
    f.table(lines, ["模型或差值", *f.CHANNELS, "非空 FFPM", "误报组 / 空组", "误报像素次数"],
            [[k.title(), *f.plain([*s["positive_iou"].values(), s["positive_ffpm"]]),
              f"{s['empty_hits']}/{s['empty_groups']}", s["empty_fp"]] for k, s in oof.items()] +
            [["Space − Self", *f.signed([*effect["positive_iou"].values(), effect["positive_ffpm"]]),
              f"{effect['empty_hits_delta']:+d}", f"{effect['empty_fp_delta']:+d}"]])
    f.table(lines, ["误报组 / 空组（误报像素次数）", *LEADS],
            [[k.title(), *[f"{r['hits']}/{r['groups']}（{r['pixels']}）" for r in s["empty_by_day"].values()]]
             for k, s in oof.items()])
    lines += ["下表的两项贡献均除以全部组数，每日 720 组，五日合计 3,600 组。两项之和为原口径差值。"
              "只看有新增的火场，按日等权的精确率和召回率分别变化 "
              f"{parts['positive_precision']:+.4f} 和 {parts['positive_recall']:+.4f} 个百分点。"
              "没有预测时精确率按零计。", ""]
    f.table(lines, ["预测日", "原口径差", "有新增贡献", "空目标贡献", "消除误报组", "新增误报组"],
            [[d, *f.signed([effect["macro"][d.lower()], z["nonempty_contribution"], z["empty_contribution"]]),
              z["false_alarm_groups_removed"], z["false_alarm_groups_introduced"]]
             for d, z in [*parts["by_day"].items(), ("FFPM", parts)]])
    lines += ["## 各种子、时长与折的配对差", ""]
    for key, title in (("seeds", "种子"), ("days", "输入天数"), ("folds", "折")):
        axis = "by_"+key
        f.table(lines, [title, "Self 综合", "Space 综合", *["差 "+v for v in f.LABELS]],
                [[x, *f.plain([oof[k][axis][x]["composite"] for k in ARMS]), *f.signed(r.values())]
                 for x, r in effect[axis].items()])
    lines += ["## 空间分量等权", "",
              "每个分量内取平均，再对 24 个分量等权。在主表中，较大的分量因火场多而权重更高。", ""]
    compare("component_equal")
    lines += ["## 像素合并", "", "逐通道先合并全部火场、时长和种子的 TP、FP、FN 后计算 IoU，"
              "大火场通常影响更大。", ""]
    compare("pooled")
    lines += ["## 对单个火场、整折和整分量的敏感性", "",
              "每格为胜/平/负数量与逐一剔除后的均值范围。分量一行采用分量等权，其他行采用火场等权。"
              "剔除时只重新统计已有预测，无重新训练。", ""]

    def cell(r):
        a, b = r["loo_range"]
        return f"{r['wins']}/{r['ties']}/{r['losses']} [{a:+.4f}, {b:+.4f}]"

    f.table(lines, ["剔除单位", *f.LABELS[:4]],
            [[name, *[cell(st[axis][key]) for key in f.KEYS[:4]]]
             for name, axis in (("火场", "event"), ("折", "folds"), ("分量", "component"),
                                ("种子", "seeds"), ("输入天数", "days"))])
    a, b = st["component"]["composite"]["event_equal_loo_range"]
    lines += [f"若剔除完整分量后按剩余火场等权，综合差范围为 [{a:+.4f}, {b:+.4f}]。"
              "以下折号与分量号从 0 开始。", ""]
    f.table(lines, ["分量", "折", "事件数", *f.LABELS[:4], "剔除后综合差（分量等权）"],
            [[i, int(idx[0]//8), len(idx), *f.signed(effect["by_component"][str(i)][k] for k in f.KEYS[:4]),
              f"{st['component']['composite']['leave_one_out'][i]:+.4f}"] for i, idx in enumerate(blocks)])
    component = {int(i): j for j, idx in enumerate(blocks) for i in idx}
    lines += ["## 逐场差值", ""]
    f.table(lines, ["折", "分量", "火场", *f.LABELS[:4], "剔除后综合差"],
            [[i//8, component[i], e, *f.signed(effect["by_event"][e][k] for k in f.KEYS[:4]),
              f"{st['event']['composite']['leave_one_out'][i]:+.4f}"] for i, e in enumerate(ids)])
    lines += ["## 仅供检查的内层选模表现", "",
              "这里的折号指对应的留出折，选模实际使用循环中的下一折。该表与前文的折外数据分别统计。", ""]
    f.table(lines, ["模型", *f.LABELS[:4], *[f"折 {i} 综合" for i in range(5)]],
            [[k.title(), *f.plain(dev[k][t] for t in f.KEYS[:4]),
              *f.plain(z["composite"] for z in dev_folds[k].values())] for k in ARMS])
    lines += ["原七场未参与这次选模和计分。原完整训练的 V8 和 V11 已经见过这 40 场，"
              "不能列入折外对照。各折训练集有重合，训练池曾参与开发，三个种子曾筛选，"
              "空间关联筛查也可能遗漏重合。结果仅供内部复核，逐项剔除范围不能解释为置信区间。", ""]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["arm", "seed", "days", "fold", "event", *f.KEYS, *["present_"+k for k in f.CHANNELS]])
    for k, i, j, e in product(ARMS, range(6), range(3), range(40)):
        writer.writerow([k, f.SEEDS[j], f.DAYS[i], e//8, ids[e], *scores[k][i, j, e], *pos[e].astype(int)])
    json.dumps(decision, allow_nan=False)
    return decision, "\n".join(lines), buf.getvalue()


def self_test():
    from copy import deepcopy
    ids = [f"{n:08d}" for n in range(40)]
    folds = [ids[i:i+8] for i in range(0, 40, 8)]
    blocks = []
    for fold, lengths in zip(folds, [[2, 2, 1, 1, 1, 1]]*2 + [[6, 1, 1], [4, 1, 1, 1, 1], [3, 2, 2, 1]]):
        j = 0
        for n in lengths:
            blocks.append(fold[j:j+n])
            j += n
    p = dict(version=31, id="synthetic", days=f.DAYS, seeds=f.SEEDS, folds=folds, components=blocks,
             epochs=40, arms=list(ARMS), rows=[dict(kind=k, fold=i, seed=s, run_id=f"f{i}_{s}_{k}")
                                             for k, i, s in product(ARMS, range(5), f.SEEDS)])
    x = np.zeros((6, 3, 40, 7, 3), np.int64)
    x[..., 2] = 1
    x[..., 0, 2] = np.arange(1, 41)
    x[:, :, 5, -1, 2] = 0
    x[0, 0, 5, -1, 1] = 4
    y = x.copy()
    y[:, :, :2, 1] = [1, 0, 0]
    y[:, :, 0, -1] = [1, 0, 0]
    y[0, 0, 5, -1, 1] = 0
    y[1, 1, 5, -1, 1] = 6
    y[1, 2, 5, -1, 1] = 8
    val = np.roll(x, -8, axis=2)
    val[..., 0], val[..., 2] = val[..., 2].copy(), 0
    val[..., 1] = 0
    panels = dict(oof=dict(self=x, space=y), val=dict(self=val, space=val.copy()))
    d, text, events = render(p, ids, panels)
    z = d["effects"][d["primary"]]
    assert d["records"] == 360 and d["development"]["self"]["composite"] == 100
    assert len(list(csv.DictReader(io.StringIO(events)))) == 1440 and "火场" in text
    assert z["empty_fp_delta"] == 10 and z["empty_hits_delta"] == 1
    assert z["growth_parts"]["false_alarm_groups_removed"] == 1
    assert z["growth_parts"]["false_alarm_groups_introduced"] == 2
    np.testing.assert_allclose(z["positive_ffpm"], 100/39/5)
    np.testing.assert_allclose(z["growth_parts"]["empty_contribution"], -100/3600)
    np.testing.assert_allclose(z["macro"]["composite"], (200/40+100*17/3600)/3)
    np.testing.assert_allclose(z["component_equal"]["ba"], 100/24)
    np.testing.assert_allclose(z["pooled"]["d5"], 100*18/(39*18+14))
    np.testing.assert_allclose(z["by_days"]["10"]["ffpm"], 100*4/600)
    np.testing.assert_allclose(z["by_seeds"]["45"]["ffpm"], 100*5/1200)
    assert z["fire_wins"] == 2 and z["fire_ties"] == 37
    assert z["stability"]["component"]["ba"]["loo_range"] == [0., 100/23]
    np.testing.assert_allclose(z["stability"]["component"]["ba"]["event_equal_loo_range"], [0., 200/34])
    np.testing.assert_allclose(z["loo_fold"], [0., (200/32+100*17/(32*18*5))/3])
    for bad in range(6):
        q, h = deepcopy(p), deepcopy(panels)
        if bad == 0:
            h["val"] = {k: np.roll(t, 8, axis=2) for k, t in h["val"].items()}
        elif bad == 1:
            h["oof"]["space"][1, 2, 3, 4, 2] += 1
        elif bad == 2:
            h["oof"]["self"] = h["oof"]["self"].astype(float)
        elif bad == 3:
            q["components"][0][0], q["components"][6][0] = ids[8], ids[0]
        elif bad == 4:
            q["rows"][0] = q["rows"][1].copy()
        else:
            h["val"]["space"][0, 0, 0, 0, 1] = -1
        try:
            render(q, ids, h)
        except ValueError:
            continue
        raise AssertionError(f"Accepted malformed mock case {bad}")
    print("V31 synthetic checks passed, including rotation, paired support, empty alarms, "
          "weighted components, omissions, 1440 CSV rows and 6 invalid cases.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true", required=True)
    cli.parse_args()
    self_test()
