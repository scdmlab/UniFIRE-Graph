"""V34 internal grouped check of the V30 source-prior contrast. In-memory only."""
import argparse
import csv
import io
import json
from itertools import product

import numpy as np

import fold_report_overnight as f
from component_diagnostics import _indices
from report_group_space import _stability
from report_group_state import _summarize


ARMS = ("uniform", "source")
PRIMARY = "source - uniform"
LEADS = f.CHANNELS[2:]


def _check(p, ids, panels):
    blocks = _indices(p, ids)
    expected = {(k, i, s, f"f{i}_{s}_{k}") for k, i, s in product(ARMS, range(5), f.SEEDS)}
    if (p["version"] != 34 or not p["id"] or tuple(p["arms"]) != ARMS
            or tuple(p["days"]) != f.DAYS or tuple(p["seeds"]) != f.SEEDS or p["epochs"] != 40
            or p["params"] != 330491 or p["trainable"] != 330491 or "initial" in p
            or len(p["rows"]) != 30 or set(panels) != {"oof", "val"}
            or {(r["kind"], r["fold"], r["seed"], r["run_id"]) for r in p["rows"]} != expected):
        raise ValueError("Unexpected V34 grouped design")
    support, arrays = None, {}
    for split in ("oof", "val"):
        if set(panels[split]) != set(ARMS):
            raise ValueError(f"Missing or extra arm in {split}")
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
            target = support if split == "oof" else np.roll(support, -8, axis=0)
            if not (truth == target).all() or (x.sum(-1) > 419*256*256).any():
                raise ValueError(f"Support or selection fold rotation mismatch in {split} {k}")
    return blocks, support > 0, arrays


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
    parts = f.growth_parts(data["source"], data["uniform"], pos)
    added = ((fp["uniform"] == 0) & (fp["source"] > 0)).sum((0, 1, 2))
    cleared = ((fp["uniform"] > 0) & (fp["source"] == 0)).sum((0, 1, 2))
    delta = (f.iou(data["source"])-f.iou(data["uniform"]))[..., 2:]
    nz = (delta*mask).mean((0, 1, 2))
    empty = (delta*~mask).mean((0, 1, 2))
    np.testing.assert_allclose(nz+empty, delta.mean((0, 1, 2)), rtol=0, atol=1e-10)
    np.testing.assert_allclose(empty, 100*(cleared-added)/720, rtol=0, atol=1e-10)
    parts["by_day"] = {day: dict(nonempty_contribution=float(n), empty_contribution=float(e),
                                  false_alarm_groups_removed=int(r), false_alarm_groups_introduced=int(a))
                       for day, n, e, r, a in zip(LEADS, nz, empty, cleared, added)}
    return parts


def _positive(summary, raw, mask, blocks, ids, axes):
    """Daily denominators must track the retained events in every analysis."""
    lead = raw[..., 4:]  # history, seed, fire, D1..D5, already in percentage units
    daily = f.positive_only(lead, mask)
    by_fire = lead.mean((0, 1))
    np.testing.assert_allclose(daily.mean(), summary["positive_ffpm"], atol=1e-10, rtol=0)
    summary["positive_d2_5"] = float(daily[..., 1:].mean())
    summary["d2_5"] = float(lead[..., 1:].mean())

    def per_day(idx):
        numerator = (by_fire[idx]*mask[idx]).sum(0)
        denom = mask[idx].sum(0)
        return np.divide(numerator, denom, out=np.zeros(5), where=denom > 0), denom > 0

    def local(idx):
        values, present = per_day(idx)
        return float(values[present].mean()) if present.any() else None

    grouped, present = map(np.stack, zip(*(per_day(b) for b in blocks)))
    summary["positive_component_equal"] = float(f.positive_only(grouped, present).mean())
    days, seeds = daily.mean((1, 2)), daily.mean((0, 2))
    summary["positive_by_days"] = dict(zip(map(str, f.DAYS), days.tolist()))
    summary["positive_by_seeds"] = dict(zip(map(str, f.SEEDS), seeds.tolist()))
    for key, indices in axes.items():
        summary["positive_by_"+key] = {name: local(idx) for name, idx in indices.items()}
    # An additive contribution to the overall difference, allowing unequal
    # support at different leads. An event with no growth contributes zero.
    share = (by_fire*mask/mask.sum(0)).mean(1)
    summary["positive_event_contribution"] = dict(zip(ids, share.tolist()))
    np.testing.assert_allclose(share.sum(), summary["positive_ffpm"], atol=1e-10, rtol=0)


def _sensitivity(effect, delta, mask, axes):
    y = delta[..., 4:].mean((0, 1))
    for axis in ("seeds", "days", "folds", "event", "component"):
        values = list(effect["positive_by_"+axis].values())
        valid = np.array([z for z in values if z is not None])
        if axis in axes:
            loo = []
            for idx in axes[axis].values():
                keep = np.ones(40, bool)
                keep[idx] = False
                loo.append(float(f.positive_only(y[keep], mask[keep]).mean()))
        else:
            loo = f.omit(valid).tolist()
        effect["stability"][axis]["positive_ffpm"] = dict(
            wins=int((valid > 1e-10).sum()), ties=int((abs(valid) <= 1e-10).sum()),
            losses=int((valid < -1e-10).sum()), undefined=len(values)-len(valid),
            loo_range=[min(loo), max(loo)], leave_one_out=loo)
    effect["loo_event"] = effect["stability"]["event"]["positive_ffpm"]["loo_range"]
    effect["loo_fold"] = effect["stability"]["folds"]["positive_ffpm"]["loo_range"]


def render(p, ids, panels):
    blocks, pos, arrays = _check(p, ids, panels)
    mask, data = pos[:, 2:], arrays["oof"]
    axes = dict(event={e: np.array([i]) for i, e in enumerate(ids)},
                folds={str(i): np.arange(i*8, i*8+8) for i in range(5)},
                component={str(i): b for i, b in enumerate(blocks)})
    scores = {k: f.scores(f.iou(x)) for k, x in data.items()}
    pooled = {k: f.scores(f.iou(x.sum((0, 1, 2)))) for k, x in data.items()}
    oof, dev, dev_folds, dev_positive = {}, {}, {}, {}
    for k in ARMS:
        s = oof[k] = _summarize(scores[k], pooled[k], pos, ids, blocks)
        _positive(s, scores[k], mask, blocks, ids, axes)
        counts = (data[k][..., 2:, :]*mask[..., None]).sum((0, 1, 2))
        s["positive_pooled"] = float(f.iou(counts).mean())
        val = f.iou(arrays["val"][k])
        inner = f.scores(val).mean((0, 1)).reshape(5, 8, -1).mean(1)
        dev[k] = f.pack(inner.mean(0))
        dev_folds[k] = {str(i): f.pack(row) for i, row in enumerate(inner)}
        dev_positive[k] = float(f.positive_only(val[..., 2:], np.roll(mask, -8, axis=0)).mean())
    delta = scores["source"] - scores["uniform"]
    effect = _summarize(delta, pooled["source"]-pooled["uniform"], pos, ids, blocks)
    _positive(effect, delta, mask, blocks, ids, axes)
    parts = _growth(data, pos, oof)
    effect.update(growth_parts=parts, stability=_stability(effect, np.array(list(map(len, blocks)))))
    _sensitivity(effect, delta, mask, axes)
    for key in ("positive_ffpm", "positive_d2_5", "positive_component_equal", "d2_5"):
        np.testing.assert_allclose(effect[key], oof["source"][key]-oof["uniform"][key], atol=1e-10, rtol=0)
    for key in ("empty_hits", "empty_fp"):
        effect[key+"_delta"] = oof["source"][key]-oof["uniform"][key]
    effect["positive_pooled"] = oof["source"]["positive_pooled"]-oof["uniform"]["positive_pooled"]
    decision = dict(id=p["id"], version=34, records=360, folds=p["folds"], components=p["components"],
                    units="IoU percent. Paired effects in percentage points.", primary=PRIMARY,
                    primary_metric="positive_ffpm", positive_events=pos.sum(0).tolist(),
                    oof=oof, effects={PRIMARY: effect}, development=dev, development_by_fold=dev_folds,
                    development_positive_ffpm=dev_positive)
    json.dumps(decision, allow_nan=False)
    md = _report(decision, blocks, ids, axes)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["arm", "seed", "days", "fold", "event", *f.KEYS, *["present_"+k for k in f.CHANNELS]])
    for k, i, j, e in product(ARMS, range(6), range(3), range(40)):
        writer.writerow([k, f.SEEDS[j], f.DAYS[i], e//8, ids[e], *scores[k][i, j, e], *pos[e].astype(int)])
    return decision, md, buf.getvalue()


def _report(d, blocks, ids, axes):
    oof, effect = d["oof"], d["effects"][PRIMARY]
    parts, st = effect["growth_parts"], effect["stability"]
    lines = ["# V34　双圈图的活动火源加权能否改善新增烧毁区定位", "",
             f"40 场折外评估中，Source 减 Uniform 的非空五日 FFPM 为 **{effect['positive_ffpm']:+.4f} 个百分点**。"
             "以下各差值均按这个顺序计算。模型分数为 IoU 百分数。", "",
             "[预定方案](../wildfire_night_20261215/GROUP_SOURCE_PROTOCOL.md) · [计划](plan.json) · "
             "[逐场记录](event_scores.csv) · [配对明细](decision.json)", "",
             "这是对 V30 次要发现的后续复核。两组保留原 V8 图模块、双圈邻域和接收端本地投影。"
             "两组都可以读取 AF 与 BA。Uniform 在每圈内等权，Source 在各圈内按发送端预测 AF 峰值加 0.01 后归一化。"
             "比较仅检验显式活动火源加权，无法代表整个图相对无图的效果，也没有复现 V30 的联合加权主对照。", "",
             "将 40 场训练池事件按空间关联划分为 24 个分量。五折轮转，每轮 24 场拟合、下一折 8 场选模、本折 8 场评估。"
             "每组 330,491 个可训练参数，三个种子各自从头训练 40 轮，合计 30 个检查点。"
             "每个检查点覆盖全部六时长与三个任务。180 份选模和 180 份折外记录分别核对。", "",
             "## 折外成绩", "",
             "每场先合并截止日的 TP、FP、FN，再算 IoU。原 FFPM 等权平均未来五天新增烧毁区 IoU，空并集计 100%。"
             "综合等权平均 AF、BA 和原 FFPM。主指标只在每个预测日保留有新增真值的火场，先平均这些火场再等权平均五日。"
             "种子、时长各自等权。", ""]

    def compare(headers, values):
        f.table(lines, ["模型或差值", *headers],
                [[k.title(), *f.plain(values(s))] for k, s in oof.items()] +
                [["Source − Uniform", *f.signed(values(effect))]])

    compare(f.LABELS, lambda s: s["macro"].values())
    compare(["非空 FFPM", "非空 D1", "非空 D2–D5", "原 D1", "原 D2–D5"],
            lambda s: [s["positive_ffpm"], s["positive_iou"]["D1"], s["positive_d2_5"], s["macro"]["d1"], s["d2_5"]])
    lines += ["## 每日非空表现和零增长误报", ""]
    f.table(lines, ["通道", *f.CHANNELS], [["有正例的火场数", *d["positive_events"]]])
    compare(["非空 "+k for k in f.CHANNELS], lambda s: s["positive_iou"].values())
    lines += ["空目标按火场、时长、种子和预测日分组，有任何误报即计一组。像素次数含重复观测。", ""]
    f.table(lines, ["误报组 / 空组（误报像素次数）", *LEADS, "全部"],
            [[k.title(), *[f"{r['hits']}/{r['groups']}（{r['pixels']}）" for r in s["empty_by_day"].values()],
              f"{s['empty_hits']}/{s['empty_groups']}（{s['empty_fp']}）"] for k, s in oof.items()])
    lines += ["以下两项贡献采用原 FFPM 的共同分母，每天 720 组，五天合计 3,600 组。"
              "二者之和还原原口径差，不能把有新增贡献当作非空主差。"
              f"有新增时的精确率变化 {parts['positive_precision']:+.4f} 点，召回率变化 {parts['positive_recall']:+.4f} 点。"
              "没有预测时精确率计零。", ""]
    f.table(lines, ["预测日", "原差", "有新增贡献", "空目标贡献", "消除误报组", "新增误报组"],
            [[key, *f.signed([effect["macro"][key.lower()], z["nonempty_contribution"], z["empty_contribution"]]),
              z["false_alarm_groups_removed"], z["false_alarm_groups_introduced"]]
             for key, z in [*parts["by_day"].items(), ("FFPM", parts)]])
    lines += ["## 配对差与敏感性", "",
              "各行的非空值在本行内按日重算，缺少增长的预测日不参与本行的日均，五日全空标为「无」。"
              "各行有增长的火场或预测日数不同，不能把各行的非空值直接平均还原主差。", ""]

    def fmt(x, signed=True):
        return "无" if x is None else format(x, "+.4f" if signed else ".4f")

    for axis, label in (("seeds", "种子"), ("days", "输入天数"), ("folds", "折")):
        f.table(lines, [label, "Uniform 非空", "Source 非空", "非空差", *[k+"差" for k in f.LABELS[:4]], "剔除后非空差"],
                [[i, *[fmt(s["positive_by_"+axis][i], False) for s in oof.values()],
                  fmt(effect["positive_by_"+axis][i]), *f.signed(r[k] for k in f.KEYS[:4]),
                  fmt(st[axis]["positive_ffpm"]["leave_one_out"][j])]
                 for j, (i, r) in enumerate(effect["by_"+axis].items())])
    lines += ["按分量等权时，先在一个分量内部平均，再对分量等权。计算非空值时，每天只保留有正例的火场和分量。"
              "合并像素时，先逐通道加总计数再求 IoU，大火场通常影响更大。非空合并仅加总当天有新增真值的火场。", ""]
    for title, key, conditional in (("分量等权", "component_equal", "positive_component_equal"),
                                    ("合并像素", "pooled", "positive_pooled")):
        lines += ["### "+title, ""]
        compare([*f.LABELS[:4], "非空 FFPM"], lambda s: [*[s[key][m] for m in f.KEYS[:4]], s[conditional]])
    lines += ["### 逐一剔除", "",
              "仅在已有权重下重算，剔除事件、折或分量时每天都更新剩余正例火场数。"
              "下表剔除分量后按剩余火场等权。剔除范围只反映敏感性，无法替代独立置信区间。", ""]
    f.table(lines, ["单位", "非空正/平/负", "无新增", "剔除后非空差", "剔除后原 FFPM 差", "剔除后综合差"],
            [[title, f"{z['wins']}/{z['ties']}/{z['losses']}", z["undefined"], f.interval(np.array(z["loo_range"])),
              *[f.interval(np.array(st[a][k]["event_equal_loo_range" if a=="component" else "loo_range"]))
                for k in ("ffpm", "composite")]]
             for a, title in (("seeds", "种子"), ("days", "时长"), ("folds", "折"), ("component", "分量"), ("event", "火场"))
             for z in [st[a]["positive_ffpm"]]])
    component = {i: j for j, idx in enumerate(blocks) for i in idx}
    for a, title in (("component", "分量"), ("event", "火场")):
        lines += ["### 逐"+title+"配对差", "", "分量和折从 0 编号。", ""]
        f.table(lines, ["折", "分量", "火场" if a=="event" else "场数", *f.LABELS[:4], "非空 FFPM", "剔除后非空差"],
                [[int(idx[0]//8), component[idx[0]], name if a=="event" else len(idx),
                  *f.signed(effect["by_"+a][name][k] for k in f.KEYS[:4]), fmt(effect["positive_by_"+a][name]),
                  fmt(st[a]["positive_ffpm"]["leave_one_out"][j])] for j, (name, idx) in enumerate(axes[a].items())])
    lines += ["## 内层选模火场", "", "各场作为选模事件时只计入下表。它们的成绩不并入折外表现。", ""]
    f.table(lines, ["模型", *f.LABELS[:4], "非空 FFPM"],
            [[k.title(), *f.plain(s[t] for t in f.KEYS[:4]), fmt(d["development_positive_ffpm"][k], False)]
             for k, s in d["development"].items()])
    lines += ["原七场没有参与这次拟合、选模或计分。原 V8 和 V11 已在上述训练池上拟合过，不能作为折外对手。"
              "该对照来自既有开发结果，种子曾筛选，各折的训练池有重叠，空间分组也可能未涵盖全部地理联系。"
              "结果仅供内部复核。", ""]
    return "\n".join(lines)


def self_test():
    from copy import deepcopy
    ids = [f"{i:08d}" for i in range(40)]
    folds = [ids[i:i+8] for i in range(0, 40, 8)]
    groups = []
    for fold, sizes in zip(folds, [[6, 1, 1], [3, 2, 2, 1], [4, 1, 1, 1, 1], [2, 2, 1, 1, 1, 1], [2, 2, 1, 1, 1, 1]]):
        first = 0
        for size in sizes:
            groups.append(fold[first:first+size])
            first += size
    p = dict(version=34, id="mock", days=f.DAYS, seeds=f.SEEDS, epochs=40, arms=ARMS,
             folds=folds, components=groups, params=330491, trainable=330491,
             rows=[dict(kind=k, fold=i, seed=s, run_id=f"f{i}_{s}_{k}") for k, i, s in product(ARMS, range(5), f.SEEDS)])
    x = np.zeros((6, 3, 40, 7, 3), np.int64)
    x[..., 2] = 1
    x[..., 0, 2] = np.arange(1, 41)
    x[:, :, 5, -1, 2] = 0
    x[:, :, 37, 2:, 2] = 0
    x[0, 0, 5, -1, 1] = 4
    y = x.copy()
    y[:, :, :2, 1] = [1, 0, 0]
    y[:, :, 0, -1] = [1, 0, 0]
    y[0, 0, 19, 2] = [1, 0, 0]
    y[0, 0, 5, -1, 1] = 0
    y[1, 1, 5, -1, 1] = 6
    y[1, 2, 5, -1, 1] = 8
    val = np.roll(x, -8, axis=2)
    val[..., 0], val[..., 2] = val[..., 2].copy(), 0
    val[..., 1] = 0
    panels = dict(oof=dict(uniform=x, source=y), val=dict(uniform=val, source=val.copy()))
    d, report, events = render(p, ids, panels)
    z = d["effects"][PRIMARY]
    assert d["records"] == 360 and d["primary_metric"] == "positive_ffpm" and "非空" in report
    assert d["development_positive_ffpm"]["source"] == d["development"]["uniform"]["composite"] == 100
    assert len(list(csv.DictReader(io.StringIO(events)))) == 1440
    assert z["empty_fp_delta"] == 10 and z["empty_hits_delta"] == 1
    assert z["growth_parts"]["false_alarm_groups_removed"] == 1
    assert z["growth_parts"]["false_alarm_groups_introduced"] == 2
    assert z["positive_by_event"][ids[37]] is None and z["stability"]["event"]["positive_ffpm"]["undefined"] == 1
    check = np.testing.assert_allclose
    check(z["growth_parts"]["empty_contribution"], -100/3600)
    check(z["growth_parts"]["nonempty_contribution"], 100*19/3600)
    check(z["macro"]["composite"], (200/40+100*18/3600)/3)
    check(z["component_equal"]["ba"], 200/(24*6))
    check(z["pooled"]["d5"], 100*18/(38*18+14))
    check(z["positive_ffpm"], 20*(1/38+1/39/18))
    check(z["positive_d2_5"], 25/38)
    check(z["positive_component_equal"], 20*(1/5/23+1/18/4/23))
    check(z["positive_pooled"], 20*(1/38+1/39/18))
    check(z["positive_by_days"]["10"], 20*(1/38+1/39/3))
    check(z["positive_by_seeds"]["42"], 20*(1/38+1/39/6))
    check(z["positive_by_folds"]["0"], 20/7)
    check(z["positive_by_event"][ids[0]], 20)
    check(z["positive_by_component"]["0"], 20/5)
    # Direct nested means with different lead-specific denominators.
    for axis, sets in (("component", groups), ("folds", folds), ("event", [[e] for e in ids])):
        for omitted, result in zip(sets, z["stability"][axis]["positive_ffpm"]["leave_one_out"], strict=True):
            kept = [j for j, name in enumerate(ids) if name not in omitted]
            leads = []
            for t in range(2, 7):
                valid = [j for j in kept if x[0, 0, j, t, 2]]
                leads.append(np.mean([y[:, :, j, t, 0].mean() for j in valid]))
            check(result, 100*np.mean(leads))
    for bad in range(8):
        q, h = deepcopy(p), deepcopy(panels)
        if bad == 0:
            h["val"] = {k: np.roll(t, 8, axis=2) for k, t in h["val"].items()}
        elif bad == 1:
            h["oof"]["source"][1, 2, 3, 4, 2] += 1
        elif bad == 2:
            h["oof"]["uniform"] = x.astype(float)
        elif bad == 3:
            q["components"][0][0], q["components"][3][0] = ids[8], ids[0]
        elif bad == 4:
            q["rows"][0] = q["rows"][1].copy()
        elif bad == 5:
            h["val"]["source"][0, 0, 0, 0, 1] = -1
        elif bad == 6:
            q["params"] -= 1
        else:
            q["initial"] = {}
        try:
            render(q, ids, h)
        except ValueError:
            continue
        raise AssertionError(f"Accepted malformed mock case {bad}")
    print("V34 simulated two-arm report: 1,440 event rows, 69 positive-FFPM omission checks, "
          "empty alarms, component and pooled weighting, eight malformed inputs rejected.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true", required=True)
    cli.parse_args()
    self_test()
