"""V27 factorial study of AF and BA neighbourhood inputs to the growth head.

Only reads development counts. --self-test uses V8 and in-memory perturbations.
"""
import argparse
from copy import deepcopy
import csv
import hashlib
import io
import json
import re

import numpy as np

if __package__:
    from . import report_v24 as base
else:
    import report_v24 as base


DAYS, SEEDS, FIRES = base.DAYS, base.SEEDS, base.FIRES
ARMS = ["center", "active", "burned"]
PINS = {8: "364a5abc868afca6", 11: "11fe8fea1271cb4b"}
PRIMARY = "both − center"
EFFECTS = {
    PRIMARY: {"both": 1, "center": -1},
    "AF 邻域主效应": {"active": .5, "center": -.5, "both": .5, "burned": -.5},
    "BA 邻域主效应": {"burned": .5, "center": -.5, "both": .5, "active": -.5},
    "交互": {"both": 1, "active": -1, "burned": -1, "center": 1},
    "active − center": {"active": 1, "center": -1},
    "burned − center": {"burned": 1, "center": -1},
    "both − active": {"both": 1, "active": -1},
    "both − burned": {"both": 1, "burned": -1},
}
KEYS = [*base.METRICS, "empty_fp_groups", "empty_contribution", "positive_contribution"]
require = base.require


def models(plans):
    result = {"both": (8, "message"), **{k: (27, k) for k in ARMS}}
    if 11 in plans:
        result["V11 Local"] = (11, "local")
    return result


def validate_plans(plans):
    eight, p = plans[8], plans[27]
    for v, plan in plans.items():
        require(plan["id"] == plan["plan_id"] == base.identity(plan) == PINS.get(v, p["id"]),
                f"V{v} identity")
        require(plan["original"] == eight["original"] and plan["days"] == DAYS and plan["seeds"] == SEEDS,
                f"V{v} data, days or seeds")
        if v != 11:
            for key in ("schedule", "validate_every", "lr", "epochs"):
                require(plan[key] == eight[key], f"V{v} {key}")
    require(p["version"] == 27 and p["reference"] == PINS[8] and p["arms"] == ARMS, "V27 design")
    require(len(p["rows"]) == len(SEEDS)*len(ARMS), "V27 count")
    for v, k in models(plans).values():
        if v == 11:
            require(k in plans[v]["modes"], "V11 mode")
        else:
            for s in SEEDS:
                require(base.row(k, s, "arrival") in plans[v]["rows"], f"V{v} {s} {k}")
    modules = {"worker_v27.py", "universal_v27.py"}
    common = {k: h for k, h in eight["files"].items() if k != "worker_v8.py"}
    require(p["files"].keys() == common.keys() | modules, "V27 source set")
    require(all(p["files"][k] == h for k, h in common.items()), "V8 shared sources")
    require(all(re.fullmatch("[0-9a-f]{64}", p["files"][k]) for k in modules), "V27 source hash")


def source(v, kind):
    return {(v, kind, s, d): base.read(base.folder(v)/"val"/f"{s}_{kind}_{d:02d}.json")
            for s in SEEDS for d in DAYS}


def validate(plans, records):
    validate_plans(plans)
    require(len(records) == len(models(plans))*18, "Unexpected number of records")
    truth, data, stamps, hashes = None, {}, {}, set()
    for name, (v, kind) in models(plans).items():
        x = data[name] = np.empty((3, 6, 7, 7, 3), dtype=np.int64)
        stamps[name] = {}
        for i, s in enumerate(SEEDS):
            rid = f"{s}_{kind}"
            expected = dict(run_id=rid, id=plans[v]["id"], seed=s, kind=kind, split="val")
            if v != 11:
                expected.update(base.row(kind, s, "arrival"))
            same = set()
            for j, d in enumerate(DAYS):
                r = records[v, kind, s, d]
                tag = f"V{v} {rid} T{d}"
                require(all(r[k] == z for k, z in expected.items()) and r["days"] == d, tag)
                require(sorted(r["event_counts"]) == FIRES, tag+" events")
                a = np.asarray([r["event_counts"][e] for e in FIRES])
                require(a.shape == (7, 7, 3) and a.dtype.kind in "iu" and (a >= 0).all(), tag+" counts")
                support = a[..., 0] + a[..., 2]
                if truth is None:
                    truth = support
                require(np.array_equal(support, truth), tag+" truth")
                x[i, j] = a
                y = base.iou(a).mean(0)
                np.testing.assert_allclose([*y, base.composite(y)], [*r["iou"], r["score"]],
                                           atol=1e-7, rtol=0, err_msg=tag)
                same.add((r["epoch"], r["checkpoint_sha256"], r.get("gpu"), r.get("selection_score")))
            require(len(same) == 1, rid+" mismatched checkpoint")
            epoch, digest, gpu, selected = same.pop()
            require(re.fullmatch("[a-f0-9]{64}", digest) and digest not in hashes, rid+" checkpoint hash")
            hashes.add(digest)
            stamp = stamps[name][str(s)] = dict(source=plans[v]["id"], version=v, run_id=rid,
                                                sha256=digest, epoch=epoch)
            if v == 11:
                init = plans[v]["initial"][str(s)]
                require(init == dict(run_id=f"{s}_focus", sha256=digest) and epoch == 1, rid+" Focus")
                stamp["initial_run_id"] = init["run_id"]
            else:
                require(type(epoch) is int and (epoch == 1 or epoch in range(2, 41, 2)), rid+" epoch")
                require(gpu and re.fullmatch(r"NVIDIA A100(?:[- ][a-zA-Z0-9-]+)?", gpu), rid+" device")
                scores = base.composite(base.iou(x[i]).mean(1))
                np.testing.assert_allclose(.75*scores.mean()+.25*scores[0], selected, atol=1e-7, rtol=0)
                stamp.update(gpu=gpu, selection=selected)
    mask = truth > 0
    require(mask.sum(0).tolist() == [7, 7, 7, 6, 6, 6, 6] and not mask[1, 3:].any(), "Positive events")
    return data, stamps, mask


def panel(x, mask):
    # Two FFPM contributions have a common denominator (all events and leads).
    values, per_fire = base.summarize(x, mask)
    empty = ~mask[:, 2:]
    groups = ((x[..., 2:, 1] > 0) & empty).sum((-1, -2))
    blank = 100*(empty.sum()-groups)/empty.size
    values = np.concatenate((values, np.stack((groups, blank, values[..., 3]-blank), -1)), -1)
    pooled = base.iou(x.sum((0, 1, 2)))*100
    micro = np.array([base.composite(pooled), *pooled[:2], pooled[2:].mean(), *pooled[2:]])
    omitted = []
    for i in range(len(FIRES)):
        keep = np.arange(len(FIRES)) != i
        m, _ = base.summarize(x[:, :, keep], mask[keep])
        omitted.append(m[..., :5].mean((0, 1)))
    return values, per_fire, micro, np.array(omitted)


def describe(values, fires, micro, omitted):
    def reduce(m):
        a = m.reshape(-1, len(KEYS))
        z = a.mean(0)
        # Main effects include half weights, including on false-positive counts.
        z[-4:-2] = a[:, -4:-2].sum(0)
        return dict(zip(KEYS, z.tolist()))

    f = fires[:, 3]
    wins, losses = int((f > 1e-10).sum()), int((f < -1e-10).sum())
    return dict(overall=reduce(values), by_seed={str(s): reduce(values[i]) for i, s in enumerate(SEEDS)},
                by_days={str(d): reduce(values[:, i]) for i, d in enumerate(DAYS)},
                by_event={e: dict(zip(KEYS[:4], vals.tolist())) for e, vals in zip(FIRES, fires)},
                pooled=dict(zip(KEYS[:4]+KEYS[5:10], micro.tolist())),
                omit_one_event={e: dict(zip(KEYS[:5], vals.tolist())) for e, vals in zip(FIRES, omitted)},
                ffpm_sign=[wins, len(FIRES)-wins-losses, losses])


def export(rows, effects):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["type", "name", "group", "value", *KEYS])
    for category, items in (("metric", rows), ("contrast", effects)):
        for name, r in items.items():
            for key in ("overall", "pooled", "by_seed", "by_days", "by_event", "omit_one_event"):
                groups = {"all": r[key]} if key in ("overall", "pooled") else r[key]
                for g, values in groups.items():
                    writer.writerow([category, name, key, g, *[values.get(m, "") for m in KEYS]])
    return buf.getvalue()


def render(plans, records):
    data, stamps, mask = validate(plans, records)
    panels = {k: panel(x, mask) for k, x in data.items()}
    rows = {k: describe(*p) for k, p in panels.items()}
    effects = {}
    for name, weights in EFFECTS.items():
        stats = describe(*(sum(w*panels[k][i] for k, w in weights.items()) for i in range(4)))
        effects[name] = dict(stats, weights=weights)
    decision = dict(id=plans[27]["id"], version=27, split="val", records=54,
                    historical_records=len(records)-54, primary=PRIMARY, primary_metric="ffpm",
                    sources={str(v): p["id"] for v, p in plans.items()},
                    units="IoU % and paired percentage points, empty_fp in pixel observations",
                    positive_events=mask.sum(0).tolist(), checkpoints=stamps, metrics=rows, effects=effects)
    all_rows = {**rows, **effects}
    primary = effects[PRIMARY]["overall"]
    lines = ["# V27　当前状态的邻域信息对蔓延预测有何作用", "",
             f"预设主比较 both 减 center 的五日 FFPM 差为 **{primary['ffpm']:+.4f} 个百分点**，"
             f"只计真实增长时为 {primary['positive_ffpm']:+.4f} 个百分点。"
             f"按原指标的统一分母，空目标贡献 {primary['empty_contribution']:+.4f} 点，"
             f"有增长目标贡献 {primary['positive_contribution']:+.4f} 点。", "",
             "[预定方案](../wildfire_night_20261215/STATE_PROTOCOL.md) · [计划](plan.json) · "
             "[分组明细](scores.csv) · [检查点与计数复核](decision.json)", "",
             "在相同 V8 Message 结构中，center 把两个邻域通道都替换成各自的中心概率。"
             "active 只恢复 AF 的 9×9 最大值，burned 只恢复 BA 的 9×9 最大值。"
             "both 复用原 V8 Message。3 组新训练共 54 份验证记录，原 V8 有 18 份。"
             "核对了共同源码和数据指纹、A100 设备、训练配方、选模分数、权重摘要及逐场标签支持。"
             "六时长均值占选模分数的 75%，10 天综合另占 25%。每组每个种子仅用一个检查点。"
             + ("另列原 V11 Local 的 18 份记录，已核验其 V9 Focus 指纹，仅作参照。"
                "V11 的轮次来自 V9 Focus 检查点，Local 为输出校正。" if 11 in plans else ""), "",
             "## 原七场开发集 IoU（%）和差值（百分点）", "",
             "每个火场先合并各截止日 TP、FP、FN，空并集计 1。按火场、种子和输入时长等权。"
             "FFPM 为五日新增烧毁 IoU 的平均，综合为 AF、BA 与 FFPM 的平均。"
             "非空 FFPM 先逐日剔除无真值增长的火场，再平均五日。"
             "误报统计真值为空的 72 组（21890502 的 D2–D5，含各时长和种子），像素次数含重复观测。", ""]

    def numbers(k, obj, cols):
        return [format(obj[m], "+.4f" if k in effects else ".4f") for m in cols]

    def summary(k, r):
        a = r["overall"]
        return [k, *numbers(k, a, KEYS[:5]), *numbers(k, r["by_days"]["10"], ["composite", "ffpm"]),
                *[format(a[j], "+g" if k in effects else "g") for j in ("empty_fp_groups", "empty_fp")]]

    headers = ["综合", "AF", "BA", "FFPM", "非空 FFPM", "10 天综合", "10 天 FFPM", "误报组", "误报像素次数"]
    base.table(lines, ["模型", *headers, "轮次 42/43/45"],
               [[*summary(k, r), "/".join(str(stamps[k][str(s)]["epoch"]) for s in SEEDS)] for k, r in rows.items()])
    lines.extend(["主效应是另一开关两种状态下的边际差等权均值。交互为 both − active − burned + center。"
                  "误报为负表示减少。主效应的误报差可能为半数。", ""])
    base.table(lines, ["对照", *headers], [summary(k, r) for k, r in effects.items()])
    for title, key, cols, headings in [
        ("逐日增长", "overall", KEYS[5:10], [f"D{i}" for i in range(1, 6)]),
        ("逐日只计实际增长火场", "overall", KEYS[10:15], [f"D{i}（{n} 场）" for i,n in enumerate(mask.sum(0)[2:], 1)]),
        ("先合并全部火场、种子和时长的像素计数，大火场权重较大", "pooled", KEYS[:4], headers[:4]),
    ]:
        lines.extend([f"## {title}", ""])
        base.table(lines, ["模型或对照", *headings], [[k, *numbers(k, r[key], cols)] for k,r in all_rows.items()])
    lines.extend(["## 稳定性复核", ""])
    for task, label in (("ffpm","FFPM"), ("positive_ffpm","非空 FFPM"), ("composite","综合")):
        base.table(lines, [label+" 差值", *SEEDS, *[f"{d} 天" for d in DAYS]],
                   [[k, *[f"{z[task]:+.4f}" for g in ("by_seed","by_days") for z in r[g].values()]]
                    for k,r in effects.items()])
    lines.extend(["下表为火场的 FFPM 差值。每次剔除一场后，保留原检查点，重算剩余火场的均值。"
                  "剔除范围不能当作独立置信区间。", ""])

    def interval(r, key):
        a = [z[key] for z in r["omit_one_event"].values()]
        return f"[{min(a):+.4f}, {max(a):+.4f}]"

    base.table(lines, ["对照", *FIRES, "正/平/负", "剔除一场", "非空剔除一场"],
               [[k, *[f"{g['ffpm']:+.4f}" for g in r["by_event"].values()], "/".join(map(str,r["ffpm_sign"])),
                 interval(r,"ffpm"), interval(r,"positive_ffpm")] for k,r in effects.items()])
    lines.extend(["所有组保留 3×3 卷积、共享骨干、其他图消息与 arrival 监督。中心概率重复会降低有效输入自由度。"
                  "对照只能说明 9×9 邻域最大值的增量作用，无法代表移除全部图或单任务训练。"
                  "最大值可用池化精确实现。七场验证火灾多次用于开发和选模，种子曾筛选，"
                  "[部分火场有局部重合](../wildfire_night_20261215/OVERLAP.md)。结果限于探索性比较。", ""])
    return decision, "\n".join(lines), export(rows, effects)


def main(version=27):
    require(version == 27, "V27 only")
    plans = {v: base.read(base.folder(v)/"plan.json") for v in (8, 11, 27)}
    out = base.folder(version)
    require(len(list((out/"val").glob("*.json"))) == 54, "Expected 54 V27 development records")
    records = {}
    for v, kind in models(plans).values():
        records.update(source(v, kind))
    result, report, scores = render(plans, records)
    for name, value in (("scores.csv", scores), ("report_zh.md", report),
                        ("decision.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        dest = out/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(value.encode("utf8"))
        tmp.replace(dest)
    print("V27 verified 54 new, 18 V8 Message and 18 V11 Local development records.")
    return result


def self_test():
    plans = {8: base.read(base.folder(8)/"plan.json")}
    p = plans[27] = deepcopy(plans[8])
    p.update(version=27, reference=plans[8]["id"], arms=ARMS,
             rows=[base.row(k,s,"arrival") for k in ARMS for s in SEEDS])
    del p["files"]["worker_v8.py"]
    for module in ("worker_v27.py","universal_v27.py"):
        p["files"][module] = hashlib.sha256(module.encode()).hexdigest()
    p["id"] = p["plan_id"] = base.identity(p)
    records = source(8, "message")
    loss = []
    for k in ARMS:
        for s in SEEDS:
            scores = []
            for d in DAYS:
                r = records[27,k,s,d] = deepcopy(records[8,"message",s,d])
                r.update(**base.row(k,s,"arrival"), id=p["id"],
                         checkpoint_sha256=hashlib.sha256(f"{s}{k}".encode()).hexdigest())
                if k in ("center","active"):
                    tp, fp, fn = r["event_counts"][FIRES[0]][2]
                    if k=="center":
                        loss.append(100*tp/(tp+fp+fn))
                    r["event_counts"][FIRES[0]][2] = [0,fp,fn+tp]
                if (k,s,d)==("center",42,10):
                    r["event_counts"][FIRES[1]][3][1] = 0
                avg = base.iou(np.asarray(list(r["event_counts"].values()))).mean(0)
                r.update(iou=avg.tolist(), score=float(base.composite(avg)))
                scores.append(r["score"])
            for d in DAYS:
                records[27,k,s,d]["selection_score"] = .75*np.mean(scores)+.25*scores[0]
    result, md, csv_text = render(plans, records)
    json.dumps(result, allow_nan=False)
    effects = result["effects"]
    delta = effects[PRIMARY]
    gain, penalty = np.mean(loss)/(7*5), 100/(18*7*5)
    np.testing.assert_allclose([delta["overall"][k] for k in
        ("ffpm","positive_ffpm","positive_contribution","empty_contribution","empty_fp_groups")],
        [gain-penalty,gain,gain,-penalty,1])
    np.testing.assert_allclose([effects[k]["overall"]["ffpm"] for k in list(EFFECTS)[1:4]],
                               [-penalty/2,gain-penalty/2,penalty], atol=1e-10)
    require(effects["AF 邻域主效应"]["overall"]["empty_fp_groups"] == .5, "Lost half groups")
    require(delta["ffpm_sign"] == [1,5,1] and "非空" in md and "pooled" in csv_text, "Output panels")
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[1]]["ffpm"],gain*7/6)
    np.testing.assert_allclose(delta["pooled"]["af"],0)
    bad = 27,"active",42,10
    changed = deepcopy(records[bad]["event_counts"])
    changed[FIRES[0]][0][2] += 1
    for k, value in (("epoch",3), ("gpu","3090"), ("score",.75), ("event_counts",changed),
                     ("id","?"), ("split","other"), ("days",7), ("physics","none"),
                     ("selection_score",.9), ("checkpoint_sha256","a"*64)):
        trial = {**records,bad:dict(records[bad],**{k:value})}
        try:
            validate(plans,trial)
        except (ValueError, AssertionError):
            continue
        raise RuntimeError(f"Accepted corrupt {k}")
    print("V27 synthetic validation passed. Eight contrasts, event omissions, empty targets and ten corruptions.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test",action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()
