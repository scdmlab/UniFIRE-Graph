"""V33. Paired daily-edge weighting diagnostics on the seven development fires."""
import argparse
import csv
import hashlib
import io
import json
import re
from copy import deepcopy

import numpy as np

if __package__:
    from . import report_v32 as common
else:
    import report_v32 as common


base, require, stats = common.base, common.require, common.stats
SEEDS, DAYS, FIRES, PINS = common.SEEDS, common.DAYS, common.FIRES, common.PINS
ARMS = ["uniform", "thermal", "terrain"]
MODELS = {"point": (8, "point"), **{k: (33, k) for k in ARMS},
          "message": (8, "message"), "V11 Local": (11, "local")}
PRIMARY = "message − uniform"
HEAT, LAND, JOINT = "热异常主效应", "地形地类主效应", "交互"
EFFECTS = {
    PRIMARY: {"message": 1, "uniform": -1},
    HEAT: {"thermal": .5, "uniform": -.5, "message": .5, "terrain": -.5},
    LAND: {"terrain": .5, "uniform": -.5, "message": .5, "thermal": -.5},
    JOINT: {"message": 1, "thermal": -1, "terrain": -1, "uniform": 1},
    **{f"{a} − {b}": {a: 1, b: -1} for a, b in (
        ("thermal", "uniform"), ("terrain", "uniform"), ("message", "thermal"), ("message", "terrain"),
        ("uniform", "point"), ("message", "point"), ("thermal", "point"), ("terrain", "point"))},
    **{f"{k} − V11 Local": {k: 1, "V11 Local": -1} for k in (*ARMS, "message", "point")},
}


def validate_plans(plans):
    require(set(plans) == {8, 11, 33}, "Expected V8, V11 and V33")
    ref, p = plans[8], plans[33]
    for v, q in plans.items():
        require(q["id"] == q["plan_id"] == base.identity(q) == PINS.get(v, p["id"]), f"V{v} identity")
        require(q["original"] == ref["original"] and q["days"] == DAYS and q["seeds"] == SEEDS,
                f"V{v} data or evaluation grid")
    require(p["version"] == 33 and p["reference"] == PINS[8] and p["arms"] == ARMS, "V33 design")
    require(all(p[k] == ref[k] for k in ("epochs", "schedule", "validate_every", "lr")), "V8 schedule")
    require(not p.get("initial") and not p.get("frozen_channels"), "Expected training from scratch")
    require(len(p["rows"]) == len(ARMS)*len(SEEDS), "Expected nine new fits")
    for v, k in MODELS.values():
        if v == 11:
            require(k in plans[v]["modes"], "V11 Local missing")
        else:
            require(all(base.row(k, s, "arrival") in plans[v]["rows"] for s in SEEDS), f"V{v} {k} recipe")
    modules = {"worker_v33.py", "universal_v33.py"}
    old = {k: h for k, h in ref["files"].items() if k != "worker_v8.py"}
    require(p["files"].keys() == old.keys() | modules, "V33 sources")
    require(all(p["files"][k] == h for k, h in old.items()), "Changed V8 common source")
    require(all(re.fullmatch("[0-9a-f]{64}", p["files"][k]) for k in modules), "Invalid source digest")


def validate(plans, records):
    validate_plans(plans)
    require(set(records) == {(v, k, s, d) for v, k in MODELS.values() for s in SEEDS for d in DAYS},
            "Require 54 V33, 36 V8 and 18 V11 development records")
    stamps, data, digests, truth = {}, {}, set(), None
    # Upper bounds are based on the pinned V8 dates, before masking invalid labels.
    pixels = np.array([2, 1, 5, 4, 23, 28, 10])[:, None]*256**2
    for name, (v, kind) in MODELS.items():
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
                require(sorted(r["event_counts"]) == FIRES, tag+" event IDs")
                a = np.asarray([r["event_counts"][e] for e in FIRES])
                require(a.shape == (7, 7, 3) and a.dtype.kind in "iu" and (a >= 0).all()
                        and (a <= pixels[..., None]).all() and (a.sum(-1) <= pixels).all(), tag+" counts")
                support = a[..., 0]+a[..., 2]
                if truth is None:
                    truth = support
                require(np.array_equal(truth, support), tag+" truth mismatch")
                x[i, j] = a
                y = base.iou(a).mean(0)
                np.testing.assert_allclose([*y, base.composite(y)], [*r["iou"], r["score"]],
                                           atol=1e-7, rtol=0, err_msg=tag)
                require(type(r["epoch"]) is int, tag+" epoch")
                same.add((r["epoch"], r["checkpoint_sha256"], r.get("gpu"), r.get("selection_score")))
            require(len(same) == 1, rid+" inconsistent checkpoint metadata")
            epoch, digest, gpu, selected = same.pop()
            require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in digests, rid+" checkpoint hash")
            digests.add(digest)
            stamp = stamps[name][str(s)] = dict(version=v, source=plans[v]["id"], run_id=rid,
                                                sha256=digest, epoch=epoch)
            if v == 11:
                init = plans[v]["initial"][str(s)]
                require(init == dict(run_id=f"{s}_focus", sha256=digest) and epoch == 1, rid+" Focus")
                stamp["initial_run_id"] = init["run_id"]
            else:
                require(epoch == 1 or epoch in range(2, 41, 2), rid+" validation epoch")
                require(gpu and re.fullmatch(r"NVIDIA A100(?:-(?:SXM4|PCIE)-(?:40|80)GB| (?:40|80)GB PCIe)?", gpu), rid+" device")
                scores = base.composite(base.iou(x[i]).mean(1))
                np.testing.assert_allclose(.75*scores.mean()+.25*scores[0], selected, atol=1e-7, rtol=0)
                stamp.update(gpu=gpu, selection=selected)
    mask = truth > 0
    require(mask.sum(0).tolist() == [7, 7, 7, 6, 6, 6, 6] and not mask[1, 3:].any(), "Positive events")
    return data, stamps, mask


def check_effects(effects):
    # Both identities apply to every score, including fractional FP counts.
    for key in stats.PANELS:
        def flat(m):
            panel = effects[m][key]
            if key in ("overall", "pooled"):
                return np.array(list(panel.values()))
            return np.array([v for cell in panel.values() for v in cell.values()])
        np.testing.assert_allclose(flat(PRIMARY), flat(HEAT)+flat(LAND), rtol=0, atol=1e-8)
        np.testing.assert_allclose(flat("message − point"), flat(PRIMARY)+flat("uniform − point"),
                                   rtol=0, atol=1e-8)
        np.testing.assert_allclose(flat(JOINT), flat("message − thermal")-flat("terrain − uniform"),
                                   rtol=0, atol=1e-8)


def render(plans, records):
    data, stamps, mask = validate(plans, records)
    rows = {k: stats.describe(x, mask) for k, x in data.items()}
    effects = {k: common.contrast(rows, w) for k, w in EFFECTS.items()}
    check_effects(effects)
    decision = dict(id=plans[33]["id"], version=33, split="val", records=54, historical_records=54,
                    primary=PRIMARY, primary_metric="composite", arms=ARMS, days=DAYS, seeds=SEEDS,
                    sources={str(v): p["id"] for v, p in plans.items()},
                    units="IoU % and paired percentage points. False positives are pixel observations.",
                    positive_events=mask.sum(0).tolist(), checkpoints=stamps, metrics=rows, effects=effects)
    all_rows = {**rows, **effects}
    delta = effects[PRIMARY]
    primary = delta["overall"]
    signs = "/".join(map(str, delta["composite_sign"]))
    lines = ["# V33　每日分支中按火情和地形加权的作用", "",
             f"预设主比较 message 减 uniform 的综合 IoU 为 **{primary['composite']:+.4f} 个百分点**。"
             f"七个火场增、平、降的数量依次为 {signs}。AF、BA、五日 FFPM 的差分别为 "
             f"{primary['af']:+.4f}、{primary['ba']:+.4f}、{primary['ffpm']:+.4f} 点。"
             f"十天输入综合差为 {delta['by_days']['10']['composite']:+.4f} 点。", "",
             "[预定方案](../wildfire_night_20261215/DAILY_PROTOCOL.md) · [计划](plan.json) · [全部分组和差值](scores.csv) · [检查点与计数复核](decision.json)", "",
             "## 同一组邻居，四种权重", "",
             "在每日分支中，每个 4×4 像素图块先汇集历史特征。接收端在包括本点的 3×3 图块邻域内汇集消息，"
             "仅在影像内有效位置上归一化。uniform 使用等权均值，thermal 仅用发送端热异常打分，"
             "terrain 仅以高程、坡度及地类差异打分，原 V8 message 同时启用两种打分。"
             "这些开关只控制边权。热信号和地形仍进入节点特征，其他空间模块仍运行。"
             "原 V8 point 只在这条分支使用本点消息。V11 Local 来自 V9 Focus 的输出校正，仅作历史参照。", "",
             "原 40 场拟合、7 场选模，三个新配置各用 42、43、45 三个种子从头训练 40 轮。"
             "54 份新记录与 V8 的 36 份及 V11 的 18 份历史记录配对。核对数据、共同源码、训练配方、"
             "检查点摘要、逐场真值总数和七通道 IoU。V8 和 V33 均使用 A100 系列。每个种子、模型共用一个"
             "检查点评估六种历史，选模得分由六时长综合均值的 75% 和十天综合的 25% 组成。", "",
             "## 七场开发集 IoU（%）", "",
             "在每场内先合并所有截止日的 TP、FP、FN，再算 IoU，空并集计 1。火场、种子和时长分别等权。"
             "综合为 AF、BA、五日 FFPM 三项等权平均。非空 FFPM 只纳入当天有新增真值的火场，D1 七场，"
             "D2–D5 各六场，各天等权。21890502 的 D2–D5 共 72 个空目标组合。误报组指出现误报的组合数，"
             "误报像素次数包含重复观测。", ""]

    def numbers(k, obj, cols):
        return [format(obj[c], ("+" if k in effects else "")+(".1f" if c in stats.COUNTS else ".4f"))
                for c in cols]

    def summary(k, r):
        return [k, *numbers(k, r["overall"], stats.KEYS[:5]), *numbers(k, r["by_days"]["10"], ["composite"]),
                *numbers(k, r["overall"], reversed(stats.COUNTS))]

    labels = ["综合", "AF", "BA", "FFPM", "非空 FFPM"]
    headers = [*labels, "十天综合", "误报组", "误报像素次数"]
    base.table(lines, ["模型", *headers, "轮次 42/43/45"],
               [[*summary(k, r), "/".join(str(stamps[k][str(s)]["epoch"]) for s in SEEDS)]
                for k, r in rows.items()])
    lines.extend(["## 配对差与两种打分的交互", "",
                  "差值按行内顺序相减，单位为百分点。主效应在另一个打分开或关时分别求增量，再等权平均。"
                  "交互为 message − thermal − terrain + uniform。主效应的误报差允许出现半数。"
                  "message 减 point 的总差可拆成 uniform 减 point 的邻域均值增量与 message 减 uniform 的"
                  "加权增量。两个阶段的差异都包含重训与检查点选择的影响。", ""])
    base.table(lines, ["对照", *headers], [summary(k, r) for k, r in effects.items()])
    for title, key, cols, headings in [
        ("十天输入", "ten", stats.KEYS[:5]+["positive_d1", "positive_d2_5"], labels+["非空 D1", "非空 D2–D5"]),
        ("逐日增长", "overall", stats.KEYS[5:10]+["d2_5"], [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("只计当日有增长真值的火场", "overall", stats.KEYS[10:15]+["positive_d2_5"],
         [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("原 FFPM 同分母拆分", "overall", ["ffpm", "positive_contribution", "empty_contribution"],
         ["FFPM", "增长目标贡献", "空目标贡献"]),
        ("先合并全部像素再算各通道 IoU", "pooled", stats.KEYS[:5]+["positive_d1", "positive_d2_5"],
         labels+["非空 D1", "非空 D2–D5"]),
    ]:
        lines.extend([f"## {title}", ""])
        if key == "pooled":
            lines.extend(["大火场通常权重更大。非空列在合并前剔除各日无增长真值的火场。", ""])
        if "empty_contribution" in cols:
            lines.extend(["两项贡献均以全部火场和预测日为分母，二者相加为原 FFPM。非空 FFPM 另算分母。", ""])
        base.table(lines, ["模型或对照", *headings],
                   [[k, *numbers(k, r["by_days"]["10"] if key == "ten" else r[key], cols)]
                    for k, r in all_rows.items()])
    lines.extend(["## 差值对种子、时长和火场的敏感性", "",
                  "逐场非空 FFPM 在该场有真值增长的日子取均值，21890502 仅有 D1。"
                  "逐场非空均值再次平均与按日计算的非空 FFPM 口径有别。逐一剔除火场时固定检查点，"
                  "在余下火场中重算分母。区间仅描述剔除的影响。", ""])
    for task, label in zip(stats.KEYS[:5], labels):
        base.table(lines, [label+" 差", *SEEDS, *[f"{d} 天" for d in DAYS]],
                   [[k, *[f"{cell[task]:+.4f}" for g in ("by_seed", "by_days") for cell in r[g].values()]]
                    for k, r in effects.items()])

        def event_row(k, r):
            z = [cell[task] for cell in r["omit_one_event"].values()]
            return [k, *[f"{cell[task]:+.4f}" for cell in r["by_event"].values()],
                    "/".join(map(str, r[task+"_sign"])), f"[{min(z):+.4f}, {max(z):+.4f}]"]

        base.table(lines, [label+" 差", *FIRES, "正/平/负", "剔除一场范围"],
                   [event_row(k, r) for k, r in effects.items()])
    lines.extend(["原七场多次用于开发，种子曾筛选，"
                  "[部分图幅与训练区局部重合](../wildfire_night_20261215/OVERLAP.md)。"
                  "时长与种子共享火场，不能视为独立样本。结论限于每日分支的加权及等权邻域汇集，"
                  "不能推广为所有图网络与卷积的比较。", ""])
    return decision, "\n".join(lines), stats.export(rows, effects)


def main(version=33):
    require(version == 33, "V33 only")
    plans = {k: base.read(base.folder(k)/"plan.json") for k in (8, 11, 33)}
    out = base.folder(version)
    require(len(list((out/"val").glob("*.json"))) == 54, "Expected 54 V33 validation files")
    records = {}
    for v, k in MODELS.values():
        records.update(common.prior.source(v, k))
    result, report, scores = render(plans, records)
    for name, value in (("scores.csv", scores), ("report_zh.md", report),
                        ("decision.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        dest = out/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(value.encode("utf8"))
        tmp.replace(dest)
    print("V33 verified 54 new, 36 V8 and 18 V11 Local development records.")
    return result


def self_test():
    plans = {v: base.read(base.folder(v)/"plan.json") for v in (8, 11)}
    p = plans[33] = deepcopy(plans[8])
    p.update(version=33, reference=PINS[8], arms=ARMS, lanes=3,
             rows=[base.row(k, s, "arrival") for k in ARMS for s in SEEDS])
    del p["files"]["worker_v8.py"]
    for module in ("worker_v33.py", "universal_v33.py"):
        p["files"][module] = hashlib.sha256(module.encode()).hexdigest()
    p["id"] = p["plan_id"] = base.identity(p)
    records = {}
    for v, k in MODELS.values():
        for s in SEEDS:
            scores = []
            for d in DAYS:
                x = np.zeros((7, 7, 3), dtype=np.int64)
                x[..., 2] = 100
                x[1, 3:, 2] = 0
                x[:, 0] = [10, 0, 90]
                if k == "message":
                    x[0, 0] = [45, 0, 55]
                    x[1, 1] = [21, 0, 79]
                    x[0, 2] = [70, 0, 30]
                    x[2, 3] = [30, 0, 70]
                    if s == 42 and d == 10:
                        x[1, 3] = [0, 9, 0]
                if k == "thermal":
                    x[0, 0] = [24, 0, 76]
                    x[1, 1] = [14, 0, 86]
                if k == "terrain":
                    x[0, 0] = [17, 0, 83]
                if k == "point":
                    x[0, 0] = [3, 0, 97]
                y = base.iou(x).mean(0)
                digest = (plans[11]["initial"][str(s)]["sha256"] if v == 11
                          else hashlib.sha256(f"{s}:{k}".encode()).hexdigest())
                r = records[v, k, s, d] = dict(**base.row(k, s, "arrival"), id=plans[v]["id"],
                         checkpoint_sha256=digest, epoch=1, days=d, split="val",
                         gpu={42:"NVIDIA A100-SXM4-80GB",43:"NVIDIA A100 80GB PCIe",45:"NVIDIA A100-PCIE-40GB"}[s],
                         event_counts=dict(zip(FIRES, x.tolist())), iou=y.tolist(), score=float(base.composite(y)))
                scores.append(r["score"])
            for d in DAYS:
                records[v, k, s, d]["selection_score"] = float(.75*np.mean(scores)+.25*scores[0])
    result, md, csv_text = render(plans, records)
    json.dumps(result, allow_nan=False)
    require((result["id"], result["records"], result["historical_records"], result["primary_metric"])
            == (p["id"], 54, 54, "composite"), "Decision metadata")
    arms = result["effects"]
    delta = arms[PRIMARY]
    gain, penalty = (70+30)/(7*5), 100/(18*7*5)
    np.testing.assert_allclose([delta["overall"][k] for k in
        ("ffpm", "positive_ffpm", "positive_contribution", "empty_contribution", "empty_fp_groups",
         "empty_fp", "positive_d1", "positive_d2_5")], [gain-penalty, 3, gain, -penalty, 1, 9, 10, 1.25])
    np.testing.assert_allclose([arms[k]["overall"]["af"] for k in
                                (PRIMARY, "uniform − point", "message − point", HEAT, LAND, JOINT)],
                               [5, 1, 6, 3, 2, 2], atol=1e-10)
    for task, expected in (("ba", [2.5, .5, 1]), ("empty_fp_groups", [.5, .5, 1]),
                           ("empty_fp", [4.5, 4.5, 9])):
        np.testing.assert_allclose([arms[k]["overall"][task] for k in (HEAT, LAND, JOINT)], expected)
    np.testing.assert_allclose(delta["overall"]["composite"], (5+3+gain-penalty)/3)
    np.testing.assert_allclose(delta["by_seed_days"]["42_10"]["ffpm"], 0, atol=1e-10)
    np.testing.assert_allclose(delta["by_days"]["10"]["empty_fp"], 9)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[1]]["positive_ffpm"], 100/30)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[0]]["positive_ffpm"], 1.2)
    np.testing.assert_allclose(delta["pooled"]["positive_ffpm"], 3)
    np.testing.assert_allclose(delta["pooled"]["d2"], 100*30*18/(600*18+9))
    require(delta["composite_sign"] == [3, 4, 0] and PRIMARY in md and "+4.5" in md, "Composite signs")
    require(delta["ffpm_sign"] == [2, 4, 1] and delta["positive_ffpm_sign"] == [2, 5, 0], "Growth signs")
    require("positive_d2_5" not in delta["by_event"][FIRES[1]], "Missing positive leads")
    require(len(list(csv.reader(io.StringIO(csv_text)))) == 1+(len(MODELS)+len(EFFECTS))*43, "CSV panels")
    bad = 33, "uniform", 42, 10
    changed = deepcopy(records[bad]["event_counts"])
    changed[FIRES[0]][0][2] += 1
    for k, value in (("epoch", 3), ("gpu", "3090"), ("score", .75), ("event_counts", changed),
                     ("id", "?"), ("split", "other"), ("days", 7), ("physics", "none"),
                     ("selection_score", .9), ("checkpoint_sha256", "a"*64)):
        try:
            validate(plans, {**records, bad: dict(records[bad], **{k: value})})
        except (ValueError, AssertionError):
            continue
        raise RuntimeError(f"Accepted corrupt {k}")
    for key, value in (("arms", ARMS[::-1]), ("lr", 0), ("rows", p["rows"][:-1]),
                       ("initial", plans[11]["initial"]), ("reference", PINS[11])):
        trial = dict(p, **{key: value})
        trial["id"] = trial["plan_id"] = base.identity(trial)
        try:
            validate_plans({**plans, 33: trial})
        except ValueError:
            continue
        raise RuntimeError(f"Accepted altered plan field {key}")
    for v, k in ((8, "point"), (8, "message"), (11, "local")):
        try:
            validate(plans, {key: r for key, r in records.items() if key != (v, k, 42, 10)})
        except ValueError:
            continue
        raise RuntimeError(f"Accepted missing historical observation for {k}")
    print(f"V33 synthetic checks passed. 108 simulated records, {len(EFFECTS)} contrasts, "
          "factorial and point identities, fractional counts, omissions, pooling, and 18 rejection cases.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()
