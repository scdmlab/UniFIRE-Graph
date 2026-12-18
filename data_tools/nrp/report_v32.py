"""V32 state gradient routing. Only development records. --self-test uses synthetic counts and two historical plans."""
import argparse
import csv
from copy import deepcopy
import hashlib
import io
import json
import re

import numpy as np

if __package__:
    from . import report_v27 as prior, report_v30 as stats
else:
    import report_v27 as prior
    import report_v30 as stats


base = prior.base
require = base.require
DAYS, SEEDS, FIRES, PINS = prior.DAYS, prior.SEEDS, prior.FIRES, prior.PINS
ARMS = ["stop_af", "stop_ba", "stop_both"]
LINKED, LOCAL = "V8 Message", "V11 Local"
MODELS = {LINKED: (8, "message"), **{k: (32, k) for k in ARMS}, LOCAL: (11, "local")}
PRIMARY = "stop_af − V8 Message"
MAIN_AF, MAIN_BA, INTERACTION = "停止 AF 主效应", "停止 BA 主效应", "交互"
# A positive difference means the first arm has higher IoU. Both orientations
# of direct switches are available. The factorial terms use stopping as +1.
PAIRS = [(k, LINKED) for k in ARMS] + [("stop_both", k) for k in ARMS[:2]]
EFFECTS = {
    **{f"{a} − {b}": {a: 1, b: -1} for a, b in PAIRS},
    MAIN_AF: {"stop_af": .5, LINKED: -.5, "stop_both": .5, "stop_ba": -.5},
    MAIN_BA: {"stop_ba": .5, LINKED: -.5, "stop_both": .5, "stop_af": -.5},
    INTERACTION: {"stop_both": 1, "stop_af": -1, "stop_ba": -1, LINKED: 1},
    **{f"{b} − {a}": {b: 1, a: -1} for a, b in PAIRS},
    **{f"{k} − {LOCAL}": {k: 1, LOCAL: -1} for k in (LINKED, *ARMS)},
}
KEYS, COUNTS = stats.KEYS, stats.COUNTS


def validate_plans(plans):
    require(set(plans) == {8, 11, 32}, "Expected V8, V11 and V32 plans")
    p, ref = plans[32], plans[8]
    for v, plan in plans.items():
        require(plan["id"] == plan["plan_id"] == base.identity(plan) == PINS.get(v, p["id"]),
                f"V{v} fingerprint")
        require(plan["original"] == ref["original"] and plan["days"] == DAYS and plan["seeds"] == SEEDS,
                f"V{v} data, histories or seeds")
    require(p["version"] == 32 and p["reference"] == PINS[8] and p["arms"] == ARMS, "V32 design")
    require(all(p[k] == ref[k] for k in ("epochs", "schedule", "validate_every", "lr")), "V8 schedule")
    require(not p.get("initial") and not p.get("frozen_channels"), "Expected end-to-end fits")
    require(len(p["rows"]) == len(SEEDS)*len(ARMS), "Expected 9 new fits")
    for v, k in MODELS.values():
        if v == 11:
            require(k in plans[v]["modes"], "V11 reference")
        else:
            for s in SEEDS:
                require(base.row(k, s, "arrival") in plans[v]["rows"], f"V{v} {s} {k}")
    modules = {"worker_v32.py", "universal_v32.py"}
    common = {k: h for k, h in ref["files"].items() if k != "worker_v8.py"}
    require(p["files"].keys() == common.keys() | modules, "V32 sources")
    require(all(p["files"][k] == h for k, h in common.items()), "V8 common modules")
    require(all(re.fullmatch("[0-9a-f]{64}", p["files"][k]) for k in modules), "V32 source digest")


def validate(plans, records):
    validate_plans(plans)
    require(set(records) == {(v, k, s, d) for v, k in MODELS.values() for s in SEEDS for d in DAYS},
            "Require 54 new and 36 historical validation records")
    truth, data, stamps, digests = None, {}, {}, set()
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
            require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in digests, rid+" checkpoint hash")
            digests.add(digest)
            stamp = stamps[name][str(s)] = dict(source=plans[v]["id"], version=v, run_id=rid,
                                                sha256=digest, epoch=epoch)
            if v == 11:
                init = plans[v]["initial"][str(s)]
                require(init == dict(run_id=f"{s}_focus", sha256=digest) and epoch == 1, rid+" Focus")
                stamp["initial_run_id"] = init["run_id"]
            else:
                require(type(epoch) is int and (epoch == 1 or epoch in range(2, 41, 2)), rid+" epoch")
                require(gpu and re.fullmatch(r"NVIDIA A100(?:-(?:SXM4|PCIE)-(?:40|80)GB| (?:40|80)GB PCIe)?", gpu), rid+" device")
                scores = base.composite(base.iou(x[i]).mean(1))
                np.testing.assert_allclose(.75*scores.mean()+.25*scores[0], selected, atol=1e-7, rtol=0)
                stamp.update(gpu=gpu, selection=selected)
    mask = truth > 0
    require(mask.sum(0).tolist() == [7, 7, 7, 6, 6, 6, 6] and not mask[1, 3:].any(), "Positive events")
    return data, stamps, mask


def contrast(rows, weights):
    # V30 combines already scored panels. Never truncate fractional effects
    # on pixel observations or the number of zero-target groups with alarms.
    r = stats.contrast(rows, weights)
    for metric in ("af", "ba"):
        a = np.array([v[metric] for v in r["by_event"].values()])
        r[metric+"_sign"] = [int((a > 1e-10).sum()), int((abs(a) <= 1e-10).sum()), int((a < -1e-10).sum())]
    return r


def render(plans, records):
    data, stamps, mask = validate(plans, records)
    # Reuse V27's per-fire estimator through V30's extended breakdown, with
    # independent arm names and contrasts for *backward* routing.
    rows = {k: stats.describe(x, mask) for k, x in data.items()}
    effects = {k: contrast(rows, w) for k, w in EFFECTS.items()}
    decision = dict(id=plans[32]["id"], version=32, split="val", records=54, historical_records=36,
                    primary=PRIMARY, primary_metric="af", arms=ARMS, days=DAYS, seeds=SEEDS,
                    sources={str(v): p["id"] for v, p in plans.items()},
                    units="IoU % and paired percentage points. FP counts sum repeated observations.",
                    positive_events=mask.sum(0).tolist(), checkpoints=stamps, metrics=rows, effects=effects)
    all_rows = {**rows, **effects}
    delta = effects[PRIMARY]
    primary = delta["overall"]
    signs = "/".join(map(str, delta["af_sign"]))
    lines = ["# V32　增长头的梯度回传如何影响当前火情识别", "",
             f"预设主比较 stop_af 减 V8 Message 的 AF IoU 为 **{primary['af']:+.4f} 个百分点**。"
             f"七个火场分别计正、平、负为 {signs}。BA 为 {primary['ba']:+.4f} 点，"
             f"FFPM 为 {primary['ffpm']:+.4f} 点，非空 FFPM 为 {primary['positive_ffpm']:+.4f} 点。"
             f"六时长平均综合为 {primary['composite']:+.4f} 点，十天综合为 "
             f"{delta['by_days']['10']['composite']:+.4f} 点。", "",
             "[预定方案](../wildfire_night_20261215/GRAD_PROTOCOL.md) · "
             "[训练池梯度诊断](../wildfire_night_20261215/TASK_GRAD.md) · [训练计划](plan.json) · "
             "[所有分组与差值](scores.csv) · [检查点与计数复核](decision.json)", "",
             "## 反向路径的二乘二对照", "",
             "四组的增长头都读取 AF、BA 的中心概率和各自 9×9 邻域最大值。固定相同权重时前向公式完全相同。"
             "V8 Message 开放两条梯度路径。stop_af 从第一轮起只截断经 state 输入传回 AF 的梯度，"
             "stop_ba 只截断传回 BA 的梯度，stop_both 同时截断两者。每个开关同时作用于中心与邻域通道。"
             "这会影响 D1–D5 增长监督和经增长头返回的 arrival 梯度。"
             "各组均保留任务直接监督、共享特征的直接梯度、增长头参数梯度以及 arrival 直接依赖 BA 的梯度。"
             "stop_both 仍是统一训练。V27 改变前向邻域输入，回答的是另一个问题。", "",
             "复用原 V8 Message 的 18 份验证记录。按相同的 40 场训练、7 场开发划分从头训练 9 次，"
             "每次 40 轮，得到 54 份新记录。已核对原始计划、共同源码指纹、训练配方、逐场标签支持、"
             "七通道 IoU、综合得分、检查点摘要与选模分数。V8 和 V32 使用 A100。"
             "每组每个种子只选一份权重，六时长综合均值占 75%，十天综合另占 25%。"
             "另列 V11 Local 的 18 份记录，已核对 V9 Focus 权重摘要。Local 为输出校正，仅作历史参照。", "",
             "## 七场开发集 IoU（%）", "",
             "每个火场合并各截止日的 TP、FP、FN，再算 IoU。空并集计 1。火场、种子和时长各自等权。"
             "FFPM 是五日新增烧毁 IoU 的均值，综合是 AF、BA、FFPM 的均值。非空 FFPM 只计当天有增长真值的火场，"
             "D1 有七场，D2–D5 各六场，五日仍等权。21890502 的 D2–D5 共 72 个种子、时长、预测日组合没有增长真值。"
             "误报组统计上述组合中预测有增长的组数，误报像素次数包含重复观测。", ""]

    def numbers(k, obj, cols):
        return [format(obj[m], ("+" if k in effects else "") + (".1f" if m in COUNTS else ".4f")) for m in cols]

    def summary(k, r):
        return [k, *numbers(k, r["overall"], KEYS[:5]), *numbers(k, r["by_days"]["10"], ["composite", "af"]),
                *numbers(k, r["overall"], reversed(COUNTS))]

    headers = ["综合", "AF", "BA", "FFPM", "非空 FFPM", "十天综合", "十天 AF", "误报组", "误报像素次数"]
    base.table(lines, ["模型", *headers, "轮次 42/43/45"],
               [[*summary(k, r), "/".join(str(stamps[k][str(s)]["epoch"]) for s in SEEDS)] for k, r in rows.items()])
    lines.extend(["## 预设主差、开关效应与历史对照", "",
                  "差值按行内顺序相减，IoU 单位为百分点。停止某一路径的主效应为另一路径开与关时的两项差值等权平均。"
                  "交互为 stop_both − stop_af − stop_ba + V8 Message。误报列为计数差，负值表示减少。"
                  "主效应保留半数权重。反向对照与正向对照使用同一组记录。", ""])
    base.table(lines, ["对照", *headers], [summary(k, r) for k, r in effects.items()])
    for title, key, cols, headings in [
        ("十天输入", "ten", KEYS[:5]+["positive_d1", "positive_d2_5"], headers[:5]+["非空 D1", "非空 D2–D5"]),
        ("逐日增长", "overall", KEYS[5:10]+["d2_5"], [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("只计当天有增长真值的火场", "overall", KEYS[10:15]+["positive_d2_5"],
         [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("原 FFPM 的贡献分解", "overall", ["ffpm", "positive_contribution", "empty_contribution"],
         ["FFPM", "增长目标贡献", "空目标贡献"]),
        ("合并像素计数的敏感性", "pooled", KEYS[:5]+["positive_d1", "positive_d2_5"],
         headers[:5]+["非空 D1", "非空 D2–D5"]),
    ]:
        lines.extend([f"## {title}", ""])
        if key == "pooled":
            lines.extend(["各通道先合并所有火场、种子和时长的像素计数，再计算 IoU。"
                          "非空列先排除当天无增长真值的火场。大火场通常影响更大。", ""])
        if "empty_contribution" in cols:
            lines.extend(["两项贡献使用同一分母，涵盖全部火场和预测日。两项之和为原 FFPM。"
                          "非空 FFPM 逐日重算分母，数值可与增长目标贡献不同。", ""])
        base.table(lines, ["模型或对照", *headings],
                   [[k, *numbers(k, r["by_days"]["10"] if key == "ten" else r[key], cols)]
                    for k, r in all_rows.items()])
    lines.extend(["## 种子、历史长度与火场敏感性", "",
                  "逐场非空 FFPM 只平均该场有增长真值的日期。21890502 仅有 D1，"
                  "因此七场的逐场非空均值可与先按日计算的非空 FFPM 不同。"
                  "每次剔除一场时沿用原检查点，按剩余火场重算每日分母。剔除范围仅描述单场影响。", ""])
    for task, label in (("af", "AF"), ("ba", "BA"), ("ffpm", "FFPM"), ("positive_ffpm", "非空 FFPM"),
                        ("composite", "综合")):
        base.table(lines, [label+" 差", *SEEDS, *[f"{d} 天" for d in DAYS]],
                   [[k, *[f"{z[task]:+.4f}" for g in ("by_seed", "by_days") for z in r[g].values()]]
                    for k, r in effects.items()])

        def event_row(k, r):
            a = [z[task] for z in r["omit_one_event"].values()]
            return [k, *[f"{g[task]:+.4f}" for g in r["by_event"].values()],
                    "/".join(map(str, r[task+"_sign"])), f"[{min(a):+.4f}, {max(a):+.4f}]"]

        base.table(lines, [label+" 差", *FIRES, "正/平/负", "剔除一场范围"],
                   [event_row(k, r) for k, r in effects.items()])
    lines.extend(["组间差包含重训和检查点选择的影响。单一回传路径的效应无法代表统一训练相对单任务训练的优劣。"
                  "七场开发火灾反复用于选模，种子曾筛选，"
                  "[部分开发图幅与训练区局部重合](../wildfire_night_20261215/OVERLAP.md)。"
                  "各时长和种子共享火场，不能视为独立样本。本轮仅作探索性分析，未使用测试集。", ""])
    return decision, "\n".join(lines), stats.export(rows, effects)


def main(version=32):
    require(version == 32, "V32 only")
    plans = {k: base.read(base.folder(k)/"plan.json") for k in (8, 11, 32)}
    out = base.folder(version)
    require(len(list((out/"val").glob("*.json"))) == 54, "Expected 54 new validation files")
    records = {}
    for v, kind in MODELS.values():
        records.update(prior.source(v, kind))
    result, report, scores = render(plans, records)
    for name, value in (("scores.csv", scores), ("report_zh.md", report),
                        ("decision.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        dest = out/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(value.encode("utf8"))
        tmp.replace(dest)
    print("V32 verified 54 new, 18 V8 Message and 18 V11 Local development records.")
    return result


def self_test():
    plans = {v: base.read(base.folder(v)/"plan.json") for v in (8, 11)}
    p = plans[32] = deepcopy(plans[8])
    p.update(version=32, reference=plans[8]["id"], arms=ARMS, lanes=3,
             rows=[base.row(k, s, "arrival") for k in ARMS for s in SEEDS])
    del p["files"]["worker_v8.py"]
    for module in ("worker_v32.py", "universal_v32.py"):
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
                if k == "stop_af":
                    x[0, 0] = [45, 0, 55]
                    x[0, 2] = [70, 0, 30]
                    x[2, 3] = [30, 0, 70]
                    if s == 42 and d == 10:
                        x[1, 3] = [0, 9, 0]
                if k == "stop_ba":
                    x[0, 0] = [3, 0, 97]
                    x[1, 1] = [14, 0, 86]
                if k == "stop_both":
                    x[0, 0] = [24, 0, 76]
                    x[1, 1] = [21, 0, 79]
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
    delta = result["effects"][PRIMARY]
    gain, penalty = (70+30)/(7*5), 100/(18*7*5)
    np.testing.assert_allclose([delta["overall"][k] for k in
        ("ffpm", "positive_ffpm", "positive_contribution", "empty_contribution", "empty_fp_groups",
         "empty_fp", "positive_d1", "positive_d2_5")], [gain-penalty, 3, gain, -penalty, 1, 9, 10, 1.25])
    require((result["id"], result["records"], result["historical_records"], result["primary_metric"])
            == (p["id"], 54, 36, "af"), "Decision metadata")
    arms = result["effects"]
    np.testing.assert_allclose([arms[k]["overall"]["af"] for k in
                                (PRIMARY, "V8 Message − stop_af", MAIN_AF, MAIN_BA, INTERACTION)],
                               [5, -5, 4, -2, -2], atol=1e-10)
    np.testing.assert_allclose([arms[k]["overall"]["ba"] for k in (MAIN_AF, MAIN_BA, INTERACTION)],
                               [.5, 2.5, 1])
    np.testing.assert_allclose([arms[k]["overall"]["empty_fp_groups"] for k in (MAIN_AF, MAIN_BA, INTERACTION)],
                               [.5, -.5, -1])
    np.testing.assert_allclose([arms[k]["overall"]["empty_fp"] for k in (MAIN_AF, MAIN_BA, INTERACTION)],
                               [4.5, -4.5, -9])
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[0]]["af"], 0, atol=1e-10)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[1]]["af"], 35/6)
    np.testing.assert_allclose(delta["pooled"]["af"], 5)
    np.testing.assert_allclose(delta["overall"]["composite"], (5+gain-penalty)/3)
    require(delta["af_sign"] == [1, 6, 0] and "stop_af" in md and "+4.5" in md, "Primary AF signs")
    np.testing.assert_allclose(arms[INTERACTION]["overall"]["positive_ffpm"], -3)
    np.testing.assert_allclose(delta["by_seed_days"]["42_10"]["ffpm"], 0, atol=1e-10)
    np.testing.assert_allclose(delta["by_days"]["10"]["empty_fp"], 9)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[1]]["positive_ffpm"], 100/30)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[0]]["positive_ffpm"], 1.2)
    np.testing.assert_allclose(delta["pooled"]["positive_ffpm"], 3)
    np.testing.assert_allclose(delta["pooled"]["d2"], 100*30*18/(600*18+9))
    require(delta["ffpm_sign"] == [2, 4, 1] and delta["positive_ffpm_sign"] == [2, 5, 0], "Event signs")
    require("positive_d2_5" not in delta["by_event"][FIRES[1]] and "非空" in md, "Missing positive leads")
    require(len(list(csv.reader(io.StringIO(csv_text)))) == 1+(len(MODELS)+len(EFFECTS))*43, "CSV panels")
    bad = 32, "stop_af", 42, 10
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
            validate_plans({**plans, 32: trial})
        except ValueError:
            continue
        raise RuntimeError(f"Accepted altered plan field {key}")
    print(f"V32 synthetic checks passed. 90 simulated records, {len(EFFECTS)} contrasts, "
          "half-weighted counts, omissions, pooling, and 15 corruption cases.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()
