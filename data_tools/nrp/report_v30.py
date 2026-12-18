"""V30 validation only. --self-test uses synthetic counts and two historical plans."""
import argparse
import csv
from copy import deepcopy
import hashlib
import io
import json
import re

import numpy as np

if __package__:
    from . import report_v27 as prior
else:
    import report_v27 as prior


base = prior.base
require = base.require
DAYS, SEEDS, FIRES, PINS = prior.DAYS, prior.SEEDS, prior.FIRES, prior.PINS
ARMS = ["node", "uniform", "source", "content", "coupled"]
MODELS = {**{k: (30, k) for k in ARMS}, "V8 Message": (8, "message"), "V11 Local": (11, "local")}
PRIMARY = "coupled − node"
EFFECTS = {
    **{f"coupled − {k}": {"coupled": 1, k: -1} for k in MODELS if k != "coupled"},
    **{f"{k} − {ref}": {k: 1, ref: -1}
       for k in ("uniform", "source", "content") for ref in ("node", "uniform") if k != ref},
    "node − V8 Message": {"node": 1, "V8 Message": -1},
    "加权交互": {"coupled": 1, "source": -1, "content": -1, "uniform": 1},
}
KEYS = [*prior.KEYS, "d2_5", "positive_d2_5"]
COUNTS = ("empty_fp", "empty_fp_groups")
PANELS = ("overall", "by_seed", "by_days", "by_seed_days", "by_event", "omit_one_event", "pooled")


def validate_plans(plans):
    require(set(plans) == {8, 11, 30}, "Expected V8, V11 and V30 plans")
    p, ref = plans[30], plans[8]
    for v, plan in plans.items():
        require(plan["id"] == plan["plan_id"] == base.identity(plan) == PINS.get(v, p["id"]),
                f"V{v} fingerprint")
        require(plan["original"] == ref["original"] and plan["days"] == DAYS and plan["seeds"] == SEEDS,
                f"V{v} data, histories or seeds")
    require(p["version"] == 30 and p["reference"] == PINS[8] and p["arms"] == ARMS, "V30 design")
    require(all(p[k] == ref[k] for k in ("epochs", "schedule", "validate_every", "lr")), "V8 schedule")
    require(type(p["params"]) is int and p["params"] == p["trainable"] == 330491, "V30 parameter count")
    require(not p.get("initial") and not p.get("frozen_channels"), "Expected end-to-end fits")
    require(len(p["rows"]) == len(SEEDS)*len(ARMS), "Expected 15 new fits")
    for v, k in MODELS.values():
        if v == 11:
            require(k in plans[v]["modes"], "V11 reference")
        else:
            for s in SEEDS:
                require(base.row(k, s, "arrival") in plans[v]["rows"], f"V{v} {s} {k}")
    modules = {"worker_v30.py", "universal_v30.py"}
    common = {k: h for k, h in ref["files"].items() if k != "worker_v8.py"}
    require(p["files"].keys() == common.keys() | modules, "V30 sources")
    require(all(p["files"][k] == h for k, h in common.items()), "V8 common modules")
    require(all(re.fullmatch("[0-9a-f]{64}", p["files"][k]) for k in modules), "V30 source digest")


def validate(plans, records):
    validate_plans(plans)
    require(set(records) == {(v, k, s, d) for v, k in MODELS.values() for s in SEEDS for d in DAYS},
            "Require 90 new and 36 historical validation records")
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


def pooled(x, mask):
    # Exclude zero-target event/leads BEFORE pooling for the conditional diagnostic.
    z = 100*base.iou(x.sum((0, 1, 2)))
    pos = 100*base.iou((x * mask[..., None]).sum((0, 1, 2)))[2:]
    return dict(zip(KEYS[:15], [float(base.composite(z)), *z[:2].tolist(), float(z[2:].mean()),
                               float(pos.mean()), *z[2:].tolist(), *pos.tolist()]),
                d2_5=float(z[3:].mean()), positive_d2_5=float(pos[1:].mean()))


def by_event(x, mask):
    y = 100*base.iou(x).mean((0, 1))
    out = {}
    for i, event in enumerate(FIRES):
        z, present = y[i], mask[i, 2:]
        fp = x[:, :, i, 2:, 1][..., ~present]
        growth = z[2:]
        r = out[event] = dict(composite=float(base.composite(z)), af=float(z[0]), ba=float(z[1]),
                              ffpm=float(growth.mean()), positive_ffpm=float(growth[present].mean()),
                              d2_5=float(growth[1:].mean()), empty_fp=int(fp.sum()),
                              empty_fp_groups=int((fp > 0).sum()))
        for j, value in enumerate(growth):
            r[f"d{j+1}"] = float(value)
            if present[j]:
                r[f"positive_d{j+1}"] = float(value)
        if present[1:].any():
            r["positive_d2_5"] = float(growth[1:][present[1:]].mean())
    return out


def describe(x, mask):
    # Same original convention and denominator as V27. Keep ratios unrounded.
    values, _, _, omitted = prior.panel(x, mask)

    def reduce(a):
        a = a.reshape(-1, len(prior.KEYS))
        r = dict(zip(prior.KEYS, a.mean(0).tolist()))
        for k in COUNTS:
            r[k] = int(a[:, prior.KEYS.index(k)].sum())
        r.update(d2_5=float(a[:, 6:10].mean()), positive_d2_5=float(a[:, 11:15].mean()))
        np.testing.assert_allclose(r["ffpm"], r["empty_contribution"]+r["positive_contribution"], atol=1e-10)
        return r

    return dict(overall=reduce(values), by_seed={str(s): reduce(values[i]) for i, s in enumerate(SEEDS)},
                by_days={str(d): reduce(values[:, j]) for j, d in enumerate(DAYS)},
                by_seed_days={f"{s}_{d:02d}": reduce(values[i, j]) for i, s in enumerate(SEEDS)
                              for j, d in enumerate(DAYS)},
                by_event=by_event(x, mask), pooled=pooled(x, mask),
                omit_one_event={e: dict(zip(KEYS[:5], vals.tolist())) for e, vals in zip(FIRES, omitted)})


def contrast(rows, weights):
    def combine(items):
        if isinstance(items[0], dict):
            require(all(v.keys() == items[0].keys() for v in items), "Unmatched panels")
            return {key: combine([v[key] for v in items]) for key in items[0]}
        return sum(w*v for w, v in zip(weights.values(), items))

    r = combine([rows[k] for k in weights])
    for metric in ("composite", "ffpm", "positive_ffpm"):
        a = np.array([v[metric] for v in r["by_event"].values()])
        r[metric+"_sign"] = [int((a > 1e-10).sum()), int((abs(a) <= 1e-10).sum()), int((a < -1e-10).sum())]
    return dict(r, weights=weights)


def export(rows, effects):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["type", "name", "group", "value", *KEYS])
    for category, items in (("metric", rows), ("contrast", effects)):
        for name, r in items.items():
            for key in PANELS:
                groups = {"all": r[key]} if key in ("overall", "pooled") else r[key]
                for g, values in groups.items():
                    writer.writerow([category, name, key, g, *[values.get(m, "") for m in KEYS]])
    return buf.getvalue()


def render(plans, records):
    data, stamps, mask = validate(plans, records)
    rows = {k: describe(x, mask) for k, x in data.items()}
    effects = {k: contrast(rows, w) for k, w in EFFECTS.items()}
    decision = dict(id=plans[30]["id"], version=30, split="val", records=90, historical_records=36,
                    primary=PRIMARY, primary_metric="positive_ffpm", arms=ARMS, days=DAYS, seeds=SEEDS,
                    sources={str(v): p["id"] for v, p in plans.items()},
                    units="IoU % and paired percentage points. FP counts sum repeated observations.",
                    positive_events=mask.sum(0).tolist(), checkpoints=stamps, metrics=rows, effects=effects)
    all_rows = {**rows, **effects}
    primary = effects[PRIMARY]["overall"]
    lines = ["# V30　活动火与图块相似性如何影响火线增长预测", "",
             f"预设主比较 coupled 减 node 的五日非空 FFPM 为 **{primary['positive_ffpm']:+.4f} 个百分点**。"
             f"D1 为 {primary['positive_d1']:+.4f} 点，D2–D5 均值为 {primary['positive_d2_5']:+.4f} 点。"
             f"原始 FFPM 差为 {primary['ffpm']:+.4f} 点，按共同分母拆解，增长目标贡献 "
             f"{primary['positive_contribution']:+.4f} 点，空目标贡献 {primary['empty_contribution']:+.4f} 点。", "",
             "[预定方案](../wildfire_night_20261215/AFFINITY_PROTOCOL.md) · [训练计划](plan.json) · "
             "[全部分组与配对差](scores.csv) · [检查点与计数复核](decision.json)", "",
             "五组均保留 V8 Message，根据相同的计划从头训练 40 轮。"
             f"每个模型有 {plans[30]['params']:,} 个可训练参数。node 在新增分支只读本地特征，"
             "uniform 在近、远两圈内各自等权传递消息，source 按发送端 AF 概率加权，"
             "content 依据接收与发送特征的余弦相似度加权，coupled 合用这两类信息。"
             "组间差包含重训和检查点选择的影响。node 仍保留原有图模块。", "",
             "新增 15 次拟合共 90 份验证记录，另复用原 V8 Message 和 V11 Local 各 18 份记录。"
             "已核对计划、共同源码指纹、逐场标签支持、IoU、原综合得分与检查点摘要。V8 和 V30 使用 A100，"
             "每个种子的六时长共用一个检查点，按六时长综合均值的 75% 加十天综合的 25% 选模。"
             "V11 Local 为 V9 Focus 的输出校正，所列轮次指其来源权重。历史模型仅供参照。", "",
             "## 七场开发集 IoU（%）", "",
             "每场合并各截止日的 TP、FP、FN 后计算 IoU，空并集记 1。火场、种子和时长各自等权。"
             "原综合为 AF、BA 与五日平均 FFPM 的均值。非空 FFPM 每日仅计有增长真值的火场，再等权平均五日。"
             "D1 有 7 场，其后每天 6 场。空目标为 21890502 的 D2–D5，含种子与时长共 72 组。"
             "误报组是其中预测有增长的组数，误报像素次数包含重复观测。", ""]

    def numbers(k, obj, cols):
        return [format(obj[m], ("+" if k in effects else "")+("d" if m in COUNTS else ".4f")) for m in cols]

    def summary(k, r):
        return [k, *numbers(k, r["overall"], [*KEYS[:5], "positive_d1", "positive_d2_5", *reversed(COUNTS)])]

    headers = ["综合", "AF", "BA", "FFPM", "非空 FFPM", "非空 D1", "非空 D2–D5", "误报组", "误报像素次数"]
    base.table(lines, ["模型", *headers, "轮次 42/43/45"],
               [[*summary(k, r), "/".join(str(stamps[k][str(s)]["epoch"]) for s in SEEDS)] for k, r in rows.items()])
    lines.extend(["## 成对差（百分点，误报列为计数差）", "",
                  "coupled 减 node 检查新增图块消息的总作用，减 uniform 检查边加权的增量。"
                  "减 source 或 content 分别检查再加相似性或 AF 加权的作用。"
                  "若 coupled 优于 node 却未超过 uniform，无法据此主张自适应加权更有效。"
                  "加权交互为 coupled − source − content + uniform。误报差为负表示误报减少。", ""])
    base.table(lines, ["对照", *headers], [summary(k, r) for k, r in effects.items()])
    for title, key, cols, headings in [
        ("仅看十天输入", "ten", KEYS[:5]+["positive_d1", "positive_d2_5"], headers[:7]),
        ("逐日增长", "overall", KEYS[5:10]+["d2_5"], [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("仅计有增长真值的逐日表现", "overall", KEYS[10:15]+["positive_d2_5"],
         [f"D{i}" for i in range(1, 6)]+["D2–D5"]),
        ("合并像素计数的敏感性", "pooled", KEYS[:5]+["positive_d1", "positive_d2_5"], headers[:7]),
    ]:
        lines.extend([f"## {title}", ""])
        if key == "pooled":
            lines.extend(["各日先合并所有火场、种子和时长的像素计数，再计算 IoU。"
                          "非空列先排除当天无增长真值的火场。较大的火场通常影响更大。", ""])
        base.table(lines, ["模型或对照", *headings],
                   [[k, *numbers(k, r["by_days"]["10"] if key == "ten" else r[key], cols)]
                    for k, r in all_rows.items()])
    lines.extend(["## 不同种子、输入长度及火场的稳定性", ""])
    for task, label in (("positive_ffpm", "非空 FFPM"), ("ffpm", "FFPM"), ("composite", "综合")):
        base.table(lines, [label+" 差", *SEEDS, *[f"{d} 天" for d in DAYS]],
                   [[k, *[f"{z[task]:+.4f}" for g in ("by_seed", "by_days") for z in r[g].values()]]
                    for k, r in effects.items()])
    lines.extend(["逐场非空 FFPM 只平均该场有增长真值的日期。21890502 只有 D1，"
                  "因而不能直接对七场的非空分数求均值得到主指标。删一场复核固定原检查点，"
                  "每次按余下火场重算每日分母。下列范围只能描述单场影响。", ""])
    for task, label in (("positive_ffpm", "非空 FFPM"), ("ffpm", "FFPM"), ("composite", "综合")):
        def event_row(k, r):
            a = [z[task] for z in r["omit_one_event"].values()]
            return [k, *[f"{g[task]:+.4f}" for g in r["by_event"].values()],
                    "/".join(map(str, r[task+"_sign"])), f"[{min(a):+.4f}, {max(a):+.4f}]"]
        base.table(lines, [label+" 差", *FIRES, "正/平/负", "删一场范围"],
                   [event_row(k, r) for k, r in effects.items()])
    lines.extend(["七个开发事件被反复用于模型选择，种子曾筛选，"
                  "[部分开发图幅与训练区局部重合](../wildfire_night_20261215/OVERLAP.md)。"
                  "结果只作探索性证据。各组同参数量并不保证相同的有效自由度或计算量。"
                  "时长与种子共享火场，不能视为新的独立样本。", ""])
    return decision, "\n".join(lines), export(rows, effects)


def main(v=30):
    require(v == 30, "V30 only")
    plans = {k: base.read(base.folder(k)/"plan.json") for k in (8, 11, 30)}
    out = base.folder(v)
    require(len(list((out/"val").glob("*.json"))) == 90, "Expected 90 new validation files")
    records = {}
    for version, kind in MODELS.values():
        records.update(prior.source(version, kind))
    result, report, scores = render(plans, records)
    for name, value in (("scores.csv", scores), ("report_zh.md", report),
                        ("decision.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        dest = out/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(value.encode("utf8"))
        tmp.replace(dest)
    print("V30 verified 90 new, 18 V8 Message and 18 V11 Local development records.")
    return result


def self_test():
    plans = {v: base.read(base.folder(v)/"plan.json") for v in (8, 11)}
    p = plans[30] = deepcopy(plans[8])
    p.update(version=30, reference=plans[8]["id"], arms=ARMS, params=330491, trainable=330491,
             rows=[base.row(k, s, "arrival") for k in ARMS for s in SEEDS])
    del p["files"]["worker_v8.py"]
    for module in ("worker_v30.py", "universal_v30.py"):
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
                if k == "coupled":
                    x[0, 2] = [70, 0, 30]
                    x[2, 3] = [30, 0, 70]
                    if s == 42 and d == 10:
                        x[1, 3] = [0, 9, 0]
                if k == "source":
                    x[0, 2] = [35, 0, 65]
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
    np.testing.assert_allclose(result["effects"]["加权交互"]["overall"]["positive_ffpm"], 2)
    np.testing.assert_allclose(delta["by_seed_days"]["42_10"]["ffpm"], 0, atol=1e-10)
    np.testing.assert_allclose(delta["by_days"]["10"]["empty_fp"], 9)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[1]]["positive_ffpm"], 100/30)
    np.testing.assert_allclose(delta["omit_one_event"][FIRES[0]]["positive_ffpm"], 1.2)
    np.testing.assert_allclose(delta["pooled"]["positive_ffpm"], 3)
    np.testing.assert_allclose(delta["pooled"]["d2"], 100*30*18/(600*18+9))
    require(delta["ffpm_sign"] == [2, 4, 1] and delta["positive_ffpm_sign"] == [2, 5, 0], "Event signs")
    require("positive_d2_5" not in delta["by_event"][FIRES[1]] and "非空" in md, "Missing positive leads")
    require(len(list(csv.reader(io.StringIO(csv_text)))) == 1+(len(MODELS)+len(EFFECTS))*43, "CSV panels")
    bad = 30, "node", 42, 10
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
    print("V30 synthetic checks passed: 126 records, 13 contrasts, 860 CSV rows and ten corruptions.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()
