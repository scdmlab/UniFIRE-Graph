"""Paired V6/V8 arrival ablation on the original seven development fires.

The command line defaults to the complete V24 report. --self-test uses only
the V6/V8 development counts and creates perturbed controls in memory.
"""
import argparse
import csv
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "outputs"
REVIEW = "6_review"
OLD = {6: "e808e98cf344cbd2", 8: "364a5abc868afca6", REVIEW: "54a173fa5fa91499"}
MODELS = {"self": 6, "space": 6, "point": 8, "message": 8}
DAYS = [10, 8, 5, 3, 2, 1]
SEEDS = [42, 43, 45]
FIRES = ["20899673", "21890502", "22141596", "24332704", "24332764", "24332939", "24461328"]
METRICS = ["composite", "af", "ba", "ffpm", "positive_ffpm", *[f"d{i}" for i in range(1, 6)],
           *[f"positive_d{i}" for i in range(1, 6)], "empty_fp"]


def folder(v):
    return ROOT / f"unified_wildfire_v{v}"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(plan):
    body = {k: v for k, v in plan.items() if k not in ("id", "plan_id")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def row(kind, seed, physics):
    return dict(kind=kind, seed=seed, run_id=f"{seed}_{kind}", aug="d4", base="bce_dice", physics=physics)


def off_source(k):
    return (REVIEW, "noarrival") if k=="space" else (24,k)


def validate_plans(plans):
    for v, p in plans.items():
        require(p["id"] == p["plan_id"] == identity(p) == OLD.get(v, p["id"]), f"V{v} fingerprint")
        require((p["seeds"], p["days"], p["epochs"], p["schedule"], p["validate_every"], p["lr"])
                == (SEEDS, DAYS, 40, [10, 10, 8, 5, 3, 2, 1], 2, .0006), f"V{v} schedule")
        require(p["original"] == plans[8]["original"], f"V{v} data fingerprint")
        if v == 24:
            require(len(p["rows"]) == 9 and p["version"] == 24, "V24 plan rows")
            require(p["references"]=={str(k):v for k,v in OLD.items()}, "Unexpected V24 source plan")
            require({"worker_v24.py", "universal_v24.py"} <= p["files"].keys(), "V24 dispatcher and worker")
        if v==REVIEW:
            require(p["reference"]==OLD[6], "V6 review source")
        for k, old in MODELS.items():
            disabled,kind=off_source(k)
            if v in (old,disabled):
                for s in SEEDS:
                    expected=row(k,s,"arrival") if v==old else row(kind,s,"none")
                    require(expected in p["rows"], f"V{v} {s} {k} plan")
        for name, digest in p["files"].items():
            require(re.fullmatch("[a-f0-9]{64}", digest), f"Bad digest {name}")
            if (v in (6,8) and name!=f"worker_v{v}.py") or (v==REVIEW and name in plans[6]["files"]):
                require(plans[24]["files"].get(name) == digest, f"V{v} changed source {name}")


def source(v):
    kinds = [k for k in MODELS if v in (off_source(k)[0], MODELS[k])]
    records = {}
    for k in kinds:
        for s in SEEDS:
            for d in DAYS:
                kind=off_source(k)[1] if v==REVIEW else k
                records[v, k, s, d] = read(folder(v) / "val" / f"{s}_{kind}_{d:02d}.json")
    return records


def iou(x):
    union = x.sum(-1)
    return np.divide(x[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0)


def composite(y):
    return (y[..., 0] + y[..., 1] + y[..., 2:].mean(-1)) / 3


def validate(plans, records):
    validate_plans(plans)
    require(len(records) == 144, "Require 54 new and 90 reference development records")
    data, provenance, truth, digests = {}, {}, None, set()
    for k, old in MODELS.items():
        for v, loss in [(old, "arrival"), (off_source(k)[0], "none")]:
            name = f"V{old} {k} {loss}"
            x = data[name] = np.zeros((3, 6, 7, 7, 3), dtype=np.int64)
            provenance[name] = {}
            for j, s in enumerate(SEEDS):
                expected = dict(row(off_source(k)[1] if v==REVIEW else k, s, loss), id=plans[v]["id"], split="val")
                stamps = set()
                for i, d in enumerate(DAYS):
                    r = records[v, k, s, d]
                    tag = f"{name}, {s}, {d}"
                    require(all(r[key] == val for key, val in expected.items()) and r["days"] == d, tag)
                    if v==REVIEW:
                        require(r["task_score"]==r["score"] and r["params"]==324007,tag+" specialist or shape mismatch")
                    require(sorted(r["event_counts"]) == FIRES, tag + " fire IDs")
                    a = np.array([r["event_counts"][e] for e in FIRES])
                    require(a.shape == (7, 7, 3) and a.dtype.kind in "iu" and (a >= 0).all(), tag + " counts")
                    support = a[..., 0] + a[..., 2]
                    if truth is None:
                        truth = support
                    require(np.array_equal(truth, support), tag + " changed truth")
                    x[j, i] = a
                    mean = iou(a).mean(0)
                    np.testing.assert_allclose([*mean, composite(mean)], [*r["iou"], r["score"]],
                                               rtol=0, atol=1e-7, err_msg=tag)
                    stamps.add((r["checkpoint_sha256"], r["epoch"], r["selection_score"], r["gpu"]))
                require(len(stamps) == 1, f"{name}, {s} mismatched checkpoint")
                digest, epoch, selected, gpu = stamps.pop()
                require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in digests, f"{name} digest")
                digests.add(digest)
                require(type(epoch) is int and (epoch == 1 or epoch in range(2, 41, 2)), f"{name} epoch")
                require(re.fullmatch(r"NVIDIA A100(?:[- ][A-Za-z0-9-]+)?", gpu), f"{name} device")
                scores = composite(iou(x[j]).mean(1))
                np.testing.assert_allclose(.75*scores.mean() + .25*scores[0], selected, rtol=0, atol=1e-7)
                provenance[name][str(s)] = dict(sha256=digest, epoch=epoch, selection=selected, gpu=gpu,
                                                source=plans[v]["id"],run_id=expected["run_id"])
    require((truth > 0).sum(0).tolist() == [7, 7, 7, 6, 6, 6, 6], "Unexpected positive panel")
    return data, provenance, truth > 0


def contrasts():
    pairs = {}
    for k in ("space", "message", "self", "point"):
        name = f"V{MODELS[k]} {k}"
        pairs[name + " 开−关"] = {name+" arrival": 1, name+" none": -1}
    for v, left, right in ((6, "space", "self"), (8, "message", "point")):
        name = f"V{v} {left}−{right}"
        on, off = ({f"V{v} {left} {loss}": 1, f"V{v} {right} {loss}": -1}
                   for loss in ("arrival", "none"))
        pairs[name+" 开"] = on
        pairs[name+" 关"] = off
        pairs[f"V{v} 交互"] = {**on, **{k: -w for k, w in off.items()}}
    return pairs


def summarize(x, mask):
    # x has axes seed, duration, fire, channel, TP/FP/FN.
    y = iou(x)*100
    z = np.concatenate((composite(y)[..., None], y[..., :2], y[..., 2:].mean(-1, keepdims=True)), -1)
    pos = (y[..., 2:]*mask[:, 2:]).sum(-2)/mask[:, 2:].sum(0)
    empty = (x[..., 2:, 1]*~mask[:, 2:]).sum((-2, -1))
    m = np.concatenate((z.mean(-2), pos.mean(-1, keepdims=True), y[..., 2:].mean(-2),
                        pos, empty[..., None]), -1)
    return m, z.mean((0, 1))


def average(arr):
    values = arr.reshape(-1, len(METRICS))
    return dict(zip(METRICS, [*values[:, :-1].mean(0).tolist(), int(values[:, -1].sum())]))


def describe(metrics, fires):
    f = fires[:, 0]
    omitted = (f.sum()-f)/6
    return dict(overall=average(metrics), by_seed={str(s): average(metrics[i]) for i, s in enumerate(SEEDS)},
                by_days={str(d): average(metrics[:, i]) for i, d in enumerate(DAYS)},
                by_event={e: dict(zip(METRICS[:4], vals.tolist())) for e, vals in zip(FIRES, fires)},
                omit_one_event=[float(omitted.min()), float(omitted.max())])


def table(lines, cols, rows):
    lines.extend(["| "+" | ".join(map(str, row))+" |" for row in [cols, ["---"]*len(cols), *rows]])
    lines.append("")


def render(plans, records):
    data, stamps, mask = validate(plans, records)
    panels = {k: summarize(x, mask) for k, x in data.items()}
    rows = {k: describe(*pair) for k, pair in panels.items()}
    effects = {}
    for k, weights in contrasts().items():
        values, fires = (sum(w*panels[a][j] for a, w in weights.items()) for j in (0, 1))
        stats = describe(values, fires)
        f = fires[:, 0]
        stats.update(weights=weights, wins=int((f > 1e-10).sum()), losses=int((f < -1e-10).sum()),
                     ties=int((np.abs(f) <= 1e-10).sum()))
        effects[k] = stats
    decision = dict(id=plans[24]["id"], version=24, split="val", records=54, historical_records=90,
                    sources=OLD, units="IoU % and paired percentage points, empty_fp = pixel counts",
                    positive_events=mask.sum(0).tolist(), checkpoints=stamps, metrics=rows, effects=effects)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["type", "name", "group", "value", *METRICS])
    for category, items in (("metric", rows), ("contrast", effects)):
        for name, r in items.items():
            writer.writerow([category, name, "overall", "all", *r["overall"].values()])
            for key in ("by_seed", "by_days", "by_event"):
                for g, values in r[key].items():
                    writer.writerow([category, name, key, g, *[values.get(m, "") for m in METRICS]])
    empty_events = "、".join(np.array(FIRES)[(~mask[:, 2:]).any(1)])
    lines = ["# V24 首次到达约束消融", "",
             "只用原 7 场开发集。每个结构和损失组合训练 3 个种子，每个种子用同一检查点评估六个历史长度。"
             "V6 与 V8 的 arrival 组以及 V6 Space 关闭约束的组沿用历史训练，后者来自 V6 Review 的 noarrival。"
             "V24 只补训 Self、Point 和 Message 的 none 组。表中 V6、V8 表示结构来源。"
             "新增 54 份、复用 90 份验证记录，已核对数据与共同源码指纹、A100 设备、"
             "真值支持、计数、检查点和选模分数。每组独立按六时长均值的 75% 加 10 天的 25% 选模。", "",
             "arrival 在 BCE 与 Dice 之上加入首次到达、一致性和重复燃烧惩罚，"
             "也利用后续累积烧毁区标签进行训练。开关差同时包含这些监督和正则项，无法单独归因于物理机制。"
             "多轮开发复用这些火场，种子曾经筛选。以下仅作探索性对照。", "",
             "[计划](plan.json) · [指标与配对差](scores.csv) · [计数复核摘要和检查点](decision.json)", "",
             "## 按火场等权的验证 IoU（%）", "",
             "各场先汇总所有截止日的计数，空并集计 1。综合为 AF、BA、五日平均 FFPM 等权。"
             "非空 FFPM 每天仅纳入有新增的场次再平均，D1–D5 分别有 7、6、6、6、6 场。"
             f"零增长误报为 {empty_events} 的 D2–D5 误报像素次数，含重复观测。", ""]

    def numbers(r, sign=False):
        fmt = "+.4f" if sign else ".4f"
        return [*[format(r["overall"][k], fmt) for k in METRICS[:5]],
                format(r["by_days"]["10"]["composite"], fmt), f"{r['overall']['empty_fp']:+d}" if sign
                else str(r["overall"]["empty_fp"])]

    cols = ["综合", "AF", "BA", "FFPM", "非空 FFPM", "10 天综合", "零增长误报"]
    table(lines, ["结构与损失", *cols, "轮次 42/43/45"],
          [[k, *numbers(r), "/".join(str(stamps[k][str(s)]["epoch"]) for s in SEEDS)] for k, r in rows.items()])
    lines.extend(["## 配对差（百分点）", "",
                  "主对照为前两行的开减关。正值表示 IoU 上升，误报差为负代表减少。"
                  "图差在同一代、同一损失内计算。V8 两组都保留 V6 空间处理，仅改变每日分支的图块间消息。"
                  "交互等于开启约束的图差减去关闭时的图差。", ""])
    table(lines, ["对照", *cols], [[k, *numbers(r, True)] for k, r in effects.items()])
    lines.extend(["## 有真实增长时的逐日 IoU 与差值", ""])
    table(lines, ["模型或对照", *[f"D{i}" for i in range(1, 6)]],
          [[k, *[format(r["overall"][f"positive_d{i}"], "+.4f" if k in effects else ".4f")
                 for i in range(1, 6)]] for k, r in {**rows, **effects}.items()])
    lines.extend(["## 综合差的方向与稳定性（百分点）", ""])
    table(lines, ["对照", *SEEDS, *[f"{d} 天" for d in DAYS]],
          [[k, *[f"{g['composite']:+.4f}" for key in ("by_seed", "by_days") for g in r[key].values()]]
           for k, r in effects.items()])
    lines.extend(["保持原模型与权重不变，轮流去掉一场火灾，给出剩余六场平均差的范围。"
                  "这是单场影响诊断，不能用作独立置信区间。", ""])
    table(lines, ["对照", *FIRES, "正/平/负", "剔除一场"],
          [[k, *[f"{g['composite']:+.4f}" for g in r["by_event"].values()],
            f"{r['wins']}/{r['ties']}/{r['losses']}", "["+", ".join(f"{x:+.4f}" for x in r["omit_one_event"])+"]"]
           for k, r in effects.items()])
    return decision, "\n".join(lines), buf.getvalue()


def original():
    return {v: read(folder(v)/"plan.json") for v in OLD}, {**source(6), **source(8), **source(REVIEW)}


def self_test():
    plans, records = original()
    p = plans[24] = deepcopy(plans[8])
    p.update(version=24, references={str(k):v for k,v in OLD.items()},
             rows=[row(k, s, "none") for k in MODELS if k!="space" for s in SEEDS])
    del p["files"]["worker_v8.py"]
    p["files"].update({k: hashlib.sha256(k.encode()).hexdigest()
                       for k in ("worker_v24.py", "universal_v24.py")})
    p["id"] = p["plan_id"] = identity(p)
    for k, old in MODELS.items():
        if k=="space":
            continue
        for s in SEEDS:
            scores = []
            for d in DAYS:
                r = records[24, k, s, d] = deepcopy(records[old, k, s, d])
                r.update(id=p["id"], physics="none", checkpoint_sha256=hashlib.sha256(f"{k}{s}".encode()).hexdigest())
                r["event_counts"][FIRES[0]][0][1] += 1
                r["event_counts"][FIRES[1]][3][1] += 2
                mean = iou(np.array(list(r["event_counts"].values()))).mean(0)
                r["iou"], r["score"] = mean.tolist(), float(composite(mean))
                scores.append(r["score"])
            for d in DAYS:
                records[24, k, s, d]["selection_score"] = .75*np.mean(scores)+.25*scores[0]
    result, text, csv_text = render(plans, records)
    json.dumps(result, allow_nan=False)
    check = result["effects"]["V8 message 开−关"]["overall"]
    require(check["af"] > 0 and check["empty_fp"] == -36 and check["ba"] == check["positive_ffpm"] == 0,
            "Incorrect signs")
    require(len(result["effects"]) == 10 and "交互" in text and "by_event" in csv_text, "Missing comparisons")
    bad = 24, "point", 42, 10
    altered = deepcopy(records[bad]["event_counts"])
    altered[FIRES[0]][0][2] += 1
    for key, value in (("id", "?"), ("physics", "arrival"), ("epoch", 3), ("gpu", "3090"),
                       ("selection_score", .9), ("checkpoint_sha256", "b"*64), ("score", .9),
                       ("event_counts", {}), ("event_counts", altered), ("split", "other")):
        copy = dict(records)
        copy[bad] = dict(records[bad], **{key: value})
        try:
            validate(plans, copy)
        except (ValueError, AssertionError):
            continue
        raise RuntimeError("Accepted invalid " + key)
    print("In-memory validation passed for 144 records, ten contrasts and ten corrupted inputs.")


def main(version=24):
    require(version == 24, "V24 only")
    plans, records = original()
    out = folder(version)
    plans[24] = read(out/"plan.json")
    require(len(list((out/"val").glob("*.json"))) == 54, "Expected 54 development files")
    records.update(source(24))
    result, report, csv_text = render(plans, records)
    for name, value in (("scores.csv", csv_text), ("report_zh.md", report),
                        ("decision.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        dest = out/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(value.encode("utf8"))
        tmp.replace(dest)
    print("V24 verified 54 new and 90 reference validation records.")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()
