"""Fixed five-seed study. Local, count-only reporting, no ranking or selection.

Call generate(out, plan, records) with the *cumulative* set of records read by
the collector. Each model contributes one observation for each combination of
fold, seed and history. The three specialist models supply disjoint channels.
"""
import csv
import io
from pathlib import Path
import re

import numpy as np


SEEDS = (1001, 1002, 1003, 1004, 1005)
DAYS = (10, 8, 5, 3, 2, 1)
N_BOOT = 5000
BOOT_SEED = 20261215
SPLITS = {"oof": "空间分组折外", "val": "原七场开发集"}
SPECIAL = {"v6_review.af": slice(0, 1), "v6_review.ba": slice(1, 2),
           "v6_review.front": slice(2, 7)}
SEPARATE = "Separate"
SWIN_SPECIAL = {k.replace("v6_review.", "swin_pair."): s for k,s in SPECIAL.items()}
SWIN_PAIR = ("Swin Unified", "Swin Separate")
EXTERNAL = {"ts3d.swin3d":"SwinUNETR-3D","ts3d.unet3d":"U-Net-3D",
            "ts3d.attunet3d":"Attention U-Net-3D","ts3d.unetr3d":"UNETR-3D",
            "v6_review.unet":"U-Net 2D","v6_review.swinunetr":"SwinUNETR 2D",
            "v6_review.convlstm":"ConvLSTM"}
PAIRS = (
    ("v6.space", "v6.self"),
    *(("v6.space",k) for k in EXTERNAL),
    ("v6.space","v6.plain"),
    ("v6.space","v6_review.pool"),
    ("v6.space","v6_review.conv"),
    ("v8.message", "v8.point"),
    ("v23.fire", "v23.node"),
    ("v23.fire", "v11.local"),
    ("v30.source", "v30.uniform"),
    ("v8.message", "v33.uniform"),
    ("v6_review.noarrival", SEPARATE),
)
CHANNELS = ("af", "ba", "d1", "d2", "d3", "d4", "d5")
CI_METRICS = ("nonempty_ba", "nonempty_af", "nonempty_ffpm", "nonempty_composite",
              "alarm_rate", "legacy_ffpm", "legacy_composite")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def is_swin(plan):
    return plan.get("study") == "swin_pair"


def comparisons(plan):
    return (SWIN_PAIR,) if is_swin(plan) else PAIRS


def divide(a, b, default=np.nan):
    a = np.asarray(a, dtype=float)
    return np.divide(a, b, out=np.full_like(a, default), where=np.asarray(b) > 0)


def compute_metrics(legacy, nonempty, zero, alarms):
    """Each input is a single summary vector or a stack of bootstrap vectors."""
    result = {}
    for prefix, values in (("nonempty", nonempty), ("legacy", legacy), ("zero", zero)):
        fields = dict(zip(CHANNELS, np.moveaxis(values, -1, 0)))
        fields["ffpm"] = values[..., 2:].mean(-1)
        fields["d2_5"] = values[..., 3:].mean(-1)
        fields["composite"] = (fields["af"] + fields["ba"] + fields["ffpm"]) / 3
        result.update({prefix + "_" + field: v for field, v in fields.items()})
    result["alarm_rate"] = alarms
    return result


def variables(x):
    # x axes: seeds, input histories, fires, seven output channels, TP/FP/FN.
    tp, fp, fn = np.moveaxis(x, -1, 0)
    union = x.sum(-1)
    actual = tp + fn
    require((actual == actual[0, 0]).all(), "Label support varies across histories or seeds")
    present = actual[0, 0] > 0
    zero = 100 * divide(tp, union, 0)
    legacy = zero + 100 * (union == 0)
    alarms = fp[..., 2:][..., ~present[:, 2:]]
    return legacy, zero, present, alarms


def summary(x):
    """All histories share ground truth. Every fire has equal weight per lead."""
    legacy, zero, present, alarms = variables(x)
    nonempty = divide(zero.mean((0, 1)).sum(0), present.sum(0))
    result = compute_metrics(legacy.mean((0, 1, 2)), nonempty, zero.mean((0, 1, 2)),
                             100 * divide(np.count_nonzero(alarms), alarms.size))
    result.update(empty_groups=alarms.size, alarm_groups=np.count_nonzero(alarms),
                  alarm_pixels=int(alarms.sum()), fires=len(present))
    result.update({"positive_fires_" + key: int(n) for key,n in zip(CHANNELS, present.sum(0))})
    for j, lead in enumerate(CHANNELS[2:], 2):
        fp = x[:, :, ~present[:, j], j, 1]
        result[lead+"_empty_groups"] = fp.size
        result[lead+"_alarm_groups"] = np.count_nonzero(fp)
        result[lead+"_alarm_pixels"] = int(fp.sum())
        result[lead+"_alarm_rate"] = 100 * divide(np.count_nonzero(fp), fp.size)
    return result


class Bootstrap:
    """Paired crossed bootstrap of spatial clusters, fires within them, and seeds.

    Every copy of a sampled cluster gets an independent fire draw of the
    cluster's original size. Thus the number of fires can vary by replicate.
    One set of seed draws is shared across all folds and fires in a replicate.
    """
    def __init__(self, ids, components, draws=N_BOOT, random_seed=BOOT_SEED):
        require(len(set(ids)) == len(ids) and all(components) and
                sorted(sum(components, [])) == sorted(ids), "Invalid bootstrap partition")
        rng = np.random.default_rng(random_seed)
        c = len(components)
        chosen = rng.integers(c, size=(draws, c))
        fire = np.zeros((draws, len(ids)), dtype=int)
        for i, block in enumerate(components):
            replicates = np.nonzero(chosen == i)[0]
            index = np.array([ids.index(e) for e in block])
            local = rng.choice(index, size=(len(replicates), len(block)), replace=True)
            np.add.at(fire, (replicates[:, None], local), 1)
        n = len(SEEDS)
        seeds = rng.multinomial(n, np.full(n, 1/n), size=draws)
        self.fire = fire
        self.seeds = seeds
        self.weights = (seeds[:, :, None] * fire[:, None, :]).astype(float)
        self.den = self.weights.sum((1, 2))

    def scores(self, x):
        legacy, zero, present, _ = variables(x)
        require(x.shape[:3] == (len(SEEDS), len(DAYS), self.fire.shape[1]), "Bootstrap input shape")
        # Average the six histories within a matched checkpoint before resampling.
        def weighted(values):
            return np.einsum("bse,sec->bc", self.weights, values.mean(1))
        old, z = weighted(legacy), weighted(zero)
        positives = len(SEEDS) * np.einsum("be,ec->bc", self.fire, present)
        empty = 5 * self.den - positives[:, 2:].sum(axis=1)
        flags = (x[..., 2:, 1] > 0) & ~present[:, 2:]
        reported = np.einsum("bse,se->b", self.weights, flags.sum(-1).mean(1))
        rate = 100 * divide(reported, empty)
        all_metrics = compute_metrics(old / self.den[:, None], divide(z, positives),
                                      z / self.den[:, None], rate)
        return {k: all_metrics[k] for k in CI_METRICS}


def interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return np.nan, np.nan, 0
    lo, hi = np.quantile(finite, [.025, .975])
    return lo, hi, len(finite)


def plan_info(plan):
    require(tuple(plan["seeds"]) == SEEDS and tuple(plan["days"]) == DAYS, "Unexpected seed or history grid")
    require(bool(plan["id"]), "Missing plan id")
    folds, dev, components = plan["folds"], plan["dev"], plan["components"]
    require(len(folds) == 5 and all(len(f) == 8 for f in folds), "Expected five folds of eight")
    ids = sum(folds, [])
    require(len(set(ids)) == 40 and len(set(dev)) == len(dev) == 7 and not set(ids).intersection(dev),
            "Expected 40 fold events disjoint from 7 development events")
    require(len(components) == 24 and sorted(sum(components, [])) == sorted(ids) and
            all(block and any(set(block) <= set(f) for f in folds) for block in components),
            "Invalid or split geographic components")
    models = {m["key"]: m for m in plan["models"]}
    require(bool(models) and len(models) == len(plan["models"]) and SEPARATE not in models, "Invalid models")
    if is_swin(plan):
        require(set(models) == {"swin_pair.noarrival", *SWIN_SPECIAL}, "Require all four Swin arms")
        return models, {SWIN_PAIR[0]: ("swin_pair.noarrival",), SWIN_PAIR[1]: tuple(SWIN_SPECIAL)}
    require(not any(k.startswith("swin_pair.") for k in models), "Missing Swin pair study label")
    require(not set(SPECIAL).intersection(models) or all(k in models for k in SPECIAL),
            "Require all three separate models")
    systems = {}
    for k in models:
        if k in SPECIAL:
            systems[SEPARATE] = tuple(SPECIAL)
        else:
            systems[k] = (k,)
    return models, systems


def collect(plan, models, records):
    """Refuse duplicates, unexpected events, missing active channels or changing weights."""
    stamps, truth, data, calibration = {}, {}, {}, {}
    special = SWIN_SPECIAL if is_swin(plan) else SPECIAL
    for rec in records:
        key = rec["model"]
        fold, seed, day = rec["fold"], rec["seed"], rec["days"]
        tag = (key, fold, seed, day)
        require(rec["id"] == plan["id"] and key in models and type(fold) is int and -1 <= fold < 5 and
                seed in SEEDS and day in DAYS, f"Unplanned record {tag}")
        require(tag not in data and rec["split"] == ("val" if fold == -1 else "oof"), f"Duplicate/split {tag}")
        require(rec["epoch"] == models[key]["epochs"], f"Not final epoch {tag}")
        stamp = rec["run_id"], rec["checkpoint_sha256"], rec["epoch"]
        require(stamp[0] and re.fullmatch(r"[0-9a-f]{64}", stamp[1]) and
                stamps.setdefault(tag[:-1], stamp) == stamp, f"Inconsistent checkpoint {tag}")
        if key == "v9.focus" or models[key].get("calibration"):
            require(rec["epoch"] == 16 and calibration.setdefault((fold,seed), stamp[1]) == stamp[1],
                    f"Calibration does not use matched V9 Focus {tag}")
        events = plan["dev"] if fold == -1 else plan["folds"][fold]
        require(set(rec["event_counts"]) == set(events), f"Wrong events {tag}")
        active = special.get(key, slice(0,7))
        vals = [rec["event_counts"][e] for e in events]
        require(all(len(v) == 7 for v in vals), f"Expected seven channels {tag}")
        x = np.asarray([v[active] for v in vals])
        require(x.shape == (len(events), active.stop-active.start, 3) and x.dtype.kind in "iu" and
                (x >= 0).all() and (x <= 2**31-1).all(), f"Invalid counts {tag}")
        x = x.astype(np.int64, copy=False)
        for e, counts in zip(events, x):
            if "truth" in plan:
                support, limits = plan["truth"][e]
                require((counts[:,0]+counts[:,2]).tolist() == support[active] and
                        (counts.sum(1) <= np.asarray(limits[active])).all(),
                        f"Invalid support or effective area {tag} {e}")
            for c, n in enumerate(counts[:, 0] + counts[:, 2], active.start):
                require(truth.setdefault((e,c), n) == n, f"Inconsistent label counts {tag} {e} {c}")
        data[tag] = x
    return data


def assemble(data, keys, folds):
    def record(fold, seed, day):
        return np.concatenate([data[k, fold, seed, day] for k in keys], axis=1)
    x = np.asarray([[np.concatenate([record(f,s,d) for f in folds], axis=0)
                     for d in DAYS] for s in SEEDS])
    require(x.shape == (5, 6, 7 if folds == [-1] else 40, 7, 3), "Reconstruction error")
    return x


def fmt(x, signed=False):
    if x is None or not np.isfinite(x):
        return "—"
    if abs(x) < .00005:
        return "0.0000"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def table(lines, headings, rows):
    for row in (headings, ["---"]*len(headings), *rows):
        require(len(row) == len(headings), "Wrong column count")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def csv_text(rows, empty_header=()):
    fields = list(dict.fromkeys([*empty_header, *(k for row in rows for k in row)]))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "" if isinstance(v, (float,np.floating)) and not np.isfinite(v) else v
                         for k,v in row.items()})
    return buf.getvalue()


def ci_string(lo, hi):
    return "—" if not np.isfinite(lo) else f"[{fmt(lo)}, {fmt(hi)}]"


def report_split(lines, plan, split, systems, data, files):
    grouped = split == "oof"
    swin = is_swin(plan)
    primary, other = ("nonempty_composite","nonempty_ba") if swin else ("nonempty_ba","nonempty_composite")
    label = "综合" if swin else "BA"
    titles = {"nonempty_af":"非空 AF","nonempty_ba":"非空 BA","nonempty_ffpm":"非空 FFPM",
              "alarm_rate":"空组误报率","nonempty_composite":"非空综合"}
    extra = (("nonempty_af","nonempty_ba","nonempty_ffpm","alarm_rate") if swin else
             ("nonempty_af","nonempty_ffpm","alarm_rate","nonempty_composite"))
    folds = list(range(5)) if grouped else [-1]
    ids = sum(plan["folds"], []) if grouped else plan["dev"]
    blocks = plan["components"] if grouped else [[e] for e in ids]
    scores, samples = {}, {}
    body, by_seed, differences = [], [], []
    sampler = None
    for name, keys in systems.items():
        meta = dict(plan=plan["id"], split=split, model=name)
        expected = len(keys)*len(folds)*len(SEEDS)*len(DAYS)
        missing = {s:0 for s in SEEDS}
        for k in keys:
            for fold in folds:
                for s in SEEDS:
                    lack = [d for d in DAYS if (k,fold,s,d) not in data]
                    if lack:
                        missing[s] += len(lack)
                        files["incomplete"].append(dict(**meta, source=k, fold=fold, seed=s,
                                                        missing_days=" ".join(map(str,lack))))
        have = expected - sum(missing.values())
        finished = sum(n == 0 for n in missing.values())
        status = "complete" if have == expected else ("partial" if have else "pending")
        row = dict(**meta, status=status, received=have, expected=expected, complete_seeds=finished)
        files["overall"].append(row)
        if have < expected:
            body.append([name, f"{have}/{expected}", f"{finished}/5", *(["—"]*9)])
            by_seed.append([name, *(["—"]*6)])
            continue
        x = assemble(data,keys,folds)
        result = scores[name] = summary(x)
        if sampler is None:
            sampler = Bootstrap(ids,blocks,random_seed=BOOT_SEED+(not grouped))
        samples[name] = sampler.scores(x)
        row.update(result)
        for key, arr in samples[name].items():
            row[key+"_lo"], row[key+"_hi"], row[key+"_n_boot"] = interval(arr)
        seed_rows = []
        for i,s in enumerate(SEEDS):
            sr = summary(x[i:i+1])
            seed_rows.append(sr)
            files["seed_scores"].append(dict(**meta, seed=s, **sr))
        for j,d in enumerate(DAYS):
            for i,s in enumerate((*SEEDS, "all")):
                part = x[:, j:j+1] if s == "all" else x[i:i+1, j:j+1]
                files["history_scores"].append(dict(**meta, input_days=d, seed=s, **summary(part)))
        for key in CI_METRICS:
            values = [sr[key] for sr in seed_rows]
            np.testing.assert_allclose(np.mean(values), result[key], atol=1.e-10, rtol=0, equal_nan=True)
            row[key+"_seed_sd"] = np.std(values,ddof=1)
        alarm = f"{row['alarm_groups']}/{row['empty_groups']}"
        body.append([name, f"{have}/{expected}", "5/5", fmt(row[primary]),
                     ci_string(row[primary+"_lo"], row[primary+"_hi"]), fmt(row["nonempty_af"]),
                     fmt(row["nonempty_ffpm"]), f"{fmt(row['alarm_rate'])} ({alarm})",
                     fmt(row[other]), fmt(row["zero_composite"]),
                     fmt(row["legacy_composite"]), fmt(row["legacy_ffpm"])])
        by_seed.append([name,*[fmt(sr[primary]) for sr in seed_rows], fmt(row[primary+"_seed_sd"])])

    for a,b in comparisons(plan):
        if a not in systems or b not in systems:
            continue
        if a not in scores or b not in scores:
            differences.append([a+" − "+b, *(["—"]*6)])
            continue
        effects = {}
        for k in CI_METRICS:
            # Subtract matched replicates, not the endpoints of individual intervals.
            delta = scores[a][k] - scores[b][k]
            lo,hi,n = interval(samples[a][k]-samples[b][k])
            effects[k] = delta,lo,hi
            files["comparisons"].append(dict(plan=plan["id"], split=split, left=a,right=b,metric=k,
                                              estimate=delta,lo=lo,hi=hi,n_boot=n))
        point,low,high = effects[primary]
        differences.append([a+" − "+b, fmt(point,True), ci_string(low,high),
                            *[fmt(effects[k][0],True) for k in extra]])
    lines.extend([f"## {SPLITS[split]}","","每场只在所属的评估折计分。五折共 40 场、24 个地理关联分量。"
                  if grouped else "仅供开发流程核查。七场与上表的评估火场、训练方案不同，不能混合计分。", ""])
    if "truth" in plan:
        present = np.asarray([plan["truth"][e][0] for e in ids])[:, 2:] > 0
        n = int((~present).sum()) * len(SEEDS) * len(DAYS)
        lines.extend([f"计分参照由计划中各场真值的正例数直接计算。五种子和六时长共有 {n} 个零增长组。"
                      f"若每次预测都没有新增，原 FFPM 为 {100*(~present).mean():.4f}%，"
                      f"非空 FFPM 为 {fmt(0 if present.any(0).all() else None)}%，"
                      f"空组误报率为 {fmt(0 if n else None)}%。该参照无需训练，未计入系统数。", ""])
    table(lines, ["系统","记录","完整种子",titles[primary],label+" 的 95% 区间","非空 AF","非空 FFPM",
                  "空组误报率与组数",titles[other],"空并集计 0 综合","原综合","原 FFPM"], body)
    lines.extend(["### 五个种子的"+titles[primary]+" IoU",""])
    table(lines, ["系统",*SEEDS,"种子样本标准差"], by_seed)
    if differences:
        lines.extend(["### 配对比较，差值单位为百分点", "",
                      "两侧均为 SwinUNETR-3D，采用 BCE + Dice，均不使用 arrival。"
                      "Swin Unified 训练一个三任务模型，Swin Separate 分别训练 AF、BA 和 FFPM，"
                      "每个模型的轮次相同，整套系统的训练计算量不同。" if swin else
                      "v6.space 为 Unified Graph。ts3d.swin3d 为 Unified SwinUNETR-3D，"
                      "它在旧三种子六时长测试中为综合 IoU 最高的外部基线。七种外部基线都采用联合训练，"
                      "下表列出相同 arrival 配方的系统差，不能据此单独归因于联合训练或图结构。"
                      "无 arrival 的 v6_review.noarrival 对 Separate 则比较同一图骨干的联合与独立训练。","",
                      "前者减后者。误报率差为负表示有误报的空组比例减少。"
                      "配对两端需各自收齐五个种子。其余指标区间见 [配对表](comparisons.csv)。", ""])
        table(lines, ["对照",titles[primary],label+" 差的 95% 区间",*[titles[k] for k in extra]], differences)
    return len(scores)


def seed_progress(plan, models, data):
    rows = []
    for key,m in models.items():
        counts = []
        for s in SEEDS:
            n = [sum((key,f,s,d) in data for d in DAYS) for f in [*range(5),-1]]
            counts.append(sum(n))
            rows.append(dict(plan=plan["id"], model=key, seed=s, epoch=m["epochs"],
                             calibration=int(bool(m.get("calibration"))), oof_records=sum(n[:5]),
                             val_records=n[5], received=sum(n), expected=36, complete=int(sum(n)==36),
                             **{f"oof_f{i}": val for i,val in enumerate(n[:5])}))
        require(sum(counts) <= 180, "Excess records")
    require(sum(r["received"] for r in rows) == len(data), "Progress count")
    return rows


def render(plan, records):
    """Build a cumulative snapshot without file I/O."""
    models, systems = plan_info(plan)
    data = collect(plan, models, records)
    expected = len(models) * len(SEEDS) * len(DAYS) * (1+len(plan["folds"]))
    files = {n:[] for n in ("overall","seed_scores","history_scores","comparisons","incomplete")}
    files["progress"] = seed_progress(plan,models,data)
    lines = []
    complete = {split: report_split(lines,plan,split,systems,data,files) for split in SPLITS}
    require(expected-len(data) == sum(len(x["missing_days"].split()) for x in files["incomplete"]),
            "Missing record total")
    swin = is_swin(plan)
    intro = ("**补充主比较为空间分组折外的 Swin Unified 减 Swin Separate，主指标为非空综合 IoU。** "
             "主表中的 ts3d.swin3d 使用 arrival，未纳入此配对。"
             if swin else
             "**预定主比较为空间分组折外的 v6.space 减 v6.self，指标为火场等权的非空 BA IoU。** "
             "其余对照和综合分用于描述。")
    links = ("[补充交互表](index.html) · [返回五种子主表](../REPORT.md) · [主表交互版](../index.html)"
             if swin else
             "[交互总表](index.html) · [每次训练的 GPU、批量与末轮权重摘要](fits.csv) · "
             "[事先确定的实验方案](PROTOCOL.md) · [资源记录](RESOURCE_NOTE.md)\n\n"
             "[SwinUNETR-3D 联合与独立训练补充表](swin_pair/REPORT.md) · [补充表交互版](swin_pair/index.html)")
    sources = ("Swin Unified 对应 swin_pair.noarrival。Swin Separate" if swin else
               "V10 与 V11 是 V9 Focus 同折同种子第 16 轮的校准结果，不另计为训练。Separate")
    lines = ["# SwinUNETR-3D 联合与独立训练补充表" if swin else "# 五种子实验总表","",
             f"计划 `{plan['id']}`，{len(models)} 个记录来源，合计 {len(systems)} 个系统。"
             f"已核对 {len(data):,}/{expected:,} 条记录。"
             f"空间分组完整 {complete['oof']}/{len(systems)} 个系统，"
             f"原七场完整 {complete['val']}/{len(systems)} 个系统。", "",
             intro +
             "IoU 与误报率为百分数，差值为百分点。表按计划顺序排列，不按表现筛选。"
             "只用固定末轮，五个种子各自覆盖全部火场和六种历史长度后才报告分数。"
             "破折号表示尚未收齐记录或该项分母为零。", "",
             "[总表](overall.csv) · [五种子各项分数](seed_scores.csv) · [各历史长度及预测日](history_scores.csv) · "
             "[配对置信区间](comparisons.csv) · [逐来源与种子进度](progress.csv) · [缺失记录](incomplete.csv)", "",
             links, "",
             *lines,"## 计分与不确定性", "",
             "- 每条记录包括一个模型、折、种子和历史长度。空间分组每折保留 8 场评估和 8 场内层事件，"
             "24 场训练，固定末轮不依赖内层评估。原七场用于评估由全部 40 场训练的模型。"
             "每个来源共 180 条，空间折外 150 条、"
             f"原七场 30 条。{sources} 从三个独立专项中各取对应的输出，"
             "记录数为单模型的三倍。未参与任务的占位通道不计分。",
             "- 每场先合并截止日的 TP、FP、FN，再算 IoU。每个预测日分别对有真实新增的火场等权，"
             "最后对 D1 至 D5 等权得到非空 FFPM。AF 与 BA 也分别限于真值非空的火场。"
             "不同通道的非空分母可以不同。综合将 AF、BA、FFPM 三项等权，"
             "10、8、5、3、2、1 天及五种子等权" + ("。" if swin else "，综合仅作描述。"),
             "- 原口径把空并集计为 1。零分口径保持相同分母且给空并集 0 分。"
             "非空口径剔除当日没有真值正例的火场。三种结果在 CSV 中分别以 legacy、zero、nonempty 标注。",
             "- 空组按火场、预测日、历史长度、种子定义。真值无新增且有至少一个误报像素即计误报。"
             "分母是全部无新增组数，组间有重复观测。alarm_pixels 是这些组的误报像素次数。",
             f"- 采用 {N_BOOT:,} 次配对分层 bootstrap，随机数种子为空间分组 {BOOT_SEED}、"
             f"原七场 {BOOT_SEED+1}。空间分组按分量有放回重抽，再在每次抽到的分量内按原场数有放回重抽。"
             "七场直接按火场重抽。五个训练种子另行有放回重抽，与所得火场交叉组合。"
             "模型间共用抽样，六时长与五个预测日始终保留。每次重算分母，"
             "取有效重抽值的第 2.5 与 97.5 百分位，配对区间直接取每次差值的分位数。",
             "- 某次重抽若一项所需分母为零，不用于该项区间，CSV 的 n_boot 标记有效次数。"
             "区间依赖现有模型与分组，没有重训或多重比较校正。训练池重叠且开发样本已使用多次，"
             "不能据此认定独立外部泛化。", ""]
    fields = list(summary(np.ones((1,1,1,7,3),dtype=np.int64)))
    ci_fields = [k+suffix for k in CI_METRICS for suffix in ("_lo","_hi","_n_boot","_seed_sd")]
    default_headers = {
        "overall": ("plan","split","model","status","received","expected","complete_seeds",*fields,*ci_fields),
        "seed_scores": ("plan","split","model","seed",*fields),
        "history_scores": ("plan","split","model","input_days","seed",*fields),
        "comparisons": ("plan","split","left","right","metric","estimate","lo","hi","n_boot"),
        "incomplete": ("plan","split","model","source","fold","seed","missing_days")}
    reports = {k+".csv":csv_text(rows,default_headers.get(k,())) for k,rows in files.items()}
    reports["REPORT.md"] = "\n".join(lines)
    return reports, dict(received=len(data), expected=expected, systems=len(systems), **complete)


def generate(out, plan, records):
    """Write a complete progress snapshot, including missing model/seed cells."""
    reports, status = render(plan,records)
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    for name, body in reports.items():
        path = dest/name
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_bytes(body.encode("utf8"))
        tmp.replace(path)
    return status
