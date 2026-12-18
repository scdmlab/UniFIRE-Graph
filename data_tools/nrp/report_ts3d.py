"""Offline TS-SatFire backbone comparison under the shared V6 protocol.

Run after collection, including while runs are still in progress. Only display
a model's results when every planned seed, length and split has been verified.
"""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from report_review import checked_counts
from report_windows import CHANNELS, LENGTHS, OUTPUTS, ci, pct, read, signed, table


OUT = OUTPUTS / "unified_wildfire_ts3d"
REFS = {"space": "v6", "message": "v8", "local": "v11",
        "unet": "v6_review", "swinunetr": "v6_review"}
LABELS = {"space": "V6 Space", "message": "V8 Message", "local": "V11 Local",
          "unet": "U-Net 2D", "swinunetr": "SwinUNETR 2D",
          "unet3d": "U-Net 3D", "attunet3d": "Attention U-Net 3D",
          "unetr3d": "UNETR 3D", "swin3d": "SwinUNETR 3D"}
# Parameter counts of the three versions without params in raw records.
# Computed as sum(p.numel() for p in model.parameters()), including frozen layers.
SIZES = {"space": 324007, "message": 327971, "local": 329009}
SPLITS = ("val", "test")
PRIMARY = ("iou", "af", "ba", "d1", "front", "positive_front")
HEADS = ("综合", "AF", "BA", "D1", "FFPM", "非空 FFPM")


def label(kind):
    return LABELS.get(kind, kind)


def protocol(root):
    plan = read(root / "plan.json")
    seeds = tuple(plan["seeds"])
    kinds = tuple(dict.fromkeys(r["kind"] for r in plan["rows"]))
    if (not kinds or not seeds or len(set(seeds)) != len(seeds)
            or set(kinds).intersection(REFS) or len(plan["rows"]) != len(kinds)*len(seeds)
            or any(not re.fullmatch(r"[a-zA-Z0-9_]+", k) for k in kinds)):
        raise ValueError("Invalid set of new baselines or seeds")
    manifest = read(root.parent / "nrp_unified_wildfire_v1/input/manifest.json")
    cfg = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    original = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    protocols = {}
    for kind in (*REFS, *kinds):
        folder = root.parent / ("unified_wildfire_" + REFS[kind]) if kind in REFS else root
        p = read(folder / "plan.json") if kind in REFS else plan
        if (not p["id"] or p["original"] != original or tuple(p["days"]) != LENGTHS
                or not set(seeds).issubset(p["seeds"])):
            raise ValueError(f"Unexpected data protocol for {kind}")
        locks = {}
        if kind == "local":
            lock = read(folder / "selection.json")
            if (lock["id"], lock["kind"], lock["initial"]) != (p["id"], kind, p["initial"]):
                raise ValueError("V11 validation selection changed")
            locks = {s: p["initial"][str(s)]["sha256"] for s in seeds}
            runs = {s: dict(seed=s, kind=kind, run_id=f"{s}_{kind}") for s in seeds}
        else:
            if (p["epochs"] != 40 or p["validate_every"] != 2 or p["lr"] != .0006
                    or p["schedule"] != [10,10,8,5,3,2,1]):
                raise ValueError(f"Unexpected schedule for {kind}")
            if kind == "message":
                lock = read(folder / "selection.json")
                if (lock["id"], lock["kind"]) != (p["id"], kind):
                    raise ValueError("V8 validation selection changed")
                locks = {s: lock["checkpoints"][f"{s}_{kind}"] for s in seeds}
            runs = {r["seed"]: r for r in p["rows"] if r["kind"] == kind}
            for s in seeds:
                required = dict(run_id=f"{s}_{kind}", base="bce_dice", physics="arrival", aug="d4")
                if any(runs.get(s, {}).get(k) != v for k, v in required.items()):
                    raise ValueError(f"Missing run or unpaired training setting for {s}_{kind}")
        protocols[kind] = (folder, p["id"], runs, locks)
    return manifest, seeds, kinds, protocols


def collect_counts(manifest, seeds, protocols):
    """Read a single pass over files, validating even partial runs."""
    truth, cubes, epochs, progress = {}, {s: {} for s in SPLITS}, {}, {}
    sizes = dict(SIZES)
    for kind, (folder, pid, runs, locks) in protocols.items():
        pending = {s: [] for s in SPLITS}
        completed, records, stamps, micro = [], dict.fromkeys(SPLITS, 0), {}, {}
        for seed in seeds:
            rid = runs[seed]["run_id"]
            full = True
            for split in SPLITS:
                events = sorted(manifest[split])
                history, quality = [], {}
                for days in LENGTHS:
                    path = folder / split / f"{rid}_{days:02d}.json"
                    if not path.is_file():
                        full = False
                        continue
                    record = read(path)
                    expected = dict(runs[seed], id=pid, split=split, days=days)
                    if (any(record.get(k) != v for k,v in expected.items())
                            or record.get("inference") == "d4" or record["epoch"] not in range(1,41)):
                        raise ValueError(f"Unexpected record in {path}")
                    sha = record["checkpoint_sha256"]
                    stamp = sha, record["epoch"], record.get("selection_score")
                    if (not re.fullmatch(r"[0-9a-f]{64}", sha) or locks.get(seed, sha) != sha
                            or stamps.setdefault(seed, stamp) != stamp
                            or (kind != "local" and not np.isfinite(record["selection_score"]))):
                        raise ValueError(f"Checkpoint differs in {path}")
                    n = record.get("params", SIZES.get(kind))
                    if not isinstance(n, int) or n <= 0 or sizes.setdefault(kind, n) != n:
                        raise ValueError(f"Parameter count differs in {path}")
                    if "train_microbatch" in record:
                        b = record["train_microbatch"]
                        if b not in (1,2,4) or micro.setdefault((seed,days), b) != b:
                            raise ValueError(f"Training microbatch differs in {path}")
                    if split not in truth:
                        raw = np.array([record["event_counts"][e] for e in events])
                        truth[split] = raw[...,0] + raw[...,2]
                    counts, quality[days] = checked_counts(record, events, truth[split])
                    history.append(counts)
                    records[split] += 1
                if len(history) == len(LENGTHS):
                    pending[split].append(history)
                    if (split == "val" and kind != "local"
                            and not np.isclose(.75*np.mean(list(quality.values())) + .25*quality[10],
                                               stamps[seed][2], rtol=0, atol=1e-7)):
                        raise ValueError(f"Validation selection does not match {rid}")
            if full:
                completed.append(seed)
        progress[kind] = (completed, records, micro)
        if len(completed) != len(seeds):
            if kind in REFS:
                raise ValueError(f"Incomplete reference for {kind}")
            continue
        epochs[kind] = {s: stamps[s][1] for s in seeds}
        for split in SPLITS:
            # axes = history, seed, event, channel, TP/FP/FN
            cubes[split][kind] = np.stack(pending[split], axis=1)
    return cubes, epochs, sizes, progress


def per_event(x):
    tp, fp, fn = np.moveaxis(x.astype(float), -1, 0)
    union = tp + fp + fn
    iou = np.divide(tp, union, out=np.ones_like(tp), where=union>0)
    f1 = np.divide(2*tp, union+tp, out=np.ones_like(tp), where=union>0)
    return np.stack((iou, f1), axis=-1)


def reduce_events(values, present, weights):
    """Apply event frequencies to ratios, never to individual pooled pixels.

    values is events x 7 channels x 2 metrics. weights has one row per draw.
    Each nonempty daily denominator is resampled along with its numerator.
    """
    def weighted(x):
        return np.einsum("ne,ecm->ncm", weights, x)
    mean = weighted(values) / weights.sum(1)[:,None,None]
    n = np.einsum("ne,ec->nc", weights, present)[:, :, None]
    pos = np.divide(weighted(values*present[...,None]), n,
                    out=np.full_like(mean, np.nan), where=n>0)
    out = {}
    for j, prefix in enumerate(("", "f1_")):
        out.update({prefix+k: mean[:,i,j] for i,k in enumerate(CHANNELS)})
        out.update({prefix+"positive_"+k: pos[:,i,j] for i,k in enumerate(CHANNELS)})
        out[prefix+"front"] = mean[:,2:,j].mean(1)
        out[prefix+"positive_front"] = pos[:,2:,j].mean(1)
        out["f1" if j else "iou"] = (mean[:,0,j]+mean[:,1,j]+out[prefix+"front"])/3
    return out


def summarize(split, seeds, cubes, epochs, sizes):
    first = cubes["space"][0,0]
    present = (first[...,0]+first[...,2])>0
    if not present.any(0).all():
        raise ValueError("Nonempty score undefined for this split")
    n = len(present)
    draws = np.random.default_rng(731).integers(n, size=(10000,n))
    frequencies = np.eye(n)[draws].sum(1)
    ordinary = np.ones((1,n))
    rows = {}
    ref = per_event(cubes["space"])
    for kind, cube in cubes.items():
        paired = kind != "space"
        x = per_event(cube)
        for i, days in enumerate((*LENGTHS,"mean")):
            idx = slice(None) if days == "mean" else slice(i,i+1)
            row = dict(split=split, days=days, kind=kind, params=sizes[kind],
                       reference="space" if paired else "")
            by_seed = x[idx].mean(0)
            absolute = reduce_events(by_seed.mean(0), present, ordinary)
            for j, seed in enumerate(seeds):
                row[f"epoch_{seed}"] = epochs[kind][seed]
                each = reduce_events(by_seed[j], present, ordinary)
                for k, v in each.items():
                    row[f"{k}_{seed}"] = v[0]
            if paired:
                delta = (ref[idx]-x[idx]).mean((0,1))
                change = reduce_events(delta, present, ordinary)
                samples = reduce_events(delta, present, frequencies)
            for k, a in absolute.items():
                row[k] = a[0]
                row["delta_"+k] = change[k][0] if paired else None
                lo, hi = np.nanquantile(samples[k], (.025,.975)) if paired else (None,None)
                row["ci_low_"+k], row["ci_high_"+k] = lo, hi
            rows[kind,days] = row
    return rows, present.sum(0)

def section(lines, split, seeds, cubes, epochs, sizes):
    rows, support = summarize(split, seeds, cubes, epochs, sizes)
    lines.extend(["## " + ("验证集" if split=="val" else "测试集"), "",
                  "AF、BA 和 D1 到 D5 的真实非空火场数依次为 " +
                  "、".join(str(v) for v in support) + "。", ""])
    for d, title in (("mean","六时长等权"), (10,"10 天输入"), (2,"2 天输入")):
        lines.extend([f"### {title}", ""])
        for metric in ("IoU", "F1"):
            keys = [*PRIMARY, "positive_d1", *CHANNELS[3:]]
            if metric == "F1":
                keys = ["f1" if k == "iou" else "f1_"+k for k in keys]
            lines.extend([f"**{metric}（%）**", ""])
            table(lines, ["模型", "参数量", *HEADS, "非空 D1", "D2", "D3", "D4", "D5"],
                  [[label(a), f"{sizes[a]:,}", *[pct(rows[a,d][k]) for k in keys]]
                   for a in cubes])
        lines.extend(["**V6 Space 减各模型的 IoU 差值及 95% 配对区间（百分点）**", ""])
        paired = []
        for kind in cubes:
            r = rows[kind,d]
            if r["reference"]:
                vals = []
                for k in PRIMARY:
                    bounds = ci((r["ci_low_"+k], r["ci_high_"+k]))
                    vals.append(f"{signed(r['delta_'+k])} [{bounds}]")
                paired.append([label(kind), *vals])
        table(lines, ["对照模型", *HEADS], paired)
    lines.extend(["### 各时长综合 IoU（%）", ""])
    table(lines, ["模型", *[f"{d} 天" for d in LENGTHS]],
          [[label(k), *[pct(rows[k,d]["iou"]) for d in LENGTHS]] for k in cubes])
    lines.extend(["### 逐种子的六时长平均 IoU（%）", ""])
    table(lines, ["模型", "种子", "选点轮次", *HEADS],
          [[label(a), s, epochs[a][s], *[pct(rows[a,"mean"][f"{k}_{s}"]) for k in PRIMARY]]
           for a in cubes for s in seeds])
    return list(rows.values())


def main(root=OUT):
    root = Path(root)
    manifest, seeds, kinds, protocols = protocol(root)
    cubes, epochs, sizes, progress = collect_counts(manifest, seeds, protocols)
    total = len(seeds) * len(LENGTHS)
    complete = sum(len(progress[k][0]) for k in kinds)
    count = len(kinds) * len(seeds)
    lines = ["# TS-SatFire 三维骨干在统一三任务协议下的比较", "",
             f"**已收齐 {complete}/{count} 次新增训练的验证和测试记录。** "
             "每种模型须有全部计划种子、全部输入长度和两个划分的记录才计入结果表。"
             "表格按配置列出，不按分数排序。", ""]
    table(lines, ["新增模型", "验证记录", "测试记录", "已收齐的种子"],
          [[label(k), *[f"{progress[k][1][s]}/{total}" for s in SPLITS],
            "、".join(map(str, progress[k][0])) or "—"] for k in kinds])
    batches = [[label(k), s, *[progress[k][2][s,d] for d in LENGTHS]]
               for k in kinds for s in progress[k][0]
               if all((s,d) in progress[k][2] for d in LENGTHS)]
    if batches:
        lines.extend(["**所选检查点对应的训练微批次大小**", "",
                      "有效批次为 4。当显存限制要求拆分前向计算时，"
                      "含批归一化的模型可能因每个微批次的统计量不同而受到影响。", ""])
        table(lines, ["模型", "种子", *[f"{d} 天" for d in LENGTHS]], batches)
    lines.extend(["[三项任务逐项对照及标注核实](protocol_zh.md) · [六时长推理时间](profile_zh.md) · [训练计划](plan.json) · [逐种子分数、逐日结果和配对区间](scores.csv)", "",
                  "## 对照范围", "",
                  "这里检验三维骨干适配本项目统一输出后的表现。全部模型使用相同火场、预测时点和掩膜。"
                  "与 TS-SatFire 原文的单任务结果分开解释，原文 Pred 只对应此处的 D1。"
                  "项目旧版 2D 对照把观测日堆叠到通道上。V6 Space 是主参照，V8 Message 是后续版本，"
                  "V11 Local 另含 V9 的微调和 D2–D5 的分数校准。V11 的轮次指 V9 的微调轮次。", "",
                  "新增模型每个种子训练 40 轮，采用 BCE + Dice、arrival 正则和 D4 增强。"
                  "选择检查点的依据为验证集六时长综合 IoU 均值占 75%，10 天综合 IoU 占 25%。"
                  "同一检查点评估六种输入长度。种子为 " + "、".join(map(str, seeds)) + "。", "",
                  "先把每个火场所有有效时点的 TP、FP、FN 相加，逐火场计算 IoU 和 F1，"
                  "空并集计 1。非空分数只纳入该预测日真值存在新增的火场。FFPM 为 D1–D5 的等权均值。"
                  "综合分对 AF、BA 和 FFPM 等权。火场、种子、历史长度各自等权。", "",
                  "同一次抽样保留模型间对应的全部种子和长度，按火场有放回抽样 10,000 次，"
                  "取差值的 2.5% 和 97.5% 分位数。非空指标排除分母为零的抽样。测试仅 12 场火，"
                  "开发中曾查看测试结果，保留种子也经过筛选。区间未校正火场重叠、选模或多重比较，"
                  "结果限于探索性证据。CSV 采用小数，delta 和置信区间均按 V6 Space 减该行模型计算。", ""])
    rows = []
    for split in SPLITS:
        rows.extend(section(lines, split, seeds, cubes[split], epochs, sizes))
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print("TS3D", f"{complete}/{count} runs", len(rows), "score rows")
    return rows


if __name__ == "__main__":
    main()

