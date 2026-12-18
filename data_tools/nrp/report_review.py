"""Offline V6 matched-control tables. Only complete three-seed arms are shown."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from metrics_v3 import SEEDS
from report_v9 import DAILY, HEADS, METRICS, bootstrap, scores
from report_windows import LENGTHS, OUTPUTS, ci, pct, read, signed, table


OUT = OUTPUTS / "unified_wildfire_v6_review"
BASE = {"space": 324007, "self": 324007, "plain": 322567}
SINGLE = {"af": slice(0, 1), "ba": slice(1, 2), "front": slice(2, 7)}
NEW = ("pool", "conv", "noarrival", "unet", "convlstm", "swinunetr", *SINGLE)
LABEL = {"space": "V6 Space", "self": "V6 Self", "plain": "V6 Plain",
         "pool": "Pool", "conv": "Conv", "noarrival": "Space 无 arrival",
         "unet": "U-Net", "convlstm": "ConvLSTM", "swinunetr": "SwinUNETR",
         "separate": "Separate", "af": "AF", "ba": "BA", "front": "FFPM"}


def design(folder, arms, original):
    plan = read(folder / "plan.json")
    runs = {r["run_id"]: r for r in plan["rows"]}
    if (not plan["id"] or plan["original"] != original
            or tuple(plan["days"]) != LENGTHS or tuple(plan["seeds"]) != SEEDS
            or plan["epochs"] != 40 or len(runs) != len(plan["rows"])
            or plan["schedule"] != [10, 10, 8, 5, 3, 2, 1]
            or plan["lr"] != 0.0006 or plan["validate_every"] != 2):
        raise ValueError(f"Invalid protocol in {folder}")
    for arm in arms:
        physics = "none" if arm in SINGLE or arm == "noarrival" else "arrival"
        for seed in SEEDS:
            rid = f"{seed}_{arm}"
            expected = dict(seed=seed, kind=arm, base="bce_dice", physics=physics, aug="d4")
            if any(runs.get(rid, {}).get(k) != v for k, v in expected.items()):
                raise ValueError(f"Missing or mismatched recipe for {rid} in {folder}")
    return plan, runs


def checked_counts(record, events, truth):
    """Ignore all placeholder channels, including the unmasked specialist score."""
    arm = record["kind"]
    channels = SINGLE.get(arm, slice(None))
    raw = record["event_counts"]
    if set(raw) != set(events):
        raise ValueError(f"Different events for {record['run_id']}")
    counts = np.asarray([raw[e][channels] for e in events])
    if (counts.shape != (*truth[:, channels].shape, 3) or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
            or not np.array_equal(counts[..., 0] + counts[..., 2], truth[:, channels])):
        raise ValueError(f"Different targets or malformed counts for {record['run_id']}")
    union = counts.sum(-1)
    iou = np.divide(counts[..., 0], union, out=np.ones_like(union, dtype=float),
                    where=union > 0).mean(0)
    task = iou.mean() if arm in SINGLE else (iou[0] + iou[1] + iou[2:].mean()) / 3
    if (not np.allclose(iou, record["iou"][channels], rtol=0, atol=1e-7)
            or not np.isclose(task, record.get("task_score", task), rtol=0, atol=1e-7)
            or (arm not in SINGLE and not np.isclose(task, record["score"], rtol=0, atol=1e-7))):
        raise ValueError(f"Recomputed IoU differs for {record['run_id']}")
    return counts, task


def load_split(root, split, plans, events, stamps, params):
    v6 = root.parent / "unified_wildfire_v6"
    first = read(v6 / split / f"{SEEDS[0]}_space_{LENGTHS[0]:02d}.json")
    raw = np.asarray([first["event_counts"][e] for e in events])
    truth = raw[..., 0] + raw[..., 2]
    cubes, epochs, missing = {}, {}, []
    for arm in (*BASE, *NEW):
        folder = v6 if arm in BASE else root
        plan, runs = plans[folder]
        files = {(s, d): folder / split / f"{s}_{arm}_{d:02d}.json"
                 for s in SEEDS for d in LENGTHS}
        if (not all(p.is_file() for p in files.values())
                or split == "test" and any(f"{s}_{arm}" not in stamps for s in SEEDS)):
            if arm in BASE:
                raise ValueError(f"Missing V6 reference records for {arm} on {split}")
            missing.append(LABEL[arm])
            continue
        seeds, epochs[arm] = [], {}
        for seed in SEEDS:
            rid = f"{seed}_{arm}"
            history, quality = [], []
            for d in LENGTHS:
                path = files[seed, d]
                r = read(path)
                expected = dict(runs[rid], id=plan["id"], split=split, days=d)
                if (any(r[k] != v for k, v in expected.items()) or r.get("inference") == "d4"
                        or not 1 <= r["epoch"] <= plan["epochs"]):
                    raise ValueError(f"Unexpected record in {path}")
                stamp = r["checkpoint_sha256"], r["epoch"], r["selection_score"]
                if (not re.fullmatch("[a-f0-9]{64}", stamp[0]) or not np.isfinite(stamp[2])
                        or stamps.setdefault(rid, stamp) != stamp):
                    raise ValueError(f"Checkpoint mismatch in {path}")
                n = r.get("params", BASE.get(arm))
                if n is not None and params.setdefault(arm, n) != n:
                    raise ValueError(f"Parameter count differs in {path}")
                counts, score = checked_counts(r, events, truth)
                history.append(counts)
                quality.append(score)
            if split == "val" and not np.isclose(
                    .75 * np.mean(quality) + .25 * quality[0], stamp[2], rtol=0, atol=1e-7):
                raise ValueError(f"Validation checkpoint metric differs for {rid}")
            epochs[arm][seed] = stamp[1]
            seeds.append(history)
        # History x seed x event x active channel x (TP, FP, FN).
        cubes[arm] = np.stack(seeds, axis=1)
    if all(a in cubes for a in SINGLE):
        cubes["separate"] = np.concatenate([cubes[a] for a in SINGLE], axis=3)
        epochs["separate"] = {s: " / ".join(str(epochs[a][s]) for a in SINGLE) for s in SEEDS}
        if all(a in params for a in SINGLE):
            params["separate"] = sum(params[a] for a in SINGLE)
    return {a: x for a, x in cubes.items() if a not in SINGLE}, epochs, missing


def summarize(split, cubes, epochs, params):
    """Absolute scores belong to kind. Every delta is reference minus kind."""
    by_arm = {a: scores(x) for a, x in cubes.items()}
    present = by_arm["space"][2]
    n = len(present)
    draws = np.random.default_rng(731).integers(n, size=(10_000, n))
    rows = {}
    for arm, (metrics, iou, _) in by_arm.items():
        ref = "noarrival" if arm == "separate" else "space"
        paired = arm != ref and ref in by_arm
        for i, d in enumerate((*LENGTHS, "mean")):
            ix = slice(None) if d == "mean" else slice(i, i + 1)
            row = dict(split=split, days=d, kind=arm, params=params.get(arm),
                       reference=ref if paired else "")
            for seed in SEEDS:
                row[f"epoch_{seed}"] = epochs[arm][seed]
            for k, values in metrics.items():
                by_seed = values[ix].mean(0)
                row[k] = by_seed.mean()
                gains = by_arm[ref][0][k][ix].mean(0) - by_seed if paired else None
                row["delta_" + k] = gains.mean() if paired else None
                for j, seed in enumerate(SEEDS):
                    row[f"{k}_{seed}"] = by_seed[j]
                    row[f"delta_{k}_{seed}"] = gains[j] if paired else None
            bounds = {}
            if paired:
                diff = (by_arm[ref][1][ix] - iou[ix]).mean((0, 1))
                bounds = bootstrap(diff, present, draws)
            for k in METRICS:
                row["ci_low_" + k], row["ci_high_" + k] = bounds.get(k, (None, None))
            rows[arm, d] = row
    return rows, present.sum(0)


def section(lines, split, cubes, epochs, missing, params):
    rows, support = summarize(split, cubes, epochs, params)
    title = "验证集" if split == "val" else "测试集"
    lines.extend([f"## {title}", "", "AF、BA、D1 至 D5 的真值非空火场数依次为 "
                  + "、".join(map(str, support)) + "。", ""])
    if missing:
        lines.extend(["尚未收齐三种子、六时长或相应验证记录的组有 " + "、".join(missing) + "。", ""])
    for d, label in (("mean", "六时长等权平均"), (10, "10 天输入")):
        lines.extend([f"### {label}（%）", ""])
        table(lines, ["模型", "参数量", *HEADS, *[x.upper() for x in DAILY]],
              [[LABEL[a], f"{params[a]:,}" if a in params else "—",
                *[pct(rows[a, d][k]) for k in (*METRICS, *DAILY)]] for a in cubes])
        lines.extend([f"**{label}的配对差值与 95% 区间（百分点）**", ""])
        paired = []
        for arm in cubes:
            r = rows[arm, d]
            if r["reference"]:
                cells = [LABEL[r["reference"]] + " − " + LABEL[arm]]
                for k in METRICS:
                    interval = ci((r["ci_low_" + k], r["ci_high_" + k]))
                    cells.append(f"{signed(r['delta_' + k])} [{interval}]")
                paired.append(cells)
        table(lines, ["左侧模型减右侧模型", *HEADS], paired)
    lines.extend(["### 各输入长度的综合 IoU（%）", ""])
    table(lines, ["模型", *[f"{d} 天" for d in LENGTHS]],
          [[LABEL[a], *[pct(rows[a, d]["iou"]) for d in LENGTHS]] for a in cubes])
    lines.extend(["### 每个种子的六时长均值（%）", "",
                  "Separate 的轮次依次对应独立 AF、BA 和 FFPM 模型。", ""])
    table(lines, ["模型", "种子", "轮次", *HEADS],
          [[LABEL[a], s, epochs[a][s], *[pct(rows[a, "mean"][f"{k}_{s}"]) for k in METRICS]]
           for a in cubes for s in SEEDS])
    return list(rows.values())


def main(root=OUT):
    root = Path(root)
    v6 = root.parent / "unified_wildfire_v6"
    manifest = read(root.parent / "nrp_unified_wildfire_v1/input/manifest.json")
    data = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    original = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    plans = {v6: design(v6, BASE, original), root: design(root, NEW, original)}
    plan, ref = plans[root][0], plans[v6][0]
    if (plan["reference"] != ref["id"]
            or any(plan["files"].get(name) != sha for name, sha in ref["files"].items()
                   if name != "worker_v6.py")):
        raise ValueError("V6 reference or shared training sources differ")
    lines = [
        "# V6 Space 同条件对照与独立任务实验", "",
        "沿用原 V6 Space、Self 和 Plain 结果。新模型从头训练 40 轮，每批 4 个样本，"
        "使用相同的火场划分、观测截止日、混合输入长度、D4 训练增强和普通推理。"
        "每个模型、每个种子按验证集六时长均值的 75% 加 10 天得分的 25% 选择一个检查点。"
        "仅报告收齐 42、43、45 三个种子和全部六个输入长度的模型。", "",
        "## 如何解释配对", "",
        "- **空间聚合。** Pool 保留同样的 324,007 个参数、分支投影、热源统计、BA 的固定高通与"
        "预测状态的 9×9 最大池化。用固定均值替代 AF 的热度加权，FFPM 的地形门控换成固定混合。"
        "Conv 在此基础上增加 15 个可学习的 3×3 逐通道残差卷积核，共多 135 个参数。"
        "Self 保留投影与自身状态，Plain 还移除附加投影与当前状态直连。",
        "- **损失与架构。** Space、Self、Plain、Pool、Conv、U-Net、ConvLSTM 和 SwinUNETR"
        "使用 BCE + Dice 和首次到达约束。Space 无 arrival 保留相同的 V6 空间结构，仅移除该约束。"
        "经典模型和 V6 处理时序的方式及参数量不同。",
        "- **联合与独立。** 以 Space 无 arrival 对比 Separate。两侧只用 BCE + Dice。"
        "Separate 独立训练三个模型，各按自己的任务选检查点，取 AF、BA、FFPM 对应的有效通道。"
        "FFPM 专用模型保留可微的内部状态通路，仅受未来增量监督，未输入真实 AF、BA 或其他模型的输出。"
        "独立系统每个种子训练三次，每次完整训练 40 轮，报告的参数量为三者之和。", "",
        "## 统计口径", "",
        "对同一火场的所有日期汇总 TP、FP、FN，逐通道计算 IoU。火场等权，空并集计 1。"
        "D1–D5 是未来逐日新增烧毁区，FFPM 为五个预测日的均值。非空 FFPM 在每个预测日"
        "分别排除真值为空的火场再取五日均值。综合分对 AF、BA、FFPM 各赋三分之一。", "",
        "每次按火场成对有放回抽样，保留所有对应的种子和时长。95% 区间取 10,000 次抽样的"
        "百分位数。非空 FFPM 只保留每个预测日都有正例的抽样。种子曾经筛选，测试火场已用于"
        "模型开发。区间未校正模型选择和多重比较，结果为探索性证据。", "",
        "[训练计划](plan.json) · [全部时长、预测日与逐种子结果](scores.csv)。"
        "CSV 使用小数，绝对分数属于 kind，delta 字段一律为 reference 减 kind。", "",
    ]
    stamps, params, rows = {}, dict(BASE), []
    for split in ("val", "test"):
        loaded = load_split(root, split, plans, sorted(manifest[split]), stamps, params)
        rows.extend(section(lines, split, *loaded, params))
    with (root / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print("V6 review rows", len(rows), "complete", len(rows) == 2 * 10 * (len(LENGTHS) + 1))
    return rows


if __name__ == "__main__":
    main()
