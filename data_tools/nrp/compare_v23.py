"""Paired V23/V20 schedule audit using only the seven original validation fires."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from .report_overnight import DAYS, SEEDS, analyze, paired, table
else:
    from report_overnight import DAYS, SEEDS, analyze, paired, table


ROOT = Path(__file__).resolve().parents[2] / "outputs"
ARMS = ("joint", "node", "uniform", "fire")
LABELS = ("综合", "AF", "AF 精确率", "AF 召回率", "BA", "FFPM", "非空 D2–D5")
REFERENCES = {8: "message", 11: "local"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plans_match(plans):
    old, new = plans[20], plans[23]
    for v, plan in plans.items():
        data = {k: x for k, x in plan.items() if k not in ("id", "plan_id")}
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]
        require(plan["version"] == v and digest == plan["id"] == plan["plan_id"],
                f"Plan identity mismatch in V{v}")
    require(set(new["arms"]) == set(ARMS) <= set(old["arms"]), "Unexpected arms")
    require(new["epochs"] == 12 and new["frozen_channels"] == [2], "Unexpected schedule or D1")
    for k in ("original", "reference", "initial", "days", "seeds", "schedule", "epochs",
              "lr", "params", "trainable", "validate_every", "frozen_channels"):
        require(old[k] == new[k], f"Plan mismatch: {k}")
    for name, digest in old["files"].items():
        if name != "worker_v20.py":
            require(new["files"].get(name) == digest, f"Changed implementation: {name}")
    by_id = {r["run_id"]: r for r in old["rows"]}
    for r in new["rows"]:
        require(r == by_id[r["run_id"]], f"Changed row: {r['run_id']}")


def counts_for(root, v, arm, ids, plan):
    counts = np.empty((len(DAYS), len(SEEDS), len(ids), 7, 3), dtype=np.int64)
    epochs = {}
    for j, seed in enumerate(SEEDS):
        rid = f"{seed}_{arm}"
        stamp = None
        for i, d in enumerate(DAYS):
            r = paired.read(root / "val" / f"{rid}_{d:02d}.json")
            require((r["id"], r["split"], r["days"], r["run_id"], sorted(r["event_counts"]))
                    == (plan["id"], "val", d, rid, ids), f"Unpaired record V{v} {rid} T{d}")
            if v == 23:
                require(re.fullmatch("[0-9a-f]{64}", r.get("af_epoch2", ""))
                        and r["af_epoch2"] == r.get("af_epoch12"), f"Changed AF: {rid} T{d}")
            key = (r["epoch"], r["checkpoint_sha256"], r.get("af_epoch2"))
            require(stamp is None or stamp == key, f"Checkpoint or AF digest mismatch for {rid}")
            stamp = key
            epochs[seed] = r["epoch"]
            counts[i, j] = [r["event_counts"][e] for e in ids]
    return counts, epochs


def validate_counts(counts):
    v8 = counts[8, "message"]
    support = v8[0, 0, ..., 0] + v8[0, 0, ..., 2]
    require((support[:, :3] > 0).all(), "Unexpected empty AF, BA or first day")
    late = support[:, 3:] > 0
    require((late == late[:, :1]).all() and late[:, 0].sum() == 6,
            "The six common positive D2–D5 fires changed")
    for (v, k), x in counts.items():
        require(((x[..., 0] + x[..., 2]) == support).all(), f"Truth changed: V{v} {k}")
        if v in (20, 23):
            require(np.array_equal(x[..., 2, :], v8[..., 2, :]), f"D1 changed: V{v} {k}")
            require(np.array_equal(x[DAYS.index(1), ..., 1, :], v8[DAYS.index(1), ..., 1, :]),
                    f"One-day BA changed: V{v} {k}")
    return late[:, 0]


def metrics(x, late):
    """Shape [duration, seed, fire, metric]. Last column excludes empty future targets."""
    union = x.sum(-1)
    y = 100 * np.divide(x[..., 0], union, out=np.ones_like(union, dtype=float), where=union > 0)
    tp, fp, fn = np.moveaxis(x[..., 0, :], -1, 0)
    precision = 100 * tp / np.maximum(1, tp + fp)
    recall = 100 * tp / (tp + fn)
    af, ba, front = y[..., 0], y[..., 1], y[..., 2:].mean(-1)
    positive_late = np.where(late, y[..., 3:].mean(-1), np.nan)
    return np.stack(((af + ba + front) / 3, af, precision, recall, ba, front, positive_late), -1)


def load():
    roots = {v: ROOT / f"unified_wildfire_v{v}" for v in (20, 23, 8, 11)}
    reports = {v: analyze(v, roots[v])[0] for v in (20, 23)}
    plans = {v: paired.read(roots[v] / "plan.json") for v in (20, 23)}
    plans_match(plans)
    ids = sorted(paired.read(roots[8] / "val/42_message_10.json")["event_counts"])
    counts, epochs = {}, {}
    for v, root in roots.items():
        plan = plans[v] if v in plans else paired.read(root / "plan.json")
        for k in (ARMS if v in plans else [REFERENCES[v]]):
            counts[v, k], epochs[v, k] = counts_for(root, v, k, ids, plan)
    late = validate_counts(counts)
    data = {key: metrics(x, late) for key, x in counts.items()}
    for (v, k), z in data.items():
        rows = reports[v if v in reports else 23]
        for i, d in enumerate(DAYS):
            for j, seed in enumerate(SEEDS):
                expected = [rows[k, d][f"{key}_{seed}"] for key in ("iou", "af", "ba", "front")]
                np.testing.assert_allclose(z[i, j].mean(0)[[0, 1, 4, 5]], 100 * np.array(expected),
                                           atol=1e-9, rtol=0)
        row = rows[k, "mean"]
        future = np.mean([row[f"positive_d{i}"] for i in range(2, 6)])
        np.testing.assert_allclose(np.nanmean(z[..., 6]), 100 * future, atol=1e-9, rtol=0)
    return ids, data, epochs, counts, late


def formatted(values, signed=True):
    return [("—" if np.isnan(x) else f"{x:+.4f}" if signed else f"{x:.4f}") for x in values]


def report(ids, data, epochs, counts, late):
    lines = ["# V23 活动火更新轮数的配对检查", "",
             "主比较为 V23 joint 减 V20 joint 的 AF IoU。两组共同训练 12 轮，V23 只在前两轮更新 AF 残差。"
             "全部输出和六种时长共用各自模型与种子的同一检查点，仍允许选中第 1 轮。"
             "因此组间差异包含共同选模及其他分支随训练路径变化的影响。", "",
             "两版验证记录已分别通过完整计数审计。V23 的 12 组训练在六种时长记录中的第 2、12 轮 AF 权重摘要均配对一致。"
             "核对的两版四个同名组在全部时长的 D1 和 1 天输入的 BA 计数均逐场复现 V8 Message。", "",
             "每场先合并各截止日计数，再按火场、种子、历史长度等权。各列为 IoU，精确率和召回率单列。"
             "空并集记 1，无预测时精确率计 0。综合为 AF、BA 和五日平均 FFPM 的等权平均。"
             "非空 D2–D5 仅计四天均有增长的六场。误报列是零增长火场 "
             + "、".join(np.asarray(ids)[~late]) + " 的 D2–D5 误报像素次数之和。", "",
             "[预先固定的干预](../wildfire_night_20261215/AF_SCHEDULE.md) · [V23 总表](report_zh.md) · "
             "[V20 总表](../unified_wildfire_v20/report_zh.md)", "", "## 六时长平均（%）", ""]
    empty = {key: int(x[:, :, ~late, 3:, 1].sum()) for key, x in counts.items()}
    table(lines, ["模型", *LABELS, "10 天综合", "误报"],
          [[f"V{v} {k}", *formatted(np.nanmean(data[v, k], (0, 1, 2)), False),
            f"{data[v, k][0, ..., 0].mean():.4f}", empty[v, k]]
           for v, k in [*REFERENCES.items(), *((v, k) for k in ARMS for v in (20, 23))]])

    def contrasts(pairs):
        results, sensitivity = [], []
        for label, a, b in pairs:
            z = data[a] - data[b]
            results.append([label, *formatted(np.nanmean(z, (0, 1, 2))),
                            f"{z[0, ..., 0].mean():+.4f}", f"{empty[a] - empty[b]:+d}"])
            fire = z.mean((0, 1))
            ranges = []
            for j in (0, 1, 4, 5, 6):
                f = fire[:, j]
                f = f[np.isfinite(f)]
                leave = (f.sum() - f) / (len(f) - 1)
                ranges.append(f"[{leave.min():+.4f}, {leave.max():+.4f}]")
            sensitivity.append([label, f"{(fire[:, 1] > 1e-10).sum()}/7", *ranges])
        table(lines, ["配对差", *LABELS, "10 天综合", "误报差"], results)
        table(lines, ["配对差", "AF 胜场", "去一场综合", "去一场 AF", "去一场 BA", "去一场 FFPM",
                      "去一场非空 D2–D5"], sensitivity)

    lines.extend(["## 更新轮数的影响（百分点）", "",
                  "下表同名组均为 V23 减 V20。误报差以像素次数计，负数表示减少。"
                  "逐场剔除保留原检查点，分别报告余下场次均值范围，非空 D2–D5 只在六场正例中剔除。", ""])
    contrasts([(k, (23, k), (20, k)) for k in ARMS])
    lines.extend(["## V23 内部结构对照及历史参照（百分点）", "",
                  "前三行保持 AF 更新轮数不变，分别比较 joint 和仅自身、等权邻域、只用传播图的分支。"
                  "各组均保留 V8 原图。后两行还存在训练方法差别，无法单独归因到图。", ""])
    contrasts([(f"joint − V{v} {k}", (23, "joint"), (v, k))
               for v, k in [(23, "node"), (23, "uniform"), (23, "fire"), *REFERENCES.items()]])
    lines.extend(["## 选模轮次与活动火变化", "",
                  "AF 数值为百分比，差值为百分点。末列为 42 组时长与火场组合中 TP、FP、FN 至少一项变化的组数。", ""])
    epochs_table = []
    for k in ARMS:
        for j, seed in enumerate(SEEDS):
            a, b = (data[v, k][:, j, :, 1].mean() for v in (20, 23))
            x, y = (counts[v, k][:, j, :, 0] for v in (20, 23))
            epochs_table.append([k, seed, epochs[20, k][seed], epochs[23, k][seed],
                                 f"{a:.4f}", f"{b:.4f}", f"{b-a:+.4f}", int(np.any(x != y, -1).sum())])
    table(lines, ["组", "种子", "V20 轮次", "V23 轮次", "V20 AF", "V23 AF", "AF 差", "计数变化组"], epochs_table)
    lines.extend(["## 同名组 V23 减 V20 的分解（百分点）", "",
                  "按种子、历史长度或火场分组，每行在另外两个维度等权平均。无增长的场次用破折号标记。", ""])
    for k in ARMS:
        diff = data[23, k] - data[20, k]
        body = []
        for prefix, names, axes in (("种子", SEEDS, (0, 2)), ("历史天数", DAYS, (1, 2)), ("火场", ids, (0, 1))):
            values = diff.mean(axes) if prefix == "火场" else np.nanmean(diff, axes)
            body.extend([[f"{prefix} {name}", *formatted(z)] for name, z in zip(names, values)])
        table(lines, [k, *LABELS], body)
    lines.append("两轮更新的设定来自 V19 开发集选模轮次的中位数。七场验证火灾反复参与开发，三个种子也曾经过筛选。"
                 "逐场剔除仅说明对单一火场的敏感性。即使 AF 改善，图的增益也要另看同轮结构对照。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = report(*load())
    (ROOT / "unified_wildfire_v23" / "schedule_zh.md").write_text(text, encoding="utf8")
    print("Verified V20 and V23 validation panels, D1, one-day BA and AF digests. Wrote schedule_zh.md.")
