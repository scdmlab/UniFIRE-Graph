"""Report complete validation-only graph experiments using the paired V8 protocol.

Usage: python -B data_tools/nrp/report_overnight.py 15 [--root STUDY_DIR]
The study directory and its historical V8 and V11 siblings must be present.
"""
import argparse
import csv
import io
import json
import re
from pathlib import Path

import numpy as np

if __package__:
    from . import report_v12 as paired
else:
    import report_v12 as paired


DAYS, SEEDS, REFS = paired.DAYS, paired.SEEDS, paired.REFS
METRICS, LABELS = paired.METRICS, paired.LABELS
CHANNELS = ("AF", "BA", "D1", "D2", "D3", "D4", "D5")
POSITIVE = tuple(f"positive_d{i}" for i in range(1, 6))
table, pct = paired.table, paired.pct


def check_plan(root, plan):
    arms = plan["arms"]
    frozen = plan.get("frozen_channels", [])
    if (not plan["id"] or tuple(plan["days"]) != DAYS or tuple(plan["seeds"]) != SEEDS
            or len(arms) < 3 or len(set(arms)) != len(arms)
            or not set(paired.CONTROLS).issubset(arms) or set(arms).intersection(paired.PREVIOUS)
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+", arm) for arm in arms)
            or any(type(c) is not int or not 0 <= c < 7 for c in frozen)
            or len(frozen) != len(set(frozen))):
        raise ValueError("Expected the six V8 histories, all three seeds, node and uniform controls, "
                         "distinct candidate names and zero-based frozen channel indices")
    expected = {f"{s}_{k}" for s in SEEDS for k in arms}
    rows = plan["rows"]
    if (len(rows) != len(expected) or {r["run_id"] for r in rows} != expected
            or any(r["run_id"] != f"{r['seed']}_{r['kind']}" for r in rows)):
        raise ValueError("Missing, duplicate or wrongly identified plan rows")
    files = {f"{rid}_{d:02d}.json" for rid in expected for d in DAYS}
    present = {p.name for p in (root / "val").glob("*.json")}
    if files - present:
        raise FileNotFoundError(f"Only {len(files & present)}/{len(files)} validation records available")
    if present - files:
        raise ValueError(f"Unexpected validation records: {sorted(present - files)}")


def verify_initial(root, plan, stamps):
    """V8 Message seeds are the reference for all declared immutable channels."""
    if "initial" not in plan:
        return
    v8 = paired.read(root.parent / paired.PREVIOUS["message"] / "plan.json")
    if plan.get("reference", v8["id"]) != v8["id"]:
        raise ValueError("Expected V8 Message as the source of warm-started checkpoints")
    for s in SEEDS:
        source = plan["initial"][str(s)]
        rid = f"{s}_message"
        digest, epoch, _ = stamps[rid]
        if (source["sha256"] != digest or source.get("run_id", rid) != rid
                or source.get("epoch", epoch) != epoch):
            raise ValueError(f"Wrong V8 Message checkpoint for seed {s}")


def count_panel(root, plan, stamps, present):
    """Audit raw frozen TP/FP/FN. Compute FP counts without inferring them from IoU."""
    frozen = plan.get("frozen_channels", [])
    counts = {}
    for arm in (*paired.PREVIOUS, *plan["arms"]):
        folder = root.parent / paired.PREVIOUS[arm] if arm in paired.PREVIOUS else root
        series = []
        for d in DAYS:
            by_seed = []
            for s in SEEDS:
                rid = f"{s}_{arm}"
                r = paired.read(folder / "val" / f"{rid}_{d:02d}.json")
                if r["split"] != "val" or r["checkpoint_sha256"] != stamps[rid][0]:
                    raise ValueError(f"Record changed during analysis for {rid}")
                events = r["event_counts"]
                by_seed.append([events[e] for e in sorted(events)])
            series.append(by_seed)
        counts[arm] = x = np.asarray(series, dtype=np.int64)
        if not ((x[..., 2:, 0] + x[..., 2:, 2] > 0) == present).all():
            raise ValueError(f"Inconsistent future truth in {arm}")
        if arm in plan["arms"] and frozen:
            changed = np.any(x[..., frozen, :] != counts["message"][..., frozen, :], axis=-1)
            if changed.any():
                i, j, e, c = np.argwhere(changed)[0]
                raise ValueError(f"Changed frozen {CHANNELS[frozen[c]]} counts in "
                                 f"{SEEDS[j]}_{arm}, T={DAYS[i]}, fire {sorted(events)[e]}")
    return counts


def add_diagnostics(rows, counts, cubes, present):
    """Expose performance with true growth separately from empty-label exact matches."""
    for arm, cube in cubes.items():
        pos = (cube[..., 2:] * present).sum(-2) / present.sum(0)
        fp = counts[arm][..., 2:, 1]
        for i, d in enumerate((*DAYS, "mean")):
            use = slice(None) if d == "mean" else slice(i, i+1)
            row = rows[arm, d]
            row.update(zip(POSITIVE, pos[use].mean((0, 1))))
            empty = fp[use][..., ~present]
            row.update(empty_fp=int(empty.sum()), empty_hits=int((empty > 0).sum()),
                       empty_pairs=int(empty.size))
            for j in range(5):
                row[f"empty_fp_d{j+1}"] = int(fp[use, :, ~present[:, j], j].sum())
            if not np.isclose(np.mean([row[k] for k in POSITIVE]), row["positive_front"]):
                raise ValueError("Inconsistent positive-only FFPM")


def contrast(rows, cubes, k, ref):
    """All IoU changes in percentage points, preserving signs and full precision."""
    def delta(metric, d="mean"):
        return float(100 * (rows[k, d][metric] - rows[ref, d][metric]))

    x = (cubes[k] - cubes[ref]).mean((0, 1))
    fires = 100 * (x[:, 0] + x[:, 1] + x[:, 2:].mean(-1)) / 3
    omitted = (fires.sum() - fires) / (len(fires) - 1)
    by_days = {str(d): delta("iou", d) for d in DAYS}
    return dict(delta_pp={m: delta(m) for m in (*METRICS, *POSITIVE)},
                composite_by_days_pp=by_days, history_wins=sum(v > 0 for v in by_days.values()),
                seed_pp={str(s): {m: delta(f"{m}_{s}") for m in METRICS[:5]} for s in SEEDS},
                fire_wins=int((fires > 0).sum()),
                leave_one_fire_out_pp=[float(omitted.min()), float(omitted.max())],
                empty_fp_delta=rows[k, "mean"]["empty_fp"] - rows[ref, "mean"]["empty_fp"])


def analyze(version, root):
    plan = paired.read(root / "plan.json")
    check_plan(root, plan)
    arms = plan["arms"]
    stamps = {}
    cubes, present = paired.load(root, plan, "val", arms, stamps)
    verify_initial(root, plan, stamps)
    rows = paired.summarize("val", cubes, present, stamps)
    counts = count_panel(root, plan, stamps, present)
    add_diagnostics(rows, counts, cubes, present)
    candidates = {k: {ref: contrast(rows, cubes, k, ref) for ref in REFS}
                  for k in arms if k not in paired.CONTROLS}
    summary = dict(version=version, id=plan["id"], split="val", arms=arms,
                   days=list(DAYS), seeds=list(SEEDS), frozen_channels=plan.get("frozen_channels", []),
                   records=len(arms)*len(SEEDS)*len(DAYS), positive_fires=present.sum(0).tolist(),
                   metrics={k: rows[k, "mean"] for k in cubes}, candidates=candidates,
                   units="IoUs are fractions. Signed deltas ending in pp are percentage points. "
                         "Empty FP values are pixel counts summed across seeds and histories.")
    return rows, summary


def report(rows, result):
    def label(k):
        return paired.label(k) if k in paired.PREVIOUS else k

    def pp(value):
        return f"{value:+.3f}"

    version = result["version"]
    arms = list(result["metrics"])
    frozen = "、".join(CHANNELS[i] for i in result["frozen_channels"])
    lines = [f"# V{version} 图模型验证集分析", "",
             f"共核对 {result['records']} 份本轮验证记录。只使用 7 场验证火灾。"
             "每个模型、每个种子在六种输入长度下共用一个检查点。所有结果均为探索性比较。", "",
             "按火场汇总各时点的 TP、FP 和 FN 后计算 IoU，空并集计 1。火场、种子与时长分别等权。"
             "综合 IoU 为 AF、BA 和五日 FFPM 的等权平均。非空 FFPM 逐预测日只保留有真实增长的火场，"
             "再平均五个预测日。各预测日有增长的火场数依次为 "
             + "、".join(map(str, result["positive_fires"])) + "。", "",
             "V8 Message 和 V11 Local 提供历史参照。同轮 node 与 uniform 用于判断新增连边及其加权的作用。"
             "比较使用未舍入的数据。", ""]
    if frozen:
        lines.extend([f"已逐火场、种子和时长核对 {frozen}。三项计数与同种子的 V8 Message 完全一致。", ""])
    lines.extend(["[训练计划](plan.json) · [完整指标与分种子结果](scores.csv) · [迭代诊断](decision.json)",
                  "", "## 六时长平均 IoU（%）", ""])
    table(lines, ["模型", *LABELS], [[label(k), *[pct(rows[k, "mean"][m]) for m in METRICS]]
                                    for k in arms])
    lines.extend(["## 分历史长度的综合 IoU（%）", ""])
    table(lines, ["模型", *[f"{d} 天" for d in DAYS]],
          [[label(k), *[pct(rows[k, d]["iou"]) for d in DAYS]] for k in arms])
    lines.extend(["## 有真实增长时的逐日 IoU（%）与零增长误报", "",
                  "末两列只统计该预测日真值全空的火场，按时长、种子、火场、预测日分组。累计误报为像素次数，"
                  "重复观测不能视作独立样本。", ""])
    table(lines, ["模型", *CHANNELS[2:], "累计误报", "有误报组数 / 空目标组数"],
          [[label(k), *[pct(r[m]) for m in POSITIVE], r["empty_fp"], f"{r['empty_hits']}/{r['empty_pairs']}"]
           for k, r in result["metrics"].items()])
    lines.extend(["## 候选减对照的差值（百分点）", "",
                  "胜出时长数按综合 IoU 统计。末列为零增长误报像素次数之差，负值代表误报减少。", ""])
    pairs = [(k, ref, diag) for k, comparisons in result["candidates"].items()
             for ref, diag in comparisons.items()]
    table(lines, ["候选", "对照", *LABELS[:5], "10 天综合", "胜出时长", "误报差"],
          [[label(k), label(ref), *[pp(diag["delta_pp"][m]) for m in METRICS[:5]],
            pp(diag["composite_by_days_pp"]["10"]), f"{diag['history_wins']}/6", f"{diag['empty_fp_delta']:+d}"]
           for k, ref, diag in pairs])
    lines.extend(["## 综合 IoU 的种子与火场敏感性（百分点）", "",
                  "固定权重，逐次省去一场验证火灾，报告其余六场的平均差值范围。该范围用于诊断单场火灾的影响，"
                  "未重新训练或选择模型。", ""])
    table(lines, ["候选", "对照", *[f"种子 {s}" for s in SEEDS], "胜出火场", "逐次剔除一场"],
          [[label(k), label(ref), *[pp(diag["seed_pp"][str(s)]["iou"]) for s in SEEDS],
            f"{diag['fire_wins']}/7", "[" + ", ".join(map(pp, diag["leave_one_fire_out_pp"])) + "]"]
           for k, ref, diag in pairs])
    return "\n".join(lines) + "\n"


def main(version, root=None):
    version = int(version)
    root = Path(root) if root else paired.OUT.parent / f"unified_wildfire_v{version}"
    rows, summary = analyze(version, root)
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows.values())
    outputs = {"report_zh.md": report(rows, summary), "scores.csv": csv_text.getvalue(),
               "decision.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"}
    # A complete and verified study is required before any output is published.
    for name, text in outputs.items():
        tmp = root / (name + ".tmp")
        tmp.write_bytes(text.encode("utf-8"))
        tmp.replace(root / name)
    print(f"V{version} validation complete: {summary['records']} records, {len(rows)} summary rows.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int)
    parser.add_argument("--root", type=Path, help="Study directory containing plan.json and val/")
    args = parser.parse_args()
    main(args.version, args.root)
