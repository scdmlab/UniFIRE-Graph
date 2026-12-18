"""V19 active-fire validation diagnostics. Run with python -B data_tools/nrp/af_overnight.py 19."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .report_overnight import DAYS, SEEDS, analyze, paired, table
else:
    from report_overnight import DAYS, SEEDS, analyze, paired, table


ARMS = ("node", "uniform", "cold", "similar", "matched", "swap")
LABEL = {"message": "V8 Message", "local": "V11 Local"}
ROOT = Path(__file__).resolve().parents[2] / "outputs" / "unified_wildfire_v19"


def af_metrics(x):
    """Return IoU, precision and recall as percentages, over any leading axes."""
    tp, fp, fn = np.moveaxis(x, -1, 0)
    if not np.all(tp + fn > 0):
        raise ValueError("Expected positive AF truth in every validation fire")
    return np.stack((100. * tp / (tp + fp + fn),
                     100. * tp / np.maximum(tp + fp, 1),
                     100. * tp / (tp + fn)), axis=-1)


def load_counts(root):
    rows, audit = analyze(19, root)
    if set(audit["arms"]) != set(ARMS) or sorted(audit["frozen_channels"]) != list(range(1, 7)):
        raise ValueError("This report requires the V19 AF factorial and protected BA / D1–D5")
    ids = sorted(paired.read(root / "val/42_node_10.json")["event_counts"])
    counts = {}
    for arm in (*paired.PREVIOUS, *ARMS):
        folder = root.parent / paired.PREVIOUS[arm] if arm in paired.PREVIOUS else root
        cube = np.empty((len(DAYS), len(SEEDS), len(ids), 3), dtype=np.int64)
        for i, day in enumerate(DAYS):
            for j, seed in enumerate(SEEDS):
                path = folder / "val" / f"{seed}_{arm}_{day:02d}.json"
                val = paired.read(path)
                if val["split"] != "val" or sorted(val["event_counts"]) != ids:
                    raise ValueError(f"Validation panel changed in {path}")
                cube[i, j] = [val["event_counts"][e][0] for e in ids]
        support = cube[..., 0] + cube[..., 2]
        if arm == "message":
            truth = support[0, 0].copy()
        if not np.all(support == truth):
            raise ValueError(f"AF support mismatch in {arm}")
        expected = [[100 * rows[arm, d][f"af_{s}"] for s in SEEDS] for d in DAYS]
        np.testing.assert_allclose(af_metrics(cube)[..., 0].mean(-1), expected, rtol=0, atol=1e-10)
        counts[arm] = cube
    return ids, counts


def contrasts(data):
    u, c, s, m = (data[k] for k in ("uniform", "cold", "similar", "matched"))
    return {
        "matched − uniform": m - u,
        "matched − swap": m - data["swap"],
        "cold 主效应": ((c - u) + (m - s)) / 2,
        "similar 主效应": ((s - u) + (m - c)) / 2,
        "交互": (m - s) - (c - u),
        "matched − node": m - data["node"],
        "matched − V8 Message": m - data["message"],
        "matched − V11 Local": m - data["local"],
        "matched − cold": m - c,
        "matched − similar": m - s,
        "uniform − node": u - data["node"],
    }


def report(ids, counts):
    data = {k: af_metrics(x) for k, x in counts.items()}
    pooled = {k: af_metrics(x.sum((0, 1, 2))) for k, x in counts.items()}
    lines = ["# V19 活动火检测验证结果", "",
             "每个火场先合并所有截止日的 TP、FP、FN，再计算指标。主结果按火场、历史长度与种子等权。"
             "合并指标先累加所有计数，大火场的权重更高。重复预测同一像素会重复计数。无预测时精确率计零。",
             "", "## 六时长均值与像素合并结果（%）", ""]
    table(lines, ["模型", "IoU", "精确率", "召回率", "合并 IoU", "合并精确率", "合并召回率"],
          [[LABEL.get(k, k), *[f"{v:.4f}" for v in (*x.mean((0, 1, 2)), *pooled[k])]]
           for k, x in data.items()])
    lines.extend(["## 配对差值（百分点）", "",
                  "uniform 关闭两个加权因素，cold 和 similar 各开启一个，matched 同时开启。"
                  "主效应平均另一因素开、关时的配对变化。交互为 matched − similar − cold + uniform。"
                  "各组独立训练并选择检查点，差值包含这些影响。swap 和 node 不参与主效应估计。", ""])
    pairs, pool_pairs = contrasts(data), contrasts(pooled)
    by_fire, omissions, summary = {}, {}, []
    for k, x in pairs.items():
        iou = x[..., 0]
        f = by_fire[k] = iou.mean((0, 1))
        loo = omissions[k] = (f.sum() - f) / (len(f) - 1)
        summary.append([k, *[f"{v:+.4f}" for v in (*x.mean((0, 1, 2)), pool_pairs[k][0])],
                        f"{(f > 0).sum()}/{len(f)}", f"[{loo.min():+.4f}, {loo.max():+.4f}]"])
    table(lines, ["差值", "IoU", "精确率", "召回率", "合并 IoU", "胜出火场", "剔除一场后的 IoU 差"], summary)

    def differences(columns, values):
        table(lines, ["IoU 差", *columns],
              [[k, *[f"{v:+.4f}" for v in row]] for k, row in values.items()])

    lines.extend(["## 按种子、历史长度与火场分解 IoU 差（百分点）", ""])
    differences([*[f"种子 {s}" for s in SEEDS], *[f"{d} 天" for d in DAYS]],
                {k: [*x[..., 0].mean((0, 2)), *x[..., 0].mean((1, 2))] for k, x in pairs.items()})
    support = counts["message"][0, 0, :, 0] + counts["message"][0, 0, :, 2]
    lines.extend(["各列括号内为该场火占全部活动火真值像素次数的比例。", ""])
    differences([f"{e} ({n / support.sum():.1%})" for e, n in zip(ids, support)], by_fire)
    lines.extend(["## 逐场剔除后的 IoU 差（百分点）", "",
                  "每列省去列名所示火场，对其余六场取平均。权重与检查点保持不变。"
                  "验证集反复用于开发，这些结果只反映固定模型对单个火场的敏感性。", ""])
    differences(ids, omissions)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, choices=[19], nargs="?", default=19)
    parser.parse_args()
    text = report(*load_counts(ROOT))
    (ROOT / "af_zh.md").write_text(text, encoding="utf-8")
    print("Verified V19 AF counts against validation scores for 8 models, 3 seeds and 6 histories.")
