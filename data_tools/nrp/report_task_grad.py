"""Summarize locked V8 gradient probes from the original training pool only.

Run with --self-test to exercise validation and aggregation on generated vectors.
No imports of the model, training code or evaluation results are necessary.
"""
import argparse
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np


OUT = Path(__file__).resolve().parents[2] / "outputs"
ROOT = OUT / "wildfire_night_20261215"
SEEDS = (42, 43, 45)
DAYS = (10, 8, 5, 3, 2, 1)
# Tensor, first gradient, second gradient. Names also index the target masks.
PAIRS = {
    "shared_af_ba": ("共享特征", "AF", "BA"),
    "shared_af_ff": ("共享特征", "AF", "FF"),
    "shared_ba_ff": ("共享特征", "BA", "FF"),
    "af_self_ff": ("AF logits", "AF", "FF"),
    "ba_self_ff": ("BA logits", "BA", "FF"),
    "af_self_near": ("AF logits", "AF", "邻域"),
    "ba_self_near": ("BA logits", "BA", "邻域"),
    "af_center_near": ("AF logits", "中心", "邻域"),
    "ba_center_near": ("BA logits", "中心", "邻域"),
    "af_self_arrival": ("AF logits", "AF", "arrival"),
    "ba_self_arrival": ("BA logits", "BA", "arrival"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(records, training):
    """Return arrays with event, seed, history and contrast axes in that order."""
    require(isinstance(training, dict) and len(training) == 40, "Expected 40 training events")
    ids = sorted(training)
    for e, a in training.items():
        require(re.fullmatch(r"[0-9]{8}", e) and a and a == sorted(set(a))
                and all(type(j) is int and j >= 9 for j in a), "Invalid training anchors")
    keys = list(product(ids, SEEDS, DAYS))
    require(isinstance(records, list) and len(records) == len(keys) == 720,
            "Need exactly 720 event/seed/history combinations")
    by_key, stamps, truth = {}, {}, {}
    for r in records:
        e, s, d = key = r["event"], r["seed"], r["days"]
        require(e in training and type(s) is int and type(d) is int
                and s in SEEDS and d in DAYS and key not in by_key, f"Unexpected key {key}")
        idx = training[e]
        require(type(r["anchor"]) is int and r["anchor"] == idx[(len(idx)-1)//2],
                f"Unexpected anchor {e}")
        epoch, digest = r["epoch"], r["digest"]
        require(type(epoch) is int and 1 <= epoch <= 40 and (epoch == 1 or epoch % 2 == 0)
                and re.fullmatch(r"[0-9a-f]{64}", digest)
                and stamps.setdefault(s, (epoch, digest)) == (epoch, digest),
                f"Checkpoint metadata mismatch {key}")
        pos = r["positive"]
        require(isinstance(pos, list) and len(pos) == 7
                and all(type(x) is int and 0 <= x <= 256*256 for x in pos)
                and truth.setdefault(e, pos) == pos, f"Truth support mismatch {key}")
        require(set(r["metrics"]) == set(PAIRS), f"Metric set {key}")
        arr = np.asarray([r["metrics"][k] for k in PAIRS])
        require(arr.dtype.kind in "ifu" and arr.shape == (11, 3)
                and np.isfinite(arr).all(), f"Malformed triplets {key}")
        by_key[key] = arr.astype(np.float64)
    require(len({v[1] for v in stamps.values()}) == 3, "Expected distinct seed checkpoints")
    x = np.stack([by_key[key] for key in keys]).reshape(40, 3, 6, 11, 3)
    dot, a, b = np.moveaxis(x, -1, 0)
    require((a >= 0).all() and (b >= 0).all(), "Negative norm")
    with np.errstate(over="raise", invalid="raise"):
        bound = a*b
        require((np.abs(dot) <= 1.00005*bound).all(), "Dot product violates norm bound")
        # Identical gradients recur in several pairings. Check all of them.
        norms = {}
        for j, (where, first, second) in enumerate(PAIRS.values()):
            for label, raw in ((first, a[..., j]), (second, b[..., j])):
                prev = norms.setdefault((where, label), raw)
                require(np.allclose(prev, raw, atol=0, rtol=5e-5), f"Inconsistent {where} {label} norm")
        for name, where in (("af_center_near","AF logits"), ("ba_center_near","BA logits")):
            j = list(PAIRS).index(name)
            scale = a[..., j]**2 + b[..., j]**2
            err = np.abs(norms[where,"FF"]**2 - (scale + 2*dot[..., j]))
            require((err <= 1.e-4*scale).all(), f"{where} path decomposition mismatch")
    cosine = np.divide(dot, bound, out=np.full_like(a, np.nan), where=bound > 0)
    ratio = np.divide(b, a, out=np.full_like(a, np.nan), where=a > 0)
    require(not np.isinf(ratio).any(), "Overflow in norm ratio")
    target = np.asarray([truth[e] for e in ids])
    ff = target[:, 2:].sum(1) > 0
    m = {"AF": target[:, 0] > 0, "BA": target[:, 1] > 0, "FF": ff,
         "中心": ff, "邻域": ff, "arrival": ff | (target[:, 1] > 0)}
    keep = np.stack([m[f] & m[g] for _, f, g in PAIRS.values()], axis=1)
    return np.clip(cosine, -1, 1), ratio, keep, stamps


def stats(x):
    v = np.asarray(x)
    v = v[np.isfinite(v)]
    if not v.size:
        return (0, math.nan, math.nan, math.nan, math.nan)
    q1, mid, q3 = np.quantile(v, [.25, .5, .75], method="linear")
    return (len(v), mid, q1, q3, float(np.mean(v < 0)))


def event_medians(z):
    return np.asarray([stats(row)[1] for row in z])


def fmt(v):
    if not np.isfinite(v):
        return "—"
    if v == 0:
        return "0"
    return f"{v:.3g}" if abs(v) < 0.0001 or abs(v) > 1000 else f"{v:.4f}"


def summary(cos, ratio):
    def quartiles(mid, first, third):
        return f"{fmt(mid)} [{fmt(first)}, {fmt(third)}]" if math.isfinite(mid) else "—"
    n, med, q1, q3, neg = stats(cos)
    r, rm, r1, r3, _ = stats(ratio)
    return [n, quartiles(med, q1, q3), f"{100*neg:.1f}%" if n else "—", r, quartiles(rm, r1, r3)]


def table(lines, cols, rows):
    for row in [cols, ["---"]*len(cols), *rows]:
        require(len(row) == len(cols), "Table width mismatch")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def render(records, training):
    cos, ratio, keep, stamps = validate(records, training)
    axes = list(PAIRS.values())
    heads = ["测量位置","梯度一","梯度二"]
    cols = ["余弦数","余弦中位数 [Q1, Q3]","负余弦占比","比值数","范数比中位数 [Q1, Q3]"]
    lines = [
        "# V8 Message 三项任务之间的梯度关系", "",
        "锁定原模型的三个种子检查点，在 CPU 上逐样本计算。每场训练火灾从清单中取一个中间截止日，"
        "若有两个中间位置则取较早的一个。40 场 × 3 个种子 × 6 种历史长度，共 720 组。"
        "不同种子与时长在同一火场上使用相同截止日和目标。所有组都保留。没有执行参数更新，也没有复现训练时的混合批次。","",
        "## 如何理解这些比较","",
        "- 共享特征取自最后一层共用解码器 `decode1` 的输出。AF 与 BA logits 分别为活动火和已烧区预测头经过 sigmoid 前的单通道输出。"
        "每一行的两个梯度都针对同一张量。",
        "- AF 与 BA 表示对应的当前监督损失。FF 表示五日新增烧毁区的平均监督损失。"
        "各通道的损失为 BCE 和 Dice 的均值，三项任务各占三分之一。"
        "arrival 是按检查点所在轮次加权的完整首次到达正则，含途经增长预测头的反向传播。",
        "- 在当前任务的 logits 上，FF 梯度可拆为经中心概率的部分和经 9×9 最大池化的部分。"
        "最大池化窗口包含中心，邻域通道的梯度也可能回到中心位置。"
        "核对了重复梯度的范数，以及两条路径的平方范数与两倍内积之和是否等于完整 FF 梯度的平方范数。",
        "- 余弦等于梯度内积除以两者范数的乘积。正值表示局部方向相近，负值表示存在局部冲突。"
        "范数比为第二个梯度的 L2 范数除以第一个梯度的 L2 范数。"
        "余弦排除任一范数为零的组合，范数比只排除第一个范数为零的组合。负占比按未舍入的有效余弦计算。"
        "表中 — 表示没有可定义的值。Q1、Q3 为第 25 和第 75 百分位数。","",
        "## 全部 720 组","",
    ]
    table(lines,heads+cols,[[*a,*summary(cos[...,j],ratio[...,j])] for j,a in enumerate(axes)])
    lines+=["## 火场内先取中位数","",
            "每个火场先对 18 个种子与时长组合分别取余弦和范数比中位数，再对火场汇总。"
            "这一表中的负占比表示火场内余弦中位数为负的比例。",""]
    table(lines,heads+cols,[[*a,*summary(event_medians(cos[...,j]),event_medians(ratio[...,j]))]
                           for j,a in enumerate(axes)])
    lines+=["## 两个梯度对应的目标均有正例","",
            "AF 与 BA 需要当天分别有对应正例。FF、中心路径和邻域路径需要未来至少一天有新增。"
            "arrival 需要当前已烧区或未来新增区域至少一项不为空。按每一行涉及的两个目标取交集，"
            "在保留的火场内仍使用三个种子及所有时长。此表用于敏感性分析，原始汇总未排除空目标。",""]
    table(lines,heads+["火场数"]+cols,
          [[*a,int(keep[:,j].sum()),*summary(cos[keep[:,j],:,:,j],ratio[keep[:,j],:,:,j])]
           for j,a in enumerate(axes)])
    for title, group, values in (("随机种子", 1, SEEDS), ("输入天数", 2, DAYS)):
        lines += [f"## 按{title}分别汇总","",
                  "各格依次为余弦中位数、负余弦占比、范数比中位数。其他维度合并计算。",""]
        def cell(j,i):
            n, mid, _, _, neg = stats(np.take(cos[...,j],i,axis=group))
            m = stats(np.take(ratio[...,j],i,axis=group))[1]
            return f"{fmt(mid)} / {100*neg:.1f}% / {fmt(m)}" if n else "— / — / "+fmt(m)
        table(lines,heads+list(values),[[*a,*[cell(j,i) for i in range(len(values))]]
                                       for j,a in enumerate(axes)])
    lines+=["## 解释范围","",
            "这里测量的是已训练网络中间张量上的局部梯度。正余弦不能证明联合训练改善最终精度，"
            "负余弦也不能直接证明负迁移。梯度在回传到参数时会受到网络雅可比矩阵、批次构成、梯度裁剪和优化器状态等因素影响。"
            "范数比不能解释为任务贡献百分比。每场只有一个截止日，种子和时长反复观测相同目标，"
            "720 组不能当作 720 个独立火场。","",
            "下表仅记录输入文件中的检查点标识。已核对每个种子跨全部火场和时长使用同一个标识。",""]
    table(lines,["种子","轮次","SHA256"],[[s,stamps[s][0],f"`{stamps[s][1]}`"] for s in SEEDS])
    lines += ["[计算程序](../../data_tools/nrp/task_grad.py) · [原始梯度统计](task_grad.json) · [汇总程序](../../data_tools/nrp/report_task_grad.py)",""]
    return "\n".join(lines)


def self_test():
    # Vectors are defined directly, never read from an experiment.
    tr = {str(10000000+i): [9, 12, 15, 18] for i in range(40)}
    rows = []
    for i,e in enumerate(tr):
        for s,d in product(SEEDS,DAYS):
            vectors = {"AF": np.array([1.,0.]), "BA": np.array([0.,1.]),
                       "中心": np.array([-1.,0.]), "邻域": np.array([0.,2.]),
                       "arrival": np.array([0.,0.])}
            vectors["FF"] = vectors["中心"] + vectors["邻域"]
            if s == 42:
                vectors["AF"] *= -1
            if d == 1:
                vectors["BA"] *= 2
            metrics = {}
            for k,(_,a,b) in PAIRS.items():
                x,y = vectors[a],vectors[b]
                metrics[k] = [float(x@y),float(np.linalg.norm(x)),float(np.linalg.norm(y))]
            rows.append(dict(event=e,seed=s,days=d,epoch=12,digest=f"{s:064x}",anchor=12,
                             positive=[int(i!=0),int(i!=1),int(i>2),0,0,0,0],metrics=metrics))
    rows.reverse()
    cos,ratio,keep,_=validate(rows,tr)
    assert cos.shape == (40,3,6,11)
    assert keep.sum(0).tolist()==[38,37,37,37,37,37,37,37,37,38,39]
    np.testing.assert_allclose(cos[:,0,:,1],1/np.sqrt(5))
    np.testing.assert_allclose(cos[:,1:,:,1],-1/np.sqrt(5))
    np.testing.assert_allclose(ratio[:,:,-1,0],2.)
    np.testing.assert_allclose(ratio[:,:,:-1,0],1.)
    assert stats(cos[...,1])[-1] == 2/3 and stats(event_medians(cos[...,1]))[-1] == 1.
    assert stats(cos[...,9])[0] == 0 and stats(ratio[...,9])[:2] == (720,0.)
    assert stats([1.,2.,4.,8.,np.nan]) == (4,3.,1.75,5.,0.)
    md=render(rows,tr)
    assert "66.7%" in md and "100.0%" in md and "nan" not in md.lower()
    for bad in ("repeat","anchor","target","digest","bound","path","negative","nan","norm","missing"):
        invalid=list(rows)
        r=invalid[0]=deepcopy(rows[0])
        if bad=="repeat":
            invalid[0]=rows[1]
        elif bad=="anchor":
            r["anchor"]=15
        elif bad=="target":
            r["positive"][0]=3
        elif bad=="digest":
            r["digest"]="1"*64
        elif bad=="bound":
            r["metrics"]["af_self_ff"][0]=100
        elif bad=="path":
            r["metrics"]["af_center_near"][0]=.5
        elif bad=="negative":
            r["metrics"]["ba_self_near"][1]=-1
        elif bad=="nan":
            r["metrics"]["shared_af_ff"][0]=float("nan")
        elif bad=="norm":
            r["metrics"]["shared_af_ba"][1]=2.
        else:
            del r["metrics"]["ba_self_arrival"]
        try:
            validate(invalid,tr)
        except ValueError:
            continue
        raise AssertionError("Accepted bad input: "+bad)
    print("Passed 720 synthetic cases, 11 contrasts, quantiles, masks, zero norms, strata, and ten corruptions.")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
        return
    manifest=OUT/"nrp_unified_wildfire_v1"/"input"/"manifest.json"
    training=json.loads(manifest.read_text(encoding="utf-8-sig"))["train"]
    records=json.loads((ROOT/"task_grad.json").read_text(encoding="utf-8-sig"))
    text=render(records,training)
    dest=ROOT/"TASK_GRAD.md"
    tmp=dest.with_suffix(".md.tmp")
    tmp.write_bytes(text.encode("utf8"))
    tmp.replace(dest)
    print("Verified 720 task gradient probes. Wrote",dest.name)


if __name__=="__main__":
    main()
