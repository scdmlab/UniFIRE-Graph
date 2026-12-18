"""Compare archived V6 validation counts at two checkpoints on the same device.

Only the review plan and 3 x 72 explicitly named validation files are opened.
Do not use the historical replay worker. Never infer, select or rewrite weights.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

# Pure helpers and constants only. Do not invoke initialisation checks or load().
from specialists_overnight import (DAYS, FIRES, PARTS, SEEDS, composite, fmt, get,
                                   iou, summarize, table)


ROOT = Path(__file__).resolve().parents[2] / "outputs"
BASE = ROOT / "unified_wildfire_v6_review"
DEST = ROOT / "wildfire_night_20261215" / "SPECIALISTS_LASTVAL.md"
DIRS = {"nrp": BASE / "val", **{v: BASE / "last40" / "records" / v / "val"
                               for v in ("best","last40")}}
KINDS = [*PARTS,"noarrival"]
SYSTEMS = ("noarrival","sep")
LOCAL = ("best","last40")
LABELS = {"nrp":"NRP 原选点","best":"本机原选点","last40":"本机第 40 轮",
          "noarrival":"统一","sep":"三专项"}


def load_validation():
    p = get(BASE / "plan.json")
    obj = {k:v for k,v in p.items() if k not in ("id","plan_id")}
    sha = hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    assert sha[:16]==p["id"]==p["plan_id"]=="54a173fa5fa91499"
    assert (p["seeds"],p["days"],p["epochs"],p["schedule"])==(SEEDS,DAYS,40,[10,*DAYS])
    sources, stamps, local, nrp = {}, {}, set(), set()
    truth = None
    for v,root in DIRS.items():
        cubes = {}
        for k in KINDS:
            data = cubes[k] = np.empty((3,6,7,7,3),dtype=np.int64)
            for j,s in enumerate(SEEDS):
                row = dict(seed=s,kind=k,run_id=f"{s}_{k}",aug="d4",base="bce_dice",physics="none")
                assert p["rows"].count(row)==1
                epochs, selections, scores = set(), set(), []
                for i,d in enumerate(DAYS):
                    r = get(root / f"{s}_{k}_{d:02d}.json")
                    assert all(r[name]==val for name,val in dict(row,days=d,split="val",id=p["id"]).items())
                    if v=="nrp":
                        nrp.add(r["gpu"])
                        selections.add(r["selection_score"])
                    else:
                        assert r["source"]==v
                        local.add((r["gpu"],r["torch_version"]))
                    assert re.fullmatch("[0-9a-f]{64}",r["checkpoint_sha256"])
                    epochs.add((r["epoch"],r["checkpoint_sha256"]))
                    assert sorted(r["event_counts"])==FIRES
                    a = np.array([r["event_counts"][f] for f in FIRES])
                    assert a.shape==(7,7,3) and a.dtype.kind in "iu" and (a>=0).all()
                    data[j,i] = a
                    support = a[...,0]+a[...,2]
                    if truth is None:
                        truth = support
                    np.testing.assert_array_equal(support,truth)
                    means = iou(a).mean(0)
                    np.testing.assert_allclose(means,r["iou"],atol=1.e-7,rtol=0)
                    if k in PARTS:
                        score = means[PARTS[k]].mean()
                        unused = [ch for ch in range(7) if ch not in PARTS[k]]
                        assert not a[:,unused,2].any()
                    else:
                        score = composite(means)
                        np.testing.assert_allclose(score,r["score"],atol=1.e-7,rtol=0)
                    np.testing.assert_allclose(score,r["task_score"],atol=1.e-7,rtol=0)
                    scores.append(score)
                assert len(epochs)==1
                epoch,digest = stamps[v,k,s] = epochs.pop()
                if v=="nrp":
                    assert epoch in (1,*range(2,41,2)) and len(selections)==1
                    np.testing.assert_allclose(.75*np.mean(scores)+.25*scores[0],
                                               selections.pop(),atol=1.e-7,rtol=0)
                elif v=="best":
                    assert (epoch,digest)==stamps["nrp",k,s]
                else:
                    assert epoch==40
                    if stamps["best",k,s][0]==40:
                        # Check even when the serialised checkpoint file differs.
                        part = PARTS.get(k,list(range(7)))
                        np.testing.assert_array_equal(data[j][:,:,part],
                                                      sources["best"]["noarrival" if k=="noarrival" else "sep"][j][:,:,part])
        assert len({stamps[v,k,s][1] for k in KINDS for s in SEEDS})==12
        sources[v] = {"noarrival":cubes["noarrival"],
                      "sep":np.concatenate([cubes[k][...,ix,:] for k,ix in PARTS.items()],axis=-2)}
    assert len(local)==len(nrp)==1 and next(iter(nrp)).startswith("NVIDIA A100")
    assert np.array_equal(np.argwhere(truth==0),[[FIRES.index("21890502"),i] for i in range(3,7)])
    assert all(stamps["best","front",s][0]==1 for s in SEEDS)
    for v in ("nrp","best"):
        assert not sources[v]["sep"][...,3:,:2].any()
        assert not sources[v]["sep"][2,...,2:,:2].any()
    assert (sources["last40"]["sep"][...,2:,:2].sum(-1)>0).all()
    assert (sources["last40"]["sep"][...,2:,0].sum((1,2))>0).all()
    return sources,truth>0,stamps,local.pop(),nrp.pop()


def empty_stats(x,mask):
    z = x[...,2:,:]
    fp = z[...,1][...,~mask[:,2:]]
    predicted = z[...,1:,:2].sum(-1)
    return np.array([(predicted>0).sum(),z[...,1:,0].sum(),(fp>0).sum(),fp.sum()],dtype=np.int64)


def report(sources,mask,stamps,local,nrp):
    metrics = {(v,k): summarize(z,mask) for v,w in sources.items() for k,z in w.items()}
    raw = {i:x[0][:5] for i,x in metrics.items()}
    delta = {v:raw[v,"noarrival"]-raw[v,"sep"] for v in DIRS}
    a,b = [raw[v,"sep"] for v in LOCAL]
    assert a[3]>b[3] and a[4]<b[4] and delta["last40"][0]>0
    lines = ["# V6 Space 同设备复核　专项蔓延头在末轮恢复预测","",
             "**D2–D5 全空的现象没有持续到第 40 轮。** 三个种子的蔓延专项都选中了第 1 轮，"
             "随后四个预测日在全部 504 组中均未报出新增像素。换成同一批训练的第 40 轮，504 组均有预测。"
             f"专项非空 FFPM 从 {a[4]:.4f}% 升到 {b[4]:.4f}%，原 FFPM 却从 {a[3]:.4f}% 降到 {b[3]:.4f}%。"
             "这里只核对了两个检查点，不能确定中间轮次何时恢复，或退化是否仅发生在第 1 轮。","",
             f"固定第 40 轮时，统一模型的综合 IoU 比三专项高 **{delta['last40'][0]:.4f} 个百分点**，两者非常接近。"
             "统一模型的 AF 与 BA 均值略低，FFPM 略高，同时在无增长的组上产生更多误报像素。"
             "原检查点与固定轮次都保留，末轮是事后敏感性检查。","",
             "## 同设备比较","",
             f"下列主表均来自已有的 {local[0]}、PyTorch {local[1]} 验证记录。"
             "统一模型为 V6 Space 关闭 arrival，三专项分别训练 AF、BA 和五日新增，均使用 BCE 与 Dice，无天气输入。"
             "专项只取各自有监督的输出。三个任务都固定在各自原选点，或全部固定在第 40 轮。","",
             "火场内先按截止日合并有效像素计数。7 场火、6 种观测长度、3 个种子分别等权。"
             "原 IoU 空并集计 1，FFPM 平均 D1 至 D5，综合平均 AF、BA、FFPM。非空 FFPM 每天只计真值有增长的火场，"
             "D1 有 7 场，其余各 6 场，再等权平均五日。分数单位为百分比，差值为统一减专项的百分点。",""]
    cols = ["综合","AF","BA","FFPM","非空 FFPM"]
    rows=[]
    for v in LOCAL:
        rows.extend([[LABELS[v],LABELS[k],*fmt(raw[v,k])] for k in SYSTEMS])
        rows.append([LABELS[v],"差值",*fmt(delta[v],True)])
    table(lines,["轮次","系统",*cols],rows)
    lines.extend(["## 五日预测与空目标","",
                  "每种模型分别列出原规则和仅保留真值有增长时的逐日 IoU。",""])
    table(lines,["轮次","系统","口径",*[f"D{i}" for i in range(1,6)]],
          [[LABELS[v],LABELS[k],rule,*fmt(metrics[v,k][j][2:])] for v in LOCAL for k in SYSTEMS
           for j,rule in ((1,"原规则"),(2,"非空"))])
    lines.extend(["每组对应一个火场、观测长度、种子和预测日。D2–D5 有 7 × 6 × 3 × 4 = 504 组，"
                  "其中 72 组真值为空，全部来自火场 21890502。像素次数包含重复观测。",""])
    table(lines,["轮次","系统","有预测组 / 504","D2–D5 命中次数","误报空组 / 72","空组误报次数"],
          [[LABELS[v],LABELS[k],*map(int,empty_stats(sources[v][k],mask))] for v in LOCAL for k in SYSTEMS])
    lines.extend(["原蔓延专项在 D2–D5 每天都有一场空对空得满分，其他六场有增长却未命中。"
                  "这四个预测日合计给五日平均贡献 11.4286 个百分点。第 40 轮同一场的空目标出现误报，"
                  "这一得分消失。原选点评分既奖励无增长时不误报，也可能偏向全面压低预测。"
                  "同时展示真实增长与无增长两类结果才能区分两种行为。","",
                  "### 三个种子的蔓延专项","",
                  "选模权重为六时长均值的 75% 加 10 天的 25%，专项只用所属任务的分数。"
                  "下表按同一权重重算 FFPM，展示本机两组已有预测的差别，不做重新选点。",""])
    rows=[]
    for j,s in enumerate(SEEDS):
        for v in LOCAL:
            z = sources[v]["sep"][j:j+1]
            arr = iou(z)[0,...,2:]
            byday = 100*arr.mean((1,2))
            score = .75*byday.mean()+.25*byday[0]
            vec = summarize(z,mask)[0]
            rows.append([s,stamps[v,"front",s][0],*fmt([score,*vec[3:5]]),
                         int(z[...,2,:2].sum()),int(z[...,3:,:2].sum()),int(z[...,3:,0].sum())])
    table(lines,["种子","轮次","加权 FFPM","六时长 FFPM","非空 FFPM","D1 预测次数","D2–D5 预测次数","D2–D5 命中次数"],rows)
    lines.extend(["## 不同种子与历史长度下的配对差","",
                  "每次固定一个维度，对其他维度求均值。所有列均为统一减专项，单位为百分点。",""])
    for v in LOCAL:
        rows=[]
        for axis,keys in enumerate([SEEDS,DAYS]):
            for i,key in enumerate(keys):
                left,right = [summarize(np.take(sources[v][k],[i],axis=axis),mask)[0][:5] for k in SYSTEMS]
                rows.append([f"种子 {key}" if not axis else f"观测 {key} 天",*fmt(left-right,True)])
        lines.extend(["### "+LABELS[v],""])
        table(lines,["分组",*cols],rows)
    lines.extend(["## 单场影响","",
                  "逐场报告统一减专项的综合差、FFPM 差及剔除该场后剩余六场的综合差。单位为百分点。"
                  "剔除时保留所有检查点，仅用于判断单场对均值的影响。",""])
    rows=[[f] for f in FIRES]
    for v in LOCAL:
        unified,sep = [100*iou(sources[v][k]).mean((0,1)) for k in SYSTEMS]
        change = composite(unified)-composite(sep)
        np.testing.assert_allclose(change.mean(),delta[v][0],rtol=0,atol=1.e-10)
        for i,row in enumerate(rows):
            row.extend(fmt([change[i],(unified-sep)[i,2:].mean(),np.delete(change,i).mean()],True))
    table(lines,["火场","原 综合","原 FFPM","原 剔除后","末 综合","末 FFPM","末 剔除后"],rows)
    loo = (change.sum()-change)/(len(FIRES)-1)
    assert loo.min()<0<loo.max()
    lines.extend([f"固定末轮，统一模型在 {int((change>0).sum())}/7 场的综合分较高。"
                  f"剔除单场后的综合差从 {loo.min():+.4f} 至 {loo.max():+.4f} 点，排名会随火场变化。"
                  "两种方案在原规则下的差距对检查点选择很敏感。统一与专项同时切换到末轮，"
                  "无法把全部变化单独归因于蔓延专项。",""])
    lines.extend(["## 来源和设备核验","",
                  f"原始选模记录设备为 {nrp}。两套本机记录来自同一型号和同一 PyTorch 版本。"
                  "12 组原检查点的轮次与记录中 SHA256 在 NRP 和本机一致，每组六时长共用同一检查点。"
                  "本机第 40 轮和本机原选点中，BA 专项种子 42 及统一种子 45 对应同一训练轮次，"
                  "这两项的全部有效通道计数一致。表中“不同计数组”统计两设备同一原检查点各火场、种子、历史长度和"
                  "有效通道的 TP、FP、FN 三元组有变化的数量。差值为本机原选点减 NRP 原选点，单位为百分点。",""])
    rows=[]
    for k in SYSTEMS:
        diff = (sources["best"][k]!=sources["nrp"][k]).any(-1)
        rows.append([LABELS[k],f"{int(diff.sum())}/{diff.size}",*fmt(raw["best",k]-raw["nrp",k],True)])
    table(lines,["系统","不同计数组",*cols],rows)
    lines.extend(["硬件和软件环境改变可能影响阈值附近的像素。原选点跨设备的计数存在差异，"
                  "两边都观察到蔓延专项 D2–D5 没有新增预测。"
                  "下表的原轮次是 NRP 选定的检查点，本机沿用它们。末轮全部为第 40 轮。",""])
    table(lines,["种子","AF 专项","BA 专项","FFPM 专项","统一，无 arrival"],
          [[s,*[stamps["best",k,s][0] for k in KINDS]] for s in SEEDS])
    lines.extend(["[原训练计划](../unified_wildfire_v6_review/plan.json) 的指纹为 `54a173fa5fa91499`。"
                  "从 [NRP 原选点](../unified_wildfire_v6_review/val)、[本机原选点](../unified_wildfire_v6_review/last40/records/best/val)、"
                  "[本机末轮](../unified_wildfire_v6_review/last40/records/last40/val) 分别读取 72 份历史验证记录，"
                  "核对真值像素数、各任务 IoU、选模分数和记录内检查点信息。未重新读取权重或推理，"
                  "不能独立确认中间轮次的行为。七场火参与过开发和选模，种子曾经筛选，各火场也可能存在区域重叠。"
                  "这些内部结果不足以证明统一或专项普遍更准确。","",
                  "[完整原选点诊断](SPECIALISTS.md) · [复核脚本](../../data_tools/nrp/specialists_lastval_overnight.py)",""])
    return "\n".join(lines)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation checks are required.")
    DEST.write_bytes(report(*load_validation()).encode("utf8"))
    print("Checked 216 historical validation records. Wrote",DEST)
