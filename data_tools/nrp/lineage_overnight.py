"""Paired, validation-only decomposition of model differences along a fixed path."""
import argparse
from itertools import combinations
from pathlib import Path
import re
import numpy as np
from report_v12 import DAYS, SEEDS, read, table

OUT=Path(__file__).resolve().parents[2]/"outputs"
ROOT=OUT/"wildfire_night_20261215"
STEPS=[(6,"plain"),(6,"self"),(6,"space"),(8,"point"),(8,"message")]


def metrics(c):
    union=c.sum(-1)
    y=np.divide(c[...,0],union,out=np.ones_like(union,dtype=float),where=union>0)
    af,ba,ff=y[...,0],y[...,1],y[...,2:].mean(-1)
    return np.stack(((af+ba+ff)/3,af,ba,ff,y[...,2],y[...,3:].mean(-1)),-1)*100


def load(steps):
    reference=read(OUT/"unified_wildfire_v8/plan.json")
    ids=sorted(read(OUT/"nrp_unified_wildfire_v1/input/manifest.json")["val"])
    assert len(ids)==7
    models={}
    truth=None
    for v,k in steps:
        root=OUT/f"unified_wildfire_v{v}"
        plan=read(root/"plan.json")
        assert plan["original"]==reference["original"] and tuple(plan["days"])==DAYS
        assert tuple(plan["seeds"])==SEEDS
        if v in (6,8):
            for key in ("epochs","validate_every","lr","schedule"):
                assert plan[key]==reference[key]
        counts=np.empty((len(DAYS),len(SEEDS),len(ids),7,3),dtype=np.int64)
        for j,s in enumerate(SEEDS):
            stamp=set()
            scores=[]
            rid=f"{s}_{k}"
            for i,d in enumerate(DAYS):
                r=read(root/"val"/f"{rid}_{d:02d}.json")
                assert (r["id"],r["run_id"],r["split"],r["days"],r["seed"],r["kind"])==(
                    plan["id"],rid,"val",d,s,k)
                assert (r["base"],r["physics"],r["aug"])==("bce_dice","arrival","d4")
                assert sorted(r["event_counts"])==ids and re.fullmatch("[a-f0-9]{64}",r["checkpoint_sha256"])
                stamp.add((r["checkpoint_sha256"],r["epoch"],r["selection_score"]))
                x=np.array([r["event_counts"][a] for a in ids])
                assert x.shape==(7,7,3) and x.dtype.kind in "iu" and (x>=0).all()
                support=x[...,0]+x[...,2]
                if truth is None:
                    truth=support
                np.testing.assert_array_equal(support,truth)
                union=x.sum(-1)
                iou=np.divide(x[...,0],union,out=np.ones_like(union,dtype=float),where=union>0)
                np.testing.assert_allclose(iou.mean(0),r["iou"],rtol=0,atol=1e-7)
                score=metrics(x)[:,0].mean()/100
                np.testing.assert_allclose(score,r["score"],rtol=0,atol=1e-7)
                scores.append(score)
                counts[i,j]=x
            assert len(stamp)==1
            sha,epoch,sel=stamp.pop()
            assert 1<=epoch<=plan["epochs"]
            np.testing.assert_allclose(.75*np.mean(scores)+.25*scores[0],sel,rtol=0,atol=1e-7)
        models[f"V{v} {k}"]=counts
    return ids,models


def interval(x):
    return f"[{min(x):+.4f}, {max(x):+.4f}]"


def render(steps):
    ids,raw=load(steps)
    arrays={k:metrics(v) for k,v in raw.items()}
    pools={k:metrics(v.sum((0,1,2))) for k,v in raw.items()}
    names=list(arrays)
    edges=list(zip(names[1:],names[:-1]))
    pairs=edges+[(names[4],names[0])]
    if len(steps)>5:
        pairs.extend([(names[-1],names[4]),(names[-1],names[0])])
    assert len(set(pairs))==len(pairs)
    np.testing.assert_allclose(sum(arrays[a]-arrays[b] for a,b in edges),
                               arrays[names[-1]]-arrays[names[0]],atol=1.e-10,rtol=0)
    lines=["# 从 Plain 到图模型的配对验证对照","",
           "固定一条模型比较顺序，逐步核对改善来自哪里。每场火、每个种子和每种历史长度等权。"
           "三任务等权，FFPM 为五日均值。空并集计 1。所有模型使用同一批验证火灾、截止日、时长与种子，"
           "已从原始计数复算指标并核对各组的检查点与选模分。","",
           "- V6 self 相对 plain 增加任务专用特征与状态传递，参数也增加。space 与 self 参数量相同，"
           "同时改变多处局部聚合及向预测头传递的邻域信息。",
           "- V8 point 在 V6 space 上加入每日特征分支。message 与 point 参数量相同，仅在新增分支改变图块间消息传递。"
           "两者都保留 V6 的空间处理。V6、V8 均从头训练 40 轮。"]
    if len(steps)>5:
        lines.append("- V20 node 在冻结的 V8 message 上联合训练附加分支 12 轮。joint 相对 node 仅切换烧毁区和远期增长两处的新图聚合。"
                     "两者都保留 V8 的图。")
    lines.extend(["","下表为验证 IoU（%）。最后一列将每个通道的 TP、FP、FN 跨火场、种子、时长合并后计算，"
                  "再按同样权重汇总，大火场更有影响。",""])
    cols=["综合","AF","BA","FFPM","D1","D2–D5"]
    table(lines,["模型",*cols,"10 天综合","合并综合"],
          [[k,*[f"{x:.4f}" for x in (*a.mean((0,1,2)),a[0,...,0].mean(),pools[k][0])]]
           for k,a in arrays.items()])
    lines.extend(["## 固定比较顺序的差值（百分点）","",
                  "沿此顺序各相邻差值逐元素相加等于首尾差值。只能用同参数对照讨论对应的结构变化。"
                  "跨版本总差同时包含特征、容量、训练与检查点选择的影响，无法拆成互相独立的因果贡献。",""])
    main,detail,fires,robust=[],[],[],[]
    for k,b in pairs:
        label=f"{k} − {b}"
        diff=arrays[k]-arrays[b]
        z=diff[...,0]
        fire=z.mean((0,1))
        bydays=z.mean((1,2))
        byseed=z.mean((0,2))
        main.append([label,*[f"{v:+.4f}" for v in (*diff.mean((0,1,2)),pools[k][0]-pools[b][0])]])
        detail.append([label,*[f"{v:+.4f}" for v in (*byseed,*bydays)]])
        fires.append([label,*[f"{v:+.4f}" for v in fire]])
        drop1=(fire.sum()-fire)/6
        drop2=np.array([fire[list(ix)].mean() for ix in combinations(range(7),5)])
        joint=np.array([z[:,list(s),:][:,:,list(f)].mean()
                        for s in combinations(range(3),2) for f in combinations(range(7),6)])
        assert len(drop2)==len(joint)==21
        robust.append([label,f"{(fire>0).sum()}/7",f"{(bydays>0).sum()}/6",interval(drop1),
                       interval(drop2),interval(joint),f"{(joint>0).sum()}/21"])
    table(lines,["比较",*cols,"合并综合"],main)
    lines.extend(["## 综合差的敏感性（百分点）","",
                  "分别逐一剔除一场火、穷举剔除两场火，以及同时去掉一个种子和一场火的全部 21 种组合。"
                  "保留原检查点，未重新训练或重选模型。末列为第三种情况下仍有正差的组合数。"
                  "子集彼此重叠，这些范围无法充当置信区间。",""])
    table(lines,["比较","火场胜数","时长胜数","去一场","去两场","去一种子和一场","正差组合"],robust)
    table(lines,["比较",*SEEDS,*[f"{d} 天" for d in DAYS]],detail)
    table(lines,["比较",*ids],fires)
    lines.append("种子 42、43、45 曾经筛选，7 场验证火灾参与了多轮模型开发和检查点选择。"
                 "本表用于探索性归因和稳定性检查，不能外推为独立评估。")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-v20",action="store_true")
    args=parser.parse_args()
    steps=STEPS.copy()
    if args.include_v20:
        assert (OUT/"unified_wildfire_v20/decision.json").is_file()
        steps.extend([(20,"node"),(20,"joint")])
    text=render(steps)
    path=ROOT/("lineage_v20_zh.md" if args.include_v20 else "lineage_v8_zh.md")
    path.write_text(text,encoding="utf8")
    print(f"Verified {len(steps)*len(DAYS)*len(SEEDS)} validation records. Wrote {path.name}.")
