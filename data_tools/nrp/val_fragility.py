"""Descriptive overlap sensitivity of the seven development fires only."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "outputs"
NIGHT = ROOT / "wildfire_night_20261215"
FIRES = ["20899673", "21890502", "22141596", "24332704", "24332764", "24332939", "24461328"]
DAYS, SEEDS = [10, 8, 5, 3, 2, 1], [42, 43, 45]
PLANS = {
    6: ("e808e98cf344cbd2", ["plain", "self", "space"]),
    8: ("364a5abc868afca6", ["point", "message"]),
    11: ("11fe8fea1271cb4b", ["local"]),
    20: ("f7f4ae7d661dfa80", ["joint"]),
    23: ("bd479ca999d7ed76", ["fire", "joint", "node", "uniform"]),
}
PAIRS = [
    ("V23 joint", "V11 local"), ("V23 fire", "V11 local"),
    ("V23 joint", "V20 joint"), ("V23 joint", "V8 message"),
    ("V6 space", "V6 plain"), ("V6 space", "V6 self"), ("V8 message", "V8 point"),
    ("V23 joint", "V23 node"), ("V23 joint", "V23 uniform"),
    ("V23 fire", "V23 node"), ("V23 fire", "V23 uniform"), ("V23 joint", "V23 fire"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def overlap():
    path = NIGHT / "overlap_pairs.json"
    assert sha256(path.read_bytes()).hexdigest()=="2573b2dcb697193e0613b51b658b903929f03b732ea47a860cf5bd2517d77b0b"
    audit = (NIGHT / "INPUT_AUDIT.md").read_text(encoding="utf8")
    check = (NIGHT / "OVERLAP.md").read_text(encoding="utf8")
    entries = read(path)
    assert len(entries)==len({tuple(sorted(r["events"])) for r in entries})==20
    hits = {e:[] for e in FIRES}
    for r in entries:
        a,b = r["events"]
        assert all((i==-1)==(e in FIRES) for e,i in zip((a,b),r["folds"],strict=True))
        assert r["static_pixels"]>0 and r["votes"]>0
        if r["group"]!="训练与选模":
            assert a not in FIRES and b not in FIRES
            continue
        assert (a in FIRES) != (b in FIRES)
        va,tr = (a,b) if a in FIRES else (b,a)
        fa,fb = ["选模" if i==-1 else f"折 {i}" for i in r["folds"]]
        assert f"| {a} | {fa} | {b} | {fb} | {r['votes']} |" in audit
        cells = [f"{a} / {b}",r["group"],r["static_pixels"],r["same_day_pixels"],
                 r["same_cutoffs"],r["full_history_pixels"]]
        cells.extend(f"{r[k+'_both']}/{r[k+'_either']}" for k in ("active","burn","front"))
        assert "| "+" | ".join(map(str,cells))+" |" in check
        hits[va].append((tr,r))
    static = np.array([bool(hits[e]) for e in FIRES])
    full = np.array([any(r["full_history_pixels"]>0 for _,r in hits[e]) for e in FIRES])
    assert sum(map(len,hits.values()))==7
    assert sum(r["full_history_pixels"]>0 for h in hits.values() for _,r in h)==5
    assert np.array_equal(full,[1,1,0,0,0,1,1]) and np.array_equal(static,[1,1,1,1,0,1,1])
    return hits,full,static


def measure(v,kind):
    folder=ROOT / f"unified_wildfire_v{v}"
    p=read(folder/"plan.json")
    core={k:x for k,x in p.items() if k not in ("id","plan_id")}
    assert sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()[:16]==p["id"]==p["plan_id"]==PLANS[v][0]
    assert (p["days"],p["seeds"])==(DAYS,SEEDS)
    counts=np.empty((3,6,7,7,3),dtype=np.int64)
    stamps=[]
    for j,s in enumerate(SEEDS):
        rid=f"{s}_{kind}"
        stamp=set()
        scores=[]
        if v!=11:
            ref,=[r for r in p["rows"] if r["run_id"]==rid]
        for i,d in enumerate(DAYS):
            r=read(folder/"val"/f"{rid}_{d:02d}.json")
            assert (r["split"],r["run_id"],r["kind"],r["days"],r["seed"],r["id"])==("val",rid,kind,d,s,p["id"])
            if v==11:
                assert kind in p["modes"] and r["checkpoint_sha256"]==p["initial"][str(s)]["sha256"]
            else:
                assert all(r[k]==x for k,x in ref.items())
                assert "A100" in r["gpu"] and 1<=r["epoch"]<=p["epochs"]
            if v==23:
                assert r["af_epoch2"]==r["af_epoch12"] and re.fullmatch("[a-f0-9]{64}",r["af_epoch2"])
            assert sorted(r["event_counts"])==FIRES and re.fullmatch("[a-f0-9]{64}",r["checkpoint_sha256"])
            stamp.add((r["checkpoint_sha256"],r["epoch"],r.get("selection_score"),r.get("af_epoch2")))
            raw=np.array([r["event_counts"][e] for e in FIRES])
            assert raw.dtype.kind in "iu" and raw.shape==(7,7,3) and (raw>=0).all()
            counts[j,i]=raw
            union=raw.sum(-1)
            y=np.divide(raw[...,0],union,out=np.ones_like(union,dtype=float),where=union>0).mean(0)
            scores.append((y[0]+y[1]+y[2:].mean())/3)
            np.testing.assert_allclose([*y,scores[-1]],[*r["iou"],r["score"]],rtol=0,atol=1.e-7)
        single,=stamp
        stamps.append(single[0])
        if v!=11:
            assert abs(.75*np.mean(scores)+.25*scores[0]-single[2])<1.e-7
    assert len(set(stamps))==3
    return counts,p["original"]


def load():
    panels,truth,inputs={},None,set()
    for v,(_,kinds) in PLANS.items():
        for k in kinds:
            x,key=measure(v,k)
            inputs.add(key)
            n=x[...,0]+x[...,2]
            if truth is None:
                truth=n[0,0].copy()
            assert (truth==n).all()
            # All empty growth targets have at least one predicted pixel in these arms.
            assert (x[...,1][...,truth==0]>0).all()
            y=100*x[...,0]/x.sum(-1)
            z=np.stack((y[...,0],y[...,1],y[...,2:].mean(-1)),-1)
            panels[f"V{v} {k}"]=np.concatenate((z.mean(-1,keepdims=True),z,y[...,2:]),axis=-1)
    assert len(inputs)==1 and len(panels)==11
    assert (truth>0).sum(0).tolist()==[7,7,7,6,6,6,6] and (truth[1,3:]==0).all()
    return panels,truth


def show(x):
    return "—" if not np.isfinite(x) else f"{x:+.4f}"


def table(lines,head,rows):
    for row in [head,["---"]*len(head),*rows]:
        assert len(row)==len(head)
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def positive_ffpm(z,valid):
    # z has dimensions [seed, length, fire, metric]. Require all five leads.
    if not valid.any(0).all():
        return np.nan
    return np.mean([z[:,:,valid[:,j],4+j].mean() for j in range(5)])


def spatial_sensitivity(lines,diffs):
    data=read(NIGHT/"spatial_audit.json")
    edges=read(NIGHT/"spatial_links.json")
    assert edges==[a["events"] for a in data["links"]]
    assert sha256(json.dumps(edges,separators=(",",":")).encode()).hexdigest()==data["edges_sha256"]
    assert len(edges)==26
    assert any(i["events"]==["24332608","24461328"] and i["full_history_pixels"]==15680
               for i in data["strip_audit"])
    splits=[]
    for include in [["patch"],["patch","strip"],["patch","strip","approx"]]:
        sets=[{e} for e in set(FIRES)|{e for pair in edges for e in pair}]
        for row in data["links"]:
            if row["category"] not in include:
                continue
            ends=set(row["events"])
            linked=[s for s in sets if s&ends]
            sets=[s for s in sets if not s&ends]+[set.union(*linked)]
        groups=sorted(sorted(FIRES.index(e) for e in s&set(FIRES)) for s in sets if s&set(FIRES))
        assert sorted(sum(groups,[]))==list(range(7))
        splits.append(groups)
    assert list(map(len,splits))==[7,6,5]
    lines.extend(["## 根据全部空间关系重算","",
                  "后续[空间核查](SPATIAL_LINKS.md)在训练与选模之间又发现 24332608 与 24461328 的 7×224 窄条。"
                  "相同十日像素次数为 15,680，没有共同正例。静态精确匹配从 7 对增加到 8 对，"
                  "其中十日匹配从 5 对增加到 6 对。24461328 已在原分组内，因此上述按火场分层不变。"
                  "另有 4 对跨年近似重合，均无共同日期。","",
                  "把全部 47 场中经由训练事件间接相连的火场也归组。每个包含选模事件的分量等权，"
                  "在分量内对选模事件等权。只用已选中的 7 场验证记录重算，未重新训练。"
                  "最宽松的合并口径下，20899673、24332939、24461328 同属一组，其他 4 场各自单列。",""])
    assert [x for x in splits[-1] if len(x)>1]==[[0,5,6]]
    rows=[]
    for name,z in diffs.items():
        event=z[...,0].mean((0,1))
        score=[np.mean([event[g].mean() for g in groups]) for groups in splits]
        np.testing.assert_allclose(score[0],event.mean(),rtol=0,atol=1.e-10)
        rows.append([name,*map(show,score)])
    table(lines,["综合差（百分点）","20 对原匹配，7 组","22 对精确，6 组","26 对候选，5 组"],rows)


def render():
    assert __debug__
    hits,full,static=overlap()
    panels,truth=load()
    groups={"全部":np.ones(7,dtype=bool),"十日重合":full,"仅静态重合":static&~full,
            "未检出静态重合":~static,"未检出十日重合":~full,"静态重合合计":static}
    diffs={f"{a} − {b}":panels[a]-panels[b] for a,b in PAIRS}
    joint,fire=list(diffs.values())[:2]
    overall=lambda z,mask:z[:,:,mask,0].mean()
    assert overall(joint,~full)<0<overall(joint,groups["全部"])
    assert overall(fire,~full)>0 and overall(fire,~static)<0
    lines=["# 原七场验证结论对局部重合有多敏感","",
           f"**V23 joint 相对 V11 Local 的综合差由全七场的 {show(overall(joint,groups['全部']))} 点变为"
           f"未检出十日重合三场的 {show(overall(joint,~full))} 点。** 同样取这三场，"
           f"V23 fire 相对 V11 为 {show(overall(fire,~full))} 点。分差都很小，无法据此判断哪一版在新区域更好。","",
           "## 哪些事件存在重合","",
           "据[静态小块筛查](INPUT_AUDIT.md)和[十日逐像素核查](OVERLAP.md)，"
           "7 对训练与验证事件有相同的局部静态小块，涉及 6 场验证火灾。"
           "其中 5 对在相同截止日有部分位置连续十天的八通道值完全一致，涉及 4 场验证火灾。"
           "下表按验证事件列出直接匹配，括号为十日一致像素次数。多个训练事件可对应同一场验证火灾。"
           "最后两列给出各事件六时长和三种子等权的综合差，单位为百分点。",""]
    rows=[]
    for j,e in enumerate(FIRES):
        matches="、".join(f"{tr}（{r['full_history_pixels']:,}）" for tr,r in hits[e]) or "—"
        rows.append([e,next(g for g in list(groups)[1:4] if groups[g][j]),matches,
                     show(joint[:,:,j,0].mean()),show(fire[:,:,j,0].mean())])
    table(lines,["验证火场","关系","匹配的训练火场","joint − V11","fire − V11"],rows)
    assert hits["20899673"][0][1]["front_both"]==truth[0,2:].sum()==88
    assert hits["24332939"][0][1]["burn_both"]==219310 and truth[5,1]==326130
    lines.extend(["在十日影像局部相同的位置，20899673 与 20777134 按截止日和预测日对齐后共有 88 次新增正例，"
                  "恰好覆盖前者全部 88 次验证增长正例。24332939 与 24462263 的共同 BA 正例为 219,310 次，"
                  "前者验证 BA 正例共 326,130 次。这里按像素和日期计数，有重复观测，不能解释为独立样本。"
                  "局部一致并不说明完整输入相同，也无法凭此证明模型依赖这些位置。","",
                  "## 综合 IoU 的分层配对差（百分点）","",
                  "自左至右，十日重合、仅静态重合和未检出静态重合三层互斥。"
                  "未检出十日重合的三场由后两层合并得到。未检出静态重合仅剩 24332764 一场。"
                  "原始七场全部保留，分层重算不改变检查点或阈值。",""])
    rows=[]
    for name,z in diffs.items():
        results=[overall(z,g) for g in groups.values()]
        assert abs(results[0]-np.average(results[1:4],weights=[4,2,1]))<1.e-10
        assert abs(results[0]-np.average([results[3],results[5]],weights=[1,6]))<1.e-10
        assert abs(results[0]-np.average([results[1],results[4]],weights=[4,3]))<1.e-10
        rows.append([name,*map(show,results)])
    table(lines,["配对差",*[f"{g}（{m.sum()}）" for g,m in groups.items()]],rows)
    lines.extend(["V6 Space 相对 Self 的差在未检出十日重合的三场变号。V8 Message 相对 Point 的差缩小，"
                  "仅去掉 24332939 时差值也降为 "
                  f"{show(overall(diffs['V8 message − V8 point'],np.array(FIRES)!='24332939'))} 点。"
                  "V23 joint 相对 node 的三场均值仍为正，但其中只有 22141596 提高。"
                  "这些变化也可能来自火场特征差异。V6 Plain 与 Space 还有特征和容量差异，"
                  "V8 两组都保留 V6 空间处理，V23 各组均保留 V8 图。跨版本比较不能单独归因于图。","",
                  "## V23 joint 与 V11 Local 的差值分解","",
                  "综合为 AF、BA、五日平均 FFPM 的等权均值。非空 FFPM 在每个预测日只纳入有增长的火场再平均五日，"
                  "如有一天没有符合条件的火场则记为缺失。21890502 的 D2–D5 是唯一的零增长目标，"
                  "这里的全部版本在这些组均有误报，因此空并集得满分的规则没有改变本表排序。",""])
    rows=[]
    for g,mask in groups.items():
        sub=joint[:,:,mask]
        scores=[*sub.mean((0,1,2))[:4],positive_ffpm(sub,truth[mask,2:]>0)]
        rows.append([g,*map(show,scores),f"{int((sub[...,0].mean((0,1))>1.e-10).sum())}/{mask.sum()}"])
    table(lines,["火场分组","综合","AF","BA","FFPM","非空 FFPM","综合提高场数"],rows)
    rows=[]
    for g in ("全部","十日重合","未检出十日重合"):
        z=joint[:,:,groups[g],0]
        rows.append([g,*map(show,z.mean((1,2))),*map(show,z.mean((0,2)))])
    table(lines,["综合差",*SEEDS,*[f"{d} 天" for d in DAYS]],rows)
    lines.extend(["在未检出十日重合的三场中，10、8、5 天输入均为正差，3、2、1 天均为负差。"
                  "种子 43 的正差与 42、45 的负差相抵。每个子集都沿用十天重合分组，短时长可能另有未检出的重合。","",
                  ])
    spatial_sensitivity(lines,diffs)
    lines.extend(["## 核查范围","",
                  "从 11 个模型共 198 份原始验证记录重算。核对五份计划指纹、数据指纹、事件编号、"
                  "各通道 TP + FN、IoU、综合分、各时长检查点一致性和有记录的选模分数。"
                  "每场先合并所有截止日的 TP、FP、FN，再按事件、输入长度和种子等权。"
                  "选模时已使用全部七场，三个种子也曾经过筛选。未检出重合不能排除其他时空交叠。"
                  "以上仅反映固定权重的描述性敏感性，不构成独立验证或重合对性能的因果估计。","",
                  "[原始匹配对](overlap_pairs.json) · [复核脚本](../../data_tools/nrp/val_fragility.py)",""])
    return "\n".join(lines)


if __name__=="__main__":
    result=render()
    (NIGHT/"VAL_FRAGILITY.md").write_bytes(result.encode("utf8"))
    print("Checked 198 validation records, 20 initial and 26 expanded overlap pairs and 12 paired comparisons.")
