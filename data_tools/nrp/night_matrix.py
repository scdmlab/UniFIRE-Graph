"""Verified descriptive comparison on the original seven development fires.

Complete versions only. Deliberately excludes fold studies, CPU interventions,
repeated mixed-device runs and models optimized for individual tasks.
"""
import re
import csv
import io
import hashlib
import numpy as np
from report_v24 import folder,read,identity,DAYS,SEEDS,FIRES,REVIEW,table,composite,iou


ROOT=folder(8).parent/"wildfire_night_20261215"
HISTORY=[6,8,11,12,13,14]
NIGHT=[15,16,17,"18_a100",19,20,23,24,REVIEW,27,28,30,32,33]
LIMIT={6:["plain","self","time","space","joint"],8:["point","message"],11:["local"],REVIEW:["noarrival"]}


def name(v,k):
    if v==REVIEW:
        return "V24 space (V6 off)"
    if v==24:
        return f"V24 {k} ({'V6' if k=='self' else 'V8'} off)"
    return f"V{18 if v=='18_a100' else v} {k}"


def check(p,v,k,truth,seen):
    x=np.empty((3,6,7,7,3),dtype=np.int64)
    epochs=[]
    for i,s in enumerate(SEEDS):
        rid=f"{s}_{k}"
        if v!=11:
            row,=[r for r in p["rows"] if r["run_id"]==rid]
        stamps=set()
        for j,d in enumerate(DAYS):
            r=read(folder(v)/"val"/f"{rid}_{d:02d}.json")
            assert (r["id"],r["kind"],r["run_id"],r["seed"],r["days"],r["split"])==(p["id"],k,rid,s,d,"val")
            if v!=11:
                assert all(r[a]==b for a,b in row.items()) and "A100" in r["gpu"]
            assert sorted(r["event_counts"])==FIRES
            a=np.array([r["event_counts"][e] for e in FIRES])
            assert a.shape==(7,7,3) and a.dtype.kind in "iu" and (a>=0).all()
            assert (a.sum(-1)<=np.array([2,1,5,4,23,28,10])[:,None]*256**2).all()
            assert truth.setdefault("labels",(a[...,0]+a[...,2]).tolist())==(a[...,0]+a[...,2]).tolist()
            y=iou(a).mean(0)
            np.testing.assert_allclose([*r["iou"],r["score"]],[*y,composite(y)],atol=1e-7,rtol=0)
            x[i,j]=a
            stamps.add((r["epoch"],r["checkpoint_sha256"],r.get("selection_score")))
        epoch,digest,selected=stamps.pop()
        assert not stamps and re.fullmatch("[a-f0-9]{64}",digest) and digest not in seen
        seen.add(digest)
        epochs.append(epoch)
        if v==11:
            assert p["initial"][str(s)]==dict(run_id=f"{s}_focus",sha256=digest) and epoch==1
        else:
            assert 1<=epoch<=p["epochs"] and (epoch==1 or epoch%p["validate_every"]==0)
            by_day=composite(iou(x[i]).mean(1))
            np.testing.assert_allclose(.75*by_day.mean()+.25*by_day[0],selected,rtol=0,atol=1e-7)
    return x,epochs


def summarize(x):
    y=100*iou(x)
    positive=(x[0,0,:,:,0]+x[0,0,:,:,2])>0
    assert positive.sum(0).tolist()==[7,7,7,6,6,6,6]
    z=y.mean((0,1,2))
    selected=((y*positive).sum(2)/positive.sum(0)).mean(0)
    nz=selected.mean(0)
    score=composite(y)
    pooled=100*iou(x.sum((0,1,2)))
    fp=x[...,2:,1][...,~positive[:,2:]]
    assert fp.shape==(3,6,4)
    nonempty=composite(selected)
    empty_credit=(fp==0).sum((0,2))*100/(7*5*3*3)
    actual=score.mean((0,2))
    positive_credit=composite((y*positive).mean((0,2)))
    np.testing.assert_allclose(positive_credit+empty_credit,actual,atol=1e-10,rtol=0)
    np.testing.assert_allclose(composite(nz),nonempty.mean(),atol=1e-10,rtol=0)
    return {"score":float(score.mean()),"af":z[0],"ba":z[1],"ffpm":z[2:].mean(),
            "nonempty":nz[2:].mean(),"d1":z[2],"d2_5":z[3:].mean(),
            "nonempty_d2_5":nz[3:].mean(),"pooled":float(composite(pooled)),
            "empty_groups":int((fp>0).sum()),"empty_fp":int(fp.sum()),
            **{f"history_{d}":v for d,v in zip(DAYS,actual)},
            "nonempty_score":nonempty.mean(),"empty_credit":empty_credit.mean(),
            **{f"nonempty_history_{d}":v for d,v in zip(DAYS,nonempty)},
            **{f"empty_credit_{d}":v for d,v in zip(DAYS,empty_credit)},
            **{f"seed_{s}":v for s,v in zip(SEEDS,score.mean((1,2)))},
            **{f"event_{e}":v for e,v in zip(FIRES,score.mean((0,1)))},
            **{f"day_{j+1}":v for j,v in enumerate(z[2:])},
            **{f"nonempty_day_{j+1}":v for j,v in enumerate(nz[2:])}}


def readout(lines,results,top,ref1,ref2):
    lines+=["## 同一个模型在六种历史长度上的表现","",
            "固定使用六时长综合最高的配置。分时长首位仅表示开发集上观测到的最大值，"
            "不按输入天数切换模型。差值以百分点表示，同分时按表中顺序列首个。",""]
    cases=[]
    for d in DAYS:
        key=f"history_{d}"
        winner=max(results.values(),key=lambda a:a[key])
        credit=winner[f"empty_credit_{d}"]
        cases.append([d,winner["model"],f"{winner[key]:.4f}",f"{credit:.4f}",f"{top[key]:.4f}",
                      *[f"{top[key]-r[key]:+.4f}" for r in (winner,ref1,ref2)]])
    table(lines,["天数","分时长首位","首位综合","其中空组贡献",top["model"],"对首位","对 V8 Message","对 V11 Local"],cases)
    lines+=["## 指标与计分口径","",
            "非空综合在每个通道分别取有真值的火场，再按原规则合并。空组贡献则固定原分母，"
            "只计算空目标且没有误报的组对原综合的加分，两种数字的分母不同。"
            "单个空组从有误报变成无误报，固定时长的综合提高 0.3175 点，"
            "六时长平均提高 0.0529 点，五日 FFPM 平均提高 0.1587 点。",""]
    heads=[]
    for label,k in (("综合","score"),("非空综合","nonempty_score"),("AF","af"),("BA","ba"),
                    ("五日 FFPM","ffpm"),("非空 FFPM","nonempty"),("非空 D2–D5","nonempty_d2_5"),
                    ("合并像素综合","pooled")):
        best=max(results.values(),key=lambda a:a[k])
        heads.append([label,best["model"],*[f"{r[k]:.4f}" for r in (best,top,ref1,ref2)]])
    table(lines,["口径","该项首位","首位值",top["model"],"V8 Message","V11 Local"],heads)
    lines+=["各口径各取最高值会混用不同模型，不能视为同一个模型的成绩。"
            "所有结果均包含选模影响，且不同配置与不同输入天数共享同一组事件。","",
            "## 各模型的六时长平均",""]


def main():
    assert __debug__
    ref=read(folder(8)/"plan.json")
    results,links,truth,seen,patterns={},{},{},set(),{}
    complete=[]
    for v in HISTORY+NIGHT:
        root=folder(v)
        if v in (27,28,30,32,33) and not (root/"decision.json").exists():
            continue
        p=read(root/"plan.json")
        assert p["id"]==p["plan_id"]==identity(p)
        assert p["days"]==DAYS and p["seeds"]==SEEDS and p["original"]==ref["original"]
        if v in NIGHT and v!=REVIEW:
            assert read(root/"decision.json")["id"]==p["id"]
            complete.append(18 if v=="18_a100" else v)
        arms=LIMIT[v] if v in LIMIT else p["arms"]
        if v not in LIMIT:
            assert len(arms)*18==len(list((root/"val").glob("*.json")))
        for k in arms:
            nm=name(v,k)
            assert nm not in results
            x,epochs=check(p,v,k,truth,seen)
            signature=hashlib.sha256(x.astype("<i8").tobytes()).hexdigest()
            patterns.setdefault(signature,[]).append(nm)
            results[nm]=dict(model=nm,plan=p["id"],epochs="/".join(map(str,epochs)),**summarize(x))
            links[nm]=f"[{nm}](../{root.name}/plan.json)"
    assert len(seen)==len(results)*3
    top=max(results.values(),key=lambda r:r["score"])
    ref1,ref2=(results[k] for k in ("V8 message","V11 local"))
    lines=["# 原七场开发集的图模型实验总表","",
           f"已纳入本夜完成的版本 {', '.join('V'+str(v) for v in complete)}，以及 V6、V8、V11 Local 和 V12–14 历史对照。"
           f"共 {len(results)} 组、{len(seen)} 个检查点和 {len(seen)*6:,} 份验证记录。"
           "表中不含折外结果、CPU 干预及专项模型，V18 仅列经复核的 A100 组，V24 关闭 arrival 的 Space 复用已有 V6 Review。"
           +("V27 的 both 即 V8 Message，未重复列出。" if 27 in complete else ""),"",
           f"表内综合最高为 **{top['model']}**（{top['score']:.4f}%），较 V8 Message 高 {top['score']-ref1['score']:.4f} 点，"
           f"较 V11 Local 高 {top['score']-ref2['score']:.4f} 点。此为描述性最大值，不能据此选出具有独立泛化优势的模型。","",
           "从 TP、FP、FN 重算 IoU，检查每个任务与事件的正例数、各时长权重指纹与适用的选模分。"
           "每场合并截止日后计算 IoU，空并集计 1。火场、种子和时长等权。综合为 AF、BA 和五日平均 FFPM 的均值。"
           "非空 FFPM 按各日是否有新增筛选事件，再平均五日。D1 有 7 场，D2–D5 各有 6 场。"
           "72 个空目标组都来自 21890502。合并综合先按通道累计全部像素。指标以百分比表示。","",
           "各版本配方和计算预算不同。Node 保留原图骨干，只控制该版新增边。判断边权效果需比较同版的 Uniform 或对应消融。"
           "三种子曾筛选，验证事件已多次使用，且与训练图幅有[局部交叠](PIXEL_OVERLAP.md)。","",
           "[完整数值、逐场逐日与选模轮次](development_matrix.csv) · [时长的适用范围](HISTORY_COVERAGE.md) · [核对程序](../../data_tools/nrp/night_matrix.py)",""]
    repeats=[lst for lst in patterns.values() if len(lst)>1]
    lines+=[f"逐种子、时长、事件和通道核对三元计数后，{len(results)} 个配置中有 {len(patterns)} 套不同的计数。"
            "以下各组内的全部计数一致，不能重复作为独立增益证据。三元计数相同也不证明逐像素概率完全一致。",""]
    lines+=["- "+"、".join(lst) for lst in repeats]+[""]
    readout(lines,results,top,ref1,ref2)
    table(lines,["模型","综合","AF","BA","FFPM","非空 FFPM","D1","非空 D2–D5","合并综合","空组误报数","误报像素次数"],
          [[links[nm],*[f"{r[k]:.4f}" for k in ("score","af","ba","ffpm","nonempty","d1","nonempty_d2_5","pooled")],
            r["empty_groups"],r["empty_fp"]] for nm,r in results.items()])
    lines+=["## 按输入天数与种子分别汇总的综合 IoU",""]
    table(lines,["模型",*[str(d)+" 天" for d in DAYS],*[str(s) for s in SEEDS]],
          [[nm,*[f"{r['history_'+str(d)]:.4f}" for d in DAYS],*[f"{r['seed_'+str(s)]:.4f}" for s in SEEDS]]
           for nm,r in results.items()])
    buf=io.StringIO()
    cw=csv.DictWriter(buf,fieldnames=list(top))
    cw.writeheader()
    cw.writerows(results.values())
    for f,text in [("development_matrix.csv",buf.getvalue()),("DEVELOPMENT_MATRIX.md","\n".join(lines))]:
        target=ROOT/f
        tmp=target.with_suffix(target.suffix+".tmp")
        tmp.write_bytes(text.encode("utf8"))
        tmp.replace(target)
    print(len(results),"sets,",len(seen),"checkpoints,",6*len(seen),
          "records. Highest observed development composite:",top["model"],round(top["score"],5))


if __name__=="__main__":
    main()
