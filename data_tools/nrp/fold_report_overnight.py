"""Internal validation only. Never blend the seven development fires with OOF."""
import argparse
import csv
import io
import json
from itertools import product
import numpy as np
from fold_study_overnight import collect, groups
from overnight import output, read, immutable
from report_v12 import DAYS, SEEDS, table

CHANNELS=("AF","BA","D1","D2","D3","D4","D5")
LABELS=("综合","AF","BA","FFPM","D1","D2","D3","D4","D5")
KEYS=("composite","af","ba","ffpm","d1","d2","d3","d4","d5")
MAIN={21:[("message","point")],
      22:[("joint","node"),("joint","uniform"),("fire","node"),("joint","fire"),("joint","message")]}
MAIN.update({25:MAIN[21],26:MAIN[22]})


def iou(x):
    union=x.sum(-1)
    return 100*np.divide(x[...,0],union,out=np.ones_like(union,dtype=float),where=union>0)


def scores(a):
    """Independent final axis is AF, BA and five daily increments in percent."""
    avg=a[...,2:].mean(-1)
    return np.stack(((a[...,0]+a[...,1]+avg)/3,a[...,0],a[...,1],avg,*np.moveaxis(a[...,2:],-1,0)),-1)


def positive_only(y,positive):
    # Each forecast day gets its own mask, including when some days have no
    # increments for a given fire. Never require growth on all five days.
    if not positive.any(0).all():
        raise ValueError("Undefined positive metric on at least one channel")
    return (y*positive).sum(-2)/positive.sum(0)


def check_model_set(p):
    expected={"point","message"} if p["version"] in (21,25) else {"node","fire","uniform","joint"}
    assert set(p["arms"])==expected
    keys={(row["kind"],row["fold"],row["seed"]) for row in p["rows"]}
    assert len(p["rows"])==len(keys) and keys==set(product(expected,range(5),SEEDS))
    for row in p["rows"]:
        assert row["run_id"]==f"f{row['fold']}_{row['seed']}_{row['kind']}"


def panel(records,kind,sp,folds,dev,grouped=False):
    def rows(d,s):
        out=[]
        for i,ids in enumerate(folds):
            row=records[sp,f"f{i}_{s}_{kind}",d]
            events=ids if sp=="oof" else (folds[(i+1)%5] if grouped else sorted(dev))
            assert set(row["event_counts"])==set(events)
            out.extend(row["event_counts"][e] for e in events)
        return out
    x=np.asarray([[rows(d,s) for s in SEEDS] for d in DAYS],dtype=np.int64)
    assert x.shape==(6,3,40 if sp=="oof" or grouped else 35,7,3)
    return x


def verify_sources(p,old,prior):
    assert p["reference"]==old["id"]
    assert old["version"]==p["version"]-1
    if p["version"]==26:
        assert old["components"]==p["components"] and old["edges"]==p["edges"]
    for key in ("original","ordered_groups","folds","days","seeds","schedule"):
        assert p[key]==old[key]
    assert len(p["initial"])==15
    for i,s in product(range(5),SEEDS):
        rid=f"f{i}_{s}_message"
        a=p["initial"][rid]
        z=prior["val",rid,10]
        assert (a["run_id"],a["epoch"],a["sha256"])==(rid,z["epoch"],z["checkpoint_sha256"])
        assert a["path"]==f"/workspace/study-v{old['version']}/{old['id']}/runs/{rid}/best.pt"


def load(v):
    result=collect(v,local=True)
    if result is None:
        raise ValueError("Need complete val and oof counts before reporting.")
    p,recs=result
    check_model_set(p)
    pool,dev=groups()
    folders={k:recs for k in p["arms"]}
    if v in (22,26):
        old,source=collect(v-1,local=True)
        check_model_set(old)
        verify_sources(p,old,source)
        folders["message"]=source
    ids=sum(p["folds"],[])
    assert len(ids)==len(set(ids))==40 and set(ids)==set(pool)
    panels={}
    for sp in ("oof","val"):
        data={k:panel(records,k,sp,p["folds"],dev,v in (25,26)) for k,records in folders.items()}
        reference=data["message"]
        support=reference[...,0]+reference[...,2]
        for x in data.values():
            np.testing.assert_array_equal(support,x[...,0]+x[...,2])
            if v in (22,26):
                np.testing.assert_array_equal(x[...,2,:],reference[...,2,:])
                np.testing.assert_array_equal(x[DAYS.index(1),:,:,1,:],reference[DAYS.index(1),:,:,1,:])
        panels[sp]=data
    return p,ids,panels


def plain(a):
    return [f"{n:.4f}" for n in a]


def signed(a):
    return [f"{n:+.4f}" for n in a]


def interval(a):
    return f"[{a.min():+.4f}, {a.max():+.4f}]"


def omit(z):
    return (z.sum()-z)/(len(z)-1)


def pack(values):
    return dict(zip(KEYS,map(float,values)))


def growth_parts(left,right,pos):
    """Additive contribution of nonempty and empty targets to the FFPM gap."""
    a,b=left[...,2:,:],right[...,2:,:]
    has=pos[:,2:]
    delta=iou(a)-iou(b)
    nz=(delta*has).mean()
    empty=(delta*~has).mean()
    fp1,fp2=(x[...,1][...,~has] for x in (a,b))
    removed=int(((fp1==0)&(fp2>0)).sum())
    introduced=int(((fp1>0)&(fp2==0)).sum())
    np.testing.assert_allclose(empty,100*(removed-introduced)/delta.size,rtol=0,atol=1e-12)
    np.testing.assert_allclose(nz+empty,delta.mean(),rtol=0,atol=1e-12)
    def pr(x):
        tp,fp,fn=np.moveaxis(x,-1,0)
        # These arrays have already been restricted to D1-D5.
        return [float(positive_only(100*tp/np.maximum(1,denom),has).mean())
                for denom in (tp+fp,tp+fn)]
    change=np.subtract(pr(a),pr(b))
    return dict(nonempty_contribution=float(nz),empty_contribution=float(empty),
                false_alarm_groups_removed=removed,false_alarm_groups_introduced=introduced,
                positive_precision=float(change[0]),positive_recall=float(change[1]))


def seven_fire_refs():
    for v,k in ((8,"message"),(11,"local")):
        path=output(v)
        plan=read(path/"plan.json")
        vals=[]
        stamps={}
        for d,s in product(DAYS,SEEDS):
            row=read(path/"val"/f"{s}_{k}_{d:02d}.json")
            assert (row["split"],row["id"],row["days"])==("val",plan["id"],d)
            assert stamps.setdefault(s,row["checkpoint_sha256"])==row["checkpoint_sha256"]
            events=row["event_counts"]
            assert set(events)==set(groups()[1])
            y=iou(np.array([events[e] for e in sorted(events)]))
            np.testing.assert_allclose(y.mean(0)/100,row["iou"],rtol=0,atol=1e-7)
            vals.append(y)
        yield f"原 V{v} {k}",np.array(vals).reshape(6,3,7,7)


def render(p,ids,panels):
    v=p["version"]
    data=panels["oof"]
    ref=data["message"]
    support=ref[...,0]+ref[...,2]
    assert (support==support[:1,:1]).all()
    pos=support[0,0]>0
    assert pos.shape==(40,7) and pos.any(0).all()
    raw={k:iou(x) for k,x in data.items()}
    m={k:scores(y) for k,y in raw.items()}
    dev={k:iou(x) for k,x in panels["val"].items()}
    positive={k:positive_only(y,pos) for k,y in raw.items()}
    pool={k:scores(iou(x.sum((0,1,2)))) for k,x in data.items()}
    empty={k:x[...,2:,1][...,~pos[:,2:]] for k,x in data.items()}
    a,b=MAIN[v][0]
    decision=dict(id=p["id"],version=v,records=len(p["rows"])*12,folds=p["folds"],
                  units="IoU percent. Paired differences in percentage points.",
                  primary=f"{a} - {b}",positive_events=pos.sum(0).tolist(),
                  oof={},effects={},development={})
    grouped=v in (25,26)
    protocol="GROUP_PROTOCOL" if grouped else "FOLD_PROTOCOL"
    split_rule=("按位置和静态地形核查出的 26 对候选交叠关系构建连通分量，并整体分折。每折只用训练池中的 24 场拟合、8 场选模、8 场评估。原 7 场验证事件不参与评分。"
                if grouped else "每折用 32 场火灾拟合，沿用原来的 7 场验证火灾选定检查点，再预测该折留出的 8 场。")
    lines=[f"# V{v} 按火灾事件划分的五折内部验证","",
           f"共核对 {len(p['rows'])} 个检查点的 {decision['records']} 份记录。{split_rule}"
           "每个种子和历史长度只保留每场火由其所处留出折产生的预测。"
           "折外主表共 40 场，每场、每个种子、每个输入长度分别等权。"
           "一组模型由五折各自的权重产生结果，每折内一个种子的三个任务和六种输入长度共用一个检查点。","",
           f"[事先固定的复核方案](../wildfire_night_20261215/{protocol}.md) · [计划](plan.json) · "
           "[逐事件指标](event_scores.csv) · [结果与配对差](decision.json)",""]
    if v in (21,25):
        lines.extend(["Point 和 Message 两组都在各折从头训练 40 轮，均保留 V6 空间处理。"
                      "只比较每日特征分支是否在邻接图块间传递信息。",""])
    else:
        lines.extend([f"在各自同折同种子的 V{v-1} Message 上训练 12 轮附加分支。"
                      "Message 是匹配的折内初始模型，node 仅用自身，uniform 使用等权邻域，"
                      "fire 只打开传播图，joint 同时打开烧痕图和传播图。"
                      "已核对全部初始化文件指纹、D1 计数以及 1 天输入的 BA 计数。",""])
    lines.extend(["## 40 场折外逐火场 IoU（%）","",
                  "各场先汇总截止日计数，空并集计 1。综合分是 AF、BA 与五日平均 FFPM 的等权平均。"
                  "下文另按预测日排除真值为空的场次。",""])
    table(lines,["模型",*LABELS],[[k,*plain(z.mean((0,1,2)))] for k,z in m.items()])
    table(lines,["综合",*[f"{d} 天" for d in DAYS]],[[k,*plain(z[...,0].mean((1,2)))] for k,z in m.items()])
    lines.extend(["## 仅统计有真值的火场与零增长误报","",
                  "每一列分别筛选有正例的火场，非空 FFPM 再平均五列。"
                  "误报像素次数和误报组数仅统计对应预测日没有增长的场次，按火场、时长、种子、预测日分组。"
                  "像素和组数均有重复测量。",""])
    table(lines,["通道",*CHANNELS],[["有正例的事件数",*pos.sum(0).tolist()]])
    table(lines,["模型",*CHANNELS,"非空 FFPM","误报次数","误报组 / 空组"],
          [[k,*plain(y.mean((0,1))),f"{y[...,2:].mean():.4f}",int(empty[k].sum()),
            f"{(empty[k]>0).sum()}/{empty[k].size}"] for k,y in positive.items()])
    for k,z in m.items():
        decision["oof"][k]=dict(macro=pack(z.mean((0,1,2))),pooled=pack(pool[k]),
            positive_iou=dict(zip(CHANNELS,positive[k].mean((0,1)).tolist())),
            positive_ffpm=float(positive[k][...,2:].mean()),empty_fp=int(empty[k].sum()),
            empty_groups=int(empty[k].size),empty_hits=int((empty[k]>0).sum()),
            by_days={str(d):pack(z[i].mean((0,1))) for i,d in enumerate(DAYS)},
            by_folds={str(i):pack(z[:,:,8*i:8*i+8].mean((0,1,2))) for i in range(5)},
            by_seeds={str(s):pack(z[:,j].mean((0,1))) for j,s in enumerate(SEEDS)})
    lines.extend(["## 配对差（百分点）","",
                  "第一行是预先指定的主比较。逐一剔除火场或整折时保持原权重不变，报告剩余火场的均值范围。"
                  "火场胜数只计严格正差。",""])
    effects,history,folds,fires,sensitivity,positive_deltas=[],[],[],[],[],[]
    growth=[]
    for left,right in MAIN[v]:
        tag=f"{left} − {right}"
        x=m[left]-m[right]
        z=x[...,0]
        by_event=x.mean((0,1))
        by_fold=by_event.reshape(5,8,-1).mean(1)
        by_seed=x.mean((0,2))
        by_length=x.mean((1,2))
        f=by_event[:,0]
        dz=positive[left]-positive[right]
        pp=dz[...,2:].mean()
        empty_diff=int(empty[left].sum()-empty[right].sum())
        pooled=pool[left]-pool[right]
        parts=growth_parts(data[left],data[right],pos)
        growth.append([tag,*signed([x[...,3].mean(),parts["nonempty_contribution"],parts["empty_contribution"]]),
                       parts["false_alarm_groups_removed"],parts["false_alarm_groups_introduced"],
                       *signed([parts["positive_precision"],parts["positive_recall"]])])
        effects.append([tag,*signed(x.mean((0,1,2))),f"{pp:+.4f}",f"{empty_diff:+d}"])
        positive_deltas.append([tag,*signed(dz.mean((0,1)))])
        history.append([tag,*signed(by_seed[:,0]),*signed(by_length[:,0])])
        folds.append([tag,*signed(by_fold[:,0]),f"{(f>1e-10).sum()}/40",
                      f"{(np.abs(f)<=1e-10).sum()}",interval(omit(f)),interval(omit(by_fold[:,0]))])
        sensitivity.append([tag,*signed(pooled[:4])])
        fires.append(f)
        decision["effects"][f"{left} - {right}"]=dict(macro=pack(x.mean((0,1,2))),pooled=pack(pooled),
            positive_iou=dict(zip(CHANNELS,dz.mean((0,1)).tolist())),positive_ffpm=float(pp),growth_parts=parts,
            empty_fp_delta=empty_diff,fire_wins=int((f>1e-10).sum()),fire_ties=int((np.abs(f)<=1e-10).sum()),
            fire_effects=dict(zip(ids,f.tolist())),loo_event=[float(g(omit(f))) for g in (min,max)],
            loo_fold=[float(g(omit(by_fold[:,0]))) for g in (min,max)],
            by_seed={str(s):pack(j) for s,j in zip(SEEDS,by_seed)},
            by_length={str(d):pack(j) for d,j in zip(DAYS,by_length)},
            by_fold={str(i):pack(j) for i,j in enumerate(by_fold)})
    table(lines,["对照",*LABELS,"非空 FFPM","误报差"],effects)
    table(lines,["正例差",*CHANNELS],positive_deltas)
    table(lines,["综合差",*SEEDS,*[f"{d} 天" for d in DAYS]],history)
    table(lines,["综合差",*[f"折 {i}" for i in range(5)],"胜","平","去一场","去一折"],folds)
    lines.extend(["## 五日 FFPM 的差值来自哪里","",
                  "有增长贡献和空目标贡献均以全部火场、预测日、时长及种子为分母，相加得到五日差，单位为百分点。"
                  "空目标只要还有一个误报像素，IoU 就为 0。列出空目标的误报从有到无及从无到有的组数。"
                  "最后两列是有增长火场上的精确率和召回率变化，先按预测日分别求均值，再平均五天。无预测时精确率按 0 计。",""])
    table(lines,["对照","五日差","有增长贡献","空目标贡献","消除误报组","新增误报组","精确率差","召回率差"],growth)
    lines.extend(["## 像素合并敏感性","",
                  "每个通道先汇总所有火场、时长、种子的 TP、FP、FN，再计算 IoU。"
                  "大火场权重较高，表中先列 IoU 百分比，再列配对差的百分点。",""])
    table(lines,["模型",*LABELS],[[k,*plain(z)] for k,z in pool.items()])
    table(lines,["对照",*LABELS[:4]],sensitivity)
    if grouped:
        from component_diagnostics import component_table
        section,decision["component_diagnostics"]=component_table(p,ids,data)
        lines.extend([section,"","## 每折各自的 8 场选模火灾","",
                      "使用下一折选择检查点，每场火灾作为选模事件一次。以下成绩与折外主表分列。"
                      "原 V8 与 V11 已在这 40 场火灾上训练，不能在这里作为对照。",""])
    else:
        lines.extend(["## 单独列出的原 7 场选模表现","",
                      "各折重复使用相同的 7 场验证火灾。这里只按折、火场、种子和时长等权汇总选模数据。"
                      "原 V8 和 V11 使用全部训练池，训练量不同。它们见过 40 场折外火灾，不能列入折外主表。",""])
    devrows=[]
    extra=[] if grouped else list(seven_fire_refs())
    for k,z in [*dev.items(),*extra]:
        values=scores(z)
        avg=values.mean((0,1,2))
        devrows.append([k,*plain(avg[:4]),f"{values[0,...,0].mean():.4f}"])
        decision["development"][k]=pack(avg)
    table(lines,["模型",*LABELS[:4],"10 天综合"],devrows)
    lines.extend(["## 折外各火场的综合差（百分点）",""])
    table(lines,["折","火场",*[x[0] for x in effects]],
          [[i//8,e,*signed([f[i] for f in fires])] for i,e in enumerate(ids)])
    lines.extend(["40 场火灾参与过既往开发，三种子也经过筛选。各折训练集有重叠，事件 ID 分开不能排除地理或日期重叠。"
                  "这些是内部稳定性诊断，剔除范围也不代表独立置信区间。",""])
    buf=io.StringIO(newline="")
    writer=csv.writer(buf)
    writer.writerow(["arm","seed","days","fold","event",*KEYS,*[f"present_{c}" for c in CHANNELS]])
    for k,z in m.items():
        for i,j,e in product(range(6),range(3),range(40)):
            writer.writerow([k,SEEDS[j],DAYS[i],e//8,ids[e],*z[i,j,e],*pos[e].astype(int)])
    return decision,"\n".join(lines),buf.getvalue()


def main(v):
    decision,report,events=render(*load(v))
    json.dumps(decision,allow_nan=False)
    for name,text in (("report_zh.md",report),("event_scores.csv",events)):
        dst=output(v)/name
        tmp=dst.with_suffix(dst.suffix+".tmp")
        tmp.write_bytes(text.encode("utf8"))
        tmp.replace(dst)
    immutable(output(v)/"decision.json",decision)
    print("Verified",decision["records"],"records and wrote separate OOF and development summaries.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version",type=int,choices=[21,22,25,26])
    main(cli.parse_args().version)
