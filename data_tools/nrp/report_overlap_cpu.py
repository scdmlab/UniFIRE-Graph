"""Sensitivity of original seven-fire development results to spatial coverage."""
import json
import numpy as np
from overlap_cpu import MODELS,SEEDS,DAYS,FIRES,DEST,SAVE,source,read
from report_v24 import table,composite,iou
from val_overlap_masks import build

NAMES=dict(plain="V6 Plain",self="V6 Self",space="V6 Space",message="V8 Message",local="V11 Local")
PAIRS=[("space","self"),("space","plain"),("message","space"),("local","message")]
VIEWS={"full":"全部","no_exact":"去十日相同","outside":"去候选交叠"}
LABELS=["综合","AF","BA","FFPM","D1","D2–D5"]


def verify():
    assert __debug__
    masks=build()
    regions=[]
    for e in FIRES:
        ex,fp=[masks[e][key] for key in ("exact","footprint")]
        regions.append([int(z.sum()) for z in (ex,fp&~ex,~fp)])
    area=np.array(regions)
    assert area.shape==(7,3) and (area[:,2]>0).all()
    rows=read(SAVE)
    keys={(k,s,d,e) for k in MODELS for s in SEEDS for d in DAYS for e in FIRES}
    assert len(rows)==len(keys)==630
    data={k:np.zeros((3,6,7,3,7,3),dtype=np.int64) for k in MODELS}
    gpu={k:np.zeros((3,6,7,7,3),dtype=np.int64) for k in MODELS}
    refs={(k,s):source(k,s)[1:] for k in MODELS for s in SEEDS}
    for r in rows:
        k,s,d,e=[r[name] for name in ("kind","seed","days","event")]
        keys.remove((k,s,d,e))
        ref,digest=refs[k,s]
        assert r["checkpoint_sha256"]==digest and ref[d][e]==r["nrp"]
        i,j,f=SEEDS.index(s),DAYS.index(d),FIRES.index(e)
        assert r["areas"]==regions[f]
        z=np.asarray(r["counts"])
        assert z.shape==(3,7,3) and z.dtype.kind in "iu" and (z>=0).all()
        assert (z.sum(-1)<=area[f,:,None]).all()
        data[k][i,j,f]=z
        gpu[k][i,j,f]=r["nrp"]
    assert not keys
    truth=lambda x:x[...,0]+x[...,2]
    pos=truth(data["self"][0,0])
    assert pos.shape==(7,3,7)
    for k,x in data.items():
        assert (truth(x)==pos).all() and (truth(gpu[k])==pos.sum(1)).all()
    assert np.array_equal(data["message"][... ,1,:],data["local"][...,1,:])
    return area,pos,dict(nrp=gpu,**{name:{k:x[:,:,:,index:].sum(3) for k,x in data.items()}
                                      for index,name in enumerate(VIEWS)})


def metrics(y):
    return np.stack((composite(y),y[...,0],y[...,1],y[...,2:].mean(-1),y[...,2],y[...,3:].mean(-1)),-1)


def describe(x,keep):
    # Do not credit an excluded region with a correct prediction.
    assert keep.shape==x.shape[2:-1]==(7,7) and keep.any(0).all()
    y=100*iou(x)
    z=metrics((y*keep).sum(2)/keep.sum(0))
    pooled=metrics(100*iou(x.sum((0,1,2))))
    return dict(macro=z.mean((0,1)),by_seed=z.mean(1),by_days=z.mean(0),pooled=pooled)


def fmt(z,delta=False):
    return [format(v,"+.4f" if delta else ".4f") for v in z]


def render(area,pos,data):
    # Positive support outside the larger mask is a subset of both other supports.
    keep=pos[:,2]>0
    assert (keep<=(pos.sum(1)>0)).all() and keep.any(0).all()
    fixed={name:{k:describe(x,keep) for k,x in a.items()} for name,a in data.items()}
    full={name:{k:describe(x,np.ones_like(keep)) for k,x in data[name].items()} for name in ("nrp","full")}
    def delta(name,a,b,field="macro"):
        return fixed[name][a][field]-fixed[name][b][field]
    def label(a,b):
        return NAMES[a]+" − "+NAMES[b]
    lines=["# 原开发集空间交叠对指标的影响","",
        "对 V6 Plain、Self、Space、V8 Message 与 V11 Local 的原权重重新推理。"
        "本次只在计分时排除像素，输入和阈值保持原样。所有差值均在相同设备和计分范围内计算。"
        "主问题是固定参数量的 V6 Space 相对 Self 的差异对计分范围有多敏感。","",
        "## 覆盖范围","",
        "在已确认的 26 对候选关系中，训练与开发之间有 10 对。"
        "第一种排除条件要求两侧有相同的截止日、相同的 3 个静态通道，连续十天的八个影像通道逐值相等且逐日非全零。"
        "所有时长共用这个定义，短时长可能还有仅在短窗口内重合的像素。"
        "第二种条件按估计偏移排除全部可能相交的矩形区域，包括跨年、异日及重采样后相似的地形。"
        "两个范围是嵌套关系。计数按位置与截止日累计，均非独立地面像素数。",""]
    totals=area.sum(0)
    tot=int(totals.sum())
    lines+=[f"7 场火共 73 个截止日，合计 {tot:,} 像素次数。十日精确相同 {totals[0]:,} 次（{100*totals[0]/tot:.2f}%），"
            f"候选空间交叠 {totals[:2].sum():,} 次（{100*totals[:2].sum()/tot:.2f}%）。",""]
    def row(e,a,p):
        return [e,int(a.sum()),int(a[0]),int(a[2]),*[f"{int(z[2])}/{int(z.sum())}" for z in
                (p[:,0],p[:,1],p[:,2:].sum(1))]]
    table(lines,["火场","全部","十日相同","候选外","AF 正例保留/全部","BA 正例保留/全部","五日新增保留/全部"],
          [row(e,a,p) for e,a,p in zip(FIRES,area,pos)]+[row("合计",totals,pos.sum(0))])
    table(lines,["正例火场数","AF","BA","D1","D2","D3","D4","D5"],
          [[k,*list((pos[:,i:].sum(1)>0).sum(0))] for i,k in enumerate(VIEWS.values())])
    lines+=["## 只在三种范围均有正例的火场上配对","",
        "同一通道的火场名单在三种范围间固定。每个任务、每个预测日仅保留在最严格排除后仍有正例的火场，"
        "避免某些火场的全部正例被剔除后，把空对空的 IoU 计成 100%。"
        "火场内合并截止日，再对火场、种子与时长等权，FFPM 平均五日。此处为另设的条件指标，分母与原总表不同。"
        "下表是 IoU 的配对差，单位为百分点。",""]
    table(lines,["模型比较","计分范围",*LABELS],
          [[label(a,b),t,*fmt(delta(name,a,b),True)] for a,b in PAIRS for name,t in VIEWS.items()])
    lines+=["去除候选交叠后，各模型的条件 IoU（%）如下。差值以未舍入数字计算。",""]
    table(lines,["模型",*LABELS],[[NAMES[k],*fmt(fixed["outside"][k]["macro"])] for k in MODELS])
    lines+=["## 哪些火场影响空间组与自身对照的差异","",
            "在最严格的计分范围内逐场列出 V6 Space 减 Self。缺少真值的单元记为 —。"
            "最后两列固定上述通道名单与权重，每次去掉一场后重新平均。删除一场仅作敏感性复核。",""]
    y=100*(iou(data["outside"]["space"])-iou(data["outside"]["self"])).mean((0,1))
    per_event=[]
    for j,e in enumerate(FIRES):
        other=keep.copy()
        other[j]=False
        assert other.any(0).all()
        omit=metrics((y*other).sum(0)/other.sum(0))
        per_event.append([e,*[f"{v:+.4f}" if ok else "—" for v,ok in zip(y[j],keep[j])],
                          *fmt([omit[2],omit[0]],True)])
    table(lines,["事件","AF","BA","D1","D2","D3","D4","D5","去一场 BA","去一场综合"],per_event)
    np.testing.assert_allclose(metrics((y*keep).sum(0)/keep.sum(0)),delta("outside","space","self"),atol=1e-10)
    lines+=["22141596 在候选范围外只有 170 次 BA 正例，其对事件平均分的影响远大于在像素合并中的影响。"
            "去除候选交叠也改变了火场的哪些部分保留在分母中。不能把删去区域后的分数变化解释为模型记忆训练数据的程度。",""]
    lines+=["## V6 Space 相对 Self 的细分差值",""]
    table(lines,["计分范围","分组",*LABELS],
          [[t,key,*fmt(z,True)] for name,t in VIEWS.items() for group,labels in
           [("by_seed",[f"种子 {s}" for s in SEEDS]),("by_days",[f"{d} 天" for d in DAYS])]
           for key,z in zip(labels,delta(name,"space","self",group))])
    lines+=["## 直接合并像素计数","",
        "各日先合并全部种子、时长与火场的计数，包含无正例火场中的误报，再计算指标。"
        "此法不需要按正例筛选火场，大火场占比更高。",""]
    table(lines,["模型比较","计分范围",*LABELS],
          [[label(a,b),t,*fmt(delta(name,a,b,"pooled"),True)] for a,b in PAIRS for name,t in VIEWS.items()])
    lines+=["## 设备与原始计分复核","",
        "所有 15 份权重均以 SHA256 核对来源。V11 对 V9 Focus 原权重施加已锁定的 Local 修正。"
        "在 CPU 上用 float32 重跑 630 组结果，每一组类别分区相加均精确还原该次推理的完整计数。"
        "V8 Message 在全部 126 组上也逐项重现了先前的 CPU 结果。下表回到原七场完整口径，空并集计 1，"
        "列出 CPU 相对原 NRP 结果的数值变化。不能把硬件差异累加到局部排除实验。",""]
    table(lines,["模型","NRP 综合","CPU 综合",*["差 "+x for x in LABELS]],
          [[NAMES[k],f"{full['nrp'][k]['macro'][0]:.4f}",f"{full['full'][k]['macro'][0]:.4f}",
            *fmt(full["full"][k]["macro"]-full["nrp"][k]["macro"],True)] for k in MODELS])
    lines+=["这项检查保留完整的模型输入，邻域和归一化仍可利用被排除位置的信息。地理边界来自静态栅格和坐标的估计。"
        "模型已经在这七场选过检查点，不能用本结果推断独立区域泛化或泄漏导致的因果差值。"
        "V8 相对 V6 改变了多个部件，V11 与 V8 还有训练和输出调整差异。"
        "空间分组下的额外每日图块消息应看 [V25](../unified_wildfire_v25/analysis_zh.md)。","",
        "[空间配对来源](SPATIAL_LINKS.md) · [分区计数](overlap_cpu_counts.json) · "
        "[掩膜程序](../../data_tools/nrp/val_overlap_masks.py) · [推理](../../data_tools/nrp/overlap_cpu.py) · "
        "[计分](../../data_tools/nrp/report_overlap_cpu.py)",""]
    return "\n".join(lines)


if __name__=="__main__":
    out=render(*verify())
    (DEST/"PIXEL_OVERLAP.md").write_bytes(out.encode("utf8"))
    print("Verified 630 cases across 15 checkpoints and 7 development events.")
