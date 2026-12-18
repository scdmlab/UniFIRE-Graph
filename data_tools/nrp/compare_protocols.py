"""How often does a paired model gain recur on the very same held event?

This is descriptive and must not feed model selection. All arrays come from
verified, complete, held-fold records. No development observations are mixed in.
"""
import argparse
from collections import Counter
import numpy as np
from fold_report_overnight import MAIN,load,scores,iou,table,output,read


def align(old,new):
    pa,idsa,xa=old
    pb,idsb,xb=new
    assert len(idsa)==len(set(idsa))==40 and sorted(idsa)==sorted(idsb)
    for k in ("original","days","seeds","epochs","schedule","arms"):
        assert pa[k]==pb[k], k
    assert pa["version"]+4==pb["version"] and pb["version"] in (25,26)
    aligned={k:x[:,:,[idsa.index(e) for e in idsb]] for k,x in xa["oof"].items()}
    assert set(aligned)==set(xb["oof"])
    ref=aligned["message"][0,0,...,0]+aligned["message"][0,0,...,2]
    assert ref.shape==(40,7)
    for a in (aligned,xb["oof"]):
        for x in a.values():
            assert x.shape==(6,3,40,7,3) and x.dtype.kind in "iu" and (x>=0).all()
            assert (x[...,0]+x[...,2]==ref).all()
    return (aligned, xb["oof"]), ref>0


def sync(x,y):
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    # Only treat floating point differences below numerical precision as ties.
    a,b=[np.where(abs(z)<1e-10,0,np.sign(z)).astype(int) for z in (x,y)]
    n=Counter(zip(a,b))
    cells=[n[1,1],n[-1,-1],n[1,-1],n[-1,1]]
    ties=int(((a==0)|(b==0)).sum())
    assert sum(cells)+ties==len(x)
    return [len(x),*cells,ties]


def gap(data,ab,mask):
    a,b=ab
    raw=(iou(data[a])-iou(data[b])).mean((0,1))
    values=scores(raw)[:,:4]
    g=mask[:,2:]
    keep=g.any(1)
    daily=raw[:,2:]
    positive=((daily*g).sum(1)[keep]/g.sum(1)[keep])
    return values,positive,(daily*g).mean(),(daily*~g).mean()


def run(v):
    studies=[load(n) for n in (v-4,v)]
    (a,b),mask=align(*studies)
    for p,_,_ in studies:
        assert read(output(p["version"])/"decision.json")["id"]==p["id"]
    x,y=v-4,v
    lines=[f"# V{x} 与 V{y} 对同一火场的图增量能否复现","",
        f"V{x} 每折拟合 32 场，用原 7 场选模。V{y} 每折按空间分组拟合 24 场、另用 8 场选模。"
        "两者均对原训练池中的 40 场火做折外评估。按事件 ID 重新对齐并逐项验证正例数。"
        "只比较各自协议内的成对差。训练集大小、选模集及折分都变了，无法单独识别空间重合的影响。","",
        "各项差值按种子与输入时长等权，单位为百分点。非空贡献与空目标贡献沿用原 FFPM 的相同总分母，二者相加得到总差。"
        "空目标贡献只来自火场某预测日没有新增时，是否误报的变化。",""]
    counts,totals=[],[]
    for pair in MAIN[v]:
        name=" − ".join(pair)
        rows=[gap(data,pair,mask) for data in (a,b)]
        for n,(m,pos,nonzero,empty) in zip([x,y],rows):
            diff=m.mean(0)
            np.testing.assert_allclose(diff[3],nonzero+empty,atol=1e-10,rtol=0)
            d=read(output(n)/"decision.json")["effects"][" - ".join(pair)]["macro"]
            np.testing.assert_allclose(diff,[d[k] for k in ("composite","af","ba","ffpm")],atol=1e-10,rtol=0)
            totals.append([name,f"V{n}",*[f"{z:+.4f}" for z in (*diff,nonzero,empty)]])
        for i,key in enumerate(("综合","AF","BA","FFPM")):
            counts.append([name,key,*sync(*(r[0][:,i] for r in rows))])
        counts.append([name,"有新增日",*sync(*(r[1] for r in rows))])
    table(lines,["同协议内差值","协议","综合","AF","BA","FFPM","非空贡献","空目标贡献"],totals)
    lines+=["## 两种划分下的逐场方向","",
        "前一个符号对应事件折，后一个对应空间分组折。最后一列包括任一边持平的火场。"
        "有新增日一行对每场仅取该场有新增的预测日等权，排除五日全空的火场。它用于逐场判定方向，"
        "与主报告先在每个预测日重算分母的非空 FFPM 不能混用。",""]
    table(lines,["差值","指标","场数","正正","负负","正负","负正","含平局"],counts)
    lines+=["两套结果来自同一批事件，训练火场在各折间也有交叉。以上计数不能视为独立重复实验，未据此调节模型或阈值。",""]
    dest=output(v)/"split_consistency_zh.md"
    dest.write_bytes("\n".join(lines).encode("utf8"))
    print(dest)


def check():
    assert sync(np.array([1,-1,1,-1,0,1]),np.array([1,-1,-1,1,1,0]))==[6,1,1,1,1,2]
    events=[str(i) for i in range(40)]
    x=np.zeros((6,3,40,7,3),dtype=int)
    x[...,2]=np.arange(40)[:,None]
    y=x.copy()
    y[:,:,0,2:,1]=1
    y[:,:,1:,2:,2]-=1
    y[:,:,1:,2:,0]+=1
    p=dict(original=1,days=6,seeds=3,epochs=40,schedule=None,arms=["message","point"])
    d1=(dict(p,version=21),events,dict(oof=dict(message=y,point=x)))
    d2=(dict(p,version=25),events[::-1],dict(oof=dict(message=y[:,:,::-1],point=x[:,:,::-1])))
    (a,b),mask=align(d1,d2)
    for d in (a,b):
        z,g,n,e=gap(d,("message","point"),mask)
        assert len(g)==39 and (g>0).all() and e==-2.5 and n>0
    try:
        align(d1,(d2[0],events,d2[2]))
    except AssertionError:
        pass
    else:
        raise ValueError("Event mismatch was not detected")
    print("Passed order, truth, empty/positive, ties and sign checks.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version",nargs="?",type=int,choices=(25,26))
    args=cli.parse_args()
    check()
    if args.version:
        run(args.version)
