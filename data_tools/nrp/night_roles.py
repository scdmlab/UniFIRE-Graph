"""Post-hoc sensitivity of paired contrasts to inner vs outer event role."""
import numpy as np
from audit_overlap_overnight import DATA,get
from night_groups import ROOT,f,five,read_panels,EFFECTS


def labels(ids):
    train=f.read(DATA/"manifest.json")["train"]
    assert len(train)==40 and set(train)==set(ids)
    result=[]
    for e in ids:
        y,a=get(e,"label","anchors")
        assert a.tolist()==train[e] and y.shape[1:]==(3,256,256)
        target=y[a[:,None]+np.arange(6)].astype(bool)
        assert target[:,:,2].all()
        ba=target[:,:,1]
        assert not (ba[:,:-1]&~ba[:,1:]).any()
        t=np.concatenate((target[:,0,:2],ba[:,1:]&~ba[:,:-1]),axis=1)
        result.append(t.sum(axis=(0,2,3)))
    return np.array(result),np.array([len(train[k])*256**2 for k in ids])


def verify_counts(x,support,limits):
    assert x.shape==(6,3,40,7,3) and x.dtype.kind in "ui" and (x>=0).all()
    assert (x[...,0]+x[...,2]==support).all() and (x.sum(-1)<=limits[:,None]).all()


def main():
    assert __debug__
    ref,old=f.collect(25,local=True)
    ids=sum(ref["folds"],[])
    support,limits=labels(ids)
    inner_ids=sum(ref["folds"][1:]+ref["folds"][:1],[])
    restore=[inner_ids.index(k) for k in ids]
    assert restore==np.roll(np.arange(40),8).tolist()
    for i,fire in enumerate(ids):
        j=i//8
        def fit(k):
            return set(ids)-set(ref["folds"][k])-set(ref["folds"][(k+1)%5])
        outer,inner=fit(j),fit((j-1)%5)
        assert fire not in outer|inner and len(outer)==len(inner)==24 and len(outer&inner)==16
    comparisons,arms,versions=[],[],[]
    for v in (25,26,29,31,34):
        path=f.output(v)/"decision.json"
        if not path.exists():
            continue
        p,names,panels=read_panels(v,ref,old)
        d=f.read(path)
        assert p["id"]==d["id"] and ref["folds"]==p["folds"] and names==ids
        versions.append(v)
        role={}
        for k,x in panels["oof"].items():
            a=panels["val"][k][:,:,restore]
            for r in (a,x):
                verify_counts(r,support,limits)
            y=np.stack([f.iou(a),f.iou(x)]).mean((1,2))
            role[k]=y
            for yy,info in zip(y,(d["development"][k],d["oof"][k]["macro"])):
                np.testing.assert_allclose(f.scores(yy.mean(0)),[info[m] for m in f.KEYS],
                                           atol=1e-8,rtol=0)
            if not (v!=25 and k in ("message","both")):
                first,last=five(y,support>0)
                arms.append([f"V{v} {k}",*f.plain((first[0],last[0])),*f.signed(first-last)])
        for key in d["effects"]:
            if v==29:
                if key not in list(EFFECTS)[:4]:
                    continue
                w=EFFECTS[key]
            else:
                l,r=key.split(" - ")
                w={l:1,r:-1}
            effect=sum(weight*role[k] for k,weight in w.items())
            first,last=five(effect,support>0)
            np.testing.assert_allclose(last[:4],[d["effects"][key]["macro"][m] for m in f.KEYS[:4]],
                                       atol=1e-8,rtol=0)
            idx={29:3,34:4}.get(v,0)
            if v==34:
                ok=support[:,2:]>0
                paired=(effect[...,2:]*ok*len(ids)/ok.sum(0)).mean(-1)
            else:
                paired=f.scores(effect)[...,idx]
            np.testing.assert_allclose(paired.mean(1),[first[idx],last[idx]],atol=1e-8,rtol=0)
            a,b=np.where(np.abs(paired)<1e-10,0,np.sign(paired))
            samep=int(((a>0)&(b>0)).sum())
            samen=int(((a<0)&(b<0)).sum())
            flipped=int((a*b<0).sum())
            tied=int((a*b==0).sum())
            assert samep+samen+flipped+tied==40
            label="非空 FFPM" if v==34 else f.LABELS[idx]
            comparisons.append([f"V{v} {key}",label,*f.signed([first[idx],last[idx]]),
                                samep,samen,flipped,tied])
    lines=["# 同一火场作选模事件和折外事件时的差异","",
           "这是一项事后复核。40 场来自原训练池。五折中每场有一次作选模事件，有另一次作折外评估事件。"
           "每次拟合由 24 场训练、8 场选模、8 场评估。先按火场标识恢复顺序，"
           "再核对每个时长、种子、模型的七个通道中 TP + FN 都与缓存标签逐项相同，且并集不超过有效像素数。"
           "每场在两种角色下都没有参加对应模型的梯度训练。","",
           "两种角色下对应的训练火场有 16 场共同、8 场不同，所选轮次也可能变化。"
           "因此下列差异包含训练池变化与检查点选择，不能单独归因于选模偏差。"
           "两种角色的成绩不会合并，折外统计仍以[分组总表](GROUP_MATRIX.md)为准。","",
           "## 同一配对差在两个角色下是否保持方向","",
           "先对三个种子和六种输入时长等权平均。V29 取预设的五日 FFPM。"
           "若纳入 V34，取非空五日 FFPM。每场贡献按各日真值非空与否乘以 40 除以该日非空场数，再平均五天。"
           "其他版本取综合 IoU。"
           "前两列差值为百分点，其后为火场数。反向指两边符号相反，持平指至少一边的差为零。"
           "两项主效应均在另一开关的两种状态下平均。",""]
    f.table(lines,["对照","指标","选模差","折外差","同正","同负","反向","持平"],comparisons)
    lines+=["## 每个模型的绝对变化","",
            "选模和折外综合列为 IoU 百分数，其余为选模减折外的百分点。"
            "V26 的原模型与 V29 的 both 引用 V25 Message，因此只列一次。",""]
    f.table(lines,["模型","选模综合","折外综合","综合差","AF 差","BA 差","FFPM 差","非空 FFPM 差"],arms)
    lines+=["不按本表选择版本、结构或种子。[复算程序](../../data_tools/nrp/night_roles.py)",""]
    (ROOT/"GROUP_ROLES.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Verified support and role contrasts:",versions,len(arms),"models",len(comparisons),"contrasts")


if __name__=="__main__":
    main()
